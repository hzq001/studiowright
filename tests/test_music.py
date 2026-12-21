from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from studiowright import batch as b
from studiowright.cli import main
from studiowright.flow.options import OptionError
from studiowright.music.options import (
    AudioFormat,
    ChatRequest,
    EditMode,
    EditRequest,
    MusicJob,
    MusicModel,
    MusicRequest,
    format_length,
    format_time,
    parse_length,
    parse_time,
    song_id,
)
from studiowright.music.page import stem_name
from studiowright.music.wire import Turn, clips_in, sse_events, upload_state

SONG = "1e4f82e9-fe67-4e71-b538-5637f04adf1b"


@pytest.mark.parametrize(
    ("value", "seconds"), [("1:30", 90), ("90", 90), (120, 120), ("3:00", 180), (None, None)]
)
def test_parse_length(value: Any, seconds: int | None) -> None:
    assert parse_length(value) == seconds


@pytest.mark.parametrize("value", ["0:30", "3:01", "abc", 45])
def test_parse_length_rejects_out_of_range(value: Any) -> None:
    with pytest.raises(OptionError):
        parse_length(value)


def test_format_length() -> None:
    assert format_length(90) == "1:30"
    assert format_length(60) == "1:00"


@pytest.mark.parametrize(
    ("value", "seconds"), [("0:45", 45.0), ("1:05.5", 65.5), ("65", 65.0), (12, 12.0)]
)
def test_parse_time(value: Any, seconds: float) -> None:
    assert parse_time(value) == seconds


def test_format_time_matches_the_panel() -> None:
    assert format_time(45) == "0:45"
    assert format_time(65.5) == "1:05.5"
    assert format_time(150) == "2:30"


def test_song_id_accepts_ids_urls_prefixes_and_last() -> None:
    assert song_id(f"https://www.flowmusic.app/song/{SONG}") == SONG
    assert song_id(SONG.upper()) == SONG
    assert song_id("1e4f82e9") == "1e4f82e9"
    assert song_id("last") == "last"
    with pytest.raises(OptionError):
        song_id("my song")


def test_request_defaults_to_instrumental_wav_lyria_3_5() -> None:
    request = MusicRequest.build("calm piano")
    assert request.instrumental
    assert (request.model, request.audio_format) == (MusicModel.LYRIA_3_5, AudioFormat.WAV)
    assert not MusicRequest.build("pop", lyrics="la la").instrumental
    assert MusicRequest.build("pop", audio_format="mp3").audio_format is AudioFormat.MP3
    lyria4 = MusicRequest.build("calm guqin", model="lyria-4")
    assert lyria4.model is MusicModel.LYRIA_4
    assert lyria4.model.label == "Lyria 4"


def test_request_validation() -> None:
    with pytest.raises(OptionError, match="describe"):
        MusicRequest.build("  ")
    with pytest.raises(OptionError, match="bpm"):
        MusicRequest.build("rock", bpm=0)
    with pytest.raises(OptionError, match="AudioFormat"):
        MusicRequest.build("rock", audio_format="flac")
    with pytest.raises(OptionError, match="either"):
        MusicRequest.build("rock", cover_image=__file__, cover_prompt="a fox")


def test_edit_request_rules() -> None:
    extend = EditRequest.build(SONG, "extend", end="2:30")
    assert (extend.mode, extend.end_s, extend.prompt) == (EditMode.EXTEND, 150.0, None)
    with pytest.raises(OptionError, match="prompt"):
        EditRequest.build(SONG, "cover")
    with pytest.raises(OptionError, match="whole song"):
        EditRequest.build(SONG, "cover", prompt="jazz", start="0:10")
    with pytest.raises(OptionError, match="after"):
        EditRequest.build(SONG, "replace", prompt="x", start="0:40", end="0:20")


def test_chat_request_needs_rights_for_files(tmp_path: Path) -> None:
    audio = tmp_path / "mine.wav"
    audio.write_bytes(b"RIFF")
    with pytest.raises(OptionError, match="rights"):
        ChatRequest.build("remix this", audio=audio)
    request = ChatRequest.build("remix this", audio=audio, confirm_rights=True, session=SONG)
    assert request.audio == audio and request.session == SONG


def test_clips_reads_both_reply_shapes() -> None:
    record = {
        "id": SONG,
        "title": "Untitled - drums",
        "op_type": "audio__split_stems",
        "duration": {"status": "completed", "value": "61.46"},
        "wav_url": f"https://storage.googleapis.com/producer-app-public/clips/{SONG}.wav",
        "audio_url": f"https://storage.googleapis.com/producer-app-public/clips/{SONG}.m4a",
        "created_at": "2026-10-10T21:01:35.707561Z",
        "lyrics": {"status": "completed", "value": {"text": "[Instrumental]"}},
    }
    (by_map,) = clips_in({"clips": {SONG: record}})
    (by_list,) = clips_in({"clips": [record]})
    assert by_map == by_list
    assert by_map.complete and round(by_map.duration_s or 0) == 61
    assert by_map.lyrics == "[Instrumental]"
    assert by_map.summary()["kind"] == "split_stems"
    assert stem_name(by_map) == "drums"
    pending = clips_in({"clips": {SONG: {**record, "duration": {"status": "pending"}}}})
    assert not pending[0].complete


STREAM = "\r\n\r\n".join(
    [
        'id: 1-0\r\nevent: begin\r\ndata: {"data": {}}',
        'id: 2-0\r\nevent: conversation_id\r\ndata: {"id": "c4aa26fb"}',
        'id: 3-0\r\nevent: part\r\ndata: {"index": 1, "status": "final", "part": '
        '{"content": "Write lyrics", "part_kind": "user-prompt"}, "delta": ""}',
        'id: 4-0\r\nevent: part\r\ndata: {"index": 2, "status": "start", "part": '
        '{"content": "I", "part_kind": "text"}, "delta": ""}',
        'id: 5-0\r\nevent: part\r\ndata: {"index": 2, "status": "final", "part": '
        '{"content": "Here are your lines.", "part_kind": "text"}, "delta": ""}',
        'id: 6-0\r\nevent: part\r\ndata: {"index": 3, "status": "final", "part": '
        '{"tool_name": "lyrics__register", "args": {"lyrics": "Waves on the shore"}, '
        '"tool_call_id": "t1", "part_kind": "tool-call"}, "delta": ""}',
        "id: 7-0\r\nevent: complete\r\ndata: {}",
        'id: 8-0\r\nevent: suggestion\r\ndata: {"parts": [{"tool_name": '
        '"synthetic__suggest_actions", "args": {"action1": "Make it folk", "action2": '
        '"Add a chorus"}, "tool_call_id": "t2", "part_kind": "tool-call"}]}',
        "id: 9-0\r\nevent: final\r\ndata: {}",
    ]
)


def test_turn_reads_the_producer_stream() -> None:
    events = sse_events(STREAM)
    assert events[0] == ("begin", {"data": {}})
    turn = Turn()
    turn.merge(events)
    assert turn.finished and turn.conversation_id == "c4aa26fb"
    assert turn.texts == ["Here are your lines."]
    assert turn.lyrics == "Waves on the shore"
    assert turn.suggestions == ["Make it folk", "Add a chorus"]
    assert turn.summary()["tools"] == ["lyrics__register"]


def test_upload_state() -> None:
    assert upload_state({"status": "pending", "decision": None}) == ("pending", None)
    assert upload_state({"status": "complete", "decision": "reject", "reason": "match"}) == (
        "rejected",
        "match",
    )


async def test_batch_chains_music_jobs(tmp_path: Path) -> None:
    path = tmp_path / "jobs.jsonl"
    lines = [
        {"id": "bed", "kind": "music", "sound": "calm piano", "length": "1:30"},
        {"id": "longer", "kind": "music", "action": "extend", "song": "bed", "end": "2:30"},
        {"id": "parts", "kind": "music", "action": "stems", "song": "longer"},
    ]
    path.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    seen: list[MusicJob] = []

    async def run_music(job: MusicJob) -> dict[str, Any]:
        seen.append(job)
        return {"files": [f"{job.action}.wav"], "songs": [{"id": f"{len(seen):08d}{SONG[8:]}"}]}

    async def never(request: Any) -> dict[str, Any]:
        raise AssertionError("not an image/video job")

    summary = await b.run_batch(path, never, never, run_music=run_music)
    assert summary.done == 3
    create, extend, stems = seen
    assert isinstance(create.request, MusicRequest) and create.request.length_s == 90
    assert isinstance(extend.request, EditRequest) and extend.request.song == f"00000001{SONG[8:]}"
    assert (stems.action, stems.song) == ("stems", f"00000002{SONG[8:]}")


def test_batch_rejects_unknown_music_action(tmp_path: Path) -> None:
    path = tmp_path / "jobs.jsonl"
    path.write_text(json.dumps({"kind": "music", "action": "remaster", "song": "x"}))
    with pytest.raises(b.BatchError, match="action"):
        b.load_jobs(path)


def test_music_group_defaults_to_create() -> None:
    runner = CliRunner()
    short = runner.invoke(main, ["music", "--bpm", "0", "calm piano"])
    assert "bpm must be between" in short.output
    listed = runner.invoke(main, ["music", "--help"])
    assert "stems" in listed.output and "chat" in listed.output


def test_result_kinds_use_flow_music_op_types() -> None:
    from studiowright.music import page

    kinds = page.SONG_KINDS | page.EDIT_KINDS | page.TRIM_KINDS | page.STEM_KINDS
    assert all(kind.startswith(("audio__", "lyria__")) for kind in kinds)
    assert "audio__create_song" in page.SONG_KINDS
    assert "lyria__generate_song" in page.SONG_KINDS
    assert "audio__render_edit" in page.EDIT_KINDS
    assert "lyria__generate_song" in page.EDIT_KINDS
    assert "audio__modify_song" in page.EDIT_KINDS


class _QuietPage:
    """A page that never sends or receives anything."""

    def on(self, *_: Any) -> None:
        pass

    def remove_listener(self, *_: Any) -> None:
        pass


class _FakeRequest:
    def __init__(self, method: str, url: str) -> None:
        self.method = method
        self.url = url


class _FakeLocator:
    def __init__(self, page: _FakeProducerPage, kind: str, key: str = "") -> None:
        self._page = page
        self._kind = kind
        self._key = key

    @property
    def first(self) -> _FakeLocator:
        return self

    @property
    def last(self) -> _FakeLocator:
        return self

    async def count(self) -> int:
        return self._page._count(self._kind, self._key)

    async def is_visible(self) -> bool:
        return self._page._visible(self._kind, self._key)

    async def is_enabled(self) -> bool:
        return self._page._enabled(self._kind, self._key)

    async def wait_for(self, **_: Any) -> None:
        if not await self.count():
            raise TimeoutError(f"missing {self._kind}:{self._key}")

    async def get_attribute(self, name: str) -> str | None:
        if self._kind == "instrumental" and name == "aria-checked":
            return "true" if self._page.instrumental else "false"
        return None

    async def click(self, **kwargs: Any) -> None:
        if not kwargs.get("force"):
            raise TimeoutError(f"asleep-display rAF stall requires force=True on {self._kind}")
        self._page._click(self._kind, self._key)

    async def fill(self, value: str, **_: Any) -> None:
        self._page._fill(self._kind, self._key, value)

    async def press(self, key: str, **_: Any) -> None:
        self._page.actions.append(f"press:{self._kind}:{key}")

    def filter(self, has_text: Any = None) -> _FakeLocator:
        pat = getattr(has_text, "pattern", str(has_text))
        if self._kind == "button":
            if "Lyria" in pat:
                return _FakeLocator(self._page, "model_btn")
            if "BPM" in pat:
                return _FakeLocator(self._page, "bpm_btn")
            if "Duration" in pat:
                return _FakeLocator(self._page, "duration_btn")
        return _FakeLocator(self._page, f"{self._kind}:filter", pat)

    def locator(self, selector: str) -> _FakeLocator:
        if self._kind == "popover" and selector == "input":
            return _FakeLocator(self._page, "bpm_input")
        if self._kind == "popover" and selector == "button":
            return _FakeLocator(self._page, "popover_buttons")
        return self._page.locator(selector)

    async def all_inner_texts(self) -> list[str]:
        if self._kind == "popover_buttons":
            return list(self._page.available_models)
        return []

    def nth(self, index: int) -> _FakeLocator:
        if self._kind == "popover_buttons":
            return _FakeLocator(self._page, "model_option", self._page.available_models[index])
        return self

    def get_by_role(self, role: str, name: str | None = None, **_: Any) -> _FakeLocator:
        if self._kind == "popover" and role == "button" and name:
            return _FakeLocator(self._page, "model_option", name)
        return self._page.get_by_role(role, name=name)


class _FakeKeyboard:
    def __init__(self, page: _FakeProducerPage) -> None:
        self._page = page

    async def press(self, key: str) -> None:
        self._page.actions.append(f"key:{key}")
        if key == "Escape":
            self._page.popover = None


class _FakeProducerPage:
    """Minimal Playwright Page double modeling the Dec 2026 Producer chat UI."""

    def __init__(self, *, available_models: tuple[str, ...] = ("Lyria 4", "Lyria 3.5")) -> None:
        self.url = "https://www.flowmusic.app/session/test-session"
        self.available_models = available_models
        self.selected_model = available_models[0]
        self.style_text = ""
        self.lyrics_text = ""
        self.instrumental = False
        self.bpm = ""
        self.duration_s = ""
        self.seed = ""
        self.chat_text = ""
        self.modal: str | None = None
        self.popover: str | None = None
        self.has_style_chip = True
        self.has_lyrics_chip = False
        self.has_legacy_generate = False
        self.actions: list[str] = []
        self.keyboard = _FakeKeyboard(self)

    def on(self, *_: Any) -> None:
        pass

    def remove_listener(self, *_: Any) -> None:
        pass

    async def wait_for_timeout(self, _: int) -> None:
        pass

    def locator(self, selector: str) -> _FakeLocator:
        mapping = {
            "textarea[aria-label='Chat message']": "chat_box",
            "button[aria-label='Add audio or image']": "attach",
            "button[aria-label='Remove style']": "remove_style",
            "button[aria-label='Remove lyrics']": "remove_lyrics",
            "textarea[placeholder*='Describe']": "style_ta",
            "textarea[placeholder*='Write your lyrics']": "lyrics_ta",
            "button[aria-label='Toggle instrumental mode']": "instrumental",
            "input[aria-label='Seed']": "seed_input",
            "input[type='range'][aria-label='Song length']": "duration_range",
            "button[aria-label='Done']": "modal_done",
            "button[aria-label='Close']": "modal_close",
            "button[aria-label='Send message']": "send_message",
            "[data-radix-popper-content-wrapper]": "popover",
            "button": "button",
        }
        return _FakeLocator(self, mapping.get(selector, selector))

    def get_by_role(self, role: str, name: str | None = None, **_: Any) -> _FakeLocator:
        if role == "menuitem" and name in ("Style", "Lyrics"):
            return _FakeLocator(self, "menuitem", name)
        if role == "button" and name == "Generate":
            return _FakeLocator(self, "legacy_generate")
        return _FakeLocator(self, f"role:{role}", name or "")

    def _count(self, kind: str, key: str) -> int:
        if kind == "remove_style":
            return 1 if self.has_style_chip else 0
        if kind == "remove_lyrics":
            return 1 if self.has_lyrics_chip else 0
        if kind == "modal_done":
            return 1 if self.modal is not None else 0
        if kind == "modal_close":
            return 1 if self.modal is not None else 0
        if kind == "style_ta":
            return 1 if self.modal == "Style" else 0
        if kind == "lyrics_ta":
            return 1 if self.modal == "Lyrics" else 0
        if kind == "instrumental":
            return 1 if self.modal == "Lyrics" else 0
        if kind == "seed_input":
            return 1 if self.modal == "Style" else 0
        if kind == "duration_range":
            return 1 if self.popover == "Duration" else 0
        if kind == "bpm_input":
            return 1 if self.popover == "BPM" else 0
        if kind == "popover":
            return 1 if self.popover is not None else 0
        if kind == "model_option":
            return 1 if self.popover == "Model" and key in self.available_models else 0
        if kind == "legacy_generate":
            return 1 if self.has_legacy_generate else 0
        if kind in ("chat_box", "attach", "send_message", "menuitem", "model_btn", "bpm_btn", "duration_btn", "popover_buttons"):
            return 1
        return 0

    def _visible(self, kind: str, key: str) -> bool:
        return self._count(kind, key) > 0

    def _enabled(self, kind: str, key: str) -> bool:
        if kind == "send_message":
            return bool(self.has_style_chip or self.has_lyrics_chip or self.chat_text)
        return self._count(kind, key) > 0

    def _click(self, kind: str, key: str) -> None:
        self.actions.append(f"click:{kind}:{key}" if key else f"click:{kind}")
        if kind == "remove_style":
            self.has_style_chip = False
        elif kind == "remove_lyrics":
            self.has_lyrics_chip = False
        elif kind == "menuitem":
            self.modal = key
        elif kind == "model_btn":
            self.popover = "Model"
        elif kind == "model_option":
            self.selected_model = key
            self.popover = None
        elif kind == "bpm_btn":
            self.popover = "BPM"
        elif kind == "duration_btn":
            self.popover = "Duration"
        elif kind == "instrumental":
            self.instrumental = not self.instrumental
        elif kind in ("modal_done", "modal_close"):
            if self.modal == "Style" and self.style_text:
                self.has_style_chip = True
            if self.modal == "Lyrics" and (self.instrumental or self.lyrics_text):
                self.has_lyrics_chip = True
            self.modal = None
            self.popover = None

    def _fill(self, kind: str, key: str, value: str) -> None:
        self.actions.append(f"fill:{kind}:{value}")
        if kind == "style_ta":
            self.style_text = value
        elif kind == "lyrics_ta":
            self.lyrics_text = value
        elif kind == "bpm_input":
            self.bpm = value
        elif kind == "duration_range":
            self.duration_s = value
        elif kind == "seed_input":
            self.seed = value
        elif kind == "chat_box":
            self.chat_text = value


async def test_watch_handles_mono_submit_and_lyria_generate_song() -> None:
    import http.server
    import threading

    from studiowright.flow.page import FlowError
    from studiowright.music.page import SONG_KINDS, Watch, stream_download_url

    old_song = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    new_song_2 = "11111111-2222-3333-4444-555555555555"

    with Watch(_QuietPage(), known={old_song}, kinds=SONG_KINDS) as watch:  # type: ignore[arg-type]
        watch._on_request(_FakeRequest("POST", "https://www.flowmusic.app/__api/mono/conversation"))  # type: ignore[arg-type]
        watch._on_request(_FakeRequest("POST", "https://www.flowmusic.app/__api/mono/conversation/sends"))  # type: ignore[arg-type]
        watch._on_request(_FakeRequest("POST", "https://www.flowmusic.app/__api/mono/tool-call"))  # type: ignore[arg-type]
        assert watch.submitted == 3
        assert watch.mono_submitted is True
        watch.bodies.append(("/mono/conversation", 200, json.dumps({"data": {"job_id": "job-mono-1"}})))
        watch.bodies.append((
            "/clips",
            200,
            json.dumps({
                "clips": {
                    old_song: {
                        "id": old_song,
                        "title": "Old Song",
                        "op_type": "lyria__generate_song",
                        "duration": {"status": "completed", "value": "90.0"},
                        "wav_url": f"https://media.flowmusic.app/clips/{old_song}.wav",
                    },
                    SONG: {
                        "id": SONG,
                        "title": "EP03 M1",
                        "op_type": "lyria__generate_song",
                        "duration": {"status": "completed", "value": "90.0"},
                        "wav_url": f"https://media.flowmusic.app/clips/{SONG}.wav",
                    },
                }
            }),
        ))
        watch.bodies.append((
            "/clips/auth-user?limit=20&offset=0",
            200,
            json.dumps({
                "clips": [
                    {
                        "id": new_song_2,
                        "title": "EP03 M1 Take 2",
                        "op_type": "lyria__generate_song",
                        "duration": {"status": "completed", "value": "93.2"},
                        "wav_url": f"https://media.flowmusic.app/clips/{new_song_2}.wav",
                    }
                ]
            }),
        ))
        assert watch.digest()
        assert "job-mono-1" not in watch.jobs
        assert old_song not in watch.clips
        assert {c.clip_id for c in watch.ready_clips()} == {SONG, new_song_2}
        assert all(c.kind == "lyria__generate_song" for c in watch.ready_clips())
        await watch.wait(timeout_s=5, min_clips=1, need_turn=True, settle_s=0.05)

    with Watch(_QuietPage()) as err_watch:  # type: ignore[arg-type]
        err_watch.bodies.append(("/mono/conversation", 500, "boom"))
        with pytest.raises(FlowError, match="HTTP 500"):
            err_watch.digest()

    payload = b"RIFF" + b"\x00" * 4096

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/ok.wav":
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif self.path == "/missing.wav":
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif self.path == "/truncated.wav":
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload) + 100))
                self.end_headers()
                self.wfile.write(payload[:128])
                self.connection.shutdown(1)

        def log_message(self, *_: Any) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            ok_target = Path(tmp) / "ok.wav"
            status, saved = stream_download_url(f"http://127.0.0.1:{port}/ok.wav", ok_target, timeout_s=5.0)
            assert status == 200 and saved == ok_target
            assert ok_target.read_bytes() == payload
            assert not ok_target.with_suffix(".wav.part").exists()

            miss_target = Path(tmp) / "missing.wav"
            status_404, saved_404 = stream_download_url(
                f"http://127.0.0.1:{port}/missing.wav", miss_target, timeout_s=5.0
            )
            assert status_404 == 404 and saved_404 is None
            assert not miss_target.exists()

            trunc_target = Path(tmp) / "trunc.wav"
            with pytest.raises(FlowError):
                stream_download_url(f"http://127.0.0.1:{port}/truncated.wav", trunc_target, timeout_s=5.0)
            assert not trunc_target.exists()
            assert not trunc_target.with_suffix(".wav.part").exists()
    finally:
        server.shutdown()
        server.server_close()


async def test_music_page_compose_new_producer_ui_instrumental_and_vocal() -> None:
    from studiowright.flow.page import FlowError
    from studiowright.music.page import MusicPage

    fake = _FakeProducerPage()
    mp = MusicPage(fake, None)  # type: ignore[arg-type]
    req = MusicRequest.build(
        "Ancient Chinese guqin and bamboo flute underscore",
        model="lyria-4",
        bpm=74,
        length="1:45",
        seed=42,
        title="EP03 M1",
    )
    await mp.compose(req)
    assert fake.style_text == "Ancient Chinese guqin and bamboo flute underscore"
    assert fake.selected_model == "Lyria 4"
    assert fake.bpm == "74"
    assert fake.duration_s == "105"
    assert fake.seed == "42"
    assert fake.instrumental is True
    assert fake.has_style_chip is True
    assert fake.has_lyrics_chip is True
    assert "EP03 M1" in fake.chat_text

    # Vocal mode switching to Lyria 3.5
    fake_vocal = _FakeProducerPage()
    mp_vocal = MusicPage(fake_vocal, None)  # type: ignore[arg-type]
    req_vocal = MusicRequest.build("warm ballad", lyrics="[Verse]\nhello", model="lyria-3.5")
    await mp_vocal.compose(req_vocal)
    assert fake_vocal.selected_model == "Lyria 3.5"
    assert fake_vocal.instrumental is False
    assert fake_vocal.lyrics_text == "[Verse]\nhello"

    # Retired model fails explicitly with available models listed
    fake_retired = _FakeProducerPage(available_models=("Lyria 4", "Lyria 3.5"))
    mp_retired = MusicPage(fake_retired, None)  # type: ignore[arg-type]
    with pytest.raises(FlowError, match=r"Lyria 4.*Lyria 3\.5"):
        await mp_retired.compose(MusicRequest.build("test", model="lyria-3-pro"))

    # generate() clicks Send message when no legacy Generate button is present
    fake_gen = _FakeProducerPage()
    fake_gen.has_style_chip = True
    mp_gen = MusicPage(fake_gen, None)  # type: ignore[arg-type]
    from studiowright.music import page as page_mod

    orig_run = mp_gen._run
    async def fake_run(trigger, **kwargs):
        await trigger()
        return None
    mp_gen._run = fake_run  # type: ignore[method-assign]
    await mp_gen.generate(kinds=page_mod.SONG_KINDS)
    assert "click:send_message" in fake_gen.actions
    mp_gen._run = orig_run  # type: ignore[method-assign]


async def test_clear_draft_chips_clicks_hover_only_remove_button() -> None:
    from studiowright.music.page import MusicPage

    fake = _FakeProducerPage()
    fake.has_style_chip = True
    fake.has_lyrics_chip = True
    mp = MusicPage(fake, None)  # type: ignore[arg-type]
    await mp.clear_draft_chips()
    assert fake.has_style_chip is False
    assert fake.has_lyrics_chip is False


async def test_watch_reports_a_job_that_never_started() -> None:
    from studiowright.music.page import NotStarted, Watch

    with Watch(_QuietPage()) as watch, pytest.raises(NotStarted):  # type: ignore[arg-type]
        await watch.wait(timeout_s=10, min_clips=1, need_turn=True, start_s=0.5)
