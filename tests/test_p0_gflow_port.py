"""Contract and unit tests for P0 gflow capabilities ported into StudioWright."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner

from studiowright import paths
from studiowright.cli import main
from studiowright.errors import (
    AuthRequired,
    CreditCapExceeded,
    DownloadIntegrityError,
    FlowError,
    GenerationRefused,
    InsufficientCredits,
    SubmitTimeout,
    UiDriftError,
    UnusualActivity,
    error_payload,
    exit_code_for,
    nothing_submitted,
)
from studiowright.flow import options as o
from studiowright.flow import replies
from studiowright.flow import selectors as s
from studiowright.flow.page import CARET_TO_END_JS, FlowPage
from studiowright.pacing import CoolingDown
from studiowright.store import Store
from studiowright.studio import ImageRequest, Studio, VideoRequest

PROJECT = "00000000-0000-4000-8000-000000000001"
MEDIA_1 = "11111111-1111-4111-8111-111111111111"
WORKFLOW_1 = "aaaaaaaa-0000-4000-8000-000000000001"


# --- P0-1: Real-time credits via nzlxg & multi-profile aggregation -------------


def test_nzlxg_credits_validates_strict_non_negative_int() -> None:
    assert replies.nzlxg_credits([629, None, 10]) == 629
    assert replies.nzlxg_credits([0]) == 0
    for bad in ([], None, "629", [True], [-1], ["629"], [None]):
        with pytest.raises(ValueError, match="nzlxg"):
            replies.nzlxg_credits(bad)


async def test_studio_flow_credits_reads_nzlxg_and_updates_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(paths.HOME_ENV, str(tmp_path))
    studio = Studio("acc1")
    studio._session = SimpleNamespace(find_page=lambda _: None)  # type: ignore[assignment]
    rpc_mock = AsyncMock(return_value=[629, None, None, None, None, 629])
    monkeypatch.setattr(studio, "_flow_rpc", rpc_mock)

    info = await studio.flow_credits()
    rpc_mock.assert_awaited_once_with("nzlxg", [], role="download")
    assert info["profile"] == "acc1"
    assert info["credits"] == 629
    assert info["source"] == "live"
    cached = json.loads(studio.store.get_setting("flow.credits.acc1") or "null")
    assert cached is not None and cached["credits"] == 629


def test_cli_credits_live_cached_and_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(paths.HOME_ENV, str(tmp_path))
    for prof, email in (("acc1", "one@example.com"), ("acc2", "two@example.com")):
        prefs = tmp_path / "profiles" / prof / "Default"
        prefs.mkdir(parents=True)
        (prefs / "Preferences").write_text(
            json.dumps({"account_info": [{"email": email}]}), encoding="utf-8"
        )
    Store().set_setting("flow.credits.acc1", json.dumps({"credits": 500, "at": time.time()}))

    # --cached reads offline without starting Studio Chrome.
    cached_res = CliRunner().invoke(
        main, ["--profile", "acc1", "credits", "--cached", "--no-music", "--json"]
    )
    assert cached_res.exit_code == 0, cached_res.output
    cached_json = json.loads(cached_res.stdout)
    assert cached_json["flow"]["credits"] == 500
    assert cached_json["flow"]["source"] == "cached"

    # Live read via mocked Studio.flow_credits.
    async def fake_flow_credits(self: Studio) -> dict[str, object]:
        if self.profile == "acc2":
            raise AuthRequired("profile acc2 not signed in")
        return {"profile": self.profile, "credits": 629, "source": "live", "at": 1000.0}

    monkeypatch.setattr(Studio, "__aenter__", AsyncMock(side_effect=lambda *a: None))
    monkeypatch.setattr(Studio, "__aexit__", AsyncMock(return_value=None))

    async def aenter_self(self: Studio) -> Studio:
        return self

    monkeypatch.setattr(Studio, "__aenter__", aenter_self)
    monkeypatch.setattr(Studio, "flow_credits", fake_flow_credits)

    live_res = CliRunner().invoke(main, ["--profile", "acc1", "credits", "--no-music", "--json"])
    assert live_res.exit_code == 0, live_res.output
    live_json = json.loads(live_res.stdout)
    assert live_json["flow"]["credits"] == 629
    assert live_json["flow"]["source"] == "live"

    all_res = CliRunner().invoke(main, ["credits", "--all", "--no-music", "--json"])
    assert all_res.exit_code == 0, all_res.output
    all_json = json.loads(all_res.stdout)
    assert all_json["status"] == "partial"
    assert all_json["total_credits"] == 629
    by_profile = {row["profile"]: row for row in all_json["profiles"]}
    assert by_profile["acc1"]["authenticated"] is True
    assert by_profile["acc1"]["credits"] == 629
    assert by_profile["acc2"]["authenticated"] is False
    assert by_profile["acc2"]["error_type"] == "AuthRequired"


# --- P0-2: Structured error model, exit codes & nothing_submitted -------------


def test_error_classification_and_exit_codes() -> None:
    cases: list[tuple[BaseException, int, str, str]] = [
        (CreditCapExceeded("too much", quoted=15, max_credits=10), 45, "no", "fix_input"),
        (InsufficientCredits("no credits"), 44, "no", "none"),
        (UnusualActivity("slow down"), 10, "no", "retry_after"),
        (CoolingDown(time.time() + 120), 10, "no", "retry_after"),
        (AuthRequired("login again"), 12, "no", "reauth"),
        (GenerationRefused("policy"), 21, "no", "fix_input"),
        (UiDriftError("selector missing"), 23, "no", "retry"),
        (
            DownloadIntegrityError("bad size", expected_bytes=100, actual_bytes=12),
            24,
            "yes",
            "reconcile",
        ),
        (SubmitTimeout("timed out", media_ids=[MEDIA_1]), 30, "maybe", "reconcile"),
        (o.OptionError("bad aspect"), 11, "no", "fix_input"),
        (FileNotFoundError("missing.png"), 11, "no", "fix_input"),
        (ValueError("bad input"), 11, "no", "fix_input"),
    ]
    for exc, expected_code, expected_charged, expected_action in cases:
        assert exit_code_for(exc) == expected_code
        payload = error_payload(exc)
        assert payload["ok"] is False
        err = payload["error"]
        assert err["exit_code"] == expected_code
        assert err["charged"] == expected_charged
        assert err["next_action"] == expected_action


def test_nothing_submitted_marks_unsent_errors_not_charged() -> None:
    err = FlowError("boom before submit")
    with pytest.raises(FlowError), nothing_submitted():
        raise err
    assert err.charged == "no"
    assert err.next_action == "retry"

    sent_err = FlowError("boom after submit")
    with pytest.raises(FlowError), nothing_submitted(sent=lambda: True):
        raise sent_err
    assert sent_err.charged == "maybe"
    assert sent_err.next_action == "reconcile"


def test_cli_json_error_envelope_and_deterministic_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(paths.HOME_ENV, str(tmp_path))

    async def aenter_self(self: Studio) -> Studio:
        return self

    monkeypatch.setattr(Studio, "__aenter__", aenter_self)
    monkeypatch.setattr(Studio, "__aexit__", AsyncMock(return_value=None))
    monkeypatch.setattr(
        Studio,
        "video",
        AsyncMock(side_effect=CreditCapExceeded("too pricey", quoted=15, max_credits=10)),
    )

    res_json = CliRunner().invoke(main, ["video", "--max-credits", "10", "--json", "test"])
    assert res_json.exit_code == 45
    parsed = json.loads(res_json.stdout)
    assert parsed["ok"] is False
    assert parsed["error"]["error_type"] == "CreditCapExceeded"
    assert parsed["error"]["charged"] == "no"
    assert parsed["error"]["quoted"] == 15
    assert parsed["error"]["max_credits"] == 10

    res_plain = CliRunner().invoke(main, ["video", "--max-credits", "10", "test"])
    assert res_plain.exit_code == 45
    assert "too pricey" in res_plain.output


# --- P0-3: Flow DOM drift fixes & pre-submit guardrails -----------------------


def test_selectors_cover_new_agent_mode_and_cookie_accept() -> None:
    assert "right_panel_close" in s.AGENT_PANEL_CLOSE
    assert "close" in s.AGENT_PANEL_CLOSE
    assert "flow-creative-agent-prompt-box" in s.AGENT_PANEL_CLOSE
    assert "flow-agent-mode-switch" in s.AGENT_CHIP_ON
    assert "agent-mode-chip" in s.AGENT_CHIP_ON
    assert s.COOKIE_ACCEPT == "button.glue-cookie-notification-bar__accept"


class _ButtonStub:
    def __init__(self, visible: bool = True, disabled: bool = False) -> None:
        self._visible = visible
        self._disabled = disabled
        self.clicks = 0
        self.first = self

    async def count(self) -> int:
        return 1 if self._visible else 0

    async def is_visible(self) -> bool:
        return self._visible

    async def is_disabled(self) -> bool:
        return self._disabled

    async def click(self) -> None:
        self.clicks += 1

    async def wait_for(self, **_: object) -> None:
        return None


async def test_clear_blockers_uses_cookie_accept_only_as_fallback() -> None:
    reject = _ButtonStub(visible=False)
    accept = _ButtonStub(visible=True)
    dialog = _ButtonStub(visible=False)
    mapping = {
        s.COOKIE_REJECT: reject,
        s.COOKIE_ACCEPT: accept,
        s.DIALOG_CLOSE: dialog,
    }
    page = SimpleNamespace(
        locator=lambda sel: mapping[sel],
        wait_for_timeout=AsyncMock(),
    )
    flow = FlowPage(page, PROJECT)  # type: ignore[arg-type]
    await flow.clear_blockers()
    assert reject.clicks == 0
    assert accept.clicks == 1


async def test_close_settings_pane_handles_stacked_overlays_and_raises_when_stuck() -> None:
    remaining = [2]

    class _OverlayLoc:
        async def count(self) -> int:
            return remaining[0]

    async def press(key: str) -> None:
        if key == "Escape" and remaining[0] > 0:
            remaining[0] -= 1

    page = SimpleNamespace(
        locator=lambda _sel: _OverlayLoc(),
        keyboard=SimpleNamespace(press=press),
        wait_for_timeout=AsyncMock(),
    )
    flow = FlowPage(page, PROJECT)  # type: ignore[arg-type]
    await flow.close_settings_pane(strict=True)
    assert remaining[0] == 0

    remaining[0] = 3
    with pytest.raises(UiDriftError, match="overlay"):
        await flow.close_settings_pane(strict=True)


async def test_model_picker_refuses_ambiguous_multiple_matches() -> None:
    menu_item_loc = SimpleNamespace(
        first=SimpleNamespace(wait_for=AsyncMock()),
        count=AsyncMock(return_value=2),
        click=AsyncMock(),
    )
    menu_entries = SimpleNamespace(filter=lambda **_kw: menu_item_loc)
    menu_entries.filter = lambda **_kw: SimpleNamespace(  # type: ignore[assignment]
        or_=lambda _other: menu_item_loc
    )
    button = SimpleNamespace(
        first=SimpleNamespace(inner_text=AsyncMock(return_value="Old Model"), click=AsyncMock())
    )
    pane = SimpleNamespace(locator=lambda _sel: button)
    pressed: list[str] = []
    page = SimpleNamespace(
        locator=lambda _sel: menu_entries,
        keyboard=SimpleNamespace(press=AsyncMock(side_effect=pressed.append)),
        wait_for_timeout=AsyncMock(),
    )
    flow = FlowPage(page, PROJECT)  # type: ignore[arg-type]
    with pytest.raises(UiDriftError, match="matched 2"):
        await flow._model(pane, "Omni 1.2")  # type: ignore[arg-type]
    assert pressed == ["Escape"]
    menu_item_loc.click.assert_not_awaited()


async def test_type_and_submit_uses_caret_js_and_raises_insufficient_credits() -> None:
    composer = _ButtonStub()
    submit = _ButtonStub(disabled=True)
    warning = _ButtonStub(visible=True)
    mapping = {
        s.COMPOSER: composer,
        s.SUBMIT: submit,
        s.CREDITS_WARNING: warning,
    }
    eval_calls: list[tuple[object, object]] = []
    pressed: list[str] = []

    async def evaluate(script: object, arg: object = None) -> None:
        eval_calls.append((script, arg))

    page = SimpleNamespace(
        locator=lambda sel: mapping[sel],
        evaluate=evaluate,
        keyboard=SimpleNamespace(
            press=AsyncMock(side_effect=pressed.append),
            insert_text=AsyncMock(),
        ),
    )
    flow = FlowPage(page, PROJECT)  # type: ignore[arg-type]
    with pytest.raises(InsufficientCredits):
        await flow._type_and_submit("hello")
    assert (CARET_TO_END_JS, s.COMPOSER) in eval_calls
    assert "Control+End" not in pressed


async def test_verify_attachments_blocks_mismatched_chips_before_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(paths.HOME_ENV, str(tmp_path))
    studio = Studio("test")
    studio._session = SimpleNamespace(find_page=lambda _: None)  # type: ignore[assignment]
    monkeypatch.setattr(studio, "_project", AsyncMock(return_value=PROJECT))
    monkeypatch.setattr(studio.governor, "wait_turn", AsyncMock())
    monkeypatch.setattr(studio, "_media_ids", AsyncMock(side_effect=[["s-id", "e-id"], []]))

    async def verify_fail(expected: int) -> None:
        raise UiDriftError(f"expected {expected} attachment(s), found 1")

    flow = SimpleNamespace(
        reset=AsyncMock(),
        set_start_frame=AsyncMock(),
        set_end_frame=AsyncMock(),
        attach_reference=AsyncMock(),
        apply_video_options=AsyncMock(return_value=15),
        read_credit_price=AsyncMock(return_value=15),
        verify_attachments=AsyncMock(side_effect=verify_fail),
        generate_video=AsyncMock(),
        credits_left=None,
    )
    monkeypatch.setattr(FlowPage, "open", AsyncMock(return_value=flow))

    req = VideoRequest("test", start="a.png", end="b.png", max_credits=20)
    with pytest.raises(UiDriftError) as exc_info:
        await studio.video(req)
    assert exc_info.value.charged == "no"
    flow.verify_attachments.assert_awaited_once_with(2)
    flow.generate_video.assert_not_awaited()


async def test_image_verify_attachments_before_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(paths.HOME_ENV, str(tmp_path))
    studio = Studio("test")
    studio._session = SimpleNamespace(find_page=lambda _: None)  # type: ignore[assignment]
    monkeypatch.setattr(studio, "_project", AsyncMock(return_value=PROJECT))
    monkeypatch.setattr(studio.governor, "wait_turn", AsyncMock())
    monkeypatch.setattr(studio, "_media_ids", AsyncMock(return_value=["ref-id"]))

    flow = SimpleNamespace(
        reset=AsyncMock(),
        apply_image_options=AsyncMock(),
        attach_reference=AsyncMock(),
        verify_attachments=AsyncMock(side_effect=UiDriftError("chip lost")),
        generate_images=AsyncMock(),
    )
    monkeypatch.setattr(FlowPage, "open", AsyncMock(return_value=flow))

    req = ImageRequest("test", refs=["ref.png"])
    with pytest.raises(UiDriftError) as exc_info:
        await studio.image(req)
    assert exc_info.value.charged == "no"
    flow.verify_attachments.assert_awaited_once_with(1)
    flow.generate_images.assert_not_awaited()


# --- P0-4: size_bytes integrity, --no-download & sw jobs reconcile ----------


def test_video_records_extract_size_bytes_and_error_detail() -> None:
    details = [None] * 14
    details[8] = [4, [9001, "Prompt violated policy"]]
    details[10] = "https://flow-content.google/image/poster"
    details[13] = 4096
    payload = [
        [
            MEDIA_1,
            PROJECT,
            WORKFLOW_1,
            None,
            None,
            details,
            None,
            [[None] * 8 + [f"https://flow-content.google/video/{MEDIA_1}?Sig=x"]],
        ]
    ]
    records = replies.video_records(payload, PROJECT)
    assert len(records) == 1
    rec = records[0]
    assert rec.size_bytes == 4096
    assert rec.error_code == 9001
    assert rec.error_message == "Prompt violated policy"
    assert rec.failure_detail == "Flow error 9001: Prompt violated policy"


async def test_flow_download_checks_size_and_rejects_html_or_mismatch(tmp_path: Path) -> None:
    mp4_bytes = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64
    responses = [
        SimpleNamespace(status=200, body=AsyncMock(return_value=b"<html>error</html>")),
        SimpleNamespace(status=200, body=AsyncMock(return_value=mp4_bytes)),
        SimpleNamespace(status=200, body=AsyncMock(return_value=mp4_bytes)),
    ]

    async def get(_url: str) -> SimpleNamespace:
        return responses.pop(0)

    page = SimpleNamespace(context=SimpleNamespace(request=SimpleNamespace(get=get)))
    flow = FlowPage(page, PROJECT)  # type: ignore[arg-type]

    bad_html = tmp_path / "bad.mp4"
    with pytest.raises(DownloadIntegrityError):
        await flow.download("https://cdn/v.mp4", bad_html, expected_bytes=len(mp4_bytes))
    assert not bad_html.exists()

    bad_len = tmp_path / "wrong_len.mp4"
    with pytest.raises(DownloadIntegrityError):
        await flow.download("https://cdn/v.mp4", bad_len, expected_bytes=9999)
    assert not bad_len.exists()

    good_mp4 = tmp_path / "good.mp4"
    saved = await flow.download("https://cdn/v.mp4", good_mp4, expected_bytes=len(mp4_bytes))
    assert saved.read_bytes() == mp4_bytes


async def test_video_no_download_skips_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studiowright.flow.page import VideoClip

    monkeypatch.setenv(paths.HOME_ENV, str(tmp_path))
    studio = Studio("test")
    studio._session = SimpleNamespace(find_page=lambda _: None)  # type: ignore[assignment]
    monkeypatch.setattr(studio, "_project", AsyncMock(return_value=PROJECT))
    monkeypatch.setattr(studio.governor, "wait_turn", AsyncMock())
    monkeypatch.setattr(
        studio, "_download_all", AsyncMock(side_effect=AssertionError("downloaded"))
    )

    flow = SimpleNamespace(
        reset=AsyncMock(),
        apply_video_options=AsyncMock(return_value=15),
        generate_video=AsyncMock(
            return_value=[VideoClip(MEDIA_1, "https://cdn/v.mp4", None, WORKFLOW_1, 2048)]
        ),
        credits_left=614,
    )
    monkeypatch.setattr(FlowPage, "open", AsyncMock(return_value=flow))

    req = VideoRequest("test", download=False)
    result = await studio.video(req)
    assert result["stage"] == "generated"
    assert result["media_ids"] == [MEDIA_1]
    assert result["files"] == []


async def test_reconcile_job_covers_done_running_failed_and_no_media_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(paths.HOME_ENV, str(tmp_path))
    studio = Studio("test")
    studio._session = SimpleNamespace(find_page=lambda _: None)  # type: ignore[assignment]

    # Scenario A: done with signed URL + size_bytes -> download & finalize job.
    job_done = studio.store.create_job("video", "test", PROJECT, {"prompt": "p"})
    studio._progress(job_done, "submitted", [MEDIA_1])
    rec_done = replies.VideoRecord(
        WORKFLOW_1, MEDIA_1, replies.STATUS_DONE, f"https://cdn/{MEDIA_1}", None, size_bytes=72
    )
    flow_a = SimpleNamespace(
        project_id=PROJECT,
        edit_view_clip=AsyncMock(
            return_value={"urls": {"video": f"https://cdn/{MEDIA_1}"}, "record": rec_done}
        ),
        download=AsyncMock(side_effect=lambda _u, p, **_k: p.write_bytes(b"ok") or p),
        page=SimpleNamespace(goto=AsyncMock()),
        url=f"https://flow.google.com/project/{PROJECT}",
    )
    monkeypatch.setattr(FlowPage, "open", AsyncMock(return_value=flow_a))
    res_a = await studio.reconcile_job(job_done, out_dir=tmp_path)
    assert res_a["status"] == "done"
    assert res_a["ready"] is True
    assert res_a["reconciled"] is True
    assert studio.store.job(job_done)["status"] == "done"  # type: ignore[index]

    # Scenario B: still running remotely -> no resubmit, ready=False.
    job_run = studio.store.create_job("video", "test", PROJECT, {"prompt": "p"})
    studio._progress(job_run, "submitted", [MEDIA_1])
    rec_run = replies.VideoRecord(WORKFLOW_1, MEDIA_1, replies.STATUS_RUNNING, None, None)
    flow_b = SimpleNamespace(
        edit_view_clip=AsyncMock(return_value={"urls": {}, "record": rec_run}),
        page=SimpleNamespace(goto=AsyncMock()),
        url=f"https://flow.google.com/project/{PROJECT}",
    )
    monkeypatch.setattr(FlowPage, "open", AsyncMock(return_value=flow_b))
    res_b = await studio.reconcile_job(job_run, out_dir=tmp_path)
    assert res_b["status"] == "running"
    assert res_b["ready"] is False

    # Scenario C: remote terminal failure -> marks job failed with error detail.
    job_fail = studio.store.create_job("video", "test", PROJECT, {"prompt": "p"})
    studio._progress(job_fail, "submitted", [MEDIA_1])
    rec_fail = replies.VideoRecord(
        WORKFLOW_1, MEDIA_1, 4, None, None, error_code=501, error_message="unsafe prompt"
    )
    flow_c = SimpleNamespace(
        edit_view_clip=AsyncMock(return_value={"urls": {}, "record": rec_fail}),
        page=SimpleNamespace(goto=AsyncMock()),
        url=f"https://flow.google.com/project/{PROJECT}",
    )
    monkeypatch.setattr(FlowPage, "open", AsyncMock(return_value=flow_c))
    res_c = await studio.reconcile_job(job_fail, out_dir=tmp_path)
    assert res_c["status"] == "failed"
    assert "unsafe prompt" in res_c["error"]
    assert studio.store.job(job_fail)["status"] == "failed"  # type: ignore[index]

    # Scenario D: interrupted before media_ids -> read-only candidate listing.
    job_empty = studio.store.create_job("video", "test", PROJECT, {"prompt": "p"})
    flow_d = SimpleNamespace(
        list_media=AsyncMock(
            return_value=[replies.MediaItem(MEDIA_1, "video", "p", created=time.time())]
        ),
        page=SimpleNamespace(goto=AsyncMock()),
        url=f"https://flow.google.com/project/{PROJECT}",
    )
    monkeypatch.setattr(FlowPage, "open", AsyncMock(return_value=flow_d))
    res_d = await studio.reconcile_job(job_empty, out_dir=tmp_path)
    assert res_d["reconciled"] is False
    assert res_d["media_ids"] == []
    assert [c["media_id"] for c in res_d["candidates"]] == [MEDIA_1]


async def test_edit_view_clip_falls_back_to_zzl0ze_record_and_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from studiowright.flow import batchexecute as be

    details = [None] * 14
    details[8] = [replies.STATUS_DONE]
    details[13] = 2698540
    zzl0ze_payload = [
        None,
        [
            [
                WORKFLOW_1,
                None,
                None,
                ["clip.mp4", [1795760352, 0], None, None, MEDIA_1, "g1"],
                PROJECT,
            ]
        ],
        [[MEDIA_1, PROJECT, WORKFLOW_1, None, None, details, None, [None, [1280, 720]]]],
    ]

    class FakeWatch:
        def __init__(self, page: object, rpcs: object) -> None:
            _ = page
            assert replies.STATUS_DONE == 3
            assert "Zzl0ze" in rpcs  # type: ignore[operator]
            assert "as29s" in rpcs  # type: ignore[operator]
            self.bodies = [("Zzl0ze", 200, json.dumps(zzl0ze_payload))]

        async def __aenter__(self) -> FakeWatch:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def wait(self, _seconds: float) -> bool:
            return False

    monkeypatch.setattr("studiowright.flow.page.ReplyWatch", FakeWatch)
    monkeypatch.setattr(be, "parse_reply", lambda text, _rpc: json.loads(text))
    page = SimpleNamespace(goto=AsyncMock())
    flow = FlowPage(page, PROJECT)  # type: ignore[arg-type]

    info = await flow.edit_view_clip(MEDIA_1)
    assert info["urls"] == {}
    assert info["kind"] == "video"
    assert info["record"] is not None
    assert info["record"].status == replies.STATUS_DONE
    assert info["record"].size_bytes == 2698540


def test_verify_media_file_enforces_size_and_mp4_header(tmp_path: Path) -> None:
    from studiowright.flow.page import verify_media_file

    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"<html>bad</html>")
    with pytest.raises(DownloadIntegrityError):
        verify_media_file(bad, expected_bytes=16, expect_mp4=True, media_id=MEDIA_1)
    assert not bad.exists()

    wrong_size = tmp_path / "short.mp4"
    mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
    wrong_size.write_bytes(mp4)
    with pytest.raises(DownloadIntegrityError):
        verify_media_file(wrong_size, expected_bytes=999, expect_mp4=True, media_id=MEDIA_1)
    assert not wrong_size.exists()

    good = tmp_path / "good.mp4"
    good.write_bytes(mp4)
    verify_media_file(good, expected_bytes=len(mp4), expect_mp4=True, media_id=MEDIA_1)
    assert good.exists()


async def test_download_and_reconcile_use_download_original_when_urls_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(paths.HOME_ENV, str(tmp_path))
    studio = Studio("test")
    studio._session = SimpleNamespace(find_page=lambda _: None)  # type: ignore[assignment]
    monkeypatch.setattr(studio, "_project", AsyncMock(return_value=PROJECT))

    mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64
    rec = replies.VideoRecord(
        WORKFLOW_1, MEDIA_1, replies.STATUS_DONE, None, None, size_bytes=len(mp4)
    )

    async def fake_download_original(
        _item_id: str,
        folder: Path,
        *,
        kind: str = "video",
        expected_bytes: int | None = None,
        timeout_s: float = 120,
        back: bool = False,
    ) -> Path:
        _ = timeout_s, back
        assert kind == "video"
        assert expected_bytes == len(mp4)
        out_file = folder / f"original_{MEDIA_1}.mp4"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(mp4)
        return out_file

    flow = SimpleNamespace(
        project_id=PROJECT,
        edit_view_clip=AsyncMock(
            return_value={"urls": {}, "record": rec, "kind": "video"}
        ),
        download_original=AsyncMock(side_effect=fake_download_original),
        page=SimpleNamespace(goto=AsyncMock()),
        url=f"https://flow.google.com/project/{PROJECT}",
    )
    monkeypatch.setattr(FlowPage, "open", AsyncMock(return_value=flow))

    dl_res = await studio.download([MEDIA_1], project=PROJECT, out_dir=tmp_path)
    assert len(dl_res["files"]) == 1
    assert Path(dl_res["files"][0]).read_bytes() == mp4

    job_id = studio.store.create_job("video", "test", PROJECT, {"prompt": "p"})
    studio._progress(job_id, "submitted", [MEDIA_1])
    rec_res = await studio.reconcile_job(job_id, out_dir=tmp_path)
    assert rec_res["status"] == "done"
    assert rec_res["ready"] is True
    assert rec_res["reconciled"] is True
    assert Path(rec_res["files"][0]).read_bytes() == mp4
    assert studio.store.job(job_id)["status"] == "done"  # type: ignore[index]


async def test_doctor_edit_view_accepts_zzl0ze_record_without_as29s_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from studiowright.doctor import FAIL, Doctor, check_project_page
    from studiowright.flow import options as o

    pane = _FakePaneStub = SimpleNamespace(
        locator=lambda _sel: SimpleNamespace(
            first=SimpleNamespace(
                count=AsyncMock(return_value=1),
                is_visible=AsyncMock(return_value=True),
                inner_text=AsyncMock(return_value="Omni 1.1 Flash"),
                click=AsyncMock(),
                get_attribute=AsyncMock(return_value="true"),
                wait_for=AsyncMock(),
                all_inner_texts=AsyncMock(return_value=[]),
            ),
            filter=lambda **_kw: SimpleNamespace(
                first=SimpleNamespace(
                    count=AsyncMock(return_value=1),
                    get_attribute=AsyncMock(return_value="true"),
                    click=AsyncMock(),
                ),
                count=AsyncMock(return_value=1),
            ),
        )
    )
    _ = _FakePaneStub
    loc = SimpleNamespace(
        first=SimpleNamespace(
            wait_for=AsyncMock(),
            click=AsyncMock(),
            count=AsyncMock(return_value=1),
            inner_text=AsyncMock(return_value="note"),
        ),
        count=AsyncMock(return_value=1),
        nth=lambda _i: SimpleNamespace(
            locator=lambda _sel: SimpleNamespace(
                count=AsyncMock(return_value=1),
                first=SimpleNamespace(inner_text=AsyncMock(return_value=o.ImageModel.NANO_BANANA_2_1.label)),
            )
        ),
    )

    class PageStub:
        keyboard = SimpleNamespace(press=AsyncMock())

        def locator(self, _sel: str) -> SimpleNamespace:
            return loc

        async def wait_for_timeout(self, _ms: int) -> None:
            return None

        async def evaluate(self, _js: str, _arg: object = None) -> list[tuple[str, str, str]]:
            return [(MEDIA_1, "image", "tile")]

    monkeypatch.setattr("studiowright.doctor.ImageModel", [o.ImageModel.NANO_BANANA_2_1])
    monkeypatch.setattr("studiowright.doctor.VideoModel", [o.VideoModel.OMNI_FLASH])
    rec = replies.VideoRecord(WORKFLOW_1, MEDIA_1, None, None, None, size_bytes=649769)
    flow = SimpleNamespace(
        page=PageStub(),
        reset=AsyncMock(),
        reload=AsyncMock(),
        _settings_pane=AsyncMock(return_value=pane),
        _radio=AsyncMock(),
        apply_video_options=AsyncMock(return_value=12),
        _media_img=AsyncMock(
            return_value=SimpleNamespace(
                hover=AsyncMock(),
                locator=lambda _s: SimpleNamespace(
                    locator=lambda _s2: SimpleNamespace(first=SimpleNamespace(click=AsyncMock()))
                ),
            )
        ),
        list_media=AsyncMock(
            return_value=[replies.MediaItem(MEDIA_1, "image", "img", created=10.0)]
        ),
        edit_view_clip=AsyncMock(return_value={"urls": {}, "record": rec, "kind": "image"}),
    )
    doctor = Doctor()
    await check_project_page(doctor, flow)  # type: ignore[arg-type]
    edit_check = next(c for c in doctor.checks if c.name == "edit view")
    assert edit_check.status != FAIL
    assert "649769" in edit_check.detail
