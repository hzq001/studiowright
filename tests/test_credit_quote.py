"""Contract tests for locale-invariant credit quote reading and fail-closed budget capping."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from studiowright import paths
from studiowright.flow import selectors as s
from studiowright.flow.options import VideoMode, VideoOptions
from studiowright.flow.page import (
    FlowError,
    FlowPage,
    credit_price,
    enforce_credit_cap,
    parse_credit_label,
)
from studiowright.studio import Studio, VideoRequest

PROJECT = "00000000-0000-4000-8000-000000000001"


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("生成将消耗 15 个点数", 15),
        ("生成將消耗 15 個點數", 15),
        ("This will use 24 credits", 24),
        ("10 kredi", 10),
        ("15 クレジット", 15),
        ("15 크레딧", 15),
        ("", None),
        ("free", None),
        ("10 or 20 credits", None),
    ],
)
def test_parse_credit_label(label: str, expected: int | None) -> None:
    assert parse_credit_label(label) == expected


@pytest.mark.parametrize(
    ("pane_text", "expected"),
    [
        (
            "image\n图片\nvideocam\n视频\ncrop_free\n帧\n"
            "720p\n时长\n5 秒\nx1\n生成将消耗 15 个点数",
            15,
        ),
        ("生成將消耗 24 個點數", 24),
        ("12 个积分", 12),
        ("18 個積分", 18),
        ("15 クレジット", 15),
        ("15 크레딧", 15),
        ("x1 x2 x3 x4 Üretme işlemi için 4 kredi kullanılır", 4),
        ("4s 6s 8s 10s Generating will use 12 credits", 12),
        ("10 crédits", 10),
        ("10 créditos", 10),
        ("10 Kredite", 10),
        ("时长 5 秒 720p x1", None),
    ],
)
def test_credit_price_fallback_multilingual(pane_text: str, expected: int | None) -> None:
    assert credit_price(pane_text) == expected


def test_enforce_credit_cap_behaviors() -> None:
    assert enforce_credit_cap(15, None) == 15
    assert enforce_credit_cap(None, None) is None
    assert enforce_credit_cap(15, 15) == 15
    assert enforce_credit_cap(15, 30) == 15

    with pytest.raises(FlowError, match=r"24.*15.*nothing was submitted"):
        enforce_credit_cap(24, 15)

    with pytest.raises(FlowError, match=r"(?i)could not be read.*30.*nothing was submitted"):
        enforce_credit_cap(None, 30)


class _FakeLocator:
    def __init__(self, texts: Sequence[str] | None = None, *, count: int | None = None) -> None:
        self._texts = list(texts or ())
        self._count = len(self._texts) if count is None else count
        self._idx = 0

    @property
    def first(self) -> _FakeLocator:
        return self

    @property
    def last(self) -> _FakeLocator:
        return self

    async def count(self) -> int:
        return self._count

    async def inner_text(self, timeout: int | None = None) -> str:
        _ = timeout
        if not self._texts:
            return ""
        pos = min(self._idx, len(self._texts) - 1)
        self._idx += 1
        return self._texts[pos]


class _FakePane:
    def __init__(
        self,
        locators: dict[str, _FakeLocator] | None = None,
        *,
        pane_text: str = "",
    ) -> None:
        self._locators = locators or {}
        self._pane_text = pane_text

    def locator(self, selector: str) -> _FakeLocator:
        return self._locators.get(selector, _FakeLocator(count=0))

    async def inner_text(self) -> str:
        return self._pane_text


class _FakePage:
    def __init__(self) -> None:
        self.pressed: list[str] = []
        self.waits: list[int] = []
        self.keyboard = SimpleNamespace(press=self._press)

    async def _press(self, key: str) -> None:
        self.pressed.append(key)

    async def wait_for_timeout(self, ms: int) -> None:
        self.waits.append(ms)


async def test_read_credit_price_prefers_cost_component() -> None:
    page = _FakePage()
    flow = FlowPage(page, PROJECT)  # type: ignore[arg-type]
    pane = _FakePane({s.CREDIT_COST: _FakeLocator(["生成将消耗 15 个点数"])})
    assert await flow.read_credit_price(pane) == 15  # type: ignore[arg-type]
    assert page.pressed == []


async def test_read_credit_price_waits_for_delayed_render() -> None:
    page = _FakePage()
    flow = FlowPage(page, PROJECT)  # type: ignore[arg-type]
    pane = _FakePane({s.CREDIT_COST: _FakeLocator(["", "生成将消耗 24 个点数"])})
    assert await flow.read_credit_price(pane, settle_s=0.6) == 24  # type: ignore[arg-type]


async def test_read_credit_price_falls_back_to_pane_text() -> None:
    page = _FakePage()
    flow = FlowPage(page, PROJECT)  # type: ignore[arg-type]
    pane = _FakePane(
        {},
        pane_text="时长\n5 秒\n720p\nx1\n生成将消耗 18 个点数",
    )
    assert await flow.read_credit_price(pane, settle_s=0.05) == 18  # type: ignore[arg-type]


async def test_read_credit_price_without_pane_opens_and_closes_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = _FakePage()
    flow = FlowPage(page, PROJECT)  # type: ignore[arg-type]
    pane = _FakePane({s.CREDIT_COST: _FakeLocator(["生成将消耗 15 个点数"])})
    monkeypatch.setattr(flow, "_settings_pane", AsyncMock(return_value=pane))
    assert await flow.read_credit_price() == 15
    assert page.pressed == ["Escape"]
    assert page.waits == [200]


@pytest.fixture
def isolated_studio(tmp_path, monkeypatch: pytest.MonkeyPatch) -> Studio:
    monkeypatch.setenv(paths.HOME_ENV, str(tmp_path))
    studio = Studio("test")
    studio._session = SimpleNamespace(find_page=lambda _: None)  # type: ignore[assignment]
    monkeypatch.setattr(studio, "_project", AsyncMock(return_value=PROJECT))
    monkeypatch.setattr(studio.governor, "wait_turn", AsyncMock())
    return studio


async def test_studio_video_blocks_when_quote_is_unreadable(
    isolated_studio: Studio, monkeypatch: pytest.MonkeyPatch
) -> None:
    flow = SimpleNamespace(
        reset=AsyncMock(),
        apply_video_options=AsyncMock(return_value=None),
        set_start_frame=AsyncMock(),
        set_end_frame=AsyncMock(),
        attach_reference=AsyncMock(),
        read_credit_price=AsyncMock(return_value=None),
        generate_video=AsyncMock(),
        credits_left=None,
    )
    monkeypatch.setattr(FlowPage, "open", AsyncMock(return_value=flow))
    req = VideoRequest("test", max_credits=30)
    with pytest.raises(FlowError, match=r"could not be read"):
        await isolated_studio.video(req)
    flow.generate_video.assert_not_awaited()
    assert flow.reset.await_count >= 2


async def test_studio_video_blocks_when_quote_exceeds_max_credits(
    isolated_studio: Studio, monkeypatch: pytest.MonkeyPatch
) -> None:
    flow = SimpleNamespace(
        reset=AsyncMock(),
        apply_video_options=AsyncMock(return_value=15),
        set_start_frame=AsyncMock(),
        set_end_frame=AsyncMock(),
        attach_reference=AsyncMock(),
        read_credit_price=AsyncMock(return_value=15),
        generate_video=AsyncMock(),
        credits_left=None,
    )
    monkeypatch.setattr(FlowPage, "open", AsyncMock(return_value=flow))
    req = VideoRequest("test", max_credits=10)
    with pytest.raises(FlowError, match=r"15 credits.*limit of 10"):
        await isolated_studio.video(req)
    flow.generate_video.assert_not_awaited()
    assert flow.reset.await_count >= 2


async def test_studio_video_rechecks_quote_after_end_frame_or_ref(
    isolated_studio: Studio, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        isolated_studio,
        "_media_ids",
        AsyncMock(side_effect=[["start-id", "end-id"], []]),
    )
    flow = SimpleNamespace(
        reset=AsyncMock(),
        apply_video_options=AsyncMock(return_value=15),
        set_start_frame=AsyncMock(),
        set_end_frame=AsyncMock(),
        attach_reference=AsyncMock(),
        read_credit_price=AsyncMock(return_value=25),
        generate_video=AsyncMock(),
        credits_left=None,
    )
    monkeypatch.setattr(FlowPage, "open", AsyncMock(return_value=flow))
    req = VideoRequest("test", start="s.png", end="e.png", max_credits=20)
    with pytest.raises(FlowError, match=r"25 credits.*limit of 20"):
        await isolated_studio.video(req)
    flow.set_end_frame.assert_awaited_once_with("end-id")
    flow.read_credit_price.assert_awaited_once()
    flow.generate_video.assert_not_awaited()
    assert flow.reset.await_count >= 2


async def test_studio_video_rechecks_quote_after_ingredients_refs(
    isolated_studio: Studio, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        isolated_studio,
        "_media_ids",
        AsyncMock(side_effect=[[], ["ref-1"]]),
    )
    flow = SimpleNamespace(
        reset=AsyncMock(),
        apply_video_options=AsyncMock(return_value=15),
        set_start_frame=AsyncMock(),
        set_end_frame=AsyncMock(),
        attach_reference=AsyncMock(),
        read_credit_price=AsyncMock(return_value=25),
        generate_video=AsyncMock(),
        credits_left=None,
    )
    monkeypatch.setattr(FlowPage, "open", AsyncMock(return_value=flow))
    opts = VideoOptions.build(mode=VideoMode.INGREDIENTS)
    req = VideoRequest("test", options=opts, refs=["r.png"], max_credits=20)
    with pytest.raises(FlowError, match=r"25 credits.*limit of 20"):
        await isolated_studio.video(req)
    flow.attach_reference.assert_awaited_once_with("ref-1")
    flow.read_credit_price.assert_awaited_once()
    flow.generate_video.assert_not_awaited()
    assert flow.reset.await_count >= 2


async def test_studio_video_dry_run_returns_quote_without_submitting(
    isolated_studio: Studio, monkeypatch: pytest.MonkeyPatch
) -> None:
    flow = SimpleNamespace(
        reset=AsyncMock(),
        apply_video_options=AsyncMock(return_value=15),
        generate_video=AsyncMock(),
        credits_left=None,
    )
    monkeypatch.setattr(FlowPage, "open", AsyncMock(return_value=flow))
    req = VideoRequest("test", dry_run=True)
    result = await isolated_studio.video(req)
    assert result["credits"] == 15
    assert result["submitted"] is False
    flow.generate_video.assert_not_awaited()
