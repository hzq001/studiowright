"""Structured Flow errors, deterministic exit codes, charge tracking, and JSON error payloads."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any, Literal

from studiowright.flow.options import OptionError
from studiowright.pacing import CoolingDown

Charged = Literal["no", "maybe", "yes"]
NextAction = Literal["retry", "retry_after", "reconcile", "reauth", "fix_input", "none"]


class FlowError(RuntimeError):
    """Flow did not do what was asked."""

    exit_code: int = 1
    default_charged: Charged = "maybe"
    default_next_action: NextAction = "reconcile"

    def __init__(
        self,
        message: str = "",
        *,
        charged: Charged | None = None,
        next_action: NextAction | None = None,
        exit_code: int | None = None,
        retry_after: float | None = None,
        quoted: int | None = None,
        max_credits: int | None = None,
        media_ids: Sequence[str] | None = None,
        job_id: str | None = None,
        screenshot: str | None = None,
        expected_bytes: int | None = None,
        actual_bytes: int | None = None,
        media_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.charged: Charged = charged if charged is not None else self.default_charged
        self.next_action: NextAction = (
            next_action if next_action is not None else self.default_next_action
        )
        if exit_code is not None:
            self.exit_code = exit_code
        self.retry_after = retry_after
        self.quoted = quoted
        self.max_credits = max_credits
        self.media_ids: list[str] = list(media_ids) if media_ids else []
        self.job_id = job_id
        self.screenshot = screenshot
        self.expected_bytes = expected_bytes
        self.actual_bytes = actual_bytes
        self.media_id = media_id


class UnusualActivity(FlowError):
    """Flow refused with an unusual-activity error; the profile must cool down."""

    exit_code = 10
    default_charged = "no"
    default_next_action = "retry_after"


class AuthRequired(FlowError):
    """Flow session is missing or expired; user needs to re-authenticate."""

    exit_code = 12
    default_charged = "no"
    default_next_action = "reauth"


class GenerationRefused(FlowError):
    """Flow refused the generation, e.g. for its content policy."""

    exit_code = 21
    default_charged = "no"
    default_next_action = "fix_input"


class UiDriftError(FlowError):
    """Flow's UI selector, menu, or overlay state changed unexpectedly."""

    exit_code = 23
    default_charged = "no"
    default_next_action = "retry"


class DownloadIntegrityError(FlowError):
    """Downloaded media bytes failed size or container sanity verification."""

    exit_code = 24
    default_charged = "yes"
    default_next_action = "reconcile"


class SubmitTimeout(FlowError):
    """A submitted generation did not complete within the wait timeout."""

    exit_code = 30
    default_charged = "maybe"
    default_next_action = "reconcile"


class InsufficientCredits(FlowError):
    """Flow indicates the account does not have enough credits for this generation."""

    exit_code = 44
    default_charged = "no"
    default_next_action = "none"


class CreditCapExceeded(FlowError):
    """Flow's credit quote was unreadable or exceeded the caller's --max-credits cap."""

    exit_code = 45
    default_charged = "no"
    default_next_action = "fix_input"


class UpscaleRefused(FlowError):
    """Flow refused to upscale a download; ``unusual`` triggers an upscale pause."""

    exit_code = 21
    default_charged = "no"
    default_next_action = "fix_input"

    def __init__(self, message: str, unusual: bool) -> None:
        super().__init__(
            message,
            exit_code=10 if unusual else 21,
            charged="no",
            next_action="retry_after" if unusual else "fix_input",
        )
        self.unusual = unusual


class PartialUpload(FlowError):
    """Some files of an upload finished and some did not."""

    exit_code = 1
    default_charged = "no"
    default_next_action = "retry"

    def __init__(self, message: str, results: list[Any]) -> None:
        super().__init__(message)
        self.results = results


class AssetNotFound(FlowError):
    """The requested media id or job id is not available."""

    exit_code = 11
    default_charged = "no"
    default_next_action = "fix_input"


class nothing_submitted:
    """Mark any :class:`FlowError` raised before submission as uncharged (``charged='no'``)."""

    def __init__(self, sent: Callable[[], bool] | None = None) -> None:
        self._sent = sent

    def __enter__(self) -> None:
        return None

    def __exit__(self, _type: object, exc: BaseException | None, _tb: object) -> None:
        if isinstance(exc, FlowError) and not (self._sent is not None and self._sent()):
            exc.charged = "no"
            if exc.next_action == "reconcile":
                exc.next_action = "retry"


def _error_details(exc: BaseException) -> dict[str, Any]:
    """Normalize any domain/CLI exception into structured error metadata."""
    message = str(exc).strip() or type(exc).__name__
    if isinstance(exc, FlowError):
        info: dict[str, Any] = {
            "error_type": type(exc).__name__,
            "message": message,
            "exit_code": int(exc.exit_code),
            "charged": exc.charged,
            "next_action": exc.next_action,
        }
        optional_fields = (
            "retry_after",
            "quoted",
            "max_credits",
            "media_ids",
            "job_id",
            "screenshot",
            "expected_bytes",
            "actual_bytes",
            "media_id",
        )
        for name in optional_fields:
            value = getattr(exc, name, None)
            if value is not None and value != []:
                info[name] = value
        return info
    if isinstance(exc, CoolingDown):
        return {
            "error_type": type(exc).__name__,
            "message": message,
            "exit_code": 10,
            "charged": "no",
            "next_action": "retry_after",
            "retry_after": max(0.0, round(exc.until - time.time(), 1)),
        }
    if isinstance(exc, OptionError | FileNotFoundError | ValueError):
        return {
            "error_type": type(exc).__name__,
            "message": message,
            "exit_code": 11,
            "charged": "no",
            "next_action": "fix_input",
        }
    return {
        "error_type": type(exc).__name__,
        "message": message,
        "exit_code": 1,
        "charged": "maybe",
        "next_action": "retry",
    }


def exit_code_for(exc: BaseException) -> int:
    """Deterministic CLI process exit code for an exception."""
    return int(_error_details(exc)["exit_code"])


def error_payload(exc: BaseException) -> dict[str, Any]:
    """Build machine-readable ``--json`` error payload for stdout emission."""
    return {"ok": False, "error": _error_details(exc)}
