"""One closed set of reasons an integration sync fails or stops, and the function that picks it.

``failure_reason`` reads a counts dictionary and returns a ``FailureReason``, the same for
every integration. It reads count keys only, never an exception message, which can quote a
credential-bearing URL. A ``failed_*`` key with no row reads as ``internal`` and is logged.
``FailureReason`` is not ``SyncReason``, whose stored values do not change.
"""

from collections.abc import Mapping
from typing import Final, Literal, get_args

from cognee.shared.logging_utils import get_logger

logger = get_logger("integrations_failure_reasons")

FailureReason = Literal[
    "reconnect",
    "access_blocked",
    "selection_gone",
    "limit_reached",
    "item_unreadable",
    "provider_unavailable",
    "rate_limited",
    "catching_up",
    "internal",
]
"""The nine reasons, in the order ``failure_reason`` prefers them. Each one's meaning is in
``docs/integration-sync-progress.md``, under "Failure reasons"."""

FAILURE_REASONS: Final[tuple[FailureReason, ...]] = get_args(FailureReason)

# One entry per ``failed_*`` key a connector or host classifier writes. ``failed_not_found`` is
# written by the Cloud pod, not by an SDK connector.
_KEYS_BY_REASON: Final[dict[FailureReason, tuple[str, ...]]] = {
    "reconnect": (
        "failed_auth",
        "failed_reconnect",
        "failed_missing_scope",
        "failed_account",
        "failed_bot_mismatch",
    ),
    "access_blocked": (
        "failed_access",
        "failed_conflict",
    ),
    "selection_gone": (
        "failed_team_not_found",
        "failed_folder_gone",
        "failed_folder_not_found",
        "failed_not_found",
        "failed_channel_unavailable",
    ),
    "limit_reached": (
        "failed_cap",
        "failed_day_too_large",
    ),
    "item_unreadable": (
        "failed_thread_unreadable",
        "failed_content_extraction",
        "failed_export_too_large",
        "failed_unreadable",
        "failed_read",
    ),
    "provider_unavailable": (
        "failed_unavailable",
        "failed_provider",
        "failed_listing",
        "failed_retry",
        "failed_deletion_check",
        "failed_channel_access",
        "failed_response",
    ),
    "rate_limited": ("failed_rate_limit",),
    "catching_up": ("failed_budget",),
    "internal": (
        "failed_ingestion",
        "failed_unexpected",
        "failed_error",
        "failed_state",
        "failed_message_fetch",
        "failed_calendar_sync",
        "failed_loader_unavailable",
    ),
}


def _build_reason_by_key() -> dict[str, FailureReason]:
    table: dict[str, FailureReason] = {}
    for reason, keys in _KEYS_BY_REASON.items():
        for key in keys:
            if key in table:
                raise ValueError(f"{key} maps to both {table[key]} and {reason}")
            table[key] = reason
    return table


_REASON_BY_KEY: Final[dict[str, FailureReason]] = _build_reason_by_key()


def failure_reason(counts: Mapping[str, int]) -> FailureReason | None:
    """The one reason a sync's counts give, or ``None`` when nothing failed.

    Only ``failed_*`` keys with a value above zero count. When several are present the first
    reason in ``FAILURE_REASONS`` wins, so a broken item is reported before a wait. A positive
    ``failed_*`` key that has no row gives ``internal``, and so does a positive plain
    ``failed`` count with no keyed failure. Only the unlisted key is logged, as one warning.
    The counts are integers: a value that cannot be compared with 0, such as ``None`` or a
    string, raises ``TypeError`` where it is read.
    """
    keys = [key for key, value in counts.items() if key.startswith("failed_") and value > 0]
    # A failed renewal still counts as failed_auth. Only ask for a reconnect
    # when at least one of the failed grants was actually refused.
    if "failed_auth" in keys and counts.get("retryable_auth") == counts["failed_auth"]:
        keys.remove("failed_auth")
        keys.append("failed_unavailable")
    unlisted = sorted(key for key in keys if key not in _REASON_BY_KEY)
    if unlisted:
        logger.warning("No failure reason row for %s; read as internal", unlisted)
    found = {_REASON_BY_KEY.get(key, "internal") for key in keys}
    if not found and counts.get("failed", 0) > 0:
        found = {"internal"}
    return next((reason for reason in FAILURE_REASONS if reason in found), None)
