"""One closed set of reasons an integration sync fails or stops, and one function that picks it.

Every connector counts its own ``failed_*`` keys and the host classifiers turn a raised error
into one of them. That says what happened inside one connector; it does not say what the owner
of the connection can do about it. ``FailureReason`` is that answer, the same nine values for
every integration, and ``failure_reason`` reads a counts dictionary and returns one of them.

``FailureReason`` is not ``SyncReason``. ``SyncReason`` describes the run (``incomplete``,
``provider_error``) and stored progress rows are validated against it, so its values do not
change here.

The function reads count keys only. It never reads an exception message, which can quote a
credential-bearing URL. A connector that writes a new ``failed_*`` key needs one row in
``_KEYS_BY_REASON``; until it has one the key reads as ``internal``, and a unit test fails.
"""

from collections.abc import Mapping
from typing import Final, Literal, get_args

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
"""The nine reasons, in the order ``failure_reason`` prefers them.

- ``reconnect``: the owner must connect again (token refused, scope missing, wrong account).
- ``access_blocked``: the provider refuses the access and the owner must unblock it (a
  channel the app cannot read, another process holding the same bot).
- ``selection_gone``: something the owner selected no longer exists at the provider (a
  folder, a team, a channel).
- ``limit_reached``: a hard limit stopped the work and the owner must narrow the selection.
- ``item_unreadable``: one item could not be read this time and stays unread until the item
  or the environment changes.
- ``provider_unavailable``: the provider failed or answered something unusable; nothing is
  asked of the owner, and it may not clear on its own.
- ``rate_limited``: the provider's rate limit stopped the run; the next run continues.
- ``catching_up``: the run's own budget ended it; the next run continues.
- ``internal``: not classified, or a defect on our side.
"""

FAILURE_REASONS: Final[tuple[str, ...]] = get_args(FailureReason)

# One entry per ``failed_*`` key a connector or host classifier writes, found by reading each
# connector's own documentation and code (the draft technical document keeps the source of
# every row). ``failed_not_found`` is written by the Cloud pod, not by an SDK connector.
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
        "failed_channel_access",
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
        "failed_export_too_large",
    ),
    "item_unreadable": (
        "failed_thread_unreadable",
        "failed_message_fetch",
        "failed_content_extraction",
        "failed_unreadable",
        "failed_read",
    ),
    "provider_unavailable": (
        "failed_unavailable",
        "failed_provider",
        "failed_listing",
        "failed_retry",
        "failed_deletion_check",
    ),
    "rate_limited": ("failed_rate_limit",),
    "catching_up": ("failed_budget",),
    "internal": (
        "failed_ingestion",
        "failed_unexpected",
        "failed_error",
        "failed_state",
        "failed_response",
        "failed_calendar_sync",
        "failed_loader_unavailable",
    ),
}


def _reason_by_key() -> dict[str, FailureReason]:
    table: dict[str, FailureReason] = {}
    for reason, keys in _KEYS_BY_REASON.items():
        for key in keys:
            if key in table:
                raise ValueError(f"{key} maps to both {table[key]} and {reason}")
            table[key] = reason
    return table


_REASON_BY_KEY: Final[dict[str, FailureReason]] = _reason_by_key()


def failure_reason(counts: Mapping[str, int]) -> FailureReason | None:
    """The one reason a sync's counts give, or ``None`` when nothing failed.

    Only ``failed_*`` keys with a value above zero count. When several are present the first
    reason in ``FAILURE_REASONS`` wins, so a broken item is reported before a wait. A positive
    ``failed_*`` key that has no row gives ``internal``, and so does a positive plain
    ``failed`` count with no keyed failure. It never raises: it runs while a sync is being
    reported, and reporting does not change the outcome of the sync.
    """
    found = {
        _REASON_BY_KEY.get(key, "internal")
        for key, value in counts.items()
        if key.startswith("failed_") and value and value > 0
    }
    if not found and counts.get("failed", 0) > 0:
        found = {"internal"}
    return next((reason for reason in FAILURE_REASONS if reason in found), None)
