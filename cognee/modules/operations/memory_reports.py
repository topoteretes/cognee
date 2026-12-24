"""The three memory reports behind one call: usage, coverage and health.

Every surface that serves them (``cognee.memory.*``, the ``/api/v1/activity``
routes, the MCP tools) goes through ``memory_report``, so they agree on the
default window and on the shape of the answer.
"""

from datetime import datetime, timedelta, timezone
from typing import Literal
from uuid import UUID

MemoryReport = Literal["usage", "coverage", "health"]
DEFAULT_REPORT_WINDOW = timedelta(days=7)


def report_window(
    since: datetime | timedelta | None, until: datetime | None
) -> tuple[datetime, datetime]:
    """The ``[since, until)`` window of a report, both in UTC.

    ``until`` defaults to now. ``since`` is a moment, or a span back from
    ``until``; it defaults to ``DEFAULT_REPORT_WINDOW``. A moment with no
    offset is read as UTC.
    """
    until = in_utc(until) if until else datetime.now(timezone.utc)
    if since is None:
        since = DEFAULT_REPORT_WINDOW
    if isinstance(since, timedelta):
        return until - since, until
    return in_utc(since), until


def in_utc(moment: datetime) -> datetime:
    """A moment with no offset is UTC: SQLite returns the UTC times it stored without one."""
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment


def iso_utc(moment: datetime | None) -> str | None:
    """The ISO text of a stored time, with its offset on every database."""
    return in_utc(moment).isoformat() if moment else None


async def memory_report(
    report: MemoryReport,
    user_id: UUID,
    since: datetime | timedelta | None = None,
    until: datetime | None = None,
    dataset_id: UUID | None = None,
    stale_after: timedelta | None = None,
) -> dict:
    """One memory report over the rows ``user_id`` may read, with its window.

    - ``usage``: ``{"since", "until", "usage": [...]}`` (``get_memory_usage``).
    - ``coverage``: ``{"since", "until", ...}`` (``get_memory_coverage``).
    - ``health``: ``{"since", "until", ...}`` (``get_memory_health``);
      ``stale_after`` is the age past which a data source's last sync is
      reported as stale, and applies to this report only.
    """
    from .memory_coverage import get_memory_coverage
    from .memory_health import get_memory_health
    from .memory_usage import get_memory_usage

    since, until = report_window(since, until)
    window = {"since": since.isoformat(), "until": until.isoformat()}
    if report == "usage":
        return {**window, "usage": await get_memory_usage(user_id, since, until, dataset_id)}
    if report == "coverage":
        return {**window, **await get_memory_coverage(user_id, since, until, dataset_id)}
    return {**window, **await get_memory_health(user_id, since, until, dataset_id, stale_after)}
