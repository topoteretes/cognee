"""``cognee.memory.usage``, ``coverage`` and ``health``: how memory is doing.

Three reports over what memory already records, for whoever has to answer
"what is this costing", "is it answering" and "is it up to date":

- ``usage``: calls, failures, latency and tokens per day, operation, user and
  dataset.
- ``coverage``: how often recall and search found stored memory, why the others
  missed, and which questions keep missing or being asked again.
- ``health``: whether memory is in a state to answer: when each data source
  last synced and what is wrong with it, the state of each dataset, and the
  runs that failed.

Under ``cognee.serve()`` each call is answered by the remote instance.
"""

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Optional, cast
from uuid import UUID

from cognee.modules.operations.memory_reports import MemoryReport, memory_report, report_window

if TYPE_CHECKING:
    from cognee.modules.users.models import User


async def _report(
    report: MemoryReport,
    since: datetime | timedelta | None,
    until: datetime | None,
    dataset: UUID | str | None,
    user: Optional["User"],
    stale_after: timedelta | None = None,
) -> dict:
    from cognee.api.v1.serve.state import get_remote_client

    since, until = report_window(since, until)

    client = get_remote_client()
    if client is not None:
        return await client.get_memory_report(report, since, until, dataset, stale_after)

    from cognee.modules.data.methods import get_authorized_existing_datasets
    from cognee.modules.users.methods import get_default_user

    if user is None:
        user = await get_default_user()
    dataset_id: UUID | None = None
    if dataset is not None:
        # A name resolves among the caller's own datasets; one that is missing
        # or unreadable raises instead of reporting on everything.
        named = cast("list[str] | list[UUID]", [dataset])
        (found,) = await get_authorized_existing_datasets(named, "read", user, strict=True)
        dataset_id = cast(UUID, found.id)
    return await memory_report(report, cast(UUID, user.id), since, until, dataset_id, stale_after)


async def usage(
    since: datetime | timedelta | None = None,
    until: datetime | None = None,
    dataset: UUID | str | None = None,
    user: Optional["User"] = None,
) -> dict:
    """How memory was used: calls, failures, latency and tokens.

    Args:
        since: Start of the window, or a span back from ``until``
            (``timedelta(days=30)``). Defaults to the last seven days.
        until: End of the window, exclusive. Defaults to now.
        dataset: Report on one dataset, by id or by the name of a dataset you own.
        user: Whose view to report; the default user when omitted.

    Returns:
        ``{"since", "until", "usage": [...]}``, one entry per day, operation
        (``remember``, ``recall``, ``search``, ``forget``, ``improve``), user
        and dataset, each with ``calls``, ``succeeded``, ``failed``, ``noop``,
        ``duration_seconds_total``, ``duration_seconds_max``, ``tokens_in``,
        ``tokens_out`` and ``embedding_tokens``. What an operation launches
        (the pipelines and improve of a ``remember``) is counted in its entry.
    """
    return await _report("usage", since, until, dataset, user)


async def coverage(
    since: datetime | timedelta | None = None,
    until: datetime | None = None,
    dataset: UUID | str | None = None,
    user: Optional["User"] = None,
) -> dict:
    """How much of what was asked memory could answer.

    Arguments as for ``usage``.

    Returns:
        ``{"since", "until", "recalls", "hits", "misses", "failed",
        "unmeasured", "hit_rate", "widened", "misses_by_cause",
        "failed_by_error", "questions"}``. A hit returned stored memory.
        ``misses_by_cause`` names why the others did not (``no_match``, or the
        memory state recall reported instead of searching, such as
        ``build_failed``). ``questions`` lists what missed or was asked again,
        and whether a later call answered it; only your own and your agents'
        questions, and none where search history is off. Calls made before
        outcomes were recorded are ``unmeasured``.
    """
    return await _report("coverage", since, until, dataset, user)


async def health(
    since: datetime | timedelta | None = None,
    until: datetime | None = None,
    dataset: UUID | str | None = None,
    user: Optional["User"] = None,
    stale_after: timedelta | None = None,
) -> dict:
    """Whether memory is in a state to answer, and whether its data is fresh.

    Args:
        since, until, dataset, user: As for ``usage``; the window bounds the
            failed runs that are listed.
        stale_after: Report a data source as stale when its last sync is
            older than this. Without it no source is called stale; the age of
            its last sync is reported either way.

    Returns:
        ``{"since", "until", "checked_at", "status", "sources", "datasets",
        "failed_runs"}``. ``status`` is ``"ok"`` or ``"degraded"``. ``sources``
        has one entry per connected data source with ``last_synced_at``,
        ``seconds_since_sync``, its latest sync and ``issues``. ``datasets``
        has the memory state of each dataset and when it was last built.
        ``failed_runs`` are the remember, improve and pipeline runs that failed
        in the window, per name and error class.
    """
    return await _report("health", since, until, dataset, user, stale_after)
