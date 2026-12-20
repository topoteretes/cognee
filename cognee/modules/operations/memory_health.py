"""Memory health: whether memory is in a state to answer, and whether its data is fresh.

``get_memory_health`` reads three things: when each connected data source last
synced and how that sync ended, the memory state of each dataset and when it
was last built, and the store, build and improve runs that failed. Usage and
recall results are in ``memory_usage`` and ``memory_coverage``.
"""

from datetime import datetime, timedelta, timezone
from uuid import UUID

from sqlalchemy import distinct, func, select

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.cognify.memory_status import NON_GRAPH_PIPELINE_NAMES, get_memory_status
from cognee.modules.data.models import Dataset
from cognee.modules.integrations.models.IntegrationCredential import IntegrationCredential
from cognee.modules.integrations.sync_progress import (
    OPERATION_NAME as SYNC_OPERATION,
)
from cognee.modules.integrations.sync_progress import SyncProgress, get_latest_sync_progress
from cognee.modules.pipelines.models import OperationOutcome, PipelineRun, PipelineRunStatus
from cognee.modules.users.methods.get_visible_user_ids import get_visible_user_ids

from .recall_outcome import RECALL_OPERATION, SEARCH_OPERATION
from .run_visibility import visible_runs

# How a sync ends when it did not bring the source fully up to date.
_UNFINISHED_SYNC_STATES = ("failed", "partial", "blocked", "cancelled")


async def get_memory_health(
    user_id: UUID,
    since: datetime,
    until: datetime,
    dataset_id: UUID | None = None,
    stale_after: timedelta | None = None,
) -> dict:
    """The state of the data sources and datasets ``user_id`` may read, as of now.

    Returns:

    - ``status``: ``"ok"`` when no source has issues, no dataset's memory state
      is a failed one (``indexing_failed`` or ``extraction_failed``, the states
      that carry an error) and ``failed_runs`` is empty; otherwise ``"degraded"``.
    - ``checked_at``: when this was read (ISO, UTC).
    - ``sources``: every active integration connection of the caller and its
      agents, by provider then account. Each has ``connection_id``,
      ``provider``, ``account``, ``last_synced_at`` (the later of the time
      stamped on the connection and the end of a succeeded newest sync run),
      ``seconds_since_sync`` (None when it never synced), ``sync_status`` (the stored ``"ok"`` /
      ``"degraded"`` / None), ``latest_sync`` (None, or ``state``, ``phase``,
      ``reason``, ``started_at``, ``ended_at`` and ``dataset_id`` of its newest
      sync run) and ``issues``: ``never_synced``, ``sync_degraded``,
      ``sync_<state>[:<reason>]`` when the newest sync ended ``failed``,
      ``partial``, ``blocked`` or ``cancelled``, and ``stale`` when
      ``stale_after`` is given and the last sync is older than that or never
      happened. Without ``stale_after`` no age is called stale. With
      ``dataset_id``, only the sources whose newest sync wrote to that dataset.
    - ``datasets``: every dataset the caller can read (the one named by
      ``dataset_id`` when given), by name. Each has ``dataset_id``, ``name``,
      the fields of ``MemoryStatus.to_dict`` and ``last_built_at``, the time of
      the newest completed run that built it (None when none did; adding or
      indexing data is not a build).
    - ``failed_runs``: every failed run started in ``[since, until)`` that is
      not a recall, a search or a source sync (remember, improve, pipelines) per
      name and error class, with ``count`` and ``last_failed_at``.
    """
    visibility, readable = await visible_runs(user_id, dataset_id)
    checked_at = datetime.now(timezone.utc)

    connections = (
        select(IntegrationCredential)
        .where(
            IntegrationCredential.status == "active",
            IntegrationCredential.user_id.in_(await get_visible_user_ids(user_id)),
        )
        .order_by(
            IntegrationCredential.provider,
            IntegrationCredential.account_label,
            IntegrationCredential.id,
        )
    )
    readable_datasets = (
        select(Dataset.id, Dataset.name)
        .where(Dataset.id.in_(readable))
        .order_by(Dataset.name, Dataset.id)
    )
    last_built = (
        select(PipelineRun.dataset_id, func.max(PipelineRun.created_at).label("last_built_at"))
        .where(
            PipelineRun.dataset_id.in_(readable),
            # Adding or indexing data is not a build: the graph is not written yet.
            PipelineRun.pipeline_name.is_not(None),
            PipelineRun.pipeline_name.not_in(NON_GRAPH_PIPELINE_NAMES),
            PipelineRun.status == PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
        )
        .group_by(PipelineRun.dataset_id)
    )
    name = func.coalesce(PipelineRun.pipeline_name, PipelineRun.operation_name)
    run = PipelineRun.pipeline_run_id
    failed_runs = (
        select(
            name.label("name"),
            PipelineRun.error_class,
            func.count(distinct(run)).label("count"),
            func.max(PipelineRun.ended_at).label("last_failed_at"),
        )
        .where(
            visibility,
            PipelineRun.outcome == OperationOutcome.FAILED.value,
            # A pipeline row has no operation name, and NOT IN over NULL matches nothing.
            # Sync runs are left to ``sources``: a source's newest sync speaks for it,
            # so one that failed and has synced since does not keep memory degraded.
            PipelineRun.operation_name.is_(None)
            | PipelineRun.operation_name.not_in(
                (RECALL_OPERATION, SEARCH_OPERATION, SYNC_OPERATION)
            ),
            PipelineRun.started_at >= since,
            PipelineRun.started_at < until,
        )
        .group_by(name, PipelineRun.error_class)
        .order_by(func.count(distinct(run)).desc(), name, PipelineRun.error_class)
    )

    async with get_relational_engine().get_async_session() as session:
        credentials = (await session.execute(connections)).scalars().all()
        dataset_rows = (await session.execute(readable_datasets)).all()
        built_at = {
            row.dataset_id: row.last_built_at for row in (await session.execute(last_built)).all()
        }
        failed_run_rows = (await session.execute(failed_runs)).all()

    latest_syncs = await get_latest_sync_progress(credentials)
    sources = [
        _source(credential, latest_syncs.get(credential.id), checked_at, stale_after)
        for credential in credentials
        if dataset_id is None
        or (credential.id in latest_syncs and latest_syncs[credential.id].dataset_id == dataset_id)
    ]

    memory = await get_memory_status([row.id for row in dataset_rows])
    datasets = [
        {
            "dataset_id": str(row.id),
            "name": row.name,
            **memory[str(row.id)].to_dict(),
            "last_built_at": _iso(built_at.get(row.id)),
        }
        for row in dataset_rows
    ]

    healthy = (
        not failed_run_rows
        and not any(source["issues"] for source in sources)
        and not any(memory[str(row.id)].is_failure for row in dataset_rows)
    )
    return {
        "status": "ok" if healthy else "degraded",
        "checked_at": checked_at.isoformat(),
        "sources": sources,
        "datasets": datasets,
        "failed_runs": [
            {
                "name": row.name,
                "error_class": row.error_class,
                "count": row.count,
                "last_failed_at": _iso(row.last_failed_at),
            }
            for row in failed_run_rows
        ],
    }


def _source(
    credential: IntegrationCredential,
    latest_sync: SyncProgress | None,
    checked_at: datetime,
    stale_after: timedelta | None,
) -> dict:
    """One connection's freshness, and what is wrong with it."""
    # Two records say when a connection synced: the stamp on its row, which only
    # the shared ingestion path writes, and its sync runs, which every connector
    # writes. The later of the stamp and a succeeded newest run is the last sync.
    synced = [_in_utc(credential.last_synced_at)]
    if latest_sync is not None and latest_sync.state == "succeeded":
        synced.append(_in_utc(latest_sync.ended_at))
    last_synced_at = max((moment for moment in synced if moment), default=None)
    age = checked_at - last_synced_at if last_synced_at else None

    issues = []
    if last_synced_at is None:
        issues.append("never_synced")
    if credential.sync_status == "degraded":
        issues.append("sync_degraded")
    if latest_sync is not None and latest_sync.state in _UNFINISHED_SYNC_STATES:
        reason = f":{latest_sync.reason}" if latest_sync.reason else ""
        issues.append(f"sync_{latest_sync.state}{reason}")
    if stale_after is not None and (age is None or age > stale_after):
        issues.append("stale")

    return {
        "connection_id": str(credential.id),
        "provider": credential.provider,
        "account": credential.account_label,
        "last_synced_at": _iso(last_synced_at),
        "seconds_since_sync": age.total_seconds() if age is not None else None,
        "sync_status": credential.sync_status,
        "latest_sync": latest_sync
        and {
            "state": latest_sync.state,
            "phase": latest_sync.phase,
            "reason": latest_sync.reason,
            "started_at": _iso(latest_sync.started_at),
            "ended_at": _iso(latest_sync.ended_at),
            "dataset_id": str(latest_sync.dataset_id) if latest_sync.dataset_id else None,
        },
        "issues": issues,
    }


def _in_utc(moment: datetime | None) -> datetime | None:
    """SQLite returns the UTC times it stored without their offset."""
    if moment is None or moment.tzinfo is not None:
        return moment
    return moment.replace(tzinfo=timezone.utc)


def _iso(moment: datetime | None) -> str | None:
    moment = _in_utc(moment)
    return moment.isoformat() if moment else None
