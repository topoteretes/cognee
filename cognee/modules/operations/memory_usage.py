"""Memory usage, aggregated from the operation records in ``pipeline_runs``.

``get_memory_usage`` answers "who used memory, for what, and what did it cost":
calls, failures, latency and tokens per operation, user, dataset and day. It
reads the single row each operation writes: ``remember``, ``recall``,
``search``, ``forget``, ``improve``, ``delete``, the prunes and every other
``record_operation`` caller, and each data source sync
(``integration_sync_progress``). It aggregates in the database, so a long
window costs one grouped query.
"""

from datetime import datetime
from uuid import UUID

from sqlalchemy import ColumnElement, Float, case, cast, func, select

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.pipelines.models import OperationOutcome, PipelineRun

from .run_visibility import visible_runs


def top_level_operations(since: datetime, until: datetime) -> ColumnElement[bool]:
    """Operation records started in ``[since, until)`` that no other run launched.

    A ``remember`` launches pipelines and an ``improve`` whose tokens already
    chain into its own row, so only rows without a parent are counted: summing
    across levels would count the same work twice.
    """
    return (
        PipelineRun.operation_name.is_not(None)
        & PipelineRun.pipeline_name.is_(None)
        & PipelineRun.parent_operation_id.is_(None)
        & (PipelineRun.started_at >= since)
        & (PipelineRun.started_at < until)
    )


def duration_seconds(dialect_name: str) -> ColumnElement[float]:
    """How long a row's operation ran, in the database's own date arithmetic."""
    if dialect_name == "sqlite":
        started, ended = (
            func.julianday(PipelineRun.started_at),
            func.julianday(PipelineRun.ended_at),
        )
        return (ended - started) * 86400.0
    # Postgres gives the epoch of an interval as numeric; the reports are JSON.
    return cast(func.extract("epoch", PipelineRun.ended_at - PipelineRun.started_at), Float)


def utc_day(dialect_name: str) -> ColumnElement:
    """The UTC day a row's operation started on.

    SQLite stores the UTC time as written. Postgres reads a timestamptz in the
    session's time zone, which is not UTC on every database.
    """
    if dialect_name == "sqlite":
        return func.date(PipelineRun.started_at)
    return func.date(func.timezone("UTC", PipelineRun.started_at))


def _count_outcome(outcome: OperationOutcome) -> ColumnElement[int]:
    return func.sum(case((PipelineRun.outcome == outcome.value, 1), else_=0))


async def get_memory_usage(
    user_id: UUID, since: datetime, until: datetime, dataset_id: UUID | None = None
) -> list[dict]:
    """Memory operations in ``[since, until)``, one entry per day, operation, user and dataset.

    Covers the rows ``user_id`` may read (``visible_runs``). Each entry has:

    - ``day`` (str, ``YYYY-MM-DD`` in UTC), ``operation``, ``user_id``,
      ``dataset_id`` (None for a call that named no single dataset).
    - ``calls``, and of those ``succeeded``, ``failed`` and ``noop`` (the call
      ran and found nothing to do; neither a success nor a failure).
    - ``duration_seconds_total`` and ``duration_seconds_max``. A background
      launch counts the time to accept the work, not the work.
    - ``tokens_in``, ``tokens_out``, ``embedding_tokens``: None when no call in
      the entry measured them, as opposed to a measured zero.
    """
    visibility, _ = await visible_runs(user_id, dataset_id)
    db_engine = get_relational_engine()
    dialect_name = db_engine.engine.dialect.name
    duration = duration_seconds(dialect_name)
    day = utc_day(dialect_name)
    groups = (day, PipelineRun.operation_name, PipelineRun.user_id, PipelineRun.dataset_id)

    statement = (
        select(
            day.label("day"),
            PipelineRun.operation_name,
            PipelineRun.user_id,
            PipelineRun.dataset_id,
            func.count().label("calls"),
            _count_outcome(OperationOutcome.SUCCEEDED).label("succeeded"),
            _count_outcome(OperationOutcome.FAILED).label("failed"),
            _count_outcome(OperationOutcome.NOOP).label("noop"),
            func.sum(duration).label("duration_seconds_total"),
            func.max(duration).label("duration_seconds_max"),
            func.sum(PipelineRun.tokens_in).label("tokens_in"),
            func.sum(PipelineRun.tokens_out).label("tokens_out"),
            func.sum(PipelineRun.embedding_tokens).label("embedding_tokens"),
        )
        .where(visibility, top_level_operations(since, until))
        .group_by(*groups)
        .order_by(*groups)
    )

    async with db_engine.get_async_session() as session:
        rows = (await session.execute(statement)).all()

    return [
        {
            "day": str(row.day),
            "operation": row.operation_name,
            "user_id": str(row.user_id) if row.user_id else None,
            "dataset_id": str(row.dataset_id) if row.dataset_id else None,
            "calls": row.calls,
            "succeeded": row.succeeded,
            "failed": row.failed,
            "noop": row.noop,
            "duration_seconds_total": row.duration_seconds_total,
            "duration_seconds_max": row.duration_seconds_max,
            "tokens_in": row.tokens_in,
            "tokens_out": row.tokens_out,
            "embedding_tokens": row.embedding_tokens,
        }
        for row in rows
    ]
