from collections.abc import Collection
from typing import Literal
from uuid import UUID

from sqlalchemy import func, or_, select

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.data.models import Data


async def get_dataset_data(
    dataset_id: UUID,
    limit: int | None = None,
    offset: int = 0,
    *,
    order_by: Literal["size", "created_at"] = "size",
    data_ids: Collection[UUID] | None = None,
    pending_pipeline: str | None = None,
) -> list[Data]:
    """Return a dataset's data rows (only those among ``data_ids`` when given).

    ``pending_pipeline`` excludes rows already completed by that pipeline, in SQL.

    `limit` defaults to None -- every row -- because most callers here are
    internal pipeline code that genuinely needs the whole set (cognify,
    sync, the estimator, permission fan-out). The HTTP route is the caller
    that must not do that, and it passes a bounded limit of its own.
    """
    db_engine = get_relational_engine()

    # Pipelines retain largest-first batching. HTTP listings opt into the
    # timestamp order covered by ix_data_dataset_created.
    if order_by == "created_at":
        ordering = Data.created_at.desc().nullslast()
    elif order_by == "size":
        ordering = Data.data_size.desc()
    else:
        raise ValueError(f"Unsupported dataset data ordering: {order_by}")
    query = select(Data).filter(Data.dataset_id == dataset_id)
    if data_ids is not None:
        query = query.filter(Data.id.in_(list(data_ids)))
    query = query.order_by(ordering, Data.id)

    if pending_pipeline is not None:
        query = query.where(pending_data_condition(dataset_id, pending_pipeline))

    if offset:
        query = query.offset(offset)
    if limit is not None:
        query = query.limit(limit)

    async with db_engine.get_async_session() as session:
        result = await session.execute(query)

        data = list(result.scalars().all())

        return data


async def count_dataset_data(dataset_id: UUID) -> int:
    """Count a dataset's data rows without fetching them.

    Callers that only need "how many documents" -- dataset list badges,
    upload/ingest polling -- used to read len() off the full row set, which
    on a large dataset meant transferring tens of megabytes to produce one
    integer. This is served by the existing dataset_id index instead.
    """
    db_engine = get_relational_engine()

    async with db_engine.get_async_session() as session:
        result = await session.execute(
            select(func.count()).select_from(Data).filter(Data.dataset_id == dataset_id)
        )

        return result.scalar_one()


async def count_datasets_data(dataset_ids: list[UUID]) -> dict[UUID, int]:
    """Count the data rows of several datasets in one query; a dataset without rows maps to 0.

    For callers that need many counts at once, where a ``count_dataset_data``
    call per dataset would cost a round trip each.
    """
    db_engine = get_relational_engine()

    async with db_engine.get_async_session() as session:
        result = await session.execute(
            select(Data.dataset_id, func.count())
            .where(Data.dataset_id.in_(dataset_ids))
            .group_by(Data.dataset_id)
        )
        counts = {dataset_id: count for dataset_id, count in result.all()}

    return {dataset_id: counts.get(dataset_id, 0) for dataset_id in dataset_ids}


def pending_data_condition(dataset_id: UUID, pipeline_name: str):
    """SQL equivalent of is_data_item_completed, including legacy/dict slots.

    COALESCE is required: SQL NULL must mean pending, not UNKNOWN (and omitted).
    Keep completed rows out of Python instead of loading the entire corpus before
    the incremental runner skips them. The dataset predicate remains the caller's.
    """
    from cognee.modules.pipelines.models.DataItemStatus import DataItemStatus

    slot = Data.pipeline_status[pipeline_name][str(dataset_id)]
    completed = DataItemStatus.DATA_ITEM_PROCESSING_COMPLETED.value
    return ~or_(
        func.coalesce(slot.as_string() == completed, False),
        func.coalesce(slot["status"].as_string() == completed, False),
    )
