from collections.abc import Iterable
from uuid import UUID

from sqlalchemy import select

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.data.models import DatasetConfiguration


async def get_dataset_configurations(
    dataset_ids: Iterable[UUID],
) -> dict[UUID, DatasetConfiguration]:
    """The saved configuration of each of ``dataset_ids`` that has one, by dataset id.

    A dataset's configuration holds the graph schema and the extraction prompt
    stored for it (``PUT /datasets/{dataset_id}/schema``). A dataset nothing was
    stored for has no row and is absent from the result.
    """
    dataset_ids = list(dataset_ids)
    if not dataset_ids:
        return {}
    async with get_relational_engine().get_async_session() as session:
        rows = await session.scalars(
            select(DatasetConfiguration).where(DatasetConfiguration.dataset_id.in_(dataset_ids))
        )
        return {row.dataset_id: row for row in rows}
