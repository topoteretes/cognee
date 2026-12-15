"""Writing a `Data` row's new content, and reading/stamping its cognify status.

These live beside the package's other ``Data`` accessors rather than in the
update API module: the row is this module's table, and a second writer for it
in the API layer is a place its owners would not think to look. ``StagedContent``
travels with them — leaving the type in ``api/v1/update`` would make this module
import from the API layer, which is the dependency direction the move exists to
correct.
"""

from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.data.models import Data

# The cognify pipeline's status key: an incremental update produces the same
# graph state cognify would, so it stamps the same slot — that is what stops a
# later cognify() redoing the document.
COGNIFY_PIPELINE_NAME = "cognify_pipeline"


def _completed_status():
    """DataItemStatus.DATA_ITEM_PROCESSING_COMPLETED, imported on use.

    The enum lives under ``cognee.modules.pipelines``, and the pipeline layer
    imports THIS package — so importing it at module scope closes a cycle that
    leaves ``data.methods`` half-initialised, at which point ``from
    cognee.modules.data.methods import <helper>`` silently binds the submodule
    instead of the function. Deferring the import keeps the dependency
    one-directional at import time.
    """
    from cognee.modules.pipelines.models.DataItemStatus import DataItemStatus

    return DataItemStatus.DATA_ITEM_PROCESSING_COMPLETED


def _stamp_cognify_completed(data_point: Data, dataset_id: UUID) -> None:
    """Stamp cognify completion on the row, keeping a completed stamp as it is.

    A completed stamp can record how the document was extracted (its extraction
    fingerprint). A chunk-level update runs only on a completed document and
    extracts with those same settings, so what the stamp records still holds.
    """
    from cognee.modules.pipelines.models.DataItemStatus import is_data_item_completed

    status_for_pipeline = data_point.pipeline_status.setdefault(COGNIFY_PIPELINE_NAME, {})
    if not is_data_item_completed(status_for_pipeline.get(str(dataset_id))):
        status_for_pipeline[str(dataset_id)] = _completed_status()


class StagedContent(BaseModel):
    """The new content, processed and stored — with the Data row untouched.

    Content-addressed storage writes are safe to make before anything is
    decided: until ``publish_updated_data`` flips the row, readers keep
    resolving the old file. Once the update is over, the files no row points
    at are removed: the old version's after a publish, the staged ones when
    the update did not publish.
    """

    name: str
    raw_data_location: str
    original_data_location: str
    extension: str
    mime_type: str
    original_extension: str
    original_mime_type: str
    loader_engine: str
    content_hash: str
    raw_content_hash: str
    data_size: int


async def publish_updated_data(
    data_id: UUID,
    dataset_id: UUID,
    staged: StagedContent,
    token_count: int,
) -> None:
    """The one-transaction publish: content, metadata, and status flip together.

    Everything readers can observe about the document — stored text location,
    hashes, size, token count, and the cognify-completed stamp — commits
    atomically. Any crash before this leaves the row entirely on the old
    version.
    """
    db_engine = get_relational_engine()
    async with db_engine.get_async_session() as session:
        data_point = (
            await session.execute(select(Data).filter(Data.id == data_id))
        ).scalar_one_or_none()
        if data_point is None:
            raise ValueError(f"data row {data_id} disappeared before publish")

        data_point.name = staged.name
        data_point.raw_data_location = staged.raw_data_location
        data_point.original_data_location = staged.original_data_location
        data_point.extension = staged.extension
        data_point.mime_type = staged.mime_type
        data_point.original_extension = staged.original_extension
        data_point.original_mime_type = staged.original_mime_type
        data_point.loader_engine = staged.loader_engine
        data_point.content_hash = staged.content_hash
        data_point.raw_content_hash = staged.raw_content_hash
        data_point.data_size = staged.data_size
        data_point.token_count = token_count
        _stamp_cognify_completed(data_point, dataset_id)

        await session.merge(data_point)
        await session.commit()


async def mark_data_processed(data_id: UUID, dataset_id: UUID) -> None:
    """Stamp cognify completion so a later cognify() doesn't redo the document."""
    db_engine = get_relational_engine()
    async with db_engine.get_async_session() as session:
        data_point = (
            await session.execute(select(Data).filter(Data.id == data_id))
        ).scalar_one_or_none()
        if data_point is None:
            return
        _stamp_cognify_completed(data_point, dataset_id)
        await session.merge(data_point)
        await session.commit()


async def reset_data_pipeline_status(
    data_id: UUID,
    dataset_id: UUID,
    pipeline_names: tuple[str, ...] | None = None,
) -> None:
    """Forget every pipeline's completion stamp for this document in this dataset.

    A pinned re-add then ingests the document again instead of skipping it as
    already added, and cognify processes it instead of skipping it as done.
    ``pipeline_names`` limits the reset to those pipelines' stamps.
    """
    db_engine = get_relational_engine()
    async with db_engine.get_async_session() as session:
        data_point = (
            await session.execute(select(Data).filter(Data.id == data_id))
        ).scalar_one_or_none()
        if data_point is None or not data_point.pipeline_status:
            return
        for pipeline_name, pipeline_status in data_point.pipeline_status.items():
            if pipeline_names is None or pipeline_name in pipeline_names:
                pipeline_status.pop(str(dataset_id), None)
        flag_modified(data_point, "pipeline_status")
        await session.merge(data_point)
        await session.commit()


async def is_data_processed(
    data_id: UUID, dataset_id: UUID, pipeline_name: str = COGNIFY_PIPELINE_NAME
) -> bool:
    """Whether ``pipeline_name``'s completion stamp (cognify's by default) is on the row."""
    db_engine = get_relational_engine()
    async with db_engine.get_async_session() as session:
        data_point = (
            await session.execute(select(Data).filter(Data.id == data_id))
        ).scalar_one_or_none()
        if data_point is None:
            return False
        # Same deferred import as _completed_status, same cycle reason.
        from cognee.modules.pipelines.models.DataItemStatus import is_data_item_completed

        status = (data_point.pipeline_status or {}).get(pipeline_name) or {}
        return is_data_item_completed(status.get(str(dataset_id)))


async def record_on_completion_stamps(
    data_ids: list[UUID], dataset_id: UUID, pipeline_name: str, fields: dict
) -> None:
    """Record ``fields`` on the completion stamps ``pipeline_name`` left on these rows
    in the dataset. A row the pipeline has not completed is left as it is."""
    from cognee.modules.pipelines.models.DataItemStatus import (
        completed_stamp,
        is_data_item_completed,
    )

    if not data_ids:
        return
    async with get_relational_engine().get_async_session() as session:
        rows = (await session.execute(select(Data).filter(Data.id.in_(data_ids)))).scalars()
        for row in rows:
            slots = (row.pipeline_status or {}).get(pipeline_name) or {}
            slot = slots.get(str(dataset_id))
            if not is_data_item_completed(slot):
                continue
            recorded = (
                {k: v for k, v in slot.items() if k != "status"} if isinstance(slot, dict) else {}
            )
            slots[str(dataset_id)] = completed_stamp({**recorded, **fields})
            flag_modified(row, "pipeline_status")
        await session.commit()
