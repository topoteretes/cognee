"""What a sync left waiting for the documents whose record was edited.

A connector document keeps its id when its record is edited: the sync adds nothing for it,
marks it as waiting for the new revision, and the next cognify builds that revision from
the staged row. These tests sync without cognifying, so they read what waits the way cognify
does (``pending_document_revisions``).
"""

from uuid import UUID

from cognee.modules.data.methods import get_datasets_by_name
from cognee.modules.users.methods import get_default_user
from cognee.tasks.ingestion.data_item import DataItem
from cognee.tasks.ingestion.pending_document_revisions import pending_document_revisions


async def waiting_revisions(dataset_name: str) -> dict[UUID, DataItem]:
    """The item that waits for each edited document of the dataset, by document id."""
    (dataset,) = await get_datasets_by_name(dataset_name, (await get_default_user()).id)
    waiting = await pending_document_revisions(dataset)
    assert all(revision.item is not None for revision in waiting), "a staged row is missing"
    return {revision.data_id: revision.item for revision in waiting}


async def waiting_by_external_id(dataset_name: str) -> dict[str, DataItem]:
    """``waiting_revisions`` by the external id of the record each item renders."""
    return {
        str(item.system_metadata["external_id"]): item
        for item in (await waiting_revisions(dataset_name)).values()
    }
