"""Remove the edge-text vector collection, which search no longer reads.

Earlier releases embedded the text of every edge into ``EdgeType_relationship_name``.
Search now ranks edges by the vectors of their ends, so the collection is dead
weight: often the largest one of a dataset. This drops it from the dataset's vector
store, whatever the store is, through ``delete_collection`` (a missing collection is
no error there).

``delete_collection`` is optional for a vector adapter. A store whose adapter does
not have it keeps the collection: nothing reads or writes it any more, so that costs
its size and nothing else, and it is not a reason to fail the upgrade.

There is no way back: the vectors could only be made again by embedding every edge
text, so the entry has no ``down``.
"""

from cognee.modules.migrations.migration import MigrationContext
from cognee.shared.logging_utils import get_logger

logger = get_logger("migration.remove_edge_text_vectors")

_FROZEN_EDGE_TEXT_COLLECTION = "EdgeType_relationship_name"


async def migrate(context: MigrationContext) -> None:
    try:
        await context.vector_engine.delete_collection(_FROZEN_EDGE_TEXT_COLLECTION)
    except NotImplementedError:
        logger.warning(
            "%s cannot drop a collection, so %s stays in the vector store. Nothing reads "
            "or writes it any more; it can be deleted by hand.",
            type(context.vector_engine).__name__,
            _FROZEN_EDGE_TEXT_COLLECTION,
        )
