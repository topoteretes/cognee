"""Remove the edge-text vector collection, which search no longer reads.

Earlier releases embedded the text of every edge into ``EdgeType_relationship_name``.
Search now ranks edges by the vectors of their ends, so the collection is dead
weight: often the largest one of a dataset. This drops it from the dataset's vector
store, whatever the store is, through ``delete_collection`` (a missing collection is
no error there).

There is no way back: the vectors could only be made again by embedding every edge
text, so the entry has no ``down``.
"""

from cognee.modules.migrations.migration import MigrationContext

_FROZEN_EDGE_TEXT_COLLECTION = "EdgeType_relationship_name"


async def migrate(context: MigrationContext) -> None:
    await context.vector_engine.delete_collection(_FROZEN_EDGE_TEXT_COLLECTION)
