"""Write edge-text vectors the way earlier releases did, for tests of legacy data.

Earlier releases embedded every distinct edge text (an edge's ``edge_text``, else its
relationship name) into the ``EdgeType_relationship_name`` collection. Nothing writes
that collection any more; a test that builds a dataset in that format writes the rows
with this, so it can check that deletes still remove them.
"""

from collections import Counter

from cognee.modules.graph.models.EdgeType import EdgeType
from cognee.modules.graph.utils.prepare_edges_for_storage import get_edge_retrieval_text
from cognee.tasks.storage.index_data_points import index_data_points


async def index_legacy_edge_texts(edges: list[tuple]) -> None:
    """Write one ``EdgeType`` vector per distinct edge text of ``edges``
    (``(source, target, relationship_name, properties)`` tuples)."""
    edge_texts = Counter(
        text
        for edge in edges
        if (text := get_edge_retrieval_text((edge[3] or {}).get("edge_text"), edge[2]))
    )
    await index_data_points(
        [
            EdgeType(relationship_name=text, number_of_edges=count)
            for text, count in edge_texts.items()
        ]
    )
