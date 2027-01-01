"""On a real Neo4j, an edge that carries no copy of its ends is still read with them.

``add_edge`` stores only the properties it is given, so an edge it writes has no
``source_node_id`` / ``target_node_id``. Every read takes the ends from the nodes the edge
connects.

Runs when ``GRAPH_DATABASE_PROVIDER=neo4j`` is configured, against a disposable instance:
the adapter fixture wipes the graph.
"""

import pytest

from cognee.infrastructure.engine import DataPoint
from cognee.tests.integration.infrastructure.graph.conftest import _make_neo4j_adapter


class _Thing(DataPoint):
    name: str


READS = {
    "get_graph_data": lambda adapter, first_id, second_id: adapter.get_graph_data(),
    "get_neighborhood": lambda adapter, first_id, second_id: adapter.get_neighborhood([second_id]),
    "get_edges_between": lambda adapter, first_id, second_id: adapter.get_edges_between(
        [second_id], [first_id]
    ),
    "get_nodeset_subgraph": lambda adapter, first_id, second_id: adapter.get_nodeset_subgraph(
        _Thing, ["second"]
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("read", READS)
async def test_an_edge_without_endpoint_properties_is_read_with_its_ends(read):
    adapter = await _make_neo4j_adapter()
    try:
        first, second = _Thing(name="first"), _Thing(name="second")
        first_id, second_id = str(first.id), str(second.id)
        await adapter.add_nodes([first, second])
        await adapter.add_edge(first_id, second_id, "linked_to", {"note": "written by add_edge"})

        _nodes, edges = await READS[read](adapter, first_id, second_id)

        assert len(edges) == 1
        source, target, relationship_name, properties = edges[0]
        assert (source, target, relationship_name) == (first_id, second_id, "linked_to")
        assert "source_node_id" not in properties
        assert properties["note"] == "written by add_edge"
    finally:
        await adapter.close()
