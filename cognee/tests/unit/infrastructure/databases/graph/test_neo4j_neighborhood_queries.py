"""Neo4j finds the nodes of a neighbourhood read through the id index.

The id index is on the base label, so a match that leaves the label out scans every node
of the graph. A caller that reads a graph a page at a time pays that scan on every page.
"""

from unittest.mock import AsyncMock

import pytest

pytest.importorskip("neo4j")

from cognee.infrastructure.databases.graph.neo4j_driver.adapter import BASE_LABEL, Neo4jAdapter


@pytest.mark.asyncio
@pytest.mark.parametrize("edge_types", [None, ["is_part_of"]])
async def test_every_id_lookup_of_a_neighborhood_read_carries_the_base_label(edge_types):
    adapter = Neo4jAdapter("bolt://unused", graph_database_allow_anonymous=True, driver=object())
    edge = {"source_node_id": "chunk", "target_node_id": "document"}
    adapter.query = AsyncMock(
        side_effect=[
            [{"nid": "chunk"}],
            [
                {"id": "document", "properties": {"id": "document", "type": "TextDocument"}},
                {"id": "chunk", "properties": {"id": "chunk", "type": "DocumentChunk"}},
            ],
            [{"source": "chunk", "target": "document", "properties": edge, "type": "is_part_of"}],
        ]
    )

    nodes, edges = await adapter.get_neighborhood(["document"], depth=1, edge_types=edge_types)

    reach, fetch_nodes, fetch_edges = [call.args[0] for call in adapter.query.await_args_list]
    labelled = f":`{BASE_LABEL}`"
    assert f"(seed{labelled})-[*1..1]-(neighbor)" in reach
    assert f"MATCH (n{labelled})" in fetch_nodes
    assert f"MATCH (n{labelled})-[r]->(m{labelled})" in fetch_edges
    # What the read returns is unchanged.
    assert [node_id for node_id, _ in nodes] == ["document", "chunk"]
    assert edges == [("chunk", "document", "is_part_of", edge)]
