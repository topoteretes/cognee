"""Neo4j reads an edge's ends from the nodes it connects.

``source_node_id`` and ``target_node_id`` on an edge are a copy that only ``add_edges``
stamps. An edge written another way (``add_edge``, an import, plain Cypher) has none, and
a read that took its ends from those properties raised ``KeyError`` on it.
"""

from unittest.mock import AsyncMock

import pytest

pytest.importorskip("neo4j")

from cognee.infrastructure.databases.graph.neo4j_driver.adapter import Neo4jAdapter
from cognee.infrastructure.engine import DataPoint

NODES = [
    {"id": "chunk", "properties": {"id": "chunk"}},
    {"id": "document", "properties": {"id": "document"}},
]
# What the store returns for an edge that carries no copy of its ends.
EDGE = {"source": "chunk", "target": "document", "type": "is_part_of", "properties": {}}
EXPECTED_EDGES = [("chunk", "document", "is_part_of", {})]


class _Thing(DataPoint):
    name: str


def _adapter(*query_results) -> Neo4jAdapter:
    adapter = Neo4jAdapter("bolt://unused", graph_database_allow_anonymous=True, driver=object())
    adapter.query = AsyncMock(side_effect=list(query_results))
    return adapter


def _edge_query(adapter: Neo4jAdapter, position: int) -> str:
    return adapter.query.await_args_list[position].args[0]


@pytest.mark.asyncio
async def test_get_graph_data_reads_ends_from_the_connected_nodes():
    adapter = _adapter(NODES, [EDGE])

    _nodes, edges = await adapter.get_graph_data()

    assert edges == EXPECTED_EDGES
    assert "n.id AS source, m.id AS target" in _edge_query(adapter, 1)


@pytest.mark.asyncio
async def test_get_neighborhood_reads_ends_from_the_connected_nodes():
    adapter = _adapter([{"nid": "chunk"}], NODES, [EDGE])

    _nodes, edges = await adapter.get_neighborhood(["document"])

    assert edges == EXPECTED_EDGES
    assert "n.id AS source, m.id AS target" in _edge_query(adapter, 2)


@pytest.mark.asyncio
async def test_get_edges_between_reads_ends_from_the_connected_nodes():
    adapter = _adapter([EDGE], NODES)

    nodes, edges = await adapter.get_edges_between(["chunk"], ["document"])

    assert edges == EXPECTED_EDGES
    assert [node_id for node_id, _ in nodes] == ["chunk", "document"]
    assert "n.id AS source, m.id AS target" in _edge_query(adapter, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("operator", ["OR", "AND"])
async def test_get_nodeset_subgraph_reads_ends_from_the_connected_nodes(operator):
    adapter = _adapter([{"rawNodes": NODES, "rawRels": [EDGE]}])

    _nodes, edges = await adapter.get_nodeset_subgraph(_Thing, ["chunk"], operator)

    assert edges == EXPECTED_EDGES
    query = _edge_query(adapter, 0)
    assert "source: startNode(r).id" in query
    assert "target: endNode(r).id" in query
