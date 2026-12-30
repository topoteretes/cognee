from unittest.mock import AsyncMock

import pytest

pytest.importorskip("neo4j")

from cognee.infrastructure.databases.graph.neo4j_driver.adapter import Neo4jAdapter


def _adapter(*results):
    adapter = Neo4jAdapter.__new__(Neo4jAdapter)
    adapter.query = AsyncMock(side_effect=results)
    return adapter


def _edge(a, b):
    return {"a_eid": a, "b_eid": b, "type": "linked", "properties": {}}


def _node(eid, node_id):
    return {"eid": eid, "properties": {"id": node_id}}


@pytest.mark.asyncio
async def test_each_endpoint_is_fetched_once():
    adapter = _adapter(
        [_edge("e1", "e2"), _edge("e1", "e3"), _edge("e1", "e1")],
        [_node("e1", "hub"), _node("e2", "a"), _node("e3", "b")],
    )

    nodes, edges = await adapter.get_id_filtered_graph_data(["hub"])

    assert sorted(adapter.query.await_args.args[1]["node_eids"]) == ["e1", "e2", "e3"]
    assert sorted(node_id for node_id, _ in nodes) == ["a", "b", "hub"]
    assert [edge[:2] for edge in edges] == [("hub", "a"), ("hub", "b"), ("hub", "hub")]


@pytest.mark.asyncio
async def test_edge_with_deleted_endpoint_is_skipped():
    adapter = _adapter([_edge("e1", "e2")], [_node("e1", "hub")])

    assert await adapter.get_id_filtered_graph_data(["hub"]) == ([], [])


@pytest.mark.asyncio
async def test_no_edges_skips_node_query():
    adapter = _adapter([])

    assert await adapter.get_id_filtered_graph_data(["unknown"]) == ([], [])
    assert adapter.query.await_count == 1
