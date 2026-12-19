"""Ladybug ``get_nodeset_subgraph`` must return directed edges without reversing or duplicating them."""

import pytest

from cognee.modules.engine.models import NodeSet


@pytest.mark.asyncio
async def test_get_nodeset_subgraph_preserves_edge_direction_without_duplicates(tmp_path):
    pytest.importorskip("ladybug")
    from cognee.infrastructure.databases.graph.ladybug.adapter import LadybugAdapter

    adapter = LadybugAdapter(db_path=str(tmp_path / "nodeset_direction.lbug"))
    try:
        for node_id, node_type in [("team", "NodeSet"), ("alice", "Entity"), ("bob", "Entity")]:
            await adapter.query(
                "CREATE (:Node {id: $id, name: $id, type: $t, properties: '{}'})",
                {"id": node_id, "t": node_type},
            )
        for source, target, relation in [
            ("alice", "team", "belongs_to_set"),
            ("bob", "team", "belongs_to_set"),
            ("alice", "bob", "manages"),
        ]:
            await adapter.query(
                "MATCH (a:Node {id: $s}), (b:Node {id: $t}) "
                "CREATE (a)-[:EDGE {relationship_name: $r, properties: '{}'}]->(b)",
                {"s": source, "t": target, "r": relation},
            )

        _nodes, edges = await adapter.get_nodeset_subgraph(NodeSet, ["team"])
        manages = [(s, t, r) for s, t, r, _ in edges if r == "manages"]

        assert manages == [("alice", "bob", "manages")]
    finally:
        await adapter.close()
