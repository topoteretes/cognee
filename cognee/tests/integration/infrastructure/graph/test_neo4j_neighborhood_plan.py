"""On a real Neo4j, a neighbourhood read finds its nodes by index, not by scanning.

Runs when ``GRAPH_DATABASE_PROVIDER=neo4j`` is configured, against a disposable instance:
the adapter fixture wipes the graph.
"""

import pytest

from cognee.infrastructure.engine import DataPoint
from cognee.tests.integration.infrastructure.graph.conftest import _make_neo4j_adapter


class _Thing(DataPoint):
    name: str


def _operators(plan) -> list[str]:
    """Every operator of a query plan; a leaf has no ``children`` key."""
    children = plan.get("children", [])
    return [plan["operatorType"], *(name for child in children for name in _operators(child))]


@pytest.mark.asyncio
@pytest.mark.parametrize("edge_types", [None, ["linked_to"]])
async def test_a_neighborhood_read_never_scans_every_node(edge_types):
    adapter = await _make_neo4j_adapter()
    try:
        first, second, apart = (_Thing(name=name) for name in ("first", "second", "apart"))
        await adapter.add_nodes([first, second, apart])
        await adapter.add_edges(
            [
                (
                    str(first.id),
                    str(second.id),
                    "linked_to",
                    {"source_node_id": str(first.id), "target_node_id": str(second.id)},
                )
            ]
        )

        ran = []
        run_query = adapter.query

        async def recording_query(query, params=None):
            ran.append((query, params))
            return await run_query(query, params)

        adapter.query = recording_query
        nodes, edges = await adapter.get_neighborhood([str(first.id)], edge_types=edge_types)
        adapter.query = run_query

        assert sorted(node_id for node_id, _ in nodes) == sorted([str(first.id), str(second.id)])
        assert [(source, target, name) for source, target, name, _ in edges] == [
            (str(first.id), str(second.id), "linked_to")
        ]
        assert len(ran) == 3
        for query, params in ran:
            async with adapter.get_session() as session:
                result = await session.run("EXPLAIN " + query, parameters=params)
                plan = (await result.consume()).plan
            operators = _operators(plan)
            assert not any(name.startswith("AllNodesScan") for name in operators), query
            assert any("IndexSeek" in name for name in operators), query
    finally:
        await adapter.close()
