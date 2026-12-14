"""``count_relations`` and ``get_edges_between`` answer what the interface's defaults,
built from ``get_edges`` and ``get_neighborhood``, answer on the same graph.

Runs against every in-tree adapter it can reach: Ladybug in-process and in subprocess
mode always (local files); Postgres and Neo4j when ``.env`` configures them (see
conftest). Only speed may differ between an adapter and the default.
"""

from __future__ import annotations

import json

import pytest
import pytest_asyncio

from cognee.infrastructure.databases.graph.graph_db_interface import GraphDBInterface
from cognee.infrastructure.engine import DataPoint
from cognee.tests.integration.infrastructure.graph.conftest import (
    _make_neo4j_adapter,
    _make_postgres_adapter,
)

pytestmark = pytest.mark.asyncio


class _Thing(DataPoint):
    name: str
    metadata: dict = {"index_fields": ["name"]}


@pytest_asyncio.fixture(params=["ladybug", "ladybug_subprocess", "postgres", "neo4j"])
async def adapter(request, tmp_path):
    if request.param == "ladybug":
        module = pytest.importorskip("cognee.infrastructure.databases.graph.ladybug.adapter")
        graph = module.LadybugAdapter(str(tmp_path / "graph_db"))
    elif request.param == "ladybug_subprocess":
        module = pytest.importorskip("cognee.infrastructure.databases.graph.ladybug.adapter")
        graph = module.LadybugAdapter.create_subprocess(db_path=str(tmp_path / "graph_db"))
    elif request.param == "postgres":
        graph = await _make_postgres_adapter()
    else:
        graph = await _make_neo4j_adapter()
    try:
        yield graph
    finally:
        await graph.close()


async def _hub_graph(graph) -> tuple[_Thing, list[_Thing]]:
    """A hub with 12 neighbours (edges both ways), edges among some neighbours, and an
    edge that touches neither."""
    hub = _Thing(name="hub")
    others = [_Thing(name=f"node {index}") for index in range(14)]
    await graph.add_nodes([hub, *others])
    edges = []
    for index, other in enumerate(others[:12]):
        source, target = (hub, other) if index % 2 else (other, hub)
        edges.append(
            (
                str(source.id),
                str(target.id),
                "knows",
                {"edge_text": f"{source.name} knows {target.name}."},
            )
        )
    edges.append(
        (str(others[0].id), str(others[1].id), "near", {"edge_text": "node 0 is near node 1."})
    )
    edges.append((str(others[2].id), str(others[3].id), "near", {}))
    edges.append((str(others[12].id), str(others[13].id), "far", {}))
    await graph.add_edges(edges)
    return hub, others


def _canonical(result) -> tuple[list, list]:
    nodes, edges = result
    return (
        sorted(
            json.dumps([str(node_id), props], sort_keys=True, default=str)
            for node_id, props in nodes
        ),
        sorted(
            json.dumps([str(e[0]), str(e[1]), e[2], e[3]], sort_keys=True, default=str)
            for e in edges
        ),
    )


async def test_counting_relations_stops_where_it_is_told_and_agrees_with_the_default(adapter):
    hub, others = await _hub_graph(adapter)
    ids = [str(hub.id), str(others[0].id), str(others[13].id), "not-in-the-graph"]

    for at_most in (0, 5, 12, 100):
        counts = await adapter.count_relations(ids, at_most)
        assert counts == await GraphDBInterface.count_relations(adapter, ids, at_most)
    assert await adapter.count_relations(ids, 5) == {
        str(hub.id): 5,
        str(others[0].id): 2,
        str(others[13].id): 1,
        "not-in-the-graph": 0,
    }


async def test_edges_between_two_sets_agree_with_the_default(adapter):
    hub, others = await _hub_graph(adapter)
    nearest = [str(other.id) for other in (others[0], others[1], others[3], others[13])]

    cases = [
        ([str(hub.id)], nearest + ["not-in-the-graph"]),
        (nearest, nearest),
        ([str(others[0].id), str(others[1].id)], [str(hub.id), str(others[1].id)]),
        ([str(hub.id)], []),
    ]
    for first, second in cases:
        fast = await adapter.get_edges_between(first, second)
        default = await GraphDBInterface.get_edges_between(adapter, first, second)
        assert _canonical(fast) == _canonical(default), (first, second)

    nodes, edges = await adapter.get_edges_between([str(hub.id)], nearest)
    assert sorted((str(e[0]), str(e[1])) for e in edges) == sorted(
        [
            (str(others[0].id), str(hub.id)),
            (str(hub.id), str(others[1].id)),
            (str(hub.id), str(others[3].id)),
        ]
    )
    assert {str(node_id) for node_id, _ in nodes} == {
        str(hub.id),
        str(others[0].id),
        str(others[1].id),
        str(others[3].id),
    }
