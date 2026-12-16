"""Unit tests for the Postgres graph adapter.

Requires a running Postgres instance. Connection defaults:
  DB_HOST=localhost, DB_PORT=5432, DB_USERNAME=cognee,
  DB_PASSWORD=cognee, DB_NAME=cognee_db

Override via environment variables if needed.
"""

import asyncio
import os
from contextlib import contextmanager
from copy import deepcopy
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import event, text

from cognee.infrastructure.databases.graph.graph_db_interface import GraphDBInterface
from cognee.infrastructure.databases.graph.postgres_demo.adapter import PostgresDemoAdapter
from cognee.infrastructure.databases.postgres.graph_helpers import python_whitespace
from cognee.infrastructure.databases.provenance import (
    EdgeIdentity,
    make_chunk_source_ref_key,
    make_source_ref_key,
)
from cognee.modules.engine.utils import generate_edge_object_id
from cognee.modules.graph.utils.prepare_edges_for_storage import ensure_default_edge_properties
from cognee.modules.migrations.migration import MigrationContext
from cognee.modules.migrations.versions import postgres_graph_edge_object_ids
from cognee.tests.utils.assert_bounded_neighborhood_contract import (
    assert_bounded_neighborhood_contract,
)

# -- Session-scoped event loop so the async engine's connection pool
#    stays on a single loop across all tests.


@pytest.fixture(scope="session")
def event_loop():
    import asyncio

    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


# -- Fixture: real Postgres --


@pytest_asyncio.fixture
async def adapter():
    """Create adapter backed by a real Postgres database.

    Initializes schema, yields the adapter, then cleans up all graph
    tables so tests are isolated.
    """
    username = os.environ.get("DB_USERNAME", "cognee")
    password = os.environ.get("DB_PASSWORD", "cognee")
    host = os.environ.get("DB_HOST", "localhost")
    port = os.environ.get("DB_PORT", "5432")
    database = os.environ.get("DB_NAME", "cognee_db")
    connection_string = f"postgresql+asyncpg://{username}:{password}@{host}:{port}/{database}"
    a = PostgresDemoAdapter(connection_string=connection_string)

    # Create tables and indexes
    await a.initialize()

    # Clean slate before each test
    await a.delete_graph()

    yield a

    # Clean up after each test
    await a.delete_graph()


# -- Helpers --


class _FakeDataPoint:
    """Minimal DataPoint-like object for testing."""

    def __init__(self, id, name="", type="", **extra):
        self._data = {"id": str(id), "name": name, "type": type, **extra}

    def model_dump(self):
        return dict(self._data)


# -- Tests: node operations --


@pytest.mark.asyncio
async def test_is_empty_on_fresh_db(adapter):
    assert await adapter.is_empty() is True


@pytest.mark.asyncio
async def test_add_and_get_node(adapter):
    node = _FakeDataPoint(id="n1", name="Alice", type="Person", age=30)
    await adapter.add_node(node)

    result = await adapter.get_node("n1")
    assert result is not None
    assert result["id"] == "n1"
    assert result["name"] == "Alice"
    assert result["type"] == "Person"


@pytest.mark.asyncio
async def test_add_node_string_form(adapter):
    properties = {"id": "wrong", "name": "Bob", "type": "Person"}
    await adapter.add_node("n2", properties=properties)

    assert properties == {"id": "wrong", "name": "Bob", "type": "Person"}
    result = await adapter.get_node("n2")
    assert result is not None
    assert result["name"] == "Bob"
    assert await adapter.get_node("wrong") is None


@pytest.mark.asyncio
async def test_add_nodes_batch(adapter):
    nodes = [
        _FakeDataPoint(id="a", name="A", type="X"),
        _FakeDataPoint(id="b", name="B", type="Y"),
        _FakeDataPoint(id="c", name="C", type="X"),
    ]
    await adapter.add_nodes(nodes)

    results = await adapter.get_nodes(["a", "b", "c"])
    assert len(results) == 3
    names = {r["name"] for r in results}
    assert names == {"A", "B", "C"}


@pytest.mark.asyncio
async def test_add_nodes_upsert(adapter):
    """add_nodes should update existing nodes, not fail."""
    await adapter.add_nodes([_FakeDataPoint(id="u1", name="V1", type="T")])
    await adapter.add_nodes([_FakeDataPoint(id="u1", name="V2", type="T")])

    result = await adapter.get_node("u1")
    assert result["name"] == "V2"


@pytest.mark.asyncio
async def test_duplicate_nodes_and_edges_use_the_last_value(adapter):
    await adapter.add_nodes(
        [
            ("duplicate", {"name": "first", "type": "T"}),
            ("other", {"name": "Other", "type": "T"}),
            ("duplicate", {"name": "last", "type": "T"}),
        ]
    )
    await adapter.add_edges(
        [
            ("duplicate", "other", "R", {"value": "first"}),
            ("duplicate", "other", "R", {"value": "last"}),
        ]
    )

    assert (await adapter.get_node("duplicate"))["name"] == "last"
    connection = (await adapter.get_connections("duplicate"))[0]
    assert connection[1]["value"] == "last"


@pytest.mark.asyncio
async def test_add_nodes_does_not_mutate_caller_properties(adapter):
    """Preparing a write must copy: sanitization rewrites values the caller still owns."""
    properties = {"name": "Ca\0ller", "type": "T", "nested": {"value": "a\0b"}}
    original = deepcopy(properties)

    await adapter.add_nodes([("caller-node", properties)])

    assert properties == original


@pytest.mark.asyncio
async def test_tuple_id_wins_over_conflicting_properties_id(adapter):
    await adapter.add_nodes([("authoritative", {"id": "ignored", "name": "N", "type": "T"})])

    assert (await adapter.get_node("authoritative"))["id"] == "authoritative"
    assert await adapter.get_node("ignored") is None


@pytest.mark.asyncio
async def test_node_and_edge_payloads_are_sanitized(adapter):
    await adapter.add_nodes(
        [
            ("left\0", {"name": "Le\0ft", "type": "T", "nested": {"value": "a\0b"}}),
            ("right", {"name": "Right", "type": "T"}),
        ]
    )
    await adapter.add_edge("left\0", "right", "RE\0L", {"value": "c\0d"})

    node = await adapter.get_node("left")
    connection = (await adapter.get_connections("left"))[0]
    assert node["name"] == "Left"
    assert node["nested"] == {"value": "ab"}
    assert connection[1]["relationship_name"] == "REL"
    assert connection[1]["value"] == "cd"


@pytest.mark.asyncio
async def test_is_empty_after_add(adapter):
    await adapter.add_nodes([_FakeDataPoint(id="x", name="X", type="T")])
    assert await adapter.is_empty() is False


@pytest.mark.asyncio
async def test_delete_node(adapter):
    await adapter.add_nodes([_FakeDataPoint(id="d1", name="D", type="T")])
    await adapter.delete_node("d1")
    assert await adapter.get_node("d1") is None


@pytest.mark.asyncio
async def test_delete_nodes_batch(adapter):
    nodes = [_FakeDataPoint(id=f"dn{i}", name=f"N{i}", type="T") for i in range(3)]
    await adapter.add_nodes(nodes)
    await adapter.delete_nodes(["dn0", "dn1", "dn2"])
    results = await adapter.get_nodes(["dn0", "dn1", "dn2"])
    assert len(results) == 0


@pytest.mark.asyncio
async def test_get_nodes_empty_ids(adapter):
    assert await adapter.get_nodes([]) == []


# -- Tests: edge operations --


@pytest.mark.asyncio
async def test_add_and_has_edge(adapter):
    await adapter.add_nodes(
        [
            _FakeDataPoint(id="e1", name="A", type="T"),
            _FakeDataPoint(id="e2", name="B", type="T"),
        ]
    )
    await adapter.add_edge("e1", "e2", "KNOWS", {"since": 2020})

    assert await adapter.has_edge("e1", "e2", "KNOWS") is True
    assert await adapter.has_edge("e1", "e2", "LIKES") is False
    assert await adapter.has_edge("e2", "e1", "KNOWS") is False


@pytest.mark.asyncio
async def test_has_edges_returns_only_present_edges(adapter):
    await adapter.add_nodes([_FakeDataPoint(id=f"he{i}", name=f"N{i}", type="T") for i in range(3)])
    present = [("he0", "he1", "R1"), ("he1", "he2", "R2")]
    await adapter.add_edges([(*edge, {}) for edge in present])

    found = await adapter.has_edges(
        [present[0], ("he0", "he1", "NOPE"), present[1], ("he1", "he0", "R1")]
    )

    assert set(found) == set(present)
    assert await adapter.has_edges([]) == []


@pytest.mark.asyncio
async def test_add_edges_batch(adapter):
    nodes = [_FakeDataPoint(id=f"be{i}", name=f"N{i}", type="T") for i in range(3)]
    await adapter.add_nodes(nodes)

    edges = [
        ("be0", "be1", "R1", {"w": 1}),
        ("be1", "be2", "R2", {"w": 2}),
        ("be0", "be2", "R3", {}),
    ]
    await adapter.add_edges(edges)

    existing = await adapter.has_edges(
        [
            ("be0", "be1", "R1"),
            ("be1", "be2", "R2"),
            ("be0", "be2", "R3"),
            ("be2", "be0", "R1"),  # does not exist
        ]
    )
    assert len(existing) == 3


@pytest.mark.asyncio
async def test_add_edges_upsert(adapter):
    await adapter.add_nodes(
        [
            _FakeDataPoint(id="eu1", name="A", type="T"),
            _FakeDataPoint(id="eu2", name="B", type="T"),
        ]
    )
    await adapter.add_edges([("eu1", "eu2", "R", {"v": 1})])
    await adapter.add_edges([("eu1", "eu2", "R", {"v": 2})])

    # Should not fail, and edge should be updated (not duplicated)
    existing = await adapter.has_edges([("eu1", "eu2", "R")])
    assert len(existing) == 1


@pytest.mark.asyncio
async def test_get_edges(adapter):
    await adapter.add_nodes(
        [
            _FakeDataPoint(id="ge1", name="A", type="T"),
            _FakeDataPoint(id="ge2", name="B", type="T"),
        ]
    )
    await adapter.add_edge("ge1", "ge2", "LINKS")

    edges = await adapter.get_edges("ge1")
    assert len(edges) == 1


@pytest.mark.asyncio
async def test_cascade_delete(adapter):
    """Deleting a node should cascade-delete its edges."""
    await adapter.add_nodes(
        [
            _FakeDataPoint(id="cd1", name="A", type="T"),
            _FakeDataPoint(id="cd2", name="B", type="T"),
        ]
    )
    await adapter.add_edge("cd1", "cd2", "R")
    await adapter.delete_node("cd1")

    assert await adapter.has_edge("cd1", "cd2", "R") is False


@pytest.mark.asyncio
async def test_concurrent_provenance_updates_across_adapter_instances(adapter):
    second_adapter = PostgresDemoAdapter(adapter.db_uri)
    node_id = "concurrent-node"
    edge = EdgeIdentity(node_id, node_id, "LOOP")
    node_keys = [make_source_ref_key(uuid4(), uuid4()) for _ in range(2)]
    edge_keys = [make_source_ref_key(uuid4(), uuid4()) for _ in range(2)]

    try:
        await adapter.add_node(node_id, {"name": "Node", "type": "T"})
        await adapter.add_edge(node_id, node_id, edge.relationship_name)

        await asyncio.wait_for(
            asyncio.gather(
                adapter.attach_node_source_refs([node_id], [node_keys[0]]),
                second_adapter.attach_node_source_refs([node_id], [node_keys[1]]),
                adapter.attach_edge_source_refs([edge], [edge_keys[0]]),
                second_adapter.attach_edge_source_refs([edge], [edge_keys[1]]),
            ),
            timeout=30,
        )
        node_snapshot = (await adapter.get_node_delete_data([node_id]))[node_id]
        edge_snapshot = (await adapter.get_edge_delete_data([edge]))[edge]
        assert set(node_snapshot.source_ref_keys) == set(node_keys)
        assert set(edge_snapshot.source_ref_keys) == set(edge_keys)

        await asyncio.wait_for(
            asyncio.gather(
                adapter.remove_node_source_refs([node_id], [node_keys[0]]),
                second_adapter.remove_node_source_refs([node_id], [node_keys[1]]),
                adapter.remove_edge_source_refs([edge], [edge_keys[0]]),
                second_adapter.remove_edge_source_refs([edge], [edge_keys[1]]),
            ),
            timeout=30,
        )
        node_snapshot = (await adapter.get_node_delete_data([node_id]))[node_id]
        edge_snapshot = (await adapter.get_edge_delete_data([edge]))[edge]
        assert node_snapshot.source_ref_keys == []
        assert edge_snapshot.source_ref_keys == []
    finally:
        await second_adapter.close()


@pytest.mark.asyncio
async def test_concurrent_tag_removal_across_adapter_instances(adapter):
    """Two adapters stripping different tags from one node must both take effect.

    Row locks are the only thing keeping the read-modify-write over the JSONB
    property blob from losing one of the two updates.
    """
    second_adapter = PostgresDemoAdapter(adapter.db_uri)
    node_id = "concurrent-tag-node"

    try:
        await adapter.add_node(
            node_id, {"name": "Node", "type": "T", "belongs_to_set": ["keep", "drop_a", "drop_b"]}
        )
        # Open both connections up front: a cold connect costs more than a whole
        # transaction, which would serialize the two removals and test nothing.
        await second_adapter.get_node(node_id)

        await asyncio.wait_for(
            asyncio.gather(
                adapter.remove_belongs_to_set_tags(["drop_a"], node_ids=[node_id]),
                second_adapter.remove_belongs_to_set_tags(["drop_b"]),
            ),
            timeout=30,
        )

        node = await adapter.get_node(node_id)
        assert node["belongs_to_set"] == ["keep"]
    finally:
        await second_adapter.close()


# -- Tests: neighbor and connection queries --


@pytest.mark.asyncio
async def test_get_neighbors(adapter):
    await adapter.add_nodes(
        [
            _FakeDataPoint(id="nb1", name="Center", type="T"),
            _FakeDataPoint(id="nb2", name="Left", type="T"),
            _FakeDataPoint(id="nb3", name="Right", type="T"),
        ]
    )
    await adapter.add_edges(
        [
            ("nb1", "nb2", "R1", {}),
            ("nb3", "nb1", "R2", {}),
        ]
    )

    neighbors = await adapter.get_neighbors("nb1")
    neighbor_ids = {n["id"] for n in neighbors}
    assert neighbor_ids == {"nb2", "nb3"}


@pytest.mark.asyncio
async def test_get_neighbors_deduplicates_pairs_and_keeps_self_loops(adapter):
    await adapter.add_nodes(
        [
            _FakeDataPoint(id="neighbor-a", name="A", type="T"),
            _FakeDataPoint(id="neighbor-b", name="B", type="T"),
        ]
    )
    await adapter.add_edges(
        [
            ("neighbor-a", "neighbor-b", "R1", {}),
            ("neighbor-a", "neighbor-b", "R2", {}),
            ("neighbor-a", "neighbor-a", "LOOP", {}),
        ]
    )

    neighbors = await adapter.get_neighbors("neighbor-a")

    assert {node["id"] for node in neighbors} == {"neighbor-a", "neighbor-b"}


@pytest.mark.asyncio
async def test_get_connections(adapter):
    await adapter.add_nodes(
        [
            _FakeDataPoint(id="cn1", name="A", type="T"),
            _FakeDataPoint(id="cn2", name="B", type="T"),
        ]
    )
    await adapter.add_edge("cn1", "cn2", "LINKED")

    connections = await adapter.get_connections("cn1")
    assert len(connections) == 1
    _src, edge, _tgt = connections[0]
    assert edge["relationship_name"] == "LINKED"


@pytest.mark.asyncio
async def test_get_neighborhood_with_asyncpg_seed_array(adapter):
    await adapter.add_nodes(
        [
            ("nh1", {"name": "A", "type": "Entity"}),
            ("nh2", {"name": "B", "type": "Entity"}),
        ]
    )
    await adapter.add_edges([("nh1", "nh2", "next", {})])

    nodes, edges = await adapter.get_neighborhood(["nh1"], depth=1)

    assert {node_id for node_id, _ in nodes} == {"nh1", "nh2"}
    assert ("nh1", "nh2", "next", {}) in edges


@pytest.mark.asyncio
async def test_neighborhood_depth_filter_and_boundary_rules(adapter):
    await adapter.add_nodes(
        [_FakeDataPoint(id=f"walk-{index}", name=str(index), type="T") for index in range(4)]
    )
    await adapter.add_edges(
        [
            ("walk-0", "walk-1", "walk", {}),
            ("walk-1", "walk-2", "walk", {}),
            ("walk-0", "walk-1", "other", {}),
            ("walk-1", "walk-3", "other", {}),
        ]
    )

    nodes, edges = await adapter.get_neighborhood(["walk-0"], depth=2, edge_types=["walk"])
    assert {node_id for node_id, _ in nodes} == {"walk-0", "walk-1", "walk-2"}
    assert {(source, target, name) for source, target, name, _ in edges} == {
        ("walk-0", "walk-1", "walk"),
        ("walk-0", "walk-1", "other"),
        ("walk-1", "walk-2", "walk"),
    }

    nodes, edges = await adapter.get_neighborhood(["walk-0", "walk-1", "missing"], depth=0)
    assert {node_id for node_id, _ in nodes} == {"walk-0", "walk-1"}
    assert {(source, target, name) for source, target, name, _ in edges} == {
        ("walk-0", "walk-1", "walk"),
        ("walk-0", "walk-1", "other"),
    }

    with pytest.raises(ValueError, match="non-negative"):
        await adapter.get_neighborhood(["walk-0"], depth=-1)


# -- Tests: graph-wide reads --


@pytest.mark.asyncio
async def test_get_graph_data(adapter):
    await adapter.add_nodes(
        [
            _FakeDataPoint(id="gd1", name="A", type="T"),
            _FakeDataPoint(id="gd2", name="B", type="T"),
        ]
    )
    await adapter.add_edge("gd1", "gd2", "R")

    nodes, edges = await adapter.get_graph_data()
    assert len(nodes) == 2
    assert len(edges) == 1
    assert edges[0][2] == "R"


@pytest.mark.asyncio
async def test_get_graph_data_empty(adapter):
    nodes, edges = await adapter.get_graph_data()
    assert nodes == []
    assert edges == []


@pytest.mark.asyncio
async def test_filtered_graph_projection_rules(adapter):
    await adapter.add_nodes(
        [
            ("projection-1", {"name": "1", "type": "Selected"}),
            ("projection-2", {"name": "2", "type": "Selected"}),
            ("projection-3", {"name": "3", "type": "Other"}),
            ("projection-isolated", {"name": "4", "type": "Selected"}),
        ]
    )
    await adapter.add_edges(
        [
            ("projection-1", "projection-2", "inside", {}),
            ("projection-2", "projection-3", "outside", {}),
        ]
    )

    nodes, edges = await adapter.get_id_filtered_graph_data(["projection-2"])
    assert {node_id for node_id, _ in nodes} == {
        "projection-1",
        "projection-2",
        "projection-3",
    }
    assert {relationship for _, _, relationship, _ in edges} == {"inside", "outside"}

    nodes, edges = await adapter.get_filtered_graph_data([{"type": ["Selected"]}])
    assert {node_id for node_id, _ in nodes} == {
        "projection-1",
        "projection-2",
        "projection-isolated",
    }
    assert [(source, target, name) for source, target, name, _ in edges] == [
        ("projection-1", "projection-2", "inside")
    ]

    with pytest.raises(ValueError, match="Invalid filter attribute"):
        await adapter.get_filtered_graph_data([{"properties": ["hidden"]}])


@pytest.mark.asyncio
async def test_get_nodeset_subgraph(adapter):
    await adapter.add_nodes(
        [
            _FakeDataPoint(id="ns1", name="Alpha", type="Entity"),
            _FakeDataPoint(id="ns2", name="Beta", type="Entity"),
            _FakeDataPoint(id="ns3", name="Gamma", type="Other"),
        ]
    )
    await adapter.add_edges(
        [
            ("ns1", "ns2", "R", {}),
            ("ns1", "ns3", "R", {}),
        ]
    )

    # Create a fake type with __name__ == "Entity"
    class Entity:
        pass

    nodes, edges = await adapter.get_nodeset_subgraph(Entity, ["Alpha"])
    node_ids = {n[0] for n in nodes}

    assert node_ids == {"ns1", "ns2", "ns3"}
    assert {(source, target, name) for source, target, name, _ in edges} == {
        ("ns1", "ns2", "R"),
        ("ns1", "ns3", "R"),
    }


@pytest.mark.asyncio
async def test_nodeset_and_operator_uses_only_existing_primaries(adapter):
    await adapter.add_nodes(
        [
            ("primary-a", {"name": "Alpha", "type": "Entity"}),
            ("primary-b", {"name": "Beta", "type": "Entity"}),
            ("shared", {"name": "Shared", "type": "Other"}),
            ("one-side", {"name": "One", "type": "Other"}),
        ]
    )
    await adapter.add_edges(
        [
            ("primary-a", "shared", "R", {}),
            ("primary-b", "shared", "R", {}),
            ("primary-a", "one-side", "R", {}),
        ]
    )

    class Entity:
        pass

    nodes, _ = await adapter.get_nodeset_subgraph(
        Entity, ["Alpha", "Beta"], node_name_filter_operator="AND"
    )
    assert {node_id for node_id, _ in nodes} == {"primary-a", "primary-b", "shared"}

    nodes, _ = await adapter.get_nodeset_subgraph(
        Entity, ["Alpha", "Missing"], node_name_filter_operator="AND"
    )
    assert {node_id for node_id, _ in nodes} == {"primary-a", "shared", "one-side"}
    assert await adapter.get_nodeset_subgraph(Entity, ["Missing"], "AND") == ([], [])

    with pytest.raises(ValueError, match="must be 'OR' or 'AND'"):
        await adapter.get_nodeset_subgraph(Entity, ["Alpha"], "XOR")


@pytest.mark.asyncio
async def test_get_filtered_graph_data(adapter):
    await adapter.add_nodes(
        [
            _FakeDataPoint(id="fg1", name="A", type="X"),
            _FakeDataPoint(id="fg2", name="B", type="Y"),
            _FakeDataPoint(id="fg3", name="C", type="X"),
        ]
    )
    await adapter.add_edge("fg1", "fg3", "R")

    nodes, edges = await adapter.get_filtered_graph_data([{"type": ["X"]}])
    node_ids = {n[0] for n in nodes}
    assert node_ids == {"fg1", "fg3"}
    assert len(edges) == 1


# -- Tests: metrics --


@pytest.mark.asyncio
async def test_get_graph_metrics_basic(adapter):
    await adapter.add_nodes(
        [
            _FakeDataPoint(id="m1", name="A", type="T"),
            _FakeDataPoint(id="m2", name="B", type="T"),
        ]
    )
    await adapter.add_edge("m1", "m2", "R")

    metrics = await adapter.get_graph_metrics()
    assert metrics["num_nodes"] == 2
    assert metrics["num_edges"] == 1


@pytest.mark.asyncio
async def test_graph_metrics_components_and_optional_self_loops(adapter):
    await adapter.add_nodes(
        [_FakeDataPoint(id=f"metric-{index}", name=str(index), type="T") for index in range(6)]
    )
    await adapter.add_edges(
        [
            ("metric-0", "metric-1", "R", {}),
            ("metric-1", "metric-2", "R", {}),
            ("metric-3", "metric-4", "R", {}),
            ("metric-0", "metric-0", "LOOP", {}),
        ]
    )

    assert (await adapter.get_graph_metrics())["num_selfloops"] == -1
    metrics = await adapter.get_graph_metrics(include_optional=True)
    assert metrics["num_connected_components"] == 3
    assert metrics["sizes_of_connected_components"] == [3, 2, 1]
    assert metrics["num_selfloops"] == 1


# -- Tests: delete_graph --


@pytest.mark.asyncio
async def test_delete_graph(adapter):
    await adapter.add_nodes([_FakeDataPoint(id="dg1", name="A", type="T")])
    await adapter.add_nodes([_FakeDataPoint(id="dg2", name="B", type="T")])
    await adapter.add_edge("dg1", "dg2", "R")

    await adapter.delete_graph()
    assert await adapter.is_empty() is True


# -- Tests: triplets --


@pytest.mark.asyncio
async def test_get_triplets_batch(adapter):
    await adapter.add_nodes(
        [
            _FakeDataPoint(id="t1", name="Start", type="T"),
            _FakeDataPoint(id="t2", name="End", type="T"),
        ]
    )
    await adapter.add_edge("t1", "t2", "CONNECTS")

    triplets = await adapter.get_triplets_batch(offset=0, limit=10)
    assert len(triplets) == 1
    assert triplets[0]["start_node"]["name"] == "Start"
    assert triplets[0]["end_node"]["name"] == "End"
    assert triplets[0]["relationship_properties"]["relationship_name"] == "CONNECTS"


@pytest.mark.asyncio
async def test_get_triplets_batch_offset(adapter):
    await adapter.add_nodes(
        [
            _FakeDataPoint(id="to1", name="A", type="T"),
            _FakeDataPoint(id="to2", name="B", type="T"),
            _FakeDataPoint(id="to3", name="C", type="T"),
        ]
    )
    await adapter.add_edges(
        [
            ("to1", "to2", "R1", {}),
            ("to1", "to3", "R2", {}),
        ]
    )

    all_triplets = await adapter.get_triplets_batch(offset=0, limit=10)
    assert len(all_triplets) == 2

    # Paginating must walk the same stable order, so each page continues the
    # previous one instead of repeating or skipping a triplet.
    pages = []
    for offset in range(2):
        page = await adapter.get_triplets_batch(offset=offset, limit=1)
        assert len(page) == 1
        pages.extend(page)
    assert pages == all_triplets


@pytest.mark.asyncio
async def test_get_triplets_batch_validation(adapter):
    with pytest.raises(ValueError):
        await adapter.get_triplets_batch(offset=-1, limit=10)
    with pytest.raises(ValueError):
        await adapter.get_triplets_batch(offset=0, limit=-1)


# -- Tests: query raises --


@pytest.mark.asyncio
async def test_query_raises_not_implemented(adapter):
    with pytest.raises(NotImplementedError):
        await adapter.query("MATCH (n) RETURN n")


@pytest.mark.asyncio
async def test_degree_seeds_cover_empty_isolated_and_bidirectional_graphs(adapter):
    from unittest.mock import AsyncMock

    adapter.get_graph_data = AsyncMock(side_effect=AssertionError("unexpected full graph read"))
    assert await adapter.get_top_degree_node_ids(5) == []
    await adapter.add_nodes(
        [_FakeDataPoint(id=n) for n in ["hub", "incoming", "outgoing", "isolated"]]
    )
    # Exercises the intentionally empty ANY(:seed_ids) binding with asyncpg.
    assert set(await adapter.get_top_degree_node_ids(5)) == {
        "hub",
        "incoming",
        "outgoing",
        "isolated",
    }
    await adapter.add_edge("incoming", "hub", "rel")
    await adapter.add_edge("hub", "outgoing", "rel")
    assert await adapter.get_top_degree_node_ids(1) == ["hub"]
    seeds = await adapter.get_top_degree_node_ids(5)
    assert seeds[0] == "hub"
    assert set(seeds) == {"hub", "incoming", "outgoing", "isolated"}
    adapter.get_graph_data.assert_not_awaited()


# -- Tests: bounded neighbourhood (SDK-786) --


async def _two_hub_graph(adapter, spokes=30):
    """Two hubs with their own spokes, one spoke of each linked to a shared tail."""
    nodes = [("hub-a", {"name": "a", "type": "Hub"}), ("hub-b", {"name": "b", "type": "Hub"})]
    edges = []
    for hub in ("a", "b"):
        for index in range(spokes):
            spoke = f"{hub}-{index}"
            nodes.append((spoke, {"name": spoke, "type": "Spoke", "text": "x" * 200}))
            edges.append((f"hub-{hub}", spoke, "has", {}))
    nodes.append(("tail", {"name": "tail", "type": "Tail"}))
    edges += [("a-0", "tail", "next", {}), ("tail", "b-0", "next", {})]
    await adapter.add_nodes(nodes)
    await adapter.add_edges(edges)
    return nodes, edges


async def _bounded_chunks(adapter, *args, **kwargs):
    return [chunk async for chunk in adapter.iter_bounded_neighborhood(*args, **kwargs)]


@pytest.mark.asyncio
async def test_bounded_neighborhood_shares_the_budget_between_hubs(adapter):
    from unittest.mock import AsyncMock

    _, edges = await _two_hub_graph(adapter)
    adapter.get_neighborhood = AsyncMock(side_effect=AssertionError("unbounded read"))

    chunks = await _bounded_chunks(adapter, ["hub-a", "hub-b"], 2, 22, chunk_size=5)

    members, _ = assert_bounded_neighborhood_contract(
        chunks, max_nodes=22, chunk_size=5, seed_ids=["hub-a", "hub-b"], graph_edges=edges
    )
    assert len(members) == 22
    per_hub = {hub: sum(member.startswith(f"{hub}-") for member in members) for hub in "ab"}
    assert per_hub == {"a": 10, "b": 10}  # round robin, not whichever hub the scan hit first
    assert "tail" not in members


@pytest.mark.asyncio
@pytest.mark.parametrize("depth", [1, 2])
async def test_bounded_neighborhood_matches_get_neighborhood_when_the_budget_is_larger(
    adapter, depth
):
    _, edges = await _two_hub_graph(adapter, spokes=5)
    reference_nodes, reference_edges = await adapter.get_neighborhood(["hub-a"], depth=depth)

    chunks = await _bounded_chunks(adapter, ["hub-a"], depth, 10_000, chunk_size=3)

    members, identities = assert_bounded_neighborhood_contract(
        chunks, max_nodes=10_000, chunk_size=3, seed_ids=["hub-a"], graph_edges=edges
    )
    assert set(members) == {node_id for node_id, _ in reference_nodes}
    assert identities == {(s, t, r) for s, t, r, _ in reference_edges}
    full = {node_id: data for nodes, _ in chunks for node_id, data in nodes}
    assert full == {node_id: data for node_id, data in reference_nodes}


@pytest.mark.asyncio
async def test_bounded_neighborhood_seed_handling(adapter):
    """Isolated seeds come back alone; missing and repeated seeds take no slot."""
    await adapter.add_nodes(
        [
            ("alone", {"name": "alone", "type": "T"}),
            ("b", {"name": "b", "type": "T"}),
            *[(f"n{index}", {"name": str(index), "type": "T"}) for index in range(5)],
        ]
    )
    await adapter.add_edges([("b", f"n{index}", "rel", {}) for index in range(5)])

    assert await _bounded_chunks(adapter, ["alone"], 2, 10) == [
        ([("alone", {"name": "alone", "type": "T"})], [])
    ]

    chunks = await _bounded_chunks(adapter, ["b", "missing", "alone", "b"], 1, 4)
    members, _ = assert_bounded_neighborhood_contract(
        chunks, max_nodes=4, chunk_size=2000, seed_ids=["b", "alone"]
    )
    assert len(members) == 4


@pytest.mark.asyncio
async def test_bounded_neighborhood_accepts_uuid_seeds(adapter):
    seed = uuid4()
    await adapter.add_nodes([(str(seed), {"name": "u", "type": "T"}), ("n", {"name": "n"})])
    await adapter.add_edges([(str(seed), "n", "rel", {})])

    chunks = await _bounded_chunks(adapter, [seed], 1, 10)

    members, identities = assert_bounded_neighborhood_contract(
        chunks, max_nodes=10, chunk_size=2000, seed_ids=[str(seed)]
    )
    assert members == [str(seed), "n"]
    assert identities == {(str(seed), "n", "rel")}


@pytest.mark.asyncio
async def test_bounded_neighborhood_projects_properties_in_sql(adapter):
    await adapter.add_nodes(
        [("p", {"name": "p", "type": "T", "text": "long " * 500, "belongs_to_set": ["s"]})]
    )

    ((nodes, _),) = await _bounded_chunks(adapter, ["p"], 1, 10, property_keys=["belongs_to_set"])

    assert nodes == [("p", {"name": "p", "type": "T", "belongs_to_set": ["s"]})]


@pytest.mark.asyncio
async def test_bounded_neighborhood_skips_a_node_deleted_between_chunks(adapter):
    await _two_hub_graph(adapter, spokes=6)
    stream = adapter.iter_bounded_neighborhood(["hub-a"], 1, 100, chunk_size=3)

    first = await stream.__anext__()
    await adapter.delete_node("a-5")  # sits in a later chunk
    rest = [chunk async for chunk in stream]

    members, identities = assert_bounded_neighborhood_contract(
        [first, *rest], max_nodes=100, chunk_size=3, seed_ids=["hub-a"]
    )
    assert "a-5" not in members
    assert all("a-5" not in identity for identity in identities)
    assert len(members) == 6


@pytest.mark.asyncio
async def test_bounded_neighborhood_is_stable_across_generic_plan_switches(adapter):
    """Prepared statements switch to a generic plan after five executions.

    The result must not depend on which plan runs, so read it more often than
    that on one pool and compare. Each hub has more spokes than the budget, so
    the per-node LIMIT cuts and the same spokes have to survive every read.
    """
    await _two_hub_graph(adapter, spokes=30)

    results = [
        await _bounded_chunks(adapter, ["hub-a", "hub-b"], 2, 12, chunk_size=4) for _ in range(8)
    ]

    assert all(result == results[0] for result in results)


# -- Tests: streamed visualization (SDK-787) --


@pytest.mark.asyncio
async def test_streamed_graph_matches_preprocess_and_never_sends_text(adapter):
    import json

    from cognee.modules.visualization.graph_stream import begin_graph_stream, stream_graph_events
    from cognee.modules.visualization.preprocessor import COMPACT_PROPERTY_KEYS, preprocess

    await adapter.add_nodes(
        [("hub", {"name": "hub", "type": "Entity", "source_node_set": "docs"})]
        + [
            (f"chunk-{index}", {"type": "DocumentChunk", "text": f"chunk {index} " * 400})
            for index in range(30)
        ]
    )
    await adapter.add_edges([("hub", f"chunk-{index}", "contains", {}) for index in range(30)])
    await adapter.add_edges([("chunk-0", "chunk-1", "next", {})])

    requested = []
    native = adapter.iter_bounded_neighborhood

    def spy(*args, **kwargs):
        requested.append(kwargs.get("property_keys"))
        return native(*args, **kwargs)

    adapter.iter_bounded_neighborhood = spy

    stream = await begin_graph_stream(
        stream_graph_events(
            adapter,
            query=None,
            seed_node_ids=["hub"],
            neighborhood_depth=1,
            seed_top_k=10,
            max_nodes=100,
            chunk_size=8,
        )
    )
    frames = [frame async for frame in stream.frames()]
    events = [
        (lines[0][7:], json.loads(lines[1][6:]))
        for lines in (frame.strip().splitlines() for frame in frames if frame.startswith("event"))
    ]

    assert [name for name, _ in events][:2] == ["meta", "chunk"]
    assert [name for name, _ in events][-2:] == ["summary", "done"]
    assert requested == [list(COMPACT_PROPERTY_KEYS)]  # projected in SQL, not in Python

    sent, links = {}, []
    for name, data in events:
        if name == "chunk":
            for node in data["nodes"]:
                sent[node["id"]] = node
            for link in data["links"]:
                assert link["source"] in sent and link["target"] in sent
                links.append(link)
    assert all("text" not in node for node in sent.values())
    assert len(json.dumps([data for name, data in events if name == "chunk"])) < 20_000

    reference = preprocess(await adapter.get_neighborhood(["hub"], depth=1))
    by_id = {node["id"]: node for node in reference.nodes}
    assert {node_id: node["name"] for node_id, node in sent.items()} == {
        node_id: node["name"] for node_id, node in by_id.items()
    }
    summaries = [data for name, data in events if name == "summary"]
    summary = {
        "nodes": {k: v for part in summaries for k, v in part["nodes"].items()},
        "color_maps": summaries[0]["color_maps"],
    }
    assert all(len(part["nodes"]) <= 8 for part in summaries)
    assert summary["nodes"] == {
        node_id: {"importance": node["importance"], "label_priority": node["label_priority"]}
        for node_id, node in by_id.items()
    }
    assert summary["color_maps"]["node_set"] == reference.color_maps["node_set"]
    assert len(links) == len(reference.links)


@pytest.mark.asyncio
async def test_entity_type_names_reads_one_is_a_hop(adapter):
    """SDK-794: the native lookup maps entities to their EntityType, never outward."""
    for node_id, name, node_type in [
        ("alice", "Alice", "Entity"),
        ("bob", "Bob", "Entity"),
        ("carol", "Carol", "Entity"),
        ("person", "Person", "EntityType"),
    ]:
        await adapter.add_node(_FakeDataPoint(id=node_id, name=name, type=node_type))
    await adapter.add_edge("alice", "person", "is_a")
    await adapter.add_edge("bob", "person", "is_a")
    await adapter.add_edge("alice", "bob", "knows")

    assert await adapter.get_entity_type_names(["alice", "bob", "carol"]) == {
        "alice": "Person",
        "bob": "Person",
    }
    assert await adapter.get_entity_type_names(["person"]) == {}
    assert await adapter.get_entity_type_names([]) == {}


@contextmanager
def _executed_statements(adapter):
    """The SQL the adapter's engine runs inside the block."""
    statements: list[str] = []

    def record(connection, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(adapter.engine.sync_engine, "before_cursor_execute", record)
    try:
        yield statements
    finally:
        event.remove(adapter.engine.sync_engine, "before_cursor_execute", record)


def _narrowed_by_text(statements: list[str]) -> bool:
    """Whether a statement selected edges by their text in the database."""
    return any("btrim(" in statement for statement in statements)


@pytest.mark.asyncio
async def test_edge_texts_in_use_agree_with_reading_every_edge(adapter):
    """Issue 6791: the database narrows the edges and must not lose one whose text
    ``get_edge_retrieval_text`` computes: every whitespace ``str.strip()`` removes,
    blank and absent ``edge_text``, and ``edge_text`` values that are not strings."""
    every_whitespace = python_whitespace()
    assert len(every_whitespace) > 20 and "\u00a0" in every_whitespace
    stored_edge_texts = [
        "plain text",
        f"{every_whitespace}padded with every whitespace{every_whitespace}",
        "\u00a0non breaking spaces\u2003",
        "\x1funit separators\x1c",
        "inner  spaces\tstay",
        "café, voilà, très",
        "日本語のテキスト",
        "",
        "   ",
        every_whitespace,
        None,
        5,
        1.5,
        True,
        False,
        ["a", "list"],
        {"a": "dict"},
    ]
    await adapter.add_node(_FakeDataPoint(id="hub", name="hub", type="Entity"))
    for index, edge_text in enumerate(stored_edge_texts):
        node_id = f"n{index}"
        await adapter.add_node(_FakeDataPoint(id=node_id, name=node_id, type="Entity"))
        # Some relationship names carry padding of their own, for the fallback.
        relationship_name = f"\u2003rel_{index}\n" if index % 5 == 0 else f"rel_{index}"
        await adapter.add_edge("hub", node_id, relationship_name, {"edge_text": edge_text})
    await adapter.add_node(_FakeDataPoint(id="bare", name="bare", type="Entity"))
    await adapter.add_edge("hub", "bare", "créé")
    # More edges than texts asked below, so the adapter narrows in the database.
    for index in range(40):
        node_id = f"filler{index}"
        await adapter.add_node(_FakeDataPoint(id=node_id, name=node_id, type="Entity"))
        await adapter.add_edge("hub", node_id, "filler", {"edge_text": f"filler text {index}"})

    _, edges = await adapter.get_graph_data()
    assert len(edges) == len(stored_edge_texts) + 41
    from cognee.modules.graph.utils.prepare_edges_for_storage import get_edge_retrieval_text

    texts = {
        get_edge_retrieval_text(edge[3].get("edge_text"), edge[2])
        for edge in edges
        if edge[2] != "filler"
    }
    assert {"plain text", "padded with every whitespace", "non breaking spaces"} <= texts
    assert {"café, voilà, très", "日本語のテキスト", "créé"} <= texts
    assert {"5", "1.5", "True", "False", "rel_10", "rel_7", "rel_8", "rel_9"} <= texts

    absent = ["rel_0", "rel_1", "plain", "true", "a", " plain text", "nobody has this"]
    asked = sorted(texts) + absent
    assert len(asked) < len(edges)
    with _executed_statements(adapter) as statements:
        in_use = await adapter.find_edge_texts_in_use(asked)
    assert _narrowed_by_text(statements)
    assert in_use == texts
    assert in_use == await GraphDBInterface.find_edge_texts_in_use(adapter, asked)
    # Asking for one text at a time finds the same edges as asking for all.
    for edge_text in asked:
        assert await adapter.find_edge_texts_in_use([edge_text]) == {edge_text} & texts
    assert await adapter.find_edge_texts_in_use([]) == set()


@pytest.mark.asyncio
async def test_edge_texts_in_use_reads_the_remaining_edges_when_more_texts_are_asked(adapter):
    """After a whole dataset is deleted, millions of texts are asked about and few
    edges are left: exactly the texts of those edges are in use."""
    for node_id in ("a", "b", "c"):
        await adapter.add_node(_FakeDataPoint(id=node_id, name=node_id, type="Entity"))
    await adapter.add_edge("a", "b", "knows", {"edge_text": "  a knows b "})
    await adapter.add_edge("b", "c", "likes")
    asked = ["a knows b", "likes", "knows"] + [f"deleted text {index}" for index in range(500)]

    in_use = await adapter.find_edge_texts_in_use(asked)

    assert in_use == {"a knows b", "likes"}

    # With no edge left there is nothing in use, whatever is asked.
    await adapter.delete_graph()
    assert await adapter.find_edge_texts_in_use(asked) == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["SQL_ASCII", "LATIN1"])
async def test_edge_texts_in_use_on_a_database_that_is_not_utf8(adapter, encoding):
    """In a single-byte encoding ``btrim`` works on bytes, and the whitespace
    characters cannot be sent to every encoding, so the adapter does not narrow by
    text there. A relationship name is a plain text column and may hold "é" in both
    encodings; narrowed byte-wise, SQL_ASCII lost such an edge."""
    database = f"cognee_graph_{encoding.lower()}_{uuid4().hex[:8]}"
    url = adapter.engine.url.set(database=database).render_as_string(hide_password=False)
    async with adapter.engine.connect() as connection:
        autocommit = await connection.execution_options(isolation_level="AUTOCOMMIT")
        await autocommit.execute(
            text(
                f"CREATE DATABASE {database} ENCODING '{encoding}' TEMPLATE template0 "
                "LC_COLLATE 'C' LC_CTYPE 'C'"
            )
        )
    other = PostgresDemoAdapter(connection_string=url)
    try:
        await other.initialize()
        await other.add_node(_FakeDataPoint(id="hub", name="hub", type="Entity"))
        for index in range(12):
            node_id = f"n{index}"
            await other.add_node(_FakeDataPoint(id=node_id, name=node_id, type="Entity"))
            await other.add_edge("hub", node_id, f"rel_{index}", {"edge_text": f"text {index}"})
        await other.add_node(_FakeDataPoint(id="accented", name="accented", type="Entity"))
        await other.add_edge("hub", "accented", "créé")
        await other.add_edge("accented", "hub", "voilà", {"edge_text": "  "})

        asked = ["créé", "voilà", "text 3", "rel_3", "nobody has this"]
        in_use = await other.find_edge_texts_in_use(asked)

        assert in_use == {"créé", "voilà", "text 3"}
        assert in_use == await GraphDBInterface.find_edge_texts_in_use(other, asked)
    finally:
        await other.close()
        async with adapter.engine.connect() as connection:
            autocommit = await connection.execution_options(isolation_level="AUTOCOMMIT")
            await autocommit.execute(text(f"DROP DATABASE IF EXISTS {database} WITH (FORCE)"))


# -- Tests: feedback weights and truth state --


@pytest.mark.asyncio
async def test_node_feedback_weights_round_trip(adapter):
    await adapter.add_nodes(
        [
            _FakeDataPoint(id="fw1", name="A", type="T"),
            _FakeDataPoint(id="fw2", name="B", type="T"),
        ]
    )

    assert await adapter.get_node_feedback_weights(["fw1", "missing"]) == {"fw1": 0.5}

    assert await adapter.set_node_feedback_weights({"fw1": 0.9, "missing": 0.1}) == {
        "fw1": True,
        "missing": False,
    }
    assert await adapter.get_node_feedback_weights(["fw1", "fw2", "missing"]) == {
        "fw1": 0.9,
        "fw2": 0.5,
    }


@pytest.mark.asyncio
async def test_node_truth_state_round_trip(adapter):
    await adapter.add_node(_FakeDataPoint(id="ts1", name="A", type="T"))
    state = {"truth_alignment": [0.2, 0.8], "truth_epoch": 3}

    assert await adapter.get_node_truth_state(["ts1"]) == {
        "ts1": {"truth_alignment": [], "truth_epoch": None}
    }

    assert await adapter.set_node_truth_state({"ts1": state, "missing": state}) == {
        "ts1": True,
        "missing": False,
    }
    assert await adapter.get_node_truth_state(["ts1", "missing"]) == {"ts1": state}


@pytest.mark.asyncio
async def test_edge_feedback_weights_round_trip(adapter):
    await adapter.add_nodes(
        [
            _FakeDataPoint(id="ef1", name="A", type="T"),
            _FakeDataPoint(id="ef2", name="B", type="T"),
        ]
    )
    edges = ensure_default_edge_properties([("ef1", "ef2", "R", {"since": 2020})])
    await adapter.add_edges(edges)

    edge_object_id = edges[0][3]["edge_object_id"]
    assert edge_object_id == generate_edge_object_id("ef1", "ef2", "R")

    assert await adapter.get_edge_feedback_weights([edge_object_id, "missing"]) == {
        edge_object_id: 0.5
    }

    assert await adapter.set_edge_feedback_weights({edge_object_id: 0.7, "missing": 0.1}) == {
        edge_object_id: True,
        "missing": False,
    }
    assert await adapter.get_edge_feedback_weights([edge_object_id]) == {edge_object_id: 0.7}

    edge = await adapter.get_edges("ef1")
    assert edge[0][1] == "R"


@pytest.mark.asyncio
async def test_learned_properties_survive_re_add(adapter):
    """Weights and truth state set by improve() survive the element being written again."""
    await adapter.add_node(_FakeDataPoint(id="ln1", name="TechCorp", type="Entity"))
    assert await adapter.set_node_feedback_weights({"ln1": 0.9}) == {"ln1": True}
    assert await adapter.set_node_truth_state(
        {"ln1": {"truth_alignment": [1.0, 0.0], "truth_epoch": 3}}
    ) == {"ln1": True}

    await adapter.add_node(_FakeDataPoint(id="ln1", name="TechCorp", type="Entity"))
    await adapter.add_node(
        _FakeDataPoint(id="ln1", name="TechCorp", type="Entity", description="new text")
    )

    assert await adapter.get_node_feedback_weights(["ln1"]) == {"ln1": 0.9}
    assert await adapter.get_node_truth_state(["ln1"]) == {
        "ln1": {"truth_alignment": [1.0, 0.0], "truth_epoch": 3}
    }
    assert (await adapter.get_node("ln1"))["description"] == "new text"


@pytest.mark.asyncio
async def test_learned_properties_survive_a_replacing_add(adapter):
    """``add_nodes(replace=True)`` stores the incoming node whole, except what improve() learned."""
    await adapter.add_node(
        _FakeDataPoint(id="lr1", name="TechCorp", type="Entity", description="a company")
    )
    state = {"truth_alignment": [1.0, 0.0], "truth_epoch": 3}
    assert await adapter.set_node_feedback_weights({"lr1": 0.9}) == {"lr1": True}
    assert await adapter.set_node_truth_state({"lr1": state}) == {"lr1": True}

    await adapter.add_nodes(
        [_FakeDataPoint(id="lr1", name="TechCorp", type="Entity", description="merged text")],
        replace=True,
    )

    assert await adapter.get_node_feedback_weights(["lr1"]) == {"lr1": 0.9}
    assert await adapter.get_node_truth_state(["lr1"]) == {"lr1": state}
    assert (await adapter.get_node("lr1"))["description"] == "merged text"


@pytest.mark.asyncio
async def test_learned_edge_weight_survives_re_add(adapter):
    await adapter.add_nodes(
        [
            _FakeDataPoint(id="le1", name="A", type="T"),
            _FakeDataPoint(id="le2", name="B", type="T"),
        ]
    )
    edge = ensure_default_edge_properties([("le1", "le2", "R", {"edge_text": "first"})])
    edge_object_id = edge[0][3]["edge_object_id"]
    await adapter.add_edges(edge)
    assert await adapter.set_edge_feedback_weights({edge_object_id: 0.8}) == {edge_object_id: True}

    await adapter.add_edges(
        ensure_default_edge_properties([("le1", "le2", "R", {"edge_text": "second"})])
    )
    assert await adapter.get_edge_feedback_weights([edge_object_id]) == {edge_object_id: 0.8}

    await adapter.add_edge(
        "le1", "le2", "R", ensure_default_edge_properties([("le1", "le2", "R", {})])[0][3]
    )
    assert await adapter.get_edge_feedback_weights([edge_object_id]) == {edge_object_id: 0.8}


@pytest.mark.asyncio
async def test_edge_object_ids_migration_makes_earlier_edges_findable(adapter):
    """An edge stored before its object id was kept in ``props`` is found after the migration."""
    await adapter.add_nodes(
        [
            _FakeDataPoint(id="mg1", name="A", type="T"),
            _FakeDataPoint(id="mg2", name="B", type="T"),
        ]
    )
    edges = ensure_default_edge_properties([("mg1", "mg2", "R", {"since": 2020})])
    edge_object_id = edges[0][3]["edge_object_id"]
    await adapter.add_edges(edges)
    await adapter.add_edge("mg2", "mg1", "WITHOUT_ID", {"since": 2021})

    stored_ids = text(
        "SELECT relationship_name, props ->> 'edge_object_id' FROM kg_edge ORDER BY 1"
    )
    has_index = text(
        "SELECT count(*) FROM pg_indexes "
        "WHERE schemaname = current_schema() AND indexname = 'kg_edge_object_id_idx'"
    )

    async def read(statement):
        async with adapter.engine.connect() as connection:
            return [tuple(row) for row in await connection.execute(statement)]

    # As an earlier release stored it: marked in ``rebuilt``, absent from ``props``.
    async with adapter.engine.begin() as connection:
        await connection.execute(
            text("UPDATE kg_edge SET props = NULLIF(props - 'edge_object_id', '{}'::jsonb)")
        )
        await connection.execute(text("DROP INDEX kg_edge_object_id_idx"))
    assert await adapter.get_edge_feedback_weights([edge_object_id]) == {}

    context = MigrationContext(graph_engine=adapter, vector_engine=None)
    await postgres_graph_edge_object_ids.migrate(context)
    # A second run changes nothing.
    await postgres_graph_edge_object_ids.migrate(context)

    assert await read(stored_ids) == [("R", edge_object_id), ("WITHOUT_ID", None)]
    assert await read(has_index) == [(1,)]
    assert await adapter.get_edge_feedback_weights([edge_object_id]) == {edge_object_id: 0.5}
    assert await adapter.set_edge_feedback_weights({edge_object_id: 0.7}) == {edge_object_id: True}
    assert await adapter.get_edge_feedback_weights([edge_object_id]) == {edge_object_id: 0.7}

    await postgres_graph_edge_object_ids.downgrade(context)

    assert await read(stored_ids) == [("R", None), ("WITHOUT_ID", None)]
    assert await read(has_index) == [(0,)]

    # The schema is shared by the tests of this file: leave it with its index.
    await postgres_graph_edge_object_ids.migrate(context)
    assert await adapter.get_edge_feedback_weights([edge_object_id]) == {edge_object_id: 0.7}
