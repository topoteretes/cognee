"""On a real Neo4j, a read receives no provenance lists, and provenance still answers.

Runs when ``GRAPH_DATABASE_PROVIDER=neo4j`` is configured, against a disposable instance:
the adapter fixture wipes the graph.
"""

from uuid import uuid4

import pytest

from cognee.infrastructure.databases.graph.neo4j_driver.adapter import PROVENANCE_COLUMNS
from cognee.infrastructure.databases.provenance.delete_data import EdgeIdentity
from cognee.infrastructure.databases.provenance.source_refs import make_source_ref_key
from cognee.infrastructure.engine import DataPoint
from cognee.tests.integration.infrastructure.graph.conftest import _make_neo4j_adapter


class Thing(DataPoint):
    name: str


class NodeSet(DataPoint):
    name: str


def _edge(source: DataPoint, target: DataPoint, name: str) -> tuple:
    ends = {"source_node_id": str(source.id), "target_node_id": str(target.id)}
    return (str(source.id), str(target.id), name, ends)


def _provenance_keys(value) -> list[str]:
    """Every provenance key found anywhere inside ``value``."""
    if isinstance(value, dict):
        return [key for key in value if key in PROVENANCE_COLUMNS] + [
            key for item in value.values() for key in _provenance_keys(item)
        ]
    if isinstance(value, (list, tuple)):
        return [key for item in value for key in _provenance_keys(item)]
    return []


def _names(value) -> set[str]:
    """The ``name`` of every node found anywhere inside ``value``."""
    if isinstance(value, dict):
        return {value["name"]} if "name" in value else set()
    if isinstance(value, (list, tuple)):
        return {name for item in value for name in _names(item)}
    return set()


@pytest.mark.asyncio
async def test_reads_receive_no_provenance_and_provenance_still_answers():
    adapter = await _make_neo4j_adapter()
    try:
        hub, first, second, unowned = (
            Thing(name=name) for name in ("hub", "first", "second", "unowned")
        )
        tag = NodeSet(name="tag")
        hub_id, first_id, unowned_id = str(hub.id), str(first.id), str(unowned.id)
        edges = [
            _edge(first, hub, "mentions"),
            _edge(second, hub, "mentions"),
            _edge(first, tag, "belongs_to_set"),
        ]
        # Three documents own the same nodes and edges, so each carries three source refs.
        keys = [make_source_ref_key(uuid4(), uuid4()) for _ in range(3)]
        for key in keys:
            run_id = str(uuid4())
            await adapter.add_nodes(
                [hub, first, second, tag], source_ref_key=key, pipeline_run_id=run_id
            )
            await adapter.add_edges(edges, source_ref_key=key, pipeline_run_id=run_id)
        # Written with no source ref, as graphs from before provenance are.
        await adapter.add_nodes([unowned])
        await adapter.add_edges([_edge(unowned, hub, "mentions")])

        received = []
        run_query = adapter.query

        async def recording_query(query, params=None):
            rows = await run_query(query, params)
            received.append(rows)
            return rows

        adapter.query = recording_query
        returned = [
            await adapter.extract_nodes([hub_id, unowned_id]),
            await adapter.get_node(hub_id),
            await adapter.get_nodes([hub_id, first_id]),
            await adapter.get_neighbors(hub_id),
            await adapter.get_graph_data(),
            await adapter.get_neighborhood([hub_id]),
            await adapter.get_edges_between([hub_id], [first_id]),
            await adapter.get_id_filtered_graph_data([hub_id]),
            await adapter.get_nodeset_subgraph(NodeSet, ["tag"]),
            await adapter.get_filtered_graph_data([{"name": ["hub", "first"]}]),
        ]
        node_data = await adapter.get_node_delete_data([hub_id, unowned_id])
        mention = EdgeIdentity(first_id, hub_id, "mentions")
        edge_data = await adapter.get_edge_delete_data([mention])
        adapter.query = run_query
        connections = await adapter.get_connections(hub_id)

        # The server sent no provenance list, and every read found the nodes it should.
        assert _provenance_keys(received) == []
        assert [_names(value) for value in returned] == [
            {"hub", "unowned"},
            {"hub"},
            {"hub", "first"},
            {"first", "second", "unowned"},
            {"hub", "first", "second", "unowned", "tag"},
            {"hub", "first", "second", "unowned"},
            {"hub", "first"},
            {"hub", "first", "second", "unowned"},
            {"tag", "first"},
            {"hub", "first"},
        ]
        # A connection's ends carry none either; its relationship is returned whole.
        assert len(connections) == 3
        assert _provenance_keys([(source, target) for source, _, target in connections]) == []

        # Deletion still reads who owns a node or an edge, from the lists' own columns.
        assert node_data[hub_id].node_properties["name"] == "hub"
        assert node_data[hub_id].source_ref_keys == keys
        assert len(node_data[hub_id].source_run_refs) == 3
        assert node_data[unowned_id].source_ref_keys == []
        assert edge_data[mention].source_ref_keys == keys
        assert _provenance_keys(edge_data[mention].edge_properties) == []
        assert hub_id in await adapter.find_nodes_by_source_ref(keys[0])
        assert mention in await adapter.find_edges_by_source_ref(keys[2])
    finally:
        await adapter.close()
