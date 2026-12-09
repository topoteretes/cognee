"""Graph records owned by the memories they were derived from (plan unit 8).

The last tests write through the real ``add_data_points`` into a real Ladybug
database and delete through the real provenance planner, so they show what a
forget removes. They need no vector engine: the import is ``graph_only``.
"""

import importlib
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cognee.infrastructure.databases.provenance import make_source_ref_key
from cognee.infrastructure.databases.unified import UnifiedStoreEngine
from cognee.infrastructure.databases.unified.capabilities import EngineCapability
from cognee.modules.migration.cogx import (
    DERIVED_FROM_FIELD,
    COGXArchiveWriter,
    COGXEntity,
    COGXFact,
    COGXMemoryRef,
    COGXRawNode,
    read_archive,
)
from cognee.modules.migration.loader import GraphAttribution, stream_graph_from_source
from cognee.modules.migration.sources.base import MemorySource
from cognee.modules.pipelines.models import PipelineContext

ORIGIN = "store:11111111-1111-4111-8111-111111111111"
ALICE = "9f4a531f-57f8-5ea5-a4fa-aad1f6b11884"
BOB = "3e7ced71-522d-5b6b-ad8e-cd221bb8579b"
CAROL = "8c41b8bd-ee37-5e72-bed1-0e3e9a20a94e"
LOOSE = "d345c41b-4f4e-5451-8224-b19d50dad32b"


def entity(external_id: str, name: str, *derived_from: dict) -> COGXEntity:
    return COGXEntity(
        external_system="cognee",
        external_id=external_id,
        name=name,
        derived_from=list(derived_from) or None,
    )


def fact(subject: str, predicate: str, target: str, *derived_from: dict) -> COGXFact:
    return COGXFact(
        external_system="cognee",
        external_id=f"{subject}:{predicate}:{target}",
        subject_ref=subject,
        predicate=predicate,
        object_ref=target,
        derived_from=list(derived_from) or None,
    )


def test_derived_from_travels_under_its_wire_key(tmp_path):
    reference = {"identifier": "m1", "origin": ORIGIN, "rev": "r1"}
    with COGXArchiveWriter(tmp_path) as writer:
        writer.write(entity(ALICE, "Alice", reference))
        writer.write(entity(BOB, "Bob"))
        writer.write_raw_node({"id": LOOSE, "type": "Thing", DERIVED_FROM_FIELD: [reference]})
        writer.write_raw_node({"id": CAROL, "type": "Thing"})

    lines = (tmp_path / "entities.jsonl").read_text(encoding="utf-8").splitlines()
    assert f'"{DERIVED_FROM_FIELD}":[' in lines[0]
    assert "derived_from" not in lines[1]

    alice, bob, loose, carol = read_archive(tmp_path)
    assert alice.derived_from == [COGXMemoryRef(**reference)]
    assert bob.derived_from is None
    # Not a property of the node.
    assert loose.derived_from == [COGXMemoryRef(**reference)]
    assert DERIVED_FROM_FIELD not in loose.properties
    assert carol.derived_from is None


def test_attribution_resolves_references_to_landed_heads():
    first, second, other = uuid4(), uuid4(), uuid4()
    attribution = GraphAttribution(
        {
            (ORIGIN, "m1", "r2"): first,
            (ORIGIN, "m2", "a"): second,
            (ORIGIN, "m2", "b"): other,  # a conflict: two heads
        },
        default_origin=ORIGIN,
    )

    def owners(*references: dict):
        return attribution.owners(entity(ALICE, "Alice", *references))

    assert owners() == []
    assert owners({"identifier": "m1", "rev": "r2"}) == [first]
    assert owners({"identifier": "m1", "origin": ORIGIN}) == [first]
    # No rev: the current revision, every head of it.
    assert owners({"identifier": "m2"}) == [second, other]
    assert owners({"identifier": "m1"}, {"identifier": "m2", "rev": "a"}) == [first, second]
    # One landed memory is enough to keep the element.
    assert owners({"identifier": "gone"}, {"identifier": "m1"}) == [first]
    # A superseded revision, an unknown memory, another origin: none landed.
    assert owners({"identifier": "m1", "rev": "r1"}) is None
    assert owners({"identifier": "gone"}) is None
    assert owners({"identifier": "m1", "origin": "store:other"}) is None


class _Records(MemorySource):
    source_system = "omp"
    keeps_node_ids = True

    def __init__(self, records):
        super().__init__(mode="preserve")
        self._records = records

    async def records(self):
        for record in self._records:
            yield record


class _NoVectors:
    """The planner's vector side; a graph-only import wrote no vectors."""

    async def has_collection(self, collection_name):
        return False

    async def delete_data_points(self, collection_name, data_point_ids):
        return None


@pytest.fixture
def graph(tmp_path, monkeypatch):
    pytest.importorskip("ladybug")
    from cognee.infrastructure.databases.graph.ladybug.adapter import LadybugAdapter

    adapter = LadybugAdapter(db_path=str(tmp_path / "import.lbug"))

    async def get_graph_engine():
        return adapter

    engine_module = importlib.import_module(
        "cognee.infrastructure.databases.graph.get_graph_engine"
    )
    monkeypatch.setattr(engine_module, "get_graph_engine", get_graph_engine)
    return adapter


async def _node_ids(graph) -> set[str]:
    return {row[0] for row in await graph.query("MATCH (n:Node) RETURN n.id")}


async def _edges(graph) -> set[tuple[str, str, str]]:
    rows = await graph.query(
        "MATCH (a:Node)-[r:EDGE]->(b:Node) RETURN a.id, b.id, r.relationship_name"
    )
    return {tuple(row) for row in rows}


@pytest.mark.asyncio
async def test_forgetting_a_landed_memory_removes_its_graph(graph):
    dataset_id, import_item = uuid4(), uuid4()
    first_row, second_row = uuid4(), uuid4()
    first, second = {"identifier": "m1"}, {"identifier": "m2"}
    source = _Records(
        [
            entity(ALICE, "Alice", first),
            entity(BOB, "Bob", first, second),
            entity(CAROL, "Carol", second),
            COGXRawNode(properties={"id": LOOSE, "type": "Thing", "name": "loose"}),
            fact(ALICE, "knows", BOB, first),
            fact(BOB, "knows", CAROL, first, second),
            fact(LOOSE, "mentions", BOB),
        ]
    )
    attribution = GraphAttribution(
        {(ORIGIN, "m1", "r1"): first_row, (ORIGIN, "m2", "r1"): second_row},
        default_origin=ORIGIN,
    )
    ctx = PipelineContext(
        user=SimpleNamespace(id=uuid4(), tenant_id=None),
        dataset=SimpleNamespace(id=dataset_id),
        data_item=SimpleNamespace(id=import_item),
    )
    stats = dict.fromkeys(
        (
            "graph_nodes",
            "graph_edges",
            "skipped_facts",
            "deduped_edges",
            "graph_skipped",
            "graph_unattributed",
        ),
        0,
    )

    await stream_graph_from_source(source, stats, ctx=ctx, graph_only=True, attribution=attribution)

    assert await _node_ids(graph) == {ALICE, BOB, CAROL, LOOSE}
    assert await _edges(graph) == {
        (ALICE, BOB, "knows"),
        (BOB, CAROL, "knows"),
        (LOOSE, BOB, "mentions"),
    }
    assert stats["graph_unattributed"] == 2
    refs = await graph.find_node_source_refs_by_dataset(str(dataset_id))
    assert set(refs[BOB]) == {
        make_source_ref_key(dataset_id, first_row),
        make_source_ref_key(dataset_id, second_row),
    }
    assert refs[LOOSE] == [make_source_ref_key(dataset_id, import_item)]

    store = UnifiedStoreEngine(
        graph, _NoVectors(), EngineCapability.GRAPH | EngineCapability.VECTOR
    )
    await store.delete_by_document(str(dataset_id), str(first_row))

    # What only the first memory produced is gone; what the second one also
    # produced, and what names no memory, stays.
    assert await _node_ids(graph) == {BOB, CAROL, LOOSE}
    assert await _edges(graph) == {(BOB, CAROL, "knows"), (LOOSE, BOB, "mentions")}

    await store.delete_by_document(str(dataset_id), str(second_row))

    assert await _node_ids(graph) == {LOOSE}
    assert await _edges(graph) == set()


@pytest.mark.asyncio
async def test_a_shared_edge_is_written_once_with_both_owners(graph):
    dataset_id, first_row, second_row = uuid4(), uuid4(), uuid4()
    both = [{"identifier": "m1"}, {"identifier": "m2"}]
    source = _Records(
        [entity(ALICE, "Alice", *both), entity(BOB, "Bob", *both), fact(ALICE, "knows", BOB, *both)]
    )
    attribution = GraphAttribution(
        {(ORIGIN, "m1", "r1"): first_row, (ORIGIN, "m2", "r1"): second_row},
        default_origin=ORIGIN,
    )
    ctx = PipelineContext(
        user=SimpleNamespace(id=uuid4(), tenant_id=None),
        dataset=SimpleNamespace(id=dataset_id),
        data_item=SimpleNamespace(id=uuid4()),
    )
    stats = dict.fromkeys(
        (
            "graph_nodes",
            "graph_edges",
            "skipped_facts",
            "deduped_edges",
            "graph_skipped",
            "graph_unattributed",
        ),
        0,
    )

    await stream_graph_from_source(source, stats, ctx=ctx, graph_only=True, attribution=attribution)

    rows = await graph.query("MATCH (a:Node)-[r:EDGE]->(b:Node) RETURN a.id, b.id")
    assert [tuple(row) for row in rows] == [(ALICE, BOB)]
    edge_refs = await graph.find_edge_source_refs_by_dataset(str(dataset_id))
    (owners,) = edge_refs.values()
    assert set(owners) == {
        make_source_ref_key(dataset_id, first_row),
        make_source_ref_key(dataset_id, second_row),
    }
