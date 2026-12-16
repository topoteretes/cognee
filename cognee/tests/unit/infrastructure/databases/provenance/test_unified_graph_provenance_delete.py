"""Unit tests for the Part 2 graph-provenance delete/rollback spine.

These exercise ``UnifiedStoreEngine.delete_by_source_ref`` /
``delete_by_dataset_id`` / ``rollback_by_pipeline_run_id`` and the planner
(`execute_source_ref_removal`) against an in-memory fake graph engine that
implements Lazar's Part 0 provenance contract (parseable refs, ``EdgeIdentity``,
the two-step discovery API, the metadata marker, and ``None``-returning delete
methods) plus a recording fake vector engine.

The fakes store provenance as ``source_ref_keys`` lists on each node/edge and
derive ``source_dataset_ids`` / ``source_run_ids`` / ``source_run_refs`` on
attach, exactly as a real adapter would. The tests prove the semantics from the
spec:

- unowned hard-delete + shared detach on ``delete_by_source_ref``;
- cross-dataset preservation on ``delete_by_dataset_id``;
- rollback removes only run-introduced artifacts;
- vectors-first ordering + retry convergence after an injected vector failure;
- unsupported-capability propagation;
- no-candidate no-op.
"""

from uuid import uuid4

import pytest

from cognee.infrastructure.databases.exceptions import UnsupportedProvenanceCapability
from cognee.infrastructure.databases.graph.graph_db_interface import GraphDBInterface
from cognee.infrastructure.databases.provenance import (
    EdgeDeleteData,
    EdgeIdentity,
    NodeDeleteData,
    data_source_ref_key_selector,
    get_dataset_id_from_source_ref_key,
    make_chunk_source_ref_key,
    make_source_ref_key,
    make_source_run_ref,
)
from cognee.infrastructure.databases.unified import UnifiedStoreEngine
from cognee.infrastructure.databases.unified.capabilities import EngineCapability
from cognee.modules.engine.utils import generate_node_id
from cognee.modules.graph.models.EdgeType import EdgeType
from cognee.modules.graph.utils.prepare_edges_for_storage import get_edge_retrieval_text

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# In-memory fakes implementing Lazar's contract.
# ---------------------------------------------------------------------------


class _FakeNode:
    def __init__(self, node_id, node_type, indexed_fields, properties):
        self.node_id = node_id
        self.node_type = node_type
        self.indexed_fields = list(indexed_fields)
        self.properties = dict(properties)
        # Provenance state — kept as parallel lists like a real adapter.
        self.source_ref_keys: list[str] = []
        self.source_run_refs: list[str] = []


class _FakeEdge:
    def __init__(self, edge: EdgeIdentity, edge_text, properties=None):
        self.edge = edge
        self.edge_text = edge_text
        self.properties = dict(properties or {})
        self.source_ref_keys: list[str] = []
        self.source_run_refs: list[str] = []


class FakeVectorEngine:
    """Records delete_data_points / remove_belongs_to_set_tags calls.

    ``fail_on_collection`` injects a single failure for the named collection to
    prove the planner deletes vectors before any graph mutation (so a retry
    converges).
    """

    def __init__(self, fail_on_collection: str | None = None):
        self.deleted: list[tuple[str, list[str]]] = []
        self.removed_tags: list[list[str]] = []
        self._fail_on_collection = fail_on_collection
        self._existing_collections = {
            "Entity_name",
            "NodeSet_name",
            "EdgeType_relationship_name",
        }

    async def has_collection(self, collection: str) -> bool:
        return collection in self._existing_collections

    async def delete_data_points(self, collection: str, ids: list[str]) -> None:
        if collection == self._fail_on_collection:
            # Arm once, then let the retry succeed.
            self._fail_on_collection = None
            raise RuntimeError(f"injected vector failure on {collection}")
        if collection not in self._existing_collections:
            # Mirror the real "Triplet collection may not exist" case.
            raise RuntimeError(f"collection {collection} does not exist")
        self.deleted.append((collection, list(ids)))

    async def remove_belongs_to_set_tags(self, tags: list[str]) -> None:
        self.removed_tags.append(list(tags))


class FakeProvenanceGraphEngine:
    """In-memory graph implementing Lazar's Part 0 provenance methods."""

    def __init__(self, supports_provenance: bool = True):
        self._supports = supports_provenance
        self._metadata: dict[str, str] = {}
        self.nodes: dict[str, _FakeNode] = {}
        self.edges: dict[EdgeIdentity, _FakeEdge] = {}

    def _guard(self):
        if not self._supports:
            raise UnsupportedProvenanceCapability()

    # -- test setup helpers (not part of the contract) ----------------------

    def add_node(self, node_id, node_type, indexed_fields, properties=None):
        node = _FakeNode(node_id, node_type, indexed_fields, properties or {})
        self.nodes[node_id] = node
        return node

    def add_edge(self, source_id, target_id, relationship_name, edge_text, properties=None):
        edge = EdgeIdentity(source_id, target_id, relationship_name)
        self.edges[edge] = _FakeEdge(edge, edge_text, properties)
        return edge

    # -- marker --------------------------------------------------------------

    async def get_graph_metadata(self) -> dict[str, str]:
        self._guard()
        return dict(self._metadata)

    async def set_graph_metadata(self, metadata: dict[str, str]) -> None:
        self._guard()
        self._metadata.update(metadata)

    async def is_empty(self) -> bool:
        return not self.nodes and not self.edges

    # -- write ---------------------------------------------------------------

    async def attach_node_source_refs(self, node_ids, source_ref_keys, pipeline_run_id=None):
        self._guard()
        for node_id in node_ids:
            node = self.nodes[node_id]
            self._attach(node, source_ref_keys, pipeline_run_id)

    async def attach_edge_source_refs(self, edges, source_ref_keys, pipeline_run_id=None):
        self._guard()
        for edge in edges:
            row = self.edges[edge]
            self._attach(row, source_ref_keys, pipeline_run_id)

    @staticmethod
    def _attach(artifact, source_ref_keys, pipeline_run_id):
        # Part 0 invariant: a run ref is recorded only for keys NEWLY attached to
        # this artifact (mirrors provenance_after_attach). Re-attaching an
        # already-present key adds no run mapping, so rolling that run back
        # cannot strip ownership a prior run established.
        for key in source_ref_keys:
            newly_added = key not in artifact.source_ref_keys
            if newly_added:
                artifact.source_ref_keys.append(key)
            if newly_added and pipeline_run_id is not None:
                run_ref = make_source_run_ref(_as_uuid(pipeline_run_id), key)
                if run_ref not in artifact.source_run_refs:
                    artifact.source_run_refs.append(run_ref)

    async def remove_node_source_refs(self, node_ids, source_ref_keys):
        self._guard()
        removed = set(source_ref_keys)
        for node_id in node_ids:
            node = self.nodes.get(node_id)
            if node is None:
                continue  # idempotent: already gone
            node.source_ref_keys = [k for k in node.source_ref_keys if k not in removed]
            node.source_run_refs = [
                r for r in node.source_run_refs if _source_ref_of(r) not in removed
            ]

    async def remove_edge_source_refs(self, edges, source_ref_keys):
        self._guard()
        removed = set(source_ref_keys)
        for edge in edges:
            row = self.edges.get(edge)
            if row is None:
                continue
            row.source_ref_keys = [k for k in row.source_ref_keys if k not in removed]
            row.source_run_refs = [
                r for r in row.source_run_refs if _source_ref_of(r) not in removed
            ]

    async def delete_nodes(self, node_ids):
        self._guard()
        for node_id in node_ids:
            self.nodes.pop(node_id, None)  # idempotent

    async def delete_edge_triples(self, edges):
        self._guard()
        for edge in edges:
            self.edges.pop(edge, None)  # idempotent

    # -- read ----------------------------------------------------------------

    async def get_node_delete_data(self, node_ids):
        self._guard()
        out: dict[str, NodeDeleteData] = {}
        for node_id in node_ids:
            node = self.nodes.get(node_id)
            if node is None:
                continue
            out[node_id] = NodeDeleteData(
                node_id=node_id,
                node_type=node.node_type,
                indexed_fields=list(node.indexed_fields),
                node_properties=dict(node.properties),
                source_ref_keys=list(node.source_ref_keys),
                source_dataset_ids=_dataset_ids(node.source_ref_keys),
                source_run_ids=_run_ids(node.source_run_refs),
                source_run_refs=list(node.source_run_refs),
            )
        return out

    async def get_edge_delete_data(self, edges):
        self._guard()
        out: dict[EdgeIdentity, EdgeDeleteData] = {}
        for edge in edges:
            row = self.edges.get(edge)
            if row is None:
                continue
            out[edge] = EdgeDeleteData(
                edge=edge,
                edge_text=row.edge_text,
                edge_properties=dict(row.properties),
                source_ref_keys=list(row.source_ref_keys),
                source_dataset_ids=_dataset_ids(row.source_ref_keys),
                source_run_ids=_run_ids(row.source_run_refs),
                source_run_refs=list(row.source_run_refs),
            )
        return out

    async def find_nodes_by_source_ref(self, source_ref_key):
        self._guard()
        return [nid for nid, node in self.nodes.items() if source_ref_key in node.source_ref_keys]

    async def find_edges_by_source_ref(self, source_ref_key):
        self._guard()
        return [e for e, row in self.edges.items() if source_ref_key in row.source_ref_keys]

    async def find_node_source_refs_by_dataset(self, dataset_id):
        self._guard()
        out: dict[str, list[str]] = {}
        for nid, node in self.nodes.items():
            keys = [k for k in node.source_ref_keys if _dataset_of(k) == str(dataset_id)]
            if keys:
                out[nid] = keys
        return out

    async def find_edge_source_refs_by_dataset(self, dataset_id):
        self._guard()
        out: dict[EdgeIdentity, list[str]] = {}
        for e, row in self.edges.items():
            keys = [k for k in row.source_ref_keys if _dataset_of(k) == str(dataset_id)]
            if keys:
                out[e] = keys
        return out

    async def find_node_source_refs_by_pipeline_run(self, pipeline_run_id):
        self._guard()
        out: dict[str, list[str]] = {}
        for nid, node in self.nodes.items():
            keys = [
                _source_ref_of(r)
                for r in node.source_run_refs
                if _run_of(r) == str(pipeline_run_id)
            ]
            if keys:
                out[nid] = keys
        return out

    async def find_edge_source_refs_by_pipeline_run(self, pipeline_run_id):
        self._guard()
        out: dict[EdgeIdentity, list[str]] = {}
        for e, row in self.edges.items():
            keys = [
                _source_ref_of(r) for r in row.source_run_refs if _run_of(r) == str(pipeline_run_id)
            ]
            if keys:
                out[e] = keys
        return out

    async def get_graph_data(self):
        self._guard()
        nodes = [(nid, node.properties) for nid, node in self.nodes.items()]
        edges = [
            (e.source_id, e.target_id, e.relationship_name, {"edge_text": row.edge_text})
            for e, row in self.edges.items()
        ]
        return nodes, edges

    # The lookups an adapter may answer in its store. Here they are the interface's
    # defaults, which run on the by-dataset finders and get_graph_data above.
    find_node_source_refs_by_data = GraphDBInterface.find_node_source_refs_by_data
    find_edge_source_refs_by_data = GraphDBInterface.find_edge_source_refs_by_data
    find_edge_texts_in_use = GraphDBInterface.find_edge_texts_in_use
    _warn_data_source_ref_fallback = GraphDBInterface._warn_data_source_ref_fallback

    async def remove_belongs_to_set_tags(self, tags):
        self._guard()
        self.removed_tags = getattr(self, "removed_tags", [])
        self.removed_tags.append(list(tags))


# ---------------------------------------------------------------------------
# parseable-ref helpers (mirror what a real adapter derives on attach).
# ---------------------------------------------------------------------------


def _as_uuid(value):
    from uuid import UUID

    return value if hasattr(value, "hex") else UUID(str(value))


def _dataset_of(source_ref_key: str) -> str:
    # "source_ref:v1:{dataset}:{data}"
    return source_ref_key.split(":", 3)[2]


def _source_ref_of(source_run_ref: str) -> str:
    # "source_run_ref:v1:{run}:source_ref:v1:{dataset}:{data}"
    return source_run_ref.split(":", 3)[3]


def _run_of(source_run_ref: str) -> str:
    return source_run_ref.split(":", 3)[2]


def _dataset_ids(source_ref_keys):
    return sorted({_dataset_of(k) for k in source_ref_keys})


def _run_ids(source_run_refs):
    return sorted({_run_of(r) for r in source_run_refs})


def _build_engine(graph, vector):
    return UnifiedStoreEngine(
        graph_engine=graph,
        vector_engine=vector,
        capabilities=EngineCapability.GRAPH | EngineCapability.VECTOR,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


async def test_delete_by_source_ref_unowned_delete_and_shared_detach():
    """Nodes owned only by the deleted ref are hard-deleted; shared nodes detach."""
    dataset_a = uuid4()
    dataset_b = uuid4()
    data_a = uuid4()
    data_b = uuid4()
    run = uuid4()

    ref_a = make_source_ref_key(dataset_a, data_a)
    ref_b = make_source_ref_key(dataset_b, data_b)

    graph = FakeProvenanceGraphEngine()
    owned = graph.add_node("n_owned", "Entity", ["name"], {"name": "Germany"})
    shared = graph.add_node("n_shared", "Entity", ["name"], {"name": "Europe"})
    edge_owned = graph.add_edge("n_owned", "n_shared", "located_in", "located in")

    await graph.attach_node_source_refs(["n_owned"], [ref_a], run)
    await graph.attach_node_source_refs(["n_shared"], [ref_a, ref_b], run)
    await graph.attach_edge_source_refs([edge_owned], [ref_a], run)

    vector = FakeVectorEngine()
    engine = _build_engine(graph, vector)

    await engine.delete_by_source_ref(ref_a)

    # Owned node gone; shared node survives with only ref_b remaining.
    assert "n_owned" not in graph.nodes
    assert "n_shared" in graph.nodes
    assert graph.nodes["n_shared"].source_ref_keys == [ref_b]
    # Owned edge gone.
    assert edge_owned not in graph.edges

    # Vectors deleted for the unowned node + edge, not the shared node.
    deleted_collections = {c for c, _ in vector.deleted}
    assert ("Entity_name", ["n_owned"]) in vector.deleted
    assert all(ids != ["n_shared"] for _, ids in vector.deleted)
    assert "EdgeType_relationship_name" in deleted_collections
    assert owned is not None and shared is not None  # keep references explicit


async def test_delete_by_source_ref_returns_hard_deleted_identities():
    """The removal result carries only the hard-deleted (unowned) artifacts —
    survivors that merely detached the ref are excluded. Consumed by session
    invalidation (COG-5947)."""
    dataset_a = uuid4()
    ref_a = make_source_ref_key(dataset_a, uuid4())
    ref_b = make_source_ref_key(uuid4(), uuid4())
    run = uuid4()

    graph = FakeProvenanceGraphEngine()
    graph.add_node("n_owned", "Entity", ["name"], {"name": "Germany"})
    graph.add_node("n_shared", "Entity", ["name"], {"name": "Europe"})
    edge_owned = graph.add_edge("n_owned", "n_shared", "located_in", "located in")

    await graph.attach_node_source_refs(["n_owned"], [ref_a], run)
    await graph.attach_node_source_refs(["n_shared"], [ref_a, ref_b], run)
    await graph.attach_edge_source_refs([edge_owned], [ref_a], run)

    engine = _build_engine(graph, FakeVectorEngine())

    result = await engine.delete_by_source_ref(ref_a)

    assert result  # always truthy, even when nothing was deleted
    assert result.matched
    assert result.deleted_node_ids == ["n_owned"]
    assert [
        (edge.source_id, edge.relationship_name, edge.target_id) for edge in result.deleted_edges
    ] == [("n_owned", "located_in", "n_shared")]


async def test_delete_by_source_ref_reports_a_match_when_every_artifact_survives():
    """A ref whose artifacts are all co-owned deletes nothing but still matched:
    its ownership was removed. An unknown ref matches nothing."""
    ref_a = make_source_ref_key(uuid4(), uuid4())
    ref_b = make_source_ref_key(uuid4(), uuid4())

    graph = FakeProvenanceGraphEngine()
    graph.add_node("n_shared", "Entity", ["name"], {"name": "Europe"})
    await graph.attach_node_source_refs(["n_shared"], [ref_a, ref_b], uuid4())

    engine = _build_engine(graph, FakeVectorEngine())

    result = await engine.delete_by_source_ref(ref_a)
    assert result.matched
    assert result.deleted_node_ids == []

    unknown = await engine.delete_by_source_ref(make_source_ref_key(uuid4(), uuid4()))
    assert not unknown.matched


async def test_delete_by_dataset_id_preserves_cross_dataset_artifacts():
    """Removing dataset A's refs leaves dataset-B-owned artifacts intact."""
    dataset_a = uuid4()
    dataset_b = uuid4()
    ref_a = make_source_ref_key(dataset_a, uuid4())
    ref_b = make_source_ref_key(dataset_b, uuid4())
    run = uuid4()

    graph = FakeProvenanceGraphEngine()
    graph.add_node("only_a", "Entity", ["name"], {"name": "A-only"})
    graph.add_node("only_b", "Entity", ["name"], {"name": "B-only"})
    graph.add_node("shared", "Entity", ["name"], {"name": "shared"})

    await graph.attach_node_source_refs(["only_a"], [ref_a], run)
    await graph.attach_node_source_refs(["only_b"], [ref_b], run)
    await graph.attach_node_source_refs(["shared"], [ref_a, ref_b], run)

    vector = FakeVectorEngine()
    engine = _build_engine(graph, vector)

    await engine.delete_by_dataset_id(str(dataset_a))

    # A-owned-only node is gone; B-only untouched; shared survives with ref_b.
    assert "only_a" not in graph.nodes
    assert "only_b" in graph.nodes
    assert graph.nodes["only_b"].source_ref_keys == [ref_b]
    assert "shared" in graph.nodes
    assert graph.nodes["shared"].source_ref_keys == [ref_b]

    assert ("Entity_name", ["only_a"]) in vector.deleted
    assert all(ids != ["only_b"] for _, ids in vector.deleted)


async def test_rollback_removes_only_run_introduced_artifacts():
    """Rollback removes refs the run attached; artifacts owned otherwise survive."""
    dataset = uuid4()
    ref_run1 = make_source_ref_key(dataset, uuid4())
    ref_run2 = make_source_ref_key(dataset, uuid4())
    run_1 = uuid4()
    run_2 = uuid4()

    graph = FakeProvenanceGraphEngine()
    graph.add_node("only_run2", "Entity", ["name"], {"name": "new"})
    graph.add_node("shared", "Entity", ["name"], {"name": "old"})

    # run_1 attached ref_run1 to "shared"; run_2 later attached ref_run2 to both
    # "shared" and "only_run2". Rolling back run_2 removes only ref_run2.
    await graph.attach_node_source_refs(["shared"], [ref_run1], run_1)
    await graph.attach_node_source_refs(["shared"], [ref_run2], run_2)
    await graph.attach_node_source_refs(["only_run2"], [ref_run2], run_2)

    vector = FakeVectorEngine()
    engine = _build_engine(graph, vector)

    await engine.rollback_by_pipeline_run_id(str(run_2))

    # only_run2's sole ref came in via run_2 -> unowned -> deleted.
    assert "only_run2" not in graph.nodes
    # shared still owns ref_run1 (attached by run_1) -> survives, detached of ref_run2.
    assert "shared" in graph.nodes
    assert graph.nodes["shared"].source_ref_keys == [ref_run1]

    assert ("Entity_name", ["only_run2"]) in vector.deleted


async def test_vectors_deleted_before_graph_mutation_and_retry_converges():
    """An injected vector failure leaves graph intact; the retry completes."""
    dataset = uuid4()
    ref = make_source_ref_key(dataset, uuid4())
    run = uuid4()

    graph = FakeProvenanceGraphEngine()
    graph.add_node("n1", "Entity", ["name"], {"name": "x"})
    await graph.attach_node_source_refs(["n1"], [ref], run)

    vector = FakeVectorEngine(fail_on_collection="Entity_name")
    engine = _build_engine(graph, vector)

    # First attempt fails inside the vector delete (before any graph mutation).
    with pytest.raises(RuntimeError, match="injected vector failure"):
        await engine.delete_by_source_ref(ref)

    # Graph provenance is untouched: the node and its ref still exist.
    assert "n1" in graph.nodes
    assert graph.nodes["n1"].source_ref_keys == [ref]

    # Retry converges now that the injected failure is disarmed.
    await engine.delete_by_source_ref(ref)
    assert "n1" not in graph.nodes
    assert ("Entity_name", ["n1"]) in vector.deleted


async def test_missing_node_vector_collection_is_noop():
    """An absent node vector collection does not block graph-provenance delete."""
    dataset = uuid4()
    ref = make_source_ref_key(dataset, uuid4())
    run = uuid4()

    graph = FakeProvenanceGraphEngine()
    graph.add_node("n1", "MissingVectorCollection", ["name"], {"name": "x"})
    await graph.attach_node_source_refs(["n1"], [ref], run)

    vector = FakeVectorEngine()
    engine = _build_engine(graph, vector)

    await engine.delete_by_source_ref(ref)

    assert "n1" not in graph.nodes
    assert vector.deleted == []


async def test_rollback_keeps_artifact_a_prior_run_still_owns():
    """A re-cognify run re-touching an already-owned ref must not delete it.

    Guards the Part 0 invariant end-to-end: run_1 establishes ownership of a node
    via ref S; run_2 re-cognifies the SAME data (re-touches S, records no new run
    ref) and then fails. Rolling back run_2 must leave the node intact, because
    run_2 introduced nothing new. Rolling back run_1 (the real owner) deletes it.
    """
    dataset = uuid4()
    ref = make_source_ref_key(dataset, uuid4())  # SAME data item across both runs
    run_1, run_2 = uuid4(), uuid4()

    graph = FakeProvenanceGraphEngine()
    graph.add_node("shared", "Entity", ["name"], {"name": "x"})
    await graph.attach_node_source_refs(["shared"], [ref], run_1)
    await graph.attach_node_source_refs(["shared"], [ref], run_2)

    vector = FakeVectorEngine()
    engine = _build_engine(graph, vector)

    await engine.rollback_by_pipeline_run_id(str(run_2))
    assert "shared" in graph.nodes
    assert graph.nodes["shared"].source_ref_keys == [ref]
    assert vector.deleted == []

    await engine.rollback_by_pipeline_run_id(str(run_1))
    assert "shared" not in graph.nodes


async def test_hard_delete_failure_leaves_refs_for_retry():
    """If the graph hard delete fails, the unowned node keeps its refs so a retry
    can rediscover it (Part 0 retry-safe order: never strip refs before delete)."""
    dataset = uuid4()
    ref = make_source_ref_key(dataset, uuid4())
    run = uuid4()

    class FailOnceDeleteNodes(FakeProvenanceGraphEngine):
        def __init__(self):
            super().__init__()
            self._fail_delete_nodes = True

        async def delete_nodes(self, node_ids):
            if self._fail_delete_nodes:
                self._fail_delete_nodes = False
                raise RuntimeError("injected delete_nodes failure")
            await super().delete_nodes(node_ids)

    graph = FailOnceDeleteNodes()
    graph.add_node("n1", "Entity", ["name"], {"name": "x"})
    await graph.attach_node_source_refs(["n1"], [ref], run)

    vector = FakeVectorEngine()
    engine = _build_engine(graph, vector)

    with pytest.raises(RuntimeError, match="injected delete_nodes failure"):
        await engine.delete_by_source_ref(ref)

    # The node is still present AND still carries its ref, so find_nodes_by_source_ref
    # rediscovers it on retry (it was not stranded with empty refs).
    assert "n1" in graph.nodes
    assert graph.nodes["n1"].source_ref_keys == [ref]
    assert await graph.find_nodes_by_source_ref(ref) == ["n1"]

    await engine.delete_by_source_ref(ref)
    assert "n1" not in graph.nodes


async def test_unsupported_capability_propagates():
    """A backend without provenance raises UnsupportedProvenanceCapability."""
    graph = FakeProvenanceGraphEngine(supports_provenance=False)
    vector = FakeVectorEngine()
    engine = _build_engine(graph, vector)

    with pytest.raises(UnsupportedProvenanceCapability):
        await engine.delete_by_source_ref(make_source_ref_key(uuid4(), uuid4()))


async def test_no_candidate_is_a_noop():
    """No matching artifacts -> no graph or vector mutation."""
    graph = FakeProvenanceGraphEngine()
    graph.add_node("survivor", "Entity", ["name"], {"name": "keep"})
    other_ref = make_source_ref_key(uuid4(), uuid4())
    await graph.attach_node_source_refs(["survivor"], [other_ref], uuid4())

    vector = FakeVectorEngine()
    engine = _build_engine(graph, vector)

    unrelated_ref = make_source_ref_key(uuid4(), uuid4())
    await engine.delete_by_source_ref(unrelated_ref)

    assert "survivor" in graph.nodes
    assert graph.nodes["survivor"].source_ref_keys == [other_ref]
    assert vector.deleted == []


async def test_supports_graph_provenance_delete_requires_both_capabilities():
    graph = FakeProvenanceGraphEngine()
    vector = FakeVectorEngine()

    assert _build_engine(graph, vector).supports_graph_provenance_delete() is True

    graph_only = UnifiedStoreEngine(graph_engine=graph, capabilities=EngineCapability.GRAPH)
    assert graph_only.supports_graph_provenance_delete() is False


async def test_orphaned_nodeset_tags_stripped_on_delete():
    """Deleting a uniquely-owned NodeSet strips its tag from surviving rows."""
    dataset = uuid4()
    ref = make_source_ref_key(dataset, uuid4())
    run = uuid4()

    graph = FakeProvenanceGraphEngine()
    graph.add_node("ns", "NodeSet", ["name"], {"name": "my_nodeset"})
    await graph.attach_node_source_refs(["ns"], [ref], run)

    vector = FakeVectorEngine()
    engine = _build_engine(graph, vector)

    await engine.delete_by_source_ref(ref)

    assert "ns" not in graph.nodes
    assert getattr(graph, "removed_tags", []) == [["my_nodeset"]]
    assert vector.removed_tags == [["my_nodeset"]]


# Sanity: the parseable-ref helpers used by the fakes agree with the contract.
async def test_fake_dataset_helper_matches_contract():
    dataset = uuid4()
    ref = make_source_ref_key(dataset, uuid4())
    assert _dataset_of(ref) == str(dataset)
    assert str(get_dataset_id_from_source_ref_key(ref)) == _dataset_of(ref)


# Reference the imports used only inside helpers so linters keep them.
_ = (EdgeType, generate_node_id, get_edge_retrieval_text)


# ---------------------------------------------------------------------------
# delete_by_document: one document's refs, asked for by document.
# ---------------------------------------------------------------------------


class StoreSideLookupGraphEngine(FakeProvenanceGraphEngine):
    """A graph that answers all three lookups itself, as the Postgres adapter does
    (Ladybug and Neo4j answer the two source-ref lookups and inherit the default
    ``find_edge_texts_in_use``).

    Reading the whole dataset or the whole graph fails the test: with such an
    adapter a delete of one document must not need either.
    """

    async def find_node_source_refs_by_dataset(self, dataset_id):
        raise AssertionError("one document's delete read every node ref of the dataset")

    async def find_edge_source_refs_by_dataset(self, dataset_id):
        raise AssertionError("one document's delete read every edge ref of the dataset")

    async def get_graph_data(self):
        raise AssertionError("one document's delete read the whole graph")

    async def find_node_source_refs_by_data(self, dataset_id, data_id):
        self._guard()
        select = data_source_ref_key_selector(_as_uuid(dataset_id), _as_uuid(data_id))
        return {
            node_id: owned
            for node_id, node in self.nodes.items()
            if (owned := select(node.source_ref_keys))
        }

    async def find_edge_source_refs_by_data(self, dataset_id, data_id):
        self._guard()
        select = data_source_ref_key_selector(_as_uuid(dataset_id), _as_uuid(data_id))
        return {
            edge: owned
            for edge, row in self.edges.items()
            if (owned := select(row.source_ref_keys))
        }

    async def find_edge_texts_in_use(self, edge_texts):
        self._guard()
        stored = {
            get_edge_retrieval_text(row.edge_text, edge.relationship_name)
            for edge, row in self.edges.items()
        }
        return set(edge_texts) & stored


async def _seed_two_documents(graph):
    """Document A (v1 key and two chunk keys) and document B in one dataset, plus the
    same data id as A in another dataset. Returns the ids and keys the tests use."""
    dataset, other_dataset, data_a, data_b = uuid4(), uuid4(), uuid4(), uuid4()
    keys = {
        "a_document": make_source_ref_key(dataset, data_a),
        "a_chunk_1": make_chunk_source_ref_key(dataset, data_a, uuid4()),
        "a_chunk_2": make_chunk_source_ref_key(dataset, data_a, uuid4()),
        "b_document": make_source_ref_key(dataset, data_b),
        "b_chunk": make_chunk_source_ref_key(dataset, data_b, uuid4()),
        "a_elsewhere": make_chunk_source_ref_key(other_dataset, data_a, uuid4()),
    }
    graph.add_node("a_document_node", "Entity", ["name"], {"name": "A"})
    graph.add_node("a_chunk_node", "Entity", ["name"], {"name": "A chunk"})
    graph.add_node("shared_node", "Entity", ["name"], {"name": "Shared"})
    graph.add_node("b_node", "Entity", ["name"], {"name": "B"})
    graph.add_node("elsewhere_node", "Entity", ["name"], {"name": "Elsewhere"})
    a_edge = graph.add_edge("a_document_node", "a_chunk_node", "has_chunk", "A has chunk")
    shared_edge = graph.add_edge("a_chunk_node", "shared_node", "mentions", "mentions")
    b_edge = graph.add_edge("b_node", "shared_node", "mentions", "mentions")

    await graph.attach_node_source_refs(["a_document_node"], [keys["a_document"]])
    await graph.attach_node_source_refs(["a_chunk_node"], [keys["a_chunk_1"]])
    await graph.attach_node_source_refs(["shared_node"], [keys["a_chunk_2"], keys["b_chunk"]])
    await graph.attach_node_source_refs(["b_node"], [keys["b_document"]])
    await graph.attach_node_source_refs(["elsewhere_node"], [keys["a_elsewhere"]])
    await graph.attach_edge_source_refs([a_edge], [keys["a_chunk_1"]])
    await graph.attach_edge_source_refs([shared_edge], [keys["a_chunk_2"]])
    await graph.attach_edge_source_refs([b_edge], [keys["b_chunk"]])
    return dataset, data_a, keys, (a_edge, shared_edge, b_edge)


@pytest.mark.parametrize("graph_class", [FakeProvenanceGraphEngine, StoreSideLookupGraphEngine])
async def test_delete_by_document_removes_every_ref_version_of_that_document_only(graph_class):
    """The v1 key and every v2 chunk key of the document go; another document of the
    dataset and the same data id in another dataset keep theirs. Same outcome whether
    the graph filters the dataset's refs (the interface default) or selects the
    document's itself."""
    graph = graph_class()
    dataset, data_a, keys, (a_edge, shared_edge, b_edge) = await _seed_two_documents(graph)
    vector = FakeVectorEngine()

    result = await _build_engine(graph, vector).delete_by_document(str(dataset), str(data_a))

    assert result.matched
    assert sorted(result.deleted_node_ids) == ["a_chunk_node", "a_document_node"]
    assert set(result.deleted_edges) == {a_edge, shared_edge}
    assert set(graph.nodes) == {"shared_node", "b_node", "elsewhere_node"}
    assert graph.nodes["shared_node"].source_ref_keys == [keys["b_chunk"]]
    assert graph.nodes["b_node"].source_ref_keys == [keys["b_document"]]
    assert graph.nodes["elsewhere_node"].source_ref_keys == [keys["a_elsewhere"]]
    assert set(graph.edges) == {b_edge}

    # "A has chunk" is used by no edge any more; "mentions" still is, by B's edge.
    edge_type_deletes = [
        ids for name, ids in vector.deleted if name == "EdgeType_relationship_name"
    ]
    assert edge_type_deletes == [[str(EdgeType.id_for("A has chunk"))]]


async def test_delete_by_document_of_an_unknown_document_is_a_noop():
    graph = StoreSideLookupGraphEngine()
    dataset, _data_a, _keys, _edges = await _seed_two_documents(graph)
    nodes_before, edges_before = set(graph.nodes), set(graph.edges)
    vector = FakeVectorEngine()

    result = await _build_engine(graph, vector).delete_by_document(str(dataset), str(uuid4()))

    assert not result.matched
    assert (set(graph.nodes), set(graph.edges)) == (nodes_before, edges_before)
    assert vector.deleted == []


async def test_default_data_lookups_keep_only_that_documents_keys():
    """The interface defaults an adapter inherits: the dataset's refs, narrowed to the
    document's v1 key and v2 chunk keys."""
    graph = FakeProvenanceGraphEngine()
    dataset, data_a, keys, (a_edge, shared_edge, _b_edge) = await _seed_two_documents(graph)

    assert await graph.find_node_source_refs_by_data(str(dataset), str(data_a)) == {
        "a_document_node": [keys["a_document"]],
        "a_chunk_node": [keys["a_chunk_1"]],
        "shared_node": [keys["a_chunk_2"]],
    }
    assert await graph.find_edge_source_refs_by_data(str(dataset), str(data_a)) == {
        a_edge: [keys["a_chunk_1"]],
        shared_edge: [keys["a_chunk_2"]],
    }
    assert await graph.find_node_source_refs_by_data(str(dataset), str(uuid4())) == {}


async def test_default_edge_texts_in_use_follows_get_edge_retrieval_text():
    """An edge's text is its stripped ``edge_text``, else its stripped relationship name."""
    graph = FakeProvenanceGraphEngine()
    graph.add_edge("a", "b", "knows", "  Alice knows Bob\n")
    graph.add_edge("b", "c", " works_at ", "   ")
    graph.add_edge("c", "d", "likes", None)

    asked = ["Alice knows Bob", "works_at", "likes", "knows", "nobody has this"]
    assert await graph.find_edge_texts_in_use(asked) == {"Alice knows Bob", "works_at", "likes"}
    assert await graph.find_edge_texts_in_use([]) == set()


@pytest.mark.asyncio
async def test_a_delete_without_an_edge_text_collection_asks_no_edge_texts():
    """Edge texts are not embedded any more: without an edge-text collection from an earlier
    release there is nothing to prune, so the graph is not asked which texts are in use."""
    dataset, data, run = uuid4(), uuid4(), uuid4()
    ref = make_source_ref_key(dataset, data)
    graph = FakeProvenanceGraphEngine()
    graph.add_node("a", "Entity", ["name"], {"name": "Germany"})
    graph.add_node("b", "Entity", ["name"], {"name": "Europe"})
    edge = graph.add_edge("a", "b", "located_in", "located in")
    await graph.attach_node_source_refs(["a", "b"], [ref], run)
    await graph.attach_edge_source_refs([edge], [ref], run)
    asked = []

    async def find_edge_texts_in_use(edge_texts):
        asked.append(edge_texts)
        return set()

    graph.find_edge_texts_in_use = find_edge_texts_in_use
    vector = FakeVectorEngine()
    vector._existing_collections.discard("EdgeType_relationship_name")

    await _build_engine(graph, vector).delete_by_source_ref(ref)

    assert edge not in graph.edges
    assert asked == []
    assert all(collection != "EdgeType_relationship_name" for collection, _ in vector.deleted)


async def test_a_failed_edge_text_collection_check_does_not_fail_a_finished_delete():
    """The edge-text clean-up runs after the graph delete. A vector store that fails
    there must not fail the delete: its result names what was deleted, and a retry
    would find nothing left to name."""
    ref = make_source_ref_key(uuid4(), uuid4())
    run = uuid4()
    graph = FakeProvenanceGraphEngine()
    graph.add_node("a", "Entity", ["name"], {"name": "Germany"})
    graph.add_node("b", "Entity", ["name"], {"name": "Europe"})
    edge = graph.add_edge("a", "b", "located_in", "located in")
    await graph.attach_node_source_refs(["a", "b"], [ref], run)
    await graph.attach_edge_source_refs([edge], [ref], run)

    class FailingEdgeTextCheck(FakeVectorEngine):
        async def has_collection(self, collection: str) -> bool:
            if collection == "EdgeType_relationship_name":
                raise RuntimeError("the vector store is not reachable")
            return await super().has_collection(collection)

    result = await _build_engine(graph, FailingEdgeTextCheck()).delete_by_source_ref(ref)

    assert sorted(result.deleted_node_ids) == ["a", "b"]
    assert len(result.deleted_edges) == 1
    assert not graph.nodes and not graph.edges
