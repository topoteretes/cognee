"""docmem's store (docmem.kb) on nanolance: node ids, nested edges, index collections, excluded fields,
the edge patterns that replace Cypher, deletes and vector search. A small deterministic embedder stands
in for the model, so no download is needed."""

import asyncio

import numpy as np
import pytest
from pydantic import Field

pytest.importorskip("nanolance")

from docmem import kb


class FakeEmbedder:
    spec, dims = "fake:test", 8

    def embed(self, texts):
        out = []
        for t in texts:
            v = np.zeros(self.dims, dtype=np.float32)
            for w in t.lower().split():
                v[sum(map(ord, w)) % self.dims] += 1.0
            out.append(v / (np.linalg.norm(v) or 1.0))
        return out


class Doc(kb.DataPoint):
    name: str
    key: str
    title: str
    metadata: dict = {"index_fields": ["title"], "identity_fields": ["key"]}


class Part(kb.DataPoint):
    name: str
    key: str
    secret: str = Field(default="", exclude=True)
    doc: Doc
    tags: list[Doc] = []
    metadata: dict = {"index_fields": ["secret"], "identity_fields": ["key"]}


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def store(tmp_path):
    return kb.KB(tmp_path, FakeEmbedder())


def test_ids_come_from_identity_fields():
    a = Doc(name="u", key="k1", title="A")
    b = Doc(name="other", key="k1", title="B")
    assert a.id == b.id and a.id != Doc(name="u", key="k2", title="A").id
    assert a.id != Part(name="u", key="k1", doc=a).id  # the type is part of the identity


def test_nested_fields_are_edges_and_excluded_fields_are_not_stored(store):
    d, t = Doc(name="file://a", key="d", title="Alpha"), Doc(name="file://t", key="t", title="Tag")
    p = Part(name="file://a", key="p", secret="hidden words", doc=d, tags=[t])
    run(store.add_data_points([p]))
    nodes = {n["id"]: n for n in run(store.get_nodes([p.id, d.id, t.id]))}
    assert set(nodes) == {p.id, d.id, t.id}
    assert (
        "secret" not in nodes[p.id]
        and nodes[d.id]["title"] == "Alpha"
        and nodes[p.id]["type"] == "Part"
    )
    assert sorted((s, r) for s, _, r, _ in store.edges(src=[p.id])) == [
        (p.id, "doc"),
        (p.id, "tags"),
    ]
    # every reached node's index fields are embedded, the excluded one included
    assert run(store.has_collection("Part_secret")) and run(store.has_collection("Doc_title"))
    assert [h.id for h in run(store.retrieve("Part_secret", [p.id]))] == [p.id]


def test_graph_only_writes_no_vectors(store):
    run(store.add_data_points([Doc(name="u", key="d", title="T")], graph_only=True))
    assert not run(store.has_collection("Doc_title"))


def test_filtered_nodes_and_typed_edge_patterns(store):
    d = Doc(name="file://a", key="d", title="Alpha")
    p1, p2 = (Part(name="file://a", key=k, doc=d) for k in ("p1", "p2"))
    run(store.add_data_points([p1, p2], graph_only=True))
    nodes, edges = run(store.get_filtered_graph_data([{"type": ["Part"], "name": ["file://a"]}]))
    assert {n[0] for n in nodes} == {p1.id, p2.id} and edges == []
    assert {s for s, *_ in store.edges(rels=["doc"], dst=[d.id], src_type="Part")} == {p1.id, p2.id}
    assert store.edges(rels=["doc"], dst=[d.id], src_type="Doc") == []
    run(store.add_edges([(d.id, p1.id, "rel:1", {"w": 1}), (d.id, p2.id, "rel", {})]))
    assert sorted(r for _, _, r, _ in store.edges(rels=["rel"], rel_prefix="rel:")) == [
        "rel",
        "rel:1",
    ]
    assert store.edges(rels=["rel"], rel_prefix="rel:", src=[d.id], dst=[p1.id])[0][3] == {"w": 1}


def test_upsert_replaces_and_delete_removes_touching_edges(store):
    d = Doc(name="u", key="d", title="Old")
    p = Part(name="u", key="p", doc=d)
    run(store.add_data_points([p], graph_only=True))
    run(store.add_data_points([Doc(name="u", key="d", title="New")], graph_only=True))
    assert run(store.get_nodes([d.id]))[0]["title"] == "New"
    run(store.delete_nodes([d.id]))
    assert run(store.get_nodes([d.id])) == [] and store.edges(src=[p.id]) == []
    run(store.delete_edge_triples([kb.EdgeIdentity(p.id, d.id, "doc")]))  # already gone: no error


def test_search_is_cosine_distance_closest_first(store):
    docs = [
        Doc(name="u", key=k, title=t) for k, t in (("a", "retry budget"), ("b", "deploy tuesday"))
    ]
    run(store.add_data_points(docs))
    hits = run(store.search("Doc_title", query_text="retry budget", limit=2))
    assert [h.id for h in hits] == [docs[0].id, docs[1].id]
    assert hits[0].score == pytest.approx(0.0, abs=1e-5) and hits[0].score < hits[1].score
    v = run(store.retrieve("Doc_title", [docs[0].id], include_vector=True))[0].payload["vector"]
    assert len(v) == FakeEmbedder.dims
    run(store.delete_data_points("Doc_title", [docs[0].id]))
    assert [h.id for h in run(store.search("Doc_title", query_text="retry", limit=5))] == [
        docs[1].id
    ]


class _Enc:
    def __init__(self, overflowing):
        self.overflowing = overflowing


class _StubFast:
    """fastembed's TextEmbedding as far as the Embedder uses it: a text over LIMIT characters 'overflows';
    a text embeds as [len, count of 'a', 1, 0...]."""

    LIMIT = 15

    def __init__(self):
        self.model = self
        self.tokenizer = self
        self.calls = []

    def encode_batch(self, texts):
        return [_Enc([1] if len(t) > self.LIMIT else []) for t in texts]

    def embed(self, texts, batch_size=None):
        self.calls += list(texts)
        return [
            np.array([len(t), t.count("a"), 1.0, 0, 0, 0, 0, 0], dtype=np.float32) for t in texts
        ]


def _stub_embedder():
    e = object.__new__(kb.Embedder)
    e.spec, e.dims, e.model, e._client = "fastembed:stub", 8, "stub", None
    e._fast = _StubFast()
    return e


def test_embedder_zero_vector_for_empty_and_splits_long_text_like_cognee():
    e = _stub_embedder()
    short, empty, long = (
        "abc",
        "  ",
        "a" * 9 + "b" * 9,
    )  # 18 chars > 15: two overlapping halves of 12
    vs = e.embed([short, empty, long])
    assert vs[0].tolist()[:3] == [3, 1, 1] and not vs[1].any()
    left, right = long[:12], long[6:]
    assert left in e._fast.calls and right in e._fast.calls and long not in e._fast.calls
    expect = (np.array([12, 9, 1, 0, 0, 0, 0, 0]) + np.array([12, 3, 1, 0, 0, 0, 0, 0])) / 2
    assert np.allclose(vs[2], expect)


def test_embedder_splits_again_while_a_half_is_still_too_long():
    e = _stub_embedder()
    e.embed(["x" * 30])  # halves of 20 are still over 15: each splits again, into parts of 14
    assert e._fast.calls and all(len(c) <= _StubFast.LIMIT for c in e._fast.calls)
    assert len(e._fast.calls) == 4
