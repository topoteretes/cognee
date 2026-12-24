"""Task 2 of the ``from_entities`` global context index: rank, render, write.

Every test builds a ``DatasetContent`` by hand, so no database is involved.
"""

from importlib import import_module
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from cognee.tasks.memify.global_context_index.build_document_index import build_context_summaries
from cognee.tasks.memify.global_context_index.constants import ROOT_MAX_DOCUMENTS
from cognee.tasks.memify.global_context_index.models import DatasetContent, DatasetEntity

build_document_index_module = import_module(
    "cognee.tasks.memify.global_context_index.build_document_index"
)
persist_module = import_module("cognee.tasks.memify.global_context_index.persist")


def make_content(
    *,
    documents,
    document_by_chunk,
    entities,
    relations=(),
    existing_summary_texts=None,
    dataset_id="ds",
):
    """``entities`` maps entity id -> (name, type name, chunk ids); ``relations`` are triples."""
    return DatasetContent(
        dataset_id=dataset_id,
        document_names=dict(documents),
        document_by_chunk=dict(document_by_chunk),
        entities={
            entity_id: DatasetEntity(name=name, type_name=type_name, chunk_ids=frozenset(chunk_ids))
            for entity_id, (name, type_name, chunk_ids) in entities.items()
        },
        relations={(source_id, target_id): (text,) for source_id, target_id, text in relations},
        existing_summary_texts=dict(existing_summary_texts or {}),
    )


def two_document_content(**overrides):
    """Two documents sharing one dataset-wide entity, which therefore has idf 0."""
    return make_content(
        documents={"d1": "alpha.md", "d2": "beta.md"},
        document_by_chunk={"c1": "d1", "c2": "d1", "c3": "d2"},
        entities={
            "e_shared": ("Shared", "Thing", {"c1", "c2", "c3"}),
            "e_acme": ("Acme", "Organization", {"c1", "c2"}),
            "e_bob": ("Bob", "Person", {"c1"}),
            "e_cara": ("Cara", "Person", {"c3"}),
        },
        relations=[
            ("e_bob", "e_acme", "Bob works at Acme"),
            ("e_shared", "e_acme", "Shared relates to Acme"),
            ("e_acme", "e_cara", "Acme knows Cara"),
        ],
        **overrides,
    )


def index_texts(content):
    """Each bucket's text by document id, and the root's under ``"root"``."""
    return {
        summary.document_id or "root": summary.text for summary in build_context_summaries(content)
    }


# --- selection -------------------------------------------------------------


def test_entity_in_every_chunk_ranks_last_in_each_bucket_and_tops_the_root():
    texts = index_texts(two_document_content())

    # tf-idf scores it 0 -- it cannot tell the two documents apart -- so it comes
    # last, but it is still named while the bucket has room.
    assert texts["d1"].startswith("alpha.md\nPerson: Bob\nOrganization: Acme\nThing: Shared\n")
    assert texts["d2"] == "beta.md\nPerson: Cara\nThing: Shared"
    # The root ranks the same name the opposite way, by document frequency.
    assert "\nEntities: Shared, " in texts["root"]


def test_bucket_entities_are_ranked_by_term_frequency_times_idf():
    # alpha.md holds three of the seven chunks. Term frequency alone would put
    # Common second, idf alone would put Rare first and name order Common first;
    # only their product gives Often (3 x log 7/3), Rare (1 x log 7/1), Common
    # (2 x log 7/5).
    content = make_content(
        documents={"d1": "alpha.md", "d2": "beta.md"},
        document_by_chunk={
            "c1": "d1",
            "c2": "d1",
            "c3": "d1",
            "c4": "d2",
            "c5": "d2",
            "c6": "d2",
            "c7": "d2",
        },
        entities={
            "e_often": ("Often", "Thing", {"c1", "c2", "c3"}),
            "e_rare": ("Rare", "Thing", {"c1"}),
            "e_common": ("Common", "Thing", {"c1", "c2", "c4", "c5", "c6"}),
        },
    )

    assert index_texts(content)["d1"] == "alpha.md\nThing: Often, Rare, Common"


def test_equal_scores_always_render_in_the_same_order():
    content = make_content(
        documents={"d1": "alpha.md", "d2": "beta.md"},
        document_by_chunk={"c1": "d1", "c2": "d2"},
        entities={
            "a-id": ("Bruno", "Person", {"c1"}),
            "z-id": ("Alice", "Person", {"c1"}),
        },
    )

    # Same score, so the name breaks the tie - never the dict, set or id order.
    assert index_texts(content)["d1"] == "alpha.md\nPerson: Alice, Bruno"


def test_document_without_any_entities_gets_no_bucket():
    content = make_content(
        documents={"d1": "alpha.md", "d2": "beta.md"},
        document_by_chunk={"c1": "d1", "c2": "d2"},
        entities={"e_acme": ("Acme", "Organization", {"c1"})},
    )

    summaries = build_context_summaries(content)

    assert [summary.document_id for summary in summaries] == ["d1", None]


def test_empty_dataset_produces_no_summaries_at_all_not_even_a_root():
    content = make_content(
        documents={},
        document_by_chunk={},
        entities={},
        existing_summary_texts={"stale-bucket": "old", "stale-root": "old"},
    )

    assert build_context_summaries(content) == []


def test_one_chunk_dataset_still_names_every_entity():
    # One chunk means every entity has idf log(1/1) = 0, so nothing scores -- but the
    # bucket has room, so every name is still stated rather than dropped.
    names = [f"Name{index}" for index in range(8)]
    content = make_content(
        documents={"d1": "only.md"},
        document_by_chunk={"c1": "d1"},
        entities={f"e{index}": (name, "Person", {"c1"}) for index, name in enumerate(names)},
    )

    bucket, root = build_context_summaries(content)

    assert bucket.text == "only.md\nPerson: " + ", ".join(names)
    assert root.text.startswith("Topics: Person (8)\n")


# --- relations -------------------------------------------------------------


def test_relation_is_dropped_when_an_endpoint_is_not_in_this_bucket():
    texts = index_texts(two_document_content())

    # Cara belongs to the other document, so the line naming her cannot be stated here.
    assert texts["d1"].endswith("Thing: Shared\nBob works at Acme\nShared relates to Acme")


def test_relations_are_ranked_by_their_weaker_endpoint():
    # Ann is in one chunk, Bea and Cy in two, Dan in three, so in alpha.md Ann
    # scores highest, Bea and Cy in the middle, Dan lowest.
    content = make_content(
        documents={"d1": "alpha.md", "d2": "beta.md"},
        document_by_chunk={"c1": "d1", "c2": "d2", "c3": "d2", "c4": "d2"},
        entities={
            "e_ann": ("Ann", "Person", {"c1"}),
            "e_bea": ("Bea", "Person", {"c1", "c2"}),
            "e_cy": ("Cy", "Person", {"c1", "c2"}),
            "e_dan": ("Dan", "Person", {"c1", "c2", "c3"}),
        },
        relations=[
            ("e_ann", "e_dan", "Ann met Dan"),
            ("e_bea", "e_cy", "Bea met Cy"),
        ],
    )

    # The middle pair comes first. By sum or max, or by text, Ann's line would.
    assert index_texts(content)["d1"].endswith("\nBea met Cy\nAnn met Dan")


# --- rendering -------------------------------------------------------------


def test_bucket_text_leads_with_the_document_name_and_orders_types_by_best_entity():
    text = index_texts(two_document_content())["d1"]

    assert text == (
        "alpha.md\nPerson: Bob\nOrganization: Acme\nThing: Shared\n"
        "Bob works at Acme\nShared relates to Acme"
    )


def test_root_text_is_three_name_dense_lines():
    text = index_texts(two_document_content())["root"]

    assert text == (
        "Topics: Person (2), Organization (1), Thing (1)\n"
        "Entities: Shared, Acme, Bob, Cara\n"
        "Documents: alpha.md, beta.md"
    )


def test_root_document_line_reports_how_many_documents_it_left_out():
    document_count = ROOT_MAX_DOCUMENTS + 3
    content = make_content(
        documents={f"d{index}": f"doc{index:03d}.md" for index in range(document_count)},
        document_by_chunk={f"c{index}": f"d{index}" for index in range(document_count)},
        entities={},
    )

    assert index_texts(content)["root"].endswith(" (+3 more)")


def test_root_document_line_falls_back_to_the_id_of_a_document_with_no_name():
    # A chunk may carry no document_name: it is optional on DocumentChunk, and a
    # document whose name is blank leaves none behind either.
    content = make_content(documents={}, document_by_chunk={"c1": "d1"}, entities={})

    assert index_texts(content)["root"] == "Documents: d1"


# --- write path ------------------------------------------------------------


async def every_id_embedded(vector_engine, ids):
    """Every index node has its vector: the state a completed build leaves."""
    return set(ids)


@pytest.mark.asyncio
async def test_only_changed_nodes_are_written_and_everything_else_is_deleted(monkeypatch):
    """The whole point of deterministic text: a re-run over unchanged data writes nothing."""
    alpha, beta, root = build_context_summaries(two_document_content())
    content = two_document_content(
        existing_summary_texts={
            str(alpha.id): alpha.text,  # recomputed identically
            str(beta.id): "what the last run wrote",  # recomputed differently
            str(root.id): root.text,  # recomputed identically
            "bucket-of-a-deleted-document": "orphan",
        }
    )
    deleted, persisted, edges, routed, dropped_vectors = [], [], [], [], []
    sizes = []

    async def fake_engine():
        return SimpleNamespace(graph="graph", vector="vector")

    async def fake_delete(engine, node_ids):
        deleted.extend(node_ids)

    async def fake_drop_vectors(vector_engine, ids):
        assert vector_engine == "vector"
        dropped_vectors.extend(ids)

    async def fake_persist(summaries, ctx, rows_per_write):
        persisted.extend(summaries)
        sizes.append(rows_per_write)

    async def fake_edges(edges_by_relationship, engine, ctx=None):
        edges.append(edges_by_relationship)

    async def fake_sync_routes(dataset_id, desired, index_engine, rows_per_step):
        routed.append((dataset_id, [summary.id for summary in desired]))
        sizes.append(rows_per_step)

    monkeypatch.setattr(build_document_index_module, "get_unified_engine", fake_engine)
    monkeypatch.setattr(build_document_index_module, "delete_context_index_nodes", fake_delete)
    monkeypatch.setattr(
        build_document_index_module, "safe_delete_context_vectors", fake_drop_vectors
    )
    monkeypatch.setattr(build_document_index_module, "persist_context_summaries", fake_persist)
    monkeypatch.setattr(build_document_index_module, "persist_context_index_edges", fake_edges)
    monkeypatch.setattr(build_document_index_module, "sync_dataset_routes", fake_sync_routes)
    monkeypatch.setattr(build_document_index_module, "embedded_context_ids", every_id_embedded)

    changed = await build_document_index_module.build_document_index(content, rows_per_write=7)

    assert [summary.id for summary in changed] == [beta.id]
    assert [summary.id for summary in persisted] == [beta.id]
    # One size for the index's own write and for the copy to the routing collection.
    assert sizes == [7, 7]
    assert deleted == ["bucket-of-a-deleted-document"]
    # The changed bucket keeps its id, so its stale vector is dropped before the rewrite.
    assert dropped_vectors == [str(beta.id)]
    # The routing collection reconciles against the whole desired index, not the diff.
    assert routed == [("ds", [alpha.id, beta.id, root.id])]
    # One write carrying both edge sets, for the changed bucket only; the
    # summarizes edge targets the document.
    assert edges == [
        {
            "summarized_in": [(str(beta.id), str(root.id))],
            "summarizes": [(str(beta.id), "d2")],
        }
    ]


@pytest.mark.asyncio
async def test_a_rebuilt_root_relinks_every_surviving_bucket(monkeypatch):
    """A document deletion drops the root, and with it every other bucket's edge to
    it. The build that writes the root again links the unchanged buckets back,
    with the root edge only: their document edge was never touched."""
    alpha, beta, root = build_context_summaries(two_document_content())
    content = two_document_content(
        existing_summary_texts={
            str(alpha.id): alpha.text,  # unchanged, but its root edge is gone
            str(beta.id): "what the last run wrote",
            # no root: dropped by a document deletion
        }
    )
    edges = []

    async def fake_engine():
        return SimpleNamespace(graph="graph", vector="vector")

    async def noop(*args, **kwargs):
        return None

    async def fake_edges(edges_by_relationship, engine, ctx=None):
        edges.append(edges_by_relationship)

    monkeypatch.setattr(build_document_index_module, "get_unified_engine", fake_engine)
    monkeypatch.setattr(build_document_index_module, "delete_context_index_nodes", noop)
    monkeypatch.setattr(build_document_index_module, "safe_delete_context_vectors", noop)
    monkeypatch.setattr(build_document_index_module, "persist_context_summaries", noop)
    monkeypatch.setattr(build_document_index_module, "sync_dataset_routes", noop)
    monkeypatch.setattr(build_document_index_module, "persist_context_index_edges", fake_edges)
    monkeypatch.setattr(build_document_index_module, "embedded_context_ids", every_id_embedded)

    changed = await build_document_index_module.build_document_index(content)

    assert [summary.id for summary in changed] == [beta.id, root.id]
    assert edges == [
        {
            "summarized_in": [(str(beta.id), str(root.id)), (str(alpha.id), str(root.id))],
            "summarizes": [(str(beta.id), "d2")],
        }
    ]


@pytest.mark.asyncio
async def test_a_node_with_current_text_but_no_vector_is_embedded_again(monkeypatch, caplog):
    """SDK-2241: the graph node is written before its text is embedded, so a run
    stopped in between leaves a node whose text the next build computes again
    but which has no vector. Compared by text alone it was never rewritten, and
    the routing mirror, which copies its vector, failed on every later run."""
    alpha, beta, root = build_context_summaries(two_document_content())
    content = two_document_content(
        existing_summary_texts={
            str(alpha.id): alpha.text,  # current text and its vector
            str(beta.id): beta.text,  # current text, no vector
            str(root.id): root.text,  # current text, no vector
        }
    )
    persisted, dropped_vectors = [], []

    async def fake_engine():
        return SimpleNamespace(graph="graph", vector="vector")

    async def only_alpha_embedded(vector_engine, ids):
        assert vector_engine == "vector"
        return {str(alpha.id)} & set(ids)

    async def noop(*args, **kwargs):
        return None

    async def fake_drop_vectors(vector_engine, ids):
        dropped_vectors.extend(ids)

    async def fake_persist(summaries, ctx, rows_per_write=None):
        persisted.extend(summaries)

    monkeypatch.setattr(build_document_index_module, "get_unified_engine", fake_engine)
    monkeypatch.setattr(build_document_index_module, "embedded_context_ids", only_alpha_embedded)
    monkeypatch.setattr(build_document_index_module, "delete_context_index_nodes", noop)
    monkeypatch.setattr(
        build_document_index_module, "safe_delete_context_vectors", fake_drop_vectors
    )
    monkeypatch.setattr(build_document_index_module, "persist_context_summaries", fake_persist)
    monkeypatch.setattr(build_document_index_module, "persist_context_index_edges", noop)
    monkeypatch.setattr(build_document_index_module, "sync_dataset_routes", noop)

    with caplog.at_level("WARNING", logger="global_context_index"):
        changed = await build_document_index_module.build_document_index(content)

    assert [summary.id for summary in changed] == [beta.id, root.id]
    assert [summary.id for summary in persisted] == [beta.id, root.id]
    assert dropped_vectors == [str(beta.id), str(root.id)]
    assert "2 node(s) have no vector in GlobalContextSummary_text" in caplog.text


class _VectorStoreThatMustNotBeRead:
    """A store that fails a read of the index collection, as one does before its first write."""

    async def retrieve(self, collection_name, data_point_ids, **kwargs):
        raise AssertionError(f"{collection_name} was read before anything was written to it")


@pytest.mark.asyncio
async def test_a_first_build_does_not_read_the_vector_collection(monkeypatch):
    """Nothing is stored yet, so nothing can be missing its vector: the collection
    does not exist before the first write, and not every store answers a read of it."""
    content = two_document_content()  # no stored summaries
    persisted = []

    async def fake_engine():
        return SimpleNamespace(graph="graph", vector=_VectorStoreThatMustNotBeRead())

    async def fake_persist(summaries, ctx, rows_per_write=None):
        persisted.extend(summaries)

    async def noop(*args, **kwargs):
        return None

    monkeypatch.setattr(build_document_index_module, "get_unified_engine", fake_engine)
    monkeypatch.setattr(build_document_index_module, "persist_context_summaries", fake_persist)
    for name in (
        "delete_context_index_nodes",
        "safe_delete_context_vectors",
        "persist_context_index_edges",
        "sync_dataset_routes",
    ):
        monkeypatch.setattr(build_document_index_module, name, noop)

    # The real embedded_context_ids runs: with no stored summary it asks the store nothing.
    changed = await build_document_index_module.build_document_index(content)

    assert len(changed) == len(persisted) == 3


@pytest.mark.parametrize("root_text_is_current", [True, False])
@pytest.mark.asyncio
async def test_a_repair_links_every_bucket_again(monkeypatch, root_text_is_current):
    """The edges are written after the vectors, so the run that left a node without a
    vector wrote no edge either: an unchanged bucket that has its vector is linked too.
    That holds as well when the dataset changed before the repair, so that the
    node without a vector is no longer stored with current text."""
    alpha, beta, root = build_context_summaries(two_document_content())
    content = two_document_content(
        existing_summary_texts={
            str(alpha.id): alpha.text,  # current text and its vector
            str(beta.id): beta.text,  # current text and its vector
            # no vector
            str(root.id): root.text if root_text_is_current else "what the stopped run wrote",
        }
    )
    edges = []
    asked = []

    async def fake_engine():
        return SimpleNamespace(graph="graph", vector="vector")

    async def root_not_embedded(vector_engine, ids):
        asked.extend(ids)
        return set(ids) - {str(root.id)}

    async def noop(*args, **kwargs):
        return None

    async def fake_edges(edges_by_relationship, engine, ctx=None):
        edges.append(edges_by_relationship)

    monkeypatch.setattr(build_document_index_module, "get_unified_engine", fake_engine)
    monkeypatch.setattr(build_document_index_module, "embedded_context_ids", root_not_embedded)
    monkeypatch.setattr(build_document_index_module, "persist_context_index_edges", fake_edges)
    for name in (
        "delete_context_index_nodes",
        "safe_delete_context_vectors",
        "persist_context_summaries",
        "sync_dataset_routes",
    ):
        monkeypatch.setattr(build_document_index_module, name, noop)

    changed = await build_document_index_module.build_document_index(content)

    # Every stored node is asked about, the one whose text changed included.
    assert sorted(asked) == sorted([str(alpha.id), str(beta.id), str(root.id)])
    assert [summary.id for summary in changed] == [root.id]
    assert edges == [
        {
            "summarized_in": [(str(alpha.id), str(root.id)), (str(beta.id), str(root.id))],
            "summarizes": [(str(alpha.id), "d1"), (str(beta.id), "d2")],
        }
    ]


@pytest.mark.asyncio
async def test_no_summary_is_embedded_when_the_vector_collection_does_not_exist():
    from cognee.infrastructure.databases.vector.exceptions import CollectionNotFoundError

    class StoreWithoutTheCollection:
        async def retrieve(self, collection_name, data_point_ids):
            raise CollectionNotFoundError("GlobalContextSummary_text does not exist")

    assert await persist_module.embedded_context_ids(StoreWithoutTheCollection(), ["a"]) == set()


class _InMemoryVectorStore:
    """A vector store holding rows by id; enough for the index and the routing mirror."""

    def __init__(self, collection):
        self.collection = collection
        self.rows = {}  # id -> payload, vector included under "vector"

    async def retrieve(self, collection_name, data_point_ids, *, include_vector=False):
        assert collection_name == self.collection
        return [
            SimpleNamespace(
                id=UUID(row_id),
                payload={
                    key: value
                    for key, value in self.rows[row_id].items()
                    if include_vector or key != "vector"
                },
            )
            for row_id in map(str, data_point_ids)
            if row_id in self.rows
        ]

    async def delete_data_points(self, collection_name, data_point_ids):
        assert collection_name == self.collection
        for row_id in data_point_ids:
            self.rows.pop(str(row_id), None)

    async def upsert_raw_vectors(self, collection_name, points, payload_schema=None):
        assert collection_name == self.collection
        for point in points:
            self.rows[str(point["id"])] = {**point["payload"], "vector": point["vector"]}

    async def compact(self, collection_name=None):
        return None


@pytest.mark.asyncio
async def test_a_run_stopped_between_node_write_and_embedding_heals_on_the_next_run(
    monkeypatch,
):
    """SDK-2241 end to end, through the real routing sync: the first run is stopped
    after the graph write (a killed process, a failed embedding call) and leaves
    index nodes without vectors. The next run embeds them and completes instead
    of raising "index row(s) ... have no vector" forever."""
    from cognee.modules.search.dataset_routing import DATASET_ROUTE_COLLECTION, dataset_route_ids
    from cognee.tasks.memify.global_context_index.constants import (
        GLOBAL_CONTEXT_SUMMARY_COLLECTION,
    )

    index_module = import_module("cognee.modules.search.dataset_routing.index")
    dataset_id = str(uuid4())
    documents = {"d1": uuid4(), "d2": uuid4()}

    def content_with(existing_summary_texts):
        return make_content(
            documents={str(documents["d1"]): "alpha.md", str(documents["d2"]): "beta.md"},
            document_by_chunk={
                "c1": str(documents["d1"]),
                "c2": str(documents["d1"]),
                "c3": str(documents["d2"]),
            },
            entities={
                "e_acme": ("Acme", "Organization", {"c1", "c2"}),
                "e_cara": ("Cara", "Person", {"c3"}),
            },
            existing_summary_texts=existing_summary_texts,
            dataset_id=dataset_id,
        )

    graph_texts = {}  # the index nodes in the graph, by id
    index_store = _InMemoryVectorStore(GLOBAL_CONTEXT_SUMMARY_COLLECTION)
    routing_store = _InMemoryVectorStore(DATASET_ROUTE_COLLECTION)
    killed = {"first run": True}

    async def persist_graph_then_vectors(summaries, ctx, rows_per_write=None):
        """add_data_points' order: the graph row first, then the embedded text."""
        for summary in summaries:
            graph_texts[str(summary.id)] = summary.text
        if killed.pop("first run", False):
            raise RuntimeError("process killed before the embedding was written")
        await index_store.upsert_raw_vectors(
            GLOBAL_CONTEXT_SUMMARY_COLLECTION,
            [
                {"id": summary.id, "vector": [1.0, 0.0], "payload": {"text": summary.text}}
                for summary in summaries
            ],
        )

    async def fake_engine():
        return SimpleNamespace(graph="graph", vector=index_store)

    async def noop(*args, **kwargs):
        return None

    async def routing_engine():
        return routing_store

    async def data_ids(dataset_ids):
        return {UUID(dataset_id): list(documents.values())}

    async def width_matches(engine):
        return True

    monkeypatch.setattr(build_document_index_module, "get_unified_engine", fake_engine)
    monkeypatch.setattr(build_document_index_module, "delete_context_index_nodes", noop)
    monkeypatch.setattr(build_document_index_module, "persist_context_index_edges", noop)
    monkeypatch.setattr(
        build_document_index_module, "persist_context_summaries", persist_graph_then_vectors
    )
    monkeypatch.setattr(index_module, "backend_access_control_enabled", lambda: True)
    monkeypatch.setattr(index_module, "get_dataset_route_engine", routing_engine)
    monkeypatch.setattr(index_module, "get_data_ids_by_dataset", data_ids)
    monkeypatch.setattr(index_module, "routing_width_matches", width_matches)

    with pytest.raises(RuntimeError, match="process killed"):
        await build_document_index_module.build_document_index(content_with({}))
    assert len(graph_texts) == 3 and index_store.rows == {}

    changed = await build_document_index_module.build_document_index(
        content_with(dict(graph_texts))
    )

    expected_ids = set(dataset_route_ids(dataset_id, list(documents.values())))
    assert {str(summary.id) for summary in changed} == expected_ids
    assert set(index_store.rows) == expected_ids
    assert set(routing_store.rows) == expected_ids


# --- deletion ----------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("had_index", [True, False])
async def test_removing_a_document_deletes_its_bucket_and_the_root_by_id(monkeypatch, had_index):
    """Explicit ids, so it works on a ledger graph as on a graph-provenance one:
    the bucket id derives from the Data row like the routing row's, and the root
    names every document. It reports whether any of them existed: once they are
    deleted nothing else tells an emptied index from a dataset never indexed."""
    from cognee.tasks.memify.global_context_index.constants import (
        GLOBAL_CONTEXT_SUMMARY_COLLECTION,
    )
    from cognee.tasks.memify.global_context_index.ids import (
        create_document_bucket_id,
        create_root_summary_id,
    )

    dataset_id, data_id = uuid4(), uuid4()
    calls = []

    class Graph:
        async def get_nodes(self, node_ids):
            calls.append(("lookup", list(node_ids)))
            return [{"id": node_ids[-1], "type": "GlobalContextSummary"}] if had_index else []

        async def delete_nodes(self, node_ids):
            calls.append(("graph", list(node_ids)))

    class Vector:
        async def delete_data_points(self, collection, ids):
            calls.append(("vector", collection, list(ids)))

    async def fake_engine():
        return SimpleNamespace(graph=Graph(), vector=Vector())

    monkeypatch.setattr(persist_module, "get_unified_engine", fake_engine)

    assert await persist_module.remove_document_index(dataset_id, [data_id]) is had_index

    bucket = create_document_bucket_id(str(dataset_id), str(data_id))
    root = create_root_summary_id(str(dataset_id))
    assert calls == [
        ("lookup", [str(bucket), str(root)]),
        ("graph", [str(bucket), str(root)]),
        ("vector", GLOBAL_CONTEXT_SUMMARY_COLLECTION, [bucket, root]),
    ]
