"""Task 1 of the ``from_entities`` global context index: raw graph rows to ``DatasetContent``.

The graph engine and the dataset's data records are faked; rows are given as
every adapter returns them, and read the way the task reads them: a page of
documents at a time, by neighbourhood.
"""

import gc
import weakref
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from cognee.modules.pipelines.models import PipelineContext
from cognee.tasks.memify.global_context_index.build_document_index import build_context_summaries
from cognee.tasks.memify.global_context_index.models import DatasetContent, DatasetEntity

load_dataset_content_module = import_module(
    "cognee.tasks.memify.global_context_index.load_dataset_content"
)


def node(node_id, **attributes):
    """A raw adapter row: ``(id, properties)``, every property the node carries."""
    return (node_id, attributes)


def edge(source, target, relationship_name, **attributes):
    return (source, target, relationship_name, attributes)


class Graph:
    """Nodes and edges read as the adapters read them, with a record of every read."""

    def __init__(self, nodes, edges):
        self.nodes = dict(nodes)
        self.edges = list(edges)
        # As cognify stores a chunk: linked to the document its ``document_id`` names.
        for chunk_id, attributes in nodes:
            document_id = attributes.get("document_id")
            if attributes.get("type") == "DocumentChunk" and document_id:
                self.nodes.setdefault(document_id, {"type": "TextDocument"})
                self.edges.append(edge(chunk_id, document_id, "is_part_of"))
        self.neighborhood_reads = []
        self.typed_reads = []

    async def get_neighborhood(self, ids, depth=1, edge_types=None):
        # Like the adapters: edge_types limits the neighbours reached, and every edge
        # among the reached nodes comes back.
        self.neighborhood_reads.append((list(ids), edge_types))
        seeds = set(ids)
        reached = set(seeds)
        for source, target, relationship, _ in self.edges:
            if edge_types and relationship not in edge_types:
                continue
            if source in seeds or target in seeds:
                reached.update((source, target))
        return (
            [(key, dict(value)) for key, value in self.nodes.items() if key in reached],
            [item for item in self.edges if item[0] in reached and item[1] in reached],
        )

    async def get_filtered_graph_data(self, filters, *, include_edges=True):
        self.typed_reads.append((filters, include_edges))
        types = filters[0]["type"]
        return [
            (key, dict(value)) for key, value in self.nodes.items() if value.get("type") in types
        ], []


class Row(dict):
    """A row that can be weakly referenced, to see when the reader lets it go."""


class RowTrackingGraph(Graph):
    """Hands out fresh rows, and notes at the start of each read how many rows of earlier
    reads something still holds."""

    def __init__(self, nodes, edges):
        super().__init__(nodes, edges)
        self.rows = []
        self.held_at_read = []  # (what the read is for, earlier rows still alive)

    def _note_rows_still_held(self, read):
        gc.collect()
        self.held_at_read.append((read, sum(row() is not None for row in self.rows)))

    async def get_neighborhood(self, ids, depth=1, edge_types=None):
        assert edge_types
        self._note_rows_still_held(edge_types[0])
        nodes, edges = await super().get_neighborhood(ids, depth=depth, edge_types=edge_types)
        nodes = [(key, Row(value)) for key, value in nodes]
        edges = [
            (source, target, name, Row(properties)) for source, target, name, properties in edges
        ]
        self.rows.extend(weakref.ref(row) for _, row in nodes)
        self.rows.extend(weakref.ref(item[3]) for item in edges)
        return nodes, edges

    async def get_filtered_graph_data(self, filters, *, include_edges=True):
        self._note_rows_still_held("index nodes")
        return await super().get_filtered_graph_data(filters, include_edges=include_edges)


async def load(
    monkeypatch,
    nodes,
    edges,
    *,
    dataset_id,
    document_ids,
    graph=None,
    documents_per_page=50,
    published_names=None,
):
    """Run the task for a dataset whose data records are ``document_ids``."""
    graph = graph or Graph(nodes, edges)
    monkeypatch.setattr(
        load_dataset_content_module, "get_graph_engine", AsyncMock(return_value=graph)
    )
    monkeypatch.setattr(
        load_dataset_content_module,
        "get_dataset_data",
        AsyncMock(
            return_value=[
                SimpleNamespace(
                    id=document_id,
                    name=(published_names or {}).get(document_id),
                    raw_data_location=None,
                )
                for document_id in document_ids
            ]
        ),
    )
    ctx = PipelineContext(dataset=SimpleNamespace(id=dataset_id))
    return await load_dataset_content_module.load_dataset_content(
        None, ctx, documents_per_page=documents_per_page
    )


@pytest.mark.asyncio
async def test_graph_rows_are_reshaped_into_content_and_skip_unusable_nodes(monkeypatch):
    dataset_id = str(uuid4())
    nodes = [
        node("c1", type="DocumentChunk", document_id="d1", document_name="alpha.md"),
        node("c2", type="DocumentChunk"),  # no document, so it counts nowhere
        node("e_acme", type="Entity", name="  Acme  "),
        node("e_bob", type="Entity", name="Bob"),
        node("e_blank", type="Entity", name="   "),
        node("e_unmentioned", type="Entity", name="Only in an ontology"),
        node("t_org", type="EntityType", name="Organization"),
        node("mine", type="GlobalContextSummary", dataset_id=dataset_id, text="kept"),
        node("theirs", type="GlobalContextSummary", dataset_id=str(uuid4()), text="dropped"),
        node("legacy", type="GlobalContextSummary", dataset_id=None, text="ignored"),
        node("hidden", type="Entity", name="Internal", is_internal=True),
    ]
    edges = [
        edge("c1", "e_acme", "contains"),
        edge("c1", "e_bob", "contains"),
        edge("c1", "e_blank", "contains"),
        edge("c1", "hidden", "contains"),
        edge("c2", "e_acme", "contains"),
        edge("e_acme", "t_org", "is_a"),
        edge("e_bob", "e_acme", "works_at", edge_text="  Bob works at   Acme "),
        edge("e_acme", "e_blank", "related_to", edge_text="Acme relates to nothing"),
    ]

    content = await load(
        monkeypatch,
        nodes,
        edges,
        dataset_id=dataset_id,
        document_ids={"d1"},
        published_names={"d1": "alpha.md"},
    )

    assert content.dataset_id == dataset_id
    assert content.document_by_chunk == {"c1": "d1"}
    assert content.document_names == {"d1": "alpha.md"}
    # The chunk with no document counts nowhere, an entity no chunk mentions is not
    # the dataset's, and a relation to the unnamed endpoint is not kept either.
    assert content.entities == {
        "e_acme": DatasetEntity(name="Acme", type_name="Organization", chunk_ids=frozenset({"c1"})),
        "e_bob": DatasetEntity(name="Bob", type_name="Entity", chunk_ids=frozenset({"c1"})),
    }
    assert content.relations == {("e_bob", "e_acme"): ("Bob works at Acme",)}
    assert content.existing_summary_texts == {"mine": "kept"}


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("documents_per_page", [1, 5, 50])
async def test_renamed_document_uses_published_name_in_bucket_and_root(
    monkeypatch, reverse, documents_per_page
):
    # An update keeps old chunks. A later update can write the graph before its
    # publish fails, so even the document node may be ahead of the published row.
    nodes = [
        node("d1", type="TextDocument", name="unpublished.md"),
        node("kept", type="DocumentChunk", document_id="d1", document_name="old.md"),
        node("edited", type="DocumentChunk", document_id="d1", document_name="new name.md"),
        node("e", type="Entity", name="Acme"),
    ]
    if reverse:
        nodes.reverse()
    content = await load(
        monkeypatch,
        nodes,
        [edge("kept", "e", "contains"), edge("edited", "e", "contains")],
        dataset_id=str(uuid4()),
        document_ids={"d1", "empty"},
        published_names={"d1": "  new   name.md ", "empty": "empty.md"},
        documents_per_page=documents_per_page,
    )

    assert content.document_names == {"d1": "new name.md"}
    assert content.document_by_chunk == {"kept": "d1", "edited": "d1"}
    bucket, root = build_context_summaries(content)
    assert bucket.document_id == "d1"
    assert bucket.text.splitlines()[0] == "new name.md"
    assert root.text.splitlines()[-1] == "Documents: new name.md"


@pytest.mark.asyncio
async def test_chunks_of_another_datasets_documents_are_left_out_with_their_entities(monkeypatch):
    # Datasets sharing one database (backend access control off) share its chunks.
    nodes = [
        node("c1", type="DocumentChunk", document_id="d1", document_name="ours.md"),
        node("c2", type="DocumentChunk", document_id="d2", document_name="theirs.md"),
        node("e_shared", type="Entity", name="Shared"),
        node("e_theirs", type="Entity", name="Theirs"),
    ]
    edges = [
        edge("c1", "e_shared", "contains"),
        edge("c2", "e_shared", "contains"),
        edge("c2", "e_theirs", "contains"),
        edge("e_shared", "e_theirs", "related_to", edge_text="Shared meets Theirs"),
    ]

    content = await load(monkeypatch, nodes, edges, dataset_id=str(uuid4()), document_ids={"d1"})

    assert content.document_by_chunk == {"c1": "d1"}
    assert content.entities == {
        "e_shared": DatasetEntity(name="Shared", type_name="Entity", chunk_ids=frozenset({"c1"}))
    }
    # Their entity is not ours, so neither is the relation to it.
    assert content.relations == {}


@pytest.mark.asyncio
async def test_a_chunk_that_names_another_datasets_document_counts_nowhere(monkeypatch):
    """It is reached from our document, but its ``document_id`` says whose it is."""
    nodes = [
        node("c1", type="DocumentChunk", document_id="d1"),
        node("c_stray", type="DocumentChunk", document_id="d_theirs"),
        node("e_ours", type="Entity", name="Ours"),
        node("e_stray", type="Entity", name="Stray"),
    ]
    edges = [
        edge("c1", "e_ours", "contains"),
        edge("c_stray", "e_stray", "contains"),
        edge("c_stray", "d1", "is_part_of"),
        edge("e_ours", "e_stray", "related_to", edge_text="Ours meets Stray"),
    ]

    content = await load(monkeypatch, nodes, edges, dataset_id=str(uuid4()), document_ids={"d1"})

    assert content.document_by_chunk == {"c1": "d1"}
    assert content.document_name("d1") == "d1"
    assert list(content.entities) == ["e_ours"]
    assert content.relations == {}


@pytest.mark.asyncio
async def test_entity_without_a_type_edge_falls_back_to_the_default_type(monkeypatch):
    nodes = [
        node("c1", type="DocumentChunk", document_id="d1"),
        node("e_acme", type="Entity", name="Acme"),
    ]
    edges = [edge("c1", "e_acme", "contains")]

    content = await load(monkeypatch, nodes, edges, dataset_id=str(uuid4()), document_ids={"d1"})

    assert content.entities["e_acme"].type_name == "Entity"


@pytest.mark.asyncio
async def test_an_entity_with_several_types_takes_the_one_that_sorts_first(monkeypatch):
    nodes = [
        node("c1", type="DocumentChunk", document_id="d1"),
        node("e_acme", type="Entity", name="Acme"),
        node("t_org", type="EntityType", name="Organization"),
        node("t_company", type="EntityType", name="Company"),
    ]
    edges = [
        edge("c1", "e_acme", "contains"),
        edge("e_acme", "t_org", "is_a"),
        edge("e_acme", "t_company", "is_a"),
    ]

    content = await load(monkeypatch, nodes, edges, dataset_id=str(uuid4()), document_ids={"d1"})

    assert content.entities["e_acme"].type_name == "Company"


@pytest.mark.asyncio
async def test_a_dataset_without_documents_or_chunks_has_no_content(monkeypatch):
    dataset_id = str(uuid4())
    nodes = [node("old", type="GlobalContextSummary", dataset_id=dataset_id, text="left over")]

    empty = await load(monkeypatch, nodes, [], dataset_id=dataset_id, document_ids=set())
    uncognified = await load(monkeypatch, nodes, [], dataset_id=dataset_id, document_ids={"d1"})

    for content in (empty, uncognified):
        assert content.document_by_chunk == {}
        assert content.entities == {}
        # The index a deleted document left behind is still found, so the build removes it.
        assert content.existing_summary_texts == {"old": "left over"}


# --- reading a page of documents at a time -----------------------------------


def company_dataset(documents=7):
    """Documents of two chunks each; neighbours share an entity and each states a relation."""
    nodes = [
        node("t_company", type="EntityType", name="Company"),
        node("t_person", type="EntityType", name="Person"),
        node("e_group", type="Entity", name="Group", description="x" * 2_000),
    ]
    edges = [edge("e_group", "t_company", "is_a")]
    for index in range(documents):
        document_id = f"d{index}"
        company, person, shared = f"e_company_{index}", f"e_person_{index}", f"e_shared_{index}"
        nodes += [
            node(company, type="Entity", name=f"Company {index}"),
            node(person, type="Entity", name=f"Person {index}"),
        ]
        edges += [
            edge(company, "t_company", "is_a"),
            edge(person, "t_person", "is_a"),
            edge(person, company, "works_at", edge_text=f"Person {index} works at Company {index}"),
            edge(company, "e_group", "part_of", edge_text=f"Company {index} is part of Group"),
        ]
        if index % 2 == 0:
            nodes.append(node(shared, type="Entity", name=f"Shared {index}"))
        else:
            shared = f"e_shared_{index - 1}"  # the entity the document before it introduced
        edges.append(edge(company, shared, "uses", edge_text=f"Company {index} uses {shared}"))
        for part in (0, 1):
            chunk_id = f"c{index}_{part}"
            nodes.append(
                node(
                    chunk_id,
                    type="DocumentChunk",
                    document_id=document_id,
                    document_name=f"doc {index}.md",
                    text="long text " * 500,
                )
            )
            mentioned = (company, person, "e_group") if part == 0 else (company, shared)
            edges += [edge(chunk_id, entity_id, "contains") for entity_id in mentioned]
    # Company 0 and Company 5 are never in one document: nothing ranks this relation.
    edges.append(
        edge("e_company_0", "e_company_5", "rivals", edge_text="Company 0 rivals Company 5")
    )
    return nodes, edges, {f"d{index}" for index in range(documents)}


def content_of_one_read(nodes, edges, dataset_id, document_ids) -> DatasetContent:
    """The content as one read of the whole graph gives it: every node, every edge."""
    module = load_dataset_content_module
    graph_nodes = module._parse_nodes(nodes, dataset_id, document_ids)
    graph_edges = module._parse_edges(edges, graph_nodes)
    mentioned = graph_edges.chunks_by_entity
    return DatasetContent(
        dataset_id=dataset_id,
        document_names={
            attrs["document_id"]: attrs["document_name"]
            for _, attrs in nodes
            if attrs.get("type") == "DocumentChunk"
        },
        document_by_chunk=graph_nodes.document_by_chunk,
        entities={
            entity_id: DatasetEntity(
                name=graph_nodes.entity_names[entity_id],
                type_name=graph_edges.type_by_entity.get(entity_id, "Entity"),
                chunk_ids=frozenset(chunk_ids),
            )
            for entity_id, chunk_ids in mentioned.items()
        },
        relations={
            pair: tuple(edge_texts.values())
            for pair, edge_texts in graph_edges.relations.items()
            if pair[0] in mentioned and pair[1] in mentioned
        },
        existing_summary_texts=graph_nodes.existing_summary_texts,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("documents_per_page", [1, 2, 3, 50])
async def test_pages_give_the_index_one_read_of_the_whole_graph_does(
    monkeypatch, documents_per_page
):
    dataset_id = str(uuid4())
    nodes, edges, document_ids = company_dataset()

    paged = await load(
        monkeypatch,
        nodes,
        edges,
        dataset_id=dataset_id,
        document_ids=document_ids,
        documents_per_page=documents_per_page,
        published_names={f"d{i}": f"doc {i}.md" for i in range(len(document_ids))},
    )
    whole = content_of_one_read(nodes, edges, dataset_id, document_ids)

    assert paged.document_by_chunk == whole.document_by_chunk
    assert paged.document_names == whole.document_names
    assert paged.entities == whole.entities
    # Every relation between two entities one document mentions is read, once.
    assert ("e_person_3", "e_company_3") in paged.relations
    assert all(len(texts) == 1 for texts in paged.relations.values())
    assert set(paged.relations) <= set(whole.relations)
    # The index built from the pages is the index built from the whole graph, text for text.
    assert [(str(summary.id), summary.text) for summary in build_context_summaries(paged)] == [
        (str(summary.id), summary.text) for summary in build_context_summaries(whole)
    ]
    assert len(build_context_summaries(paged)) == 8  # seven buckets and the root


@pytest.mark.asyncio
async def test_no_read_covers_more_than_a_page_of_documents(monkeypatch):
    nodes, edges, document_ids = company_dataset()
    graph = Graph(nodes, edges)

    await load(
        monkeypatch,
        nodes,
        edges,
        dataset_id=str(uuid4()),
        document_ids=document_ids,
        graph=graph,
        documents_per_page=2,
    )

    document_reads = [ids for ids, types in graph.neighborhood_reads if types == ["is_part_of"]]
    chunk_reads = [ids for ids, types in graph.neighborhood_reads if types == ["contains"]]
    assert document_reads == [["d0", "d1"], ["d2", "d3"], ["d4", "d5"], ["d6"]]
    # Each page's chunks are read with their own documents, never split and never all at once.
    assert [len(ids) for ids in chunk_reads] == [4, 4, 4, 2]
    # Chunks and entities are never read by type: only the index's own nodes are.
    assert graph.typed_reads == [([{"type": ["GlobalContextSummary"]}], False)]


@pytest.mark.asyncio
async def test_an_entity_is_typed_once_however_many_documents_mention_it(monkeypatch):
    nodes, edges, document_ids = company_dataset()
    graph = Graph(nodes, edges)

    content = await load(
        monkeypatch,
        nodes,
        edges,
        dataset_id=str(uuid4()),
        document_ids=document_ids,
        graph=graph,
        documents_per_page=1,
    )

    typed = [
        entity for ids, types in graph.neighborhood_reads if types == ["is_a"] for entity in ids
    ]
    assert sorted(typed) == sorted(set(typed))  # no entity asked for twice
    assert typed.count("e_group") == 1  # every document mentions it
    assert content.entities["e_group"].type_name == "Company"
    assert len(content.entities["e_group"].chunk_ids) == 7


@pytest.mark.asyncio
async def test_a_page_size_left_out_is_the_setting(monkeypatch):
    nodes, edges, document_ids = company_dataset()
    graph = Graph(nodes, edges)
    monkeypatch.setattr(
        load_dataset_content_module,
        "get_improve_config",
        lambda: SimpleNamespace(index_documents_per_page=3),
    )

    await load(
        monkeypatch,
        nodes,
        edges,
        dataset_id=str(uuid4()),
        document_ids=document_ids,
        graph=graph,
        documents_per_page=None,
    )

    document_reads = [ids for ids, types in graph.neighborhood_reads if types == ["is_part_of"]]
    assert [len(ids) for ids in document_reads] == [3, 3, 1]


@pytest.mark.asyncio
async def test_the_rows_of_a_read_are_let_go_before_the_next_read(monkeypatch):
    nodes, edges, document_ids = company_dataset()
    graph = RowTrackingGraph(nodes, edges)

    content = await load(
        monkeypatch,
        nodes,
        edges,
        dataset_id=str(uuid4()),
        document_ids=document_ids,
        graph=graph,
        documents_per_page=2,
    )

    held = graph.held_at_read
    assert [read for read, _ in held].count("is_part_of") == 4  # four pages
    # A page's chunks are read twice, for their ids and then with their entities: the first
    # copy is gone before the second is loaded, and the page is gone before the next one
    # and before the index's own nodes are read.
    assert {
        read: {count for kind, count in held if kind == read}
        for read in ("is_part_of", "contains", "index nodes")
    } == {"is_part_of": {0}, "contains": {0}, "index nodes": {0}}
    # The types are the one read made with the page's own rows in hand, which also shows
    # that a row still held would have been counted.
    assert all(count > 0 for read, count in held if read == "is_a")
    assert any(read == "is_a" for read, _ in held)
    assert len(content.document_by_chunk) == 14


@pytest.mark.asyncio
@pytest.mark.parametrize("documents_per_page", [0, -1])
async def test_a_page_size_below_one_is_refused_before_any_read(monkeypatch, documents_per_page):
    nodes, edges, document_ids = company_dataset()
    graph = Graph(nodes, edges)

    # A negative size would read no page: an empty content, and a build that then deletes
    # the whole index.
    with pytest.raises(ValueError, match="documents_per_page must be >= 1"):
        await load(
            monkeypatch,
            nodes,
            edges,
            dataset_id=str(uuid4()),
            document_ids=document_ids,
            graph=graph,
            documents_per_page=documents_per_page,
        )

    assert graph.neighborhood_reads == [] and graph.typed_reads == []
