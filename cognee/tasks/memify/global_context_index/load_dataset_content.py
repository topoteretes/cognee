"""Task 1 of the ``from_entities`` method: read what a dataset contains, a page of documents at a time.

The dataset is never read in one graph call. ``_read_document_pages`` reads a page of
documents at a time and yields only what the index names of it: ids, names, which chunk
mentions which entity, and the text of the relations between the entities one document
mentions. The rows a read returned, chunk text and entity descriptions included, are let
go before the next read starts, so the read's memory follows one read of one page, not
the dataset.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from os.path import basename
from typing import Any
from uuid import UUID

from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.infrastructure.databases.graph.graph_db_interface import EdgeData, Node
from cognee.infrastructure.engine import is_internal_node
from cognee.modules.data.methods import get_dataset_data
from cognee.modules.improve.config import get_improve_config
from cognee.modules.pipelines.models import PipelineContext

from .constants import DEFAULT_ENTITY_TYPE_NAME, ENTITY_NAME_MAX_CHARS
from .ids import dataset_id_from_context
from .models import DatasetContent, DatasetEntity


async def load_dataset_content(
    data: Any = None,
    ctx: PipelineContext | None = None,
    documents_per_page: int | None = None,
) -> DatasetContent:
    """Memify extraction task: read everything the index needs, one page of documents at a time.

    ``documents_per_page`` is how many documents one page holds: their chunks and
    entities are in memory together. Left out, it is ``IMPROVE_INDEX_DOCUMENTS_PER_PAGE``.
    It sets how much raw graph data is held at once and leaves nothing out: every
    document is in one page, and none is split, because a bucket ranks the relations
    between the entities its own chunks mention.

    The rows go straight into ``DatasetContent``. Building a ``CogneeGraph`` over
    them first would cost a pydantic model and a numpy array per node, an id hash
    per edge and an adjacency list we never traverse -- measured 58x slower and
    17x more memory on 14k nodes, and quadratic in the degree of an entity that
    appears in every chunk.
    """
    if data is not None and data != {} and data != [{}]:
        raise TypeError("load_dataset_content expected None, {}, or [{}].")

    dataset_id = dataset_id_from_context(ctx)
    if not dataset_id:
        # Bucket ids and the delete filter both key on it; without one a run would
        # write a parallel index that no later run can recognize.
        raise ValueError("The global context index requires a dataset context.")

    if documents_per_page is None:
        documents_per_page = get_improve_config().index_documents_per_page
    if documents_per_page < 1:
        # A negative size reads no page at all: the content comes back empty and the
        # build that follows deletes the whole index.
        raise ValueError(f"documents_per_page must be >= 1, got {documents_per_page}.")

    # The dataset's rows scope a shared graph and give the published names.
    # An update can leave old names on kept chunks and write the document
    # node before it publishes. Use the same display name as the chunkers.
    published_names = {
        str(item.id): _normalized_text(item.name or basename(str(item.raw_data_location or "")))
        for item in await get_dataset_data(UUID(dataset_id))
    }
    document_ids = published_names.keys()
    graph_engine = await get_graph_engine()

    document_names: dict[str, str] = {}
    document_by_chunk: dict[str, str] = {}
    entity_names: dict[str, str] = {}
    chunks_by_entity: dict[str, set[str]] = {}
    type_by_entity: dict[str, str] = {}
    relations: dict[tuple[str, str], dict[str, str]] = {}
    async for page_nodes, page_edges in _read_document_pages(
        graph_engine, dataset_id, document_ids, documents_per_page
    ):
        for document_id in set(page_nodes.document_by_chunk.values()):
            if name := published_names[document_id]:
                document_names[document_id] = name
        document_by_chunk.update(page_nodes.document_by_chunk)
        entity_names.update(page_nodes.entity_names)
        for entity_id, chunk_ids in page_edges.chunks_by_entity.items():
            chunks_by_entity.setdefault(entity_id, set()).update(chunk_ids)
        for entity_id, type_name in page_edges.type_by_entity.items():
            # Several types: the one that sorts first, whichever page named it.
            current_type_name = type_by_entity.get(entity_id)
            if current_type_name is None or type_name < current_type_name:
                type_by_entity[entity_id] = type_name
        # Two documents that both mention a pair of entities are read with the same
        # edge between them, so an edge is kept once, by its relationship name.
        for pair, edge_texts in page_edges.relations.items():
            relations.setdefault(pair, {}).update(edge_texts)

    summary_nodes, _ = await graph_engine.get_filtered_graph_data(
        [{"type": ["GlobalContextSummary"]}], include_edges=False
    )
    # Only entities a chunk mentions: entity ids derive from names, so in a
    # shared database one entity node serves every dataset that names it.
    return DatasetContent(
        dataset_id=dataset_id,
        document_names=document_names,
        document_by_chunk=document_by_chunk,
        entities={
            entity_id: DatasetEntity(
                name=entity_names[entity_id],
                type_name=type_by_entity.get(entity_id, DEFAULT_ENTITY_TYPE_NAME),
                chunk_ids=frozenset(chunk_ids),
            )
            for entity_id, chunk_ids in chunks_by_entity.items()
        },
        relations={
            (source_id, target_id): tuple(edge_texts.values())
            for (source_id, target_id), edge_texts in relations.items()
            if source_id in chunks_by_entity and target_id in chunks_by_entity
        },
        existing_summary_texts=_parse_nodes(
            summary_nodes, dataset_id, document_ids
        ).existing_summary_texts,
    )


async def _read_document_pages(
    graph_engine, dataset_id: str, document_ids: AbstractSet[str], documents_per_page: int
) -> AsyncIterator[tuple[_GraphNodes, _GraphEdges]]:
    """Yield what the index names of ``documents_per_page`` documents at a time.

    A page covers its documents' chunks, the entities those chunks mention, every edge
    between two of them, and the types of the entities no earlier page has typed. An
    entity's types are read with the first page that reaches it, so an entity many
    documents mention is typed once.

    The three reads are neighbourhood reads from ids, never reads by type: the
    documents' chunks, the chunks' entities, the entities' types. Each returns every
    edge among the nodes it reached, whatever the edge types that led to them. What a
    read costs beyond the nodes it reaches is the adapter's: it has to find its seeds
    by id through an index, or every page scans the graph.

    No raw row is held here or handed on. Each read's rows stay inside the call that made
    it, so the first read's chunks are gone before the second loads them again, and a
    page's rows are gone before the next page is read.
    """
    ordered_document_ids = sorted(document_ids)
    typed_entity_ids: set[str] = set()
    for start in range(0, len(ordered_document_ids), documents_per_page):
        chunk_ids = await _read_chunk_ids(
            graph_engine, ordered_document_ids[start : start + documents_per_page]
        )
        if chunk_ids:
            yield await _read_page(
                graph_engine, chunk_ids, typed_entity_ids, dataset_id, document_ids
            )


async def _read_chunk_ids(graph_engine, document_ids: list[str]) -> list[str]:
    """The ids of the documents' chunks.

    The read returns whole chunk nodes, text included, and the same chunks are read again
    with their entities. Only the ids leave this call, so the two copies never coexist.
    """
    nodes, _ = await graph_engine.get_neighborhood(document_ids, depth=1, edge_types=["is_part_of"])
    return _ids_of_type(nodes, "DocumentChunk")


async def _read_page(
    graph_engine,
    chunk_ids: list[str],
    typed_entity_ids: set[str],
    dataset_id: str,
    document_ids: AbstractSet[str],
) -> tuple[_GraphNodes, _GraphEdges]:
    """The chunks of one page with their entities, reduced to what the index names.

    Adds the entities it types to ``typed_entity_ids``. The rows are parsed before this
    call returns, so nothing of them outlives it.
    """
    nodes, edges = await graph_engine.get_neighborhood(chunk_ids, depth=1, edge_types=["contains"])
    untyped = sorted(set(_ids_of_type(nodes, "Entity")) - typed_entity_ids)
    if untyped:
        type_nodes, type_edges = await graph_engine.get_neighborhood(
            untyped, depth=1, edge_types=["is_a"]
        )
        typed_entity_ids.update(untyped)
        nodes, edges = [*nodes, *type_nodes], [*edges, *type_edges]
    graph_nodes = _parse_nodes(nodes, dataset_id, document_ids)
    return graph_nodes, _parse_edges(edges, graph_nodes)


def _ids_of_type(nodes: list[Node], node_type: str) -> list[str]:
    return [str(node_id) for node_id, attributes in nodes if attributes.get("type") == node_type]


@dataclass(frozen=True)
class _GraphNodes:
    """The node half of a dataset's content. ``entity_type_names`` only serves ``is_a`` edges."""

    document_by_chunk: dict[str, str]
    entity_names: dict[str, str]
    entity_type_names: dict[str, str]
    existing_summary_texts: dict[str, str]


def _parse_nodes(nodes: list[Node], dataset_id: str, document_ids: AbstractSet[str]) -> _GraphNodes:
    """The rows this index can name, by node type. A row it cannot use is skipped."""
    document_by_chunk: dict[str, str] = {}
    entity_names: dict[str, str] = {}
    entity_type_names: dict[str, str] = {}
    existing_summary_texts: dict[str, str] = {}

    for node_id, attributes in nodes:
        if is_internal_node(attributes):
            continue
        node_id = str(node_id)
        node_type = attributes.get("type")

        if node_type == "DocumentChunk":
            # A chunk with no document, or with another dataset's, counts nowhere.
            document_id = _normalized_text(attributes.get("document_id"))
            if document_id is None or document_id not in document_ids:
                continue
            document_by_chunk[node_id] = document_id
        elif node_type == "Entity":
            name = _normalized_text(attributes.get("name"), ENTITY_NAME_MAX_CHARS)
            if name:
                entity_names[node_id] = name
        elif node_type == "EntityType":
            name = _normalized_text(attributes.get("name"), ENTITY_NAME_MAX_CHARS)
            if name:
                entity_type_names[node_id] = name
        elif node_type == "GlobalContextSummary":
            # Only this dataset's index nodes, so a shared database never deletes
            # another dataset's. A node with no dataset_id did not come from here.
            node_dataset_id = attributes.get("dataset_id")
            if node_dataset_id is not None and str(node_dataset_id) == dataset_id:
                existing_summary_texts[node_id] = str(attributes.get("text") or "")

    return _GraphNodes(
        document_by_chunk=document_by_chunk,
        entity_names=entity_names,
        entity_type_names=entity_type_names,
        existing_summary_texts=existing_summary_texts,
    )


@dataclass(frozen=True)
class _GraphEdges:
    """The edge half: what the node rows alone cannot say."""

    chunks_by_entity: dict[str, set[str]]  # which chunks mention an entity
    type_by_entity: dict[str, str]  # what an entity is
    # What holds between two of them: the text of each edge, by its relationship name.
    relations: dict[tuple[str, str], dict[str, str]]


def _parse_edges(edges: list[EdgeData], graph_nodes: _GraphNodes) -> _GraphEdges:
    """The edges between the nodes ``_parse_nodes`` kept; any other edge is skipped."""
    document_by_chunk = graph_nodes.document_by_chunk
    entity_names = graph_nodes.entity_names
    entity_type_names = graph_nodes.entity_type_names
    chunks_by_entity: dict[str, set[str]] = {}
    type_by_entity: dict[str, str] = {}
    relations: dict[tuple[str, str], dict[str, str]] = {}

    for source_id, target_id, edge_relationship_name, attributes in edges:
        source_id = str(source_id)
        target_id = str(target_id)
        name = attributes.get("relationship_name") or edge_relationship_name

        if name == "contains" and source_id in document_by_chunk and target_id in entity_names:
            chunks_by_entity.setdefault(target_id, set()).add(source_id)
        elif name == "is_a" and source_id in entity_names and target_id in entity_type_names:
            # Several types: keep the one that sorts first, so the pick is stable.
            type_name = entity_type_names[target_id]
            current_type_name = type_by_entity.get(source_id)
            if current_type_name is None or type_name < current_type_name:
                type_by_entity[source_id] = type_name
        elif source_id in entity_names and target_id in entity_names:
            edge_text = _normalized_text(attributes.get("edge_text"))
            if edge_text:
                relations.setdefault((source_id, target_id), {})[name] = edge_text

    return _GraphEdges(
        chunks_by_entity=chunks_by_entity,
        type_by_entity=type_by_entity,
        relations=relations,
    )


def _normalized_text(value: Any, max_chars: int | None = None) -> str | None:
    """Collapsed whitespace, optionally capped; ``None`` when nothing is left."""
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    if max_chars is not None:
        text = text[:max_chars]
    return text or None
