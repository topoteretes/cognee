import asyncio
import inspect
from typing import Literal

from pydantic import BaseModel

from cognee.infrastructure.databases.provenance import EdgeIdentity
from cognee.infrastructure.engine import DataPoint
from cognee.infrastructure.llm.extraction import extract_content_graph
from cognee.infrastructure.llm.pipeline_stage import pipeline_stage
from cognee.infrastructure.utils.run_cpu_bound import run_cpu_bound
from cognee.modules.chunking.models.DocumentChunk import DocumentChunk
from cognee.modules.engine.utils.temporal_hints import (
    chunk_temporal_hints,
    document_temporal_hints,
)
from cognee.modules.graph.utils import (
    attach_new_edges_to_data_points,
    collect_stored_data_points,
    construct_data_points_and_edges,
    find_existing_edge_identities,
)
from cognee.modules.graph.utils.unwrap_transparent_nodes import is_transparent, unwrap_transparent
from cognee.modules.observability.llm_calls import chunk_scope
from cognee.modules.ontology.base_ontology_resolver import BaseOntologyResolver
from cognee.modules.ontology.construct_data_points_and_edges_with_ontology import (
    construct_data_points_and_edges_with_ontology,
)
from cognee.modules.ontology.get_default_ontology_resolver import (
    get_configured_ontology_mode,
    get_configured_ontology_resolver,
)
from cognee.modules.ontology.ontology_config import Config
from cognee.modules.pipelines.tasks.task import task_summary
from cognee.shared.data_models import KnowledgeGraph
from cognee.shared.logging_utils import get_logger
from cognee.tasks.graph.exceptions import (
    InvalidChunkGraphInputError,
    InvalidDataChunksError,
    InvalidGraphModelError,
    InvalidOntologyAdapterError,
)

logger = get_logger("extract_graph_from_data")


def _remove_duplicate_extracted_nodes_by_id(
    extracted_graphs: list[KnowledgeGraph],
) -> None:
    """Keep the first extracted node for each graph-local ID."""
    for extracted_graph in extracted_graphs:
        if not extracted_graph:
            continue

        nodes_by_id = {}
        for node in extracted_graph.nodes:
            if node.id in nodes_by_id:
                # NOTE: This is a lossy strategy; duplicate IDs may deserve more careful handling.
                logger.warning("Ignoring duplicate extracted node ID: %s", node.id)
                continue

            nodes_by_id[node.id] = node

        if len(nodes_by_id) != len(extracted_graph.nodes):
            extracted_graph.nodes = list(nodes_by_id.values())


async def _temporal_hints_for(data_chunks: list) -> list[list[str]]:
    """The date hints extraction renders for each chunk of ``data_chunks``.

    The pipeline's chunker attaches them per document (``attach_temporal_hints``),
    so normally they are read off the chunks. Chunks that arrive without them —
    built by a caller that never ran that pass — get the same computation over
    this batch, per document in batch order; batch-local and side-effect free,
    so a repeat call yields the same hints.
    """
    attached = [chunk_temporal_hints(chunk) for chunk in data_chunks]
    if all(hints is not None for hints in attached):
        return attached
    by_document: dict = {}
    for index, chunk in enumerate(data_chunks):
        by_document.setdefault(id(getattr(chunk, "is_part_of", None)), []).append(index)
    computed: list = list(attached)
    for indexes in by_document.values():
        # dateparser's search is CPU-bound, so it runs on the shared CPU worker.
        hints = await run_cpu_bound(
            document_temporal_hints, [data_chunks[index].text for index in indexes]
        )
        for index, lines in zip(indexes, hints):
            if computed[index] is None:
                computed[index] = lines
    return computed


def _stamp_provenance_deep(data, pipeline_name, task_name, visited=None):
    """Recursively stamp all reachable DataPoints with provenance info."""
    if visited is None:
        visited = set()

    if isinstance(data, DataPoint):
        obj_id = id(data)
        if obj_id in visited:
            return
        visited.add(obj_id)

        if data.source_pipeline is None:
            data.source_pipeline = pipeline_name
        if data.source_task is None:
            data.source_task = task_name

        for field_name in data.model_fields:
            field_value = getattr(data, field_name, None)
            if field_value is not None:
                _stamp_provenance_deep(field_value, pipeline_name, task_name, visited)

    elif isinstance(data, (list, tuple)):
        for item in data:
            _stamp_provenance_deep(item, pipeline_name, task_name, visited)


async def integrate_chunk_graphs(
    data_chunks: list[DocumentChunk],
    chunk_graphs: list,
    graph_model: type[BaseModel],
    ontology_resolver: BaseOntologyResolver | None,
    chunk_attachment: Literal["direct", "all"] | None = None,
    pipeline_name: str | None = None,
    task_name: str | None = None,
    ontology_mode: str | None = None,
    ctx=None,
    **kwargs,
) -> list[DocumentChunk]:
    """Convert extracted graphs into linked data points for later storage.

    Graphs take the pure construction path when no ontology resolver is provided.
    Otherwise, ontology matches are canonicalized and enriched before construction.
    Candidate edges that already exist in graph storage are not attached again.

    Args:
        data_chunks: List of document chunks containing source data
        chunk_graphs: List of knowledge graphs corresponding to each chunk
        graph_model: Pydantic model class for graph data validation
        ontology_resolver: Optional resolver for ontology canonicalization and enrichment
        chunk_attachment: How widely each chunk links into its extracted graph.
            ``"all"`` links it to every stored node; omitted and ``"direct"``
            keep the single-root linkage. Custom DataPoint models only.
        ontology_mode: Per-call ontology mode ("annotate" or "strict"); None
            falls back to the ONTOLOGY_MODE environment value.

    Returns:
        The input chunks, updated with their extracted entities

    Raises:
        InvalidChunkGraphInputError: If input validation fails
        InvalidGraphModelError: If graph model validation fails
        InvalidOntologyAdapterError: If ontology resolver validation fails
    """

    if not isinstance(data_chunks, list) or not isinstance(chunk_graphs, list):
        raise InvalidChunkGraphInputError("data_chunks and chunk_graphs must be lists.")
    if len(data_chunks) != len(chunk_graphs):
        raise InvalidChunkGraphInputError(
            f"length mismatch: {len(data_chunks)} chunks vs {len(chunk_graphs)} graphs."
        )
    if not isinstance(graph_model, type) or not issubclass(graph_model, BaseModel):
        raise InvalidGraphModelError(graph_model)
    if ontology_resolver is not None and not hasattr(ontology_resolver, "get_subgraph"):
        raise InvalidOntologyAdapterError(type(ontology_resolver).__name__)

    if not issubclass(graph_model, KnowledgeGraph):
        for chunk_index, chunk_graph in enumerate(chunk_graphs):
            if chunk_attachment == "all" and isinstance(chunk_graph, DataPoint):
                # The field name supplies the "contains" relationship, and the shared
                # edge-text policy fills the label - no Edge wrapper needed here.
                stored = await collect_stored_data_points(chunk_graph)
                if is_transparent(chunk_graph):
                    # Removing the wrapper would orphan same-ID children with their
                    # own edges. The storage walk deduplicates the contains edges.
                    claimed = {id(node) for node in stored}
                    stored.extend(
                        child
                        for child in unwrap_transparent(chunk_graph)
                        if id(child) not in claimed
                    )
                data_chunks[chunk_index].contains = stored
            else:
                data_chunks[chunk_index].contains = chunk_graph

        return data_chunks

    _remove_duplicate_extracted_nodes_by_id(chunk_graphs)

    if ontology_resolver is None:
        data_points_by_id, edges_by_identity = construct_data_points_and_edges(
            data_chunks,
            chunk_graphs,
        )
    else:
        data_points_by_id, edges_by_identity = construct_data_points_and_edges_with_ontology(
            data_chunks,
            chunk_graphs,
            ontology_resolver,
            ontology_mode=ontology_mode,
        )

    # What each chunk's own extraction yielded, recorded during construction —
    # the same record chunk ownership is derived from. These relationships get
    # chunk-scoped refs from add_data_points, so the document-scoped attach
    # below must skip them or they gain an owner no chunk deletion can retire.
    chunk_owned_identities = {
        EdgeIdentity(*identity)
        for chunk in data_chunks
        for identity in getattr(chunk, "_produced_edge_identities", ())
    }
    existing_edge_identities = await find_existing_edge_identities(
        edges_by_identity.keys(),
        ctx=ctx,
        chunk_owned=chunk_owned_identities,
    )
    attach_new_edges_to_data_points(
        data_points_by_id,
        edges_by_identity,
        existing_edge_identities,
    )
    constructed_data_points = list(data_points_by_id.values())

    if constructed_data_points:
        if pipeline_name or task_name:
            # This walk is the only stamp these DataPoints get: the runner's own pass
            # (run_tasks_base._stamp_provenance) skips the chunks they hang off, which it
            # already visited at the chunking stage, so it never descends into them.
            # One visited set for the whole batch: attach_new_edges_to_data_points has
            # cross-linked the DataPoints, so a fresh set per DataPoint re-walked the
            # whole reachable graph every time (quadratic, GH #6498). The set is local on
            # purpose: ids added to ctx._provenance_visited would be skipped by the runner.
            visited: set[int] = set()
            for data_point in constructed_data_points:
                _stamp_provenance_deep(data_point, pipeline_name, task_name, visited)

        cache_entity_embeddings = kwargs.get("cache_entity_embeddings")
        if callable(cache_entity_embeddings):
            callback_result = cache_entity_embeddings(constructed_data_points, **kwargs)
            if inspect.isawaitable(callback_result):
                await callback_result

    return data_chunks


@task_summary("Extracted graph from {n} chunk(s)")
async def extract_graph_from_data(
    data_chunks: list[DocumentChunk],
    graph_model: type[BaseModel],
    config: Config | None = None,
    custom_prompt: str | None = None,
    ctx=None,
    chunk_attachment: Literal["direct", "all"] | None = None,
    **kwargs,
) -> list[DocumentChunk]:
    """
    Extracts and integrates a knowledge graph from the text content of document chunks using a specified graph model.
    """
    pipeline_name = ctx.pipeline_name if ctx else None

    if not isinstance(data_chunks, list) or not data_chunks:
        raise InvalidDataChunksError("must be a non-empty list of DocumentChunk.")
    if not all(hasattr(c, "text") for c in data_chunks):
        raise InvalidDataChunksError("each chunk must have a 'text' attribute")
    if not isinstance(graph_model, type) or not issubclass(graph_model, BaseModel):
        raise InvalidGraphModelError(graph_model)

    calculate_chunk_graphs = kwargs.get("calculate_chunk_graphs")
    if callable(calculate_chunk_graphs):
        extracted = calculate_chunk_graphs(data_chunks, graph_model, custom_prompt, **kwargs)
        chunk_graphs = await extracted if inspect.isawaitable(extracted) else extracted
    else:
        temporal_hints = await _temporal_hints_for(data_chunks)

        async def extract_chunk_graph(chunk, hints):
            with chunk_scope(chunk.id):
                return await extract_content_graph(
                    chunk.text,
                    graph_model,
                    custom_prompt=custom_prompt,
                    temporal_hints=hints,
                    **kwargs,
                )

        with pipeline_stage("extraction"):
            chunk_graphs = await asyncio.gather(
                *[
                    extract_chunk_graph(chunk, hints)
                    for chunk, hints in zip(data_chunks, temporal_hints)
                ]
            )
    cache_entity_embeddings = kwargs.get("cache_entity_embeddings")
    if callable(cache_entity_embeddings):
        callback_result = cache_entity_embeddings(chunk_graphs, **kwargs)
        if inspect.isawaitable(callback_result):
            await callback_result

    ontology_resolver = get_configured_ontology_resolver(config)
    ontology_mode = get_configured_ontology_mode(config)

    task_name = "extract_graph_from_data"

    integrated = await integrate_chunk_graphs(
        data_chunks,
        chunk_graphs,
        graph_model,
        ontology_resolver,
        chunk_attachment=chunk_attachment,
        pipeline_name=pipeline_name,
        task_name=task_name,
        ontology_mode=ontology_mode,
        ctx=ctx,
        **kwargs,
    )

    return integrated
