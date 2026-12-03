import asyncio
import warnings
from typing import TYPE_CHECKING, Optional

from cognee.infrastructure.databases.provenance import (
    EdgeIdentity,
    data_item_id,
    make_source_ref_key,
)
from cognee.infrastructure.databases.provenance.markers import (
    mark_graph_provenance_if_empty,
)
from cognee.infrastructure.databases.relational import get_async_session
from cognee.infrastructure.databases.unified import get_unified_engine
from cognee.infrastructure.databases.unified.capabilities import EngineCapability
from cognee.infrastructure.engine import DataPoint
from cognee.modules.graph.methods import upsert_edges, upsert_nodes
from cognee.modules.graph.utils import (
    deduplicate_nodes_and_edges,
    ensure_default_edge_properties,
    get_graph_from_model,
)
from cognee.modules.pipelines.tasks.task import task_summary
from cognee.modules.provenance.edge_evidence.capture import capture_graph_provenance
from cognee.shared.logging_utils import get_logger
from cognee.shared.step_timing import log_step_timings, note_counts, timed_step
from cognee.tasks.provenance.record_provenance import record_provenance_at_storage
from cognee.tasks.storage.exceptions import (
    InvalidDataPointsInAddDataPointsError,
)

from .chunk_ownership import collect_chunk_ownership
from .index_data_points import index_data_points, indexing_budget
from .index_graph_edges import index_graph_edges

if TYPE_CHECKING:
    from cognee.modules.pipelines.models import PipelineContext

logger = get_logger("add_data_points")

# ctx.extras key under which index_chunks_for_search records the ids of the
# nodes it already embedded (SDK-397), so the final write of the same chunks
# upserts their graph rows but does not embed their text a second time.
SEARCH_INDEXED_IDS = "search_indexed_ids"


def _group_by_all_keys(owner_map: dict) -> dict:
    """Artifacts that need the same FULL ref key set, grouped into one call.

    For artifacts this batch does not write (relationship edges the graph
    already held), nothing folds: every owner must be attached.
    """
    groups: dict = {}
    for artifact, owners in owner_map.items():
        if owners:
            groups.setdefault(tuple(owners), []).append(artifact)
    return groups


def _group_by_extra_keys(owner_map: dict) -> dict:
    """Artifacts that need the same extra ref keys, grouped into one call.

    An artifact's FIRST owner folds into the statement that writes the row, so
    only ``owners[1:]`` need a separate attach. Returns
    ``{(key, ...): [artifact, ...]}``.
    """
    groups: dict = {}
    for artifact, owners in owner_map.items():
        extra = tuple(owners[1:])
        if extra:
            groups.setdefault(extra, []).append(artifact)
    return groups


async def _run_to_completion(*coroutines) -> None:
    """Run the coroutines concurrently; raise the first error once every one has finished.

    ``asyncio.gather`` alone raises as soon as one coroutine fails and leaves the
    others running in the background, after this call has already reported the
    failure. Here every write either completes or fails before the caller hears
    about it, so a failed ``add_data_points`` leaves nothing still writing.
    """
    outcomes = await asyncio.gather(*coroutines, return_exceptions=True)
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            raise outcome


@task_summary("Stored {n} data point(s)")
@log_step_timings("add_data_points")
async def add_data_points(
    data_points: list[DataPoint],
    custom_edges: list | None = None,
    # Deprecated, kept in its old position so positional callers still bind
    # ctx and graph_only correctly. Removed in the next release.
    embed_triplets: bool | None = None,
    ctx: Optional["PipelineContext"] = None,
    graph_only: bool = False,
    index_edges: bool = True,
    replace_nodes: bool = False,
) -> list[DataPoint]:
    """
    Add a batch of data points to the graph database by extracting nodes and edges,
    deduplicating them, and indexing them for retrieval.

    Args:
        data_points: Data points to process and insert into the graph.
        custom_edges: Custom edges between datapoints.
        embed_triplets: Deprecated and ignored (SDK-1115); removed in the next
            release. Triplet embeddings were removed: graph completion searches
            edges through the ``EdgeType_relationship_name`` index written here.
        ctx: Pipeline runtime context (user, dataset, data_item).
        graph_only: Persist graph nodes and edges without initializing or writing
            a vector engine. Intended for deterministic extraction pipelines.
        index_edges: Also embed the relationship names of the written edges
            (the ``EdgeType_relationship_name`` index). ``index_chunks_for_search``
            passes False: its edges are structural only and the final write of
            the same chunks indexes them.
        replace_nodes: Store every node that already exists with the incoming
            properties (``add_nodes(replace=True)``), for tasks that change an
            existing node on purpose, such as a rewritten description.
    """
    if embed_triplets is not None:
        warnings.warn(
            "add_data_points(embed_triplets=...) is deprecated and ignored: triplet embeddings "
            "were removed, and graph completion uses the EdgeType_relationship_name index "
            "that add_data_points writes. Drop the argument; it will be removed in "
            "the next release.",
            FutureWarning,
            stacklevel=2,
        )
    user = ctx.user if ctx else None
    data_item = ctx.data_item if ctx else None
    dataset = ctx.dataset if ctx else None
    pipeline_run_id = ctx.pipeline_run_id if ctx else None

    if not isinstance(data_points, list):
        raise InvalidDataPointsInAddDataPointsError("data_points must be a list.")
    if not all(isinstance(dp, DataPoint) for dp in data_points):
        raise InvalidDataPointsInAddDataPointsError("data_points: each item must be a DataPoint.")

    nodes = []
    edges = []

    added_nodes = {}
    added_edges = {}
    visited_properties = {}

    with timed_step("graph_expand"):
        results = await asyncio.gather(
            *[
                get_graph_from_model(
                    data_point,
                    added_nodes=added_nodes,
                    added_edges=added_edges,
                    visited_properties=visited_properties,
                )
                for data_point in data_points
            ]
        )

        for result_nodes, result_edges in results:
            nodes.extend(result_nodes)
            edges.extend(result_edges)

        nodes, edges = deduplicate_nodes_and_edges(nodes, edges)

        edges = ensure_default_edge_properties(edges, nodes=nodes)
        custom_edges = (
            ensure_default_edge_properties(custom_edges, nodes=nodes)
            if isinstance(custom_edges, list) and custom_edges
            else None
        )
    note_counts(nodes=len(nodes), edges=len(edges))

    if graph_only:
        from cognee.infrastructure.databases.graph.get_graph_engine import get_graph_engine

        graph_engine = await get_graph_engine()
        vector_engine = None
        use_hybrid = False
    else:
        with timed_step("engine_init"):
            unified = await get_unified_engine()
        graph_engine = unified.graph
        vector_engine = unified.vector
        use_hybrid = unified.has_capability(EngineCapability.HYBRID_WRITE)

    # Provenance needs a concrete (dataset, data) pair. data_item_id resolves
    # the id whether data_item is a relational Data (.id) or an ingestion
    # DataItem (.data_id); it is None for items that carry neither (a raw
    # file/text item, or the CogneeGraph memify passes in), in which case there
    # is nothing to attribute and both the ledger and graph-fold paths are skipped.
    data_id = data_item_id(data_item)
    stores_provenance = False
    if user and dataset and data_id is not None:
        # Graph-provenance graphs (empty graphs marked via graph metadata) carry
        # their provenance in the graph itself, so they skip the relational
        # rollback ledger entirely. On backends that implement provenance
        # (e.g. Ladybug + LanceDB) a fresh empty graph IS marked here and takes
        # the graph-provenance path; backends without provenance support raise on
        # set_graph_metadata, so this stays False and the ledger path runs.
        #
        # On the non-hybrid path the provenance source refs are folded into the
        # graph write below (atomic — no window where an artifact exists without
        # its provenance). Hybrid backends still attach in a second pass and keep
        # that window; if the attach raises, the run is marked failed.
        with timed_step("provenance_probe"):
            stores_provenance = await mark_graph_provenance_if_empty(graph_engine)

        if not stores_provenance:
            # Single session for all upserts: one transaction, one commit. The
            # rollback ledger is written BEFORE the graph/vector writes so a
            # failed write can always be swept by the rollback handler.
            with timed_step("ledger"):
                async with get_async_session() as session:
                    await upsert_nodes(
                        nodes,
                        tenant_id=user.tenant_id,
                        user_id=user.id,
                        dataset_id=dataset.id,
                        data_id=data_id,
                        session=session,
                        pipeline_run_id=pipeline_run_id,
                    )
                    await upsert_edges(
                        edges,
                        tenant_id=user.tenant_id,
                        user_id=user.id,
                        dataset_id=dataset.id,
                        data_id=data_id,
                        session=session,
                        pipeline_run_id=pipeline_run_id,
                    )
                    if custom_edges:
                        await upsert_edges(
                            custom_edges,
                            tenant_id=user.tenant_id,
                            user_id=user.id,
                            dataset_id=dataset.id,
                            data_id=data_id,
                            session=session,
                            pipeline_run_id=pipeline_run_id,
                        )
                    await session.commit()

    # Graph provenance is folded INTO the graph write so a node/edge is
    # created and stamped in one atomic statement (no write-then-attach window,
    # no concurrent lost update — COG-5522 #4/#8). Only the non-hybrid path can
    # fold today; hybrid backends still stamp via a separate attach pass below.
    # source_ref_key stays None for non-graph-provenance writes (no provenance).
    #
    # CHUNK-SCOPED OWNERSHIP (source_ref:v2): when the batch contains
    # DocumentChunks, every node/edge produced by a chunk is stamped with that
    # chunk's v2 ref — written in its FIRST owner's batch (fold stays atomic),
    # remaining owners attached after. Output no chunk produced (the document
    # node, NodeSet tags) keeps the document-scoped v1 ref. Deletion can then
    # operate at chunk scope while shared output survives to its last owner.
    fold_source_ref_key = None
    fold_run_arg = None
    ownership = None
    if stores_provenance:
        fold_source_ref_key = make_source_ref_key(dataset.id, data_id)
        fold_run_arg = str(pipeline_run_id) if pipeline_run_id else None
        with timed_step("ownership"):
            ownership = await collect_chunk_ownership(data_points, dataset.id, data_id)
        if not ownership.has_chunks:
            ownership = None

    def _group_nodes():
        groups: dict = {}
        for node in nodes:
            owners = ownership.node_owners.get(str(node.id)) if ownership else None
            key = owners[0] if owners else fold_source_ref_key
            groups.setdefault(key, []).append(node)
        return groups

    def _group_edges(edge_list):
        groups: dict = {}
        for edge in edge_list:
            owners = (
                ownership.edge_owners.get((str(edge[0]), str(edge[1]), str(edge[2])))
                if ownership
                else None
            )
            key = owners[0] if owners else fold_source_ref_key
            groups.setdefault(key, []).append(edge)
        return groups

    # Backends with per-row ref support take the whole batch in ONE statement,
    # each row carrying its own (first-owner) key — measured 8x faster on the
    # default backend than one add_nodes/add_edges call per owner group.
    per_row_refs = bool(ownership and getattr(graph_engine, "supports_per_row_source_refs", False))

    # Passed only when set: adapters outside this repository may not take ``replace``.
    replace_kwargs = {"replace": True} if replace_nodes else {}

    async def _write_nodes_grouped():
        if per_row_refs:
            mapping = {
                str(node.id): (ownership.node_owners.get(str(node.id)) or [fold_source_ref_key])[0]
                for node in nodes
            }
            await graph_engine.add_nodes(
                nodes, source_ref_key=mapping, pipeline_run_id=fold_run_arg, **replace_kwargs
            )
        else:
            for key, group in _group_nodes().items():
                await graph_engine.add_nodes(
                    group, source_ref_key=key, pipeline_run_id=fold_run_arg, **replace_kwargs
                )
        if ownership:
            # Group by the SET of extra keys, not by individual key. Each call
            # is a lock-serialized read-then-write query pair, so grouping per
            # key costs one round-trip per owning chunk — linear in chunk count
            # (measured: 39 node calls at 40 chunks, 99 at 100). Artifacts
            # needing the same keys collapse into one call instead, making the
            # cost scale with distinct sharing patterns rather than document
            # length. Every artifact still receives exactly its own key set.
            for keys, node_ids in _group_by_extra_keys(ownership.node_owners).items():
                await graph_engine.attach_node_source_refs(node_ids, list(keys), fold_run_arg)

    async def _write_edges_grouped(edge_list):
        if per_row_refs:
            mapping = {
                (str(e[0]), str(e[1]), str(e[2])): (
                    ownership.edge_owners.get((str(e[0]), str(e[1]), str(e[2])))
                    or [fold_source_ref_key]
                )[0]
                for e in edge_list
            }
            await graph_engine.add_edges(
                edge_list, source_ref_key=mapping, pipeline_run_id=fold_run_arg
            )
        else:
            for key, group in _group_edges(edge_list).items():
                await graph_engine.add_edges(
                    group, source_ref_key=key, pipeline_run_id=fold_run_arg
                )
        if ownership:
            batch_keys = {(str(e[0]), str(e[1]), str(e[2])) for e in edge_list}
            in_batch = {
                edge_key: owners
                for edge_key, owners in ownership.edge_owners.items()
                if edge_key in batch_keys
            }
            # Grouped by key set, like the nodes above.
            for keys, edge_keys in _group_by_extra_keys(in_batch).items():
                identities = [EdgeIdentity(key[0], key[1], key[2]) for key in edge_keys]
                await graph_engine.attach_edge_source_refs(identities, list(keys), fold_run_arg)
            # Relationship edges this batch's chunks produced but did not write
            # because the graph already held them. They gain their new owners
            # by ref attach alone — no rewrite, so stored edge properties
            # (weights, feedback) stay untouched — otherwise the edge would be
            # deleted with its FIRST producer while these chunks still state it.
            existing = {
                edge_key: owners
                for edge_key, owners in ownership.edge_owners.items()
                if edge_key not in batch_keys
            }
            for keys, edge_keys in _group_by_all_keys(existing).items():
                identities = [EdgeIdentity(key[0], key[1], key[2]) for key in edge_keys]
                await graph_engine.attach_edge_source_refs(identities, list(keys), fold_run_arg)

    # GRAPH BEFORE VECTORS, per artifact. The two stores fail independently,
    # and only one of the two orders is recoverable:
    #
    #   graph ok, vector fails -> the artifact carries its source ref, so
    #     rollback and delete can both find it. Self-healing.
    #   vector ok, graph fails -> the point exists with NO ref anywhere in the
    #     graph. Nothing can discover it again, while CHUNKS retrieval reads
    #     the vector collection directly and happily returns it — content from
    #     a run that reported failure, served to users, permanently.
    #
    # So a node's vector is written only after its graph row, and an edge's
    # vector only after its graph row. Across the two kinds the writes do
    # overlap: the node vectors are written while the edge graph rows are, since
    # neither depends on the other, and the edge vectors follow the edge rows.
    # Finishing every graph write before any vector write was measured slower,
    # because nothing overlapped any more.
    # Nodes index_chunks_for_search embedded earlier in this run (SDK-397) keep
    # their graph upsert but are not embedded a second time, on either path.
    already_indexed = ctx.extras.get(SEARCH_INDEXED_IDS) if ctx is not None else None
    if already_indexed:
        nodes_to_embed = [node for node in nodes if str(node.id) not in already_indexed]
    else:
        nodes_to_embed = nodes

    async def _write_custom_edges():
        # Written in their own call, after the data point edges (COG-3488).
        # Note: custom_edges is already normalized (with nodes) above, before the
        # rollback-ledger upsert, so no second ensure_default_edge_properties here.
        await graph_engine.add_edges(
            custom_edges,
            source_ref_key=fold_source_ref_key,
            pipeline_run_id=fold_run_arg,
        )

    if use_hybrid:
        # Hybrid backends embed inside the graph write, so the already embedded
        # nodes are written without vectors and only the rest with them.
        with timed_step("hybrid_nodes"):
            if len(nodes_to_embed) != len(nodes):
                await graph_engine.add_nodes(
                    [node for node in nodes if str(node.id) in already_indexed], **replace_kwargs
                )
            if nodes_to_embed:
                await graph_engine.add_nodes_with_vectors(nodes_to_embed)
        with timed_step("hybrid_edges"):
            await graph_engine.add_edges_with_vectors(edges)
            if custom_edges:
                await graph_engine.add_edges_with_vectors(custom_edges)
    elif graph_only:
        with timed_step("graph_nodes"):
            await _write_nodes_grouped()
        with timed_step("graph_edges"):
            await _write_edges_grouped(edges)
            if custom_edges:
                await _write_custom_edges()
    else:
        with timed_step("graph_nodes"):
            await _write_nodes_grouped()

        # One budget for both halves, so together they stay within
        # EMBEDDING_MAX_CONCURRENT_DATA_POINTS at the provider and a slow store holds
        # back embedding for both. The nodes are handed over as they are:
        # index_data_points copies only what it must.
        budget = indexing_budget(vector_engine)

        # The two halves overlap, so their timed steps overlap: vector_nodes can run
        # inside graph_edges, and the step times then add up to more than the wall time.
        async def _index_nodes():
            with timed_step("vector_nodes"):
                await index_data_points(nodes_to_embed, vector_engine=vector_engine, budget=budget)

        async def _write_edges_then_index():
            with timed_step("graph_edges"):
                await _write_edges_grouped(edges)
                if custom_edges:
                    await _write_custom_edges()
            if index_edges:
                # One pass over both edge lists: an edge type they share is
                # embedded and written once, not once per list.
                with timed_step("vector_edges"):
                    await index_graph_edges(
                        edges + custom_edges if custom_edges else edges,
                        vector_engine=vector_engine,
                        budget=budget,
                    )

        await _run_to_completion(_index_nodes(), _write_edges_then_index())

    if custom_edges:
        edges.extend(custom_edges)

    if stores_provenance and use_hybrid:
        # Hybrid backends write nodes/edges and their vectors in one call that
        # cannot yet fold provenance, so stamp the source refs in a separate
        # attach pass (chunk-scoped where ownership exists, document-scoped
        # otherwise). This keeps a write-then-attach window for hybrid graphs
        # only; the non-hybrid path above is already atomic.
        run_arg = str(pipeline_run_id) if pipeline_run_id else None

        attach_nodes: dict = {}
        for node in nodes:
            owners = ownership.node_owners.get(str(node.id)) if ownership else None
            for key in owners or [fold_source_ref_key]:
                attach_nodes.setdefault(key, []).append(str(node.id))
        for ref_key, node_ids in attach_nodes.items():
            await graph_engine.attach_node_source_refs(node_ids, [ref_key], run_arg)

        attach_edges: dict = {}
        written_edge_keys = set()
        for edge in edges:
            edge_key = (str(edge[0]), str(edge[1]), str(edge[2]))
            written_edge_keys.add(edge_key)
            owners = ownership.edge_owners.get(edge_key) if ownership else None
            for key in owners or [fold_source_ref_key]:
                attach_edges.setdefault(key, []).append(
                    EdgeIdentity(edge_key[0], edge_key[1], edge_key[2])
                )
        # Produced-but-existing relationship edges (see the non-hybrid path).
        if ownership:
            for edge_key, owners in ownership.edge_owners.items():
                if edge_key in written_edge_keys:
                    continue
                for key in owners:
                    attach_edges.setdefault(key, []).append(
                        EdgeIdentity(edge_key[0], edge_key[1], edge_key[2])
                    )
        for ref_key, identities in attach_edges.items():
            await graph_engine.attach_edge_source_refs(identities, [ref_key], run_arg)

    # Capture only after graph/vector writes succeeded. This is memory-only for
    # normal documents and is flushed once at data-item completion; very large
    # documents use a bounded bulk flush configured by EDGE_EVIDENCE_FLUSH_THRESHOLD.
    # The original ``data_points`` are passed, not the expanded ``nodes``: expansion
    # rebuilds nodes as stripped copies, and the chunks a cognify batch carries are
    # nested under its TextSummary objects — capture walks the object graph itself.
    with timed_step("edge_evidence"):
        await capture_graph_provenance(data_points, edges, ctx)

    # Audit ledger (PROVENANCE_TRACKING): recorded here, at the one seam every
    # DataPoint batch crosses, so improve(), code graph, skills and custom
    # pipelines are covered the same as cognify. A no-op when off; when on, a
    # ledger write that fails raises and this task fails with it.
    await record_provenance_at_storage(data_points, ctx)

    return data_points
