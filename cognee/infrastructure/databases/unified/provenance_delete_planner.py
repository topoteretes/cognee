"""Retry-safe planner for graph-provenance source-ref removal.

Given snapshots of the matched nodes/edges and the set of source refs to remove
from each, the planner decides which artifacts become *unowned* (no owning
source ref remains -> hard delete) versus which merely *survive* (some ref
remains -> detach the targeted refs only). It then performs the removal in a
retry-safe order:

  1. delete vectors for unowned artifacts (from snapshots only),
  2. ``remove_*_source_refs`` for the targeted refs on ALL matched artifacts
     (idempotent),
  3. ``delete_nodes`` / ``delete_edge_triples`` for the unowned artifacts.

Vectors are deleted first so that a failure leaves graph provenance intact and a
retry converges. All three steps are individually idempotent.

Vector ids mirror ``delete_from_graph_and_vector``:
  - node -> collection ``f"{node_type}_{field}"`` for each indexed field,
    id = node_id;
  - edge -> ``EdgeType.id_for(edge_text)`` in ``EdgeType_relationship_name``;
    ``generate_node_id(source_id + relationship_name + target_id)`` in
    ``Triplet_text`` (best-effort; legacy rows only — cognee no longer writes
    that collection, but databases built before SDK-1115 may hold it).
"""

import dataclasses
from dataclasses import dataclass

from cognee.infrastructure.databases.provenance import (
    EdgeDeleteData,
    EdgeIdentity,
    NodeDeleteData,
)
from cognee.modules.engine.utils import generate_node_id
from cognee.modules.graph.models.EdgeType import EdgeType
from cognee.modules.graph.utils.prepare_edges_for_storage import get_edge_retrieval_text
from cognee.shared.logging_utils import get_logger

logger = get_logger("provenance_delete_planner")


@dataclass
class SourceRefRemovalResult:
    """Artifacts hard-deleted by a source-ref removal (survivors are excluded).

    Consumed by session invalidation to find cached answers that used the
    deleted elements. Instances are always truthy — "handled, deleted nothing"
    must still read as handled. ``matched`` is whether the refs owned any
    artifact, deleted or surviving.
    """

    deleted_node_ids: list[str] = dataclasses.field(default_factory=list)
    deleted_edges: list[EdgeIdentity] = dataclasses.field(default_factory=list)
    matched: bool = False


def _is_unowned(current_refs: list[str], removed_refs: list[str]) -> bool:
    """True when removing ``removed_refs`` leaves no owning source ref."""
    return len(set(current_refs) - set(removed_refs)) == 0


async def _delete_vector_points(vector_engine, collection: str, ids: list[str]) -> None:
    """Delete vector points, treating absent collections as an idempotent no-op."""
    if not ids:
        return

    if not await vector_engine.has_collection(collection):
        return

    await vector_engine.delete_data_points(collection, ids)


async def execute_source_ref_removal(
    graph_engine,
    vector_engine,
    *,
    node_data: dict[str, NodeDeleteData],
    edge_data: dict[EdgeIdentity, EdgeDeleteData],
    refs_by_node: dict[str, list[str]],
    refs_by_edge: dict[EdgeIdentity, list[str]],
) -> SourceRefRemovalResult:
    """Remove the given source refs and hard-delete artifacts that become unowned."""
    # ------------------------------------------------------------------
    # 1. Partition matched artifacts into unowned (delete) vs surviving (detach).
    # ------------------------------------------------------------------
    unowned_node_ids: list[str] = []
    for node_id, data in node_data.items():
        removed = refs_by_node.get(node_id, [])
        if _is_unowned(data.source_ref_keys, removed):
            unowned_node_ids.append(node_id)

    unowned_edges: list[EdgeIdentity] = []
    for edge, data in edge_data.items():
        removed = refs_by_edge.get(edge, [])
        if _is_unowned(data.source_ref_keys, removed):
            unowned_edges.append(edge)

    # ------------------------------------------------------------------
    # 2. Delete vectors for unowned artifacts (from snapshots only).
    # ------------------------------------------------------------------
    node_vector_collections: dict[str, list[str]] = {}
    for node_id in unowned_node_ids:
        data = node_data[node_id]
        for field in data.indexed_fields:
            collection_name = f"{data.node_type}_{field}"
            node_vector_collections.setdefault(collection_name, []).append(node_id)

    for collection, ids in node_vector_collections.items():
        await _delete_vector_points(vector_engine, collection, ids)

    if unowned_edges:
        # Per-edge triplet vectors are tied to a single deleted edge instance, so
        # they are safe to delete here. EdgeType vectors are keyed by *shared*
        # relationship text and may still be used by a surviving edge, so they
        # are handled in _cleanup_orphaned_edge_types (after the graph delete,
        # against the truly-orphaned text set) — never blindly here.
        triplet_ids: list[str] = [
            str(generate_node_id(edge.source_id + edge.relationship_name + edge.target_id))
            for edge in unowned_edges
        ]
        if triplet_ids:
            await _delete_vector_points(vector_engine, "Triplet_text", triplet_ids)

    # ------------------------------------------------------------------
    # 3. Remove the targeted refs from SURVIVING artifacts only (idempotent).
    #    Unowned artifacts keep their refs until they are hard-deleted below, so
    #    a failed hard delete leaves them rediscoverable by source ref on retry
    #    (Part 0 retry-safe order: delete unowned without first stripping refs).
    # ------------------------------------------------------------------
    unowned_node_set = set(unowned_node_ids)
    nodes_by_removed_refs: dict[tuple[str, ...], list[str]] = {}
    for node_id in node_data:
        if node_id in unowned_node_set:
            continue
        removed = refs_by_node.get(node_id, [])
        if not removed:
            continue
        nodes_by_removed_refs.setdefault(tuple(removed), []).append(node_id)

    for removed_refs, node_ids in nodes_by_removed_refs.items():
        await graph_engine.remove_node_source_refs(node_ids, list(removed_refs))

    unowned_edge_set = set(unowned_edges)
    edges_by_removed_refs: dict[tuple[str, ...], list[EdgeIdentity]] = {}
    for edge in edge_data:
        if edge in unowned_edge_set:
            continue
        removed = refs_by_edge.get(edge, [])
        if not removed:
            continue
        edges_by_removed_refs.setdefault(tuple(removed), []).append(edge)

    for removed_refs, edges in edges_by_removed_refs.items():
        await graph_engine.remove_edge_source_refs(edges, list(removed_refs))

    # ------------------------------------------------------------------
    # 4. Hard-delete unowned artifacts.
    # ------------------------------------------------------------------
    if unowned_node_ids:
        await graph_engine.delete_nodes(unowned_node_ids)

    if unowned_edges:
        await graph_engine.delete_edge_triples(unowned_edges)

    # ------------------------------------------------------------------
    # 5. Post-delete cleanup parity with delete_from_graph_and_vector
    #    (best-effort, non-fatal).
    # ------------------------------------------------------------------
    await _cleanup_orphaned_edge_types(graph_engine, vector_engine, unowned_edges, edge_data)
    await _cleanup_orphaned_nodeset_tags(graph_engine, vector_engine, unowned_node_ids, node_data)

    return SourceRefRemovalResult(
        deleted_node_ids=list(unowned_node_ids),
        deleted_edges=list(unowned_edges),
        matched=bool(node_data or edge_data),
    )


async def _cleanup_orphaned_edge_types(
    graph_engine,
    vector_engine,
    unowned_edges: list[EdgeIdentity],
    edge_data: dict[EdgeIdentity, EdgeDeleteData],
) -> None:
    """Prune EdgeType nodes (and their vectors) whose text no longer appears.

    EdgeType artifacts are keyed by *shared* relationship text, so an EdgeType is
    only orphaned when no surviving edge in the graph still uses that text. We
    delete the graph node and the vector point together, off the same orphaned-
    text set, so a relationship that another edge still uses keeps both.

    Without the collection there is nothing to prune, and the graph is not asked
    which texts are still in use (a read that grows with the graph).

    The graph delete is done by now, so nothing here may fail it: its caller needs the
    deleted ids, and a retry would no longer find them.
    """
    deleted_edge_texts: set[str] = set()
    for edge in unowned_edges:
        data = edge_data[edge]
        edge_text = get_edge_retrieval_text(data.edge_text, edge.relationship_name)
        if edge_text:
            deleted_edge_texts.add(edge_text)

    if not deleted_edge_texts:
        return

    try:
        if not await vector_engine.has_collection("EdgeType_relationship_name"):
            return
        # Only the deleted texts are asked about: reading every remaining edge to
        # collect all texts made each delete cost what the whole graph holds.
        remaining_edge_texts = await graph_engine.find_edge_texts_in_use(sorted(deleted_edge_texts))

        orphaned_edge_texts = [
            edge_text for edge_text in deleted_edge_texts if edge_text not in remaining_edge_texts
        ]
        orphaned_edge_type_ids = [str(EdgeType.id_for(text)) for text in orphaned_edge_texts]

        if orphaned_edge_type_ids:
            await graph_engine.delete_nodes(orphaned_edge_type_ids)
            logger.info(
                "Deleted %d orphaned EdgeType node(s)",
                len(orphaned_edge_type_ids),
            )
            try:
                await vector_engine.delete_data_points(
                    "EdgeType_relationship_name", orphaned_edge_type_ids
                )
            except Exception as error:
                logger.warning(
                    "EdgeType vector cleanup failed (non-fatal): %s", error, exc_info=True
                )
    except Exception as error:
        logger.warning("EdgeType cleanup failed (non-fatal): %s", error, exc_info=True)


async def _cleanup_orphaned_nodeset_tags(
    graph_engine,
    vector_engine,
    unowned_node_ids: list[str],
    node_data: dict[str, NodeDeleteData],
) -> None:
    """Strip NodeSet tags belonging to deleted NodeSet nodes from surviving rows."""
    removed_nodeset_tags: set[str] = set()
    for node_id in unowned_node_ids:
        data = node_data[node_id]
        if data.node_type == "NodeSet":
            label = data.node_properties.get("name")
            if label:
                removed_nodeset_tags.add(label)

    if not removed_nodeset_tags:
        return

    tags_to_remove = sorted(removed_nodeset_tags)
    try:
        await graph_engine.remove_belongs_to_set_tags(tags_to_remove)
    except Exception as error:
        logger.warning("Graph NodeSet tag cleanup failed (non-fatal): %s", error, exc_info=True)

    try:
        await vector_engine.remove_belongs_to_set_tags(tags_to_remove)
    except Exception as error:
        logger.warning("Vector NodeSet tag cleanup failed (non-fatal): %s", error, exc_info=True)
