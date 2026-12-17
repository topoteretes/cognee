"""Widen a temporal rerank's candidate pool with what the window itself points at.

Hybrid's candidates are chosen by vector similarity, and embeddings barely encode
dates: on a table of 445 contract rows the nine approved on 2 October 2026 rarely
land in the twenty candidates for "approved on 2 October 2026". The graph knows
them anyway: every one has an edge into that day's ``Timestamp`` node. So once
the window is known, the nodes attached to the in-window timestamps are added to
the candidates (after hybrid's own, which keep their relevance order) before the
anchors are computed; the existing rerank then moves them to the front.

Only chunks are added (document chunks and DLT rows): what counts as one is
decided by the vector store, not by type names, so an attached id found in a
chunk collection joins and anything else (entities, schema tables, columns) is
ignored, as is a chunk outside the node set. What is ignored takes no place in the
budget of added chunks. Entities stay with the entity lane: an entity attached to a window is
usually a hub with edges into many times ("the space race", "cold war"), and
promoting those displaces the entities the question is about.
"""

from collections.abc import Awaitable, Callable
from typing import Any

from cognee.modules.retrieval.hybrid.results import payload_matches_node_filter
from cognee.modules.retrieval.utils.results import payload, result_id

# Loads the eligible chunks among the given node ids, in the order of the ids.
LoadChunks = Callable[[list[str]], Awaitable[list[Any]]]


def attached_node_ids(timestamps: list[dict], nodes_edges: tuple[list, list]) -> list[str]:
    """Ids of the nodes with an edge into one of ``timestamps``, in timestamp order.

    ``nodes_edges`` is ``get_neighborhood(timestamp ids, depth=1)``; only edges
    whose target is one of the timestamps count, so a timestamp's other
    neighbours (and the timestamps themselves) are never candidates.
    """
    order = {str(ts["id"]): index for index, ts in enumerate(timestamps)}
    _nodes, edges = nodes_edges
    attached: dict[str, int] = {}
    for source, target, _relationship, _properties in edges:
        rank = order.get(str(target))
        if rank is None or str(source) in order:
            continue
        current = attached.get(str(source))
        if current is None or rank < current:
            attached[str(source)] = rank
    return sorted(attached, key=lambda node_id: (attached[node_id], node_id))


async def eligible_chunks_in_window(
    graph_engine: Any, timestamps: list[dict], known: set[str], wanted: int, load_chunks: LoadChunks
) -> list[Any]:
    """The first ``wanted`` eligible chunks attached to ``timestamps``, in
    ``attached_node_ids``'s order, leaving out ``known``, read only as far as needed.

    Only what ``load_chunks`` returns counts towards ``wanted``: an attached entity or a
    chunk outside the node set takes no place.

    Timestamps are read in their order, in batches that double (1, 2, 4, ...). A node is
    ranked by the first timestamp it is attached to, so once the timestamps read so far
    have given ``wanted`` chunks, no later timestamp can change which they are. Nothing
    else ends the read: the chunks are those of a read of the whole window, for a day
    with a few events and for a day with many.
    """
    seen = known | {str(ts["id"]) for ts in timestamps}
    chunks: list[Any] = []
    start, size = 0, 1
    while start < len(timestamps) and len(chunks) < wanted:
        batch = timestamps[start : start + size]
        nodes_edges = await graph_engine.get_neighborhood([str(ts["id"]) for ts in batch], depth=1)
        new = [node_id for node_id in attached_node_ids(batch, nodes_edges) if node_id not in seen]
        seen.update(new)
        chunks += await _first_eligible(new, wanted - len(chunks), load_chunks)
        start, size = start + size, size * 2
    return chunks


async def _first_eligible(node_ids: list[str], wanted: int, load_chunks: LoadChunks) -> list[Any]:
    """The first ``wanted`` chunks among ``node_ids``, loaded in slices that double."""
    chunks: list[Any] = []
    start, size = 0, wanted
    while start < len(node_ids) and len(chunks) < wanted:
        chunks += await load_chunks(node_ids[start : start + size])
        start, size = start + size, size * 2
    return chunks[:wanted]


async def retrieve_in_collections(
    vector_engine: Any,
    collections: tuple[str, ...],
    node_ids: list[str],
    node_name: list[str] | None,
    node_name_filter_operator: str,
) -> list[Any]:
    """The vector rows for ``node_ids`` across ``collections``, in ``node_ids`` order.

    A collection the dataset does not have raises in the engine the same way the
    lanes' searches do; callers pass the collections the search already gated.
    """
    if not node_ids:
        return []
    by_id: dict[str, Any] = {}
    for collection in collections:
        for hit in await vector_engine.retrieve(collection, node_ids):
            hit_id = result_id(hit)
            if (
                hit_id
                and hit_id not in by_id
                and payload_matches_node_filter(payload(hit), node_name, node_name_filter_operator)
            ):
                by_id[hit_id] = hit
    return [by_id[node_id] for node_id in node_ids if node_id in by_id]
