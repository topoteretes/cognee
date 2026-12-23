"""Temporal rerank on top of HybridRetriever: the TEMPORAL search type (SDK-828).

The candidate fetch and the query-interval extraction run concurrently. The
``Timestamp`` nodes inside the window are looked up (``get_timestamps_in_range``)
and the chunks attached to them (document chunks, DLT rows) join the candidates
after hybrid's own (``temporal_hybrid.expansion``): similarity barely sees dates,
so the rows a window names are mostly outside the fetched set. The graph adapter is then asked
which candidates are attached to a Timestamp inside the window
(``get_temporal_anchors``, a native query on Ladybug, Neo4j and the Postgres
demo, a neighbourhood walk elsewhere), the oversized candidate set is reordered
so the anchored candidates come first (``HybridCandidates.prioritize``), ranked
by how tightly their best matched timestamp fits the window
(``tightness_rank``): for "18 March 1965" a chunk dated 1965-03-18 comes before
one that only says "1965", whichever edge carried the date, while dates at least
as precise as the question rank alike and keep their similarity order, and
``finalize`` — the same step plain hybrid uses — cuts it to ``top_k`` and selects
the facts against the entities that survive the cut. Context formatting and
completion are inherited unchanged.

get_retrieved_objects returns the plain hybrid result shape — the reranked
view, or the baseline slice on fallback. Diagnostics for the last query live
on the instance: last_interval, last_reason, last_anchors, last_baseline.
"""

import asyncio
from functools import partial

from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.infrastructure.databases.unified import get_unified_engine
from cognee.modules.retrieval.exceptions.exceptions import QueryValidationError
from cognee.modules.retrieval.hybrid.candidates import HybridCandidates
from cognee.modules.retrieval.hybrid.chunks import chunk_collections, dlt_rows_indexed
from cognee.modules.retrieval.hybrid.results import empty_hybrid_result
from cognee.modules.retrieval.hybrid_retriever import HybridRetriever
from cognee.modules.retrieval.temporal_hybrid.expansion import (
    eligible_chunks_in_window,
    retrieve_in_collections,
)
from cognee.modules.retrieval.temporal_hybrid.matching import (
    empty_anchors,
    extract_query_interval,
    tightest_first,
    tightness_rank,
    to_epoch_ms,
    window_span_ms,
)
from cognee.modules.retrieval.utils.resolved_context import user_resolution_scope
from cognee.modules.retrieval.utils.results import result_id
from cognee.modules.retrieval.utils.validate_queries import validate_retriever_input
from cognee.shared.logging_utils import get_logger

logger = get_logger("TemporalHybridRetriever")
FALLBACK_WARNING = (
    "No time-anchored data found for this question; answering with HYBRID search instead."
)
# The question yielded no time window, so the graph's dates were never consulted.
# The reason (no_time_constraint / invalid_interval) stays on last_reason, not in the
# log: it reflects what the extraction LLM made of the question, not the question.
NO_WINDOW_WARNING = (
    "Could not extract a time window from this question; answering with HYBRID search instead."
)


class TemporalHybridRetriever(HybridRetriever):
    """Hybrid retrieval reranked by temporal overlap, falling back to plain hybrid."""

    def __init__(self, candidate_top_k: int | None = None, top_k: int | None = 5, **kwargs):
        # The REST request models accept ``top_k: null`` and the registry passes it
        # through unchanged; resolve it here, before the arithmetic, the way
        # HybridRetriever's lanes fall back to their own defaults.
        if top_k is None:
            top_k = 5
        if candidate_top_k is None:
            candidate_top_k = top_k * 4
        if top_k <= 0 or candidate_top_k < top_k:
            raise QueryValidationError(
                message="limits must be positive with top_k <= candidate_top_k"
            )
        super().__init__(
            chunks_top_k=candidate_top_k,
            entities_top_k=candidate_top_k,
            facts_top_k=top_k,
            **kwargs,
        )
        self.top_k = top_k
        self._reset_diagnostics()

    def _reset_diagnostics(self) -> None:
        self.last_interval = (None, None)
        self.last_reason = None
        self.last_anchors = empty_anchors()
        self.last_expansion: set[str] = set()
        self.last_baseline = empty_hybrid_result()

    def _finalize(self, candidates: HybridCandidates) -> dict:
        return candidates.finalize(chunks_limit=self.top_k, entities_limit=self.top_k)

    async def _anchors(self, start, end, candidates: HybridCandidates) -> dict:
        """Which candidate chunks and entities are attached to a time in the window."""
        graph = await get_graph_engine()
        chunk_ids = {
            chunk_id for chunk_id in (result_id(chunk) for chunk in candidates.chunks) if chunk_id
        }
        entity_ids = {
            str(entity["id"])
            for entity in candidates.entities
            if isinstance(entity, dict) and entity.get("id")
        }
        anchors = await graph.get_temporal_anchors(
            chunk_ids, entity_ids, to_epoch_ms(start), to_epoch_ms(end)
        )
        return {
            "timestamp_ids": set(anchors.get("timestamp_ids") or ()),
            "chunk_ids": set(anchors.get("chunk_ids") or ()),
            "entity_ids": set(anchors.get("entity_ids") or ()),
            "chunk_timestamps": {
                str(chunk_id): set(timestamp_ids)
                for chunk_id, timestamp_ids in (anchors.get("chunk_timestamps") or {}).items()
            },
        }

    async def _expand_from_window(
        self, graph, timestamps: list[dict], candidates: HybridCandidates
    ) -> HybridCandidates:
        """Add the chunks (document chunks, DLT rows) attached to the in-window timestamps.

        Hybrid chose its candidates by similarity, which barely sees dates; the
        window's own timestamps name the rest. At most ``candidate_top_k`` eligible
        chunks (in the node set, not candidates yet) are added, tightest timestamp
        first, after hybrid's candidates so the fetch's ranking stays ahead within
        the anchored set. Entities are left to
        the entity lane: an entity attached to a window is usually a hub with
        edges into many times ("the space race"), not an answer to the question.
        """
        known = {result_id(chunk) for chunk in candidates.chunks}
        # Tightest timestamps first: a bare year that also overlaps the window
        # must not spend the budget before the day the question names.
        timestamps = tightest_first(timestamps)
        vector = self._unified_engine.vector
        load_chunks = partial(
            retrieve_in_collections,
            vector,
            chunk_collections(await dlt_rows_indexed(vector)),
            node_name=self.node_name,
            node_name_filter_operator=self.node_name_filter_operator,
        )
        chunks = await eligible_chunks_in_window(
            graph, timestamps, known, self.chunks_top_k, load_chunks
        )
        self.last_expansion = {result_id(chunk) for chunk in chunks}
        await self._prepare_chunks(chunks)
        return candidates.extend(chunks)

    @user_resolution_scope()
    async def get_retrieved_objects(self, query=None, query_batch=None) -> dict:
        if query_batch:
            raise NotImplementedError("TemporalHybridRetriever answers one query at a time")
        # The checks HybridRetriever.get_retrieved_objects runs before its fetch,
        # ahead of the empty-graph return so a blank query is still refused there.
        validate_retriever_input(query, query_batch, self._use_session_cache())
        self._reset_diagnostics()

        # Duplicates super()'s emptiness check on purpose: returning here keeps
        # the empty-graph path free of LLM and embedding calls.
        self._unified_engine = await get_unified_engine()
        if await self._unified_engine.graph.is_empty():
            self.last_reason = "empty_graph"
            return empty_hybrid_result()

        candidates, (start, end, reason) = await asyncio.gather(
            self._fetch_candidates(query),
            extract_query_interval(query),
        )
        self.last_interval = (start, end)
        self.last_baseline = self._finalize(candidates)
        if reason is not None:
            self.last_reason = reason
            logger.warning(NO_WINDOW_WARNING)
            return self.last_baseline

        # The window's own timestamps widen the candidate pool before the anchors
        # are read: similarity alone misses most rows dated inside a window.
        graph = await get_graph_engine()
        in_window = await graph.get_timestamps_in_range(to_epoch_ms(start), to_epoch_ms(end))
        if in_window:
            candidates = await self._expand_from_window(graph, in_window, candidates)

        self.last_anchors = await self._anchors(start, end, candidates)
        if not self.last_anchors["timestamp_ids"]:
            # Nothing in the candidate set is dated inside the window. Tell the
            # two cases apart for the diagnostics: a window the graph has no
            # time in at all, or one whose matches could not be retrieved.
            self.last_reason = "no_candidate_overlap" if in_window else "no_temporal_match"
            logger.warning(FALLBACK_WARNING)
            return self.last_baseline

        reranked = self._finalize(
            candidates.prioritize(
                self.last_anchors["chunk_ids"],
                self.last_anchors["entity_ids"],
                chunk_rank=tightness_rank(
                    self.last_anchors["chunk_timestamps"], in_window, window_span_ms(start, end)
                ),
            )
        )
        if reranked["chunks"] == self.last_baseline["chunks"] and (
            reranked["entities"] == self.last_baseline["entities"]
        ):
            # Informational: the window matched, but nothing in the candidate set
            # moved. The result is the baseline either way.
            self.last_reason = "no_candidate_overlap"
        return reranked
