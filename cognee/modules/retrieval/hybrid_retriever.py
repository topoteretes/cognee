import asyncio
from typing import Any

from cognee.base_config import get_base_config
from cognee.context_global_variables import session_user
from cognee.infrastructure.databases.cache.config import CacheConfig
from cognee.infrastructure.databases.unified import get_unified_engine
from cognee.infrastructure.session.get_session_manager import get_session_manager
from cognee.modules.ontology.models import ONTOLOGY_CLASS_CATEGORY
from cognee.modules.ontology.query_grounding import (
    GroundedConcept,
    ground,
    with_grounding_block,
)
from cognee.modules.retrieval.base_retriever import BaseRetriever
from cognee.modules.retrieval.exceptions.exceptions import NoDataError
from cognee.modules.retrieval.hybrid.candidates import HybridCandidates
from cognee.modules.retrieval.hybrid.chunks import (
    chunk_collections,
    dlt_rows_indexed,
    retrieve_hybrid_chunks,
)
from cognee.modules.retrieval.hybrid.context import (
    extract_context_object_ids as extract_hybrid_object_ids,
)
from cognee.modules.retrieval.hybrid.context import (
    format_hybrid_context,
    format_hybrid_context_batch,
)
from cognee.modules.retrieval.hybrid.entities import (
    build_entities,
    entity_collections,
    pin_grounded_entities,
    search_entities,
)
from cognee.modules.retrieval.hybrid.external_metadata import project_external_metadata
from cognee.modules.retrieval.hybrid.facts import FactCandidates, fact_candidates
from cognee.modules.retrieval.hybrid.merge import merge_hybrid_results
from cognee.modules.retrieval.hybrid.references import cite_hybrid_completions
from cognee.modules.retrieval.hybrid.truth import build_truth_context
from cognee.modules.retrieval.utils.completion import (
    SessionPrompt,
    generate_completion,
    generate_completion_batch,
)
from cognee.modules.retrieval.utils.conflict_context import attach_chunk_conflicts
from cognee.modules.retrieval.utils.document_sources import name_chunk_documents
from cognee.modules.retrieval.utils.evidence import chunk_context_evidence
from cognee.modules.retrieval.utils.global_context import (
    format_global_context_prelude,
    load_root_text,
    search_top_global_context_summaries,
)
from cognee.modules.retrieval.utils.resolved_context import user_resolution_scope
from cognee.modules.retrieval.utils.validate_queries import validate_retriever_input
from cognee.modules.user_preferences import load_preference_text, load_preference_weights
from cognee.shared.logging_utils import get_logger

logger = get_logger("HybridRetriever")


class HybridRetriever(BaseRetriever):
    """Completion retriever using chunk, entity, and optional global-context channels."""

    # Resolved once per retrieval and reused by the context builders; see
    # GraphCompletionRetriever for the same pattern.
    _unified_engine = None

    # Search is not an LLM gateway: when every channel comes back empty there
    # is no answer to give (SDK-270 / gh #3728).
    skip_completion_on_empty_context = True

    def __init__(
        self,
        chunks_top_k: int | None = 5,
        entities_top_k: int | None = 5,
        max_edges_per_entity: int = 10,
        node_name: list[str] | None = None,
        node_name_filter_operator: str = "OR",
        include_global_context_index: bool = False,
        global_context_index_top_k: int = 3,
        session_id: str | None = None,
        response_model: type = str,
        include_references: bool = False,
        user_prompt_path: str = "hybrid_context_for_question.txt",
        system_prompt_path: str = "answer_simple_question.txt",
        system_prompt: str | None = None,
        text_summaries_top_k: int | None = None,
        use_importance_weight: bool = True,
        use_truth_weight: bool = False,
        facts_top_k: int | None = 5,
        include_external_metadata: bool = False,
        external_metadata_keys: list[str] | None = None,
    ):
        self.chunks_top_k = chunks_top_k if chunks_top_k is not None else 5
        self.entities_top_k = entities_top_k if entities_top_k is not None else 5
        self.max_edges_per_entity = max_edges_per_entity
        self.node_name = node_name
        self.node_name_filter_operator = node_name_filter_operator
        self.include_global_context_index = include_global_context_index
        self.global_context_index_top_k = global_context_index_top_k
        self.session_id = session_id
        self.response_model = response_model
        self.include_references = include_references
        # The chunks the last append_references cited; get_context_evidence
        # reports them. Every answer and the empty-context skip reset it, so a
        # reused instance never reports an earlier call's chunks.
        self._cited_chunks: list = []
        self.user_prompt_path = user_prompt_path
        self.system_prompt_path = system_prompt_path
        self.system_prompt = system_prompt
        self.text_summaries_top_k = text_summaries_top_k
        self.use_importance_weight = use_importance_weight
        self.use_truth_weight = use_truth_weight
        self.facts_top_k = facts_top_k if facts_top_k is not None else 5
        # Opt-in: surface allowlisted keys of the document external_metadata
        # stored on each chunk. Off by default, so returned objects and the
        # prompt stay exactly as before.
        self.include_external_metadata = include_external_metadata
        self.external_metadata_keys = list(external_metadata_keys or [])

    def _use_session_cache(self) -> bool:
        user = session_user.get()
        user_id = getattr(user, "id", None)
        return bool(user_id and CacheConfig().caching)

    @user_resolution_scope()
    async def get_retrieved_objects(
        self, query: str | None = None, query_batch: list[str] | None = None
    ) -> Any:
        validate_retriever_input(query, query_batch, self._use_session_cache())
        self._unified_engine = await get_unified_engine()
        if await self._unified_engine.graph.is_empty():
            # Same contract as GraphCompletionRetriever (SDK-270 / gh #3728): an
            # empty graph is a state problem, not a query miss, and this is the
            # default search type -- it must not answer a fresh install with a
            # dict of empty channels while every other completion type says 404.
            raise NoDataError(
                "The knowledge graph is empty. Ingest data through Cognee before searching."
            )
        if query_batch:
            return list(await asyncio.gather(*[self._retrieve_one(q) for q in query_batch]))
        return await self._retrieve_one(query)

    async def _retrieve_one(self, query: str) -> dict[str, Any]:
        candidates = await self._fetch_candidates(query)
        return candidates.finalize(
            chunks_limit=self.chunks_top_k, entities_limit=self.entities_top_k
        )

    async def _fetch_candidates(self, query: str) -> HybridCandidates:
        """Everything the lanes find for ``query``, uncut.

        The cut and the fact selection happen in ``finalize``: plain hybrid cuts
        to its own limits right away; a retriever that reorders the candidates
        first (the temporal rerank) cuts afterwards. Nothing is kept on the
        instance, so ``query_batch`` can run this concurrently."""
        query_embeddings = await self._unified_engine.vector.embedding_engine.embed_text([query])
        query_vector = query_embeddings[0]

        truth = await build_truth_context(
            self._unified_engine,
            query_vector,
            use_truth_weight=self.use_truth_weight,
            chunks_top_k=self.chunks_top_k,
            node_name=self.node_name,
            node_name_filter_operator=self.node_name_filter_operator,
        )

        # Personal prefers weights ride into the chunk-lane ranking only —
        # the entity lane selects by vector top-k with no re-rankable score
        # list. The lookup is memoized per context — on a concurrent session
        # turn each gather lane inherits the read warmed by
        # warm_preference_cache; without that warm a lane's read is its own —
        # and fails open: flag off, no node, or any error yields {}, keeping
        # ranking byte-identical to an un-personalized run.
        personal_weights = await load_preference_weights()
        concepts = await ground(query)

        # One check decides for both lanes whether the DLT collections are read.
        include_dlt = await dlt_rows_indexed(self._unified_engine.vector)

        chunk_objects, (entities, facts) = await asyncio.gather(
            retrieve_hybrid_chunks(
                vector_engine=self._unified_engine.vector,
                query=query,
                chunks_top_k=self.chunks_top_k,
                text_summaries_top_k=self.text_summaries_top_k,
                node_name=self.node_name,
                node_name_filter_operator=self.node_name_filter_operator,
                use_importance_weight=self.use_importance_weight,
                query_vector=query_vector,
                use_truth_weight=self.use_truth_weight,
                q_coords=truth.q_coords,
                truth_state_by_id=truth.truth_state_by_id,
                current_truth_epoch=truth.current_truth_epoch,
                personal_weights=personal_weights,
                personal_influence=get_base_config().personalization_influence,
                collections=chunk_collections(include_dlt),
            ),
            self._retrieve_entities_and_facts(query, query_vector, include_dlt, concepts=concepts),
        )
        await self._prepare_chunks(chunk_objects["chunks"])
        return HybridCandidates(
            chunks=chunk_objects["chunks"],
            chunk_summaries=chunk_objects["chunk_summaries"],
            entities=entities,
            fact_candidates=facts,
        )

    async def _prepare_chunks(self, chunks: list) -> None:
        """Make retrieved chunks ready to show, in place.

        Every chunk goes through here, whichever lane found it: only allowlisted
        metadata stays, conflicts and user decisions are attached, and the
        documents are named when references are on.
        """
        project_external_metadata(
            chunks, self.include_external_metadata, self.external_metadata_keys
        )
        await attach_chunk_conflicts(chunks, graph_engine=self._unified_engine.graph)
        if self.include_references:
            await name_chunk_documents(chunks)

    async def _retrieve_entities_and_facts(
        self,
        query: str,
        query_vector: list[float],
        include_dlt: bool = False,
        *,
        concepts: list[GroundedConcept],
    ) -> tuple[list[dict], FactCandidates]:
        """Entity lane, run concurrently with the chunk lane so the graph round trip for
        edge bullets overlaps the chunk pipeline's ranking and summary loading.

        Returns the entities and the fact candidates: the edges read from the graph around
        the matched entities, ranked by the vectors already stored for their endpoints and
        by the query's words in their own text (``build_entities``). The facts themselves
        are selected by the caller once it knows which entities it shows."""
        entity_hits = await search_entities(
            self._unified_engine.vector,
            query,
            self.entities_top_k,
            self.node_name,
            self.node_name_filter_operator,
            query_vector,
            collections=entity_collections(include_dlt),
        )
        # Ontology concepts the query names lead the entity lane: the tables that
        # realize a class, and the relations of an individual, are what "customer"
        # or "Acme" means in the business model.
        entity_hits = pin_grounded_entities(entity_hits, concepts)
        from cognee.modules.retrieval.utils.resolved_context import (
            apply_entity_resolutions,
            attach_fact_explanations,
            read_user_explanations,
            read_user_resolutions,
        )

        resolutions = await read_user_resolutions(self._unified_engine.graph)
        entities, fact_bullets = await build_entities(
            self._unified_engine.graph,
            entity_hits,
            self.max_edges_per_entity,
            self.node_name,
            self.node_name_filter_operator,
            pinned_ids={concept.node_id for concept in concepts},
            pinned_class_ids={
                concept.node_id
                for concept in concepts
                if concept.category == ONTOLOGY_CLASS_CATEGORY
            },
            vector_engine=self._unified_engine.vector,
            query=query,
            query_vector=query_vector,
            # The fact budget plus every edge the shown entities can list: fact selection
            # never goes further down the candidates (``leading_fact_bullets``).
            facts_reach=self.facts_top_k + self.entities_top_k * max(0, self.max_edges_per_entity),
            resolutions=resolutions,
            unified_engine=self._unified_engine,
        )
        apply_entity_resolutions(entities, resolutions)
        return entities, FactCandidates(
            facts=fact_candidates(
                attach_fact_explanations(
                    fact_bullets, await read_user_explanations(self._unified_engine.graph)
                )
            ),
            facts_top_k=self.facts_top_k,
        )

    @user_resolution_scope()
    async def get_context_from_objects(
        self,
        query: str | None = None,
        query_batch: list[str] | None = None,
        retrieved_objects: Any = None,
    ) -> Any:
        if query_batch:
            global_contexts = await asyncio.gather(
                *[
                    self._build_global_context_section(q, objects)
                    for q, objects in zip(query_batch, retrieved_objects)
                ]
            )
            contexts = format_hybrid_context_batch(global_contexts, retrieved_objects)
            return [
                await with_grounding_block(q, context) for q, context in zip(query_batch, contexts)
            ]
        global_context = await self._build_global_context_section(query, retrieved_objects)
        return await with_grounding_block(
            query, format_hybrid_context(global_context, retrieved_objects)
        )

    async def _build_global_context_section(
        self, query: str | None, retrieved_objects: Any = None
    ) -> str:
        if not self.include_global_context_index or not query:
            return ""

        if self._unified_engine is None:
            self._unified_engine = await get_unified_engine()

        from cognee.modules.retrieval.utils.resolved_context import (
            accepted_facts_context,
            read_user_resolutions,
        )

        resolutions = await read_user_resolutions(self._unified_engine.graph)
        root_text, top_summaries = await asyncio.gather(
            load_root_text(),
            search_top_global_context_summaries(
                query,
                self.global_context_index_top_k,
                self._unified_engine.vector,
            ),
        )
        prelude = format_global_context_prelude(root_text, top_summaries)
        used_ids = extract_hybrid_object_ids(retrieved_objects) or {}
        accepted = accepted_facts_context(
            resolutions, used_ids.get("node_ids", []), used_ids.get("edge_ids", [])
        )
        global_context = f"## Global context\n{prelude}" if prelude else ""
        return "\n\n".join(section for section in (global_context, accepted) if section)

    async def get_completion_from_context(
        self,
        query: str | None = None,
        query_batch: list[str] | None = None,
        retrieved_objects: Any = None,
        context: Any = None,
        effective_query: str | None = None,
        turn_preparation=None,
    ) -> list[Any]:
        if self.skip_completion_on_empty_context and not query_batch and not context:
            # Empty context must not reach the LLM: search is not an LLM
            # gateway, and the only possible output is a phantom "no context
            # provided" deflection (SDK-270 / gh #3728). A global-context
            # prelude counts as real grounding, so this only fires when every
            # section came back empty.
            logger.warning("Empty context: skipping LLM completion, returning no results")
            self._cited_chunks = []
            return []

        prompts = {
            "user_prompt_path": self.user_prompt_path,
            "system_prompt_path": self.system_prompt_path,
            "system_prompt": self.system_prompt,
            "response_model": self.response_model,
        }
        use_session = self._use_session_cache() and not query_batch
        if use_session:
            sm = get_session_manager()
            completion = await sm.generate_completion_with_session(
                session_id=self.session_id,
                query=query,
                context=context,
                summarize_context=False,
                used_graph_element_ids=extract_hybrid_object_ids(retrieved_objects),
                max_context_chars=getattr(self, "max_context_chars", None),
                effective_query=effective_query,
                turn_preparation=turn_preparation,
                **prompts,
            )
            completions = [completion]
        elif query_batch:
            preference_text = await load_preference_text()
            completions = await generate_completion_batch(
                query_batch=query_batch,
                context=context,
                session=SessionPrompt(guidance=preference_text),
                **prompts,
            )
        else:
            preference_text = await load_preference_text()
            completions = [
                await generate_completion(
                    query=query,
                    context=context,
                    session=SessionPrompt(guidance=preference_text),
                    **prompts,
                )
            ]
        return await self.append_references(completions, retrieved_objects)

    async def append_references(self, completions: list[Any], retrieved_objects: Any) -> list[Any]:
        if not (self.include_references and self.response_model is str):
            self._cited_chunks = []
            return completions
        completions, self._cited_chunks = cite_hybrid_completions(completions, retrieved_objects)
        return completions

    def get_context_evidence(self, retrieved_objects: Any, dataset_id: Any = None):
        """The chunks the answer's Evidence block cites, as structured evidence.

        Only the chunks the answer is grounded in, not every chunk in context,
        so a caller acting on a reference (e.g. forgetting its data_id) acts on
        the source of the answer. Reads the chunks append_references stored for
        the answer just generated, so it must run after that answer; with no
        answer (only_context, an empty context, an acknowledged turn) it is [].
        """
        return chunk_context_evidence(
            self._cited_chunks, dataset_id=dataset_id, role="supports_assertion"
        )

    def merge_retrieved_objects(self, primary: Any, secondary: Any) -> Any:
        return merge_hybrid_results(
            primary,
            secondary,
            chunks_limit=self.chunks_top_k,
            entities_limit=self.entities_top_k,
            facts_limit=self.facts_top_k,
        )

    def extract_context_object_ids(self, retrieved_objects: Any) -> dict[str, list[str]] | None:
        return extract_hybrid_object_ids(retrieved_objects)

    @user_resolution_scope()
    async def get_completion(
        self, query: str | None = None, query_batch: list[str] | None = None
    ) -> list[Any]:
        validate_retriever_input(query, query_batch, self._use_session_cache())

        retrieved_objects = await self.get_retrieved_objects(query=query, query_batch=query_batch)
        context = await self.get_context_from_objects(
            query=query,
            query_batch=query_batch,
            retrieved_objects=retrieved_objects,
        )
        return await self.get_completion_from_context(
            query=query,
            query_batch=query_batch,
            retrieved_objects=retrieved_objects,
            context=context,
        )
