import asyncio
import math
import os
from typing import Any
from uuid import UUID

from cognee.base_config import get_base_config
from cognee.context_global_variables import set_session_user_context_variable
from cognee.exceptions import CogneeValidationError
from cognee.infrastructure.databases.exceptions import DatabaseNotCreatedError
from cognee.infrastructure.databases.vector.embeddings.config import EmbeddingConfig
from cognee.infrastructure.llm.config import LLMConfig
from cognee.modules.data.exceptions import DatasetNotFoundError
from cognee.modules.data.methods import get_authorized_existing_datasets
from cognee.modules.engine.models import Skill
from cognee.modules.engine.models.node_set import NodeSet
from cognee.modules.observability import (
    COGNEE_RESULT_COUNT,
    COGNEE_RESULT_SUMMARY,
    COGNEE_SEARCH_QUERY,
    COGNEE_SEARCH_TYPE,
    MEMORY_OPERATION,
    MEMORY_QUERY_TEXT,
    MEMORY_QUERY_TYPE,
    MEMORY_RESULT_COUNT,
    MEMORY_SYSTEM,
    increment_items_retrieved,
    increment_vector_searches,
    new_span,
    record_operation_duration,
    record_query_results,
)
from cognee.modules.operations import record_operation
from cognee.modules.search.dataset_routing import validate_max_routed_datasets
from cognee.modules.search.methods import search as search_function
from cognee.modules.search.methods.node_name_scope import node_name_scope
from cognee.modules.search.types import SearchResult, SearchType
from cognee.modules.search.types.SearchType import resolve_deprecated_search_type
from cognee.modules.users.exceptions.exceptions import UserNotFoundError
from cognee.modules.users.methods import get_default_user
from cognee.modules.users.models import User
from cognee.shared.logging_utils import get_logger
from cognee.shared.session_id import normalize_session_id

logger = get_logger()


def _resolve_search_timeout(timeout: float | None) -> float | None:
    """Resolve and validate the search timeout from the argument or environment."""
    raw = timeout if timeout is not None else os.getenv("COGNEE_SEARCH_TIMEOUT_SECONDS")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if isinstance(raw, bool):
        raise CogneeValidationError(
            message="timeout must be a positive number of seconds.",
            name="InvalidSearchTimeout",
        )
    try:
        resolved = float(raw)
    except (TypeError, ValueError) as error:
        raise CogneeValidationError(
            message="timeout must be a positive number of seconds.",
            name="InvalidSearchTimeout",
        ) from error
    if not math.isfinite(resolved) or resolved <= 0:
        raise CogneeValidationError(
            message="timeout must be a positive number of seconds.",
            name="InvalidSearchTimeout",
        )
    return resolved


async def search(
    query_text: str,
    query_type: SearchType = SearchType.HYBRID_COMPLETION,
    user: User | None = None,
    datasets: list[str] | str | None = None,
    dataset_ids: list[UUID] | UUID | None = None,
    system_prompt_path: str = "answer_simple_question.txt",
    system_prompt: str | None = None,
    top_k: int = 15,
    node_type: type | None = NodeSet,
    node_name: list[str] | None = None,
    node_name_filter_operator: str = "OR",
    # only_context / verbose inspect retriever-specific shapes. Pin query_type:
    # unspecified hybrid may defer to GRAPH_COMPLETION, and this return value
    # does not include the effective type.
    only_context: bool = False,
    session_id: str | None = None,
    wide_search_top_k: int | None = None,
    triplet_distance_penalty: float | None = None,
    feedback_influence: float = get_base_config().default_feedback_influence,
    verbose: bool = False,
    retriever_specific_config: dict | None = None,
    neighborhood_depth: int | None = None,
    neighborhood_seed_top_k: int | None = None,
    skills: list[str | Skill] | None = None,
    tools: list[str] | None = None,
    max_iter: int | None = None,
    include_references: bool = False,
    llm_config: LLMConfig | None = None,
    embedding_config: EmbeddingConfig | None = None,
    code_query: dict[str, Any] | None = None,
    max_routed_datasets: int | None = None,
    timeout: float | None = None,
) -> list[SearchResult]:
    """
    Query the memory built by ``cognee.add()`` and ``cognee.cognify()``, in any retrieval mode.

    One call picks a retrieval strategy (``query_type``) and runs it through the shared search
    flow, so every strategy gets the same handling: the target datasets are checked for the
    user's read permission, the query and answer are logged to search history, and the
    session's conversation history feeds LLM answers.

    With backend access control on (``ENABLE_BACKEND_ACCESS_CONTROL``, the default) each
    dataset has its own stores and the query runs in the target datasets concurrently. A
    query that names no dataset, with more than one readable, is then routed to the readable
    datasets most likely to hold the answer and widened to the rest when those retrieve
    nothing (never for ``CODE``). Name datasets to search exactly those.

    After ``cognee.serve()`` connects this process to a remote instance, the call is sent
    there: ``query_text``, ``query_type``, ``datasets``, ``dataset_ids``, ``system_prompt``,
    ``top_k``, ``node_type``, ``node_name``, ``only_context``, ``verbose``,
    ``include_references``, ``code_query``, ``skills``, ``tools``, ``max_iter``,
    ``max_routed_datasets`` and ``retriever_specific_config`` are forwarded; the
    remaining arguments are not, and the remote's JSON response is returned. A
    ``response_model`` in ``retriever_specific_config`` raises
    ``CogneeValidationError`` there: a model class cannot be sent, and the server
    refuses it. ``recall(response_model=...)`` returns structured output remotely.

    Search Prerequisites:
        - **Memory built**: data added with ``cognee.add()`` and processed with
          ``cognee.cognify()``. With no ``user`` passed and no database or default user,
          a ``CogneeValidationError`` (``SearchPreconditionError``) says so.
        - **Read permission** on the target datasets.
        - **An LLM** (``LLM_API_KEY``) for types where an LLM answers or selects
          (the completion types, TEMPORAL, BROAD, NATURAL_LANGUAGE, GRAPH_REPORT,
          FEELING_LUCKY).
          CHUNKS, CHUNKS_LEXICAL, SUMMARIES, CODE and CYPHER answer without one.
        - **The same graph and vector providers** that cognify wrote to.

    Search Types & Use Cases (``SearchType`` documents every member):

        **HYBRID_COMPLETION** (Default):
            Document passages plus entity neighbourhoods, then LLM completion, so one call
            answers both "what does the text say" and "how are these related".
            Defers to GRAPH_COMPLETION for a custom node_type, neighborhood_depth,
            feedback_influence > 0, or a missing chunk collection. node_name with
            node_type=None raises QueryValidationError, as on every type.

        **GRAPH_COMPLETION**:
            Natural language Q&A: triplet search over the knowledge graph, then LLM completion.
            Best for: relationship-heavy questions, analysis, typed graph scopes.
            Returns: LLM answers grounded in graph context.
            Variants (_COT, _CONTEXT_EXTENSION, _DECOMPOSITION, GRAPH_SUMMARY_COMPLETION)
            spend extra LLM calls during retrieval to reason iteratively, widen context,
            split the question or summarize the graph context.

        **RAG_COMPLETION**:
            Traditional RAG: vector search over document chunks, then LLM completion; no
            graph needed.
            Best for: direct document retrieval, specific fact-finding.
            Returns: LLM answers based on relevant text chunks.

        **CHUNKS**:
            Text chunks that match the query by vector similarity; no LLM.
            Best for: finding specific passages, citations, exact content.
            Returns: ranked text chunks with metadata.

        **CHUNKS_LEXICAL**:
            BM25 keyword ranking over chunks; no LLM.
            Best for: exact-term and phrase matching.
            Returns: ranked text chunks.

        **SUMMARIES**:
            Stored summaries that match the query; no LLM.
            Best for: quick overviews, document abstracts, topic summaries.
            Returns: the matching summaries.

        **TEMPORAL**:
            Retrieval reranked by the time window the question names, then LLM completion.
            Best for: questions about a period ("what happened in March 2024?").

        **BROAD**:
            Questions about a whole dataset rather than a passage.
            Best for: counts, totals and lists across the dataset.

        **AGENTIC_COMPLETION**:
            A multi-step LLM loop that can load ``skills`` and call ``tools``.
            Best for: multi-step tasks over exactly one dataset.

        **CODE**:
            Deterministic, LLM-free operations over the code graph built from ingested code,
            selected with ``code_query``.
            Best for: fact filtering, symbol exploration, dependency paths, traversal and
            reverse impact analysis.
            Returns: structured facts, nodes, edges, paths and traversal statistics.

        **CYPHER** / **NATURAL_LANGUAGE**:
            Raw Cypher from query_text, or Cypher an LLM writes from the question.
            Best for: advanced users, specific graph traversals, debugging.
            Returns: the query's rows.
            Disabled by default (``SearchTypeDisabledError``); set ALLOW_CYPHER_QUERY=true,
            since raw Cypher gives any reader arbitrary graph access.

        **FEELING_LUCKY**:
            An LLM picks the search type for the query (never CODE, and only types that can
            apply a given node_name filter).
            Best for: general-purpose queries, or when you're unsure which type fits.
            Returns: the results of the type it picked.

        Also: HYBRID_COMPLETION_DECOMPOSITION, CODING_RULES, SKILLS and GRAPH_REPORT.

    Args:
        query_text: The question or search string; for CYPHER, the Cypher query.
            Examples:
            - "What are the main themes in this research?"
            - "How do these concepts relate to each other?"
            - "What functions handle user authentication?"

        query_type: Retrieval strategy (default HYBRID_COMPLETION). The deprecated
            TRIPLET_COMPLETION runs as GRAPH_COMPLETION with a ``FutureWarning``.

        user: Whose permissions, history and sessions apply. ``None`` uses the default user.

        datasets: Dataset name(s) to search. Names resolve only among the datasets the user
            owns in the current tenant (use ``dataset_ids`` for shared ones); an unresolved
            name raises ``DatasetNotFoundError`` rather than silently narrowing the scope.
            ``None`` searches every readable dataset (routed as described above).

        dataset_ids: Dataset UUID(s) to search; takes precedence over ``datasets``. An id
            the user cannot read raises ``PermissionDeniedError``.

        system_prompt_path: Prompt template file for LLM-answered types
            (default "answer_simple_question.txt").

        system_prompt: Inline system prompt; overrides ``system_prompt_path``.

        top_k: Maximum retrieved objects per dataset (default 15). Higher values give more
            context at the cost of noise and prompt size.

        node_type: What the names in node_name are. NodeSet (the default) means node-set
                   tags; any other graph node type (TextDocument, Entity, ...) means the
                   named nodes of that type and their one-hop neighbours.

        node_name: Names to scope the search to, read according to node_type. Node-set
                   tags are honoured by CHUNKS, RAG_COMPLETION, HYBRID_COMPLETION, TEMPORAL,
                   CODING_RULES and the graph-completion family. A graph scope is honoured
                   by the graph-completion family (it ranks the projected nodes), by CHUNKS
                   and RAG_COMPLETION (they score the chunks in the projection: a document's
                   chunks, an entity's mentions) and by HYBRID_COMPLETION (defers to
                   GRAPH_COMPLETION). A search type that cannot apply the filter raises
                   QueryValidationError, node_name without a node_type raises too, and
                   FEELING_LUCKY picks only among the types that can apply it.

        node_name_filter_operator: How several node_name entries combine: "OR" (default,
            any name) or "AND" (all names). Case-insensitive; other values raise
            ``CogneeValidationError``.

        only_context: Return what the LLM would have received instead of its answer, to
            inspect or reuse the retrieved context in your own prompt. Retrieval-only types
            return their context as always. Pin query_type when parsing this shape:
            HYBRID_COMPLETION may defer to GRAPH_COMPLETION, and the result does not say
            which ran.

        session_id: Session whose conversation history is added to LLM answers and that
            receives the Q&A entry. ``None`` uses the default session. Searching the
            session cache itself is ``recall()``-only. An empty or blank value means
            the same as ``None``; surrounding spaces are removed.

        wide_search_top_k: Graph-completion tuning: how many initial vector hits per
            collection bound the projected graph (retriever default 100; not applied with a
            node_name scope). Any value with HYBRID_COMPLETION raises
            ``CogneeValidationError``; pin a graph-completion type to use it.

        triplet_distance_penalty: Graph-completion tuning: the default distance given in the
            graph projection to elements the vector search did not score (retriever
            default 6.5). Rejected on HYBRID_COMPLETION like ``wide_search_top_k``.

        feedback_influence: Weight of learned user feedback in graph ranking (default from
            DEFAULT_FEEDBACK_INFLUENCE, 0.0). Above 0, HYBRID_COMPLETION defers to
            GRAPH_COMPLETION.

        verbose: Return every result field per dataset (``text_result``, ``context_result``,
            ``objects_result``, ``user_prompt_result``, ``system_prompt_result``,
            ``evidence``) instead of the single ``search_result``.

        retriever_specific_config: Extra options for the chosen retriever, e.g.
            ``response_model`` for a structured completion, or the hybrid lane sizes
            (``chunks_top_k`` / ``entities_top_k`` / ``facts_top_k``).

        neighborhood_depth: Search the k-hop graph neighbourhood around the best-matching
            seed nodes instead of the whole projected graph (positive integer, else
            ``CogneeValidationError``). Makes HYBRID_COMPLETION defer to GRAPH_COMPLETION.

        neighborhood_seed_top_k: Maximum seed nodes the neighbourhood expansion starts from
            (positive integer; the retrievers default to 10).

        include_references: Attach structured ``EvidenceReference`` objects (edge evidence,
            source chunks) to completions that support them, so answers can cite where
            they came from; read them under ``evidence`` with ``verbose=True``.

        llm_config: Per-call LLM provider override, applied inside each dataset's context,
            to answer with a different model without changing global configuration.

        embedding_config: Per-call embedding provider override, applied the same way.

        code_query: Structured deterministic CODE operation and arguments. Supported
                    operations are query_facts, explore, traverse, find_path,
                    impact_analysis, insights (enola explainer findings with their
                    evidence facts, filterable by source/min_confidence), architecture
                    (module-level overview with symbol edges rolled up to modules),
                    delta (what the last ingestion changed, plus the snapshot receipt),
                    and the agent navigation operations: capabilities (what the graph
                    and server support), search (rank symbols, routes and flows by
                    name, docstring and path), neighbors (every edge of one node),
                    subgraph (the graph around up to 20 seeds, with truncation
                    reported), flows (enola's entry points: list, show, through), hubs
                    (the most connected nodes) and ask (seeds, flows, a one-hop
                    neighbourhood, file:line citations and coverage notes for a
                    natural-language question). Add ``"diagram": "mermaid"`` (or
                    ``"dot"``) to get the result rendered as diagram source under
                    ``result["diagram"]`` (search, ask, flows, hubs and capabilities
                    have no graph to draw); architecture includes a Mermaid diagram
                    unless ``"diagram": False``. Rejections raise
                    ``CodeSearchValidationError`` with a stable ``error_code`` and
                    ``error_param``.

        skills: Skill names or Skill objects to load into AGENTIC_COMPLETION.
        tools: Whitelist of tool names AGENTIC_COMPLETION may call. ``skills`` and ``tools``
            raise ``CogneeValidationError`` with any other query_type.
        max_iter: Iteration bound (positive integer) passed to the retriever: agentic
            tool-call rounds before a forced final answer, or GRAPH_COMPLETION_COT
            reasoning rounds.
        max_routed_datasets: How many datasets a search that names no dataset is routed
            to, for this call only (positive integer); ``None`` (the default) uses
            ``DATASET_ROUTING_TOP_K`` (default 3). Where routing does not run anyway
            (CODE, backend access control off, a single readable dataset) it has no effect.
        timeout: Maximum time in seconds to wait for the search to complete (positive
            number). When ``None`` (the default), falls back to the
            ``COGNEE_SEARCH_TIMEOUT_SECONDS`` environment variable if set, or waits
            without a timeout.

    Returns:
        list: With backend access control on (the default), one dict per searched dataset
        with ``dataset_id``, ``dataset_name``, ``dataset_tenant_id`` and
        ``search_result`` (or the ``verbose`` fields), plus ``error`` when that dataset
        could not be searched (e.g. empty graph, missing collection), so "nothing matched"
        stays distinguishable from "not searched". With it off, the search runs once and
        returns the bare result (a single list result is returned as that list itself), or
        the ``verbose`` dicts without dataset fields.

        ``search_result`` is the LLM answer for answering types (a string, or the
        ``response_model`` object), the retrieved items for retrieval-only types (chunks,
        summaries, rows), and for CODE the structured operation result.

    Raises:
        CogneeValidationError: Invalid argument combinations: ``code_query`` without CODE,
            ``skills``/``tools`` without AGENTIC_COMPLETION, AGENTIC_COMPLETION or SKILLS
            without exactly one explicit dataset, non-positive ``neighborhood_depth``,
            ``neighborhood_seed_top_k``, ``max_iter`` or ``max_routed_datasets``,
            ``max_routed_datasets`` together with ``datasets``/``dataset_ids``, an
            unknown filter operator,
            ``wide_search_top_k``/``triplet_distance_penalty`` on HYBRID_COMPLETION,
            missing prerequisites, or a ``session_id`` that is not a string.
        DatasetNotFoundError: A dataset name that does not resolve for this user.
        PermissionDeniedError: A requested dataset the user cannot read.
        NoDataError: No searched dataset has searchable memory.
        QueryValidationError: A ``node_name`` scope the chosen type cannot apply.
        TimeoutError: The search did not finish within ``timeout`` seconds.

    Performance & Optimization:
        - CHUNKS, CHUNKS_LEXICAL, SUMMARIES and CODE make no LLM call; answering types add
          one, and the graph-completion variants, decomposition types and FEELING_LUCKY add
          more.
        - **top_k**: Default 15, applied per dataset. HYBRID_COMPLETION gives it to each of
          its lanes (chunks, entities, related facts); size one lane on its own with the
          `chunks_top_k` / `entities_top_k` / `facts_top_k` keys in
          `retriever_specific_config`.
        - **datasets**: Naming the datasets to search skips routing and searches only them.
        - **max_routed_datasets**: Widens or narrows routing for one call without changing
          ``DATASET_ROUTING_TOP_K``.
    """
    # Before anything reads it: a blank session id is no session.
    session_id = normalize_session_id(session_id)
    query_type = resolve_deprecated_search_type(query_type)
    if neighborhood_depth is not None and (
        not isinstance(neighborhood_depth, int) or neighborhood_depth < 1
    ):
        raise CogneeValidationError(
            message="neighborhood_depth must be a positive integer.",
            name="InvalidNeighborhoodDepth",
        )
    if neighborhood_seed_top_k is not None and (
        not isinstance(neighborhood_seed_top_k, int) or neighborhood_seed_top_k < 1
    ):
        raise CogneeValidationError(
            message="neighborhood_seed_top_k must be a positive integer.",
            name="InvalidNeighborhoodSeedTopK",
        )
    if max_iter is not None and (not isinstance(max_iter, int) or max_iter < 1):
        raise CogneeValidationError(
            message="max_iter must be a positive integer.",
            name="InvalidMaxIter",
        )
    # Before the remote branch, so a call is refused the same way locally and under serve().
    validate_max_routed_datasets(max_routed_datasets, dataset_ids if dataset_ids else datasets)
    effective_timeout = _resolve_search_timeout(timeout)
    if code_query is not None and query_type is not SearchType.CODE:
        raise CogneeValidationError(
            message="code_query requires query_type=SearchType.CODE.",
            name="InvalidCodeSearchConfig",
        )
    agentic_overrides = {
        "skills": skills,
        "tools": tools,
        "max_iter": max_iter,
    }

    # Route to remote instance if connected via serve()
    from cognee.api.v1.serve.state import get_remote_client

    client = get_remote_client()
    if client is not None:
        # The wire carries the class name and cannot tell node_type=None from an
        # omitted one, so the local rule for names without a type applies here.
        node_name_scope(node_type, node_name)
        # A model class cannot be serialized into the request, and /api/v1/search
        # refuses response_model; recall() sends it as a JSON Schema instead.
        if "response_model" in (retriever_specific_config or {}):
            raise CogneeValidationError(
                message=(
                    "response_model in retriever_specific_config is not supported by search() "
                    "on a remote instance; use recall(response_model=...) for structured "
                    "output over serve()."
                ),
                name="RemoteSearchResponseModelUnsupported",
            )
        remote_coro = client.search(
            query_text,
            search_type=query_type,
            datasets=datasets,
            dataset_ids=dataset_ids,
            system_prompt=system_prompt,
            top_k=top_k,
            node_type=node_type,
            node_name=node_name,
            only_context=only_context,
            verbose=verbose,
            include_references=include_references,
            code_query=code_query,
            max_routed_datasets=max_routed_datasets,
            retriever_specific_config=retriever_specific_config,
            **{key: value for key, value in agentic_overrides.items() if value is not None},
        )
        if effective_timeout is not None:
            return await asyncio.wait_for(remote_coro, timeout=effective_timeout)
        return await remote_coro

    async with record_operation("search") as operation_context:
        with new_span("memory.retrieve") as span:
            span.set_attribute(MEMORY_SYSTEM, "cognee")
            span.set_attribute(MEMORY_OPERATION, "retrieve")
            span.set_attribute(MEMORY_QUERY_TEXT, query_text[:500])
            span.set_attribute(MEMORY_QUERY_TYPE, str(query_type.value))
            # legacy cognee attributes for backward compat
            span.set_attribute(COGNEE_SEARCH_QUERY, query_text[:500])
            span.set_attribute(COGNEE_SEARCH_TYPE, str(query_type.value))
            span.set_attribute("cognee.search.top_k", top_k)
            _search_start_ns = __import__("time").monotonic_ns()

            # We use lists from now on for datasets
            if isinstance(datasets, (UUID, str)):
                datasets = [datasets]

            if (
                skills is not None or tools is not None
            ) and query_type is not SearchType.AGENTIC_COMPLETION:
                raise CogneeValidationError(
                    message="skills/tools require query_type=SearchType.AGENTIC_COMPLETION.",
                    name="InvalidAgenticSearchConfig",
                )

            allowed_node_name_operators = {"AND", "OR"}
            normalized_node_name_filter_operator = (node_name_filter_operator or "").strip().upper()

            if normalized_node_name_filter_operator not in allowed_node_name_operators:
                raise CogneeValidationError(
                    f"Invalid node_name_filter_operator: {node_name_filter_operator!r}. Must be one of {sorted(allowed_node_name_operators)}."
                )

            if user is None:
                try:
                    user = await get_default_user()
                except (DatabaseNotCreatedError, UserNotFoundError) as error:
                    # Provide a clear, actionable message instead of surfacing low-level stacktraces
                    raise CogneeValidationError(
                        message=(
                            "Search prerequisites not met: no database/default user found. "
                            "Initialize Cognee before searching by:\n"
                            "• running `await cognee.add(...)` followed by `await cognee.cognify()`."
                        ),
                        name="SearchPreconditionError",
                    ) from error

            operation_context.set_user(user)
            operation_context.set_session_ids([session_id])

            await set_session_user_context_variable(user)

            # Transform string based datasets to UUID - String based datasets can only be found for
            # current user. Strict: a name that resolves to nothing fails the request instead of
            # being dropped from the scope, the same contract dataset_ids has always had.
            if datasets is not None and all(isinstance(dataset, str) for dataset in datasets):
                datasets = await get_authorized_existing_datasets(
                    datasets, "read", user, strict=True
                )
                datasets = [dataset.id for dataset in datasets]
                if not datasets:
                    raise DatasetNotFoundError(message="No datasets found.")

            target_dataset_ids = dataset_ids if dataset_ids else datasets
            if isinstance(target_dataset_ids, UUID):
                target_dataset_ids = [target_dataset_ids]
            if (
                target_dataset_ids
                and len(target_dataset_ids) == 1
                and isinstance(target_dataset_ids[0], UUID)
            ):
                operation_context.set_dataset(target_dataset_ids[0])

            if query_type in (SearchType.AGENTIC_COMPLETION, SearchType.SKILLS):
                active_dataset_refs = dataset_ids if dataset_ids else datasets
                if isinstance(active_dataset_refs, UUID):
                    active_dataset_refs = [active_dataset_refs]
                if not active_dataset_refs or len(active_dataset_refs) != 1:
                    if query_type is SearchType.AGENTIC_COMPLETION:
                        raise CogneeValidationError(
                            message="Agentic skill search requires exactly one explicit dataset.",
                            name="InvalidAgenticDatasetScope",
                        )
                    raise CogneeValidationError(
                        message="SKILLS search requires exactly one explicit dataset.",
                        name="InvalidSkillsDatasetScope",
                    )

            if any(v is not None for v in agentic_overrides.values()):
                retriever_specific_config = dict(retriever_specific_config or {})
                for key, value in agentic_overrides.items():
                    if value is not None:
                        retriever_specific_config[key] = value

            if code_query is not None:
                retriever_specific_config = dict(retriever_specific_config or {})
                retriever_specific_config.update(code_query)

            search_coro = search_function(
                query_text=query_text,
                query_type=query_type,
                dataset_ids=dataset_ids if dataset_ids else datasets,
                user=user,
                system_prompt_path=system_prompt_path,
                system_prompt=system_prompt,
                top_k=top_k,
                node_type=node_type,
                node_name=node_name,
                node_name_filter_operator=normalized_node_name_filter_operator,
                only_context=only_context,
                session_id=session_id,
                wide_search_top_k=wide_search_top_k,
                triplet_distance_penalty=triplet_distance_penalty,
                feedback_influence=feedback_influence,
                verbose=verbose,
                retriever_specific_config=retriever_specific_config,
                neighborhood_depth=neighborhood_depth,
                neighborhood_seed_top_k=neighborhood_seed_top_k,
                include_references=include_references,
                llm_config=llm_config,
                embedding_config=embedding_config,
                max_routed_datasets=max_routed_datasets,
            )
            if effective_timeout is not None:
                filtered_search_results = await asyncio.wait_for(
                    search_coro, timeout=effective_timeout
                )
            else:
                filtered_search_results = await search_coro

            n = len(filtered_search_results) if filtered_search_results else 0
            span.set_attribute(COGNEE_RESULT_COUNT, n)
            span.set_attribute(MEMORY_RESULT_COUNT, n)
            span.set_attribute(
                COGNEE_RESULT_SUMMARY,
                f"Found {n} result(s) via {query_type.value}",
            )
            _duration_ms = (__import__("time").monotonic_ns() - _search_start_ns) / 1_000_000
            _attrs = {
                "memory.system": "cognee",
                "memory.operation": "retrieve",
                "memory.query.type": str(query_type.value),
            }
            record_operation_duration(_duration_ms, _attrs)
            record_query_results(n, _attrs)
            increment_items_retrieved(n, _attrs)
            increment_vector_searches(_attrs)

            return filtered_search_results
