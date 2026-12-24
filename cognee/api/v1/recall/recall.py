import asyncio
import re
from contextlib import nullcontext
from uuid import UUID

from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from cognee.base_config import get_base_config
from cognee.context_global_variables import set_session_user_context_variable
from cognee.exceptions import CogneeValidationError
from cognee.infrastructure.databases.cache import SessionAgentTraceEntry, SessionQAEntry
from cognee.infrastructure.databases.exceptions import DatabaseNotCreatedError
from cognee.infrastructure.databases.vector.embeddings.config import EmbeddingConfig
from cognee.infrastructure.llm.config import LLMConfig
from cognee.memory.entries import normalize_scope
from cognee.modules.cognify.memory_status import MEMORY_EMPTY, MEMORY_STAGED, get_memory_status
from cognee.modules.data.exceptions import DatasetNotFoundError
from cognee.modules.data.methods import get_authorized_existing_datasets
from cognee.modules.engine.models.node_set import NodeSet
from cognee.modules.observability import (
    COGNEE_RECALL_ROUTE_RULE,
    COGNEE_RECALL_SCOPE,
    COGNEE_RECALL_SOURCE,
    COGNEE_RESULT_COUNT,
    COGNEE_SEARCH_QUERY,
    COGNEE_SEARCH_TYPE,
    COGNEE_SESSION_ENTRY_COUNT,
    COGNEE_SESSION_ID,
    new_span,
)
from cognee.modules.operations import get_current_operation, record_operation
from cognee.modules.operations.recall_outcome import (
    note_recall_entries,
    note_search_results,
    note_searched_datasets,
)
from cognee.modules.recall.methods.graph_warmup import (
    STATE_BUILD_FAILED,
    STATE_EMPTY,
    STATE_NEVER_BUILT,
    STATE_PARTIAL,
    WarmupProbe,
)
from cognee.modules.recall.types.RecallResponse import (
    RecallResponse,
    ResponseAgentTraceEntry,
    ResponseCodeEntry,
    ResponseGraphEntry,
    ResponseMarkerEntry,
    ResponseQAEntry,
    ResponseSessionContextEntry,
    ResponseSkillEntry,
    ResponseToolEntry,
)
from cognee.modules.recall.types.SearchResultItem import SearchResultItem, SearchResultKind
from cognee.modules.retrieval.broad_retriever import BroadLimitError, BroadNoTextError
from cognee.modules.retrieval.broad_store import BroadQueryError
from cognee.modules.retrieval.code_retriever import CodeSeedNotFoundError
from cognee.modules.retrieval.exceptions import SearchTypeNotSupported
from cognee.modules.retrieval.exceptions.exceptions import NoDataError
from cognee.modules.search.dataset_routing import validate_max_routed_datasets
from cognee.modules.search.exceptions import UnsupportedSearchTypeError
from cognee.modules.search.methods.node_name_scope import node_name_scope
from cognee.modules.search.methods.search import NoSearchableMemoryError
from cognee.modules.search.models.SearchResultPayload import SearchResultPayload
from cognee.modules.search.types import SearchResult, SearchType
from cognee.modules.search.types.SearchType import resolve_deprecated_search_type
from cognee.modules.session_lifecycle.usage_tracking import track_session_usage
from cognee.modules.users.exceptions.exceptions import UserNotFoundError
from cognee.modules.users.methods import get_default_user
from cognee.shared.logging_utils import get_logger
from cognee.shared.session_id import normalize_session_id
from cognee.shared.utils import telemetry_on_error

logger = get_logger("recall")

# Minimum word length to avoid matching noise words like "a", "I"
_MIN_WORD_LEN = 2

# Routed types whose empty result means the lane was unavailable — no lexical
# hits, no rules nodeset, no code symbol or code graph, no BROAD answer — and so
# is worth retrying as the default. Types the router cannot pick never reach this
# set: the retry only second-guesses a guess.
_RETRY_ON_EMPTY = frozenset(
    {SearchType.CHUNKS_LEXICAL, SearchType.CODING_RULES, SearchType.CODE, SearchType.BROAD}
)


def _code_hits(payloads: list[SearchResultPayload]) -> list[SearchResultPayload]:
    """The routed CODE payloads whose ``ask`` found at least one seed.

    Seed-miss markers (multi-dataset searches, including datasets without a code
    graph) and seedless results are misses.
    """
    return [
        p for p in payloads if isinstance(p.result_object, dict) and p.result_object.get("seeds")
    ]


def _broad_found_no_text(error: NoSearchableMemoryError) -> bool:
    """BROAD found no document text in any searched dataset, and a graph holds data.

    The search reports each dataset's BroadNoTextError inside the error; a
    populated graph may still answer another search type (code, custom
    DataPoints). When every graph is empty no search type can answer.
    """
    return not error.every_graph_is_empty and all(
        isinstance(dataset_error.retriever_error, BroadNoTextError)
        for dataset_error in error.dataset_errors
    )


def _ambiguous_code_entry(
    marker: dict,
    *,
    dataset_id: str | None = None,
    dataset_name: str | None = None,
) -> ResponseCodeEntry:
    """The code entry for a name the graph has in several places (SDK-1894).

    ``marker`` is ``CodeSeedNotFoundError.marker()`` of an ambiguous explore
    name: ``code`` ``"ambiguous"``, ``operation``, ``seed``, ``candidates``
    (``id``, ``name``, ``kind``, ``file``, ``repo``) and
    ``candidates_total``. The entry carries it as ``raw``, so a caller can tell
    an ambiguous name from one the graph does not have and ask again by a
    candidate's ``id``. Its ``text`` lists the same candidates, for callers
    that read only ``text`` (the MCP tools); ``raw["error"]`` keeps the error
    message.
    """
    return ResponseCodeEntry(
        kind=SearchResultKind.CODE,
        search_type=SearchType.CODE,
        text=_ambiguous_code_text(marker),
        dataset_id=dataset_id,
        dataset_name=dataset_name,
        raw=dict(marker),
        source="code",
    )


def _ambiguous_code_text(marker: dict) -> str:
    """The candidates of an ambiguous code name as text, in ``raw``'s order.

    Example::

        CODE explore name 'remember' matches 12 nodes; showing 10, most referenced
        first. Set "all_candidates": true to list every one.
        Call explore again with {"id": <id>}:
        1. pkg/api.remember (symbol, pkg/api.py, repo=r, id=n1)
    """
    candidates = marker.get("candidates") or []
    total = marker.get("candidates_total", len(candidates))
    lines = [
        (
            f"CODE {marker.get('operation') or 'explore'} name {marker.get('seed')!r} "
            f"matches {total} nodes; showing {len(candidates)}, most referenced first."
        )
    ]
    if len(candidates) < total:
        lines.append('Set "all_candidates": true to list every one.')
    lines.append('Call explore again with {"id": <id>}:')
    for position, candidate in enumerate(candidates, start=1):
        details = ", ".join(
            str(value)
            for value in (
                candidate.get("kind"),
                candidate.get("file"),
                f"repo={candidate['repo']}" if candidate.get("repo") else None,
                f"id={candidate.get('id')}",
            )
            if value
        )
        lines.append(f"{position}. {candidate.get('name')} ({details})")
    return "\n".join(lines)


def _is_ambiguous_code_entry(entry: RecallResponse) -> bool:
    """An ambiguous code name's entry: a request to pick a node, not data."""
    raw = getattr(entry, "raw", None)
    return (
        isinstance(entry, ResponseCodeEntry)
        and isinstance(raw, dict)
        and bool(raw.get("seed_not_found"))
        and raw.get("code") == "ambiguous"
    )


# The searches that answer from chunks alone, before the graph exists (SDK-397).
_CHUNK_LEVEL_TYPES = frozenset(
    {
        SearchType.CHUNKS,
        SearchType.CHUNKS_LEXICAL,
        SearchType.RAG_COMPLETION,
        SearchType.HYBRID_COMPLETION,
    }
)


def _warmup_marker(probe, recall_config) -> ResponseMarkerEntry:
    """The ``source="system"`` item recall returns instead of searching a memory with no graph.

    ``build_failed`` names the failure of the last build; ``memory_empty`` says
    nothing was added (no dataset, or no pipeline ever ran); otherwise the memory
    is still warming up.
    """
    if probe.state == STATE_BUILD_FAILED:
        failure_desc = probe.error_class or "unknown error"
        if probe.error_message:
            failure_desc = f"{failure_desc}: {probe.error_message}"
        status = "build_failed"
        text = (
            "Memory build failed: the last ingestion for the requested "
            f"datasets ended in an error ({failure_desc}). Fix the cause "
            "and re-run remember() or cognify()."
        )
    elif probe.state == STATE_EMPTY:
        status = f"memory_{MEMORY_EMPTY}"
        text = (
            "No searchable memory: nothing has been added for the requested "
            "datasets; add data and run cognify before searching."
        )
    else:
        status = "memory_warming_up"
        text = (
            "Memory is still warming up: no knowledge graph data "
            "exists yet for the requested datasets."
        )
    return ResponseMarkerEntry(
        source="system",
        status=status,
        text=text,
        datapoint_count=probe.datapoint_count,
        threshold=recall_config.recall_warmup_threshold,
        error_class=probe.error_class,
        error_message=probe.error_message,
    )


def _empty_graph_status(error: NoSearchableMemoryError) -> str:
    """The ``memory_<state>`` status for searched graphs that are all empty.

    ``memory_staged`` when any searched dataset holds data items that were never
    built (run cognify), else ``memory_empty`` (nothing was added, or there is no
    dataset): the states ``GET /api/v1/datasets/status/memory`` reports, so a client
    that waits on ``memory_warming_up`` never waits on data that nothing is building.
    """
    staged = any(dataset_error.data_item_count for dataset_error in error.dataset_errors)
    return f"memory_{MEMORY_STAGED if staged else MEMORY_EMPTY}"


async def _empty_graph_marker(error: NoSearchableMemoryError, recall_config) -> ResponseMarkerEntry:
    """The marker for searched graphs that are all empty, as the search observed them.

    A build that is running reads ``memory_warming_up`` whatever the data item
    count says: the readiness check calls a dataset warm once any earlier run
    completed (a ``forget(memory_only=True)`` leaves those rows), so it cannot see
    the rebuild. The memory status cannot name the empty graph itself (it reads
    ``ready`` after that forget with nothing running), so without a running
    build the count decides: ``memory_staged`` or ``memory_empty``.
    """
    dataset_ids = [dataset_error.dataset.id for dataset_error in error.dataset_errors]
    marker = _warmup_marker(WarmupProbe(STATE_NEVER_BUILT, 0), recall_config)
    if any(status.is_active for status in (await get_memory_status(dataset_ids)).values()):
        return marker
    return marker.model_copy(update={"status": _empty_graph_status(error), "text": error.message})


def _partial_memory_marker(probe, recall_config) -> ResponseMarkerEntry:
    """The ``source="system"`` item recall appends while only the chunks are searchable.

    ``status`` is ``memory_<state>`` in the vocabulary of
    ``cognee.modules.cognify.memory_status`` (``memory_extracting``,
    ``memory_indexed``, ``memory_extraction_failed``, ...); ``text`` says the
    answer came from chunk search and what improves next.
    """
    detail = probe.message or "Memory is still being built."
    return ResponseMarkerEntry(
        source="system",
        status=f"memory_{probe.memory_state or 'partial'}",
        text=f"These results come from chunk-level search; the graph is not built yet. {detail}",
        datapoint_count=probe.datapoint_count,
        threshold=recall_config.recall_warmup_threshold,
        error_class=probe.error_class,
        error_message=probe.error_message,
    )


def _graph_lane_without_memory(
    marker: ResponseMarkerEntry,
    *,
    sources: list[str],
    only_context: bool,
    held_markers: list[ResponseMarkerEntry],
) -> list[RecallResponse]:
    """What the graph lane returns when the memory has nothing it can read.

    A graph-only recall gets ``marker``. A multi-source recall gets nothing from
    this lane, so the other lanes, and the tools "on_empty" fallback that fires
    only on an empty merge, behave as if it found no results; the marker waits
    in ``held_markers`` and is appended after the lanes are merged. An
    ``only_context`` caller gets no marker at all: agent plugins inject the text
    of every item they receive into the prompt as memory.
    """
    if only_context:
        return []
    if sources != ["graph"]:
        held_markers.append(marker)
        return []
    return [marker]


class RecallKwargs(TypedDict, total=False):
    """Backward-compatible export for callers that import RecallKwargs."""

    system_prompt: str
    system_prompt_path: str
    node_name: list[str]
    node_name_filter_operator: str
    only_context: bool
    session_id: str
    wide_search_top_k: int
    triplet_distance_penalty: float
    feedback_influence: float
    verbose: bool
    retriever_specific_config: dict
    response_model: type
    user: object


def _tokenize(text: str) -> set[str]:
    """Split text into lowercase word tokens using word boundaries."""
    return {w for w in re.findall(r"\b\w+\b", text.lower()) if len(w) >= _MIN_WORD_LEN}


async def _resolve_user_id(user: str | None) -> str | None:
    """Return the user id as a string, resolving default if needed."""
    if user is None:
        user = await get_default_user()
    current_operation = get_current_operation()
    if current_operation is not None:
        current_operation.set_user(user)
    return str(user.id) if hasattr(user, "id") else None


async def _resolve_session_cache_user_id(session_id: str, caller_user_id: str | None) -> str | None:
    """Resolve the user_id to use when querying the session cache.

    Session-cache entries are keyed by the session's OWNER, not by the
    authenticated caller. A caller may legitimately query someone
    else's session via a dataset read grant — in that case we need to
    return the owner's id so ``SessionManager.get_session`` finds the
    entries.

    Two complications the resolver handles:

    * The same ``session_id`` can exist under multiple owners (the PK
      is ``(session_id, user_id)``, not ``session_id`` alone). The
      caller might own an empty row AND simultaneously have read
      permission on a non-owned row that has all the cache content.
      We pick the candidate most likely to have real entries — the
      one with ``dataset_id`` populated wins over an empty row.

    * Falls back to ``caller_user_id`` when nothing is in
      ``session_records`` yet so behaviour matches the pre-visibility
      state.
    """
    if not session_id:
        return caller_user_id
    try:
        from uuid import UUID

        from sqlalchemy import select

        from cognee.infrastructure.databases.relational import get_relational_engine
        from cognee.modules.session_lifecycle.models import SessionRecord
        from cognee.modules.users.permissions.methods import get_permitted_dataset_ids

        caller_uuid = UUID(caller_user_id) if caller_user_id else None
        if caller_uuid is None:
            return caller_user_id

        permitted_ids = await get_permitted_dataset_ids(caller_uuid)

        # Fetch ALL candidate rows the caller can see for this
        # session_id. Owner match OR permitted-dataset match.
        engine = get_relational_engine()
        async with engine.get_async_session() as session:
            stmt = select(SessionRecord).where(SessionRecord.session_id == session_id)
            rows = list((await session.execute(stmt)).scalars().all())

        if not rows:
            return caller_user_id

        visible: list[SessionRecord] = []
        for r in rows:
            if r.user_id == caller_uuid or permitted_ids and r.dataset_id in permitted_ids:
                visible.append(r)

        if not visible:
            return caller_user_id

        # Prefer a row with dataset_id populated — those came through
        # the proper write path and have cache content. Within that,
        # prefer rows the caller does NOT own (the active writer of
        # the session, e.g. an agent).
        with_dataset = [r for r in visible if r.dataset_id is not None]
        pool = with_dataset or visible
        non_owner = [r for r in pool if r.user_id != caller_uuid]
        chosen = (non_owner or pool)[0]
        owner = getattr(chosen, "user_id", None)
        return str(owner) if owner is not None else caller_user_id
    except Exception:
        logger.debug("Ignoring exception in _resolve_session_cache_user_id", exc_info=True)
    return caller_user_id


async def _search_session(
    query_text: str,
    session_id: str,
    top_k: int = 15,
    user: str | None = None,
    _parent_span=None,
) -> list[ResponseQAEntry]:
    """Search session-cache QA entries by keyword matching.

    Tokenizes the query and each QA entry (question + context + answer),
    ranks by token overlap, returns the top_k tagged with
    ``source="session"``.
    """
    from cognee.infrastructure.session.get_session_manager import get_session_manager

    caller_user_id = await _resolve_user_id(user)
    if not caller_user_id:
        return []
    # Cache is keyed by session owner — resolve cross-user grants.
    cache_user_id = await _resolve_session_cache_user_id(session_id, caller_user_id)
    if not cache_user_id:
        return []

    sm = get_session_manager()
    if not sm.is_available:
        return []

    entries = await sm.get_session(
        user_id=cache_user_id,
        session_id=session_id,
        formatted=False,
    )

    if not isinstance(entries, list) or not entries:
        return []

    query_words = _tokenize(query_text)
    if not query_words:
        return []

    scored: list[tuple[int, SessionQAEntry]] = []
    for entry in entries:
        entry_text = f"{entry.question} {entry.context} {entry.answer}"
        entry_words = _tokenize(entry_text)

        hits = len(query_words & entry_words)
        if hits > 0:
            scored.append((hits, entry))

    scored.sort(key=lambda x: x[0], reverse=True)

    results: list[ResponseQAEntry] = []
    for _, entry in scored[:top_k]:
        results.append(ResponseQAEntry(**entry.model_dump(), source="session"))

    return results


async def _search_trace(
    query_text: str,
    session_id: str,
    top_k: int = 15,
    user: str | None = None,
) -> list[ResponseAgentTraceEntry]:
    """Search session-cache agent trace steps by keyword matching.

    Tokenizes over origin_function, serialized method_params,
    method_return_value, memory_query, memory_context, and
    session_feedback. Returns top_k tagged with ``source="trace"``.
    """
    import json

    from cognee.infrastructure.session.get_session_manager import get_session_manager

    caller_user_id = await _resolve_user_id(user)
    if not caller_user_id:
        return []
    cache_user_id = await _resolve_session_cache_user_id(session_id, caller_user_id)
    if not cache_user_id:
        return []

    sm = get_session_manager()
    if not sm.is_available:
        return []

    entries = await sm.get_agent_trace_session(user_id=cache_user_id, session_id=session_id)

    if not entries:
        return []

    query_words = _tokenize(query_text)
    if not query_words:
        return []

    scored: list[tuple[int, SessionAgentTraceEntry]] = []
    for entry in entries:
        parts = [
            entry.origin_function,
            entry.status,
            entry.memory_query,
            entry.memory_context,
            entry.session_feedback,
            entry.error_message,
        ]
        mp = entry.method_params
        try:
            parts.append(json.dumps(mp, ensure_ascii=False))
        except Exception:
            logger.debug("Ignoring exception in _search_trace", exc_info=True)
            parts.append(str(mp))
        mrv = entry.method_return_value
        try:
            parts.append(json.dumps(mrv, ensure_ascii=False))
        except Exception:
            logger.debug("Ignoring exception in _search_trace", exc_info=True)
            parts.append(str(mrv))

        entry_words = _tokenize(" ".join(parts))
        hits = len(query_words & entry_words)
        if hits > 0:
            scored.append((hits, entry))

    scored.sort(key=lambda x: x[0], reverse=True)

    results: list[ResponseAgentTraceEntry] = []
    for _, entry in scored[:top_k]:
        results.append(ResponseAgentTraceEntry(**entry.model_dump(), source="trace"))

    return results


async def _fetch_session_context(
    query_text: str,
    session_id: str,
    context_profile: str,
    user: str | None = None,
    record_context_usage: bool = False,
) -> list[ResponseSessionContextEntry]:
    """Render active session-context lessons for one profile as a one-item list.

    Read-only by default. ``record_context_usage`` opts into stamping returned guidance,
    and only in the caller's own session: a read grant on someone else's session never
    writes to it. Published structured summaries are included without raw transcript
    fallback.
    """
    from cognee.infrastructure.session.get_session_manager import get_session_manager
    from cognee.infrastructure.session.session_context_builder import build_active_context_block

    caller_user_id = await _resolve_user_id(user)
    if not caller_user_id:
        return []
    cache_user_id = await _resolve_session_cache_user_id(session_id, caller_user_id)
    if not cache_user_id:
        return []

    sm = get_session_manager()
    if not sm.is_available:
        return []

    block, _served = await build_active_context_block(
        session_manager=sm,
        user_id=cache_user_id,
        session_id=session_id,
        query=query_text,
        context_profile=context_profile,
        stamp_served=record_context_usage and cache_user_id == caller_user_id,
    )
    from cognee.modules.session_distillation.summary import latest_session_summary

    summary = await latest_session_summary(sm, cache_user_id, session_id)
    if not block and not summary:
        return []

    return [
        ResponseSessionContextEntry(
            content=block,
            context_profile=context_profile,
            source="session_context",
            session_summary=summary,
        )
    ]


def _scope_should_forward_resolved(scope: str | list[str] | None) -> bool:
    if isinstance(scope, str):
        return scope in {"all", "graph_context"}
    return bool(scope and {"all", "graph_context"}.intersection(scope))


async def _session_usage_scope(session_id: str | None, user):
    """Bind an explicit session as the usage target for the whole recall.

    Covers retrieval-stage LLM and embedding calls, not just the answer the
    session turn already records. Without a session_id, or before cognee has a
    default user, usage stays where it was attributed before.
    """
    if not session_id:
        return nullcontext()
    if user is None:
        try:
            user = await get_default_user()
        except (DatabaseNotCreatedError, UserNotFoundError):
            return nullcontext()
    return track_session_usage(session_id, user.id)


@telemetry_on_error("cognee.recall ERRORED")
async def recall(
    query_text: str,
    query_type: SearchType | None = None,
    *,
    datasets: list[str] | None = None,
    dataset_ids: list[UUID] | None = None,
    top_k: int = 15,
    auto_route: bool = True,
    scope: str | list[str] | None = None,
    system_prompt: str | None = None,
    system_prompt_path: str = "answer_simple_question.txt",
    node_type: type | None = NodeSet,
    node_name: list[str] | None = None,
    node_name_filter_operator: str = "OR",
    # only_context / verbose inspect retriever-specific shapes. Pin query_type:
    # unspecified hybrid may defer to GRAPH_COMPLETION, and search history
    # still records the type recall chose, not the deferred one.
    only_context: bool = False,
    session_id: str | None = None,
    context_profile: str = "qa",
    record_context_usage: bool = False,
    wide_search_top_k: int | None = None,
    triplet_distance_penalty: float | None = None,
    feedback_influence: float = get_base_config().default_feedback_influence,
    verbose: bool = False,
    retriever_specific_config: dict | None = None,
    response_model: type | None = None,
    neighborhood_depth: int | None = None,
    neighborhood_seed_top_k: int | None = None,
    include_references: bool = False,
    tool_connections: list[str] | None = None,
    tools_trigger: str = "always",
    code_query: dict | None = None,
    user: object | None = None,
    llm_config: LLMConfig | None = None,
    embedding_config: EmbeddingConfig | None = None,
    max_routed_datasets: int | None = None,
) -> list[RecallResponse]:
    """Search Cognee's memory, the memory API's default read path.

    Without ``session_id``, recall searches the permanent knowledge graph built by
    ``remember()``/``cognify()``. When ``session_id`` is provided without ``query_type``,
    it first searches the session's Q&A entries by keyword matching. Without
    ``datasets``/``dataset_ids`` a session hit is the answer and the graph is searched
    only when no entry matches; with them, both contribute. ``scope`` picks the sources
    explicitly, including the opt-in external SQL databases (``"tools"``) and code
    graph (``"code"``).

    Each result includes a ``source`` field (``"graph"``, ``"session"``, ...) so callers
    can tell where it came from.

    When ``query_type`` is omitted and ``auto_route`` is True (default), a rule-based
    classifier (no LLM call) picks the search type, limited to what the deployment can
    run: without an LLM it picks only types that work without one, and completion types
    return context only. Set ``auto_route=False`` to use HYBRID_COMPLETION, or pass
    ``query_type`` explicitly; a pinned type is never rerouted or retried. A routed type
    that the backend rejects or whose lane cannot answer (no code symbol, a BROAD query
    error or limit), or a routed lexical, coding-rules, code or BROAD search that
    returns nothing, is retried once as HYBRID_COMPLETION.

    The graph lane runs through the same ``authorized_search()`` as ``search()``, so
    dataset read permissions, per-dataset database routing and retriever selection are
    handled there, and each answered graph query is written to search history.

    Memory that is not fully built is reported instead of answered from. If a dataset's
    graph is still cold or its last build failed, a graph-only recall returns one
    ``source="system"`` marker that names the state (``memory_empty`` when nothing was
    added); when the search rather than the readiness check finds every searched graph
    empty (``memory_staged`` or ``memory_empty``), the marker's text is the search's reason
    for each dataset. A multi-source recall gets that marker appended after its other
    results. If chunks are indexed but the
    graph is not yet built, a marker saying so is appended to the graph results, and an
    unpinned recall that picked a graph-based type answers from the chunks with
    RAG_COMPLETION. ``RECALL_WARMUP_*`` settings control this. ``only_context=True``
    skips the readiness check and never gets a marker: an empty graph contributes
    nothing, and ``cognee.datasets.get_memory_status(dataset_ids)`` says why.

    When ``"graph"`` is among the sources and one dataset is targeted, a
    procedural-looking query also starts a metadata-only SKILLS lookup alongside the
    other lanes. It adds ``source="skills"`` entries and never fails the recall. It is
    skipped with ``only_context`` or a pinned SKILLS/AGENTIC_COMPLETION type, and
    ``SKILL_GATE_ENABLED=false`` turns it off.

    When ``cognee.serve()`` has connected a remote Cognee server, the call goes to that
    server and returns its results. Only the query, ``query_type``, dataset, ``top_k``,
    ``scope``, ``system_prompt``, node filter, session, ``only_context``, ``verbose``,
    ``include_references``, ``response_model``, ``retriever_specific_config``,
    ``max_routed_datasets`` and tool/code arguments are sent;
    ``llm_config``, ``embedding_config``, ``auto_route``, ``user``,
    ``system_prompt_path``, ``node_name_filter_operator`` and the graph tuning arguments
    are dropped, and the server applies its own settings.

    Args:
        query_text: Natural-language query.
        query_type: Search strategy. When provided, the router is bypassed.
        datasets: Dataset names to search within. Names resolve only among the
            datasets the current user owns in the current tenant; pass
            ``dataset_ids`` for datasets shared with you. When the graph or code
            lane runs, a name that resolves to nothing raises
            ``DatasetNotFoundError``.
        dataset_ids: Dataset UUIDs to search within. Takes precedence over datasets.
        top_k: Maximum results per session or trace lane, and the ``top_k`` passed
            to the graph and code searches (default *15*).
        auto_route: If True and query_type is None, classify the query
            automatically. If False, use HYBRID_COMPLETION.
        scope: Which sources to read, as one name or a list. ``"auto"`` (the default,
            also ``None``) reads only the graph unless ``session_id`` is given and
            ``query_type`` is not. In that case it reads session QA entries, then the
            graph. Without ``datasets`` or ``dataset_ids``, a session hit skips the
            graph; with them, both contribute. Explicit values are ``"graph"``,
            ``"session"`` (keyword-ranked QA entries of the session),
            ``"trace"`` (keyword-ranked agent trace steps), ``"session_context"``
            (distilled session guidance plus the latest session summary),
            ``"session_first"`` (session first; a session hit ends the recall there,
            skipping the graph and any source listed after it),
            ``"all"`` (graph, session, trace and session_context), ``"tools"`` and
            ``"code"``. ``"tools"`` and ``"code"`` are never implied by ``"auto"`` or
            ``"all"``. Unknown names raise ``UnknownRecallScopeError``, a ``ValueError``.
        session_id: Session whose short-term memory the session lanes read. You can
            read another user's session when you have read access to its dataset.
            When set, model and embedding usage for the whole recall is attributed
            to this session. An empty or blank value means no session, the same as
            ``None``; surrounding spaces are removed.
        node_type: What the names in ``node_name`` are, as in ``search()``:
            ``NodeSet`` (the default) means node-set tags; any other graph node
            type (``SchemaColumn``, ``TextDocument``, ``Entity``, ...) means the
            named nodes of that type and their one-hop neighbours. The router
            then picks only a type that applies a graph scope (``TEMPORAL`` and
            ``CODING_RULES`` apply node sets only); a pinned type that cannot
            raises ``QueryValidationError``. ``None`` with names raises too.
        node_name: Names to scope the graph search to, read according to
            ``node_type``. Session sources are not scoped by it.
        response_model: Pydantic model class for structured completion output.
            Forwarded to the retriever, which validates the LLM answer against
            it; each result then carries the validated payload as a dict in its
            ``structured`` field. Shorthand for
            ``retriever_specific_config={"response_model": ...}`` — pass it in
            one place only. Supported by the completion-style search types
            (GRAPH_COMPLETION and variants, RAG/TRIPLET/HYBRID/TEMPORAL/
            AGENTIC completion). With a remote Cognee server the model's JSON
            Schema is sent (``model_json_schema()``); the server validates
            structure only — Python-side validators do not travel.
        context_profile: Which session-context lessons ``"session_context"`` renders:
            ``"qa"`` (default) for question answering, or ``"agent"`` for tool-loop
            agents.
        record_context_usage: Stamp ``last_served_at`` on the returned session
            guidance, which later context ranking reads as recency. Off by default, so
            recall is read-only. It writes only to the caller's own session; a read
            grant on another user's session never writes to it.
        include_references: Attach structured evidence references (edge evidence,
            source chunks) to graph completions that support them.
        llm_config, embedding_config: Per-call provider overrides for the graph
            lane; ``llm_config`` also decides which search types the router can use.
            Local only: not sent under ``serve()``.
        tool_connections: Names of authorized external database connections
            for the ``"tools"`` scope. ``None`` uses every connection visible
            to the user. Only consulted when ``scope`` includes ``"tools"``
            (which is never implied by ``"auto"`` or ``"all"``) and
            ``TOOL_CALLS_ENABLED=true``.
        tools_trigger: When to run the ``"tools"`` scope: ``"always"``
            (default) or ``"on_empty"`` — go back to the original data source
            only when every other requested source returned nothing, i.e. when
            cognee lacks the context to answer. An ambiguous code name's entry
            counts as nothing.
        code_query: Structured operation and arguments for the ``"code"``
            scope (same dict format and operations as ``search(code_query=...)``,
            e.g. ``{"operation": "impact_analysis", "targets": ["UserService"]}`` or
            ``{"operation": "ask", "question": "where are tokens validated?"}``).
            ``None`` runs the default ``explore`` operation with the query
            text as seed. Only valid when ``scope`` includes ``"code"``
            (which is never implied by ``"auto"`` or ``"all"``); results are
            tagged ``source="code"``. A name the code graph does not have, a
            dataset without a code graph, or flows on a graph without them
            contribute nothing rather than failing the recall. An ``explore``
            name (also the default without ``code_query``) that matches
            several nodes returns one ``source="code"`` entry whose ``text``
            lists the candidates and whose ``raw`` has ``code="ambiguous"``, ``operation``, ``seed`` (the ambiguous
            name), ``candidates`` (``id``, ``name``, ``kind``, ``file``,
            ``repo``; the 10 most referenced, every one with
            ``"all_candidates": True`` in ``code_query``) and
            ``candidates_total``; ask again with
            ``{"operation": "explore", "id": <candidate id>}``. Other
            operations contribute nothing for an ambiguous name.
        max_routed_datasets: How many datasets the graph lane of a recall that names no
            dataset is routed to, for this call only (positive integer); ``None`` (the
            default) uses ``DATASET_ROUTING_TOP_K`` (default 3). Where routing does not run
            anyway (backend access control off, a single readable dataset, no graph lane)
            it has no effect.

    Returns:
        One merged list, lane by lane in the resolved source order (``"session_first"``
        puts session and graph first; ``"tools"`` with ``tools_trigger="on_empty"`` runs
        last), with ``"skills"`` entries last, each entry tagged with ``source``:
        ``"graph"``, ``"session"``, ``"trace"``, ``"session_context"``,
        ``"tools"``, ``"code"``, ``"skills"``, or ``"system"`` for memory-state
        markers. Lanes with nothing to contribute add nothing.

    Raises:
        UnknownRecallScopeError: A name in ``scope`` is not a known source. Also a
            ``ValueError``, so existing ``except ValueError`` code keeps working.
        CogneeValidationError: Cognee has no database or default user yet when the
            graph or code lane runs; the two
            ``response_model`` values conflict; ``tools_trigger`` is invalid;
            ``code_query`` was given without the ``"code"`` scope; the ``"tools"`` lane
            runs while tool calls are disabled; ``session_id`` is not a string; or
            ``max_routed_datasets`` is not a positive integer or comes with
            ``datasets``/``dataset_ids``.
        DatasetNotFoundError: When the graph or code lane runs, a name in
            ``datasets`` did not resolve to a dataset the user owns.
        PermissionDeniedError: When the graph or code lane runs, the user cannot
            read one of the ``dataset_ids``.
        NoDataError: The graph lane found nothing to search and not every searched
            graph was empty (a populated graph missing a collection), or
            ``RECALL_WARMUP_SHORTCIRCUIT`` is off.
        ValidationError: When the graph lane runs, a ``RECALL_WARMUP_*`` value does
            not parse.
    """
    # Before any lane or the remote branch: a blank session id is no session.
    session_id = normalize_session_id(session_id)
    # 3: the warning skips this frame and @telemetry_on_error's wrapper.
    query_type = resolve_deprecated_search_type(query_type, stacklevel=3)
    # Before the remote branch, so a call is refused the same way locally and under
    # serve(). The scope is the one the graph lane resolves below.
    validate_max_routed_datasets(max_routed_datasets, dataset_ids or datasets)
    from cognee import __version__ as cognee_version
    from cognee.shared.utils import send_telemetry

    # Fold the first-class response_model param into retriever_specific_config,
    # the channel the retriever registry already reads. Doing this up front means
    # every downstream path (graph search, scope routing) sees one merged config.
    if response_model is not None:
        configured_model = (retriever_specific_config or {}).get("response_model")
        if configured_model is not None and configured_model is not response_model:
            raise CogneeValidationError(
                message="response_model was passed both directly and in "
                "retriever_specific_config with different values; pass it once."
            )
        retriever_specific_config = {
            **(retriever_specific_config or {}),
            "response_model": response_model,
        }

    # Pass the User through rather than pre-resolving its id: send_telemetry
    # reads both id and tenant_id off it.
    telemetry_user = user or "sdk"

    # Resolve scope → concrete source list. "auto" (the default) picks
    # sources based on what the caller supplied:
    #
    # * session_id alone (no datasets, no query_type):
    #     session → graph, short-circuit on session hit (legacy behaviour).
    # * session_id + datasets and/or query_type:
    #     session AND graph, both contribute (legacy "auto" scope).
    # * no session_id:
    #     graph only.
    #
    # Explicit ``scope`` values bypass this entirely, and each branch above has
    # one: "session_first" for the short-circuit, ["session", "graph"] for both
    # contributing, "graph" for graph only. query_type need not be how you ask.
    resolved_scope = normalize_scope(scope)
    if resolved_scope == ["auto"]:
        has_dataset_scope = bool(dataset_ids) or bool(datasets)
        if session_id and not has_dataset_scope and query_type is None:
            sources = ["session", "graph"]
            auto_fallthrough = True  # session hit short-circuits graph
        elif session_id and query_type is None:
            sources = ["session", "graph"]
            auto_fallthrough = False  # both contribute
        else:
            sources = ["graph"]
            auto_fallthrough = False
    else:
        # The short-circuit as an explicit request. Without it, omitting
        # query_type is the only way to ask for that behaviour.
        auto_fallthrough = "session_first" in resolved_scope
        if auto_fallthrough:
            resolved_scope = ["session", "graph"] + [
                s for s in resolved_scope if s not in ("session_first", "session", "graph")
            ]
        sources = resolved_scope

    if tools_trigger not in ("always", "on_empty"):
        raise CogneeValidationError(
            message=f"Invalid tools_trigger '{tools_trigger}'. Valid values: 'always', 'on_empty'.",
            name="InvalidToolsTriggerError",
        )
    if code_query is not None and "code" not in sources:
        raise CogneeValidationError(
            message=(
                "code_query requires the 'code' scope — pass scope=['code'] or "
                "scope=['graph', 'code'] ('code' is never implied by 'auto' or 'all')."
            ),
            name="InvalidCodeQueryError",
        )
    # Names without a type are refused here, before any lane runs, so a call is
    # accepted or refused the same way locally and over serve(), whatever its
    # scope: the graph lane would raise the same error later, a session-only call
    # would silently drop the names, and the wire cannot tell None from omitted.
    node_name_scope(node_type, node_name)
    # "on_empty" means: go back to the source database only when cognee lacks
    # context — so tools must observe every other source's results first.
    if tools_trigger == "on_empty" and "tools" in sources:
        sources = [source for source in sources if source != "tools"] + ["tools"]

    span_scope = ",".join(sources)

    send_telemetry(
        "cognee.recall",
        telemetry_user,
        additional_properties={
            "query_length": len(query_text),
            "scope": span_scope,
            "auto_route": auto_route,
            "top_k": top_k,
            "search_type": str(query_type.value) if query_type else "auto",
            "session_id": session_id or "",
            # A list, not a joined string: send_telemetry fingerprints each name.
            "datasets": list(datasets) if datasets else [],
            "dataset_ids": ",".join(str(dataset_id) for dataset_id in dataset_ids or []),
            "include_references": include_references,
            "cognee_version": cognee_version,
        },
    )

    with new_span("cognee.api.recall") as span:
        span.set_attribute(COGNEE_SEARCH_QUERY, query_text[:500])
        span.set_attribute(COGNEE_RECALL_SCOPE, span_scope)
        if session_id:
            span.set_attribute(COGNEE_SESSION_ID, session_id)
        span.set_attribute("cognee.recall.top_k", top_k)

        from cognee.api.v1.serve.state import get_remote_client

        forward_scope = sources if _scope_should_forward_resolved(scope) else scope

        client = get_remote_client()
        if client is not None:
            # A model class cannot cross the HTTP boundary — send its JSON
            # Schema instead; the server rebuilds a validation model from it
            # and results come back with the validated dict in `structured`.
            # Read from the merged config so the dict form travels too.
            remote_response_model = (retriever_specific_config or {}).get("response_model")
            remote_config = {
                key: value
                for key, value in (retriever_specific_config or {}).items()
                if key != "response_model"
            }
            results = await client.recall(
                query_text,
                query_type,
                datasets=datasets,
                dataset_ids=dataset_ids,
                top_k=top_k,
                scope=forward_scope,
                system_prompt=system_prompt,
                node_type=node_type,
                node_name=node_name,
                only_context=only_context,
                session_id=session_id,
                context_profile=context_profile,
                record_context_usage=record_context_usage,
                verbose=verbose,
                include_references=include_references,
                response_schema=(
                    remote_response_model.model_json_schema()
                    if remote_response_model is not None
                    else None
                ),
                tool_connections=tool_connections,
                tools_trigger=tools_trigger,
                code_query=code_query,
                max_routed_datasets=max_routed_datasets,
                retriever_specific_config=remote_config or None,
            )
            span.set_attribute(COGNEE_RECALL_SOURCE, "cloud")
            span.set_attribute(COGNEE_RESULT_COUNT, len(results) if results else 0)
            return results

        usage_scope = await _session_usage_scope(session_id, user)
        async with usage_scope, record_operation("recall", user=user, session_ids=[session_id]):
            merged: list[RecallResponse] = []
            # What the graph lane found about the memory's state, appended after the
            # merge so it cannot stop the tools "on_empty" fallback from firing.
            held_markers: list[ResponseMarkerEntry] = []

            async def _run_session() -> list[RecallResponse]:
                if not session_id:
                    return []
                return list(
                    await _search_session(
                        query_text=query_text,
                        session_id=session_id,
                        top_k=top_k,
                        user=user,
                    )
                )

            async def _run_trace() -> list[RecallResponse]:
                if not session_id:
                    return []
                return list(
                    await _search_trace(
                        query_text=query_text,
                        session_id=session_id,
                        top_k=top_k,
                        user=user,
                    )
                )

            async def _run_session_context() -> list[RecallResponse]:
                if not session_id:
                    return []
                return list(
                    await _fetch_session_context(
                        query_text=query_text,
                        session_id=session_id,
                        context_profile=context_profile,
                        user=user,
                        record_context_usage=record_context_usage,
                    )
                )

            async def _run_graph() -> list[RecallResponse]:
                nonlocal user, dataset_ids

                from cognee.modules.recall.methods.normalize_search_payload import (
                    normalize_search_payload,
                )
                from cognee.modules.search.methods.search import authorized_search
                from cognee.modules.search.operations import log_search_history

                if user is None:
                    try:
                        user = await get_default_user()
                    except (DatabaseNotCreatedError, UserNotFoundError) as error:
                        raise CogneeValidationError(
                            message=(
                                "Recall prerequisites not met: no database/default user found. "
                                "Initialize Cognee before recalling by:\n"
                                "- running `await cognee.add(...)` followed by `await cognee.cognify()`."
                            ),
                            name="RecallPreconditionError",
                        ) from error

                current_operation = get_current_operation()
                if current_operation is not None:
                    current_operation.set_user(user)

                await set_session_user_context_variable(user)

                from cognee.api.v1.recall.query_router import (
                    ROUTER_FALLBACK_TYPE,
                    RoutingConstraints,
                    default_route,
                    pinned_route,
                    route_query,
                )

                # What this deployment can run: no LLM means only types that work
                # without one, completion types running with only_context=True;
                # Cypher off means no Cypher types. Keyed on LLM availability, not on
                # the extractor that built the graph. An explicit query_type is not
                # rerouted; with no LLM a completion type runs with only_context=True.
                # A node_name filter also limits routing to the types that apply it,
                # as node_type reads it: node-set tags, or a typed graph scope.
                constraints = RoutingConstraints.from_config(
                    llm_config, node_type=node_type, node_name=node_name
                )
                fallback_decision = default_route(constraints)

                # routed_rule is set only when the router chose the type, so the
                # retry below never second-guesses a pinned type.
                routed_rule = None
                routed_config = retriever_specific_config

                if query_type is not None:
                    decision = pinned_route(query_type, constraints)
                elif auto_route:
                    decision = route_query(query_text, constraints)
                    routed_rule = decision.rule
                    if decision.retriever_config:
                        # The caller's keys win over the router's.
                        routed_config = {
                            **decision.retriever_config,
                            **(retriever_specific_config or {}),
                        }
                else:
                    decision = fallback_decision
                local_query_type = decision.search_type
                # The caller's only_context stays what it was for the warm-up guard and
                # the skill gate below; the router's forced one applies to the search.
                search_only_context = only_context or decision.only_context

                span.set_attribute(COGNEE_SEARCH_TYPE, local_query_type.value)
                if routed_rule is not None:
                    span.set_attribute(COGNEE_RECALL_ROUTE_RULE, routed_rule)

                # Dataset UUIDs take precedence over names, matching /api/v1/search.
                # String dataset names can only resolve for the current user, and a
                # name that resolves to nothing fails the request (strict).
                search_dataset_ids = dataset_ids or None
                if search_dataset_ids is None and datasets is not None:
                    search_dataset_ids = [
                        dataset.id
                        for dataset in await get_authorized_existing_datasets(
                            datasets, "read", user, strict=True
                        )
                    ]
                    if not search_dataset_ids:
                        raise DatasetNotFoundError(message="No datasets found.")
                note_searched_datasets(search_dataset_ids)

                from cognee.modules.recall.config import get_recall_config

                # Warm-up short-circuit. A malformed RECALL_WARMUP_* value raises
                # here: the setting decides whether an empty graph answers or
                # raises NoDataError, so it is never skipped. only_context callers
                # skip the guard because they expect context, not a marker.
                recall_config = get_recall_config()
                shortcircuit_on = recall_config.recall_warmup_shortcircuit
                guard_active = shortcircuit_on and not only_context
                probe_dataset_ids = search_dataset_ids
                if guard_active and dataset_ids:
                    from cognee.modules.users.exceptions import PermissionDeniedError
                    from cognee.modules.users.permissions.methods import (
                        get_specific_user_permission_datasets,
                    )

                    # Authorize caller-supplied dataset ids *before* probing —
                    # the same check authorized_search performs — so the guard
                    # can neither leak other tenants' processing state nor
                    # mask the PermissionDeniedError authorized_search would
                    # raise for unpermitted or nonexistent ids. Infrastructure
                    # errors fail open (skip the guard): authorized_search
                    # then performs the authoritative check as before.
                    try:
                        probe_dataset_ids = [
                            dataset.id
                            for dataset in await get_specific_user_permission_datasets(
                                user.id, "read", dataset_ids
                            )
                        ]
                    except PermissionDeniedError:
                        raise
                    except Exception as error:
                        logger.warning(
                            "Recall warm-up pre-probe authorization failed; skipping guard: %s",
                            error,
                            exc_info=True,
                        )
                        guard_active = False

                # Set while the chunks are searchable but the graph is not built
                # yet: the search runs at chunk level, and a marker saying so and
                # what improves next is appended.
                partial_probe = None
                if guard_active:
                    from cognee.modules.recall.methods.graph_warmup import (
                        assess_memory_readiness,
                    )

                    probe = await assess_memory_readiness(user, probe_dataset_ids)
                    if probe.state == STATE_PARTIAL:
                        partial_probe = probe
                        span.set_attribute("cognee.recall.warmup_state", probe.state)
                        span.set_attribute("cognee.recall.memory_state", probe.memory_state or "")
                        if query_type is None and local_query_type not in _CHUNK_LEVEL_TYPES:
                            # Recall's own pick needs the graph, which has
                            # nothing yet; the chunk-level completion answers
                            # from what the indexing pipeline stored. A pinned
                            # query_type is the caller's to choose.
                            # With no LLM it runs with only_context=True.
                            chunk_decision = pinned_route(SearchType.RAG_COMPLETION, constraints)
                            local_query_type = chunk_decision.search_type
                            search_only_context = only_context or chunk_decision.only_context
                            routed_rule = None
                            span.set_attribute(COGNEE_SEARCH_TYPE, local_query_type.value)
                        logger.info(
                            "Recall on partially built memory (state '%s'): searching with %s "
                            "and appending a status marker.",
                            probe.memory_state,
                            local_query_type.value,
                        )
                    elif not probe.is_warm:
                        logger.info(
                            "Recall warm-up short-circuit: graph readiness is '%s' "
                            "(threshold %d); skipping search.",
                            probe.state,
                            recall_config.recall_warmup_threshold,
                        )
                        span.set_attribute("cognee.recall.warmup_shortcircuit", True)
                        span.set_attribute("cognee.recall.warmup_state", probe.state)
                        # No search ran, so nothing logged the question: without this
                        # a question memory could not answer would leave no trace.
                        await log_search_history(query_text, local_query_type.value, user.id, [])
                        return _graph_lane_without_memory(
                            _warmup_marker(probe, recall_config),
                            sources=sources,
                            only_context=only_context,
                            held_markers=held_markers,
                        )

                async def _search(
                    search_type: SearchType, config: dict | None = retriever_specific_config
                ):
                    return await authorized_search(
                        query_text=query_text,
                        query_type=search_type,
                        user=user,
                        dataset_ids=search_dataset_ids,
                        system_prompt_path=system_prompt_path,
                        system_prompt=system_prompt,
                        top_k=top_k,
                        node_type=node_type,
                        node_name=node_name,
                        node_name_filter_operator=node_name_filter_operator,
                        only_context=search_only_context,
                        session_id=session_id,
                        wide_search_top_k=wide_search_top_k,
                        triplet_distance_penalty=triplet_distance_penalty,
                        feedback_influence=feedback_influence,
                        retriever_specific_config=config,
                        neighborhood_depth=neighborhood_depth,
                        neighborhood_seed_top_k=neighborhood_seed_top_k,
                        include_references=include_references,
                        llm_config=llm_config,
                        embedding_config=embedding_config,
                        max_routed_datasets=max_routed_datasets,
                    )

                # The router picked something other than the default, so the
                # default is still untried and may replace this result. Neither a
                # pinned type nor the default itself is ever second-guessed.
                routed_guess = (
                    routed_rule is not None and local_query_type is not ROUTER_FALLBACK_TYPE
                )

                try:
                    try:
                        graph_results = await _search(local_query_type, routed_config)
                    except (
                        UnsupportedSearchTypeError,
                        SearchTypeNotSupported,
                        CodeSeedNotFoundError,
                        BroadQueryError,
                        BroadLimitError,
                        BroadNoTextError,
                        NoSearchableMemoryError,
                    ) as error:
                        if not routed_guess or (
                            isinstance(error, NoSearchableMemoryError)
                            and not _broad_found_no_text(error)
                        ):
                            raise
                        # The backend rejected a routed guess — a deployment-level
                        # choice, not the caller's — or its lane cannot answer these
                        # datasets (no code symbol or code graph, no working BROAD
                        # query, a BROAD limit hit, no document text in a populated
                        # graph); either way the default substitutes.
                        logger.info(
                            "Rule %s routed to %s, which could not answer (%s); retrying as %s.",
                            routed_rule,
                            local_query_type.value,
                            error,
                            ROUTER_FALLBACK_TYPE.value,
                        )
                        local_query_type = fallback_decision.search_type
                        search_only_context = only_context or fallback_decision.only_context
                        graph_results = await _search(local_query_type)

                    if routed_guess and local_query_type is SearchType.CODE:
                        # Datasets whose ``ask`` found no symbol, or that have no
                        # code graph, are misses, so all-miss is an empty result.
                        graph_results = _code_hits(graph_results)

                    if routed_guess and not graph_results and local_query_type in _RETRY_ON_EMPTY:
                        logger.info(
                            "Rule %s routed to %s, which returned nothing; retrying as %s.",
                            routed_rule,
                            local_query_type.value,
                            ROUTER_FALLBACK_TYPE.value,
                        )
                        local_query_type = fallback_decision.search_type
                        search_only_context = only_context or fallback_decision.only_context
                        graph_results = await _search(local_query_type)
                except NoDataError as error:
                    if partial_probe is None:
                        # The cold path's state, seen by the search instead of the
                        # probe: the probe reads pipeline runs, not the graph (it
                        # calls staged-only memory warm, since a custom pipeline
                        # may build graphs without logging runs), and only_context
                        # skips it. The search's reason, which names each dataset
                        # and what to run, becomes the marker text.
                        if not (
                            shortcircuit_on
                            and isinstance(error, NoSearchableMemoryError)
                            and error.every_graph_is_empty
                        ):
                            raise
                        span.set_attribute("cognee.recall.warmup_shortcircuit", True)
                        span.set_attribute("cognee.recall.warmup_state", STATE_NEVER_BUILT)
                        # An only_context caller gets no marker, so it does not pay
                        # for the memory status read that builds one.
                        lane = (
                            []
                            if only_context
                            else _graph_lane_without_memory(
                                await _empty_graph_marker(error, recall_config),
                                sources=sources,
                                only_context=only_context,
                                held_markers=held_markers,
                            )
                        )
                        logger.info(
                            "The search found every searched knowledge graph empty; "
                            "returning %s instead of raising NoDataError.",
                            "the memory status marker"
                            if lane or held_markers
                            else "no graph results",
                        )
                        await log_search_history(query_text, local_query_type.value, user.id, [])
                        return lane
                    # The memory's state promised chunks the store does not have
                    # for this search (a pinned type that needs the graph, or the
                    # chunks of another dataset): answer with the state the memory
                    # is in, as the cold path does, instead of raising.
                    logger.info(
                        "%s found nothing to read on partially built memory (state '%s'); "
                        "returning the memory status marker.",
                        local_query_type.value,
                        partial_probe.memory_state,
                    )
                    await log_search_history(query_text, local_query_type.value, user.id, [])
                    return _graph_lane_without_memory(
                        _partial_memory_marker(partial_probe, recall_config),
                        sources=sources,
                        only_context=only_context,
                        held_markers=held_markers,
                    )

                # A fallback above may have changed the type that answered; the
                # span recorded the routed one before the search ran.
                span.set_attribute(COGNEE_SEARCH_TYPE, local_query_type.value)

                # /v1/search records every question it answers; recall never did,
                # because it calls authorized_search() directly and skips the
                # logging that search() wraps around it. Agents recall through this
                # endpoint, so their questions were absent from history entirely.
                await log_search_history(query_text, local_query_type.value, user.id, graph_results)
                note_search_results(graph_results)

                tagged = []
                for r in graph_results:
                    items: list[SearchResultItem] = normalize_search_payload(r)
                    tagged.extend(
                        [ResponseGraphEntry(**item.model_dump(), source="graph") for item in items]
                    )
                # Every recall learns a partially built memory's state. An
                # empty graph lane hands the marker to the lane helper, which
                # holds it for a multi-source recall until the lanes are merged,
                # so the tools "on_empty" fallback keeps firing.
                if partial_probe is not None:
                    marker = _partial_memory_marker(partial_probe, recall_config)
                    if tagged:
                        tagged.append(marker)
                    else:
                        tagged = _graph_lane_without_memory(
                            marker,
                            sources=sources,
                            only_context=only_context,
                            held_markers=held_markers,
                        )
                return tagged

            async def _run_tools() -> list[RecallResponse]:
                from uuid import UUID as _UUID

                from cognee.modules.tools.config import get_tools_config
                from cognee.modules.tools.connections import list_tool_connections
                from cognee.modules.tools.text_to_sql import TOOL_NAME, run_text_to_sql

                tools_config = get_tools_config()
                if not tools_config.tool_calls_enabled:
                    # The scope was requested explicitly ("tools" never comes from
                    # "auto"/"all"), so a silent empty result would read as "no
                    # data" — fail loudly instead.
                    raise CogneeValidationError(
                        message=(
                            "Recall scope 'tools' requested but tool calls are disabled. "
                            "Set TOOL_CALLS_ENABLED=true and register a connection with "
                            "cognee.tools.register_sql_connection(...) to enable it."
                        ),
                        name="ToolCallsDisabledError",
                    )

                caller_user_id = await _resolve_user_id(user)
                if not caller_user_id:
                    return []
                user_uuid = _UUID(caller_user_id)

                connection_names = tool_connections or [
                    connection["name"] for connection in await list_tool_connections(user_uuid)
                ]
                if not connection_names:
                    return []

                span.set_attribute("cognee.recall.tool_connections", len(connection_names))

                entries: list[RecallResponse] = []
                for connection_name in connection_names:
                    # Authorization failures (unknown/non-owned name) raise;
                    # generation/execution failures come back as success=False
                    # entries so one dead database never aborts a multi-source
                    # recall.
                    result = await run_text_to_sql(user_uuid, connection_name, query_text)
                    logger.info(
                        "text_to_sql on '%s': success=%s rows=%d attempts=%d",
                        connection_name,
                        result.success,
                        result.row_count,
                        result.attempts,
                    )
                    entries.append(
                        ResponseToolEntry(
                            source="tools",
                            tool_name=TOOL_NAME,
                            question=query_text,
                            text=result.render_text(),
                            success=result.success,
                            error=result.error,
                            structured=result.structured(),
                        )
                    )
                return entries

            async def _run_code() -> list[RecallResponse]:
                nonlocal user

                from cognee.modules.recall.methods.normalize_search_payload import (
                    normalize_search_payload,
                )
                from cognee.modules.retrieval.code_retriever import CodeSeedNotFoundError
                from cognee.modules.search.methods.search import authorized_search

                if user is None:
                    try:
                        user = await get_default_user()
                    except (DatabaseNotCreatedError, UserNotFoundError) as error:
                        raise CogneeValidationError(
                            message=(
                                "Recall prerequisites not met: no database/default user found. "
                                "Initialize Cognee before recalling by:\n"
                                "- running `await cognee.add(...)` followed by `await cognee.cognify()`."
                            ),
                            name="RecallPreconditionError",
                        ) from error

                # Dataset UUIDs take precedence over names, matching the graph lane.
                search_dataset_ids = dataset_ids or None
                if search_dataset_ids is None and datasets is not None:
                    search_dataset_ids = [
                        dataset.id
                        for dataset in await get_authorized_existing_datasets(
                            datasets, "read", user, strict=True
                        )
                    ]
                    if not search_dataset_ids:
                        raise DatasetNotFoundError(message="No datasets found.")
                note_searched_datasets(search_dataset_ids)

                try:
                    code_results = await authorized_search(
                        query_text=query_text,
                        query_type=SearchType.CODE,
                        user=user,
                        dataset_ids=search_dataset_ids,
                        top_k=top_k,
                        retriever_specific_config=code_query,
                    )
                except CodeSeedNotFoundError as error:
                    # A seed the code graph cannot resolve means "no code facts
                    # for this prompt", not an error — the lane contributes
                    # nothing, like an empty session lane. An ambiguous explore
                    # name is the exception: the nodes it may mean come back,
                    # so the caller can ask again by id. Invalid operations or
                    # arguments still raise: those are caller bugs.
                    if not error.lists_candidates:
                        return []
                    single_id = (
                        str(search_dataset_ids[0])
                        if search_dataset_ids and len(search_dataset_ids) == 1
                        else None
                    )
                    return [_ambiguous_code_entry(error.marker(), dataset_id=single_id)]

                tagged: list[RecallResponse] = []
                for payload in code_results:
                    completion = getattr(payload, "completion", None)
                    if getattr(payload, "error", None) or (
                        isinstance(completion, dict) and completion.get("seed_not_found")
                    ):
                        # Multi-dataset searches soften per-dataset seed misses
                        # into marker payloads; they carry no facts, so drop
                        # them here for the same reason as the except above,
                        # except an ambiguous explore name's candidates.
                        if isinstance(completion, dict) and "candidates" in completion:
                            tagged.append(
                                _ambiguous_code_entry(
                                    completion,
                                    dataset_id=(
                                        str(payload.dataset_id) if payload.dataset_id else None
                                    ),
                                    dataset_name=payload.dataset_name,
                                )
                            )
                        continue
                    items: list[SearchResultItem] = normalize_search_payload(payload)
                    tagged.extend(
                        ResponseCodeEntry(**item.model_dump(), source="code") for item in items
                    )
                return tagged

            async def _run_skill_gate(gate_top_k: int) -> list[RecallResponse]:
                """Metadata-only SKILLS lookup for the deterministic skill gate.

                Skipped silently unless exactly one dataset is targeted (skill
                lookup is single-dataset by invariant). Any failure contributes
                nothing instead of failing the recall.
                """
                from cognee.modules.search.methods.search import authorized_search

                try:
                    gate_user = user
                    if gate_user is None:
                        gate_user = await get_default_user()

                    if dataset_ids and len(dataset_ids) == 1:
                        gate_dataset_ids = list(dataset_ids)
                    elif datasets and len(datasets) == 1:
                        authorized = await get_authorized_existing_datasets(
                            datasets, "read", gate_user
                        )
                        if len(authorized) != 1:
                            return []
                        gate_dataset_ids = [dataset.id for dataset in authorized]
                    else:
                        return []

                    payloads = await authorized_search(
                        query_text=query_text,
                        query_type=SearchType.SKILLS,
                        user=gate_user,
                        dataset_ids=gate_dataset_ids,
                        top_k=gate_top_k,
                    )
                except Exception as error:
                    logger.warning("Skill gate lookup failed (non-fatal): %s", error, exc_info=True)
                    return []

                entries: list[RecallResponse] = []
                for payload in payloads or []:
                    for item in getattr(payload, "completion", None) or []:
                        if not isinstance(item, dict):
                            continue
                        name = item.get("name") or ""
                        description = item.get("description") or ""
                        entries.append(
                            ResponseSkillEntry(
                                source="skills",
                                text=f"{name}: {description}" if description else name,
                                skill={k: v for k, v in item.items() if k != "score"},
                                score=item.get("score"),
                            )
                        )
                return entries

            runners = {
                "session": _run_session,
                "trace": _run_trace,
                "session_context": _run_session_context,
                "graph": _run_graph,
                "tools": _run_tools,
                "code": _run_code,
            }

            # Deterministic skill gate: a procedural-looking query triggers a
            # concurrent metadata-only SKILLS lookup (one vector search, no
            # LLM call). Additive only — the main lanes never wait on it, and
            # explicit SKILLS / AGENTIC_COMPLETION calls bypass it.
            skills_task = None
            if (
                "graph" in sources
                and not only_context
                and query_type not in (SearchType.SKILLS, SearchType.AGENTIC_COMPLETION)
            ):
                from cognee.api.v1.recall.skill_gate import (
                    DEFAULT_SKILL_GATE_TOP_K,
                    should_search_skills,
                    skill_gate_enabled,
                )

                if skill_gate_enabled() and should_search_skills(query_text).fired:
                    skills_task = asyncio.create_task(_run_skill_gate(DEFAULT_SKILL_GATE_TOP_K))

            session_result_count = 0
            try:
                for src in sources:
                    runner = runners.get(src)
                    if runner is None:
                        continue
                    # Auto mode special case: session hit short-circuits graph.
                    if auto_fallthrough and src == "graph" and merged:
                        break
                    # on_empty: the other sources gave cognee enough context — don't
                    # go back to the external database.
                    # An ambiguous code name is no data: it still counts as empty.
                    if (
                        src == "tools"
                        and tools_trigger == "on_empty"
                        and not all(_is_ambiguous_code_entry(entry) for entry in merged)
                    ):
                        continue
                    part = await runner()
                    if src == "session":
                        session_result_count = len(part)
                    merged.extend(part)
            except BaseException:
                if skills_task is not None:
                    skills_task.cancel()
                raise

            if skills_task is not None:
                merged.extend(await skills_task)
            merged.extend(held_markers)
            note_recall_entries(merged)

            if session_result_count:
                span.set_attribute(COGNEE_SESSION_ENTRY_COUNT, session_result_count)

            # Choose a single-source label when only one source contributed,
            # else "multi".
            source_label = sources[0] if len(sources) == 1 else "multi"
            span.set_attribute(COGNEE_RECALL_SOURCE, source_label)
            span.set_attribute(COGNEE_RESULT_COUNT, len(merged))

            logger.info(
                "recall: %d results across sources=%s (session=%s)",
                len(merged),
                sources,
                session_id or "-",
            )

            return merged
