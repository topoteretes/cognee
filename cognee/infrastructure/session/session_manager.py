import asyncio
import uuid
from datetime import datetime
from functools import partial
from typing import Any

from cognee.context_global_variables import current_dataset_id, session_user
from cognee.infrastructure.background_tasks import register_background_task
from cognee.infrastructure.databases.cache import SessionAgentTraceEntry, SessionQAEntry
from cognee.infrastructure.databases.cache.cache_db_interface import CacheDBInterface
from cognee.infrastructure.databases.cache.config import CacheConfig
from cognee.infrastructure.databases.cache.redis.RedisAdapter import RedisAdapter
from cognee.infrastructure.databases.exceptions import SessionParameterValidationError
from cognee.infrastructure.session.session_agent_trace import (
    fallback_agent_trace_feedback,
    generate_agent_trace_feedback,
)
from cognee.infrastructure.session.session_embeddings import (
    delete_session_qa_vector,
    delete_session_qa_vectors,
    index_session_qa,
)
from cognee.infrastructure.session.session_turn import (
    SessionTurnPreparation,
    generate_session_answer,
)
from cognee.infrastructure.session.session_turn import (
    prepare_session_turn as _prepare_turn,
)
from cognee.modules.observability import (
    COGNEE_DATA_SIZE_BYTES,
    COGNEE_SESSION_ENTRY_COUNT,
    COGNEE_SESSION_ID,
    new_span,
)
from cognee.modules.retrieval.utils.completion import generate_completion
from cognee.modules.session_lifecycle.metrics import (
    DEFAULT_SESSION_ID,
    record_session_activity,
)
from cognee.shared.distillation import DistillationMode, validate_distillation_mode
from cognee.shared.logging_utils import get_logger
from cognee.shared.utils import send_telemetry

logger = get_logger("SessionManager")

# (user_id, session_id) pairs with a pending-trace LLM batch running in the background.
_PENDING_EXTRACTIONS: set[tuple[str, str]] = set()


class SessionManager:
    """
    Manages session QA entries.
    """

    @staticmethod
    def _validate_session_params(
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        qa_id: str | None = None,
        last_n: int | None = None,
    ) -> None:
        """
        Validate session parameters. Raises SessionParameterValidationError if any
        provided parameter is invalid.

        - user_id, session_id, qa_id: must be non-empty strings when provided.
        - last_n: when provided, must be a positive integer.
        """
        checks = (
            (user_id, "user_id"),
            (session_id, "session_id"),
            (qa_id, "qa_id"),
        )
        for value, name in checks:
            if value is not None and (not str(value).strip()):
                raise SessionParameterValidationError(message=f"{name} must be a non-empty string")
        if last_n is not None and (not isinstance(last_n, int) or last_n < 1):
            raise SessionParameterValidationError(message="last_n must be a positive integer")

    def __init__(
        self,
        # TODO: this type should be 'CacheDBInterface', but the current code doesn't use this
        # interface and instead calls functions specific to its implementations.
        cache_engine: Any,
        default_session_id: str = DEFAULT_SESSION_ID,
        session_history_last_n: int = 10,
        dataset_id: uuid.UUID | None = None,
    ) -> None:
        """
        Initialize SessionManager with a cache engine.

        Args:
            cache_engine: CacheDBInterface implementation (RedisAdapter or SqlCacheAdapter).
                         Can be None if caching is disabled.
            default_session_id: Session ID to use when session_id is None. Defaults to
                               "default_session".
            session_history_last_n: Number of prior Q&A entries to include in conversation
                                   history for completion. Defaults to 10.
            dataset_id: Dataset this manager writes sessions for. Falls back to
                       the current_dataset_id context variable. Used to derive a
                       per-dataset default session ID; explicit session IDs are
                       stored unchanged. (Bare SDK reads resolve main_dataset at
                       the API layer — see cognee.api.v1.session.)
        """
        self._cache = cache_engine
        self.default_session_id = default_session_id
        self.session_history_last_n = session_history_last_n
        resolved_dataset_id = dataset_id if dataset_id is not None else current_dataset_id.get()
        self.dataset_id = self._normalize_dataset_id(resolved_dataset_id)

    @staticmethod
    def _normalize_dataset_id(value: Any) -> uuid.UUID | None:
        """Return ``value`` unchanged when it is a dataset id (UUID) or None.

        One input type, mirroring the database context manager: anything else —
        a dataset name, a string — is a caller bug, so break loudly instead of
        degrading to an unscoped session.
        """
        if value is None or isinstance(value, uuid.UUID):
            return value
        raise SessionParameterValidationError(
            message=f"dataset_id must be a dataset id (UUID), got {value!r}. "
            "Resolve dataset names to ids before constructing a SessionManager."
        )

    def resolve_session_id(self, session_id: str | None) -> str:
        """Return session_id if provided, otherwise the default session ID.

        The default is scoped to the manager's dataset (constructor argument or
        the dataset context) so omitting session_id in two different datasets
        can never mix their turns in one session. Without a known dataset the
        plain global default is used, matching the previous behavior.
        """
        if session_id is not None:
            return session_id
        if self.dataset_id is not None:
            return f"{self.default_session_id}_{self.dataset_id}"
        return self.default_session_id

    @property
    def is_available(self) -> bool:
        """Return True if the cache engine is available."""
        return self._cache is not None

    async def add_qa(
        self,
        *,
        user_id: str,
        question: str,
        context: str,
        answer: str,
        session_id: str | None = None,
        feedback_text: str | None = None,
        feedback_score: int | None = None,
        used_graph_element_ids: dict | None = None,
        used_session_context_ids: list | None = None,
        time: str | None = None,
        prompt_time: str | None = None,
    ) -> str | None:
        """
        Add a QA to the session. Returns qa_id, or None if cache unavailable.
        used_graph_element_ids: Optional dict with keys "node_ids" and "edge_ids" (lists of str).
        used_session_context_ids: Optional list of session-context entry ids served to this answer.
        time: The turn's end as the client stamped it (ISO-8601, aware); None stamps the store time.
        prompt_time: The turn's start (the prompt's submission) as the client stamped it, or None.
        """
        session_id = self.resolve_session_id(session_id)
        self._validate_session_params(user_id=user_id, session_id=session_id)
        if not self.is_available:
            logger.debug("SessionManager: cache unavailable, skipping add_qa")
            return None

        data_size = len(answer.encode("utf-8", errors="replace")) if answer else 0
        data_size += len(question.encode("utf-8", errors="replace")) if question else 0
        data_size += len(context.encode("utf-8", errors="replace")) if context else 0

        with new_span("cognee.session.add_qa") as span:
            span.set_attribute(COGNEE_SESSION_ID, session_id)
            span.set_attribute(COGNEE_DATA_SIZE_BYTES, data_size)

            send_telemetry(
                "cognee.session.add_qa",
                user_id,
                additional_properties={
                    "session_id": session_id,
                    "data_size_bytes": data_size,
                    "has_feedback": feedback_score is not None,
                    "has_graph_elements": used_graph_element_ids is not None,
                },
            )

            qa_id = str(uuid.uuid4())
            await self._cache.create_qa_entry(
                user_id=user_id,
                session_id=session_id,
                qa_id=qa_id,
                question=question,
                context=context,
                answer=answer,
                feedback_text=feedback_text,
                feedback_score=feedback_score,
                used_graph_element_ids=used_graph_element_ids,
                used_session_context_ids=used_session_context_ids,
                time=time,
                prompt_time=prompt_time,
            )
            await index_session_qa(
                user_id=user_id,
                session_id=session_id,
                qa_id=qa_id,
                question=question,
                answer=answer,
            )
            await record_session_activity(user_id, session_id, dataset_id=self.dataset_id)
            return qa_id

    async def add_agent_trace_step(
        self,
        *,
        user_id: str,
        origin_function: str,
        status: str,
        generate_feedback_with_llm: bool = True,
        session_id: str | None = None,
        memory_query: str = "",
        memory_context: str = "",
        method_params: dict | None = None,
        method_return_value: Any = None,
        error_message: str = "",
        time: str | None = None,
        distillation_mode: DistillationMode | None = None,
    ) -> str | None:
        """
        Append one agent trace step to the session trace payload.

        ``time`` is the step's end as the client stamped it (ISO-8601, aware); None
        stamps the store time. The coding distillation pairs steps to turns by it.

        ``distillation_mode="coding"`` defers agent-context extraction to improve().
        ``"default"`` permits live extraction. Omission follows ``DISTILLATION_MODE``.

        ``generate_feedback_with_llm`` asks for a one-line LLM summary of the step's
        return value as its ``session_feedback``. That call is made only when automatic
        feedback analysis is enabled (``CACHING`` and ``AUTO_FEEDBACK`` both on); with it
        off, the step gets the deterministic success/failure line instead. Nothing is
        lost either way: improve()'s agent-context extraction reads the stored return
        value directly, and its trace persistence substitutes the return value for
        steps whose feedback is only the fallback line.

        Returns trace_id, or None if cache unavailable.
        """
        validate_distillation_mode(distillation_mode)
        session_id = self.resolve_session_id(session_id)
        self._validate_session_params(user_id=user_id, session_id=session_id)
        if not self.is_available:
            logger.debug("SessionManager: cache unavailable, skipping add_agent_trace_step")
            return None

        trace_id = str(uuid.uuid4())
        if generate_feedback_with_llm and self.is_auto_feedback_enabled():
            session_feedback = await generate_agent_trace_feedback(
                origin_function=origin_function,
                status=status,
                method_return_value=method_return_value,
                error_message=error_message,
            )
        else:
            session_feedback = fallback_agent_trace_feedback(
                origin_function=origin_function,
                status=status,
                error_message=error_message,
            )
        await self._cache.append_agent_trace_step(
            user_id=user_id,
            session_id=session_id,
            trace_id=trace_id,
            origin_function=origin_function,
            status=status,
            memory_query=memory_query,
            memory_context=memory_context,
            method_params=method_params,
            method_return_value=method_return_value,
            error_message=error_message,
            session_feedback=session_feedback,
            time=time,
        )
        await self.after_trace_stored(
            distillation_mode=distillation_mode,
            user_id=user_id,
            session_id=session_id,
            trace_id=trace_id,
            origin_function=origin_function,
            status=status,
            error_message=error_message,
        )
        return trace_id

    async def after_trace_stored(
        self,
        *,
        user_id: str,
        session_id: str,
        trace_id: str,
        origin_function: str,
        status: str,
        error_message: str,
        distillation_mode: DistillationMode | None = None,
    ) -> None:
        """Run what follows a stored trace step: session activity (counting an error
        step) and agent-context extraction. Shared by the plain trace write and
        idempotent capture, which calls it once per admitted event. Fail-open.
        """
        await record_session_activity(
            user_id, session_id, dataset_id=self.dataset_id, errored=status == "error"
        )
        await self._maybe_extract_agent_context(
            distillation_mode=distillation_mode,
            user_id=user_id,
            session_id=session_id,
            trace_id=trace_id,
            origin_function=origin_function,
            status=status,
            error_message=error_message,
        )

    async def _maybe_extract_agent_context(
        self,
        *,
        user_id: str,
        session_id: str,
        trace_id: str,
        origin_function: str,
        status: str,
        error_message: str,
        distillation_mode: DistillationMode | None = None,
    ) -> None:
        """Derive agent-profile lessons from a just-stored trace step. Gated and fail-open.

        Runs only when automatic session context is enabled, and never lets an extraction
        failure escape — the trace row is already saved by the time this runs. The live
        failure lesson needs no LLM and is written before this returns; the periodic LLM
        batch runs in the background, so a write (and a capture's receipt) never waits
        for it.
        """
        if not self.is_auto_feedback_enabled():
            return
        try:
            # Coding distillation (DISTILLATION_MODE=coding) extracts once per unit of
            # work from improve(), with tool inputs and the final answer: the per-trace
            # and per-window passes would only produce the vague lessons it replaces.
            # Read inside the try: an invalid improve setting must not fail the write.
            from cognee.modules.improve.config import coding_distillation_enabled

            if coding_distillation_enabled(distillation_mode):
                return
            from cognee.infrastructure.session.agent_context_extraction import (
                extract_live_agent_context,
            )

            await extract_live_agent_context(
                session_manager=self,
                user_id=user_id,
                session_id=session_id,
                trace_id=trace_id,
                origin_function=origin_function,
                status=status,
                error_message=error_message,
            )
        except Exception as error:
            logger.warning("Agent-context extraction skipped: %s", error, exc_info=True)
        self._start_pending_extraction(user_id=user_id, session_id=session_id)

    def _start_pending_extraction(self, *, user_id: str, session_id: str) -> None:
        """Run the pending-trace LLM batch as a background task, one per session at a time.

        A trace stored while a batch runs starts none: the batch's watermark leaves that
        trace pending, so a later trace or improve's ``extract_agent_context`` stage
        picks it up. ``wait_for_background_tasks()`` and server shutdown drain the task.
        """
        key = (str(user_id), session_id)
        if key in _PENDING_EXTRACTIONS:
            return
        _PENDING_EXTRACTIONS.add(key)

        async def run() -> None:
            try:
                from cognee.infrastructure.session.agent_context_extraction import (
                    extract_pending_agent_context,
                )
                from cognee.modules.improve.admission import (
                    auto_improve_skip_reason_for_user_id,
                )

                await extract_pending_agent_context(
                    session_manager=self,
                    user_id=user_id,
                    session_id=session_id,
                    admission=partial(
                        auto_improve_skip_reason_for_user_id,
                        user_id=user_id,
                        dataset_id=self.dataset_id,
                        session_id=session_id,
                        session_ids=[session_id],
                    ),
                )
            except Exception as error:
                logger.warning("Agent-context extraction skipped: %s", error, exc_info=True)
            finally:
                _PENDING_EXTRACTIONS.discard(key)

        register_background_task(asyncio.create_task(run()))

    def is_session_available_for_completion(self, user_id: str | None) -> bool:
        """Return True if session (history + save) is available for completion."""
        if not user_id or not self.is_available:
            return False
        # Fresh read, not the lru-cached accessor: `import cognee` fills that
        # cache, and CACHING/AUTO_FEEDBACK are toggled after import (the demo
        # command, library tests) — the gates must see the live env.
        return bool(CacheConfig().caching)

    def is_auto_feedback_enabled(self) -> bool:
        """Return True if caching and automatic turn-feedback analysis are both enabled.

        The session layer's auto-feedback gate: retrievers, turn handling and
        the improve stages all ask here. Delegates to the one implementation in
        ``feedback_detection`` so the two entry points can never drift.
        """
        from cognee.infrastructure.session.feedback_detection import is_auto_feedback_enabled

        return is_auto_feedback_enabled()

    async def prepare_session_turn(
        self,
        *,
        query: str,
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> SessionTurnPreparation:
        """Analyze one user turn before retrieval/answer generation.

        Thin delegate to ``session_turn.prepare_session_turn``; see that module for the logic.
        """
        return await _prepare_turn(self, query=query, session_id=session_id, user_id=user_id)

    def _session_usage_scope(self, user_id, session_id: str):
        """Return a session-usage tracking context, or a no-op when usage can't be attributed."""
        from contextlib import nullcontext
        from uuid import UUID

        from cognee.modules.session_lifecycle.usage_tracking import track_session_usage

        try:
            usage_uid = UUID(str(user_id)) if user_id is not None else None
        except (ValueError, TypeError):
            usage_uid = None
        if usage_uid is not None and session_id:
            return track_session_usage(session_id, usage_uid)
        return nullcontext()

    async def generate_completion_with_session(
        self,
        *,
        session_id: str | None = None,
        query: str,
        context: str,
        user_prompt_path: str,
        system_prompt_path: str,
        system_prompt: str | None = None,
        response_model: type = str,
        summarize_context: bool = False,
        used_graph_element_ids: dict | None = None,
        max_context_chars: int | None = None,
        effective_query: str | None = None,
        turn_preparation: SessionTurnPreparation | None = None,
    ) -> Any:
        """Run one session turn under a session-usage scope, then return the answer."""
        user_id = getattr(session_user.get(), "id", None)
        resolved_session_id = self.resolve_session_id(session_id)
        async with self._session_usage_scope(user_id, resolved_session_id):
            return await self._run_session_turn(
                user_id=user_id,
                session_id=resolved_session_id,
                query=query,
                context=context,
                user_prompt_path=user_prompt_path,
                system_prompt_path=system_prompt_path,
                system_prompt=system_prompt,
                response_model=response_model,
                summarize_context=summarize_context,
                used_graph_element_ids=used_graph_element_ids,
                max_context_chars=max_context_chars,
                effective_query=effective_query,
                turn_preparation=turn_preparation,
            )

    async def _run_session_turn(
        self,
        *,
        user_id,
        session_id: str,
        query: str,
        context: str,
        user_prompt_path: str,
        system_prompt_path: str,
        system_prompt: str | None = None,
        response_model: type = str,
        summarize_context: bool = False,
        used_graph_element_ids: dict | None = None,
        max_context_chars: int | None = None,
        effective_query: str | None = None,
        turn_preparation: SessionTurnPreparation | None = None,
    ) -> Any:
        """Answer from the supplied context and record the turn.

        Feedback analysis can refine the query and update session guidance, but a
        completion must answer from memory even for statements or keyword strings.
        Every answered turn is recorded with its graph evidence, which session
        invalidation matches against deleted data.
        """
        if not self.is_session_available_for_completion(user_id):
            return await generate_completion(
                query=query,
                context=context,
                user_prompt_path=user_prompt_path,
                system_prompt_path=system_prompt_path,
                system_prompt=system_prompt,
                response_model=response_model,
            )

        if turn_preparation is None:
            turn_preparation = await self.prepare_session_turn(
                query=query, session_id=session_id, user_id=str(user_id)
            )

        answer_query = (
            (turn_preparation.effective_query or "").strip()
            or (effective_query or "").strip()
            or query
        )
        answer, context_to_store, used_session_context_ids = await generate_session_answer(
            self,
            user_id=str(user_id),
            session_id=session_id,
            answer_query=answer_query,
            context=context,
            user_prompt_path=user_prompt_path,
            system_prompt_path=system_prompt_path,
            system_prompt=system_prompt,
            response_model=response_model,
            summarize_context=summarize_context,
            max_context_chars=max_context_chars,
        )

        await self.add_qa(
            user_id=str(user_id),
            question=query,
            context=context_to_store,
            answer=str(answer),
            session_id=session_id,
            used_graph_element_ids=used_graph_element_ids,
            used_session_context_ids=used_session_context_ids,
        )
        return answer

    @staticmethod
    def format_entries(entries: list[dict], include_context: bool = True) -> str:
        """
        Format QA entries as a string for LLM prompt context.

        Args:
            entries: List of QA entry dicts (question, context, answer, time, etc.).
            include_context: If True, include CONTEXT line for each entry; if False, omit it.
                            Default True. Use False when building conversation history for completion.
        """
        if not entries:
            return ""
        lines = ["Previous conversation:\n\n"]
        for entry in entries:
            lines.append(f"[{entry.get('time', 'Unknown time')}]\n")
            lines.append(f"QUESTION: {entry.get('question', '')}\n")
            if include_context:
                lines.append(f"CONTEXT: {entry.get('context', '')}\n")
            lines.append(f"ANSWER: {entry.get('answer', '')}\n\n")
        return "".join(lines)

    async def get_session(
        self,
        *,
        user_id: str,
        last_n: int | None = None,
        formatted: bool = False,
        session_id: str | None = None,
        include_context: bool = True,
        since: datetime | None = None,
        lead_in: int = 0,
    ) -> list[SessionQAEntry] | str:
        """
        Get session QAs by (user_id, session_id).

        Args:
            user_id: User identifier.
            last_n: If set, return only the last N entries. Otherwise return all.
            since: If set, return only the entries stored at or after this time,
                plus the ``lead_in`` entries just before it. Exclusive with last_n.
            lead_in: Entries before ``since`` to include. Only with ``since``.
            formatted: If True, return prompt-formatted string; if False, return list of entry dicts.
            session_id: Session identifier. Defaults to default_session_id if None.
            include_context: When formatted=True, include CONTEXT in each entry. Default True.
                            Set False for conversation history used in completion prompts.

        Returns:
            List of QA entry dicts, or formatted string if formatted=True.
            Empty list or empty string if cache unavailable or session not found.
        """
        session_id = self.resolve_session_id(session_id)
        self._validate_session_params(user_id=user_id, session_id=session_id, last_n=last_n)
        if since is not None and last_n is not None:
            raise SessionParameterValidationError(message="since and last_n are exclusive")
        if lead_in and since is None:
            raise SessionParameterValidationError(message="lead_in needs since")
        if not self.is_available:
            logger.debug("SessionManager: cache unavailable, returning empty session")
            return "" if formatted else []

        with new_span("cognee.session.get_session") as span:
            span.set_attribute(COGNEE_SESSION_ID, session_id)

            if last_n is not None:
                entries = await self._cache.get_latest_qa_entries(
                    user_id, session_id, last_n=last_n
                )
            elif since is not None:
                entries = await self._cache.get_qa_entries_since(
                    user_id, session_id, since, lead_in=lead_in
                )
            else:
                entries = await self._cache.get_all_qa_entries(user_id, session_id)

            entry_count = len(entries) if entries else 0
            span.set_attribute(COGNEE_SESSION_ENTRY_COUNT, entry_count)

        if entries is None:
            return "" if formatted else []
        entries_list = list(entries)
        return (
            self.format_entries(
                [entry.model_dump() for entry in entries_list], include_context=include_context
            )
            if formatted
            else entries_list
        )

    async def get_qa_count(self, *, user_id: str, session_id: str | None = None) -> int:
        """Count live session QAs without loading their payloads."""
        session_id = self.resolve_session_id(session_id)
        self._validate_session_params(user_id=user_id, session_id=session_id)
        if not self.is_available:
            return 0
        return await self._cache.get_qa_count(user_id, session_id)

    async def get_qa_entries_range(
        self, *, user_id: str, session_id: str | None = None, start: int, end: int
    ) -> list[SessionQAEntry]:
        """Read [start, end) live QAs, using positions rather than database sequence IDs."""
        session_id = self.resolve_session_id(session_id)
        self._validate_session_params(user_id=user_id, session_id=session_id)
        if start < 0 or end < start:
            raise SessionParameterValidationError(message="Require 0 <= start <= end")
        if not self.is_available or start == end:
            return []
        return await self._cache.get_qa_entries_range(user_id, session_id, start, end)

    async def get_unapplied_feedback_entries(
        self, *, user_id: str, session_id: str, applied_key: str, implicit_qa_ids: list[str]
    ) -> list[SessionQAEntry]:
        self._validate_session_params(user_id=user_id, session_id=session_id)
        if not self.is_available:
            return []
        return await self._cache.get_unapplied_feedback_entries(
            user_id, session_id, applied_key, implicit_qa_ids
        )

    async def get_session_entries_by_ids(
        self,
        *,
        user_id: str,
        qa_ids: list[str],
        session_id: str | None = None,
    ) -> list[SessionQAEntry]:
        """Get specific session QA entries by qa_id, returned in chronological order."""
        session_id = self.resolve_session_id(session_id)
        self._validate_session_params(user_id=user_id, session_id=session_id)
        for qa_id in qa_ids:
            self._validate_session_params(qa_id=qa_id)
        if not self.is_available or not qa_ids:
            return []

        return await self._cache.get_qa_entries_by_ids(user_id, session_id, qa_ids)

    async def get_agent_trace_session(
        self,
        *,
        user_id: str,
        session_id: str | None = None,
        last_n: int | None = None,
        start: int | None = None,
        end: int | None = None,
    ) -> list[SessionAgentTraceEntry]:
        """
        Get the agent trace session for the given user/session pair: the last ``last_n``
        steps, or the steps at positions ``start`` to ``end`` (exclusive), or all.
        """
        session_id = self.resolve_session_id(session_id)
        self._validate_session_params(user_id=user_id, session_id=session_id, last_n=last_n)
        if (start is None) != (end is None) or (start is not None and last_n is not None):
            raise SessionParameterValidationError(
                message="start and end go together and exclude last_n"
            )
        if start is not None and end is not None and not 0 <= start < end:
            raise SessionParameterValidationError(
                message=f"need 0 <= start < end, got start={start}, end={end}"
            )
        if not self.is_available:
            logger.debug("SessionManager: cache unavailable, returning empty agent trace session")
            return []

        entries = await self._cache.get_agent_trace_session(
            user_id, session_id, last_n=last_n, start=start, end=end
        )
        return entries

    async def get_agent_trace_feedback(
        self,
        *,
        user_id: str,
        session_id: str | None = None,
        last_n: int | None = None,
    ) -> list[str]:
        """
        Get only per-step feedback strings for the trace session.
        """
        session_id = self.resolve_session_id(session_id)
        self._validate_session_params(user_id=user_id, session_id=session_id, last_n=last_n)
        if not self.is_available:
            logger.debug("SessionManager: cache unavailable, returning empty agent trace feedback")
            return []

        feedback_list = await self._cache.get_agent_trace_feedback(
            user_id, session_id, last_n=last_n
        )
        return list(feedback_list) if feedback_list else []

    async def get_agent_trace_count(
        self,
        *,
        user_id: str,
        session_id: str | None = None,
    ) -> int:
        """
        Get the number of trace steps stored for the given user/session pair.
        """
        session_id = self.resolve_session_id(session_id)
        self._validate_session_params(user_id=user_id, session_id=session_id)
        if not self.is_available:
            logger.debug("SessionManager: cache unavailable, returning empty agent trace count")
            return 0

        return await self._cache.get_agent_trace_count(user_id, session_id)

    async def update_qa(
        self,
        *,
        user_id: str,
        qa_id: str,
        question: str | None = None,
        context: str | None = None,
        answer: str | None = None,
        feedback_text: str | None = None,
        feedback_score: int | None = None,
        used_graph_element_ids: dict | None = None,
        memify_metadata: dict | None = None,
        used_session_context_ids: list | None = None,
        session_id: str | None = None,
    ) -> bool:
        """
        Update a QA entry by qa_id.

        Only passed fields are updated; None preserves existing values.
        Returns True if updated, False if not found or cache unavailable.
        memify_metadata: Optional dict with status keys (e.g. "feedback_weights_applied") and
            bool values. Merged key-by-key into the stored metadata (cache adapters overlay
            ``{**existing, **incoming}``), so callers must pass ONLY the keys they own —
            copying another writer's keys from a snapshot can overwrite a fresher value.
        used_graph_element_ids: Optional dict with "node_ids" and "edge_ids" lists for frequency weights.
        used_session_context_ids: Optional list of session-context entry ids served to this answer.
        """
        from cognee.infrastructure.locks import session_lock

        session_id = self.resolve_session_id(session_id)
        self._validate_session_params(user_id=user_id, session_id=session_id, qa_id=qa_id)
        if not self.is_available:
            logger.debug("SessionManager: cache unavailable, skipping update_qa")
            return False

        text_changed = question is not None or answer is not None
        async with session_lock(session_id, "update_qa"):
            updated = await self._cache.update_qa_entry(
                user_id=user_id,
                session_id=session_id,
                qa_id=qa_id,
                question=question,
                context=context,
                answer=answer,
                feedback_text=feedback_text,
                feedback_score=feedback_score,
                used_graph_element_ids=used_graph_element_ids,
                memify_metadata=memify_metadata,
                used_session_context_ids=used_session_context_ids,
            )
            if not updated:
                return False

            if text_changed:
                entries = await self.get_session_entries_by_ids(
                    user_id=user_id,
                    session_id=session_id,
                    qa_ids=[qa_id],
                )
                await delete_session_qa_vector(qa_id=qa_id)
                if entries:
                    entry = entries[0]
                    await index_session_qa(
                        user_id=user_id,
                        session_id=session_id,
                        qa_id=qa_id,
                        question=entry.question,
                        answer=entry.answer,
                    )
            return True

    async def add_feedback(
        self,
        *,
        user_id: str,
        qa_id: str,
        feedback_text: str | None = None,
        feedback_score: int | None = None,
        session_id: str | None = None,
    ) -> bool:
        """
        Add or update feedback for a QA entry.

        Convenience method that updates only feedback fields.
        Resets feedback-weight memify status so updated feedback can be re-applied.
        Returns True if updated, False if not found or cache unavailable.
        """
        from cognee.tasks.memify.feedback_weights_constants import (
            MEMIFY_METADATA_FEEDBACK_WEIGHTS_APPLIED_KEY,
        )

        return await self.update_qa(
            user_id=user_id,
            qa_id=qa_id,
            feedback_text=feedback_text,
            feedback_score=feedback_score,
            memify_metadata={MEMIFY_METADATA_FEEDBACK_WEIGHTS_APPLIED_KEY: False},
            session_id=session_id,
        )

    async def delete_feedback(
        self,
        *,
        user_id: str,
        qa_id: str,
        session_id: str | None = None,
    ) -> bool:
        """
        Clear feedback for a QA entry (sets feedback_text and feedback_score to None).

        Returns True if updated, False if not found or cache unavailable.
        """
        session_id = self.resolve_session_id(session_id)
        self._validate_session_params(user_id=user_id, session_id=session_id, qa_id=qa_id)
        if not self.is_available:
            logger.debug("SessionManager: cache unavailable, skipping delete_feedback")
            return False

        return await self._cache.delete_feedback(
            user_id=user_id,
            session_id=session_id,
            qa_id=qa_id,
        )

    async def delete_qa(
        self,
        *,
        user_id: str,
        qa_id: str,
        session_id: str | None = None,
    ) -> bool:
        """
        Delete a single QA entry by qa_id.

        Returns True if deleted, False if not found or cache unavailable.
        """
        from cognee.infrastructure.locks import session_lock

        session_id = self.resolve_session_id(session_id)
        self._validate_session_params(user_id=user_id, session_id=session_id, qa_id=qa_id)
        if not self.is_available:
            logger.debug("SessionManager: cache unavailable, skipping delete_qa")
            return False

        async with session_lock(session_id, "update_qa"):
            deleted = await self._cache.delete_qa_entry(
                user_id=user_id,
                session_id=session_id,
                qa_id=qa_id,
            )
            if deleted:
                await delete_session_qa_vector(qa_id=qa_id)
            return deleted

    # -- Session context entries (active guidance layer) --------------------

    async def create_session_context_entry(
        self,
        *,
        user_id: str,
        entry_dump: dict,
        session_id: str | None = None,
    ) -> bool:
        """
        Append one session-context entry (a plain dict carrying a "kind" field).

        Raises SessionParameterValidationError for invalid user_id/session_id.
        Fail-open on infrastructure errors: returns False when the cache is
        unavailable or the cache operation fails.
        """
        session_id = self.resolve_session_id(session_id)
        self._validate_session_params(user_id=user_id, session_id=session_id)
        if not self.is_available:
            logger.debug("SessionManager: cache unavailable, skipping create_session_context_entry")
            return False
        try:
            await self._cache.create_session_context_entry(user_id, session_id, entry_dump)
            return True
        except Exception as e:
            logger.warning(
                "SessionManager: create_session_context_entry failed: %s", e, exc_info=True
            )
            return False

    async def get_session_context_entries(
        self,
        *,
        user_id: str,
        session_id: str | None = None,
        raise_on_error: bool = False,
    ) -> list[dict]:
        """
        Return all stored session-context entries (both "context" and "feedback" kinds).

        Raises SessionParameterValidationError for invalid user_id/session_id.
        Fail-open on infrastructure errors: returns [] when the cache is
        unavailable or the cache operation fails. ``raise_on_error=True`` keeps
        the empty answer for an unavailable cache (nothing can be stored there)
        but re-raises a failed read, for callers that must not mistake an
        unreadable session for an empty one (the pinned ``node_set``).
        """
        session_id = self.resolve_session_id(session_id)
        self._validate_session_params(user_id=user_id, session_id=session_id)
        if not self.is_available:
            logger.debug("SessionManager: cache unavailable, returning empty session context")
            return []
        try:
            return await self._cache.get_session_context_entries(user_id, session_id)
        except Exception as e:
            logger.warning(
                "SessionManager: get_session_context_entries failed: %s", e, exc_info=True
            )
            if raise_on_error:
                raise
            return []

    async def update_session_context_entry(
        self,
        *,
        user_id: str,
        entry_id: str,
        merge: dict,
        session_id: str | None = None,
    ) -> bool:
        """
        Shallow-merge updates into the session-context entry matching entry["id"].

        Raises SessionParameterValidationError for invalid user_id/session_id.
        Fail-open on infrastructure errors: returns False when the cache is
        unavailable or the cache operation fails.
        """
        session_id = self.resolve_session_id(session_id)
        self._validate_session_params(user_id=user_id, session_id=session_id)
        if not self.is_available:
            logger.debug("SessionManager: cache unavailable, skipping update_session_context_entry")
            return False
        try:
            return await self._cache.update_session_context_entry(
                user_id, session_id, entry_id, merge
            )
        except Exception as e:
            logger.warning(
                "SessionManager: update_session_context_entry failed: %s", e, exc_info=True
            )
            return False

    async def increment_session_context_counter(
        self,
        *,
        user_id: str,
        entry_id: str,
        field: str,
        delta: int,
        session_id: str | None = None,
    ) -> bool:
        """
        Atomically increment a counter field in a session-context entry.

        This prevents race conditions where concurrent operations read the same
        count and both write the same next value. The increment happens under
        a row lock in a single transaction.

        Args:
            user_id: The user ID
            entry_id: The entry ID to increment
            field: The counter field name (e.g., "helpful_count", "harmful_count")
            delta: The amount to increment (typically 1, can be negative)
            session_id: Optional session ID (uses active session if None)

        Returns:
            True if the counter was incremented, False if cache unavailable or failed

        Raises:
            SessionParameterValidationError: For invalid user_id/session_id
        """
        session_id = self.resolve_session_id(session_id)
        self._validate_session_params(user_id=user_id, session_id=session_id)
        if not self.is_available:
            logger.debug("SessionManager: cache unavailable, skipping increment_session_context_counter")
            return False
        try:
            return await self._cache.increment_session_context_counter(
                user_id, session_id, entry_id, field, delta
            )
        except Exception as e:
            logger.warning(
                "SessionManager: increment_session_context_counter failed: %s", e, exc_info=True
            )
            return False

    async def delete_session_context_entry(
        self,
        *,
        user_id: str,
        entry_id: str,
        session_id: str | None = None,
    ) -> bool:
        """
        Delete a single session-context entry by its "id" field.

        Raises SessionParameterValidationError for invalid user_id/session_id.
        Fail-open on infrastructure errors: returns False when the cache is
        unavailable or the cache operation fails.
        """
        session_id = self.resolve_session_id(session_id)
        self._validate_session_params(user_id=user_id, session_id=session_id)
        if not self.is_available:
            logger.debug("SessionManager: cache unavailable, skipping delete_session_context_entry")
            return False
        try:
            return await self._cache.delete_session_context_entry(user_id, session_id, entry_id)
        except Exception as e:
            logger.warning(
                "SessionManager: delete_session_context_entry failed: %s", e, exc_info=True
            )
            return False

    async def delete_session_context(
        self,
        *,
        user_id: str,
        session_id: str | None = None,
    ) -> bool:
        """
        Delete the entire session-context list for the given session.

        Raises SessionParameterValidationError for invalid user_id/session_id.
        Fail-open on infrastructure errors: returns False when the cache is
        unavailable or the cache operation fails.
        """
        session_id = self.resolve_session_id(session_id)
        self._validate_session_params(user_id=user_id, session_id=session_id)
        if not self.is_available:
            logger.debug("SessionManager: cache unavailable, skipping delete_session_context")
            return False
        try:
            return await self._cache.delete_session_context(user_id, session_id)
        except Exception as e:
            logger.warning("SessionManager: delete_session_context failed: %s", e, exc_info=True)
            return False

    async def delete_session(self, *, user_id: str, session_id: str | None = None) -> bool:
        """
        Delete the entire session and all its QA entries.

        Returns True if deleted, False if session did not exist or cache unavailable.
        """
        session_id = self.resolve_session_id(session_id)
        return (await self.delete_sessions([(user_id, session_id)]))[0]

    async def delete_sessions(self, sessions: list[tuple[str, str]]) -> list[bool]:
        """
        Delete each (user id, session id) pair whole: cache content and Q&A vectors.

        Returns one flag per pair, True if the session existed in the cache;
        all False when the cache is unavailable. The Q&A vectors of every pair
        go in one tag-removal call against the current vector store.
        """
        for user_id, session_id in sessions:
            self._validate_session_params(user_id=user_id, session_id=session_id)
        if not self.is_available:
            logger.debug("SessionManager: cache unavailable, skipping delete_sessions")
            return [False] * len(sessions)

        existed = await self._cache.delete_sessions(sessions)
        await self._delete_legacy_graph_snapshots(sessions)
        # Unconditionally: cache entries expire (session TTL) while their Q&A
        # vectors, which hold the question and answer text, do not.
        await delete_session_qa_vectors(sessions)
        return existed

    async def _delete_legacy_graph_snapshots(self, sessions: list[tuple[str, str]]) -> None:
        """One-release cleanup for graph snapshots written by the removed
        graph-to-session sync feature; failures are ignored."""
        keys = [f"graph_knowledge:{user_id}:{session_id}" for user_id, session_id in sessions]
        try:
            await self._cache.delete_values(keys)
        except (NotImplementedError, AttributeError, TypeError):
            # Adapter predates the KV interface (missing, non-async, or
            # different-signature delete_value), fall back to legacy duck-typing
            for key in keys:
                try:
                    await self._cache.async_redis.delete(key)
                except AttributeError:
                    try:
                        del self._cache._cache[key]
                    except Exception:
                        logger.debug(
                            "Ignoring exception in SessionManager.delete_sessions", exc_info=True
                        )
                except Exception:
                    logger.debug(
                        "Ignoring exception in SessionManager.delete_sessions", exc_info=True
                    )
        except Exception:
            logger.debug("Ignoring exception in SessionManager.delete_sessions", exc_info=True)

    async def list_session_ids(self, *, user_id: str) -> list[str]:
        """
        Every session id the user has content for in the cache.

        Reads the cache itself, not the ``session_records`` dashboard rows,
        which are written best-effort. Raises on cache errors: a caller that
        deletes what this lists must not read a failure as "no sessions".
        """
        self._validate_session_params(user_id=user_id)
        if not self.is_available:
            return []
        return await self._cache.list_session_ids(user_id)
