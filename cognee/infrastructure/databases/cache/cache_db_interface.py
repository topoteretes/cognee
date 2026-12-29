import uuid
from abc import ABC, abstractmethod
from contextlib import contextmanager
from datetime import datetime, timezone

from cognee.infrastructure.databases.cache.models import SessionAgentTraceEntry, SessionQAEntry


def qa_entry_time(entry: SessionQAEntry) -> datetime:
    """The entry's ``time`` as an aware datetime; a naive value is UTC."""
    parsed = datetime.fromisoformat(entry.time)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


class CacheDBInterface(ABC):
    """
    Abstract base class for distributed cache coordination systems (e.g., Redis, Memcached).
    Provides a common interface for lock acquisition, release, and context-managed locking.
    """

    def __init__(
        self, host: str, port: int, lock_key: str = "default_lock", log_key: str = "usage_logs"
    ):
        """Store shared cache/lock configuration for concrete adapter implementations."""
        self.host = host
        self.port = port
        self.lock_key = lock_key
        self.log_key = log_key
        self.lock = None

    @abstractmethod
    def acquire_lock(self):
        """
        Acquire a lock on the given key.
        Must be implemented by subclasses.
        """

    @abstractmethod
    def release_lock(self, lock=None):
        """
        Release the lock if it is held.
        Must be implemented by subclasses.
        """

    @contextmanager
    def hold_lock(self):
        """
        Context manager for safely acquiring and releasing the lock.
        """
        lock = self.acquire_lock()
        try:
            yield
        finally:
            self.release_lock(lock)

    async def add_qa(
        self,
        user_id: str,
        session_id: str,
        question: str,
        context: str,
        answer: str,
    ):
        """Backward-compatibility: delegates to create_qa_entry with generated qa_id. :TODO: delete when retrievers are updated"""
        return await self.create_qa_entry(
            user_id,
            session_id,
            question,
            context,
            answer,
            qa_id=str(uuid.uuid4()),
        )

    @abstractmethod
    async def create_qa_entry(
        self,
        user_id: str,
        session_id: str,
        question: str,
        context: str,
        answer: str,
        qa_id: str,
        feedback_text: str | None = None,
        feedback_score: int | None = None,
        used_graph_element_ids: dict | None = None,
        memify_metadata: dict | None = None,
        used_session_context_ids: list | None = None,
        time: str | None = None,
        prompt_time: str | None = None,
    ) -> None:
        """
        Add a Q/A/context triplet to a cache session. ``time`` is the entry's event
        time (ISO-8601, aware); None means the store time. ``prompt_time`` is the
        turn's start when the client sent it.
        Uses the same QA fields as update_qa_entry for consistent structure.
        used_graph_element_ids: Optional dict with keys "node_ids" and "edge_ids" (lists of str).
        memify_metadata: Optional dict with status keys (e.g. "feedback_weights_applied") and bool values.
        used_session_context_ids: Optional list of session-context entry ids served to this answer.
        """

    async def get_latest_qa(
        self, user_id: str, session_id: str, last_n: int = 5
    ) -> list[SessionQAEntry]:
        """Backward-compat: delegates to get_latest_qa_entries. :TODO: delete when retrievers are updated"""
        return await self.get_latest_qa_entries(user_id, session_id, last_n)

    @abstractmethod
    async def get_latest_qa_entries(
        self, user_id: str, session_id: str, last_n: int = 5
    ) -> list[SessionQAEntry]:
        """
        Retrieve the most recent Q/A/context triplets for a session.

        Implementations must return entries in chronological order, return an
        empty list when no entries exist, and return an empty list when
        last_n <= 0. They must never return None.
        """

    async def get_all_qas(self, user_id: str, session_id: str) -> list[SessionQAEntry]:
        """Backward-compat: delegates to get_all_qa_entries. :TODO: delete when retrievers are updated"""
        return await self.get_all_qa_entries(user_id, session_id)

    @abstractmethod
    async def get_all_qa_entries(self, user_id: str, session_id: str) -> list[SessionQAEntry]:
        """
        Retrieve all Q/A/context triplets for the given session in chronological
        order. Implementations must return an empty list when no entries exist.
        """

    async def get_qa_count(self, user_id: str, session_id: str) -> int:
        """Count live QAs. Backends with indexed storage override this read."""
        return len(await self.get_all_qa_entries(user_id, session_id))

    async def get_qa_entries_range(
        self, user_id: str, session_id: str, start: int, end: int
    ) -> list[SessionQAEntry]:
        """Read live positions [start, end), in the same order as get_all_qa_entries."""
        return (await self.get_all_qa_entries(user_id, session_id))[start:end]

    async def get_unapplied_feedback_entries(
        self, user_id: str, session_id: str, applied_key: str, implicit_qa_ids: list[str]
    ) -> list[SessionQAEntry]:
        """Read rated QAs not marked fully applied, including implicit ratings by ID.

        Partial per-element application metadata is preserved for safe retries.
        List/file backends scan locally; SQL filters before transferring payloads.
        """
        implicit_ids = set(implicit_qa_ids)
        return [
            entry
            for entry in await self.get_all_qa_entries(user_id, session_id)
            if (entry.memify_metadata or {}).get(applied_key) is not True
            and (entry.feedback_score is not None or entry.qa_id in implicit_ids)
        ]

    async def get_qa_entries_since(
        self, user_id: str, session_id: str, since: datetime, lead_in: int = 0
    ) -> list[SessionQAEntry]:
        """
        Retrieve the Q/A entries stored at or after ``since``, oldest first, preceded
        by the ``lead_in`` entries stored just before it.

        This default reads the whole session and filters on each entry's ``time``;
        a backend that stores the time as a column overrides it with a query, so a
        long session is not read in full on every call.
        """
        entries = await self.get_all_qa_entries(user_id, session_id)
        first = next(
            (index for index, entry in enumerate(entries) if qa_entry_time(entry) >= since),
            len(entries),
        )
        return entries[max(first - lead_in, 0) :]

    @abstractmethod
    async def get_qa_entries_by_ids(
        self,
        user_id: str,
        session_id: str,
        qa_ids: list[str],
    ) -> list[SessionQAEntry]:
        """
        Retrieve Q/A/context triplets matching qa_ids for the given session.
        Results are returned in chronological order.
        """

    @abstractmethod
    async def update_qa_entry(
        self,
        user_id: str,
        session_id: str,
        qa_id: str,
        question: str | None = None,
        context: str | None = None,
        answer: str | None = None,
        feedback_text: str | None = None,
        feedback_score: int | None = None,
        used_graph_element_ids: dict | None = None,
        memify_metadata: dict | None = None,
        used_session_context_ids: list | None = None,
    ) -> bool:
        """
        Update a QA entry by qa_id. Same QA fields as create_qa_entry.
        Only passed fields are updated; None/default preserves existing values.
        Returns True if updated, False if qa_id not found.
        """

    @abstractmethod
    async def delete_feedback(self, user_id: str, session_id: str, qa_id: str) -> bool:
        """
        Set feedback_text and feedback_score to None for a QA entry (clears feedback).
        Returns True if updated, False if qa_id not found.
        """

    @abstractmethod
    async def delete_qa_entry(self, user_id: str, session_id: str, qa_id: str) -> bool:
        """
        Delete a single QA entry by qa_id.
        Returns True if deleted, False if qa_id not found.
        """

    @abstractmethod
    async def delete_session(self, user_id: str, session_id: str) -> bool:
        """
        Delete the entire session and all its QA entries.
        Returns True if deleted, False if session did not exist.
        """

    @abstractmethod
    async def list_session_ids(self, user_id: str) -> list[str]:
        """
        Return every session id the user has stored content for (QA entries,
        agent traces or session context), in no particular order.
        """

    async def delete_sessions(self, sessions: list[tuple[str, str]]) -> list[bool]:
        """
        Delete each (user id, session id) pair whole: QA entries, agent traces
        and session context. One flag per pair, True if any of its data existed.

        Non-abstract so external adapters keep working: the default deletes one
        session at a time; the in-tree adapters delete in a few round trips.
        """
        existed = []
        for user_id, session_id in sessions:
            context_existed = await self.delete_session_context(user_id, session_id)
            session_existed = await self.delete_session(user_id, session_id)
            existed.append(context_existed or session_existed)
        return existed

    async def get_value(self, key: str) -> str | None:
        """
        Retrieve a raw string value stored under the given key, or None if absent/expired.

        Used for session-scoped key/value payloads and other small cache values.
        Adapters that do not support generic key/value storage may leave this
        unimplemented.
        """
        raise NotImplementedError("This cache adapter does not support key/value storage.")

    async def set_value(self, key: str, value: str, ttl: int | None = None) -> None:
        """
        Store a raw string value under the given key, optionally expiring after ttl seconds.

        Used for session-scoped key/value payloads and other small cache values.
        Adapters that do not support generic key/value storage may leave this
        unimplemented.
        """
        raise NotImplementedError("This cache adapter does not support key/value storage.")

    async def delete_value(self, key: str) -> None:
        """
        Delete the value stored under the given key, if present.

        Used for session-scoped key/value payloads and other small cache values.
        Adapters that do not support generic key/value storage may leave this
        unimplemented.
        """
        raise NotImplementedError("This cache adapter does not support key/value storage.")

    async def delete_values(self, keys: list[str]) -> None:
        """
        Delete the values stored under the given keys, those present.

        The default deletes one key at a time with ``delete_value``.
        """
        for key in keys:
            await self.delete_value(key)

    @abstractmethod
    async def append_agent_trace_step(
        self,
        user_id: str,
        session_id: str,
        trace_id: str,
        origin_function: str,
        status: str,
        memory_query: str = "",
        memory_context: str = "",
        method_params: dict | None = None,
        method_return_value=None,
        error_message: str = "",
        session_feedback: str = "",
        time: str | None = None,
    ) -> None:
        """
        Append one agent trace step to the session-scoped trace list. ``time`` is the
        step's event time (ISO-8601, aware); None means the store time.
        """

    @abstractmethod
    async def get_agent_trace_session(
        self,
        user_id: str,
        session_id: str,
        last_n: int | None = None,
        start: int | None = None,
        end: int | None = None,
    ) -> list[SessionAgentTraceEntry]:
        """
        Retrieve agent trace steps for the given session: the last ``last_n``, or the
        steps at positions ``start`` to ``end`` (exclusive, oldest first), or all.

        Positions count live steps only, as ``get_agent_trace_count`` does. A range is
        read by position because a tail read shifts when steps are appended after the
        count; ``last_n`` is for showing the newest steps. ``SessionManager`` checks
        the arguments (``start`` and ``end`` together, ``0 <= start < end``, not with
        ``last_n``); adapters assume they hold.

        Results are in chronological order. Implementations must return an empty
        list when no entries exist or when last_n <= 0, never None.
        """

    @abstractmethod
    async def get_agent_trace_feedback(
        self, user_id: str, session_id: str, last_n: int | None = None
    ) -> list[str]:
        """
        Retrieve per-step feedback strings for the given trace session in
        chronological order. Implementations must return an empty list when no
        entries exist and when last_n <= 0.
        """

    @abstractmethod
    async def get_agent_trace_count(self, user_id: str, session_id: str) -> int:
        """
        Retrieve the number of trace steps stored for the given trace session.
        """

    @abstractmethod
    async def create_session_context_entry(
        self, user_id: str, session_id: str, entry_dump: dict
    ) -> None:
        """
        Append one session-context entry (a plain dict carrying a "kind" field) to the
        session-scoped context list. Entries are validated by the caller; the interface
        stays dict-based to avoid importing session-layer models.
        """

    @abstractmethod
    async def get_session_context_entries(self, user_id: str, session_id: str) -> list[dict]:
        """
        Retrieve all stored session-context entries (both "context" and "feedback" kinds).
        """

    @abstractmethod
    async def update_session_context_entry(
        self, user_id: str, session_id: str, entry_id: str, merge: dict
    ) -> bool:
        """
        Shallow-merge updates into the session-context entry matching entry["id"].
        Returns True if updated, False if entry_id not found.
        """

    @abstractmethod
    async def delete_session_context(self, user_id: str, session_id: str) -> bool:
        """
        Delete the entire session-context list for the given session.
        Returns True if any context data existed, False otherwise.
        """

    async def delete_session_context_entry(
        self, user_id: str, session_id: str, entry_id: str
    ) -> bool:
        """
        Delete a single session-context entry by its ``id`` field.
        Returns True if deleted, False if entry_id not found.

        Non-abstract so external adapters keep working: the default rebuilds
        the list through the existing primitives (read all, drop the entire
        list, re-create survivors). Adapters should override with an atomic
        implementation.
        """
        entries = await self.get_session_context_entries(user_id, session_id)
        surviving = [entry for entry in entries if entry.get("id") != entry_id]
        if len(surviving) == len(entries):
            return False
        await self.delete_session_context(user_id, session_id)
        for entry in surviving:
            await self.create_session_context_entry(user_id, session_id, entry)
        return True

    @abstractmethod
    async def prune(self) -> None:
        """
        Delete the entire cache (flush Redis db or delete FS cache directory).
        In Cognee, prune means wiping the whole cache storage.
        """

    @abstractmethod
    async def close(self):
        """
        Gracefully close any async connections.
        """

    @abstractmethod
    async def log_usage(
        self,
        user_id: str,
        log_entry: dict,
        ttl: int | None = 604800,
    ):
        """
        Log usage information (API endpoint calls, MCP tool invocations) to cache.

        Args:
            user_id: The user ID.
            log_entry: Dictionary containing usage log information.
            ttl: Optional time-to-live (seconds). If provided, the log list expires after this time.

        Raises:
            CacheConnectionError: If cache connection fails or times out.
        """

    @abstractmethod
    async def get_usage_logs(self, user_id: str, limit: int = 100):
        """
        Retrieve usage logs for a given user.

        Args:
            user_id: The user ID.
            limit: Maximum number of logs to retrieve (default: 100).

        Returns:
            List of usage log entries, most recent first.
        """
