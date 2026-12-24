"""Engine-agnostic SQL cache adapter (Postgres via asyncpg, SQLite via aiosqlite, Turso via pyturso)."""

import asyncio
import json
import time
import uuid
from datetime import datetime, timedelta, timezone
from hashlib import sha256

from pydantic import ValidationError
from sqlalchemy import (
    Integer,
    NullPool,
    cast,
    create_engine,
    delete,
    event,
    func,
    insert,
    literal,
    or_,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from cognee.infrastructure.databases.cache.cache_db_interface import CacheDBInterface
from cognee.infrastructure.databases.cache.models import SessionAgentTraceEntry, SessionQAEntry
from cognee.infrastructure.databases.exceptions.exceptions import (
    CacheConnectionError,
    SessionQAEntryValidationError,
    SharedLadybugLockRequiresRedisError,
)
from cognee.infrastructure.databases.postgres.deadlock import is_deadlock
from cognee.infrastructure.databases.relational import get_relational_config
from cognee.infrastructure.databases.relational.sqlalchemy.SqlAlchemyAdapter import (
    DEFAULT_POOL_TIMEOUT,
)
from cognee.modules.storage.utils import JSONEncoder
from cognee.shared.logging_utils import get_logger

from .tables import (
    CAPTURE_RECEIPT_RETENTION_DAYS,
    cache_capture_receipts,
    cache_kv,
    cache_metadata,
    cache_qa_entries,
    cache_session_context,
    cache_trace_entries,
    cache_usage_logs,
)

logger = get_logger("SqlCacheAdapter")

# Attempts for write transactions that can deadlock under concurrent workers.
_DEADLOCK_ATTEMPTS = 3

# Advisory-lock id guarding the throttled global TTL sweep on Postgres.
_PURGE_LOCK_ID = int.from_bytes(sha256(b"cognee_cache_ttl_sweep").digest()[:8], "big", signed=True)

# Fraction of the TTL window a row's expiry may lag behind the freshest write
# before a sliding-TTL UPDATE re-stamps it. The slide is Redis EXPIRE parity,
# but Redis EXPIRE is O(1) metadata on one key while the naive SQL translation
# rewrites every session row per write — quadratic total write cost, and on the
# SQLite WAL ~15,400x write amplification in a long agent session (issue #4393).
# Skipping rows that are less than (fraction * ttl) stale bounds each row to at
# most one re-stamp per slack window; rows then expire between (1 - fraction)
# and 1.0 of the TTL after the session's last write.
_TTL_REFRESH_FRACTION = 0.05

# Ids per IN list in a batch delete, under every backend's bind-parameter cap.
_IDS_PER_STATEMENT = 500

_SESSION_TABLES = (cache_qa_entries, cache_trace_entries, cache_session_context)


class _SqlAdvisoryLockHandle:
    """Handle returned by acquire_lock; owns one checked-out sync connection."""

    def __init__(self, connection, lock_id: int):
        self.connection = connection
        self.lock_id = lock_id
        self._released = False

    def release(self) -> None:
        """Unlock the advisory lock and return the connection to the pool."""
        if self._released:
            return
        self._released = True
        try:
            self.connection.execute(
                text("SELECT pg_advisory_unlock(:lock_id)"), {"lock_id": self.lock_id}
            )
        except Exception as error:
            logger.debug("Error releasing Postgres advisory lock: %s", error, exc_info=True)
        finally:
            try:
                self.connection.close()
            except Exception as error:
                logger.debug("Error closing advisory lock connection: %s", error, exc_info=True)


class SqlCacheAdapter(CacheDBInterface):
    """SQL-backed cache adapter for session QA, trace, usage-log, and KV storage.

    Runs on any SQLAlchemy async URL — production Postgres (``postgresql+asyncpg``),
    serverless SQLite (``sqlite+aiosqlite``) and the Turso rewrite engine
    (``sqlite+cognee_turso``) share the same code paths; Postgres extras
    (``FOR UPDATE``, advisory locks) degrade gracefully on the SQLite-family engines.

    Note: the factory caches one adapter per ``lock_key`` (Ladybug per-db lock_key
    instantiation pattern), so several instances may share one database.
    """

    def __init__(
        self,
        connection_string: str,
        lock_key: str = "default_lock",
        log_key: str = "usage_logs",
        session_ttl_seconds: int | None = 604800,
        agentic_lock_expire: int = 240,
        agentic_lock_timeout: int = 300,
        purge_interval_seconds: int = 900,
    ):
        """Create the async engine lazily-validated on first use (no eager connect)."""
        super().__init__(host="", port=0, lock_key=lock_key, log_key=log_key)

        self.db_uri = connection_string
        self.session_ttl_seconds = session_ttl_seconds
        self.agentic_lock_expire = agentic_lock_expire
        self.agentic_lock_timeout = agentic_lock_timeout
        self.purge_interval_seconds = purge_interval_seconds

        try:
            url = make_url(connection_string)
            self._is_postgres = url.get_backend_name() == "postgresql"

            is_sqlite = url.get_backend_name() == "sqlite"
            # Turso uses the sqlite dialect through cognee's own driver; it needs its
            # PRAGMAs and connect args. The journal mode is pinned to wal: a cache
            # write that hit an mvcc write-write conflict would be lost, not retried.
            is_turso = url.get_driver_name() == "cognee_turso"
            turso_config = None
            if is_turso:
                from cognee.infrastructure.databases.turso import get_turso_config

                turso_config = get_turso_config().wal_only()

            relational_config = get_relational_config()
            pool_args: dict = (
                dict(relational_config.pool_args) if relational_config.pool_args else {}
            )
            # POOL_ARGS is shared configuration: the relational adapter accepts
            # "nullpool" as a string and normalizes it to the pool class, so the
            # same value must work here — SQLAlchemy itself needs the class.
            if pool_args.get("poolclass", "").lower() == "nullpool":
                pool_args["poolclass"] = NullPool
            elif not is_sqlite:
                # The Postgres cache waits for a pooled connection as long as cognee's
                # other Postgres pools do.
                pool_args.setdefault("pool_timeout", DEFAULT_POOL_TIMEOUT)
            if is_sqlite:
                # Concurrency tuning: wait out writer locks instead of failing
                # with SQLITE_BUSY when several processes share one cache.db.
                connect_args = dict(pool_args.pop("connect_args", None) or {})
                connect_args.setdefault("timeout", 30)
                if is_turso:
                    from cognee.infrastructure.databases.turso import connect_args_for_mode

                    connect_args.update(connect_args_for_mode(turso_config))
                pool_args["connect_args"] = connect_args

            self.engine = create_async_engine(
                connection_string,
                json_serializer=lambda obj: json.dumps(obj, cls=JSONEncoder),
                **pool_args,
            )
            if is_turso:
                from cognee.infrastructure.databases.turso import configure_engine

                configure_engine(self.engine, config=turso_config)
            elif is_sqlite:

                @event.listens_for(self.engine.sync_engine, "connect")
                def _set_sqlite_pragmas(dbapi_connection, connection_record):
                    cursor = dbapi_connection.cursor()
                    cursor.execute("PRAGMA journal_mode=WAL")
                    cursor.execute("PRAGMA busy_timeout=30000")
                    cursor.close()

            self.sessionmaker = async_sessionmaker(bind=self.engine, expire_on_commit=False)
        except ModuleNotFoundError as error:
            raise CacheConnectionError(
                "SQL cache backend driver is not installed "
                "(CACHE_BACKEND=postgres requires cognee[postgres], "
                "CACHE_BACKEND=turso requires cognee[turso]): " + str(error)
            ) from error
        except Exception as error:
            raise CacheConnectionError(
                f"Failed to initialize SQL cache engine for {connection_string}: {error}"
            ) from error

        self._sync_lock_engine = None
        self._initialized = False
        self._init_lock = asyncio.Lock()
        self._last_purge = 0.0

    # --------------------------------------------------------------------- #
    # Initialization / shared helpers
    # --------------------------------------------------------------------- #

    async def _ensure_initialized(self) -> None:
        """Create cache tables on first use; wrap first-connect failures."""
        if self._initialized:
            return
        async with self._init_lock:
            if self._initialized:
                return
            try:
                async with self.engine.begin() as connection:
                    await connection.run_sync(cache_metadata.create_all, checkfirst=True)
                    # create_all skips indexes for pre-existing tables. Upgrade
                    # installations that already have capture receipts as well.
                    for index in cache_capture_receipts.indexes:
                        await connection.run_sync(
                            lambda conn, idx=index: idx.create(conn, checkfirst=True)
                        )
            except Exception as error:
                error_msg = f"Failed to connect to SQL cache database: {error}"
                logger.error(error_msg)
                raise CacheConnectionError(error_msg) from error
            self._initialized = True

    @staticmethod
    def _now() -> datetime:
        """Current UTC time, timezone-aware (used for all expiry math)."""
        return datetime.now(timezone.utc)

    def _ttl_enabled(self) -> bool:
        """Whether session-scoped sliding TTL is active."""
        return bool(self.session_ttl_seconds and self.session_ttl_seconds > 0)

    def _session_expiry(self) -> datetime | None:
        """Expiry timestamp for session-scoped rows, or None when TTL is disabled."""
        if not self._ttl_enabled():
            return None
        return self._now() + timedelta(seconds=self.session_ttl_seconds)

    def _not_expired(self, table):
        """Read-time expiry filter shared by every SELECT."""
        return or_(table.c.expires_at.is_(None), table.c.expires_at > self._now())

    def _session_filter(self, table, user_id: str, session_id: str):
        """WHERE clause for one session's rows (StringKey columns stringify the binds)."""
        return (table.c.user_id == user_id) & (table.c.session_id == session_id)

    async def _lock_session_writes(self, session, table, user_id: str, session_id: str) -> None:
        """Serialize same-session write transactions on Postgres.

        Session writes end with the sliding-TTL UPDATE over all of the session's
        rows while already holding row locks taken earlier in the transaction
        (a FOR UPDATE read or a fresh insert), so two concurrent writers acquire
        row locks in opposite orders and deadlock. One transaction-scoped
        advisory lock per (table, user, session) makes them queue instead; it
        auto-releases at COMMIT/ROLLBACK. No-op on SQLite (single-writer lock).
        """
        if not self._is_postgres:
            return
        lock_id = int.from_bytes(
            sha256(f"{table.name}:{user_id}:{session_id}".encode()).digest()[:8],
            "big",
            signed=True,
        )
        await session.execute(text("SELECT pg_advisory_xact_lock(:lock_id)"), {"lock_id": lock_id})

    async def _refresh_session_ttl(self, session, table, user_id: str, session_id: str) -> None:
        """Slide the session's expiry forward (Redis EXPIRE-on-write parity), lazily.

        Only rows whose expiry lags the new target by more than the slack
        window (_TTL_REFRESH_FRACTION of the TTL) are re-stamped, so a write
        costs roughly its own bytes instead of rewriting the whole session
        (see _TTL_REFRESH_FRACTION for the amplification math). NULL-expiry
        rows (written while TTL was disabled) are stamped too, matching the
        eager slide's behavior.
        """
        if not self._ttl_enabled():
            return
        new_expiry = self._session_expiry()
        cutoff = new_expiry - timedelta(seconds=self.session_ttl_seconds * _TTL_REFRESH_FRACTION)
        await session.execute(
            update(table)
            .where(
                self._session_filter(table, user_id, session_id),
                or_(table.c.expires_at.is_(None), table.c.expires_at < cutoff),
            )
            .values(expires_at=new_expiry)
        )

    async def _purge_session_expired(self, session, table, user_id: str, session_id: str) -> None:
        """Scoped lazy purge: drop this session's already-expired rows on write."""
        await session.execute(
            delete(table).where(
                self._session_filter(table, user_id, session_id),
                table.c.expires_at.isnot(None),
                table.c.expires_at <= self._now(),
            )
        )

    async def _maybe_purge_expired(self) -> None:
        """Throttled global TTL sweep — at most once per purge_interval_seconds.

        Guarded by a transaction-scoped Postgres advisory lock so concurrent
        workers don't stampede; it auto-releases at COMMIT/ROLLBACK (even when
        the transaction aborts) so it can never leak on a pooled connection.
        The guard is skipped on SQLite. Failures are swallowed: correctness
        never depends on purging (reads filter on expires_at).
        """
        if self.purge_interval_seconds <= 0:
            return
        now = time.monotonic()
        if self._last_purge and (now - self._last_purge) < self.purge_interval_seconds:
            return
        self._last_purge = now

        try:
            async with self.sessionmaker() as session, session.begin():
                acquired = True
                if self._is_postgres:
                    acquired = (
                        await session.execute(
                            text("SELECT pg_try_advisory_xact_lock(:lock_id)"),
                            {"lock_id": _PURGE_LOCK_ID},
                        )
                    ).scalar()
                if not acquired:
                    return
                cutoff = self._now()
                for table in (
                    cache_qa_entries,
                    cache_trace_entries,
                    cache_session_context,
                    cache_usage_logs,
                    cache_kv,
                ):
                    await session.execute(
                        delete(table).where(
                            table.c.expires_at.isnot(None), table.c.expires_at <= cutoff
                        )
                    )
                await session.execute(
                    delete(cache_capture_receipts).where(
                        cache_capture_receipts.c.created_at
                        < cutoff - timedelta(days=CAPTURE_RECEIPT_RETENTION_DAYS),
                        cache_capture_receipts.c.index_lease_until <= time.time(),
                    )
                )
        except Exception as error:
            logger.debug(
                "SQL cache TTL sweep failed (will retry next interval): %s", error, exc_info=True
            )

    @staticmethod
    def _build_qa_entry_dump(
        question: str,
        context: str,
        answer: str,
        qa_id: str | None = None,
        feedback_text: str | None = None,
        feedback_score: int | None = None,
        used_graph_element_ids: dict | None = None,
        memify_metadata: dict | None = None,
        used_session_context_ids: list | None = None,
        time: str | None = None,
        prompt_time: str | None = None,
    ) -> dict:
        """Serialize one QA entry into the normalized cache payload shape."""
        entry = SessionQAEntry(
            time=time or datetime.now(timezone.utc).isoformat(),
            question=question,
            context=context,
            answer=answer,
            qa_id=qa_id or str(uuid.uuid4()),
            prompt_time=prompt_time or "",
            feedback_text=feedback_text,
            feedback_score=feedback_score,
            used_graph_element_ids=used_graph_element_ids,
            memify_metadata=memify_metadata,
            used_session_context_ids=used_session_context_ids,
        )
        return entry.model_dump()

    @staticmethod
    def _build_agent_trace_entry_dump(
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
    ) -> dict:
        """Serialize one agent-trace step into the normalized cache payload shape."""
        entry = SessionAgentTraceEntry(
            trace_id=trace_id,
            origin_function=origin_function,
            status=status,
            memory_query=memory_query,
            memory_context=memory_context,
            method_params=method_params or {},
            method_return_value=method_return_value,
            error_message=error_message,
            session_feedback=session_feedback,
            time=time or datetime.now(timezone.utc).isoformat(),
        )
        return entry.model_dump()

    @staticmethod
    def _merge_entry_update(
        entry: dict,
        question: str | None = None,
        context: str | None = None,
        answer: str | None = None,
        feedback_text: str | None = None,
        feedback_score: int | None = None,
        used_graph_element_ids: dict | None = None,
        memify_metadata: dict | None = None,
        used_session_context_ids: list | None = None,
    ) -> dict:
        """Merge partial QA updates into an existing payload; None preserves values."""
        merged = {**entry}
        if question is not None:
            merged["question"] = question
        if context is not None:
            merged["context"] = context
        if answer is not None:
            merged["answer"] = answer
        if feedback_text is not None:
            merged["feedback_text"] = feedback_text
        if feedback_score is not None:
            merged["feedback_score"] = feedback_score
        if used_graph_element_ids is not None:
            merged["used_graph_element_ids"] = used_graph_element_ids
        if used_session_context_ids is not None:
            merged["used_session_context_ids"] = used_session_context_ids
        if memify_metadata is not None:
            existing_metadata = merged.get("memify_metadata")
            if isinstance(existing_metadata, dict):
                merged["memify_metadata"] = {**existing_metadata, **memify_metadata}
            else:
                merged["memify_metadata"] = memify_metadata
        return merged

    @staticmethod
    def _merge_entry_clear_feedback(entry: dict) -> dict:
        """Return a copy of the entry with feedback fields cleared."""
        return {**entry, "feedback_text": None, "feedback_score": None}

    @staticmethod
    def _validate_entry_dict(entry_dict: dict) -> dict:
        """Validate one serialized QA entry and return its normalized dump."""
        try:
            return SessionQAEntry.model_validate(entry_dict).model_dump()
        except ValidationError as error:
            raise SessionQAEntryValidationError(
                message=f"Session QA entry validation failed: {error!s}"
            ) from error

    # --------------------------------------------------------------------- #
    # Locks (sync — called via asyncio.to_thread by the Ladybug graph adapter)
    # --------------------------------------------------------------------- #

    def _get_sync_lock_engine(self):
        """Lazy sync engine (psycopg2, pool_size=2) used only for advisory locks."""
        if self._sync_lock_engine is None:
            sync_url = make_url(self.db_uri).set(drivername="postgresql+psycopg2")
            self._sync_lock_engine = create_engine(
                sync_url, pool_size=2, isolation_level="AUTOCOMMIT"
            )
        return self._sync_lock_engine

    def acquire_lock(self):
        """Acquire a Postgres advisory lock keyed by lock_key. (Sync because of Ladybug)

        Returns a handle owning the checked-out connection; the lock lives for the
        connection's lifetime (released on release_lock or connection death — no
        Redis-style auto-expiry watchdog). Raises RuntimeError on timeout and
        SharedLadybugLockRequiresRedisError on non-Postgres URLs.
        """
        if not self._is_postgres:
            logger.error("Shared Ladybug lock requires Redis or Postgres cache backend.")
            raise SharedLadybugLockRequiresRedisError()

        lock_id = int.from_bytes(sha256(self.lock_key.encode()).digest()[:8], "big", signed=True)
        deadline = time.monotonic() + self.agentic_lock_timeout

        connection = self._get_sync_lock_engine().connect()
        try:
            while True:
                acquired = connection.execute(
                    text("SELECT pg_try_advisory_lock(:lock_id)"), {"lock_id": lock_id}
                ).scalar()
                if acquired:
                    handle = _SqlAdvisoryLockHandle(connection, lock_id)
                    self.lock = handle
                    return handle
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Could not acquire Postgres advisory lock: {self.lock_key}")
                time.sleep(0.1)
        except BaseException:
            try:
                connection.close()
            except Exception as error:
                logger.debug("Error closing advisory lock connection: %s", error, exc_info=True)
            raise

    def release_lock(self, lock=None):
        """Release the passed advisory-lock handle, if held. (Sync because of Ladybug)"""
        if not self._is_postgres:
            logger.error("Shared Ladybug lock requires Redis or Postgres cache backend.")
            raise SharedLadybugLockRequiresRedisError()

        handle = lock if lock is not None else self.lock
        if handle is None:
            return
        try:
            handle.release()
        except Exception as error:
            logger.debug("Error releasing Postgres advisory lock: %s", error, exc_info=True)
        finally:
            if handle is self.lock:
                self.lock = None

    # --------------------------------------------------------------------- #
    # QA entries
    # --------------------------------------------------------------------- #

    async def create_qa_entry(
        self,
        user_id: str,
        session_id: str,
        question: str,
        context: str,
        answer: str,
        qa_id: str | None = None,
        feedback_text: str | None = None,
        feedback_score: int | None = None,
        used_graph_element_ids: dict | None = None,
        memify_metadata: dict | None = None,
        used_session_context_ids: list | None = None,
        time: str | None = None,
        prompt_time: str | None = None,
    ) -> None:
        """Append one QA entry to the session. Creates the session if it doesn't exist."""
        await self._ensure_initialized()
        try:
            qa_entry = self._build_qa_entry_dump(
                question,
                context,
                answer,
                qa_id,
                feedback_text,
                feedback_score,
                used_graph_element_ids=used_graph_element_ids,
                memify_metadata=memify_metadata,
                used_session_context_ids=used_session_context_ids,
                time=time,
                prompt_time=prompt_time,
            )
            async with self.sessionmaker() as session, session.begin():
                await self._lock_session_writes(session, cache_qa_entries, user_id, session_id)
                await self._purge_session_expired(session, cache_qa_entries, user_id, session_id)
                await session.execute(
                    insert(cache_qa_entries).values(
                        user_id=user_id,
                        session_id=session_id,
                        qa_id=qa_entry["qa_id"],
                        payload=qa_entry,
                        # The same instant as the payload's ``time``, so a time filter
                        # on the column agrees with one on the payload.
                        created_at=datetime.fromisoformat(qa_entry["time"]),
                        expires_at=self._session_expiry(),
                    )
                )
                await self._refresh_session_ttl(session, cache_qa_entries, user_id, session_id)
        except Exception as error:
            error_msg = f"Unexpected error while adding Q&A to SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error
        await self._maybe_purge_expired()

    async def get_latest_qa_entries(
        self, user_id: str, session_id: str, last_n: int = 5
    ) -> list[SessionQAEntry]:
        """Return the most recent QA entries (chronological); [] when none, for all last_n."""
        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session:
                result = await session.execute(
                    select(cache_qa_entries.c.payload)
                    .where(
                        self._session_filter(cache_qa_entries, user_id, session_id),
                        self._not_expired(cache_qa_entries),
                    )
                    .order_by(cache_qa_entries.c.seq.desc())
                    .limit(last_n)
                )
                rows = result.scalars().all()
            return [SessionQAEntry.model_validate(payload) for payload in reversed(rows)]
        except Exception as error:
            error_msg = f"Unexpected error while reading Q&A from SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    async def get_all_qa_entries(self, user_id: str, session_id: str) -> list[SessionQAEntry]:
        """Return all QA entries stored for the given session, oldest first."""
        return await self._read_qa_query(
            select(cache_qa_entries.c.payload)
            .where(
                self._session_filter(cache_qa_entries, user_id, session_id),
                self._not_expired(cache_qa_entries),
            )
            .order_by(cache_qa_entries.c.seq.asc())
        )

    async def get_qa_count(self, user_id: str, session_id: str) -> int:
        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session:
                result = await session.execute(
                    select(func.count())
                    .select_from(cache_qa_entries)
                    .where(
                        self._session_filter(cache_qa_entries, user_id, session_id),
                        self._not_expired(cache_qa_entries),
                    )
                )
                return result.scalar_one()
        except Exception as error:
            raise CacheConnectionError(f"Could not count session QAs: {error}") from error

    async def get_qa_entries_range(
        self, user_id: str, session_id: str, start: int, end: int
    ) -> list[SessionQAEntry]:
        return await self._read_qa_query(
            select(cache_qa_entries.c.payload)
            .where(
                self._session_filter(cache_qa_entries, user_id, session_id),
                self._not_expired(cache_qa_entries),
            )
            .order_by(cache_qa_entries.c.seq.asc())
            .offset(start)
            .limit(end - start)
        )

    async def get_unapplied_feedback_entries(
        self, user_id: str, session_id: str, applied_key: str, implicit_qa_ids: list[str]
    ) -> list[SessionQAEntry]:
        payload = cache_qa_entries.c.payload
        # SQL NULL covers missing metadata as well as a JSON null. Only the
        # fully-applied flag excludes a row; partial element IDs remain intact.
        applied = (
            payload["memify_metadata"][applied_key] == cast(literal("true"), JSONB)
            if self._is_postgres
            else func.json_type(payload, '$."memify_metadata".' + json.dumps(applied_key)) == "true"
        )
        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session:
                query = select(cache_qa_entries.c.seq, payload).where(
                    self._session_filter(cache_qa_entries, user_id, session_id),
                    self._not_expired(cache_qa_entries),
                    applied.is_not(True),
                )
                score = payload["feedback_score"].as_integer()
                rows = list((await session.execute(query.where(score.is_not(None)))).all())
                # Explicit ratings take precedence. Read implicit-only rows in
                # bounded IN lists so a long session cannot exhaust the driver's
                # bind-parameter limit. The existing batch size drops no IDs.
                implicit_ids = list(dict.fromkeys(implicit_qa_ids))
                for start in range(0, len(implicit_ids), _IDS_PER_STATEMENT):
                    result = await session.execute(
                        query.where(
                            score.is_(None),
                            cache_qa_entries.c.qa_id.in_(
                                implicit_ids[start : start + _IDS_PER_STATEMENT]
                            ),
                        )
                    )
                    rows.extend(result.all())
            return [
                SessionQAEntry.model_validate(row.payload)
                for row in sorted(rows, key=lambda row: row.seq)
            ]
        except Exception as error:
            raise CacheConnectionError(f"Could not read session feedback: {error}") from error

    async def _read_qa_query(self, query) -> list[SessionQAEntry]:
        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session:
                result = await session.execute(query)
                rows = result.scalars().all()
            return [SessionQAEntry.model_validate(payload) for payload in rows]
        except Exception as error:
            error_msg = f"Unexpected error while reading Q&A from SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    async def get_qa_entries_since(
        self, user_id: str, session_id: str, since: datetime, lead_in: int = 0
    ) -> list[SessionQAEntry]:
        """Filter on the ``created_at`` column, so only the wanted rows are read."""
        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session:
                scoped = select(cache_qa_entries.c.payload).where(
                    self._session_filter(cache_qa_entries, user_id, session_id),
                    self._not_expired(cache_qa_entries),
                )
                result = await session.execute(
                    scoped.where(cache_qa_entries.c.created_at >= since).order_by(
                        cache_qa_entries.c.seq.asc()
                    )
                )
                rows = list(result.scalars().all())
                if lead_in:
                    result = await session.execute(
                        scoped.where(cache_qa_entries.c.created_at < since)
                        .order_by(cache_qa_entries.c.seq.desc())
                        .limit(lead_in)
                    )
                    rows = list(reversed(result.scalars().all())) + rows
            return [SessionQAEntry.model_validate(payload) for payload in rows]
        except Exception as error:
            error_msg = f"Unexpected error while reading Q&A from SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    async def get_qa_entries_by_ids(
        self,
        user_id: str,
        session_id: str,
        qa_ids: list[str],
    ) -> list[SessionQAEntry]:
        """Return matching QA entries for the given session, oldest first."""
        if not qa_ids:
            return []

        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session:
                result = await session.execute(
                    select(cache_qa_entries.c.payload)
                    .where(
                        self._session_filter(cache_qa_entries, user_id, session_id),
                        cache_qa_entries.c.qa_id.in_(qa_ids),
                        self._not_expired(cache_qa_entries),
                    )
                    .order_by(cache_qa_entries.c.seq.asc())
                )
                rows = result.scalars().all()
            return [SessionQAEntry.model_validate(payload) for payload in rows]
        except Exception as error:
            error_msg = f"Unexpected error while reading Q&A by ids from SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    async def _update_qa_payload(self, user_id: str, session_id: str, qa_id: str, merge_fn) -> bool:
        """Shared FOR UPDATE read-merge-write transaction for QA updates."""
        attempt = 0
        while True:
            try:
                async with self.sessionmaker() as session, session.begin():
                    await self._lock_session_writes(session, cache_qa_entries, user_id, session_id)
                    result = await session.execute(
                        select(cache_qa_entries.c.payload)
                        .where(
                            self._session_filter(cache_qa_entries, user_id, session_id),
                            cache_qa_entries.c.qa_id == qa_id,
                            self._not_expired(cache_qa_entries),
                        )
                        .with_for_update()
                    )
                    payload = result.scalar_one_or_none()
                    if payload is None:
                        return False
                    validated = self._validate_entry_dict(merge_fn(dict(payload)))
                    await session.execute(
                        update(cache_qa_entries)
                        .where(
                            self._session_filter(cache_qa_entries, user_id, session_id),
                            cache_qa_entries.c.qa_id == qa_id,
                        )
                        .values(payload=validated)
                    )
                    await self._refresh_session_ttl(session, cache_qa_entries, user_id, session_id)
                    return True
            except DBAPIError as error:
                attempt += 1
                if is_deadlock(error) and attempt < _DEADLOCK_ATTEMPTS:
                    await asyncio.sleep(0.05 * (2**attempt))
                    continue
                raise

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
        Only passed fields are updated; None preserves existing values.
        Returns True if updated, False if qa_id not found.
        """
        await self._ensure_initialized()
        try:
            return await self._update_qa_payload(
                user_id,
                session_id,
                qa_id,
                lambda entry: self._merge_entry_update(
                    entry,
                    question,
                    context,
                    answer,
                    feedback_text,
                    feedback_score,
                    used_graph_element_ids=used_graph_element_ids,
                    memify_metadata=memify_metadata,
                    used_session_context_ids=used_session_context_ids,
                ),
            )
        except SessionQAEntryValidationError:
            raise
        except Exception as error:
            error_msg = f"Unexpected error while updating Q&A in SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    async def delete_feedback(self, user_id: str, session_id: str, qa_id: str) -> bool:
        """Set feedback_text and feedback_score to None for a QA entry."""
        await self._ensure_initialized()
        try:
            return await self._update_qa_payload(
                user_id, session_id, qa_id, self._merge_entry_clear_feedback
            )
        except SessionQAEntryValidationError:
            raise
        except Exception as error:
            error_msg = f"Unexpected error while clearing feedback in SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    async def delete_qa_entry(self, user_id: str, session_id: str, qa_id: str) -> bool:
        """
        Delete a single QA entry by qa_id (single atomic DELETE).
        Returns True if deleted, False if qa_id not found.
        """
        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session, session.begin():
                await self._lock_session_writes(session, cache_qa_entries, user_id, session_id)
                result = await session.execute(
                    delete(cache_qa_entries).where(
                        self._session_filter(cache_qa_entries, user_id, session_id),
                        cache_qa_entries.c.qa_id == qa_id,
                        self._not_expired(cache_qa_entries),
                    )
                )
                deleted = result.rowcount > 0
                if deleted:
                    await self._refresh_session_ttl(session, cache_qa_entries, user_id, session_id)
                return deleted
        except Exception as error:
            error_msg = f"Unexpected error while deleting Q&A from SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    async def delete_session(self, user_id: str, session_id: str) -> bool:
        """
        Delete the entire session (QA entries + agent traces).
        Returns True if any live session data existed, False otherwise.
        """
        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session, session.begin():
                deleted_rows = 0
                # Fixed acquisition order (matching the tuple below) so this
                # multi-table writer can never cycle with single-table writers.
                for table in (cache_qa_entries, cache_trace_entries, cache_session_context):
                    await self._lock_session_writes(session, table, user_id, session_id)
                for table in (cache_qa_entries, cache_trace_entries, cache_session_context):
                    # Expired rows are invisible — drop them first so they don't
                    # count toward "session existed".
                    await self._purge_session_expired(session, table, user_id, session_id)
                    result = await session.execute(
                        delete(table).where(self._session_filter(table, user_id, session_id))
                    )
                    deleted_rows += result.rowcount
                return deleted_rows > 0
        except Exception as error:
            error_msg = f"Unexpected error while deleting session from SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    async def delete_sessions(self, sessions: list[tuple[str, str]]) -> list[bool]:
        """Delete many sessions whole, one transaction per chunk of an owner's sessions.

        Each chunk takes the same per-session write locks as ``delete_session``,
        in table order and then session order, so it never cycles with another
        writer. A session existed if any of its rows was still live.
        """
        await self._ensure_initialized()
        owners: dict[str, list[str]] = {}
        for user_id, session_id in dict.fromkeys(sessions):
            owners.setdefault(user_id, []).append(session_id)
        existed: set[tuple[str, str]] = set()
        try:
            for user_id, session_ids in owners.items():
                session_ids.sort()
                for start in range(0, len(session_ids), _IDS_PER_STATEMENT):
                    chunk = session_ids[start : start + _IDS_PER_STATEMENT]
                    async with self.sessionmaker() as session, session.begin():
                        for table in _SESSION_TABLES:
                            for session_id in chunk:
                                await self._lock_session_writes(session, table, user_id, session_id)
                        now = self._now()
                        for table in _SESSION_TABLES:
                            scope = (table.c.user_id == user_id) & table.c.session_id.in_(chunk)
                            live = await session.execute(
                                select(table.c.session_id)
                                .where(
                                    scope,
                                    or_(table.c.expires_at.is_(None), table.c.expires_at > now),
                                )
                                .distinct()
                            )
                            existed.update((user_id, session_id) for session_id in live.scalars())
                            await session.execute(delete(table).where(scope))
        except Exception as error:
            error_msg = f"Unexpected error while deleting sessions from SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error
        return [pair in existed for pair in sessions]

    async def list_session_ids(self, user_id: str) -> list[str]:
        """Every session id with QA, trace or session-context rows for the user."""
        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session:
                session_ids: set[str] = set()
                for table in (cache_qa_entries, cache_trace_entries, cache_session_context):
                    rows = await session.execute(
                        select(table.c.session_id).where(table.c.user_id == user_id).distinct()
                    )
                    session_ids.update(rows.scalars())
                return list(session_ids)
        except Exception as error:
            error_msg = f"Unexpected error while listing sessions from SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    # --------------------------------------------------------------------- #
    # Agent traces
    # --------------------------------------------------------------------- #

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
        """Append one trace step to the stored trace list for this session."""
        await self._ensure_initialized()
        try:
            trace_entry = self._build_agent_trace_entry_dump(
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
            async with self.sessionmaker() as session, session.begin():
                await self._lock_session_writes(session, cache_trace_entries, user_id, session_id)
                await self._purge_session_expired(session, cache_trace_entries, user_id, session_id)
                await session.execute(
                    insert(cache_trace_entries).values(
                        user_id=user_id,
                        session_id=session_id,
                        payload=trace_entry,
                        expires_at=self._session_expiry(),
                    )
                )
                await self._refresh_session_ttl(session, cache_trace_entries, user_id, session_id)
        except Exception as error:
            error_msg = f"Unexpected error while appending agent trace step to SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error
        await self._maybe_purge_expired()

    async def get_agent_trace_session(
        self,
        user_id: str,
        session_id: str,
        last_n: int | None = None,
        start: int | None = None,
        end: int | None = None,
    ) -> list[SessionAgentTraceEntry]:
        """Retrieve stored trace steps for the given session (reads don't refresh TTL)."""
        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session:
                query = select(cache_trace_entries.c.payload).where(
                    self._session_filter(cache_trace_entries, user_id, session_id),
                    self._not_expired(cache_trace_entries),
                )
                if last_n is not None:
                    result = await session.execute(
                        query.order_by(cache_trace_entries.c.seq.desc()).limit(last_n)
                    )
                    rows = list(reversed(result.scalars().all()))
                elif start is not None:
                    result = await session.execute(
                        query.order_by(cache_trace_entries.c.seq.asc())
                        .offset(start)
                        .limit(end - start)
                    )
                    rows = result.scalars().all()
                else:
                    result = await session.execute(query.order_by(cache_trace_entries.c.seq.asc()))
                    rows = result.scalars().all()
            return [SessionAgentTraceEntry.model_validate(payload) for payload in rows]
        except Exception as error:
            error_msg = f"Unexpected error while reading agent trace from SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    async def get_agent_trace_feedback(
        self, user_id: str, session_id: str, last_n: int | None = None
    ) -> list[str]:
        """Retrieve ordered per-step feedback for the given trace session."""
        entries = await self.get_agent_trace_session(user_id, session_id, last_n=last_n)
        return [entry.session_feedback for entry in entries]

    async def get_agent_trace_count(self, user_id: str, session_id: str) -> int:
        """Return the number of stored trace steps for the given session."""
        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session:
                result = await session.execute(
                    select(func.count())
                    .select_from(cache_trace_entries)
                    .where(
                        self._session_filter(cache_trace_entries, user_id, session_id),
                        self._not_expired(cache_trace_entries),
                    )
                )
                return result.scalar_one()
        except Exception as error:
            error_msg = f"Unexpected error while counting agent trace steps in SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    # --------------------------------------------------------------------- #
    # Session context (active guidance: goals, rules, preferences, lessons)
    # --------------------------------------------------------------------- #

    async def create_session_context_entry(
        self, user_id: str, session_id: str, entry_dump: dict
    ) -> None:
        """Create or replace one session-context entry (kind-discriminated dict).

        The caller validates the payload; we only promote its ``id`` to the
        ``entry_id`` column so updates can target a single row directly. Writes
        upsert on (user_id, session_id, entry_id) — last writer wins — so racing
        update-then-create flows (e.g. the session persist watermark) converge
        on a single row instead of accumulating duplicates.
        """
        await self._ensure_initialized()
        # Redis/FS append regardless of "id" (an id-less entry is simply never
        # targetable by update). Mirror that: fall back to a synthetic entry_id
        # only to satisfy the NOT NULL column; the stored payload is untouched.
        entry_id = entry_dump.get("id") or str(uuid.uuid4())
        insert_into = pg_insert if self._is_postgres else sqlite_insert
        statement = insert_into(cache_session_context).values(
            user_id=user_id,
            session_id=session_id,
            entry_id=entry_id,
            payload=entry_dump,
            expires_at=self._session_expiry(),
        )
        try:
            async with self.sessionmaker() as session, session.begin():
                await self._lock_session_writes(session, cache_session_context, user_id, session_id)
                await self._purge_session_expired(
                    session, cache_session_context, user_id, session_id
                )
                await session.execute(
                    statement.on_conflict_do_update(
                        index_elements=["user_id", "session_id", "entry_id"],
                        set_={
                            "payload": statement.excluded.payload,
                            "expires_at": statement.excluded.expires_at,
                        },
                    )
                )
                await self._refresh_session_ttl(session, cache_session_context, user_id, session_id)
        except Exception as error:
            error_msg = f"Unexpected error while adding session context to SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error
        await self._maybe_purge_expired()

    async def get_session_context_entries(self, user_id: str, session_id: str) -> list[dict]:
        """Return all stored session-context entries for the session, oldest first."""
        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session:
                result = await session.execute(
                    select(cache_session_context.c.payload)
                    .where(
                        self._session_filter(cache_session_context, user_id, session_id),
                        self._not_expired(cache_session_context),
                    )
                    .order_by(cache_session_context.c.seq.asc())
                )
                return [dict(payload) for payload in result.scalars().all()]
        except Exception as error:
            error_msg = f"Unexpected error while reading session context from SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    async def update_session_context_entry(
        self, user_id: str, session_id: str, entry_id: str, merge: dict
    ) -> bool:
        """Shallow-merge ``merge`` into the entry whose id is ``entry_id``.

        Returns True if a matching entry was updated, False otherwise.
        """
        await self._ensure_initialized()
        attempt = 0
        while True:
            try:
                async with self.sessionmaker() as session, session.begin():
                    await self._lock_session_writes(
                        session, cache_session_context, user_id, session_id
                    )
                    # The unique index keeps this to one row; if duplicates predate the
                    # backfill, resolve to the newest instead of raising
                    # MultipleResultsFound — the permanent per-session 503 of issue
                    # #4226. The UPDATE below still targets every duplicate, so
                    # stragglers converge on the merged payload.
                    result = await session.execute(
                        select(cache_session_context.c.payload)
                        .where(
                            self._session_filter(cache_session_context, user_id, session_id),
                            cache_session_context.c.entry_id == entry_id,
                            self._not_expired(cache_session_context),
                        )
                        .order_by(cache_session_context.c.seq.desc())
                        .limit(1)
                        .with_for_update()
                    )
                    payload = result.scalars().first()
                    if payload is None:
                        return False
                    merged = {**dict(payload), **merge}
                    await session.execute(
                        update(cache_session_context)
                        .where(
                            self._session_filter(cache_session_context, user_id, session_id),
                            cache_session_context.c.entry_id == entry_id,
                        )
                        .values(payload=merged)
                    )
                    await self._refresh_session_ttl(
                        session, cache_session_context, user_id, session_id
                    )
                    return True
            except DBAPIError as error:
                attempt += 1
                if is_deadlock(error) and attempt < _DEADLOCK_ATTEMPTS:
                    await asyncio.sleep(0.05 * (2**attempt))
                    continue
                error_msg = f"Unexpected error while updating session context in SQL cache: {error}"
                logger.error(error_msg)
                raise CacheConnectionError(error_msg) from error
            except Exception as error:
                error_msg = f"Unexpected error while updating session context in SQL cache: {error}"
                logger.error(error_msg)
                raise CacheConnectionError(error_msg) from error

    async def increment_session_context_counter(
        self, user_id: str, session_id: str, entry_id: str, field: str, delta: int
    ) -> bool:
        """Atomically increment a counter field in the session-context entry.

        Uses a single atomic UPDATE with json_set() to avoid race conditions on SQLite
        where with_for_update() is a no-op. The UPDATE extracts the current value,
        coalesces it to 0 if missing, adds delta, and writes back in one statement.

        Args:
            user_id: The user ID
            session_id: The session ID
            entry_id: The entry ID to increment
            field: The counter field name (e.g., "helpful_count")
            delta: The amount to increment (can be negative)

        Returns:
            True if a matching entry was incremented, False otherwise.
        """
        await self._ensure_initialized()
        attempt = 0
        while True:
            try:
                async with self.sessionmaker() as session, session.begin():
                    await self._lock_session_writes(
                        session, cache_session_context, user_id, session_id
                    )
                    where_clause = [
                        self._session_filter(cache_session_context, user_id, session_id),
                        cache_session_context.c.entry_id == entry_id,
                        self._not_expired(cache_session_context),
                    ]
                    if self._is_postgres:
                        payload_col = cache_session_context.c.payload
                        current_val = func.coalesce(
                            cast(payload_col.op("->>")(field), Integer),
                            0,
                        )
                        stmt = (
                            update(cache_session_context)
                            .where(*where_clause)
                            .values(
                                payload=func.jsonb_set(
                                    payload_col,
                                    text(f"'{{{field}}}'"),
                                    func.to_jsonb(current_val + delta),
                                )
                            )
                        )
                    else:
                        stmt = (
                            update(cache_session_context)
                            .where(*where_clause)
                            .values(
                                payload=func.json_set(
                                    cache_session_context.c.payload,
                                    f"$.{field}",
                                    func.coalesce(
                                        func.json_extract(
                                            cache_session_context.c.payload, f"$.{field}"
                                        ),
                                        0,
                                    )
                                    + delta,
                                )
                            )
                        )
                    result = await session.execute(stmt)
                    if result.rowcount == 0:
                        return False
                    await self._refresh_session_ttl(
                        session, cache_session_context, user_id, session_id
                    )
                    return True
            except DBAPIError as error:
                attempt += 1
                if is_deadlock(error) and attempt < _DEADLOCK_ATTEMPTS:
                    await asyncio.sleep(0.05 * (2**attempt))
                    continue
                error_msg = f"Unexpected error while incrementing session context counter in SQL cache: {error}"
                logger.error(error_msg)
                raise CacheConnectionError(error_msg) from error
            except Exception as error:
                error_msg = f"Unexpected error while incrementing session context counter in SQL cache: {error}"
                logger.error(error_msg)
                raise CacheConnectionError(error_msg) from error

    async def delete_session_context_entry(
        self, user_id: str, session_id: str, entry_id: str
    ) -> bool:
        """Delete a single session-context entry by entry_id (single atomic DELETE)."""
        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session, session.begin():
                await self._lock_session_writes(session, cache_session_context, user_id, session_id)
                result = await session.execute(
                    delete(cache_session_context).where(
                        self._session_filter(cache_session_context, user_id, session_id),
                        cache_session_context.c.entry_id == entry_id,
                        self._not_expired(cache_session_context),
                    )
                )
                return result.rowcount > 0
        except Exception as error:
            error_msg = (
                f"Unexpected error while deleting session context entry from SQL cache: {error}"
            )
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    async def delete_session_context(self, user_id: str, session_id: str) -> bool:
        """Delete all session-context entries for the session. True if any existed."""
        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session, session.begin():
                await self._lock_session_writes(session, cache_session_context, user_id, session_id)
                await self._purge_session_expired(
                    session, cache_session_context, user_id, session_id
                )
                result = await session.execute(
                    delete(cache_session_context).where(
                        self._session_filter(cache_session_context, user_id, session_id)
                    )
                )
                return result.rowcount > 0
        except Exception as error:
            error_msg = f"Unexpected error while deleting session context from SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    # --------------------------------------------------------------------- #
    # Usage logs
    # --------------------------------------------------------------------- #

    async def log_usage(
        self,
        user_id: str,
        log_entry: dict,
        ttl: int | None = 604800,
    ):
        """
        Log usage information (API endpoint calls, MCP tool invocations) to SQL cache.

        Args:
            user_id: The user ID.
            log_entry: Dictionary containing usage log information.
            ttl: Optional time-to-live (seconds). If provided, the whole per-user
                log list expires after this time (Redis EXPIREs the whole list,
                so every existing row's expiry is refreshed too).

        Raises:
            CacheConnectionError: If the cache connection fails.
        """
        await self._ensure_initialized()
        try:
            expires_at = self._now() + timedelta(seconds=ttl) if ttl else None
            async with self.sessionmaker() as session, session.begin():
                await session.execute(
                    insert(cache_usage_logs).values(
                        log_key=self.log_key,
                        user_id=user_id,
                        payload=log_entry,
                        expires_at=expires_at,
                    )
                )
                if expires_at is not None:
                    # Same lazy slide as _refresh_session_ttl: Redis EXPIREs the
                    # whole per-user list per logged call, but re-stamping every
                    # row here turns each decorated API call into an
                    # O(user's-log-history) write (issue #4393). Skip rows less
                    # than the slack window stale.
                    cutoff = expires_at - timedelta(seconds=ttl * _TTL_REFRESH_FRACTION)
                    await session.execute(
                        update(cache_usage_logs)
                        .where(
                            cache_usage_logs.c.log_key == self.log_key,
                            cache_usage_logs.c.user_id == user_id,
                            or_(
                                cache_usage_logs.c.expires_at.is_(None),
                                cache_usage_logs.c.expires_at < cutoff,
                            ),
                        )
                        .values(expires_at=expires_at)
                    )
        except Exception as error:
            error_msg = f"Unexpected error while logging usage to SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error
        await self._maybe_purge_expired()

    async def get_usage_logs(self, user_id: str, limit: int = 100):
        """
        Retrieve usage logs for a given user.

        Args:
            user_id: The user ID.
            limit: Maximum number of logs to retrieve (default: 100).

        Returns:
            List of usage log entries, most recent first.
        """
        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session:
                result = await session.execute(
                    select(cache_usage_logs.c.payload)
                    .where(
                        cache_usage_logs.c.log_key == self.log_key,
                        cache_usage_logs.c.user_id == user_id,
                        self._not_expired(cache_usage_logs),
                    )
                    .order_by(cache_usage_logs.c.seq.desc())
                    .limit(limit)
                )
                return list(result.scalars().all())
        except Exception as error:
            error_msg = f"Unexpected error while retrieving usage logs from SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    # --------------------------------------------------------------------- #
    # Key/value storage (small exact-key cache values)
    # --------------------------------------------------------------------- #

    async def get_value(self, key: str) -> str | None:
        """Return the string value stored under key, or None if absent/expired."""
        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session:
                result = await session.execute(
                    select(cache_kv.c.value).where(
                        cache_kv.c.key == key, self._not_expired(cache_kv)
                    )
                )
                return result.scalar_one_or_none()
        except Exception as error:
            error_msg = f"Unexpected error while reading key/value from SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    async def set_value(self, key: str, value: str, ttl: int | None = None) -> None:
        """Upsert a string value under key; ttl=None stores it without expiry."""
        await self._ensure_initialized()
        try:
            if self._is_postgres:
                from sqlalchemy.dialects.postgresql import insert as upsert_insert
            else:
                from sqlalchemy.dialects.sqlite import insert as upsert_insert

            expires_at = self._now() + timedelta(seconds=ttl) if ttl else None
            statement = upsert_insert(cache_kv).values(key=key, value=value, expires_at=expires_at)
            statement = statement.on_conflict_do_update(
                index_elements=[cache_kv.c.key],
                set_={
                    "value": statement.excluded.value,
                    "expires_at": statement.excluded.expires_at,
                },
            )
            async with self.sessionmaker() as session, session.begin():
                await session.execute(statement)
        except Exception as error:
            error_msg = f"Unexpected error while writing key/value to SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error
        await self._maybe_purge_expired()

    async def delete_value(self, key: str) -> None:
        """Delete the value stored under key, if present."""
        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session, session.begin():
                await session.execute(delete(cache_kv).where(cache_kv.c.key == key))
        except Exception as error:
            error_msg = f"Unexpected error while deleting key/value from SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    async def delete_values(self, keys: list[str]) -> None:
        """Delete the values stored under the given keys, in one transaction."""
        if not keys:
            return
        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session, session.begin():
                for start in range(0, len(keys), _IDS_PER_STATEMENT):
                    chunk = keys[start : start + _IDS_PER_STATEMENT]
                    await session.execute(delete(cache_kv).where(cache_kv.c.key.in_(chunk)))
        except Exception as error:
            error_msg = f"Unexpected error while deleting key/values from SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    # --------------------------------------------------------------------- #
    # Maintenance
    # --------------------------------------------------------------------- #

    async def delete_capture_receipts_for_user(self, user_id) -> None:
        """Remove receipt metadata on account deletion, including standalone caches."""
        await self._ensure_initialized()
        async with self.sessionmaker() as session, session.begin():
            await session.execute(
                delete(cache_capture_receipts).where(
                    cache_capture_receipts.c.user_id == str(user_id)
                )
            )

    async def prune(self) -> None:
        """
        Empty the cache. Scoped to the cognee cache tables only — a deliberate,
        safer divergence from Redis FLUSHDB (which nukes co-tenant keys).
        """
        await self._ensure_initialized()
        try:
            async with self.sessionmaker() as session, session.begin():
                for table in (
                    cache_capture_receipts,
                    cache_qa_entries,
                    cache_trace_entries,
                    cache_session_context,
                    cache_usage_logs,
                    cache_kv,
                ):
                    await session.execute(delete(table))
        except Exception as error:
            error_msg = f"Unexpected error while pruning SQL cache: {error}"
            logger.error(error_msg)
            raise CacheConnectionError(error_msg) from error

    async def close(self):
        """Dispose engines. Idempotent; a reused instance lazily re-initializes."""
        try:
            await self.engine.dispose(close=True)
        except Exception as error:
            logger.debug("Error closing SQL cache async engine: %s", error, exc_info=True)
        if self._sync_lock_engine is not None:
            try:
                self._sync_lock_engine.dispose(close=True)
            except Exception as error:
                logger.debug("Error closing SQL cache sync lock engine: %s", error, exc_info=True)
            self._sync_lock_engine = None
        self._initialized = False
