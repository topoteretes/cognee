"""Relational tables behind session tracking, usage accounting and the sessions API.

``SessionRecord`` holds one dashboard row per session and ``SessionModelUsage`` splits
that session's spend by model. Cognee writes both: SessionManager activity, remember()
and session capture keep the session row alive, and LLM and embedding calls made
inside a ``track_session_usage`` scope (recall, improve, session turns) add their
token and cost counts. The ``/api/v1/sessions`` endpoints read these tables for
session lists, status stats and cost breakdowns without scanning the session cache,
and ``delete_session`` removes a session's rows from both tables.
"""

from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, Uuid

from cognee.infrastructure.databases.relational import Base


class SessionRecord(Base):
    """One row per (user_id, session_id): a session's lifecycle and aggregate counters.

    The same session_id under two users is two rows. Narrow by design: the QA
    entries and trace steps live in the session cache (Redis / FS) and are
    referenced only through ``session_id``, a string rather than a FK, since cache
    ids can't be foreign keys.

    ``dataset_id`` is filled by the first write that knows the session's dataset
    while the session runs, and stays null otherwise. Users with read permission on
    that dataset can see the session in the sessions API, and dataset-scoped
    deletes find the session through it.

    Status is stored as a string and treated as an enum at the app layer (see
    ``SessionStatus``). Rows start ``running``; ``mark_ended`` writes
    ``completed`` or ``failed``, after which the counters stop changing.
    ``abandoned`` is never written: a running session idle longer than
    ``SESSION_ABANDON_AFTER_SECONDS`` (default 30 min) is reported as abandoned at
    read time, without any sweeper touching the row.

    LLM token counts are exact when the provider reports usage and estimated from
    text length otherwise; ``cost_usd`` comes from a rough pricing table and is 0
    for unknown models.
    """

    __tablename__ = "session_records"

    # Session ID is a caller-provided string (e.g. "cc_myproj_ab12cd34ef56"
    # from the Claude Code plugin). Scoped per user — same string from
    # two users is two different sessions.
    session_id = Column(String, primary_key=True)
    user_id = Column(Uuid, primary_key=True, index=True)

    dataset_id = Column(Uuid, nullable=True, index=True)

    # Agent-connection id (registry string like "my-agent-ab12cd34ef56",
    # not a UUID) — attributes the session to the agent that drove it.
    # Stamped best-effort when an agent connection registers with this
    # session_id; null for sessions no agent claimed.
    agent_id = Column(String, nullable=True, index=True)

    # Stored status. "abandoned" is the only value inferred at read
    # time instead of being stored — everything else (running,
    # completed, failed) is explicitly set.
    status = Column(String, nullable=False, default="running", index=True)

    started_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    last_activity_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )
    ended_at = Column(DateTime(timezone=True), nullable=True)

    # Aggregate counters accumulated by LLMGateway / SessionManager hooks.
    tokens_in = Column(Integer, nullable=False, default=0)
    tokens_out = Column(Integer, nullable=False, default=0)
    cost_usd = Column(Float, nullable=False, default=0.0)
    # Embedding usage, accumulated by EmbeddingGateway, kept apart from
    # the LLM counters above.
    embedding_tokens = Column(Integer, nullable=False, default=0)
    embedding_cost_usd = Column(Float, nullable=False, default=0.0)

    # Cheap per-session counters useful for the dashboard without
    # scanning the cache.
    error_count = Column(Integer, nullable=False, default=0)

    # Last-seen model string — informational only. Per-model cost
    # aggregates live in ``SessionModelUsage`` so mixed-model sessions
    # attribute correctly.
    last_model = Column(Text, nullable=True)

    def to_dict(self) -> dict:
        """Return the row as JSON-ready values: UUIDs as strings, timestamps as ISO 8601.

        ``status`` is the stored value, so it never reads ``abandoned``. Session
        listings add the computed ``effective_status`` next to it.
        """
        started = getattr(self, "started_at", None)
        last_act = getattr(self, "last_activity_at", None)
        ended = getattr(self, "ended_at", None)
        dataset = getattr(self, "dataset_id", None)
        return {
            "session_id": self.session_id,
            "user_id": str(self.user_id),
            "dataset_id": str(dataset) if dataset is not None else None,
            "agent_id": getattr(self, "agent_id", None),
            "status": self.status,
            "started_at": started.isoformat() if started is not None else None,
            "last_activity_at": last_act.isoformat() if last_act is not None else None,
            "ended_at": ended.isoformat() if ended is not None else None,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd": self.cost_usd,
            "embedding_tokens": self.embedding_tokens,
            "embedding_cost_usd": self.embedding_cost_usd,
            "error_count": self.error_count,
            "last_model": self.last_model,
        }


class SessionModelUsage(Base):
    """Per-(session, user, model) token + cost aggregate.

    Written by ``accumulate_usage`` for LLM and embedding calls inside a tracked
    session scope. Kept apart from ``SessionRecord`` so a session that mixes models
    (e.g. a completion model and an embedding model) can attribute cost to each in
    ``GET /api/v1/sessions/cost-by-model``. ``kind`` is a ``UsageKind``; embedding
    rows store input tokens in ``tokens_in`` and leave ``tokens_out`` at 0.
    """

    __tablename__ = "session_model_usage"

    session_id = Column(String, primary_key=True)
    user_id = Column(Uuid, primary_key=True, index=True)
    model = Column(Text, primary_key=True)
    # metrics.UsageKind value: "llm" or "embedding".
    kind = Column(String, nullable=False, default="llm")

    tokens_in = Column(Integer, nullable=False, default=0)
    tokens_out = Column(Integer, nullable=False, default=0)
    cost_usd = Column(Float, nullable=False, default=0.0)

    updated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    def to_dict(self) -> dict:
        """Return the row as JSON-ready values: UUIDs as strings, timestamps as ISO 8601."""
        updated = getattr(self, "updated_at", None)
        return {
            "session_id": self.session_id,
            "user_id": str(self.user_id),
            "model": self.model,
            "kind": self.kind,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd": self.cost_usd,
            "updated_at": updated.isoformat() if updated is not None else None,
        }
