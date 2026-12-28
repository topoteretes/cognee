"""Discriminated-union memory entries for remember()/recall().

Typed payloads let agents record what happened in a conversation through the same
``cognee.remember()`` call used for documents (over HTTP, ``POST /api/v1/remember/entry``):
Q&A turns, agent trace steps, feedback on a turn, and skill-run scores. Each entry
carries a literal ``type`` discriminator that selects its store.

``QAEntry``, ``TraceEntry`` and ``FeedbackEntry`` go to the session cache. They need a
``session_id`` and session caching (on by default; ``CACHING=false`` turns it off). The
session is bound to a dataset on its first write, so access checks and vector storage
follow that dataset. ``recall()`` reads them back through its ``"session"`` and
``"trace"`` scopes. ``SkillRunEntry`` is persisted to the graph and does not need a
session.

Raw data (str / bytes / file-like / list of the above) continues to
flow through the permanent add+cognify path unchanged.
"""

from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from cognee.exceptions import CogneeValidationError
from cognee.shared.distillation import DistillationMode
from cognee.shared.event_time import normalize_event_time
from cognee.shared.logging_utils import get_logger

logger = get_logger("memory.entries")


class SessionNodeSetEntry(BaseModel):
    """Base for the session entries that can carry a ``node_set``.

    The first entry that carries one pins it on the session, later entries must
    repeat it or omit it, and a different set is rejected with HTTP 409
    (``SessionNodeSetConflictError``). ``improve()`` appends the pinned set to
    the node set of everything it bridges from the session into the graph, so a
    ``node_name``-scoped recall sees it. Like the call-level ``node_set`` on
    ``remember()``, ``add()`` and ``update()``, the list is not size-limited.

    Validation and normalization are ``normalize_node_set``'s, the rule every
    session node-set input shares: a list of non-blank names, stored sorted
    and deduplicated; a bare string or a blank name is refused.
    """

    node_set: list[str] | None = Field(
        default=None,
        description=(
            "Optional node set pinned on the session; kept on the graph nodes "
            "improve() builds from it. Immutable once set for a session. A list of "
            "non-empty names, stored sorted and deduplicated."
        ),
    )

    @field_validator("node_set", mode="before")
    @classmethod
    def _normalize_node_set(cls, value):
        # Imported here: entries.py is loaded by ``import cognee`` before the
        # session infrastructure, and the rule must stay in one place.
        from cognee.infrastructure.session.session_node_set import normalize_node_set

        return normalize_node_set(value)


class QAEntry(SessionNodeSetEntry):
    """A Q&A turn stored in the session cache.

    Represents a user question + assistant answer with optional
    retrieval context. Dispatched to ``SessionManager.add_qa``. The returned
    ``RememberResult.entry_id`` is the QA id that a later ``FeedbackEntry`` targets,
    and ``recall(scope="session")`` searches stored turns.
    """

    type: Literal["qa"] = "qa"
    question: str = Field(examples=["What is the capital of France?"])
    answer: str = Field(examples=["The capital of France is Paris."])
    context: str = Field(default="", examples=["Retrieved from geography_notes.md"])
    feedback_text: str | None = None
    feedback_score: int | None = None
    used_graph_element_ids: dict | None = None
    time: str | None = Field(
        default=None,
        examples=["2026-11-05T09:30:12+00:00"],
        description=(
            "When the turn ended, as an ISO-8601 timestamp with a timezone, from the "
            "client's clock. Stored as the entry's time; omitted, the store time is used."
        ),
    )

    prompt_time: str | None = Field(
        default=None,
        examples=["2026-11-05T09:28:40+00:00"],
        description=(
            "When the user submitted the prompt, as an ISO-8601 timestamp with a timezone, "
            "from the client's clock. With time, it bounds the turn the coding distillation "
            "pairs traces to."
        ),
    )

    @field_validator("time", "prompt_time")
    @classmethod
    def time_is_an_aware_timestamp(cls, value: str | None) -> str | None:
        return normalize_event_time(value) if value is not None else None


class TraceEntry(SessionNodeSetEntry):
    """One step of an agent trace.

    Structured representation of a tool/function call — origin,
    outcome, parameters, return value. Dispatched to
    ``SessionManager.add_agent_trace_step``, and searched by
    ``recall(scope="trace")`` in the same session.
    """

    type: Literal["trace"] = "trace"
    origin_function: str = Field(
        examples=["search_codebase"],
        description="Name of the tool/function whose execution this trace step records.",
    )
    status: Literal["success", "error"] = "success"
    method_params: dict | None = None
    method_return_value: Any | None = None
    memory_query: str = ""
    memory_context: str = ""
    error_message: str = ""
    generate_feedback_with_llm: bool = False
    distillation_mode: DistillationMode | None = Field(
        default=None,
        # Keep fingerprints of existing idempotent captures stable on retry.
        exclude_if=lambda mode: mode is None,
        description=(
            "Coding defers agent-context extraction to improve(). Default allows live "
            "extraction. Omit to follow DISTILLATION_MODE. Applies only to this trace."
        ),
    )
    time: str | None = Field(
        default=None,
        examples=["2026-11-05T09:29:58+00:00"],
        description=(
            "When the tool call finished, as an ISO-8601 timestamp with a timezone, from "
            "the client's clock. Stored as the step's time; omitted, the store time is used."
        ),
    )

    @field_validator("time")
    @classmethod
    def time_is_an_aware_timestamp(cls, value: str | None) -> str | None:
        return normalize_event_time(value) if value is not None else None


class FeedbackEntry(BaseModel):
    """Feedback attached to an existing QA entry.

    Semantically an update rather than a new memory — carried through
    remember() for API minimalism. Dispatched to
    ``SessionManager.add_feedback``, which updates the QA turn in place. Send it
    with the same ``session_id`` as the QA; an unknown ``qa_id`` returns a result
    with ``status="errored"``. It takes no ``node_set``.
    """

    type: Literal["feedback"] = "feedback"
    qa_id: str = Field(
        examples=["c4d5e6f7-8a9b-4c0d-9e1f-2a3b4c5d6e7f"],
        description=(
            "entry_id returned by a previous qa remember call — use it to chain "
            "feedback to that QA."
        ),
    )
    feedback_text: str | None = None
    feedback_score: int | None = None


class SkillRunEntry(BaseModel):
    """A persisted execution record for a skill.

    This is graph-backed rather than session-cache-backed. It lets agents
    report explicit skill quality signals through ``cognee.remember()``
    without adding another public API surface. It is stored in the target
    dataset with or without a ``session_id``; with one, it follows the
    session's dataset binding. Passing ``skill_improvement`` to ``remember()``
    with this entry also asks for an improvement proposal for the selected skill.
    """

    type: Literal["skill_run"] = "skill_run"
    run_id: str = Field(default_factory=lambda: str(uuid4()))
    selected_skill_id: str
    task_text: str = ""
    result_summary: str = ""
    success_score: float | None = None
    feedback: float = 0.0
    error_type: str = ""
    error_message: str = ""
    started_at_ms: int = 0
    latency_ms: int = 0
    candidate_skill_ids: list[str] = Field(default_factory=list)
    task_pattern_id: str = ""
    router_version: str = ""
    tool_trace: list[dict[str, Any]] = Field(default_factory=list)
    node_set: str = "skills"

    @field_validator("success_score")
    @classmethod
    def _validate_success_score(cls, value: float | None) -> float | None:
        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError("success_score must be in range [0.0, 1.0]")
        return value

    @field_validator("feedback")
    @classmethod
    def _validate_feedback(cls, value: float) -> float:
        if not -1.0 <= value <= 1.0:
            raise ValueError("feedback must be in range [-1.0, 1.0]")
        return value

    @field_validator("started_at_ms", "latency_ms")
    @classmethod
    def _validate_non_negative_ms(cls, value: int) -> int:
        if value < 0:
            raise ValueError("timestamp and latency fields must be non-negative")
        return value


MemoryEntry = QAEntry | TraceEntry | FeedbackEntry | SkillRunEntry


# Tuple used at runtime for isinstance checks; Union itself isn't
# a valid isinstance target on older Python versions.
MEMORY_ENTRY_TYPES = (QAEntry, TraceEntry, FeedbackEntry, SkillRunEntry)


RecallScope = Literal[
    "auto",
    "graph",
    "session",
    "session_first",
    "trace",
    "graph_context",
    "session_context",
    "all",
    "tools",
    "code",
]


_DEPRECATED_SCOPE_ALIASES = {"graph_context": "graph"}
# "tools" is explicit opt-in only: it is valid here but deliberately NOT part
# of the "all" expansion or the "auto" resolution — recall must never reach an
# external database unless the caller asked for it by name.
# "code" is likewise opt-in only: it runs a deterministic code-graph query
# whose seed is the raw query text, which is only useful when the caller knows
# the prompt names a code identifier — "auto"/"all" must not pay its snapshot
# cost (or add noise) on ordinary conversational recalls.
_VALID_SCOPES = {
    "auto",
    "graph",
    "session",
    "session_first",
    "trace",
    "graph_context",
    "session_context",
    "all",
    "tools",
    "code",
}


class UnknownRecallScopeError(CogneeValidationError, ValueError):
    """A recall ``scope`` names a source that does not exist.

    A Cognee error so the REST layer returns its message with a 422, and a
    ``ValueError`` so SDK callers that catch ``ValueError`` keep working.
    """

    def __init__(self, unknown: list[str]):
        super().__init__(
            message=f"Unknown recall scope(s): {unknown}. Valid values: {sorted(_VALID_SCOPES)}",
            name="UnknownRecallScopeError",
        )


def normalize_scope(scope: str | list[str] | None) -> list[str]:
    """Normalize the recall ``scope`` parameter to a concrete source list.

    This function only canonicalizes the input; ``recall()`` resolves it. It accepts
    ``None``, a single string, or a list of strings, and returns them deduplicated in
    order.

    - ``None`` becomes ``["auto"]``, which ``recall()`` resolves from whether a
      session_id, datasets or dataset_ids, or a query_type were given.
    - ``"all"`` expands to ``graph``, ``session``, ``trace`` and ``session_context``,
      keeping ``"tools"``, ``"code"`` and ``"session_first"`` only when listed with it.
    - ``"tools"`` and ``"code"`` are opt-in and are never added by ``"all"`` or
      ``"auto"``.
    - ``"session_first"`` is passed through: ``recall()`` runs the session lane first,
      then the graph, then the other sources, whatever order they were listed in.
      On a session hit it stops there and skips the graph and every other source.
    - ``"graph_context"`` is a deprecated alias of ``"graph"`` and logs a warning.

    Raises ``UnknownRecallScopeError`` (a ``ValueError``) on unknown scope names.
    """
    if scope is None:
        return ["auto"]
    if isinstance(scope, str):
        scopes = [scope]
    else:
        scopes = list(scope)

    unknown = [s for s in scopes if s not in _VALID_SCOPES]
    if unknown:
        raise UnknownRecallScopeError(unknown)

    if any(s in _DEPRECATED_SCOPE_ALIASES for s in scopes):
        logger.warning(
            "Recall scope 'graph_context' is deprecated and now maps to 'graph'. "
            "Use scope='graph' instead."
        )
        scopes = [_DEPRECATED_SCOPE_ALIASES.get(s, s) for s in scopes]

    if "all" in scopes:
        # "tools" never rides along with "all" — external-database access is
        # explicit opt-in per call. Preserve it only when the caller combined
        # it with "all" themselves (e.g. scope=["all", "tools"]).
        expanded = ["graph", "session", "trace", "session_context"]
        if "tools" in scopes:
            expanded.append("tools")
        # "code" is opt-in like "tools": kept when the caller lists it with "all".
        if "code" in scopes:
            expanded.append("code")
        # "session_first" is a strategy over sources rather than a source, so
        # "all" neither implies nor replaces it; carry it through when asked.
        if "session_first" in scopes:
            expanded.append("session_first")
        return expanded

    # Dedupe while preserving order
    seen: set = set()
    out: list[str] = []
    for s in scopes:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out
