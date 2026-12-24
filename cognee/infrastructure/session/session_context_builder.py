"""Deterministic builder, ranker, and candidate applier for the active session-context layer.

This module loads stored active ``SessionContextEntry`` rows, ranks them with a deterministic
lexical ranker (no LLM), applies per-section and total character budgets, and renders a compact
four-heading guidance block. It also houses the deterministic candidate applier that turns
``CandidateContextUpdate`` items into stored entries (validate -> confidence >= 0.75 -> normalize
-> exact-dup-link-or-create, no LLM / no auto-delete).

``build_active_context_block`` and the served-entry stamp it runs are fail-open so they can
never block answer generation. The applier is not: a candidate it accepted is stored or the
call raises, and its callers decide what a failed write means for them. Pure helpers are
deliberately strict so tests catch malformed stored data and scoring mistakes.
"""

from datetime import datetime, timezone
from typing import Protocol
from uuid import uuid4

from pydantic import TypeAdapter

from cognee.exceptions import CogneeTransientError
from cognee.infrastructure.session.session_context_models import (
    MAX_CONTEXT_CONTENT_CHARS,
    MIN_CANDIDATE_CONFIDENCE,
    AgentCandidateContextUpdateVariant,
    CandidateContextUpdate,
    ContextProfile,
    ContextSection,
    SessionContextEntry,
    clip_text,
    normalize_content,
    valid_sections_for,
)
from cognee.shared.logging_utils import get_logger

logger = get_logger()

_AGENT_CANDIDATE_ADAPTER = TypeAdapter(AgentCandidateContextUpdateVariant)


class SessionContextEntryNotStoredError(CogneeTransientError):
    """The session cache did not store a context entry the applier accepted."""

    def __init__(self, message: str):
        super().__init__(message=message, name="SessionContextEntryNotStoredError")


# Default budgets. Kept conservative so the rendered block never bloats the prompt.
DEFAULT_PER_SECTION_CHAR_BUDGET = 400
DEFAULT_TOTAL_CHAR_BUDGET = 1200

# Rendered in this fixed order per profile; (section_key, heading_label).
SECTION_HEADINGS: list[tuple[str, str]] = [
    ("goals", "Goals"),
    ("rules", "Rules"),
    ("preferences", "Preferences"),
    ("lessons_learned", "Lessons learned"),
]

AGENT_SECTION_HEADINGS: list[tuple[str, str]] = [
    ("tool_rules", "Tool rules"),
    ("workflow_state", "Workflow state"),
    ("success_patterns", "Success patterns"),
    ("failure_lessons", "Failure lessons"),
    ("environment_facts", "Environment facts"),
]

HEADINGS_BY_PROFILE = {
    ContextProfile.QA.value: SECTION_HEADINGS,
    ContextProfile.AGENT.value: AGENT_SECTION_HEADINGS,
}


def headings_for_profile(context_profile: str) -> list[tuple[str, str]]:
    """Ordered (section_key, heading_label) pairs for a profile; falls back to QA."""
    return HEADINGS_BY_PROFILE.get(context_profile, SECTION_HEADINGS)


BLOCK_TITLE = "## Active session guidance"
CONFLICT_INSTRUCTION = (
    "Items are listed oldest to newest within each section. "
    "When guidance conflicts, prefer the later item."
)


# Net helpfulness is clamped so a run of ratings in one direction cannot dominate a score.
NET_HELP_CLAMP = 3


def clamped_net_helpfulness(entry: SessionContextEntry) -> int:
    """helpful_count minus harmful_count, clamped to [-NET_HELP_CLAMP, NET_HELP_CLAMP].

    The ranker scores with it; the distillation gate reads its sign.
    """
    return max(-NET_HELP_CLAMP, min(NET_HELP_CLAMP, entry.helpful_count - entry.harmful_count))


class ContextRanker(Protocol):
    """Thin interface for scoring an active session-context entry against a query."""

    def score(self, entry: SessionContextEntry, query: str) -> float: ...


class DeterministicRanker:
    """Pure-arithmetic ranker.

    Higher score sorts first. The score is a weighted sum of:
      * section priority (rules > goals > preferences/lessons),
      * confidence,
      * query relevance (token overlap),
      * net helpfulness (helpful_count - harmful_count),
      * recency (newer last_served_at / created_at sorts slightly higher),
      * explicit priority.

    No LLM, no I/O; deterministic for a fixed (entry, query) pair.
    """

    SECTION_PRIORITY = {"rules": 3, "goals": 2, "preferences": 1, "lessons_learned": 1}
    AGENT_SECTION_PRIORITY = {
        "failure_lessons": 3,
        "tool_rules": 3,
        "environment_facts": 2,
        "workflow_state": 2,
        "success_patterns": 1,
    }
    PRIORITY_BY_PROFILE = {
        ContextProfile.QA.value: SECTION_PRIORITY,
        ContextProfile.AGENT.value: AGENT_SECTION_PRIORITY,
    }

    # Weights chosen so section priority dominates, then confidence/relevance, then signals.
    W_SECTION = 10.0
    W_CONFIDENCE = 5.0
    W_OVERLAP = 4.0
    W_NET_HELP = 2.0
    W_PRIORITY = 1.0
    W_RECENCY = 0.5

    def _query_overlap(self, content: str, query: str) -> float:
        content_tokens = set(normalize_content(content).split())
        if not content_tokens:
            return 0.0
        query_tokens = set(normalize_content(query or "").split())
        if not query_tokens:
            return 0.0
        intersection = content_tokens & query_tokens
        return len(intersection) / len(content_tokens)

    def _recency(self, entry: SessionContextEntry) -> float:
        """Map an ISO timestamp to a small monotonic float; missing/unparseable -> 0.0."""
        stamp = entry.last_served_at or entry.created_at
        if not stamp:
            return 0.0
        try:
            parsed = datetime.fromisoformat(stamp)
        except (TypeError, ValueError):
            return 0.0
        # Normalize to a small fraction so recency only tie-breaks.
        return parsed.timestamp() / 1.0e12

    def score(self, entry: SessionContextEntry, query: str) -> float:
        priority_map = self.PRIORITY_BY_PROFILE.get(entry.context_profile, self.SECTION_PRIORITY)
        section_priority = priority_map.get(entry.section, 0)
        net_help = clamped_net_helpfulness(entry)
        relevance = self._query_overlap(entry.content, query)
        return (
            self.W_SECTION * section_priority
            + self.W_CONFIDENCE * float(entry.confidence)
            + self.W_OVERLAP * relevance
            + self.W_NET_HELP * net_help
            + self.W_PRIORITY * entry.priority
            + self.W_RECENCY * self._recency(entry)
        )


def coerce_active_context_entries(raw_entries: list) -> list[SessionContextEntry]:
    """Validate stored rows and keep only active context entries."""
    entries: list[SessionContextEntry] = []
    for raw in raw_entries or []:
        if isinstance(raw, SessionContextEntry):
            entry = raw
        elif isinstance(raw, dict):
            if raw.get("kind", "context") != "context":
                continue
            entry = SessionContextEntry.model_validate(raw)
        else:
            continue
        if not entry.expired_at:
            entries.append(entry)
    return entries


def select_context_entries(
    *,
    entries: list[SessionContextEntry],
    query: str,
    ranker: ContextRanker,
    per_section_char_budget: int,
    total_char_budget: int,
    context_profile: str = ContextProfile.QA.value,
) -> list[SessionContextEntry]:
    """Select highest-scoring entries for one profile within total and per-section budgets."""
    selected: list[SessionContextEntry] = []
    section_usage = {key: 0 for key, _ in headings_for_profile(context_profile)}
    total_used = 0

    for entry in sorted(entries, key=lambda e: ranker.score(e, query), reverse=True):
        if entry.context_profile != context_profile:
            continue
        if entry.section not in section_usage:
            continue
        content = entry.content.strip()
        if not content:
            continue
        cost = len(content)
        if section_usage[entry.section] + cost > per_section_char_budget:
            continue
        if total_used + cost > total_char_budget:
            continue
        selected.append(entry)
        section_usage[entry.section] += cost
        total_used += cost

    return selected


def fit_preference_lines(
    preference_lines: list[str],
    *,
    preferences_used: int,
    total_used: int,
    per_section_char_budget: int,
    total_char_budget: int,
    existing_normalized: set,
) -> list[str]:
    """Fit durable preference lines (newest first) into the leftover ``preferences`` budget.

    The guidance block has one owner and one size limit, so durable preference
    lines from the graph node share the ``preferences`` section's budgets with
    this session's entries instead of forming a second block. Lines duplicating
    an already-selected entry (or an earlier line) are skipped, only whole lines
    are kept, and the kept lines are returned oldest first — ready to render
    ahead of this session's entries so later items win conflicts.
    """
    kept: list[str] = []
    seen = set(existing_normalized)
    for line in preference_lines or []:
        content = (line or "").strip()
        if not content:
            continue
        normalized = normalize_content(content)
        if normalized in seen:
            continue
        cost = len(content)
        if preferences_used + cost > per_section_char_budget:
            continue
        if total_used + cost > total_char_budget:
            continue
        kept.append(content)
        seen.add(normalized)
        preferences_used += cost
        total_used += cost
    kept.reverse()
    return kept


def render_preference_block(
    preference_lines: list[str],
    *,
    per_section_char_budget: int = DEFAULT_PER_SECTION_CHAR_BUDGET,
    total_char_budget: int = DEFAULT_TOTAL_CHAR_BUDGET,
) -> str:
    """Render durable preference lines as a preferences-only guidance block.

    Used when the stored-entry guidance layer is off (auto feedback disabled) but
    preference personalization still has lines to serve — same owner, same
    budgets, same block shape as ``build_active_context_block``.
    """
    kept = fit_preference_lines(
        preference_lines,
        preferences_used=0,
        total_used=0,
        per_section_char_budget=per_section_char_budget,
        total_char_budget=total_char_budget,
        existing_normalized=set(),
    )
    if not kept:
        return ""
    return _render_block([("Preferences", kept)])


def _time_label(timestamp: str) -> str:
    """Return a compact HH:MM:SS label from an ISO timestamp; invalid/missing -> unknown."""
    if not timestamp:
        return "unknown"
    try:
        return datetime.fromisoformat(timestamp).strftime("%H:%M:%S")
    except (TypeError, ValueError):
        return "unknown"


def _render_entry(entry: SessionContextEntry) -> str:
    return f"[{_time_label(entry.created_at)}] {entry.content.strip()}"


def _render_block(grouped_rendered: list[tuple[str, list[str]]]) -> str:
    """Assemble the final block string from (heading_label, [bullet_lines]) groups."""
    lines: list[str] = [BLOCK_TITLE, CONFLICT_INSTRUCTION]
    for heading_label, bullets in grouped_rendered:
        if not bullets:
            continue
        lines.append(f"### {heading_label}")
        lines.extend(f"- {bullet}" for bullet in bullets)
    return "\n".join(lines)


async def _stamp_served_entries(*, session_manager, user_id, session_id, entry_ids: list[str]):
    """Best-effort stamp for entries actually rendered into the active context block."""
    if not entry_ids:
        return

    served_at = datetime.now(timezone.utc).isoformat()
    for entry_id in entry_ids:
        try:
            await session_manager.update_session_context_entry(
                user_id=user_id,
                session_id=session_id,
                entry_id=entry_id,
                merge={"last_served_at": served_at},
            )
        except Exception:
            logger.debug("Skipping item after error in _stamp_served_entries", exc_info=True)
            continue


async def build_active_context_block(
    *,
    session_manager,
    user_id,
    session_id,
    query,
    ranker: ContextRanker | None = None,
    per_section_char_budget: int = DEFAULT_PER_SECTION_CHAR_BUDGET,
    total_char_budget: int = DEFAULT_TOTAL_CHAR_BUDGET,
    context_profile: str = ContextProfile.QA.value,
    stamp_served: bool = True,
    preference_lines: list[str] | None = None,
) -> tuple[str, list[str]]:
    """Load active context entries, rank them, budget-cap, and render a compact block.

    Renders only ``context_profile`` entries. ``preference_lines`` (durable stated
    preferences from the user's preference node, newest first) are merged into the
    ``Preferences`` section as one more source, under the same per-section and total
    budgets and with duplicate lines skipped — the guidance channel has one block and
    one size limit. With ``stamp_served=False`` the call performs no writes (used by
    read-only recall); the mutating default stamps ``last_served_at`` on the rendered
    entries. Returns ``(block_str, served_ids)`` — the entry ids rendered into the
    block — or ``("", [])`` on any exception (fail-open).
    """
    try:
        if ranker is None:
            ranker = DeterministicRanker()

        raw_entries = await session_manager.get_session_context_entries(
            user_id=user_id,
            session_id=session_id,
        )
        entries = coerce_active_context_entries(raw_entries) if raw_entries else []
        if context_profile == ContextProfile.AGENT.value and entries:
            from .context_quality import filter_unused_entries

            entries = await filter_unused_entries(
                session_manager, user_id, session_id, entries, persist=stamp_served
            )

        selected = []
        if entries:
            selected = select_context_entries(
                entries=entries,
                query=query,
                ranker=ranker,
                per_section_char_budget=per_section_char_budget,
                total_char_budget=total_char_budget,
                context_profile=context_profile,
            )

        headings = headings_for_profile(context_profile)
        by_section = {key: [] for key, _ in headings}
        for entry in selected:
            by_section[entry.section].append(entry)

        fitted_preference_lines: list[str] = []
        preferences_key = ContextSection.PREFERENCES.value
        if preference_lines and preferences_key in by_section:
            fitted_preference_lines = fit_preference_lines(
                preference_lines,
                preferences_used=sum(
                    len(entry.content.strip()) for entry in by_section[preferences_key]
                ),
                total_used=sum(len(entry.content.strip()) for entry in selected),
                per_section_char_budget=per_section_char_budget,
                total_char_budget=total_char_budget,
                existing_normalized={normalize_content(entry.content) for entry in selected},
            )

        if not selected and not fitted_preference_lines:
            return "", []

        grouped_rendered: list[tuple[str, list[str]]] = []
        for section_key, heading_label in headings:
            section_entries = sorted(
                by_section.get(section_key, []),
                key=lambda entry: entry.created_at or "",
            )
            bullets = [_render_entry(entry) for entry in section_entries]
            if section_key == preferences_key and fitted_preference_lines:
                # Durable lines lead the section: this session's entries come later,
                # so under the conflict instruction they win.
                bullets = fitted_preference_lines + bullets
            grouped_rendered.append((heading_label, bullets))

        served_ids = [entry.id for entry in selected]
        block = _render_block(grouped_rendered)
        if stamp_served:
            await _stamp_served_entries(
                session_manager=session_manager,
                user_id=user_id,
                session_id=session_id,
                entry_ids=served_ids,
            )
        return block, served_ids
    except Exception:
        # Fail-open: never block answer generation.
        logger.debug("Falling back after error in build_active_context_block", exc_info=True)
        return "", []


def _source_ids(source_id) -> list[str]:
    """``source_id`` as a list: one id, a list of ids, or nothing; empty ids dropped."""
    if isinstance(source_id, (list, tuple)):
        return list(dict.fromkeys(str(sid) for sid in source_id if sid))
    return [str(source_id)] if source_id else []


async def _apply_single_candidate(
    *,
    session_manager,
    user_id,
    session_id,
    source_id,
    candidate: CandidateContextUpdate | AgentCandidateContextUpdateVariant,
    qa_id: str = "",
) -> str | None:
    """Apply one validated candidate. Returns the touched/created entry id, or None to skip.

    Implements validate -> confidence>=0.75 -> normalize -> dup-link-or-create, where a dup is
    an exact normalized-content match within the same (profile, section). ``source_id`` is the
    evidence linked on the entry — a feedback id for qa, a trace id for agent — or a list of
    such ids (a coding failure candidate links every errored trace of its turn).
    Raises ``SessionContextEntryNotStoredError`` when the write is not stored: the manager
    answers a failed write, and a link to an entry that is gone, with ``False``, and an id
    returned for an entry that is not there would let the caller's watermark pass a lost lesson.
    """
    context_profile = getattr(candidate, "context_profile", ContextProfile.QA.value)
    section = candidate.section
    if section not in valid_sections_for(context_profile):
        return None

    content = candidate.content.strip()
    if not content:
        return None
    if len(content) > MAX_CONTEXT_CONTENT_CHARS:
        return None
    if float(candidate.confidence) < MIN_CANDIDATE_CONFIDENCE:
        return None
    if context_profile == ContextProfile.AGENT.value:
        from .context_quality import supported_project_candidate

        if not supported_project_candidate(candidate, source_id):
            return None

    normalized = normalize_content(content)
    source_field = (
        "source_trace_ids"
        if context_profile == ContextProfile.AGENT.value
        else "source_feedback_ids"
    )

    # Look for an existing entry in the same (profile, section) with identical normalized content.
    existing = await session_manager.get_session_context_entries(
        user_id=user_id,
        session_id=session_id,
    )
    duplicate_row = None
    for raw in existing or []:
        if isinstance(raw, SessionContextEntry):
            row = raw.model_dump()
        elif isinstance(raw, dict):
            row = raw
        else:
            continue
        if row.get("kind", "context") != "context":
            continue
        if row.get("context_profile", ContextProfile.QA.value) != context_profile:
            continue
        if row.get("section") != section:
            continue
        if row.get("normalized_content") == normalized:
            duplicate_row = row
            break

    if duplicate_row is not None:
        entry_id = duplicate_row.get("id")
        merge = {}
        source_ids = list(duplicate_row.get(source_field) or [])
        added = [sid for sid in _source_ids(source_id) if sid not in source_ids]
        if added:
            merge[source_field] = [*source_ids, *added]
        qa_ids = list(duplicate_row.get("source_qa_ids") or [])
        if qa_id and qa_id not in qa_ids:
            merge["source_qa_ids"] = [*qa_ids, qa_id]
        if merge:
            linked = await session_manager.update_session_context_entry(
                user_id=user_id,
                session_id=session_id,
                entry_id=entry_id,
                merge=merge,
            )
            if not linked:
                raise SessionContextEntryNotStoredError(
                    f"Could not link a source to context entry {entry_id} on session "
                    f"{session_id}: the entry is gone or the session cache did not store the write"
                )
        return entry_id

    # Novel content: create a new active entry under this profile/section.
    linked_ids = _source_ids(source_id)
    new_entry = SessionContextEntry(
        id=str(uuid4()),
        section=section,
        context_profile=context_profile,
        content=content,
        normalized_content=normalized,
        confidence=float(candidate.confidence),
        reason=clip_text(getattr(candidate, "reason", ""), MAX_CONTEXT_CONTENT_CHARS),
        evidence=clip_text(getattr(candidate, "evidence", ""), MAX_CONTEXT_CONTENT_CHARS),
        created_at=datetime.now(timezone.utc).isoformat(),
        source_feedback_ids=linked_ids if source_field == "source_feedback_ids" else [],
        source_trace_ids=linked_ids if source_field == "source_trace_ids" else [],
        source_qa_ids=[qa_id] if qa_id else [],
        kind="context",
    )
    written = await session_manager.create_session_context_entry(
        user_id=user_id,
        session_id=session_id,
        entry_dump=new_entry.model_dump(),
    )
    if not written:
        raise SessionContextEntryNotStoredError(
            f"Could not store a context entry on session {session_id}: "
            "the session cache did not store the write"
        )
    return new_entry.id


def _coerce_candidate_model(
    candidate,
) -> CandidateContextUpdate | AgentCandidateContextUpdateVariant:
    """Validate a raw candidate (dict or model) into the right profile's candidate model."""
    if isinstance(candidate, CandidateContextUpdate):
        return candidate
    if (
        isinstance(candidate, dict)
        and candidate.get("context_profile") == ContextProfile.AGENT.value
    ):
        return _AGENT_CANDIDATE_ADAPTER.validate_python(candidate)
    return CandidateContextUpdate.model_validate(candidate)


async def apply_candidate_updates(
    *,
    session_manager,
    user_id,
    session_id,
    source_id,
    candidates: list,
    qa_id: str = "",
) -> list[str]:
    """Deterministically apply candidate context updates (qa or agent).

    ``qa_id`` names the turn the candidates were learned in (coding distillation); it is
    linked on the entry as ``source_qa_ids``, appended on an exact duplicate like the
    source id.

    For each candidate: validate section/content/length for its profile, require
    confidence >= 0.75, normalize, then either link to an exact duplicate (append ``source_id``
    to its source list) or create a new entry. ``source_id`` is a feedback id for qa candidates
    and a trace id for agent candidates. No LLM, no fuzzy matching, no auto-delete.

    Returns the ids of the entries touched or created. A candidate the gate rejects is
    skipped, and a candidate dict that fails schema validation raises at once. A candidate the
    session cache does not store does not stop the others: every candidate is tried, then the
    first ``SessionContextEntryNotStoredError`` is raised, so a caller that seals a watermark
    after this call never seals over a lost lesson.
    """
    touched: list[str] = []
    not_stored: SessionContextEntryNotStoredError | None = None
    for candidate in candidates or []:
        try:
            entry_id = await _apply_single_candidate(
                session_manager=session_manager,
                user_id=user_id,
                session_id=session_id,
                source_id=source_id,
                candidate=_coerce_candidate_model(candidate),
                qa_id=qa_id,
            )
        except SessionContextEntryNotStoredError as error:
            # A caller with no retry (an answered turn) keeps every candidate the cache stores.
            not_stored = not_stored or error
            continue
        if entry_id:
            touched.append(entry_id)
    if not_stored:
        raise not_stored
    return touched
