"""Distill a finished session's learnings into the persistent knowledge graph.

Session memory collects scored context entries while an agent works; this module turns
the ones that clear the gate (``is_entry_distillable``) into reviewed, standalone lesson
documents in a dataset, so what one session learned is available to later sessions
through the ordinary graph and vector search. It is reached through
``cognee.session.distill_session`` and the ``distill_sessions`` stage of ``improve()``.
The lessons go through the regular ``add()`` + ``cognify()`` path under the
``session_learnings`` and ``session_learnings:<session_id>`` node sets plus the session's
pinned node set, so they are chunked, embedded, graphed and permission-checked like any
other data, and a node-set-scoped search finds them. The caller supplies the session and
a dataset the user can write to (and delete from, in coding mode); the watermark makes
repeated calls cheap.

Flow (curator calls parallel by batch; accept/write calls parallel by lesson):

1. LOAD    distillable session-context entries the watermark does not cover, plus the
           QA turns from the turn that produced the earliest such entry onward (older
           turns were already curated with the entries they produced).
2. CURATE  pack them into batches; one curator LLM call per batch. Every new entry is
           curated unless ``IMPROVE_DISTILL_MAX_BATCHES_PER_RUN`` caps the run. In coding
           mode, when more than one batch proposed lessons, one more call names the
           proposals that restate each other and they are folded (``merge_proposed_lessons``).
3. ACCEPT  per proposed lesson: search prior lessons/entities, then writer/rejecter LLM.
4. PERSIST render accepted lessons as documents; add + cognify them in one pass.

An entry is sealed (added to the watermark) once its curator batch completed and the
run's surviving lessons are published, whatever the writer did with the lessons:
processed once is processed. A batch whose curator call failed seals nothing, so only its
entries come back next run; the run still finishes by RAISING after publishing what
survived, so the failure is reported. A run cut short by an exhausted LLM budget, in the
curator or the writer phase, seals nothing and re-raises, so improve can stop.

In coding mode (SDK-1335) the same flow runs with the coding
prompts under ``prompts/coding/``, the typed ``Coding*`` models, the unit's request and
final answer pinned to every curator batch, the writer's compact STYLE line, evidence
rules on the lesson type, and typed lesson documents with ``State-Key`` replacement
(``lesson_store``). Unset, nothing here reads differently.
"""

import asyncio
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import UUID

from cognee.context_global_variables import session_user, set_database_global_context_variables
from cognee.exceptions import CogneeValidationError
from cognee.infrastructure.databases.vector import get_vector_engine_async
from cognee.infrastructure.llm.exceptions import LLMPaymentRequiredError
from cognee.infrastructure.llm.LLMGateway import LLMGateway
from cognee.infrastructure.llm.prompts import read_query_prompt
from cognee.infrastructure.session.coding_turns import parse_qa_context
from cognee.infrastructure.session.get_session_manager import get_session_manager
from cognee.infrastructure.session.session_context_builder import (
    clamped_net_helpfulness,
    coerce_active_context_entries,
)
from cognee.infrastructure.session.session_context_models import (
    MIN_GATE_CONFIDENCE,
    SessionContextEntry,
)
from cognee.infrastructure.session.session_node_set import (
    bridge_node_set,
    get_session_node_set,
)
from cognee.infrastructure.session.session_persist_watermark import (
    get_distilled_entry_ids,
    save_distilled_entry_ids,
)
from cognee.modules.data.methods import get_authorized_existing_datasets
from cognee.modules.data.models import Dataset
from cognee.modules.improve.config import coding_distillation_enabled, get_improve_config
from cognee.modules.improve.constants import SESSION_LEARNINGS_NODE_SET
from cognee.modules.pipelines.exceptions import AfterRunHookError
from cognee.modules.truth_subspace.constants import truth_session_node_set
from cognee.modules.users.methods import get_default_user
from cognee.modules.users.models import User
from cognee.shared.async_utils import gather_with_concurrency_limit
from cognee.shared.distillation import DistillationMode
from cognee.shared.logging_utils import get_logger

from .lesson_gate import GATE_PASSED, LessonGate, judge_statement
from .lesson_store import (
    LessonDocument,
    find_lessons_by_state_key,
    lesson_data_id,
    mentioned_files,
    pitfall_sessions,
    project_node_sets,
    render_coding_lesson_document,
    replace_superseded_lessons,
)
from .models import (
    CODING_WRITER_STYLE_LINE,
    CURATOR_BLOCKS_PER_BATCH,
    CURATOR_CONCURRENCY,
    GATE_WRITER_STYLE_LINE,
    GLOSSARY_ENTITIES_PER_LESSON,
    MAX_CANDIDATE_CHARS,
    MAX_QA_ANSWER_CHARS,
    MAX_QA_FEEDBACK_CHARS,
    MAX_QA_QUESTION_CHARS,
    NOVELTY_LESSONS_PER_LESSON,
    PITFALL_STATE_KEY_PREFIX,
    WRITER_CONCURRENCY,
    CodingCuratorBatchOutput,
    CodingWrittenLesson,
    CuratorBatchOutput,
    DistillationResult,
    DuplicateProposalGroups,
    ProposedLesson,
    WrittenLesson,
)

logger = get_logger("session_distillation")


class DistillationCallsFailedError(RuntimeError):
    """Some curator/writer LLM calls failed.

    Entries of completed curator batches are sealed; entries of failed batches are
    left for the next run. Lessons lost to failed writer calls are not retried.
    ``stored`` and ``rejected`` report the lessons of the calls that survived, as on
    ``DistillationResult``.
    """

    def __init__(self, message: str, stored: list[dict], rejected: list[dict]):
        super().__init__(message)
        self.stored = stored
        self.rejected = rejected


@dataclass
class CuratorBatch:
    """One curator call's input and the gated entries it covers."""

    text: str
    entry_ids: list[str]


@dataclass
class CuratorRun:
    """What the curator phase produced and which entries it got through."""

    proposed: list[ProposedLesson]
    failed_batches: int
    curated_entry_ids: set[str]
    budget_exhausted: bool = False


CURATOR_PROMPT_FILE = "session_distillation_curator_system.txt"
WRITER_PROMPT_FILE = "session_distillation_writer_system.txt"
MERGE_PROMPT_FILE = "session_distillation_merge_system.txt"
CODING_PROMPT_DIR = "coding"

# A candidate or statement that opens with this names a state key (coding mode).
STATE_KEY_RE = re.compile(r"^\s*\[state-key:\s*([^\]]+?)\s*\]\s*")


def distillation_prompt_file(name: str, coding: bool, gate: bool = False) -> str:
    """The prompt file for the mode: the coding copy lives under ``prompts/coding/``,
    and a run under the quality gate reads the gate's copy of it."""
    if gate:
        name = name.replace("_system.txt", "_gate_system.txt")
    return f"{CODING_PROMPT_DIR}/{name}" if coding else name


def candidate_state_key(content: str) -> str:
    match = STATE_KEY_RE.match(content or "")
    return match.group(1) if match else ""


def strip_state_key(text: str) -> str:
    return STATE_KEY_RE.sub("", text or "", count=1).strip()


# Node set marking distillate documents in the graph: used to tag them on write and to
# scope the novelty search to previously persisted lessons.
DISTILLATE_NODE_SET = [SESSION_LEARNINGS_NODE_SET]


@dataclass(frozen=True, slots=True)
class SessionDistillationScope:
    """Resolved identity for one session distillation run."""

    session_id: str
    user: User
    dataset: Dataset

    @property
    def user_id(self) -> str:
        return str(self.user.id)

    @property
    def dataset_id(self) -> str:
        return str(self.dataset.id)

    def result(
        self,
        status: str,
        documents: list[str] | None = None,
        uncurated_entries: int = 0,
        stored: list[dict] | None = None,
        rejected: list[dict] | None = None,
    ) -> DistillationResult:
        return DistillationResult(
            session_id=self.session_id,
            dataset_id=self.dataset_id,
            status=status,
            documents=documents or [],
            uncurated_entries=uncurated_entries,
            stored=stored or [],
            rejected=rejected or [],
        )


async def resolve_distillation_scope(
    *,
    session_id: str,
    dataset: str | UUID,
    user: User | None,
    replaces_lessons: bool = False,
) -> SessionDistillationScope:
    """The user and the dataset the lessons land in; ``replaces_lessons`` (coding mode)
    also requires delete permission, since a state key's older lessons are deleted."""
    resolved_user = user if user is not None else session_user.get()
    if resolved_user is None or getattr(resolved_user, "id", None) is None:
        resolved_user = await get_default_user()

    if dataset is None:
        raise CogneeValidationError(
            message=(
                "dataset is required so the distilled learnings land in the graph "
                "they should connect to."
            ),
            name="SessionDistillationError",
        )

    writable_datasets = await get_authorized_existing_datasets([dataset], "write", resolved_user)
    if not writable_datasets:
        raise CogneeValidationError(
            message=f"Dataset '{dataset}' not found or not writable for this user.",
            name="SessionDistillationError",
        )
    if replaces_lessons and not await get_authorized_existing_datasets(
        [dataset], "delete", resolved_user
    ):
        raise CogneeValidationError(
            message=(
                f"Dataset '{dataset}' is writable but not deletable for this user; coding "
                "distillation replaces older lessons with the same state key, which needs "
                "delete permission."
            ),
            name="SessionDistillationError",
        )

    return SessionDistillationScope(
        session_id=session_id,
        user=resolved_user,
        dataset=writable_datasets[0],
    )


def is_entry_distillable(entry: SessionContextEntry) -> bool:
    """Distillation gate: net helpfulness is not negative and confidence clears the threshold.

    Net helpfulness is helpful_count minus harmful_count, clamped exactly as the session
    ranker scores it. One misread harmful rating no longer disqualifies an entry forever:
    an entry rated harmful once and helpful three times is distillable.
    """
    return clamped_net_helpfulness(entry) >= 0 and entry.confidence >= MIN_GATE_CONFIDENCE


async def load_distillable_context_entries(
    scope: SessionDistillationScope,
) -> list[SessionContextEntry]:
    """Load the session's context entries and keep the distillable ones.

    Split from the QA load on purpose: this read decides the two cheap exits
    (``no_gated_entries``, ``no_new_entries``), and the default debounce runs
    distillation after every ``remember(session_id=...)`` — the full QA history
    must not be loaded and dumped just to conclude there is nothing to do.
    """
    session_manager = get_session_manager()
    context_rows = await session_manager.get_session_context_entries(
        user_id=scope.user_id,
        session_id=scope.session_id,
    )
    return [
        entry
        for entry in coerce_active_context_entries(context_rows)
        if is_entry_distillable(entry)
    ]


def _row_dicts(raw_qa) -> list[dict]:
    return [
        entry.model_dump() if hasattr(entry, "model_dump") else dict(entry)
        for entry in (raw_qa if isinstance(raw_qa, list) else [])
    ]


def newest_qa_row(qa_rows: list[dict]) -> dict | None:
    return max(qa_rows, key=lambda row: row.get("time") or "", default=None)


def rows_for_entries(qa_rows: list[dict], entries: list[SessionContextEntry]) -> list[dict]:
    """The turns the entries were learned in, in time order: the rows their
    ``source_qa_ids`` name, plus the newest row when an entry names none (a candidate
    written before the link existed is judged against the newest turn, as before)."""
    rows_by_id = {str(row.get("qa_id") or ""): row for row in qa_rows}
    wanted: dict[str, dict] = {}
    for entry in entries:
        linked = [qa_id for qa_id in entry.source_qa_ids if qa_id in rows_by_id]
        if not linked:
            newest = newest_qa_row(qa_rows)
            linked = [str(newest.get("qa_id") or "")] if newest is not None else []
        for qa_id in linked:
            wanted[qa_id] = rows_by_id[qa_id]
    return sorted(wanted.values(), key=lambda row: row.get("time") or "")


async def load_turn_qa_rows(
    scope: SessionDistillationScope, entries: list[SessionContextEntry]
) -> list[dict]:
    """The QA turns the coding candidates were learned in (see ``rows_for_entries``)."""
    session_manager = get_session_manager()
    raw_qa = await session_manager.get_session(
        user_id=scope.user_id, session_id=scope.session_id, formatted=False
    )
    return rows_for_entries(_row_dicts(raw_qa), entries)


async def load_session_qa_rows(
    scope: SessionDistillationScope, since: datetime | None
) -> list[dict]:
    """Load the session's QA turns for curator batching — only after the exits.

    With ``since``, only the turns from the one that produced the earliest new
    entry onward are read: the ones stored at or after it plus the one just
    before it. The analysis that writes an entry runs while a turn is answered,
    before that turn's QA row is stored, and it judges the turn before, so the
    entry's time falls after the turn it is about. Older turns were already sent
    with the entries they produced; the cache filters them out instead of this
    process reading the whole session every run.
    """
    session_manager = get_session_manager()
    raw_qa = await session_manager.get_session(
        user_id=scope.user_id,
        session_id=scope.session_id,
        formatted=False,
        since=since,
        lead_in=1 if since is not None else 0,
    )
    return _row_dicts(raw_qa)


def earliest_entry_time(entries: list[SessionContextEntry]) -> datetime | None:
    """The earliest ``created_at`` among the entries, aware (naive is UTC); None if unset."""
    times = []
    for entry in entries:
        if not entry.created_at:
            continue
        parsed = datetime.fromisoformat(entry.created_at)
        times.append(parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc))
    return min(times, default=None)


def select_curator_inputs(
    qa_rows: list[dict],
    new_entries: list[SessionContextEntry],
    max_batches: int,
    *,
    pin_turns: bool = False,
) -> tuple[list[dict], list[SessionContextEntry]]:
    """Pick what one run curates.

    With ``max_batches`` 0 everything goes: every new entry and every turn given.
    With a cap, the run packs into at most that many batches: new entries first,
    highest confidence then most recent; QA turns fill the remaining blocks, most
    recent first. Entries left out are still sealed by the watermark when the run
    completes, so a capped run trades the overflow for a bounded run. With
    ``pin_turns`` (coding mode) the turns are pinned to the batches, not packed into
    them, so every turn stays.
    """
    if max_batches == 0:
        return qa_rows, list(new_entries)
    budget = max_batches * CURATOR_BLOCKS_PER_BATCH
    entries = sorted(
        new_entries, key=lambda entry: (entry.confidence, entry.created_at or ""), reverse=True
    )[:budget]
    if pin_turns:
        return qa_rows, entries
    qa_budget = budget - len(entries)
    recent_qa = sorted(qa_rows, key=lambda row: row.get("time") or "")[-qa_budget:]
    return (recent_qa if qa_budget else []), entries


def build_curator_batches(
    qa_rows: list[dict],
    context_entries: list[SessionContextEntry],
    *,
    pin_turns: bool = False,
) -> list[CuratorBatch]:
    """Pack the session timeline into coarse, size-safe chronological batches.

    With ``pin_turns`` (coding mode) the turns are not part of the timeline: the
    candidates alone fill the batches, in the order of the turns they were learned
    in (``source_qa_ids``), and each batch opens with the turns of its candidates,
    so each curator call judges a candidate against the request and final answer it
    came from. A candidate that names no turn is judged against the newest one.
    """
    if pin_turns:
        return _pinned_curator_batches(qa_rows, context_entries)

    timeline: list[tuple[str, str, str | None]] = []
    for row in qa_rows:
        timeline.append((row.get("time") or "", _turn_block(row), None))
    for entry in context_entries:
        timeline.append((entry.created_at or "", _candidate_block(entry), entry.id))
    timeline.sort(key=lambda item: item[0])
    timeline = [item for item in timeline if item[1]]

    batches: list[CuratorBatch] = []
    for index in range(0, len(timeline), CURATOR_BLOCKS_PER_BATCH):
        chunk = timeline[index : index + CURATOR_BLOCKS_PER_BATCH]
        batches.append(
            CuratorBatch(
                text="\n\n".join(block for _timestamp, block, _entry_id in chunk),
                entry_ids=[entry_id for _timestamp, _block, entry_id in chunk if entry_id],
            )
        )
    return batches


def _turn_block(row: dict) -> str:
    """A turn as the curator sees it; "" when the row has neither question nor answer."""
    question = " ".join((row.get("question") or "").split())[:MAX_QA_QUESTION_CHARS]
    answer = " ".join((row.get("answer") or "").split())[:MAX_QA_ANSWER_CHARS]
    if not question and not answer:
        return ""
    block = f"User: {question}\nAssistant: {answer}"
    feedback_text = " ".join((row.get("feedback_text") or "").split())[:MAX_QA_FEEDBACK_CHARS]
    if feedback_text:
        block += f"\nUser feedback on this answer: {feedback_text}"
    return block


def _candidate_block(entry: SessionContextEntry) -> str:
    content = " ".join(entry.content.split())[:MAX_CANDIDATE_CHARS]
    return f"Candidate {entry.id} [{entry.context_profile}/{entry.section}]: {content}"


def entry_turns(entry: SessionContextEntry, qa_rows: list[dict]) -> list[dict]:
    """The rows of the turns the entry was learned in, in time order; the newest row
    when it names none."""
    rows_by_id = {str(row.get("qa_id") or ""): row for row in qa_rows}
    linked = [rows_by_id[qa_id] for qa_id in entry.source_qa_ids if qa_id in rows_by_id]
    if not linked:
        newest = newest_qa_row(qa_rows)
        linked = [newest] if newest is not None else []
    return sorted(linked, key=lambda row: row.get("time") or "")


def _pinned_curator_batches(
    qa_rows: list[dict], context_entries: list[SessionContextEntry]
) -> list[CuratorBatch]:
    turns_of = {entry.id: entry_turns(entry, qa_rows) for entry in context_entries}
    ordered = sorted(
        context_entries,
        key=lambda entry: (
            turns_of[entry.id][0].get("time") or "" if turns_of[entry.id] else "",
            entry.created_at or "",
        ),
    )
    batches: list[CuratorBatch] = []
    for index in range(0, len(ordered), CURATOR_BLOCKS_PER_BATCH):
        chunk = ordered[index : index + CURATOR_BLOCKS_PER_BATCH]
        pinned: dict[str, str] = {}
        for entry in chunk:
            for row in turns_of[entry.id]:
                pinned.setdefault(str(row.get("qa_id") or ""), _turn_block(row))
        blocks = [block for block in pinned.values() if block]
        blocks += [_candidate_block(entry) for entry in chunk]
        batches.append(
            CuratorBatch(text="\n\n".join(blocks), entry_ids=[entry.id for entry in chunk])
        )
    return batches


async def curate_batch(
    batch_text: str, *, coding: bool = False, gate: bool = False
) -> list[ProposedLesson] | None:
    """One curator call over one batch slice; ``gate`` selects the quality gate's prompt.

    ``None`` means the call FAILED (missing prompt, LLM error) — distinct from
    ``[]``, the curator deciding nothing in the batch is durable. The caller
    must not seal entries behind a failed call as if they were curated. An
    exhausted LLM budget is raised, not swallowed: every later call would fail
    the same way, and improve stops the run on it.
    """
    prompt_file = distillation_prompt_file(CURATOR_PROMPT_FILE, coding, gate)
    system_prompt = read_query_prompt(prompt_file)
    if not system_prompt:
        logger.warning("Distillation curator prompt not found: %s", prompt_file)
        return None
    try:
        result = await LLMGateway.acreate_structured_output(
            text_input=batch_text,
            system_prompt=system_prompt,
            response_model=CodingCuratorBatchOutput if coding else CuratorBatchOutput,
        )
        return list(result.lessons)
    except LLMPaymentRequiredError:
        raise
    except Exception as error:
        logger.warning("Distillation curator batch failed: %s", error, exc_info=True)
        return None


async def find_duplicate_proposals(proposed: list[ProposedLesson]) -> list[list[int]] | None:
    """One LLM call that names the proposals stating the same fact (coding mode).

    The input is the numbered working statements and nothing else, and the answer is
    groups of numbers, so the call stays small however long the session was. ``None``
    means the call FAILED; ``[]`` that nothing is a duplicate. An exhausted LLM budget
    is raised, like in ``curate_batch``.
    """
    prompt_file = distillation_prompt_file(MERGE_PROMPT_FILE, True)
    system_prompt = read_query_prompt(prompt_file)
    if not system_prompt:
        logger.warning("Distillation merge prompt not found: %s", prompt_file)
        return None
    lines = [
        f"{number}. {' '.join(strip_state_key(lesson.working_statement).split())}"
        for number, lesson in enumerate(proposed, start=1)
    ]
    try:
        result = await LLMGateway.acreate_structured_output(
            text_input="\n".join(lines),
            system_prompt=system_prompt,
            response_model=DuplicateProposalGroups,
        )
        return [list(group) for group in result.groups]
    except LLMPaymentRequiredError:
        raise
    except Exception as error:
        logger.warning("Distillation duplicate check failed: %s", error, exc_info=True)
        return None


def proposal_key(lesson: ProposedLesson, entries_by_id: dict) -> str:
    """The key the proposal's lesson would be stored under (``lesson_key``): a curator
    key makes it a state lesson, without one it is untyped until the writer types it."""
    state_key = str(getattr(lesson, "state_key", "") or "").strip()
    members = [
        entries_by_id[entry_id] for entry_id in lesson.member_entry_ids if entry_id in entries_by_id
    ]
    return lesson_key("state" if state_key else "other", state_key, members)[1]


def merge_duplicate_proposals(
    proposed: list[ProposedLesson], groups: list[list[int]], keys: list[str]
) -> list[ProposedLesson]:
    """Fold each group of duplicate proposals into one of them; every other proposal
    stays exactly as it was.

    ``groups`` holds 1-based numbers into ``proposed`` and ``keys`` each proposal's
    ``proposal_key``. The group keeps one proposal unchanged, its last keyed one (the
    newest state, the proposals being in turn order) or else its first, and gives it
    the members of the others. Nothing is trusted beyond that: a number out of range
    or already used by an earlier group is skipped, a group left with fewer than two
    proposals does nothing, and a group that spans two different keys does nothing,
    since a footprint and a pitfall are never one lesson.
    """
    absorbed_by: dict[int, int] = {}
    taken: set[int] = set()
    for group in groups:
        indexes = sorted(
            {
                number - 1
                for number in group
                if isinstance(number, int)
                and 1 <= number <= len(proposed)
                and number - 1 not in taken
            }
        )
        if len(indexes) < 2 or len({keys[index] for index in indexes} - {""}) > 1:
            continue
        keyed = [index for index in indexes if keys[index]]
        kept = keyed[-1] if keyed else indexes[0]
        taken.update(indexes)
        for index in indexes:
            if index != kept:
                absorbed_by[index] = kept
    merged: list[ProposedLesson] = []
    for index, lesson in enumerate(proposed):
        if index in absorbed_by:
            continue
        members = list(lesson.member_entry_ids)
        for other, kept in absorbed_by.items():
            if kept == index:
                members.extend(proposed[other].member_entry_ids)
        if len(members) > len(lesson.member_entry_ids):
            lesson = lesson.model_copy(update={"member_entry_ids": list(dict.fromkeys(members))})
        merged.append(lesson)
    return merged


async def merge_proposed_lessons(
    proposed: list[ProposedLesson], context_entries: list[SessionContextEntry]
) -> list[ProposedLesson]:
    """Remove the duplicates among the proposals of several batches (coding mode).

    Each batch is curated on its own, with the turns of its candidates pinned, so
    batches of one turn all see the same final answer and propose the same headline
    facts; nothing compared them, and one session stored several lessons per fact.
    One call names the duplicates (``find_duplicate_proposals``) and the code folds
    them (``merge_duplicate_proposals``), so the step can only remove a restatement:
    no proposal is rewritten, re-judged or dropped. Fail-open: a failed call keeps
    the proposals as they were; an exhausted budget is raised.
    """
    if len(proposed) < 2:
        return proposed
    groups = await find_duplicate_proposals(proposed)
    if not groups:
        if groups is None:
            logger.info(
                "Coding distillation: duplicate check over %d proposals failed; keeping "
                "them as they were",
                len(proposed),
            )
        return proposed
    entries_by_id = {entry.id: entry for entry in context_entries}
    keys = [proposal_key(lesson, entries_by_id) for lesson in proposed]
    merged = merge_duplicate_proposals(proposed, groups, keys)
    if len(merged) < len(proposed):
        logger.info(
            "Coding distillation: %d of %d proposals from several curator batches restated "
            "another one and were folded into it",
            len(proposed) - len(merged),
            len(proposed),
        )
    return merged


async def propose_lessons(
    qa_rows: list[dict],
    context_entries: list[SessionContextEntry],
    *,
    coding: bool = False,
    gate: bool = False,
) -> CuratorRun:
    """Pack session inputs into curator batches, then flatten proposed lessons.

    ``curated_entry_ids`` holds the entries of every batch whose call completed;
    a failed curator call is not "nothing durable found", so its entries are
    left out and ``failed_batches`` counts it. Once one call reports an
    exhausted budget the remaining batches are skipped, not called, and
    ``budget_exhausted`` is set.
    """
    batches = build_curator_batches(qa_rows, context_entries, pin_turns=coding)
    if not batches:
        return CuratorRun(proposed=[], failed_batches=0, curated_entry_ids=set())

    budget_exhausted = False

    async def run_batch(batch: CuratorBatch) -> list[ProposedLesson] | None:
        nonlocal budget_exhausted
        if budget_exhausted:
            return None
        try:
            return await curate_batch(batch.text, coding=coding, gate=gate)
        except LLMPaymentRequiredError:
            budget_exhausted = True
            return None

    curator_calls = [lambda batch=batch: run_batch(batch) for batch in batches]
    per_batch = await gather_with_concurrency_limit(curator_calls, CURATOR_CONCURRENCY)

    proposed = [
        lesson
        for batch_lessons in per_batch
        if batch_lessons is not None
        for lesson in batch_lessons
    ]
    if coding and not budget_exhausted and sum(1 for lessons in per_batch if lessons) > 1:
        try:
            proposed = await merge_proposed_lessons(proposed, context_entries)
        except LLMPaymentRequiredError:
            budget_exhausted = True
    curated_entry_ids = {
        entry_id
        for batch, batch_lessons in zip(batches, per_batch)
        if batch_lessons is not None
        for entry_id in batch.entry_ids
    }
    failed_batches = sum(1 for batch_lessons in per_batch if batch_lessons is None)
    return CuratorRun(
        proposed=proposed,
        failed_batches=failed_batches,
        curated_entry_ids=curated_entry_ids,
        budget_exhausted=budget_exhausted,
    )


async def search_payload_texts(
    vector_engine,
    collection: str,
    limit: int,
    *,
    query_text: str | None = None,
    query_vector: list | None = None,
    node_name: list[str] | None = None,
    node_name_filter_operator: str = "OR",
    project_scope: tuple[str, ...] | None = None,
) -> list[str]:
    """Vector-search one collection and return de-duplicated payload texts; [] on failure.

    With ``project_scope`` only hits whose node sets name exactly that project scope
    (``lesson_store.project_node_sets``) are kept.
    """
    try:
        results = await vector_engine.search(
            collection,
            query_text=query_text,
            query_vector=query_vector,
            limit=limit,
            include_payload=True,
            node_name=node_name,
            node_name_filter_operator=node_name_filter_operator,
        )
    except Exception as error:
        logger.debug("Distillation search on %s failed open: %s", collection, error, exc_info=True)
        return []

    texts: list[str] = []
    seen = set()
    for result in results or []:
        payload = getattr(result, "payload", None)
        if not isinstance(payload, dict):
            continue
        if project_scope is not None and (
            project_node_sets(payload.get("belongs_to_set") or []) != project_scope
        ):
            continue
        text = payload.get("text") or payload.get("name")
        if not text:
            continue
        text = str(text).strip()
        key = text.casefold()
        if text and key not in seen:
            texts.append(text)
            seen.add(key)
    return texts


def recase_glossary(glossary: list[str], texts: list[str]) -> list[str]:
    """Glossary names as the session's own text spells them, where it spells them.

    The graph stores entity names in lower case (``marktaskcommand``); the lesson must
    name symbols as the repository does (``MarkTaskCommand``). A case-insensitive match
    in the proposed statement or its member candidates supplies the casing.
    """
    corpus = "\n".join(texts)
    recased = []
    for name in glossary:
        match = re.search(re.escape(name), corpus, re.IGNORECASE) if name else None
        recased.append(match.group(0) if match else name)
    return recased


def build_writer_input(
    lesson: ProposedLesson,
    members: list[SessionContextEntry],
    prior_lessons: list[str],
    glossary: list[str],
    *,
    coding: bool = False,
    gate: bool = False,
) -> str:
    sections = [f"PROPOSED LESSON:\n{lesson.working_statement}"]
    state_key = getattr(lesson, "state_key", "") if coding else ""
    if state_key:
        sections.append(f"PROPOSED STATE KEY:\n{state_key}")
    if members:
        sections.append(
            "MEMBER ENTRIES:\n" + "\n".join(f"- {member.content}" for member in members)
        )
    if prior_lessons:
        sections.append(
            "SIMILAR EXISTING LESSONS:\n" + "\n".join(f"- {prior}" for prior in prior_lessons)
        )
    if coding and glossary:
        glossary = recase_glossary(
            glossary, [lesson.working_statement, *(member.content for member in members)]
        )
    if glossary:
        sections.append("ENTITY GLOSSARY:\n" + "\n".join(f"- {name}" for name in glossary))
    if coding:
        sections.append(GATE_WRITER_STYLE_LINE if gate else CODING_WRITER_STYLE_LINE)
    return "\n\n".join(sections)


async def write_or_reject(
    lesson: ProposedLesson,
    members: list[SessionContextEntry],
    prior_lessons: list[str],
    glossary: list[str],
    *,
    coding: bool = False,
    gate: bool = False,
) -> WrittenLesson | None:
    """One writer/rejecter call for one proposed lesson; ``gate`` selects the quality
    gate's prompt, which also judges its second part.

    ``None`` means the call FAILED (missing prompt, LLM error); a rejection is
    a ``WrittenLesson`` with ``accept=False``. The caller counts failures so a
    writer outage is never mistaken for "every lesson rejected".
    """
    prompt_file = distillation_prompt_file(WRITER_PROMPT_FILE, coding, gate)
    system_prompt = read_query_prompt(prompt_file)
    if not system_prompt:
        logger.warning("Distillation writer prompt not found: %s", prompt_file)
        return None

    text_input = build_writer_input(
        lesson, members, prior_lessons, glossary, coding=coding, gate=gate
    )
    try:
        return await LLMGateway.acreate_structured_output(
            text_input=text_input,
            system_prompt=system_prompt,
            response_model=CodingWrittenLesson if coding else WrittenLesson,
        )
    except LLMPaymentRequiredError:
        raise
    except Exception as error:
        logger.warning("Distillation writer call failed: %s", error, exc_info=True)
        return None


def is_failed_trace_candidate(entry: SessionContextEntry) -> bool:
    """A ``failure_lessons`` candidate built from an errored trace (it links the trace)."""
    return entry.section == "failure_lessons" and bool(entry.source_trace_ids)


def member_pitfall_key(members: list[SessionContextEntry]) -> str:
    """The pitfall key of the first repeated-error candidate among ``members``, else ``""``."""
    for member in members:
        key = candidate_state_key(member.content)
        if key.startswith(PITFALL_STATE_KEY_PREFIX):
            return key
    return ""


def lesson_key(
    lesson_type: str, state_key: str, members: list[SessionContextEntry]
) -> tuple[str, str]:
    """The ``(type, state key)`` a coding lesson is stored under; the one rule for it.

    A lesson is the pitfall of a repeated-error candidate among its members (one with a
    ``pitfall:`` key) only when the writer typed it ``pitfall``, or left it untyped
    (``other``) with no key of its own: a footprint, a location or a convention that
    cites the candidate keeps its type and key, and does not take over the pitfall.
    A ``pitfall`` with no failed-trace candidate behind it is a ``change``. Only state
    and pitfall lessons keep a key.
    """
    state_key = state_key.strip()
    pitfall_key = member_pitfall_key(members)
    claims_pitfall = lesson_type == "pitfall" or (lesson_type == "other" and not state_key)
    if pitfall_key and claims_pitfall:
        lesson_type, state_key = "pitfall", pitfall_key
    elif lesson_type == "pitfall" and not any(is_failed_trace_candidate(m) for m in members):
        lesson_type, state_key = "change", ""
    if lesson_type not in ("state", "pitfall"):
        state_key = ""
    return lesson_type, state_key


def keep_state_key_update(
    proposed: ProposedLesson, written: CodingWrittenLesson, members: list[SessionContextEntry]
) -> CodingWrittenLesson:
    """``already_known`` never applies to a keyed lesson (coding mode).

    A state lesson replaces the earlier lesson with its key, so a changed state is new
    by definition; a pitfall seen again is the recurrence its ``seen in N sessions``
    count is there for. When the writer still rejects one as known, the curator's
    working statement is written under the key instead of dropping the update.
    """
    if written.accept or written.reason != "already_known":
        return written
    state_key = str(getattr(proposed, "state_key", "") or "").strip()
    if state_key:
        lesson_type = "state"
    else:
        # Only the pitfall itself is kept: the writer typed the rejected lesson a
        # pitfall, or the proposal is nothing but failed-trace candidates. A rejection
        # left untyped (``other``, the default) with other members is a location or
        # convention that cites the candidate, and stays rejected.
        is_pitfall = written.lesson_type == "pitfall" or (
            bool(members) and all(is_failed_trace_candidate(member) for member in members)
        )
        if not is_pitfall:
            return written
        lesson_type, state_key = "pitfall", member_pitfall_key(members)
    if not state_key:
        return written
    logger.info(
        "Coding distillation: keeping %s-key update '%s' the writer called known",
        lesson_type,
        state_key,
    )
    return CodingWrittenLesson(
        accept=True,
        statement=strip_state_key(proposed.working_statement),
        lesson_type=lesson_type,
        state_key=state_key,
    )


def apply_evidence_rules(
    lesson: CodingWrittenLesson, members: list[SessionContextEntry]
) -> CodingWrittenLesson:
    """Make the lesson type match its evidence (coding mode).

    The type and key follow ``lesson_key``, and a key the writer echoed into the
    statement is stripped. Every type the rules change is logged.
    """
    if not lesson.accept:
        return lesson
    lesson_type, state_key = lesson_key(lesson.lesson_type, lesson.state_key, members)
    if lesson_type != lesson.lesson_type:
        logger.info(
            "Coding distillation: lesson typed '%s' by the writer stored as '%s'%s",
            lesson.lesson_type,
            lesson_type,
            f" with key '{state_key}'" if state_key else " (no failed trace behind it)",
        )
    return lesson.model_copy(
        update={
            "lesson_type": lesson_type,
            "state_key": state_key,
            "statement": strip_state_key(lesson.statement),
        }
    )


def lesson_turn_context(members: list[SessionContextEntry], qa_rows: list[dict]) -> dict:
    """The context JSON of the newest turn the lesson's members were learned in (the
    newest turn of the session when they name none)."""
    rows = [row for member in members for row in entry_turns(member, qa_rows)]
    newest = newest_qa_row(rows) if rows else newest_qa_row(qa_rows)
    return parse_qa_context(newest.get("context") if newest else "")


def lesson_qa_ids(members: list[SessionContextEntry], qa_rows: list[dict]) -> list[str]:
    """The ids of the turns the lesson's members name as their source, oldest first,
    each once.

    Only the turns the members name count (``source_qa_ids``): a lesson whose members
    name none has no recorded source, and the list is empty. ``entry_turns`` is not
    used here, because it falls back to the session's newest turn, which is right for
    the writer's context and wrong for a source.
    """
    rows_by_id = {str(row.get("qa_id") or ""): row for row in qa_rows}
    rows = [
        rows_by_id[qa_id]
        for member in members
        for qa_id in member.source_qa_ids
        if qa_id and qa_id in rows_by_id
    ]
    rows.sort(key=lambda row: row.get("time") or "")
    return list(dict.fromkeys(str(row["qa_id"]) for row in rows))


async def evaluate_proposed_lesson(
    vector_engine,
    lesson: ProposedLesson,
    entries_by_id: dict,
    *,
    coding: bool = False,
    qa_rows: list[dict] | None = None,
    gate: LessonGate | None = None,
    session_id: str = "",
) -> WrittenLesson | None:
    """The writer's decision on one proposed lesson, with what the run knows attached.

    In coding mode the lesson gets the context and ids of its turns. Under the quality
    gate an accepted lesson is also put through the gate's first part, with the
    session and its turns as its source. A statement the writer did not write (the
    curator's working statement that ``keep_state_key_update`` restores) is put
    through the gate's second part too (``judge_statement``), which the writer call
    covers for every other lesson.
    """
    members = [
        entries_by_id[entry_id] for entry_id in lesson.member_entry_ids if entry_id in entries_by_id
    ]
    prior_lessons, glossary = await asyncio.gather(
        search_payload_texts(
            vector_engine,
            "DocumentChunk_text",
            NOVELTY_LESSONS_PER_LESSON,
            query_text=lesson.working_statement,
            node_name=DISTILLATE_NODE_SET,
        ),
        search_payload_texts(
            vector_engine,
            "Entity_name",
            GLOSSARY_ENTITIES_PER_LESSON,
            query_text=lesson.working_statement,
        ),
    )
    written = await write_or_reject(
        lesson, members, prior_lessons, glossary, coding=coding, gate=gate is not None
    )
    if coding and isinstance(written, CodingWrittenLesson):
        kept = keep_state_key_update(lesson, written, members)
        restored = kept is not written
        written = apply_evidence_rules(kept, members)
        qa_ids = lesson_qa_ids(members, qa_rows or [])
        written = written.with_turn_context(lesson_turn_context(members, qa_rows or []), qa_ids)
        if gate is not None and written.accept and written.statement.strip():
            check = await gate.check_statement(
                written.statement, has_source=bool(session_id and qa_ids)
            )
            reason = check.reason
            if reason is None and restored:
                reason = await judge_statement(written.statement)
            written = written.with_gate_check(reason, check.stamps)
    return written


async def accept_proposed_lessons(
    scope: SessionDistillationScope,
    proposed: list[ProposedLesson],
    context_entries: list[SessionContextEntry],
    *,
    coding: bool = False,
    qa_rows: list[dict] | None = None,
    gate: LessonGate | None = None,
    rejected: list[dict] | None = None,
) -> tuple[list[WrittenLesson], int]:
    """Returns ``(accepted lessons, failed writer calls)`` — see write_or_reject.

    In coding mode ``qa_rows`` are the turns the entries were learned in; each
    accepted lesson gets the context of its turn (``CodingWrittenLesson.turn_context``).
    With ``gate`` a lesson the writer accepted must also pass the quality gate's first
    part. Every lesson the writer or the gate rejected is appended to ``rejected`` as
    ``{"statement", "reason"}``.
    Raises ``LLMPaymentRequiredError`` once a writer call reports an exhausted
    budget; the remaining calls are skipped, not made.
    """
    entries_by_id = {entry.id: entry for entry in context_entries}
    budget_exhausted = False

    async def write_lesson(lesson: ProposedLesson, vector_engine) -> WrittenLesson | None:
        nonlocal budget_exhausted
        if budget_exhausted:
            return None
        try:
            return await evaluate_proposed_lesson(
                vector_engine,
                lesson,
                entries_by_id,
                coding=coding,
                qa_rows=qa_rows,
                gate=gate,
                session_id=scope.session_id,
            )
        except LLMPaymentRequiredError:
            budget_exhausted = True
            return None

    async with set_database_global_context_variables(scope.dataset.id, scope.dataset.owner_id):
        vector_engine = await get_vector_engine_async()
        writer_calls = [
            lambda lesson=lesson: write_lesson(lesson, vector_engine) for lesson in proposed
        ]
        decisions = await gather_with_concurrency_limit(writer_calls, WRITER_CONCURRENCY)

    if budget_exhausted:
        raise LLMPaymentRequiredError(
            f"session {scope.session_id}: LLM budget exhausted while writing lessons"
        )

    accepted = []
    for proposal, lesson in zip(proposed, decisions, strict=True):
        if lesson is None:
            continue
        gate_reason = getattr(lesson, "gate_reason", None)
        if lesson.accept and lesson.statement.strip() and not gate_reason:
            accepted.append(lesson)
        elif rejected is not None and (gate_reason or not lesson.accept):
            rejected.append(
                {
                    "statement": lesson.statement.strip()
                    or strip_state_key(proposal.working_statement),
                    "reason": gate_reason or lesson.reason,
                }
            )
    failed_calls = sum(1 for lesson in decisions if lesson is None)
    return accepted, failed_calls


def render_lesson_document(
    lesson: WrittenLesson,
    *,
    session_id: str,
) -> str:
    """Render ONE accepted lesson as a standalone markdown document.

    The template — not the LLM — controls the format. One document per lesson, so each
    learning is an independently identifiable unit in the graph. The document carries no
    run date: an identical lesson re-accepted on a later run must hash identically so
    add()'s content dedup absorbs it instead of storing a second copy.
    """
    statement = lesson.statement.strip()
    why = lesson.why_learned.strip().rstrip(".")
    body = f"{statement} ({why}.)" if why else statement
    return f"# Session learning (session {session_id})\n\n{body}\n"


def lesson_metadata(
    lesson: CodingWrittenLesson,
    scope,
    qa_context: dict,
    seen: list[str] | None,
    node_set: list[str] | None = None,
) -> dict:
    """The metadata of one coding lesson: stored as ``Data.external_metadata`` (SDK-1336
    reads it from the listing) and as ``Data.system_metadata`` (what the lesson store reads).

    ``seen`` is the list of sessions a pitfall was seen in, this one included; it is
    stored as ``seen_sessions`` with its length as ``seen_in_sessions``.
    ``project_node_sets`` is the lesson's project scope (``node_set`` minus the
    distillation's own sets): the listing does not expose ``Data.node_set``, so this is
    how the plugin keeps another repository's lessons out of its memory block.
    """
    metadata = {
        "lesson_type": lesson.lesson_type,
        "state_key": lesson.state_key,
        "session_id": scope.session_id,
        "session_date": str(qa_context.get("date") or ""),
        "git_commit": str(qa_context.get("end_commit") or qa_context.get("start_commit") or ""),
        "git_branch": str(qa_context.get("branch") or ""),
        "files": mentioned_files(lesson.statement),
        "project_node_sets": list(project_node_sets(node_set or [])),
        "qa_ids": list(lesson.qa_ids),
    }
    if lesson.gate_checked:
        metadata["gate_status"] = GATE_PASSED
        metadata["stamps"] = list(lesson.stamps)
    if seen is not None:
        metadata["seen_sessions"] = list(seen)
        metadata["seen_in_sessions"] = len(seen)
    return metadata


def newest_per_state_key(lessons: list[CodingWrittenLesson]) -> list[CodingWrittenLesson]:
    """One lesson per state key, the one accepted last (the candidates are curated in
    turn order), in the order given; unkeyed lessons are kept as they are. A key names
    one lesson, so two turns that each update ``test-baseline`` store the later state."""
    last = {lesson.state_key: index for index, lesson in enumerate(lessons) if lesson.state_key}
    kept = [
        lesson
        for index, lesson in enumerate(lessons)
        if not lesson.state_key or last[lesson.state_key] == index
    ]
    if len(kept) < len(lessons):
        logger.info(
            "Coding distillation: %d earlier lesson(s) superseded within the run by a later "
            "lesson with the same state key",
            len(lessons) - len(kept),
        )
    return kept


async def build_coding_lesson_documents(
    scope: SessionDistillationScope,
    accepted: list[CodingWrittenLesson],
    node_set: list[str],
) -> list[LessonDocument]:
    """Render the accepted lessons, each with the metadata of its own turn; a pitfall's
    count reads the key's lessons in the project scope of ``node_set`` (the set the
    documents are added under)."""
    documents = []
    for lesson in accepted:
        seen = None
        if lesson.lesson_type == "pitfall" and lesson.state_key:
            rows = await find_lessons_by_state_key(scope.dataset.id, lesson.state_key, node_set)
            seen = pitfall_sessions(rows, scope.session_id)
        text = render_coding_lesson_document(
            lesson.statement,
            session_id=scope.session_id,
            lesson_type=lesson.lesson_type,
            state_key=lesson.state_key,
            seen_in_sessions=len(seen) if seen is not None else None,
        )
        documents.append(
            LessonDocument(
                text=text,
                metadata=lesson_metadata(lesson, scope, lesson.turn_context, seen, node_set),
                data_id=lesson_data_id(scope.dataset.id, text),
                statement=lesson.statement.strip(),
            )
        )
    return documents


async def _lesson_node_set(scope: SessionDistillationScope) -> list[str]:
    # Lessons inherit the session's pinned node set, like the Q&A and trace
    # bridges do, so a node_name-scoped recall also sees what the session taught.
    session_node_set = await get_session_node_set(
        get_session_manager(), scope.user_id, scope.session_id
    )
    return bridge_node_set(
        [*DISTILLATE_NODE_SET, truth_session_node_set(scope.session_id)], session_node_set
    )


async def publish_distilled_lessons(
    scope: SessionDistillationScope,
    accepted: list[WrittenLesson],
    *,
    coding: bool = False,
    stored: list[dict] | None = None,
) -> list[str]:
    """Store the accepted lessons as documents.

    Each coding lesson that is added is appended to ``stored`` as ``{"data_id",
    "statement", "lesson_type"}``.

    Coding lessons are added as ``DataItem``s with their metadata and a deterministic
    id, and once they are in the graph the lessons of the same project scope with one
    of their state keys are reduced to the newest (``replace_superseded_lessons``), so
    a state key always names one lesson. The replacement also runs when only the step
    after the lessons' cognify failed (``AfterRunHookError``, the lessons landed); that
    error is raised once the replacement is done.
    """
    # Imported lazily to avoid a circular import through the cognee package root.
    from cognee.api.v1.add import add
    from cognee.api.v1.cognify import cognify

    node_set = await _lesson_node_set(scope)
    if not coding:
        documents = [
            render_lesson_document(lesson, session_id=scope.session_id) for lesson in accepted
        ]
        await add(documents, dataset_id=scope.dataset.id, user=scope.user, node_set=node_set)
        await cognify(datasets=[scope.dataset.id], user=scope.user)
        return documents

    from cognee.tasks.ingestion.data_item import DataItem

    if not all(isinstance(lesson, CodingWrittenLesson) for lesson in accepted):
        raise TypeError("coding distillation publishes CodingWrittenLesson items only")
    coding_lessons = newest_per_state_key(
        [lesson for lesson in accepted if isinstance(lesson, CodingWrittenLesson)]
    )
    lessons = await build_coding_lesson_documents(scope, coding_lessons, node_set)
    items = [
        DataItem(
            data=lesson.text,
            external_metadata=lesson.metadata,
            # The copy the lesson store trusts: users cannot write system_metadata.
            system_metadata=dict(lesson.metadata),
            data_id=lesson.data_id,
            literal_text=True,
        )
        for lesson in lessons
    ]
    await add(items, dataset_id=scope.dataset.id, user=scope.user, node_set=node_set)
    if stored is not None:
        stored.extend(
            {
                "data_id": str(lesson.data_id),
                "statement": lesson.statement,
                "lesson_type": lesson.metadata["lesson_type"],
            }
            for lesson in lessons
        )
    hook_error: AfterRunHookError | None = None
    try:
        await cognify(datasets=[scope.dataset.id], user=scope.user)
    except AfterRunHookError as error:
        hook_error = error
    for state_key in sorted({lesson.metadata["state_key"] for lesson in lessons} - {""}):
        stored = {
            lesson.data_id: lesson.metadata["session_date"]
            for lesson in lessons
            if lesson.metadata["state_key"] == state_key
        }
        await replace_superseded_lessons(
            dataset_id=scope.dataset.id,
            state_key=state_key,
            node_set=node_set,
            stored=stored,
            user=scope.user,
        )
    if hook_error is not None:
        raise hook_error
    return [lesson.text for lesson in lessons]


async def select_undistilled_entries(
    scope: SessionDistillationScope,
    context_entries: list[SessionContextEntry],
) -> list[SessionContextEntry]:
    """Gated entries not yet covered by this (session, dataset)'s distillation watermark."""
    distilled_ids = await get_distilled_entry_ids(
        get_session_manager(), scope.user_id, scope.session_id, scope.dataset_id
    )
    return [entry for entry in context_entries if entry.id not in distilled_ids]


async def advance_distillation_watermark(
    scope: SessionDistillationScope,
    context_entries: list[SessionContextEntry],
) -> None:
    """Record every gated entry this run saw as distilled into the scope's dataset.

    Called only once the run is complete: lessons published, or the LLM decided there
    was nothing durable to keep. A run that raised never reaches this point, so its
    window is retried next time.
    """
    await save_distilled_entry_ids(
        get_session_manager(),
        scope.user_id,
        scope.session_id,
        scope.dataset_id,
        [entry.id for entry in context_entries],
    )


async def distill_session(
    session_id: str,
    dataset: str | UUID,
    user: User | None = None,
    max_batches: int | None = None,
    gate: LessonGate | None = None,
    *,
    distillation_mode: DistillationMode | None = None,
) -> DistillationResult:
    """Distill one finished session's distillable learnings into its dataset's knowledge graph.

    Curates the session's new gated entries against the turns they came from, has a
    writer accept or reject each proposed lesson against similar existing lessons and
    graph entities, and publishes the accepted ones with ``add()`` + ``cognify()`` (see
    the module docstring). ``user`` defaults to the session user, then the default user;
    ``dataset`` must exist and be writable (and deletable in coding mode), else
    ``CogneeValidationError``.

    Returns a ``DistillationResult`` whose ``status`` is ``no_gated_entries``,
    ``no_new_entries``, ``no_proposed_lessons``, ``no_accepted_lessons`` or
    ``completed`` (with the published ``documents``); ``uncurated_entries`` counts the
    entries a batch cap sealed without curation. In coding mode ``stored`` and
    ``rejected`` list the lessons the run stored and rejected, each rejection with its
    reason.

    ``distillation_mode`` selects ``"default"`` or ``"coding"`` for this call. Omit it
    to follow ``DISTILLATION_MODE``. Both modes share the session's watermark.

    ``gate`` is the quality gate of the project's checkout (``lesson_gate.open_gate``),
    which a run over several sessions opens once. In coding mode the run is then held
    to it: the curator and the writer ask for instructions, each lesson must pass the
    gate's tests, and it is stored with the stamps of the code it names. Without a
    gate the run is as before. Raises ``DistillationCallsFailedError``
    when curator or writer calls failed (after publishing what survived) and
    ``LLMPaymentRequiredError`` when the LLM budget ran out, sealing nothing.

    A per-(session, dataset) watermark records which gated entries a completed run
    already covered; when none are new the call returns ``no_new_entries`` and makes
    zero LLM calls. ``max_batches`` caps the curator batches of this run (0 = no
    cap); ``None`` reads ``IMPROVE_DISTILL_MAX_BATCHES_PER_RUN``. A failed step after
    the lessons' cognify run (``AfterRunHookError``) is raised once the watermark moved.
    """
    coding = coding_distillation_enabled(distillation_mode)
    scope = await resolve_distillation_scope(
        session_id=session_id, dataset=dataset, user=user, replaces_lessons=coding
    )

    context_entries = await load_distillable_context_entries(scope)
    if not context_entries:
        return scope.result("no_gated_entries")

    new_entries = await select_undistilled_entries(scope, context_entries)
    if not new_entries:
        logger.info(
            "Session %s: all %d gated entries already distilled into dataset %s",
            scope.session_id,
            len(context_entries),
            scope.dataset_id,
        )
        return scope.result("no_new_entries")

    if max_batches is None:
        max_batches = get_improve_config().distill_max_batches_per_run
    if coding:
        # A coding candidate is judged against the request and final answer of the
        # turn it was learned in; the lesson takes that turn's date and commit.
        qa_rows = await load_turn_qa_rows(scope, new_entries)
    else:
        qa_rows = await load_session_qa_rows(scope, earliest_entry_time(new_entries))
    qa_rows, curated_entries = select_curator_inputs(
        qa_rows, new_entries, max_batches, pin_turns=coding
    )
    uncurated = len(new_entries) - len(curated_entries)
    if uncurated:
        logger.warning(
            "Session %s: curating %d of %d new gated entries (cap %d batches per run); "
            "the other %d are sealed without curation",
            scope.session_id,
            len(curated_entries),
            len(new_entries),
            max_batches,
            uncurated,
        )
    gate = gate if coding else None
    run = await propose_lessons(qa_rows, curated_entries, coding=coding, gate=gate is not None)
    if run.budget_exhausted:
        # Nothing was written for the completed batches either, and every later
        # call would fail the same way: seal nothing, let improve stop the run.
        # A budget rejection in the writer phase raises out of
        # accept_proposed_lessons below with the same effect.
        raise LLMPaymentRequiredError(
            f"session {scope.session_id}: LLM budget exhausted during curation; "
            f"{len(run.curated_entry_ids)} curated entries left unsealed for the next run"
        )
    if not run.proposed and not run.failed_batches:
        await advance_distillation_watermark(scope, context_entries)
        return scope.result("no_proposed_lessons", uncurated_entries=uncurated)

    accepted: list[WrittenLesson] = []
    writer_failures = 0
    stored: list[dict] = []
    rejected: list[dict] = []
    if run.proposed:
        accepted, writer_failures = await accept_proposed_lessons(
            scope,
            run.proposed,
            curated_entries,
            coding=coding,
            qa_rows=qa_rows,
            gate=gate,
            rejected=rejected if coding else None,
        )

    documents: list[str] = []
    hook_error: AfterRunHookError | None = None
    if accepted:
        # Publish what survived before reporting a failure: the lesson documents
        # are date-free, so a re-run re-accepting the same lesson dedups in add()
        # instead of duplicating.
        try:
            documents = await publish_distilled_lessons(
                scope, accepted, coding=coding, stored=stored
            )
        except AfterRunHookError as error:
            # The lessons landed; only the step after their cognify failed. The
            # watermark still moves below, so the curator and writer calls are not
            # repeated, and the error is raised after it.
            hook_error = error

    if run.failed_batches:
        # Seal the batches that completed, now that their lessons have landed:
        # processed once is processed. The watermark is the set of gated entries
        # covered, replaced on each write, so carry the earlier seals along.
        # Failed batches and a cap's overflow stay pending for the next run.
        new_ids = {entry.id for entry in new_entries}
        await advance_distillation_watermark(
            scope,
            [
                entry
                for entry in context_entries
                if entry.id not in new_ids or entry.id in run.curated_entry_ids
            ],
        )
        raise DistillationCallsFailedError(
            f"session {scope.session_id}: {run.failed_batches} curator batch(es) and "
            f"{writer_failures} writer call(s) failed; {len(run.curated_entry_ids)} entries "
            f"of completed batches sealed, the rest left for the next run "
            f"({len(accepted)} lesson document(s) from surviving calls were published)",
            stored,
            rejected,
        ) from hook_error

    await advance_distillation_watermark(scope, context_entries)
    if writer_failures:
        # The curator processed every entry, so they are sealed; the lessons the
        # writer lost are not retried. Raise so the stage reports the loss.
        raise DistillationCallsFailedError(
            f"session {scope.session_id}: {writer_failures} writer call(s) failed; every "
            f"curated entry sealed, the lost lessons are not retried "
            f"({len(accepted)} lesson document(s) from surviving calls were published)",
            stored,
            rejected,
        ) from hook_error
    if hook_error is not None:
        raise hook_error
    if not accepted:
        return scope.result("no_accepted_lessons", uncurated_entries=uncurated, rejected=rejected)
    return scope.result(
        "completed",
        documents=documents,
        uncurated_entries=uncurated,
        stored=stored,
        rejected=rejected,
    )
