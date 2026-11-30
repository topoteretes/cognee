"""A cheap judge of whether a session's new turns are worth learning from.

``improve()`` turns a session into durable lessons with several LLM calls and a
cognify run. This judge answers one bounded question first, with one small call:

    Do the turns of this session since the last judgement contain something worth
    turning into a durable lesson for future sessions on this project?

so the expensive step can run only when it is likely to pay off. It returns a
``probability`` and the decision ``learn`` (``probability >= threshold``) or ``skip``.

What the probability is: the model answers yes or no and says how confident it is in
that answer; ``probability`` is that confidence for a yes and one minus it for a no.
The gateway returns no token log-probabilities, so the number is SELF-REPORTED and
uncalibrated. Do not trust a threshold before
``learning_judge_evaluation.evaluate_learning_judge`` has shown, on sessions that
were already distilled, how its values compare with what distillation stored.

What the judge sees: exact signals computed from every new turn without a model
(``compute_signals``) and a bounded excerpt of the newest of them (``build_excerpt``).
It does not see the lessons already stored, so it cannot tell a turn that restates
one; distillation's own ``already_known`` check still does.

State: the qa_id of the last judged turn, in its own session state row per dataset
(``judge_watermark``). It is separate from distillation's watermark and moves only
after a completed judgement: a failed call leaves it, so the same turns are judged
again on the next run.

Record: a judgement that reads the stored session and is not a dry run writes one
``learning_judge`` operation row (``record_operation``) bound to the session and the
dataset, with the result under ``run_info["learning_judge"]``. Its one-sentence
``reason`` and the edited file names are stored there, and ``forget()`` does not
remove rows of that table.
"""

import json
import re
import time
from dataclasses import replace
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from cognee.context_global_variables import session_user
from cognee.infrastructure.llm.config import get_llm_context_config
from cognee.infrastructure.llm.LLMGateway import LLMGateway
from cognee.infrastructure.llm.pipeline_stage import caller_scope, pipeline_stage
from cognee.infrastructure.llm.prompts import read_query_prompt
from cognee.infrastructure.session.coding_turns import (
    Turn,
    build_turns,
    owning_turn_index,
    settled_traces,
)
from cognee.infrastructure.session.coding_unit_extraction import (
    CHANGE_TOOLS,
    group_repeated_errors,
    redact_text,
    relative_path,
    render_trace_input,
    trace_file,
)
from cognee.infrastructure.session.get_session_manager import get_session_manager
from cognee.infrastructure.session.session_context_models import clip_text
from cognee.infrastructure.session.session_node_set import read_session_context_strict
from cognee.infrastructure.session.session_persist_watermark import StateRowWatermark
from cognee.infrastructure.session.trace_phases import VERIFY, classify_trace
from cognee.infrastructure.utils.run_async import run_async
from cognee.modules.data.exceptions import DatasetNotFoundError
from cognee.modules.data.methods import get_authorized_existing_datasets
from cognee.modules.data.models import Dataset
from cognee.modules.improve.config import get_improve_config
from cognee.modules.operations import record_operation
from cognee.modules.users.methods import get_default_user
from cognee.modules.users.models import User

from .models import LessonType

JUDGE_STATE_ID_PREFIX = "learning_judge"
JUDGE_STATE_KIND = "learning_judge_state"
JUDGE_STATE_FIELD = "judged_through"
JUDGE_PROMPT_FILE = "learning_value_judge_system.txt"
# The LLM stage the call runs under: ``LLM_JUDGE_MODEL`` (and ``_PROVIDER``,
# ``_ENDPOINT``, ``_API_KEY``, ``_API_VERSION``) route it to its own model.
JUDGE_LLM_STAGE = "judge"
JUDGE_OPERATION_NAME = "learning_judge"
JUDGE_RUN_INFO_KEY = "learning_judge"

# Bounds of the excerpt the model reads; each is a parameter of the judge.
DEFAULT_MAX_TURNS = 10
DEFAULT_MAX_FIELD_CHARS = 1_000
DEFAULT_MAX_TOOL_CALLS_PER_TURN = 15

# The words ``user_messages_starting_with_negation`` counts. A lexical fact about
# the first word of a request, not a detector of corrections.
NEGATION_OPENERS = frozenset({"no", "nope", "not", "don't", "dont", "stop", "wrong", "never"})
_FIRST_WORD_RE = re.compile(r"[a-z']+")

NO_NEW_TURNS = "no_new_turns"


class LearningSignals(BaseModel):
    """What can be computed exactly from the judged turns, with no model."""

    turns: int
    tool_calls: int
    # Stored trace entries whose ``status`` is ``error``.
    tool_calls_failed: int
    # Failed calls with a later successful call of the same tool, and with a later
    # successful call on the same file. Order only: nothing says the success is
    # related, and for a shell tool the first is nearly always true.
    failed_calls_then_same_tool_success: int
    failed_calls_then_same_file_success: int
    # Failed calls grouped by tool and error (``group_repeated_errors``): a group
    # failed twice, or once and was fixed.
    error_groups: int
    # Groups with a later success that changed the failed file or reran the failed
    # command (``find_fixes``): a failure followed by what worked. Stricter than the
    # two counts above: a different command that worked is not recognized.
    error_groups_fixed: int
    # Files named by a successful Edit / Write / MultiEdit / NotebookEdit call.
    files_edited: list[str]
    # Shell calls ``trace_phases`` classifies as verify: test runners, build tools,
    # script runs and any program it does not list. Their outcome is the trace status.
    verify_commands: int
    verify_commands_failed: int
    # Requests whose first word is one of ``NEGATION_OPENERS``. Lexical only.
    user_messages_starting_with_negation: int
    request_chars: int
    answer_chars: int


class LearningValueAnswer(BaseModel):
    """The model's answer to the judge's question."""

    # An answer object is checked again where it is read, whoever built it.
    model_config = ConfigDict(revalidate_instances="always")

    worth_learning: bool
    # How sure the model is of ``worth_learning``, whichever way it answered. Asked
    # for this way because a model asked for "the probability of a lesson" next to a
    # yes/no reports its certainty in the yes/no: a confident "false" came back 0.98.
    confidence: float = Field(ge=0.5, le=1)
    kinds: list[LessonType] = Field(default_factory=list)

    @property
    def probability(self) -> float:
        """The estimate that a lesson would result: the confidence of a "true", and
        one minus the confidence of a "false"."""
        return self.confidence if self.worth_learning else round(1 - self.confidence, 6)

    reason: str = Field(min_length=1, max_length=400)


class LearningJudgement(BaseModel):
    """One judgement of a session's new turns.

    ``status`` is ``judged`` or ``no_new_turns``; the latter made no LLM call, decides
    ``skip`` and leaves ``probability``, ``worth_learning`` and ``signals`` unset.
    ``turns_judged`` turns were shown to the model and ``turns_left_out`` older new
    turns were not (``signals`` covers both); ``tool_calls_left_out`` counts the tool
    calls of the shown turns that were not listed. ``judged_through`` is the qa_id of
    the last turn the judgement covers, the position the watermark holds when
    ``watermark_advanced``.
    """

    session_id: str
    dataset_id: str
    status: Literal["judged", "no_new_turns"]
    decision: Literal["learn", "skip"]
    probability: float | None = None
    probability_source: Literal["self_reported"] = "self_reported"
    threshold: float
    worth_learning: bool | None = None
    kinds: list[LessonType] = Field(default_factory=list)
    reason: str = ""
    signals: LearningSignals | None = None
    turns_judged: int = 0
    turns_left_out: int = 0
    tool_calls_left_out: int = 0
    model: str
    llm_called: bool = False
    judged_through: str | None = None
    watermark_advanced: bool = False
    dry_run: bool = False
    started_at: str
    duration_ms: int = 0


def judge_watermark(dataset_id: str | UUID) -> StateRowWatermark:
    """The judge's state row for one dataset: the qa_id of the last judged turn."""
    return StateRowWatermark(
        state_id=f"{JUDGE_STATE_ID_PREFIX}:{dataset_id}",
        state_kind=JUDGE_STATE_KIND,
        field=JUDGE_STATE_FIELD,
        match_kind=False,
    )


def judge_model() -> str:
    """The model the judge calls: ``LLM_JUDGE_MODEL`` when set, else ``LLM_MODEL``."""
    return get_llm_context_config().stage_config(JUDGE_LLM_STAGE).llm_model


# -- Turns ---------------------------------------------------------------------------


async def load_session_turns(session_manager, user_id: str, session_id: str) -> list[Turn]:
    """Every stored turn of the session in time order, each with the traces it owns.

    Traces newer than the last answer belong to a turn that has not ended and are
    left out (``settled_traces``).
    """
    rows = await session_manager.get_session(
        user_id=user_id, session_id=session_id, formatted=False
    )
    turns = build_turns(list(rows) if isinstance(rows, list) else [])
    if not turns:
        return []
    traces = await session_manager.get_agent_trace_session(user_id=user_id, session_id=session_id)
    owned: dict[int, list] = {}
    for trace in settled_traces(list(traces), turns):
        owned.setdefault(owning_turn_index(turns, trace), []).append(trace)
    return [replace(turn, traces=owned.get(index, [])) for index, turn in enumerate(turns)]


def turns_after(turns: list[Turn], qa_id: str | None) -> list[Turn]:
    """The turns after the one with ``qa_id``; all of them when there is no such turn
    (never judged, or the judged turn was deleted and the session is judged again)."""
    if qa_id:
        for index, turn in enumerate(turns):
            if turn.qa_id == qa_id:
                return turns[index + 1 :]
    return turns


# -- Signals -------------------------------------------------------------------------


def starts_with_negation(request: str) -> bool:
    """Whether the request's first word is one of ``NEGATION_OPENERS``."""
    first = _FIRST_WORD_RE.match(request.strip().lower().replace("’", "'"))
    return first is not None and first.group(0) in NEGATION_OPENERS


def failures_then_success(traces: list) -> tuple[int, int]:
    """How many failed calls have a later successful call of the same tool, and how
    many a later successful call on the same file."""
    tools: set[str] = set()
    files: set[str] = set()
    same_tool = same_file = 0
    for trace in reversed(traces):
        if trace.status == "success":
            tools.add(trace.origin_function)
            files.add(trace_file(trace))
        elif trace.status == "error":
            same_tool += trace.origin_function in tools
            same_file += bool(trace_file(trace)) and trace_file(trace) in files
    return same_tool, same_file


def compute_signals(turns: list[Turn]) -> LearningSignals:
    """The exact signals of ``turns`` (see ``LearningSignals``)."""
    traces = [trace for turn in turns for trace in turn.traces]
    same_tool, same_file = failures_then_success(traces)
    groups = group_repeated_errors(traces)
    verify = [trace for trace in traces if classify_trace(trace) == VERIFY]
    edited = {
        relative_path(trace_file(trace), str(turn.qa_context.get("cwd") or ""))
        for turn in turns
        for trace in turn.traces
        if trace.status == "success" and trace.origin_function in CHANGE_TOOLS and trace_file(trace)
    }
    return LearningSignals(
        turns=len(turns),
        tool_calls=len(traces),
        tool_calls_failed=sum(trace.status == "error" for trace in traces),
        failed_calls_then_same_tool_success=same_tool,
        failed_calls_then_same_file_success=same_file,
        error_groups=len(groups),
        error_groups_fixed=sum(group.fixed for group in groups),
        files_edited=sorted(edited),
        verify_commands=len(verify),
        verify_commands_failed=sum(trace.status == "error" for trace in verify),
        user_messages_starting_with_negation=sum(
            starts_with_negation(turn.request) for turn in turns
        ),
        request_chars=sum(len(turn.request) for turn in turns),
        answer_chars=sum(len(turn.final_answer) for turn in turns),
    )


# -- Excerpt -------------------------------------------------------------------------


class Excerpt(BaseModel):
    """The turns shown to the model and what the bounds left out."""

    text: str
    turns_shown: int
    turns_left_out: int
    tool_calls_left_out: int


def _tool_call_line(trace, repo_root: str, max_field_chars: int) -> str:
    line = f"- {trace.origin_function} {render_trace_input(trace, repo_root)}".rstrip()
    line += f" [{trace.status}]"
    if trace.error_message:
        error = redact_text(trace.error_message, max_chars=max_field_chars + 1)
        line += f" | error: {clip_text(error, max_field_chars)}"
    return line


def build_excerpt(
    turns: list[Turn],
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_field_chars: int = DEFAULT_MAX_FIELD_CHARS,
    max_tool_calls_per_turn: int = DEFAULT_MAX_TOOL_CALLS_PER_TURN,
) -> Excerpt:
    """The newest ``max_turns`` of ``turns`` as text, numbered by their position in
    ``turns``: the request and the answer cut to ``max_field_chars`` each, and the last
    ``max_tool_calls_per_turn`` tool calls with their input, status and error."""
    if max_turns < 1 or max_field_chars < 1 or max_tool_calls_per_turn < 0:
        raise ValueError(
            "max_turns and max_field_chars must be at least 1 and "
            "max_tool_calls_per_turn at least 0"
        )
    shown = turns[-max_turns:]
    first_number = len(turns) - len(shown) + 1
    tool_calls_left_out = 0
    blocks = []
    for number, turn in enumerate(shown, start=first_number):
        repo_root = str(turn.qa_context.get("cwd") or "")
        listed = turn.traces[max(len(turn.traces) - max_tool_calls_per_turn, 0) :]
        tool_calls_left_out += len(turn.traces) - len(listed)
        lines = [f"== Turn {number} ==", f"USER: {clip_text(turn.request, max_field_chars)}"]
        if turn.traces:
            lines.append(f"TOOL CALLS (the last {len(listed)} of {len(turn.traces)}):")
            lines += [_tool_call_line(trace, repo_root, max_field_chars) for trace in listed]
        lines.append(f"ASSISTANT: {clip_text(turn.final_answer, max_field_chars)}")
        blocks.append("\n".join(lines))
    return Excerpt(
        text="\n\n".join(blocks),
        turns_shown=len(shown),
        turns_left_out=len(turns) - len(shown),
        tool_calls_left_out=tool_calls_left_out,
    )


def judge_input(signals: LearningSignals, excerpt: Excerpt) -> str:
    """The text the model reads: the signals, then the excerpt."""
    total = signals.turns
    first = total - excerpt.turns_shown + 1
    return (
        f"SIGNALS (exact, over all {total} new turns):\n"
        f"{json.dumps(signals.model_dump(), ensure_ascii=False)}\n\n"
        f"EXCERPT (turns {first} to {total} of {total}; "
        f"{excerpt.turns_left_out} older new turns not shown):\n"
        f"{excerpt.text}"
    )


# -- The judgement -------------------------------------------------------------------


async def judge_turns(
    session_id: str,
    dataset_id: str | UUID,
    turns: list[Turn],
    *,
    threshold: float | None = None,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_field_chars: int = DEFAULT_MAX_FIELD_CHARS,
    max_tool_calls_per_turn: int = DEFAULT_MAX_TOOL_CALLS_PER_TURN,
) -> LearningJudgement:
    """Judge ``turns``: the signals, the excerpt and one LLM call. Nothing else.

    No permission check, no session read, no watermark and no record: the caller
    owns those (``judge_learning_value``, the evaluation). ``threshold`` defaults to
    ``IMPROVE_LEARNING_JUDGE_THRESHOLD``. Without turns the result is
    ``no_new_turns`` and no call is made. An answer that is not a valid
    ``LearningValueAnswer`` raises: a judgement that cannot be read is an error,
    never a ``skip``.
    """
    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    if threshold is None:
        threshold = get_improve_config().learning_judge_threshold
    if not 0 <= threshold <= 1:
        raise ValueError(f"threshold must be in range [0, 1], got {threshold}")
    result = LearningJudgement(
        session_id=session_id,
        dataset_id=str(dataset_id),
        status=NO_NEW_TURNS,
        decision="skip",
        threshold=threshold,
        reason="No new turns since the last judgement.",
        model=judge_model(),
        started_at=started_at.isoformat(),
    )
    if not turns:
        return result.model_copy(
            update={"duration_ms": int((time.perf_counter() - started) * 1000)}
        )

    # Off the event loop: grouping errors and classifying commands grows with the
    # number of tool calls.
    signals = await run_async(compute_signals, turns)
    excerpt = await run_async(
        build_excerpt,
        turns,
        max_turns=max_turns,
        max_field_chars=max_field_chars,
        max_tool_calls_per_turn=max_tool_calls_per_turn,
    )
    with pipeline_stage(JUDGE_LLM_STAGE), caller_scope(JUDGE_OPERATION_NAME):
        raw = await LLMGateway.acreate_structured_output(
            text_input=judge_input(signals, excerpt),
            system_prompt=read_query_prompt(JUDGE_PROMPT_FILE),
            response_model=LearningValueAnswer,
        )
    answer = LearningValueAnswer.model_validate(raw, from_attributes=True)
    return result.model_copy(
        update={
            "status": "judged",
            "decision": "learn" if answer.probability >= threshold else "skip",
            "probability": answer.probability,
            "worth_learning": answer.worth_learning,
            "kinds": answer.kinds,
            "reason": answer.reason,
            "signals": signals,
            "turns_judged": excerpt.turns_shown,
            "turns_left_out": excerpt.turns_left_out,
            "tool_calls_left_out": excerpt.tool_calls_left_out,
            "llm_called": True,
            "judged_through": turns[-1].qa_id or None,
            "duration_ms": int((time.perf_counter() - started) * 1000),
        }
    )


async def resolve_readable_dataset(dataset: str | UUID, user: User | None) -> tuple[User, Dataset]:
    """The acting user and the dataset, which the user must be able to read.

    Judging reads a session and writes only the judge's own state row in it, so
    read permission on the dataset is enough. A dataset the user cannot read is a
    ``DatasetNotFoundError``.
    """
    resolved_user = user if user is not None else session_user.get()
    if resolved_user is None or getattr(resolved_user, "id", None) is None:
        resolved_user = await get_default_user()
    readable = await get_authorized_existing_datasets([dataset], "read", resolved_user, strict=True)
    if not readable:
        raise DatasetNotFoundError(message=f"Dataset ({dataset}) not found.")
    return resolved_user, readable[0]


async def judge_learning_value(
    session_id: str,
    dataset: str | UUID,
    user: User | None = None,
    *,
    turns: list[Turn] | None = None,
    dry_run: bool = False,
    threshold: float | None = None,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_field_chars: int = DEFAULT_MAX_FIELD_CHARS,
    max_tool_calls_per_turn: int = DEFAULT_MAX_TOOL_CALLS_PER_TURN,
) -> LearningJudgement:
    """Judge whether the session's turns since the last judgement are worth learning from.

    The session is the acting user's (sessions are stored per user); ``dataset`` is
    the one its lessons would land in and needs read permission. The turns after the
    judge's watermark are read with their traces, summarized into exact signals and
    a bounded excerpt, and judged with one LLM call (see the module docstring for
    what the returned ``probability`` is). The decision is ``learn`` when
    ``probability >= threshold`` (default ``IMPROVE_LEARNING_JUDGE_THRESHOLD``).

    The watermark moves to the last judged turn only after the judgement completed;
    a failed call raises and leaves it. ``dry_run`` judges the same turns without
    moving it and without writing a record. ``turns`` judges an explicit list
    instead (evaluation without a stored session): the session is neither read nor
    written, exactly as in a dry run. A session with no new turns returns
    ``status="no_new_turns"`` and makes no LLM call.

    The excerpt shows the newest ``max_turns`` turns, ``max_field_chars`` characters
    of each request, answer and error, and the last ``max_tool_calls_per_turn`` tool
    calls of a turn; the result counts what each bound left out.
    """
    acting_user, readable = await resolve_readable_dataset(dataset, user)
    bounds = {
        "threshold": threshold,
        "max_turns": max_turns,
        "max_field_chars": max_field_chars,
        "max_tool_calls_per_turn": max_tool_calls_per_turn,
    }
    if turns is not None:
        result = await judge_turns(session_id, readable.id, turns, **bounds)
        return result.model_copy(update={"dry_run": True})
    if dry_run:
        return await _judge_stored_session(session_id, readable.id, acting_user, True, bounds)

    from cognee.modules.pipelines.models import OperationOutcome

    async with record_operation(
        JUDGE_OPERATION_NAME, user=acting_user, dataset_id=readable.id, session_ids=[session_id]
    ) as operation:
        result = await _judge_stored_session(session_id, readable.id, acting_user, False, bounds)
        operation.merge_run_info({JUDGE_RUN_INFO_KEY: result.model_dump(mode="json")})
        if not result.llm_called:
            # Nothing was judged: the row says so, like an improve that ran no stage.
            operation.set_outcome(OperationOutcome.NOOP)
        return result


async def _judge_stored_session(
    session_id: str, dataset_id: UUID, user: User, dry_run: bool, bounds: dict
) -> LearningJudgement:
    """Judge the stored session's turns past the watermark and, unless ``dry_run``,
    move the watermark to the last of them."""
    manager = get_session_manager()
    user_id = str(user.id)
    watermark = judge_watermark(dataset_id)
    # Read strictly: a cache that cannot be read must raise, not look like a
    # session that was never judged.
    context_rows = await read_session_context_strict(manager, user_id, session_id)
    judged_through = watermark.value_from_rows(context_rows)
    new_turns = turns_after(await load_session_turns(manager, user_id, session_id), judged_through)
    if new_turns and not dry_run and not new_turns[-1].qa_id:
        raise ValueError(
            f"session {session_id}: its newest turn has no qa_id, so the judge cannot "
            "record how far it judged"
        )
    result = await judge_turns(session_id, dataset_id, new_turns, **bounds)
    if not new_turns:
        return result.model_copy(update={"judged_through": judged_through, "dry_run": dry_run})
    if not dry_run:
        await watermark.write_value(manager, user_id, session_id, result.judged_through)
    return result.model_copy(update={"watermark_advanced": not dry_run, "dry_run": dry_run})
