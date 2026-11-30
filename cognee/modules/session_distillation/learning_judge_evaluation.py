"""Check the learning-value judge against what distillation actually stored.

No new labels are needed. For a session that was already distilled, the ground truth
is whether distillation stored at least one lesson for it: a coding lesson row of the
dataset whose trusted ``system_metadata`` names the session, as its ``session_id`` or
in its ``seen_sessions`` (a pitfall another session stored again). The judge is run
over each such session's stored turns and its probability compared with that.

Weaknesses of this ground truth, to keep in mind when reading the numbers:

- "No lesson stored" is only meaningful for a session that was distilled. Sessions
  without distillation's watermark row for the dataset and without a lesson are
  excluded and counted (``never_distilled``). Distillation writes no watermark when
  a session had no candidate at all (``no_gated_entries``), so some sessions that an
  improve did look at are excluded too: ``never_distilled_with_traces_extracted``
  counts the excluded ones whose traces were extracted, an upper bound on them.
- A state lesson is deleted when a later session stores its state key again, so a
  session whose only lessons were replaced counts as "none stored".
- Lesson rows exist only in coding mode (``DISTILLATION_MODE=coding``).
- Distillation is not an oracle: it can store a poor lesson or miss a good one.

The evaluation writes nothing: no lesson, no watermark, no record, no ``improve``.
"""

from datetime import datetime, timezone
from uuid import UUID

from pydantic import BaseModel, Field

from cognee.infrastructure.session.agent_context_extraction import TRACE_EXTRACTION_WATERMARK
from cognee.infrastructure.session.coding_turns import parse_event_time
from cognee.infrastructure.session.get_session_manager import get_session_manager
from cognee.infrastructure.session.session_node_set import (
    node_set_from_rows,
    read_session_context_strict,
)
from cognee.infrastructure.session.session_persist_watermark import distill_watermark
from cognee.modules.improve.config import get_improve_config
from cognee.modules.users.models import User

from .coding_memory import coding_memory_rows
from .learning_judge import (
    DEFAULT_MAX_FIELD_CHARS,
    DEFAULT_MAX_TOOL_CALLS_PER_TURN,
    DEFAULT_MAX_TURNS,
    JUDGE_OPERATION_NAME,
    JUDGE_RUN_INFO_KEY,
    judge_model,
    judge_turns,
    load_session_turns,
    resolve_readable_dataset,
)
from .lesson_store import project_node_sets

DEFAULT_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
DEFAULT_CALIBRATION_BINS = 5


class JudgedSession(BaseModel):
    """One evaluated session: what the judge said and what distillation stored."""

    session_id: str
    lessons_stored: int
    probability: float
    decision: str
    reason: str
    kinds: list[str]
    turns: int
    turns_left_out: int
    llm_calls: int


class ThresholdMetrics(BaseModel):
    """The judge at one threshold. ``precision`` is unset when it says ``learn`` for
    no session, ``recall`` when no session has a lesson. ``skip_share`` is the share
    of sessions that would not run ``improve``."""

    threshold: float
    true_learn: int
    false_learn: int
    false_skip: int
    true_skip: int
    precision: float | None
    recall: float | None
    skip_share: float


class CalibrationBin(BaseModel):
    """Sessions whose probability falls in ``[lower, upper)`` (the last bin includes 1)."""

    lower: float
    upper: float
    sessions: int
    mean_probability: float | None
    observed_rate: float | None


class Disagreement(BaseModel):
    session_id: str
    probability: float
    lessons_stored: int
    reason: str


class JudgeMetrics(BaseModel):
    """The judge's results over the evaluated sessions in one mode."""

    sessions: list[JudgedSession]
    by_threshold: list[ThresholdMetrics]
    at_threshold: ThresholdMetrics
    # The judge said skip, but lessons exist.
    skipped_with_lessons: list[Disagreement]
    # The judge said learn, but none were stored.
    learned_without_lessons: list[Disagreement]
    calibration: list[CalibrationBin]
    llm_calls: int


class ExcludedSessions(BaseModel):
    never_distilled: int = 0
    never_distilled_with_traces_extracted: int = 0
    no_turns: int = 0
    other_project: int = 0


class LearningJudgeEvaluation(BaseModel):
    """The evaluation report. ``whole_session`` judges each session's turns as one
    judgement; ``turn_by_turn`` (when asked for) judges every turn on its own and
    takes the session's highest probability, the one that would have started
    ``improve`` during the session."""

    dataset_id: str
    project_node_sets: list[str] | None
    threshold: float
    model: str
    probability_source: str = "self_reported"
    sessions_seen: int
    sessions_evaluated: int
    sessions_with_lessons: int
    excluded: ExcludedSessions
    whole_session: JudgeMetrics
    turn_by_turn: JudgeMetrics | None = None
    llm_calls: int = 0


# -- Metrics -------------------------------------------------------------------------


def threshold_metrics(sessions: list[JudgedSession], threshold: float) -> ThresholdMetrics:
    learn = [session for session in sessions if session.probability >= threshold]
    skip = [session for session in sessions if session.probability < threshold]
    true_learn = sum(session.lessons_stored > 0 for session in learn)
    false_skip = sum(session.lessons_stored > 0 for session in skip)
    with_lessons = true_learn + false_skip
    return ThresholdMetrics(
        threshold=threshold,
        true_learn=true_learn,
        false_learn=len(learn) - true_learn,
        false_skip=false_skip,
        true_skip=len(skip) - false_skip,
        precision=true_learn / len(learn) if learn else None,
        recall=true_learn / with_lessons if with_lessons else None,
        skip_share=len(skip) / len(sessions) if sessions else 0.0,
    )


def calibration(sessions: list[JudgedSession], bins: int) -> list[CalibrationBin]:
    """Predicted against observed, in ``bins`` equal ranges of the probability."""
    if bins < 1:
        raise ValueError("calibration_bins must be at least 1")
    grouped: list[list[JudgedSession]] = [[] for _ in range(bins)]
    for session in sessions:
        # Rounded first: 0.29 * 100 is 28.999999999999996 in floating point.
        grouped[min(int(round(session.probability * bins, 9)), bins - 1)].append(session)
    return [
        CalibrationBin(
            lower=index / bins,
            upper=(index + 1) / bins,
            sessions=len(members),
            mean_probability=(
                sum(member.probability for member in members) / len(members) if members else None
            ),
            observed_rate=(
                sum(member.lessons_stored > 0 for member in members) / len(members)
                if members
                else None
            ),
        )
        for index, members in enumerate(grouped)
    ]


def judge_metrics(
    sessions: list[JudgedSession],
    threshold: float,
    thresholds: tuple[float, ...] | list[float],
    bins: int,
) -> JudgeMetrics:
    def disagreement(session: JudgedSession) -> Disagreement:
        return Disagreement(
            session_id=session.session_id,
            probability=session.probability,
            lessons_stored=session.lessons_stored,
            reason=session.reason,
        )

    return JudgeMetrics(
        sessions=sessions,
        by_threshold=[threshold_metrics(sessions, value) for value in thresholds],
        at_threshold=threshold_metrics(sessions, threshold),
        skipped_with_lessons=[
            disagreement(session)
            for session in sessions
            if session.probability < threshold and session.lessons_stored > 0
        ],
        learned_without_lessons=[
            disagreement(session)
            for session in sessions
            if session.probability >= threshold and session.lessons_stored == 0
        ],
        calibration=calibration(sessions, bins),
        llm_calls=sum(session.llm_calls for session in sessions),
    )


# -- Ground truth --------------------------------------------------------------------


def lessons_per_session(rows: list) -> dict[str, int]:
    """Session id to the number of the dataset's coding lessons that name it, as the
    session that stored the lesson or as one a pitfall was seen in."""
    counts: dict[str, int] = {}
    for row in rows:
        metadata = row.system_metadata if isinstance(row.system_metadata, dict) else {}
        if not metadata.get("lesson_type"):
            continue
        named = {str(metadata.get("session_id") or "")}
        named.update(str(session) for session in metadata.get("seen_sessions") or [])
        for session_id in named - {""}:
            counts[session_id] = counts.get(session_id, 0) + 1
    return counts


# -- The evaluation ------------------------------------------------------------------


async def evaluate_learning_judge(
    dataset: str | UUID,
    user: User | None = None,
    *,
    project_node_sets_scope: list[str] | None = None,
    session_ids: list[str] | None = None,
    turn_by_turn: bool = False,
    threshold: float | None = None,
    thresholds: tuple[float, ...] | list[float] = DEFAULT_THRESHOLDS,
    calibration_bins: int = DEFAULT_CALIBRATION_BINS,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_field_chars: int = DEFAULT_MAX_FIELD_CHARS,
    max_tool_calls_per_turn: int = DEFAULT_MAX_TOOL_CALLS_PER_TURN,
) -> LearningJudgeEvaluation:
    """Run the judge over the acting user's distilled sessions and compare it with
    the lessons distillation stored for them in ``dataset`` (read permission).

    The ground truth and its weaknesses are in the module docstring. Sessions are
    the user's stored ones (``session_ids`` narrows them), kept when their pinned
    node set is the project scope ``project_node_sets_scope`` (``None`` for every
    project, ``[]`` for sessions with no pin), when they have stored turns and when
    they were distilled into the dataset; ``excluded`` counts the rest by cause.

    Each kept session costs one LLM call (its whole stored session as one judgement,
    under the same excerpt bounds as the judge), plus one per turn with
    ``turn_by_turn``. The report gives, per mode: precision, recall and the share of
    sessions that would skip ``improve`` at each of ``thresholds``; the same at
    ``threshold`` (default ``IMPROVE_LEARNING_JUDGE_THRESHOLD``) with both lists of
    disagreements and the judge's reasons; the calibration of the probability in
    ``calibration_bins`` bins; and the LLM calls made. Nothing is written.
    """
    acting_user, readable = await resolve_readable_dataset(dataset, user)
    if threshold is None:
        threshold = get_improve_config().learning_judge_threshold
    scope = None if project_node_sets_scope is None else project_node_sets(project_node_sets_scope)
    manager = get_session_manager()
    user_id = str(acting_user.id)
    lesson_counts = lessons_per_session(await coding_memory_rows(readable.id))
    if session_ids is None:
        session_ids = await manager.list_session_ids(user_id=user_id)
    bounds = {
        "threshold": threshold,
        "max_turns": max_turns,
        "max_field_chars": max_field_chars,
        "max_tool_calls_per_turn": max_tool_calls_per_turn,
    }

    excluded = ExcludedSessions()
    whole: list[JudgedSession] = []
    by_turn: list[JudgedSession] = []
    for session_id in sorted(session_ids):
        context_rows = await read_session_context_strict(manager, user_id, session_id)
        if scope is not None and project_node_sets(node_set_from_rows(context_rows)) != scope:
            excluded.other_project += 1
            continue
        turns = await load_session_turns(manager, user_id, session_id)
        if not turns:
            excluded.no_turns += 1
            continue
        lessons = lesson_counts.get(session_id, 0)
        distilled = distill_watermark(readable.id).value_from_rows(context_rows) is not None
        if not distilled and not lessons:
            excluded.never_distilled += 1
            if TRACE_EXTRACTION_WATERMARK.count_from_rows(context_rows):
                excluded.never_distilled_with_traces_extracted += 1
            continue

        judgements = [await judge_turns(session_id, readable.id, turns, **bounds)]
        whole.append(_judged_session(session_id, lessons, judgements, len(turns)))
        if turn_by_turn:
            judgements = [
                await judge_turns(session_id, readable.id, [turn], **bounds) for turn in turns
            ]
            by_turn.append(_judged_session(session_id, lessons, judgements, len(turns)))

    whole_metrics = judge_metrics(whole, threshold, thresholds, calibration_bins)
    turn_metrics = (
        judge_metrics(by_turn, threshold, thresholds, calibration_bins) if turn_by_turn else None
    )
    return LearningJudgeEvaluation(
        dataset_id=str(readable.id),
        project_node_sets=None if scope is None else list(scope),
        threshold=threshold,
        model=judge_model(),
        sessions_seen=len(session_ids),
        sessions_evaluated=len(whole),
        sessions_with_lessons=sum(session.lessons_stored > 0 for session in whole),
        excluded=excluded,
        whole_session=whole_metrics,
        turn_by_turn=turn_metrics,
        llm_calls=whole_metrics.llm_calls + (turn_metrics.llm_calls if turn_metrics else 0),
    )


def _judged_session(session_id: str, lessons: int, judgements: list, turns: int) -> JudgedSession:
    """One session's row from its judgements: the one with the highest probability
    speaks for the session (there is one in whole-session mode)."""
    best = max(judgements, key=lambda judgement: judgement.probability)
    return JudgedSession(
        session_id=session_id,
        lessons_stored=lessons,
        probability=best.probability,
        decision=best.decision,
        reason=best.reason,
        kinds=list(best.kinds),
        turns=turns,
        turns_left_out=sum(judgement.turns_left_out for judgement in judgements),
        llm_calls=sum(judgement.llm_called for judgement in judgements),
    )


# -- Recorded judgements -------------------------------------------------------------


class RecordedJudgement(BaseModel):
    """A judgement recorded when it was made, with what happened afterwards.

    ``outcome_known`` is true once a distillation of the session into the dataset
    completed after the judgement; ``lessons_stored_since`` then counts the session's
    lesson rows created since the judgement (a lesson replaced by a later session, or
    stored again unchanged, is not counted).
    """

    operation_id: str
    judged_at: str
    judgement: dict = Field(default_factory=dict)
    outcome_known: bool
    lessons_stored_since: int | None = None


async def recorded_judgements(
    dataset: str | UUID, user: User | None = None, session_id: str | None = None
) -> list[RecordedJudgement]:
    """The acting user's recorded judgements for ``dataset`` (read permission), oldest
    first, each with its eventual outcome when known. ``session_id`` keeps one session's."""
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.pipelines.models import PipelineRun

    acting_user, readable = await resolve_readable_dataset(dataset, user)
    query = (
        select(PipelineRun)
        .where(
            PipelineRun.dataset_id == readable.id,
            PipelineRun.user_id == acting_user.id,
            PipelineRun.operation_name == JUDGE_OPERATION_NAME,
            PipelineRun.status.is_(None),
        )
        .order_by(PipelineRun.started_at)
    )
    async with get_relational_engine().get_async_session() as session:
        runs = list((await session.execute(query)).scalars().all())
    lesson_rows = [
        row
        for row in await coding_memory_rows(readable.id)
        if isinstance(row.system_metadata, dict) and row.system_metadata.get("lesson_type")
    ]
    manager = get_session_manager()
    watermark = distill_watermark(readable.id)
    distilled_at: dict[str, datetime | None] = {}
    recorded = []
    for run in runs:
        judgement = (run.run_info or {}).get(JUDGE_RUN_INFO_KEY)
        if not isinstance(judgement, dict) or not judgement.get("llm_called"):
            continue
        judged_session = str(judgement["session_id"])
        if session_id is not None and judged_session != session_id:
            continue
        if judged_session not in distilled_at:
            context_rows = await read_session_context_strict(
                manager, str(acting_user.id), judged_session
            )
            state = watermark.find_row(context_rows) or {}
            distilled_at[judged_session] = parse_event_time(state.get("updated_at"))
        judged_at = parse_event_time(judgement["started_at"])
        last_distilled = distilled_at[judged_session]
        known = last_distilled is not None and last_distilled > judged_at
        recorded.append(
            RecordedJudgement(
                operation_id=str(run.pipeline_run_id),
                judged_at=judgement["started_at"],
                judgement=judgement,
                outcome_known=known,
                lessons_stored_since=sum(
                    row.system_metadata.get("session_id") == judged_session
                    and _aware(row.created_at) >= judged_at
                    for row in lesson_rows
                )
                if known
                else None,
            )
        )
    return recorded


def _aware(value: datetime) -> datetime:
    """A stored row time as an aware datetime (the stores write UTC)."""
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


# -- Text ----------------------------------------------------------------------------


def _ratio(value: float | None) -> str:
    return "  n/a" if value is None else f"{value:5.2f}"


def _render_metrics(title: str, metrics: JudgeMetrics, threshold: float) -> list[str]:
    lines = [
        "",
        f"{title} ({len(metrics.sessions)} sessions, {metrics.llm_calls} LLM calls)",
        "threshold  precision  recall  skip_share  learn+  learn-  skip+  skip-",
    ]
    for row in metrics.by_threshold:
        lines.append(
            f"{row.threshold:9.2f}  {_ratio(row.precision):>9}  {_ratio(row.recall):>6}  "
            f"{row.skip_share:10.2f}  {row.true_learn:6d}  {row.false_learn:6d}  "
            f"{row.false_skip:5d}  {row.true_skip:5d}"
        )
    at = metrics.at_threshold
    lines += [
        (
            f"at the configured threshold {threshold:.2f}: learn with lessons {at.true_learn}, "
            f"learn without {at.false_learn}, skip with lessons {at.false_skip}, "
            f"skip without {at.true_skip}"
        ),
        f"judge said skip, lessons exist ({len(metrics.skipped_with_lessons)}):",
    ]
    lines += [
        f"  {item.session_id}  p={item.probability:.2f}  lessons={item.lessons_stored}  "
        f"{item.reason}"
        for item in metrics.skipped_with_lessons
    ]
    lines.append(f"judge said learn, none stored ({len(metrics.learned_without_lessons)}):")
    lines += [
        f"  {item.session_id}  p={item.probability:.2f}  {item.reason}"
        for item in metrics.learned_without_lessons
    ]
    lines.append("calibration (probability range: sessions, mean predicted, observed share):")
    lines += [
        f"  {bin_.lower:.2f}-{bin_.upper:.2f}: {bin_.sessions:4d}  "
        f"{_ratio(bin_.mean_probability)}  {_ratio(bin_.observed_rate)}"
        for bin_ in metrics.calibration
    ]
    return lines


def render_evaluation(report: LearningJudgeEvaluation) -> str:
    """The report as text for a terminal."""
    excluded = report.excluded
    lines = [
        f"Learning-value judge evaluation, dataset {report.dataset_id}",
        (
            f"model {report.model}, probability {report.probability_source}, "
            f"{report.llm_calls} LLM calls"
        ),
        (
            f"sessions: {report.sessions_seen} seen, {report.sessions_evaluated} evaluated "
            f"({report.sessions_with_lessons} with stored lessons)"
        ),
        (
            f"excluded: {excluded.never_distilled} never distilled "
            f"({excluded.never_distilled_with_traces_extracted} of them with traces extracted), "
            f"{excluded.no_turns} without turns, {excluded.other_project} of another project"
        ),
    ]
    lines += _render_metrics(
        "Whole session as one judgement", report.whole_session, report.threshold
    )
    if report.turn_by_turn is not None:
        lines += _render_metrics(
            "Turn by turn (a session's highest probability)", report.turn_by_turn, report.threshold
        )
    return "\n".join(lines)
