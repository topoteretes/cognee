"""Where memory failed to answer, read from the operation records.

``get_memory_gaps`` answers "is memory working": how often a recall or search
found stored memory, why the others missed, which questions keep missing or
being asked again, and which store, build and improve runs failed. It reads what
``recall_outcome`` keeps on each recall and search record, so it only covers
calls made since that was recorded; older ones are reported as ``unmeasured``.
"""

from datetime import datetime
from uuid import UUID

from sqlalchemy import case, distinct, func, select

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.pipelines.models import OperationOutcome, PipelineRun
from cognee.modules.search.models.Query import Query
from cognee.modules.users.methods.get_visible_user_ids import get_visible_user_ids

from .memory_stats import top_level_operations
from .recall_outcome import RECALL_OPERATION, RECALL_OUTCOME_KEY, SEARCH_OPERATION
from .run_visibility import visible_runs

_HIT = PipelineRun.run_info[(RECALL_OUTCOME_KEY, "hit")].as_boolean()
_MISS_CAUSE = PipelineRun.run_info[(RECALL_OUTCOME_KEY, "miss_cause")].as_string()
_WIDENED = PipelineRun.run_info[(RECALL_OUTCOME_KEY, "widened")].as_boolean()
_FAILED = PipelineRun.outcome == OperationOutcome.FAILED.value


def _count_if(condition) -> func.sum:
    return func.sum(case((condition, 1), else_=0))


async def get_memory_gaps(
    user_id: UUID, since: datetime, until: datetime, dataset_id: UUID | None = None
) -> dict:
    """What recalls and searches in ``[since, until)`` found, and what failed.

    Covers the rows ``user_id`` may read (``visible_runs``). Returns:

    - ``recalls``: recall and search calls, and of those ``failed`` (raised),
      ``hits``, ``misses`` and ``unmeasured`` (finished with no recorded outcome).
    - ``hit_rate``: ``hits / (hits + misses)``, None when nothing was measured.
    - ``widened``: calls where dataset routing's picks retrieved nothing and the
      search went on to the datasets it had skipped.
    - ``misses_by_cause``: misses per cause (see ``recall_outcome``).
    - ``failed_by_error``: failed recalls and searches per error class.
    - ``questions``: questions that missed at least once or were asked more than
      once, with ``asked``, ``missed``, ``last_asked_at``, ``last_missed_at`` and
      ``answered_since`` (a later call for the same question was a hit). Only the
      caller's own and its agents' questions: question text is search history,
      which is private to the user who asked. Empty where search history is off.
    - ``failed_runs``: every other failed run (remember, improve, pipelines) per
      name and error class, with ``count`` and ``last_failed_at``.
    """
    visibility, _ = await visible_runs(user_id, dataset_id)
    in_window = top_level_operations(since, until)
    is_recall = PipelineRun.operation_name.in_((RECALL_OPERATION, SEARCH_OPERATION))
    recalls = (visibility, in_window, is_recall)
    finished = ~_FAILED

    totals = select(
        func.count().label("recalls"),
        _count_if(_FAILED).label("failed"),
        _count_if(finished & _HIT.is_(True)).label("hits"),
        _count_if(finished & _HIT.is_(False)).label("misses"),
        _count_if(finished & _WIDENED.is_(True)).label("widened"),
    ).where(*recalls)

    by_cause = (
        select(_MISS_CAUSE.label("cause"), func.count().label("count"))
        .where(*recalls, finished, _HIT.is_(False))
        .group_by(_MISS_CAUSE)
        .order_by(func.count().desc(), _MISS_CAUSE)
    )

    by_error = (
        select(PipelineRun.error_class, func.count().label("count"))
        .where(*recalls, _FAILED)
        .group_by(PipelineRun.error_class)
        .order_by(func.count().desc(), PipelineRun.error_class)
    )

    question = func.lower(func.trim(Query.text))
    run = PipelineRun.pipeline_run_id
    missed = finished & _HIT.is_(False)
    asked_count = func.count(distinct(run))
    missed_count = func.count(distinct(case((missed, run))))
    last_missed = func.max(case((missed, PipelineRun.started_at)))
    last_hit = func.max(case((finished & _HIT.is_(True), PipelineRun.started_at)))
    questions = (
        select(
            question.label("question"),
            asked_count.label("asked"),
            missed_count.label("missed"),
            func.max(PipelineRun.started_at).label("last_asked_at"),
            last_missed.label("last_missed_at"),
            last_hit.label("last_hit_at"),
        )
        .join(PipelineRun, PipelineRun.pipeline_run_id == Query.operation_id)
        .where(*recalls, Query.user_id.in_(await get_visible_user_ids(user_id)))
        .group_by(question)
        .having((missed_count > 0) | (asked_count > 1))
        .order_by(missed_count.desc(), asked_count.desc(), question)
    )

    name = func.coalesce(PipelineRun.pipeline_name, PipelineRun.operation_name)
    failed_runs = (
        select(
            name.label("name"),
            PipelineRun.error_class,
            func.count(distinct(run)).label("count"),
            func.max(PipelineRun.ended_at).label("last_failed_at"),
        )
        .where(
            visibility,
            _FAILED,
            # A pipeline row has no operation name, and NOT IN over NULL matches nothing.
            PipelineRun.operation_name.is_(None) | ~is_recall,
            PipelineRun.started_at >= since,
            PipelineRun.started_at < until,
        )
        .group_by(name, PipelineRun.error_class)
        .order_by(func.count(distinct(run)).desc(), name, PipelineRun.error_class)
    )

    async with get_relational_engine().get_async_session() as session:
        total = (await session.execute(totals)).one()
        cause_rows = (await session.execute(by_cause)).all()
        error_rows = (await session.execute(by_error)).all()
        question_rows = (await session.execute(questions)).all()
        failed_run_rows = (await session.execute(failed_runs)).all()

    hits, misses, failed = total.hits or 0, total.misses or 0, total.failed or 0
    return {
        "recalls": total.recalls,
        "failed": failed,
        "hits": hits,
        "misses": misses,
        "unmeasured": total.recalls - failed - hits - misses,
        "hit_rate": hits / (hits + misses) if hits + misses else None,
        "widened": total.widened or 0,
        "misses_by_cause": {row.cause: row.count for row in cause_rows},
        "failed_by_error": {row.error_class: row.count for row in error_rows},
        "questions": [
            {
                "question": row.question,
                "asked": row.asked,
                "missed": row.missed,
                "last_asked_at": _iso(row.last_asked_at),
                "last_missed_at": _iso(row.last_missed_at),
                "answered_since": bool(
                    row.last_missed_at and row.last_hit_at and row.last_hit_at > row.last_missed_at
                ),
            }
            for row in question_rows
        ],
        "failed_runs": [
            {
                "name": row.name,
                "error_class": row.error_class,
                "count": row.count,
                "last_failed_at": _iso(row.last_failed_at),
            }
            for row in failed_run_rows
        ],
    }


def _iso(moment: datetime | None) -> str | None:
    return moment.isoformat() if moment else None
