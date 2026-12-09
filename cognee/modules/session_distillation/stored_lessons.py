"""Judge the coding lessons a project already holds by the quality gate, once each.

A lesson stored before the gate existed, or on a run that had no checkout, carries
no ``gate_status``. ``judge_stored_lessons`` puts each such lesson of one project
through both parts of the gate (``lesson_gate``) and marks its row ``passed`` or
``failed`` with the reason. A lesson that passed also gets the stamps of the code it
names. The lessons request (``lessons.read_lessons``) leaves failed lessons out.

The gate checks names against one checkout, so only the lessons of the project that
checkout belongs to are judged: the project the run's sessions are pinned to.
"""

import re
from uuid import UUID

from cognee.infrastructure.llm.exceptions import LLMPaymentRequiredError
from cognee.infrastructure.session.get_session_manager import get_session_manager
from cognee.infrastructure.session.session_node_set import get_session_node_set
from cognee.shared.async_utils import gather_with_concurrency_limit
from cognee.shared.logging_utils import get_logger

from .first_lessons import MARKDOWN_SOURCE
from .lesson_gate import GATE_FAILED, GATE_PASSED, LessonGate, judge_statement, open_gate
from .lesson_store import lessons_in_scope, project_node_sets
from .lessons import lesson_rows, read_statement, update_lesson_metadata
from .models import WRITER_CONCURRENCY

logger = get_logger("session_distillation.stored_lessons")

REASON_ENOLA_UNAVAILABLE = "enola_unavailable"
REASON_SEVERAL_PROJECTS = "sessions_of_several_projects"

# The count ``render_coding_lesson_document`` appends to a pitfall's statement.
_SEEN_SUFFIX_RE = re.compile(r"\s*\(seen in \d+ sessions\)\s*$")


async def sessions_project(user_id: str, session_ids: list[str]) -> list[str] | None:
    """The one project the sessions are pinned to, as its node sets; None when they
    are pinned to different projects."""
    manager = get_session_manager()
    scopes = {
        project_node_sets(await get_session_node_set(manager, user_id, session_id) or [])
        for session_id in session_ids
    }
    return list(scopes.pop()) if len(scopes) == 1 else None


async def judge_lesson(gate: LessonGate, row) -> dict:
    """Both parts of the gate for one stored lesson: the metadata to write on its row.

    A lesson stored before turns were recorded has no turn ids, so its session id is
    its source. The copy test does not apply to a first lesson.
    """
    metadata = row.system_metadata
    statement = _SEEN_SUFFIX_RE.sub("", await read_statement(row))
    from_markdown = metadata.get("source") == MARKDOWN_SOURCE
    check = await gate.check_statement(
        statement,
        has_source=bool(metadata.get("session_id") or metadata.get("source_file")),
        from_markdown=from_markdown,
    )
    reason = check.reason or await judge_statement(statement)
    if reason:
        return {"gate_status": GATE_FAILED, "gate_reason": reason}
    return {"gate_status": GATE_PASSED, "stamps": check.stamps}


async def judge_stored_lessons(
    dataset_id: UUID, user_id: str, session_ids: list[str], checkout: str
) -> dict:
    """Judge the unjudged lessons of the sessions' project in the dataset.

    Returns ``{"passed", "failed", "errors"}`` (numbers of lessons; ``errors`` are
    lessons whose judgement call failed and that stay unjudged), or ``{"skipped":
    reason}`` when enola cannot read the checkout or the sessions are pinned to
    different projects. Raises ``LLMPaymentRequiredError`` once a call reports an
    exhausted budget; the lessons judged until then keep their verdict.
    """
    project = await sessions_project(user_id, session_ids)
    if project is None:
        return {"skipped": REASON_SEVERAL_PROJECTS}
    gate = await open_gate(checkout)
    if gate is None:
        return {"skipped": REASON_ENOLA_UNAVAILABLE}

    unjudged = [
        row
        for row in lessons_in_scope(await lesson_rows(dataset_id), project)
        if not row.system_metadata.get("gate_status")
    ]
    budget_exhausted = False

    async def judge(row) -> dict | None:
        nonlocal budget_exhausted
        if budget_exhausted:
            return None
        try:
            verdict = await judge_lesson(gate, row)
        except LLMPaymentRequiredError:
            budget_exhausted = True
            return None
        except Exception as error:
            logger.warning("Stored lesson %s was not judged: %s", row.id, error, exc_info=True)
            return None
        # Written lesson by lesson, so a run that stops keeps what it judged.
        await update_lesson_metadata(dataset_id, {row.id: verdict})
        return verdict

    verdicts = await gather_with_concurrency_limit(
        [lambda row=row: judge(row) for row in unjudged], WRITER_CONCURRENCY
    )
    if budget_exhausted:
        raise LLMPaymentRequiredError(
            f"dataset {dataset_id}: LLM budget exhausted while judging stored lessons"
        )
    return {
        "passed": sum(1 for v in verdicts if v and v["gate_status"] == GATE_PASSED),
        "failed": sum(1 for v in verdicts if v and v["gate_status"] == GATE_FAILED),
        "errors": sum(1 for v in verdicts if v is None),
    }
