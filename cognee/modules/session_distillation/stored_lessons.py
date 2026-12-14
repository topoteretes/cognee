"""Judge the coding lessons a project already holds by the quality gate.

A lesson stored before the gate existed, or on a run that had no checkout, carries
no ``gate_status``. ``judge_stored_lessons`` puts each such lesson of one project
through both parts of the gate (``lesson_gate``) and marks its row ``passed`` or
``failed`` with the reason. A lesson that passed also gets the stamps of the code it
names.

A verdict records the checkout and the commit it was made against (``gate_checkout``,
``gate_commit``). Two reasons depend on the checkout: ``names_nothing`` and
``copied_from_markdown``. A lesson that failed for one of them is judged again when
the run's checkout or its commit is another one, so a verdict made against the wrong
branch does not stay. Every other verdict is final.

A failed lesson must not reach an agent. The lessons request
(``lessons.read_lessons``) leaves it out, and its memory (graph nodes, vector chunks,
routing rows and index bucket) is deleted, so recall and search do not find it
either. Its row and its text stay, for ``include_failed=true``, and so does its
cognify status: a later cognify of the dataset skips it and does not bring the memory
back. The delete is not ``forget()``, which would also clear that status and remove
the cached session turns that used the lesson, although a verdict that depends on the
checkout can be reversed. When a later judgement passes it, only that lesson's status
is cleared and only it is cognified again; its ``passed`` verdict is written once
that cognify succeeded.

The gate checks names against one checkout, so only the lessons of the project that
checkout belongs to are judged: the project the run's sessions are pinned to. When the
dataset holds repositories of that project and the checkout is none of them, nothing
is judged.
"""

import asyncio
import os
import re
from pathlib import Path
from uuid import UUID

from cognee.infrastructure.llm.exceptions import LLMPaymentRequiredError
from cognee.infrastructure.session.get_session_manager import get_session_manager
from cognee.infrastructure.session.session_node_set import get_session_node_set
from cognee.shared.async_utils import gather_with_concurrency_limit
from cognee.shared.logging_utils import get_logger

from .lesson_gate import (
    GATE_FAILED,
    GATE_PASSED,
    REASON_COPIED_FROM_MARKDOWN,
    REASON_NAMES_NOTHING,
    LessonGate,
    judge_statement,
)
from .lesson_store import MARKDOWN_SOURCE, lessons_in_scope, project_node_sets
from .lessons import lesson_rows, read_statement, update_lesson_metadata
from .models import WRITER_CONCURRENCY

logger = get_logger("session_distillation.stored_lessons")

REASON_ENOLA_UNAVAILABLE = "enola_unavailable"
REASON_SEVERAL_PROJECTS = "sessions_of_several_projects"
REASON_CHECKOUT_OF_ANOTHER_PROJECT = "checkout_of_another_project"

# The reasons that depend on the checkout a lesson was judged against.
CHECKOUT_REASONS = frozenset({REASON_NAMES_NOTHING, REASON_COPIED_FROM_MARKDOWN})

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


def _git_answer(root: Path, *args: str) -> str:
    """The output of one git question about the checkout; "" when git has no answer
    (not a git repository, no such remote, git not installed)."""
    from cognee.tasks.code_graph.resolve_repo import read_git

    answer = read_git(root, *args)
    return answer[1].strip() if answer is not None and answer[0] == 0 else ""


async def checkout_is_of_project(dataset_id: UUID, project: list[str], root: Path) -> bool:
    """Whether the checkout can be the project's repository.

    The dataset's repositories that were added under the project's node sets say
    what the project is: the checkout must be one of them, by its folder or by its
    git remote. A project with no repository in the dataset cannot be compared, and
    its checkout is taken as given.
    """
    from cognee.tasks.code_graph.cluster import code_repo_path, dataset_code_repo_rows
    from cognee.tasks.code_graph.code_repo import code_repo_node_set
    from cognee.tasks.code_graph.resolve_repo import repository_key

    repo_rows = [
        row
        for row in await dataset_code_repo_rows(dataset_id)
        if list(project_node_sets(code_repo_node_set(row) or [])) == project
    ]
    if not repo_rows:
        return True
    remote = await asyncio.to_thread(_git_answer, root, "config", "--get", "remote.origin.url")
    for row in repo_rows:
        repo_path = code_repo_path(row)
        if repo_path is not None and Path(os.path.realpath(repo_path)) == root:
            return True
        repo_url = row.system_metadata.get("repo_url")
        if repo_url and remote and repository_key(repo_url) == repository_key(remote):
            return True
    return False


def needs_judgement(metadata: dict, judged_against: dict) -> bool:
    """Whether a stored lesson is judged on this run (see the module docstring).

    ``judged_against`` is the run's ``{"gate_checkout", "gate_commit"}``.
    """
    if not metadata.get("gate_status"):
        return True
    return (
        metadata["gate_status"] == GATE_FAILED
        and metadata.get("gate_reason") in CHECKOUT_REASONS
        and any(metadata.get(key) != value for key, value in judged_against.items())
    )


async def judge_lesson(gate: LessonGate, row) -> dict:
    """Both parts of the gate for one stored lesson: its verdict as row metadata.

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
    return {"gate_status": GATE_PASSED, "gate_reason": None, "stamps": check.stamps}


async def judge_stored_lessons(
    dataset_id: UUID, user, session_ids: list[str], gate: LessonGate | None
) -> dict:
    """Judge the lessons of the sessions' project in the dataset that need it.

    ``gate`` is the quality gate of the run's checkout (``lesson_gate.open_gate``).

    Returns ``{"passed", "failed", "errors"}`` (numbers of lessons; ``errors`` are
    lessons whose judgement failed and that keep the verdict they had), or
    ``{"skipped": reason}`` when enola cannot read the checkout, the sessions are
    pinned to different projects, or the checkout is not the project's repository.
    Raises ``LLMPaymentRequiredError`` once a call reports an exhausted budget; the
    lessons judged until then keep their verdict.
    """
    # Imported lazily to avoid a circular import through the cognee package root.
    from cognee.api.v1.cognify import cognify
    from cognee.api.v1.forget.forget import delete_data_memory, reset_memory_status

    project = await sessions_project(str(user.id), session_ids)
    if project is None:
        return {"skipped": REASON_SEVERAL_PROJECTS}
    if gate is None:
        return {"skipped": REASON_ENOLA_UNAVAILABLE}
    if not await checkout_is_of_project(dataset_id, project, gate.root):
        return {"skipped": REASON_CHECKOUT_OF_ANOTHER_PROJECT}

    judged_against = {
        "gate_checkout": str(gate.root),
        "gate_commit": await asyncio.to_thread(_git_answer, gate.root, "rev-parse", "HEAD"),
    }
    to_judge = [
        row
        for row in lessons_in_scope(await lesson_rows(dataset_id), project)
        if needs_judgement(row.system_metadata, judged_against)
    ]
    budget_exhausted = False
    # Lessons that failed before and pass now: their verdict is written after their
    # memory is back.
    passed_again: dict[UUID, dict] = {}
    # One memory deletion at a time: each one rewrites the dataset's graph.
    memory_lock = asyncio.Lock()

    async def judge(row) -> dict | None:
        nonlocal budget_exhausted
        if budget_exhausted:
            return None
        had_failed = row.system_metadata.get("gate_status") == GATE_FAILED
        try:
            verdict = await judge_lesson(gate, row)
            if verdict["gate_status"] == GATE_FAILED and not had_failed:
                # Before the verdict is written: a run that stops in between judges
                # the lesson again, and never leaves a failed lesson in memory.
                async with memory_lock:
                    await delete_data_memory(dataset_id, row.id, user)
        except LLMPaymentRequiredError:
            budget_exhausted = True
            return None
        except Exception as error:
            logger.warning("Stored lesson %s was not judged: %s", row.id, error, exc_info=True)
            return None
        if verdict["gate_status"] == GATE_PASSED and had_failed:
            passed_again[row.id] = {**verdict, **judged_against}
            return verdict
        # Written lesson by lesson, so a run that stops keeps what it judged.
        await update_lesson_metadata(dataset_id, {row.id: {**verdict, **judged_against}})
        return verdict

    verdicts = await gather_with_concurrency_limit(
        [lambda row=row: judge(row) for row in to_judge], WRITER_CONCURRENCY
    )
    if passed_again:
        # Their memory was deleted when they failed and their cognify status kept, so
        # only these rows are cognified again. Should that fail, they stay failed and
        # are judged again with the next checkout or commit.
        for lesson_id in passed_again:
            await reset_memory_status(dataset_id, lesson_id)
        await cognify(datasets=[dataset_id], data=list(passed_again), user=user)
        await update_lesson_metadata(dataset_id, passed_again)
    if budget_exhausted:
        raise LLMPaymentRequiredError(
            f"dataset {dataset_id}: LLM budget exhausted while judging stored lessons"
        )
    return {
        "passed": sum(1 for v in verdicts if v and v["gate_status"] == GATE_PASSED),
        "failed": sum(1 for v in verdicts if v and v["gate_status"] == GATE_FAILED),
        "errors": sum(1 for v in verdicts if v is None),
    }
