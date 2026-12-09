"""First lessons: the lessons a project gets from its own Markdown files.

After a repository is indexed, an LLM writes instruction lessons from the project's
``CLAUDE.md``, ``AGENTS.md`` and README files, most useful first, and the first
``MAX_FIRST_LESSONS`` that pass the quality gate (``lesson_gate``) are stored as
coding lessons of the project. The copy test of the gate does not apply to them:
they come from the Markdown files on purpose.

Each first lesson's metadata names its source: ``source`` (``markdown_file``),
``source_file`` and ``source_hash``, cognee's content hash of that file.

A run is recorded as a ``first_lessons`` operation of the dataset, whose ``run_info``
keeps the project and the hash of every Markdown file it read
(``last_markdown_hashes``). The next run compares the files with that record: with
every hash unchanged it makes no LLM call, also when the earlier run stored no lesson
at all; otherwise the lessons of a changed or removed file are deleted and a changed
file is read again.

First lessons need coding distillation (``DISTILLATION_MODE=coding``), an LLM, and a
checkout enola can read; without one of them nothing is written.
"""

from contextvars import ContextVar
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from cognee.context_global_variables import current_dataset_id
from cognee.infrastructure.llm.LLMGateway import LLMGateway
from cognee.infrastructure.llm.prompts import read_query_prompt
from cognee.modules.data.content_hash import compute_content_hash
from cognee.modules.improve.config import coding_distillation_enabled
from cognee.modules.improve.constants import SESSION_LEARNINGS_NODE_SET
from cognee.modules.preflight import llm_available
from cognee.shared.logging_utils import get_logger

from .lesson_gate import GATE_PASSED, LessonGate, judge_statement, open_gate
from .lesson_store import (
    LESSON_TYPE_HEADER,
    lesson_data_id,
    lessons_in_scope,
    mentioned_files,
    project_node_sets,
)
from .lessons import lesson_rows

logger = get_logger("session_distillation.first_lessons")

# The issue's bound (SDK-2023): a repository gets at most this many first lessons.
MAX_FIRST_LESSONS = 20
MARKDOWN_SOURCE = "markdown_file"
# The operation a run is recorded as, and the key of its record in ``run_info``.
FIRST_LESSONS_OPERATION = "first_lessons"

# True while a run stores its lessons. Storing them is a ``cognify()`` run of the same
# dataset, and the run's record is written only when it ends, so without this that
# inner run would find no record and start first lessons again, without end.
_run_in_progress: ContextVar[bool] = ContextVar("first_lessons_run_in_progress", default=False)
WRITER_PROMPT_FILE = "coding/first_lessons_writer_system.txt"


class FirstLesson(BaseModel):
    """One lesson the writer proposes from the project's Markdown files."""

    statement: str = Field(description="One instruction sentence with its reason or situation.")
    source_file: str = Field(description="The path of the file the lesson comes from.")
    lesson_type: Literal["convention", "constraint", "location", "pitfall", "other"] = "other"


class FirstLessonsOutput(BaseModel):
    """The proposed first lessons, most useful first."""

    lessons: list[FirstLesson] = Field(default_factory=list)


def render_first_lesson_document(statement: str, lesson_type: str, source_file: str) -> str:
    """A first lesson as a lesson document (the layout ``lesson_store`` describes)."""
    return f"{LESSON_TYPE_HEADER} {lesson_type}\n# Project lesson ({source_file})\n\n{statement}\n"


async def last_markdown_hashes(dataset_id: UUID, scope: list[str]) -> dict[str, str] | None:
    """The Markdown hashes the project's newest completed first-lessons run read; None
    when no run completed yet."""
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.pipelines.models import PipelineRun

    query = (
        select(PipelineRun.run_info)
        .where(
            PipelineRun.dataset_id == dataset_id,
            PipelineRun.operation_name == FIRST_LESSONS_OPERATION,
            PipelineRun.outcome == "succeeded",
        )
        .order_by(PipelineRun.ended_at.desc())
    )
    async with get_relational_engine().get_async_session() as session:
        for (run_info,) in await session.execute(query):
            record = (run_info or {}).get(FIRST_LESSONS_OPERATION)
            if isinstance(record, dict) and record.get("project") == scope:
                return record["markdown_hashes"]
    return None


async def propose_first_lessons(files: dict[str, str]) -> list[FirstLesson]:
    """One writer call over the given Markdown files; the lessons most useful first."""
    text_input = "\n\n".join(f"FILE: {path}\n{text}" for path, text in files.items())
    output = await LLMGateway.acreate_structured_output(
        text_input=text_input,
        system_prompt=read_query_prompt(WRITER_PROMPT_FILE),
        response_model=FirstLessonsOutput,
    )
    return list(output.lessons)


async def passed_first_lessons(
    gate: LessonGate, proposals: list[FirstLesson], files: set[str], room: int
) -> list[tuple[FirstLesson, list[dict]]]:
    """The first ``room`` proposals, in the writer's order, that pass both parts of
    the gate, each with its stamps. A proposal that names a file it was not given is
    left out: it has no recorded source."""
    passed: list[tuple[FirstLesson, list[dict]]] = []
    for proposal in proposals:
        if len(passed) >= room:
            break
        statement = proposal.statement.strip()
        check = await gate.check_statement(
            statement, has_source=proposal.source_file in files, from_markdown=True
        )
        reason = check.reason or await judge_statement(statement)
        if reason:
            logger.info("First lesson rejected (%s): %s", reason, statement)
            continue
        passed.append((proposal, check.stamps))
    return passed


async def write_first_lessons(
    repo_path: Path, dataset, user, node_set: list[str] | None
) -> dict | None:
    """Write or refresh the first lessons of one indexed repository.

    ``node_set`` is the node set the repository was added under, which is the project
    the lessons belong to. Returns ``{"stored", "deleted", "kept"}`` (numbers of
    lessons), or None when first lessons cannot be written here (see the module
    docstring).
    """
    if not coding_distillation_enabled() or not llm_available():
        return None
    gate = await open_gate(str(repo_path))
    if gate is None:
        return None

    hashes = {file: compute_content_hash(text) for file, text in gate.markdown.items()}
    scope = list(project_node_sets(node_set or []))
    existing = [
        row
        for row in lessons_in_scope(await lesson_rows(dataset.id), scope)
        if row.system_metadata.get("source") == MARKDOWN_SOURCE
    ]
    known = await last_markdown_hashes(dataset.id, scope)
    if known == hashes:
        return {"stored": 0, "deleted": 0, "kept": len(existing)}

    changed = {file for file, file_hash in hashes.items() if (known or {}).get(file) != file_hash}
    # The lessons of a changed file are replaced, those of a removed file only deleted.
    stale = [
        row
        for row in existing
        if row.system_metadata.get("source_file") in changed
        or row.system_metadata.get("source_file") not in hashes
    ]
    kept = [row for row in existing if row not in stale]

    token = _run_in_progress.set(True)
    try:
        return await _run_first_lessons(
            gate, dataset, user, scope, hashes, changed, stale, len(kept)
        )
    finally:
        _run_in_progress.reset(token)


async def _run_first_lessons(
    gate: LessonGate,
    dataset,
    user,
    scope: list[str],
    hashes: dict[str, str],
    changed: set[str],
    stale: list,
    kept: int,
) -> dict:
    """One recorded run: delete the stale lessons, write those of the changed files.

    The record is written when the block ends without an error, so a run that failed
    half-way is done again, and one that stored nothing is not.
    """
    from cognee.api.v1.datasets.datasets import datasets
    from cognee.modules.operations import record_operation

    async with record_operation(
        FIRST_LESSONS_OPERATION, user=user, dataset_id=dataset.id
    ) as operation:
        for row in stale:
            await datasets.delete_data(
                dataset_id=dataset.id, data_id=row.id, user=user, delete_dataset_if_empty=False
            )
        passed: list[tuple[FirstLesson, list[dict]]] = []
        room = MAX_FIRST_LESSONS - kept
        if changed and room > 0:
            proposals = await propose_first_lessons(
                {file: gate.markdown[file] for file in sorted(changed)}
            )
            passed = await passed_first_lessons(gate, proposals, changed, room)
        if passed:
            await _store_first_lessons(dataset, user, scope, passed, hashes)
        operation.merge_run_info(
            {FIRST_LESSONS_OPERATION: {"project": scope, "markdown_hashes": hashes}}
        )
    return {"stored": len(passed), "deleted": len(stale), "kept": kept}


async def _store_first_lessons(
    dataset, user, scope: list[str], passed: list, hashes: dict[str, str]
) -> None:
    # Imported lazily to avoid a circular import through the cognee package root.
    from cognee.api.v1.add import add
    from cognee.api.v1.cognify import cognify
    from cognee.tasks.ingestion.data_item import DataItem

    items = []
    for proposal, stamps in passed:
        statement = proposal.statement.strip()
        text = render_first_lesson_document(statement, proposal.lesson_type, proposal.source_file)
        metadata = {
            "lesson_type": proposal.lesson_type,
            "state_key": "",
            "source": MARKDOWN_SOURCE,
            "source_file": proposal.source_file,
            "source_hash": hashes[proposal.source_file],
            "files": mentioned_files(statement),
            "project_node_sets": scope,
            "gate_status": GATE_PASSED,
            "stamps": stamps,
        }
        items.append(
            DataItem(
                data=text,
                external_metadata=metadata,
                # The copy the lesson store trusts: users cannot write system_metadata.
                system_metadata=dict(metadata),
                data_id=lesson_data_id(dataset.id, text),
                literal_text=True,
            )
        )
    node_set = [SESSION_LEARNINGS_NODE_SET, *scope]
    await add(items, dataset_id=dataset.id, user=user, node_set=node_set)
    await cognify(datasets=[dataset.id], user=user)


async def write_first_lessons_of_dataset(dataset_id: UUID, user) -> None:
    """Write or refresh the first lessons of every repository indexed in the dataset."""
    from cognee.modules.data.methods import get_authorized_existing_datasets
    from cognee.modules.users.methods import get_default_user
    from cognee.tasks.code_graph.cluster import code_repo_path, dataset_code_repo_rows
    from cognee.tasks.code_graph.code_repo import code_repo_node_set

    if not coding_distillation_enabled():
        return
    repo_rows = await dataset_code_repo_rows(dataset_id)
    if not repo_rows:
        return
    if user is None:
        user = await get_default_user()
    authorized = await get_authorized_existing_datasets([dataset_id], "write", user)
    if not authorized:
        return
    for row in repo_rows:
        repo_path = code_repo_path(row)
        if repo_path is None or not repo_path.is_dir():
            continue
        result = await write_first_lessons(repo_path, authorized[0], user, code_repo_node_set(row))
        if result is not None:
            logger.info("First lessons of %s: %s", repo_path, result)


async def write_first_lessons_of_current_dataset(user) -> None:
    """``write_first_lessons_of_dataset`` for the dataset of the running pipeline
    (``current_dataset_id``); what ``cognify()`` awaits once a run is recorded complete."""
    dataset_id = current_dataset_id.get()
    if dataset_id is not None and not _run_in_progress.get():
        await write_first_lessons_of_dataset(dataset_id, user)
