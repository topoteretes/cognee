"""First lessons: the lessons a project gets from its own Markdown files.

When a repository is indexed (the cognify task of a ``code_repo`` row), an LLM writes
instruction lessons from the project's own guidance files, most useful first, and the
first ``MAX_FIRST_LESSONS`` that pass the quality gate (``lesson_gate``) are stored as
coding lessons of the project. The copy test of the gate does not apply to them: they
come from the Markdown files on purpose.

The files are the ``CLAUDE.md``, ``AGENTS.md`` and README of the repository's root, and
the ``CLAUDE.md`` and ``AGENTS.md`` of its own sub-folders (``first_lesson_files``).
Text that someone else wrote is not read: ``vendor/`` and ``third_party/`` folders, git
submodules, files git ignores, and a repository that was cloned from a URL.

Each first lesson's metadata names its source: ``source`` (``markdown_file``),
``source_repo`` (the id of the repository's ``code_repo`` row), ``source_file`` and
``source_hash``, cognee's content hash of that file.

First lessons are an operation of their own. ``start_first_lessons`` starts it in the
background and the indexing does not wait for it, so it can neither fail nor slow
``cognify()``. A script that ends right after ``cognify()`` awaits
``cognee.wait_for_background_tasks()`` to let it finish. The run is recorded as a
``first_lessons`` operation of the dataset, and its ``run_info`` keeps the repository,
the project and either the hash of every file it read or the reason it wrote nothing
(``skipped``). The next run of the repository compares the files with the newest
record that succeeded: with every hash unchanged it does nothing and records nothing;
otherwise the lessons of a changed or removed file are deleted and a changed file is
read again. A run that failed is recorded as failed and done again the next time the
repository is indexed.

First lessons need coding distillation: ``codegraph_config={"distillation_mode": "coding"}``
on the call that indexes the repository, or ``DISTILLATION_MODE=coding`` for every call that
names no mode.
"""

import asyncio
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from cognee.infrastructure.background_tasks import start_detached_background_task
from cognee.infrastructure.llm.LLMGateway import LLMGateway
from cognee.infrastructure.llm.prompts import read_query_prompt
from cognee.modules.data.content_hash import compute_content_hash
from cognee.modules.improve.config import coding_distillation_enabled
from cognee.modules.improve.constants import SESSION_LEARNINGS_NODE_SET
from cognee.modules.preflight import llm_available
from cognee.shared.distillation import DistillationMode
from cognee.shared.logging_utils import get_logger

from .lesson_gate import (
    AGENT_FILE_NAMES,
    GATE_PASSED,
    MARKDOWN_SUFFIXES,
    LessonGate,
    judge_statement,
    open_gate,
    read_markdown,
)
from .lesson_store import (
    LESSON_TYPE_HEADER,
    MARKDOWN_SOURCE,
    lesson_data_id,
    lessons_in_scope,
    mentioned_files,
    project_node_sets,
)
from .lessons import lesson_rows

logger = get_logger("session_distillation.first_lessons")

# The issue's bound (SDK-2023): a repository gets at most this many first lessons.
MAX_FIRST_LESSONS = 20
# The operation a run is recorded as, and the key of its record in ``run_info``.
FIRST_LESSONS_OPERATION = "first_lessons"
WRITER_PROMPT_FILE = "coding/first_lessons_writer_system.txt"
# Folders that hold other projects' text.
THIRD_PARTY_FOLDERS = frozenset({"vendor", "third_party"})

# Why a run wrote nothing (``skipped`` in the run's record).
REASON_CLONED_FROM_URL = "cloned_from_url"
REASON_ENOLA_UNAVAILABLE = "enola_unavailable"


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


# -- The files first lessons are written from -----------------------------------------


def _submodule_folders(repo_path: Path) -> list[Path]:
    """The folders of the repository's git submodules (``.gitmodules``)."""
    modules_file = repo_path / ".gitmodules"
    if not modules_file.is_file():
        return []
    return [
        repo_path / line.split("=", 1)[1].strip()
        for line in modules_file.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip().startswith("path") and "=" in line
    ]


def _git_ignored(repo_path: Path, files: list[Path]) -> set[Path]:
    """The files among ``files`` that git ignores; none when the folder is no git
    repository or git is not installed."""
    from cognee.tasks.code_graph.resolve_repo import read_git

    if not files or not (repo_path / ".git").exists():
        return set()
    names = "\0".join(str(file.relative_to(repo_path)) for file in files)
    answer = read_git(repo_path, "check-ignore", "-z", "--stdin", stdin=names)
    if answer is None:
        return set()
    exit_code, ignored = answer
    # Exit code 1 means that no file is ignored.
    if exit_code not in (0, 1):
        raise RuntimeError(f"git check-ignore failed in {repo_path} (exit code {exit_code}).")
    return {repo_path / name for name in ignored.split("\0") if name}


def first_lesson_files(repo_path: Path) -> list[Path]:
    """The Markdown files first lessons are written from, in path order (see the
    module docstring)."""
    from cognee.tasks.code_graph.code_repo import walk_repo_files

    files, _skipped = walk_repo_files(repo_path)
    submodules = _submodule_folders(repo_path)
    candidates = [
        path
        for path in files
        if path.suffix.lower() in MARKDOWN_SUFFIXES
        and (
            path.name in AGENT_FILE_NAMES
            or (path.parent == repo_path and path.stem.upper().startswith("README"))
        )
        and not THIRD_PARTY_FOLDERS.intersection(path.relative_to(repo_path).parts)
        and not any(path.is_relative_to(folder) for folder in submodules)
    ]
    ignored = _git_ignored(repo_path, candidates)
    return [path for path in candidates if path not in ignored]


def _read_first_lesson_files(repo_path: Path) -> dict[str, str]:
    return read_markdown(repo_path, first_lesson_files(repo_path))


# -- One run --------------------------------------------------------------------------


async def last_markdown_hashes(dataset_id: UUID, repo_id: str) -> dict[str, str] | None:
    """The Markdown hashes the repository's newest first-lessons run that succeeded
    read; None when none did. A run that wrote nothing (``skipped``) read no file and
    is passed over."""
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
            if (
                isinstance(record, dict)
                and record.get("repo") == repo_id
                and "markdown_hashes" in record
            ):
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
) -> tuple[list[tuple[FirstLesson, list[dict]]], list[dict]]:
    """The first ``room`` proposals, in the writer's order, that pass both parts of
    the gate, each with its stamps, and the ones judged before them that did not, each
    as ``{"statement", "reason"}``. A proposal that names a file it was not given is
    rejected: it has no recorded source."""
    passed: list[tuple[FirstLesson, list[dict]]] = []
    rejected: list[dict] = []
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
            rejected.append({"statement": statement, "reason": reason})
            continue
        passed.append((proposal, check.stamps))
    return passed, rejected


async def write_first_lessons(
    repo_row, dataset, user, *, distillation_mode: DistillationMode | None = None
) -> dict | None:
    """Write or refresh the first lessons of one indexed repository.

    ``repo_row`` is the repository's ``code_repo`` Data row: its id keys the lessons
    and the run's record, so two repositories of one dataset keep their own, and the
    node set it was added under is the project the lessons belong to.

    Returns ``{"stored", "deleted", "kept"}`` (numbers of lessons), ``{"skipped":
    reason}`` when the run wrote nothing, or None when nothing was to be done: coding
    distillation is off, or no file changed since the repository's last run. The run's
    record also lists the lessons it stored (``{"data_id", "statement", "lesson_type",
    "source_file"}``) and the ones it rejected (``{"statement", "reason"}``), as a
    learning run's record does.

    ``distillation_mode`` is the mode of this run; None follows ``DISTILLATION_MODE``.
    """
    from cognee.modules.improve.stages import REASON_NO_LLM_CONFIGURED
    from cognee.modules.operations import record_operation
    from cognee.tasks.code_graph.cluster import code_repo_path
    from cognee.tasks.code_graph.code_repo import code_repo_node_set

    if not coding_distillation_enabled(distillation_mode):
        return None
    repo_id = str(repo_row.id)
    scope = list(project_node_sets(code_repo_node_set(repo_row) or []))
    record: dict = {"repo": repo_id, "project": scope}

    async def skip(reason: str) -> dict:
        # Recorded, so the reason a repository has no first lessons can be read
        # back from the activity of the dataset.
        async with record_operation(
            FIRST_LESSONS_OPERATION, user=user, dataset_id=dataset.id
        ) as operation:
            operation.merge_run_info({FIRST_LESSONS_OPERATION: {**record, "skipped": reason}})
        return {"skipped": reason}

    # Even the root README of a repository the server cloned is someone else's text.
    if repo_row.system_metadata.get("repo_url"):
        return await skip(REASON_CLONED_FROM_URL)
    if not llm_available():
        return await skip(REASON_NO_LLM_CONFIGURED)

    repo_path = code_repo_path(repo_row)
    files = await asyncio.to_thread(_read_first_lesson_files, repo_path)
    hashes = {file: compute_content_hash(text) for file, text in files.items()}
    known = await last_markdown_hashes(dataset.id, repo_id)
    if known == hashes:
        return None

    # The path comes from the repository's own row, which was checked when the
    # repository was added, so the check for a caller's path does not apply.
    gate = await open_gate(str(repo_path), recorded=True)
    if gate is None:
        return await skip(REASON_ENOLA_UNAVAILABLE)

    existing = [
        row
        for row in lessons_in_scope(await lesson_rows(dataset.id), scope)
        if row.system_metadata.get("source") == MARKDOWN_SOURCE
        and row.system_metadata.get("source_repo") == repo_id
    ]
    changed = {file for file, file_hash in hashes.items() if (known or {}).get(file) != file_hash}
    # The lessons of a changed file are replaced, those of a removed file only deleted.
    stale = [
        row
        for row in existing
        if row.system_metadata.get("source_file") in changed
        or row.system_metadata.get("source_file") not in hashes
    ]
    kept = len(existing) - len(stale)

    # The record is written when the block ends without an error, so a run that
    # failed half-way is recorded as failed and done again, and one that stored
    # nothing is not.
    async with record_operation(
        FIRST_LESSONS_OPERATION, user=user, dataset_id=dataset.id
    ) as operation:
        from cognee.api.v1.datasets.datasets import datasets

        for row in stale:
            await datasets.delete_data(
                dataset_id=dataset.id, data_id=row.id, user=user, delete_dataset_if_empty=False
            )
        passed: list[tuple[FirstLesson, list[dict]]] = []
        rejected: list[dict] = []
        stored: list[dict] = []
        room = MAX_FIRST_LESSONS - kept
        if changed and room > 0:
            proposals = await propose_first_lessons({file: files[file] for file in sorted(changed)})
            passed, rejected = await passed_first_lessons(gate, proposals, changed, room)
        if passed:
            stored = await _store_first_lessons(dataset, user, repo_id, scope, passed, hashes)
        operation.merge_run_info(
            {
                FIRST_LESSONS_OPERATION: {
                    **record,
                    "markdown_hashes": hashes,
                    "lessons": {"stored": stored, "rejected": rejected},
                }
            }
        )
    return {"stored": len(passed), "deleted": len(stale), "kept": kept}


async def _store_first_lessons(
    dataset, user, repo_id: str, scope: list[str], passed: list, hashes: dict[str, str]
) -> list[dict]:
    """Add and cognify the passed lessons; returns each as ``{"data_id", "statement",
    "lesson_type", "source_file"}``."""
    # Imported lazily to avoid a circular import through the cognee package root.
    from cognee.api.v1.add import add
    from cognee.api.v1.cognify import cognify
    from cognee.tasks.ingestion.data_item import DataItem

    items = []
    stored = []
    for proposal, stamps in passed:
        statement = proposal.statement.strip()
        text = render_first_lesson_document(statement, proposal.lesson_type, proposal.source_file)
        metadata = {
            "lesson_type": proposal.lesson_type,
            "state_key": "",
            "source": MARKDOWN_SOURCE,
            "source_repo": repo_id,
            "source_file": proposal.source_file,
            "source_hash": hashes[proposal.source_file],
            "files": mentioned_files(statement),
            "project_node_sets": scope,
            "gate_status": GATE_PASSED,
            "stamps": stamps,
        }
        data_id = lesson_data_id(dataset.id, text)
        items.append(
            DataItem(
                data=text,
                external_metadata=metadata,
                # The copy the lesson store trusts: users cannot write system_metadata.
                system_metadata=dict(metadata),
                data_id=data_id,
                literal_text=True,
            )
        )
        stored.append(
            {
                "data_id": str(data_id),
                "statement": statement,
                "lesson_type": proposal.lesson_type,
                "source_file": proposal.source_file,
            }
        )
    node_set = [SESSION_LEARNINGS_NODE_SET, *scope]
    await add(items, dataset_id=dataset.id, user=user, node_set=node_set)
    # Only these rows are cognified. Another row of the dataset that is not cognified
    # yet waits for the user's own cognify(), and the repository's row does not reach
    # the code task again, which would start further first lessons.
    await cognify(datasets=[dataset.id], data=[item.data_id for item in items], user=user)
    return stored


# -- Start, from the task that indexes a repository -----------------------------------


async def _first_lessons_in_background(
    repo_row, dataset, user, distillation_mode: DistillationMode | None
) -> None:
    """One run whose failure has nowhere to raise: it is on the run's own record
    (``record_operation``) and in the log."""
    try:
        result = await write_first_lessons(
            repo_row, dataset, user, distillation_mode=distillation_mode
        )
    except Exception as error:
        logger.warning(
            "First lessons of repository %s failed: %s", repo_row.id, error, exc_info=True
        )
        return
    if result is not None:
        logger.info("First lessons of repository %s: %s", repo_row.id, result)


def start_first_lessons(
    repo_row, dataset, user, *, distillation_mode: DistillationMode | None = None
) -> asyncio.Task | None:
    """Start the first lessons of a repository that was just indexed, in the background.

    The cognify CODE_REPO task calls it, which also builds the repositories that
    ``remember(content_type="code")`` adds. Returns the task, or None when there is
    no dataset or coding distillation is off. ``distillation_mode`` is the caller's mode;
    None follows ``DISTILLATION_MODE``.
    """
    if dataset is None or not coding_distillation_enabled(distillation_mode):
        return None
    return start_detached_background_task(
        _first_lessons_in_background(repo_row, dataset, user, distillation_mode)
    )
