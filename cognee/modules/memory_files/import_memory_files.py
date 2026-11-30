"""Import a project's memory files as coding lessons stamped onto its code graph.

``import_memory_files`` takes the content of files such as ``CLAUDE.md`` and
``AGENTS.md``, splits them into statements (``split``), finds where in the code graph
each one belongs (``anchors``), lets one batched model call settle what the research
could not (``judge``), and stores each statement as one coding lesson in the lesson
store's format, with symbol stamps exactly as the session distillation stores them.

Identity. A lesson is its statement: the row id is derived from the dataset, the
project scope and the statement's normalized sentence (lead-ins included; case,
whitespace, ``*`` and backticks, and closing punctuation aside). So the same sentence in
two files, or twice in one, is one lesson that lists every place, and a statement that
moves keeps its row. Editing a sentence makes it another statement: the old lesson is
removed and a new one stored. Headings are not part of the identity or of the text.

Re-import. Only the lessons of the files given are touched, and only lessons this
import wrote (``system_metadata.source == "memory_file"``) in the same project scope:

- ``unchanged``: same sentence and context, same anchoring basis (code dataset,
  repository, model on or off), same places. Nothing is written; the stamps stay those
  of the first import, which is what lets ``locate`` say the code changed since.
- ``relocated``: only the places changed (lines moved, a heading renamed, another file
  says it too or no longer). The row's metadata is rewritten through ``add`` with the
  same id and text, which re-embeds nothing.
- ``replaced``: the wording within one identity, the context block or the anchoring
  basis changed. The row is deleted and stored again, researched and stamped anew.
- removed: no file of the import that held the statement holds it any more, and no
  other file does. A lesson that another, not imported file still lists is kept.
"""

import asyncio
import hashlib
import re
from dataclasses import dataclass, field
from uuid import NAMESPACE_OID, UUID, uuid5

from cognee.context_global_variables import set_database_global_context_variables
from cognee.exceptions import CogneeValidationError
from cognee.modules.data.exceptions import DatasetNotFoundError
from cognee.modules.data.methods import get_authorized_existing_datasets
from cognee.modules.data.models import Data
from cognee.modules.improve.constants import SESSION_LEARNINGS_NODE_SET
from cognee.modules.retrieval.code_retriever import code_graph_snapshot
from cognee.modules.session_distillation.lesson_store import (
    lessons_in_scope,
    mentioned_files,
    project_node_sets,
    render_coding_lesson_document,
)
from cognee.modules.users.exceptions import PermissionDeniedError
from cognee.modules.users.methods import get_default_user
from cognee.modules.users.models import User
from cognee.shared.logging_utils import get_logger

from .anchors import CodeAnchorIndex, StatementResearch, governed_scope, research_statement
from .judge import Judged, deterministic_lesson_type, judge_statements
from .models import (
    DroppedReport,
    FileReport,
    ImportTotals,
    LessonReport,
    MemoryFile,
    MemoryFilesImportResult,
    RemovedReport,
)
from .split import SplitFile, Statement, normalize_path, split_memory_file

logger = get_logger("memory_files")

MEMORY_FILE_SOURCE = "memory_file"
MEMORY_LESSON_TITLE = "Project memory"
DEFAULT_MAX_CANDIDATES = 5


class MemoryFilesImportError(CogneeValidationError):
    """The request cannot be imported as given."""

    def __init__(self, message: str):
        super().__init__(message=message, name="MemoryFilesImportError")


def statement_key(sentence: str) -> str:
    """The identity of a statement: its sentence without case, spacing, emphasis and
    code marks, and closing punctuation."""
    normalized = " ".join(re.sub(r"[*`]", "", sentence).split()).casefold().rstrip(".;:!")
    return hashlib.sha256(normalized.encode()).hexdigest()


def statement_content_hash(statement: Statement) -> str:
    """The version of a statement: its sentence and context block as written."""
    return hashlib.sha256(f"{statement.sentence}\n\n{statement.context}".encode()).hexdigest()


def memory_lesson_id(dataset_id, scope: tuple[str, ...], key: str) -> UUID:
    """Deterministic row id: one statement of one project scope in one dataset."""
    return uuid5(NAMESPACE_OID, f"memory-file-lesson:{dataset_id}:{'|'.join(scope)}:{key}")


def render_memory_lesson(sentence: str, context: str, lesson_type: str) -> str:
    body = f"{sentence}\n\n{context}" if context else sentence
    return render_coding_lesson_document(
        body, session_id="", lesson_type=lesson_type, title=MEMORY_LESSON_TITLE
    )


async def find_memory_file_lessons(dataset_id: UUID, node_set) -> list[Data]:
    """The dataset's imported memory-file lessons in the project scope of ``node_set``.

    Read from ``system_metadata``, the copy cognee wrote, like every lesson fact.
    """
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine

    query = select(Data).where(
        Data.dataset_id == dataset_id,
        Data.system_metadata["source"].as_string() == MEMORY_FILE_SOURCE,
    )
    async with get_relational_engine().get_async_session() as session:
        rows = list((await session.execute(query)).scalars().all())
    return lessons_in_scope(rows, node_set)


def _source(statement: Statement) -> dict:
    return {
        "file": statement.file,
        "lines": list(statement.lines),
        "section": list(statement.section),
    }


def _source_order(source: dict) -> tuple:
    return (source["file"], source["lines"][0])


@dataclass(slots=True)
class _Lesson:
    """One lesson of the plan: what the store holds for it and what the import found."""

    data_id: UUID
    key: str
    status: str
    sources: list[dict]
    occurrences: list[Statement] = field(default_factory=list)
    row: object | None = None
    metadata: dict = field(default_factory=dict)
    text: str = ""
    dropped: bool = False


def plan_import(
    splits: list[SplitFile],
    existing: list,
    *,
    dataset_id,
    scope: tuple[str, ...],
    basis: dict,
) -> tuple[list[_Lesson], list[_Lesson]]:
    """What each statement and each stored lesson of the files becomes: ``(lessons that
    stay or are written, lessons to remove)``. Reads nothing and writes nothing."""
    imported_files = {split.path for split in splits}
    found: dict[str, list[Statement]] = {}
    for split in splits:
        for statement in split.statements:
            found.setdefault(statement_key(statement.sentence), []).append(statement)
    stored = {row.system_metadata["statement_key"]: row for row in existing}

    lessons, removed = [], []
    for key in dict.fromkeys([*found, *stored]):
        row = stored.get(key)
        metadata = row.system_metadata if row is not None else {}
        occurrences = sorted(found.get(key, []), key=lambda item: (item.file, item.lines[0]))
        held = metadata.get("sources") or []
        kept = [source for source in held if source["file"] not in imported_files]
        if not occurrences and len(kept) == len(held):
            continue  # A lesson of files this import was not given.
        sources = sorted([*kept, *map(_source, occurrences)], key=_source_order)
        lesson = _Lesson(
            data_id=row.id if row is not None else memory_lesson_id(dataset_id, scope, key),
            key=key,
            status="stored",
            sources=sources,
            occurrences=occurrences,
            row=row,
            metadata=dict(metadata),
        )
        if not sources:
            removed.append(lesson)
            continue
        if row is None:
            pass
        elif not occurrences or (
            metadata.get("content_hash") == statement_content_hash(occurrences[0])
            and metadata.get("anchor_basis") == basis
        ):
            lesson.status = "unchanged" if sources == held else "relocated"
        else:
            lesson.status = "replaced"
        lessons.append(lesson)
    return lessons, removed


def lesson_metadata(
    statement: Statement,
    research: StatementResearch | None,
    judged: Judged,
    index: CodeAnchorIndex | None,
    *,
    key: str,
    sources: list[dict],
    scope: tuple[str, ...],
    basis: dict,
) -> dict:
    """The metadata of one imported lesson: the coding lesson's own fields and the
    import's provenance. Stored as ``external_metadata`` and as ``system_metadata``."""
    anchors, files, stamps = [], [], {}
    unresolved, ambiguous = [], []
    if research is not None and index is not None:
        for candidate in [*research.accepted, *judged.chosen, *research.scope]:
            symbol_stamps = index.stamps(candidate.node_id) if candidate.kind == "symbol" else []
            stamps.update((tuple(stamp.items()), stamp) for stamp in symbol_stamps)
            anchors.append(
                {
                    "kind": candidate.kind,
                    "name": candidate.name,
                    "file": candidate.file,
                    "evidence": candidate.evidence,
                    "matched": candidate.matched,
                    "ambiguous": candidate.ambiguous,
                    "stamp": "stamped" if symbol_stamps else "none",
                }
            )
            if candidate.kind in ("file", "symbol") and candidate.file:
                files.append(candidate.file)
        unresolved = list(research.unresolved) + [
            {
                "reference": name,
                "kind": "symbol",
                "reason": "named as code of the repository, not in the code graph",
            }
            for name in judged.missing_names
        ]
        files += research.files
        files += [item["reference"] for item in unresolved if item["kind"] == "path"]
        chosen = {candidate.key for candidate in judged.chosen}
        open_names: dict[str, list] = {}
        for candidate in research.offered:
            if candidate.ambiguous:
                open_names.setdefault(candidate.matched, []).append(candidate)
        ambiguous = [
            {"reference": reference, "candidates": [c.name for c in candidates]}
            for reference, candidates in open_names.items()
            if not any(candidate.key in chosen for candidate in candidates)
        ]
    else:
        files = mentioned_files(statement.sentence)
    return {
        "lesson_type": judged.lesson_type,
        "state_key": "",
        "session_id": "",
        "session_date": "",
        "git_commit": "",
        "git_branch": "",
        "files": list(dict.fromkeys(files)),
        "symbols": list(stamps.values()),
        "project_node_sets": list(scope),
        "source": MEMORY_FILE_SOURCE,
        "source_file": sources[0]["file"],
        "source_lines": sources[0]["lines"],
        "sources": sources,
        "statement": statement.sentence,
        "context": statement.context,
        "statement_key": key,
        "content_hash": statement_content_hash(statement),
        "about_codebase": judged.about_codebase,
        "anchors": anchors,
        "unresolved": unresolved,
        "ambiguous": ambiguous,
        "anchor_basis": basis,
    }


def _research(
    lessons: list[_Lesson],
    splits: list[SplitFile],
    index: CodeAnchorIndex | None,
    max_candidates: int,
) -> list[StatementResearch | None]:
    """The research of each lesson's statement (None without a code graph)."""
    if index is None:
        return [None for _lesson in lessons]
    governed = {split.path: governed_scope(split, index) for split in splits}
    return [
        research_statement(
            lesson.occurrences[0],
            index,
            governed[lesson.occurrences[0].file],
            max_candidates=max_candidates,
        )
        for lesson in lessons
    ]


async def _authorized_dataset(dataset, permission: str, user):
    try:
        found = await get_authorized_existing_datasets([dataset], permission, user)
    except PermissionDeniedError:
        found = []
    return found[0] if found else None


def _file_reports(
    splits: list[SplitFile], lessons: list[_Lesson], removed: list[_Lesson], existing: list
) -> list[FileReport]:
    by_key = {lesson.key: lesson for lesson in lessons}
    reports = []
    for split in splits:
        report = FileReport(
            path=split.path,
            found=len(split.statements),
            dropped=[
                DroppedReport(lines=block.lines, text=block.text, reason=block.reason)
                for block in split.dropped
            ],
        )
        here = set()
        for statement in split.statements:
            lesson = by_key[statement_key(statement.sentence)]
            here.add(lesson.key)
            if lesson.dropped:
                report.dropped.append(
                    DroppedReport(
                        lines=statement.lines, text=statement.sentence, reason="not_a_lesson"
                    )
                )
            elif statement is lesson.occurrences[0]:
                setattr(report, lesson.status, getattr(report, lesson.status) + 1)
            else:
                report.duplicates += 1
        report.removed = sum(
            1
            for row in existing
            if row.system_metadata["statement_key"] not in here
            and any(
                source["file"] == split.path for source in row.system_metadata.get("sources") or []
            )
        )
        report.dropped.sort(key=lambda dropped: dropped.lines)
        reports.append(report)
    return reports


async def import_memory_files(
    *,
    dataset: str | UUID,
    files: list[MemoryFile | dict],
    project_node_sets: list[str] | None = None,
    code_dataset: str | UUID | None = None,
    repo: str | None = None,
    use_llm: bool = True,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    user: User | None = None,
) -> MemoryFilesImportResult:
    """Store the statements of a project's memory files as stamped coding lessons.

    Args:
        dataset: Name or id of the dataset the lessons live in. Needs write permission,
            and delete permission when the import removes or replaces a lesson.
        files: ``{"path", "content"}`` per memory file, the path relative to the
            repository root. The caller reads the files; the server needs no checkout.
        project_node_sets: The project scope of the lessons, as session lessons carry
            it (the plugin's node set of the repository). Empty for an unscoped project.
        code_dataset: Name or id of the dataset holding the repository's code graph
            (read permission). Without it the lessons are stored unstamped, with the
            files their text names and no anchors (``stamped`` false in the report).
        repo: The repository of the code graph to stamp against, by its exact name.
            Needed only when the code dataset holds several.
        use_llm: False turns the model step off: only explicit, unambiguous anchors are
            kept, nothing is dropped as not a lesson, and each statement is typed by its
            wording (``judge.deterministic_lesson_type``).
        max_candidates: How many searched candidates a statement without an explicit
            symbol is offered to the model with; the rest are not shown to it.
        user: The acting user; the default user when None.

    Raises:
        DatasetNotFoundError: a dataset does not exist or the user may not use it so.
        PermissionDeniedError: a lesson has to be removed and the user may not delete.
        MemoryFilesImportError: no files, a path given twice, ``repo`` without
            ``code_dataset``.
        CodeSearchValidationError: the code dataset has no code graph, or ``repo``
            does not name one of its repositories.
        MemoryFileJudgementError: the model left a statement unjudged. Nothing was written.
    """
    # Imported lazily to avoid a circular import through the cognee package root.
    from cognee.api.v1.add import add
    from cognee.api.v1.cognify import cognify
    from cognee.api.v1.datasets.datasets import datasets
    from cognee.tasks.ingestion.data_item import DataItem

    if user is None:
        user = await get_default_user()
    memory_files = [MemoryFile.model_validate(item) for item in files]
    paths = [normalize_path(item.path) for item in memory_files]
    if not memory_files or not all(paths):
        raise MemoryFilesImportError("files must hold at least one {path, content} with a path.")
    if len(set(paths)) != len(paths):
        raise MemoryFilesImportError("files names a path more than once.")
    if repo is not None and code_dataset is None:
        raise MemoryFilesImportError("repo names a repository of code_dataset; give both.")
    if max_candidates < 1:
        raise MemoryFilesImportError("max_candidates must be at least 1.")

    target = await _authorized_dataset(dataset, "write", user)
    if target is None:
        raise DatasetNotFoundError(message=f"Dataset '{dataset}' not found or not writable.")
    scope = project_node_sets_of(project_node_sets)
    node_set = [SESSION_LEARNINGS_NODE_SET, *scope]

    index, code = None, None
    if code_dataset is not None:
        code = await _authorized_dataset(code_dataset, "read", user)
        if code is None:
            raise DatasetNotFoundError(
                message=f"Code dataset '{code_dataset}' not found or not readable."
            )
        async with set_database_global_context_variables(code.id, code.owner_id):
            snapshot = await code_graph_snapshot()
        index = await asyncio.to_thread(CodeAnchorIndex, snapshot, repo)
    basis = {
        "code_dataset_id": str(code.id) if code is not None else None,
        "repo": index.repo if index is not None else None,
        "llm": use_llm,
    }

    splits = await asyncio.to_thread(
        lambda: [split_memory_file(item.path, item.content) for item in memory_files]
    )
    existing = await find_memory_file_lessons(target.id, node_set)
    lessons, removed = plan_import(splits, existing, dataset_id=target.id, scope=scope, basis=basis)

    # Research and judge the statements that are new or changed; nothing is written yet.
    fresh = [lesson for lesson in lessons if lesson.status in ("stored", "replaced")]
    researched = await asyncio.to_thread(_research, fresh, splits, index, max_candidates)
    items = [
        (lesson.occurrences[0], research or StatementResearch())
        for lesson, research in zip(fresh, researched)
    ]
    llm_calls = 0
    if use_llm and items:
        judgements, llm_calls = await judge_statements(items, basis["repo"])
    else:
        judgements = [
            Judged(
                usable=True,
                about_codebase=None,
                lesson_type=deterministic_lesson_type(statement.sentence, bool(research.accepted)),
                chosen=[],
            )
            for statement, research in items
        ]
    for lesson, research, judged in zip(fresh, researched, judgements):
        lesson.dropped = not judged.usable
        if lesson.dropped:
            continue
        statement = lesson.occurrences[0]
        lesson.metadata = lesson_metadata(
            statement,
            research,
            judged,
            index,
            key=lesson.key,
            sources=lesson.sources,
            scope=scope,
            basis=basis,
        )
        lesson.text = render_memory_lesson(
            statement.sentence, statement.context, judged.lesson_type
        )
    for lesson in lessons:
        if lesson.status == "relocated":
            lesson.metadata = {
                **lesson.metadata,
                "sources": lesson.sources,
                "source_file": lesson.sources[0]["file"],
                "source_lines": lesson.sources[0]["lines"],
            }
            lesson.text = render_memory_lesson(
                lesson.metadata["statement"],
                lesson.metadata["context"],
                lesson.metadata["lesson_type"],
            )

    # Write: the rows that go, then the rows that come, then one cognify for the batch.
    to_delete = removed + [
        lesson
        for lesson in lessons
        if lesson.row is not None and (lesson.status == "replaced" or lesson.dropped)
    ]
    if to_delete and await _authorized_dataset(target.id, "delete", user) is None:
        raise PermissionDeniedError(
            message=(
                f"Dataset '{dataset}' is writable but not deletable for this user; the import "
                f"has {len(to_delete)} lesson(s) to remove or replace, which needs delete "
                "permission."
            )
        )
    for lesson in to_delete:
        await datasets.delete_data(
            dataset_id=target.id, data_id=lesson.data_id, user=user, delete_dataset_if_empty=False
        )
    kept = [lesson for lesson in lessons if not lesson.dropped]
    written = [lesson for lesson in kept if lesson.status != "unchanged"]
    if written:
        await add(
            [
                DataItem(
                    data=lesson.text,
                    external_metadata=lesson.metadata,
                    # The copy the lesson store trusts: users cannot write system_metadata.
                    system_metadata=dict(lesson.metadata),
                    data_id=lesson.data_id,
                    literal_text=True,
                )
                for lesson in written
            ],
            dataset_id=target.id,
            user=user,
            node_set=node_set,
            # A relocated lesson is a row add has already completed, given again
            # with the same id and text for its metadata to be rewritten: with
            # either flag set, add would skip it.
            incremental_loading=False,
            data_cache=False,
        )
    if any(lesson.status in ("stored", "replaced") for lesson in written):
        await cognify(datasets=[target.id], user=user)

    file_reports = _file_reports(splits, lessons, removed, existing)
    lesson_reports = [
        LessonReport(id=lesson.data_id, status=lesson.status, **_reported(lesson.metadata))
        for lesson in kept
    ]
    totals = ImportTotals(
        files=len(file_reports),
        dropped=sum(len(report.dropped) for report in file_reports),
        removed=len(removed),
        lessons=len(lesson_reports),
        stamped_lessons=sum(1 for report in lesson_reports if report.symbols),
        stamps=sum(len(report.symbols) for report in lesson_reports),
        unresolved=sum(len(report.unresolved) for report in lesson_reports),
        **{
            name: sum(getattr(report, name) for report in file_reports)
            for name in ("found", "stored", "replaced", "relocated", "unchanged", "duplicates")
        },
    )
    logger.info(
        "Memory files import: dataset=%s files=%d stored=%d replaced=%d relocated=%d "
        "unchanged=%d removed=%d dropped=%d llm_calls=%d",
        target.id,
        totals.files,
        totals.stored,
        totals.replaced,
        totals.relocated,
        totals.unchanged,
        totals.removed,
        totals.dropped,
        llm_calls,
    )
    return MemoryFilesImportResult(
        dataset_id=target.id,
        project_node_sets=list(scope),
        code_dataset_id=code.id if code is not None else None,
        repo=basis["repo"],
        stamped=index is not None,
        llm_enabled=use_llm,
        llm_calls=llm_calls,
        files=file_reports,
        lessons=lesson_reports,
        removed=[
            RemovedReport(
                id=lesson.data_id,
                statement=lesson.metadata.get("statement", ""),
                sources=lesson.metadata.get("sources") or [],
            )
            for lesson in removed
        ],
        totals=totals,
    )


def project_node_sets_of(names: list[str] | None) -> tuple[str, ...]:
    """The project scope a request names, as the lesson store compares scopes."""
    if names is not None and not (
        isinstance(names, list) and all(isinstance(name, str) and name.strip() for name in names)
    ):
        raise MemoryFilesImportError("project_node_sets must be a list of non-blank names.")
    return project_node_sets(names or [])


def _reported(metadata: dict) -> dict:
    return {
        name: metadata[name]
        for name in (
            "lesson_type",
            "statement",
            "sources",
            "files",
            "anchors",
            "symbols",
            "unresolved",
            "ambiguous",
        )
    }
