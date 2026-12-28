"""Read a project's coding lessons, and count their uses.

``read_lessons`` is the one request a coding agent's plugin makes for lessons. It
selects the lesson rows of a dataset by the metadata cognee wrote
(``lesson_store``) and returns each with what the plugin decides on: the quality
gate's verdict, the status of its stamps in the caller's checkout, how often it
was used, and, with a query text, its distance from the query. The to-do items the
project's sessions left unfinished (``summary``) and the files that have a stamped
lesson come back in the same answer. A request for one file reads only the lessons
stamped on that file.
Each lesson says where it comes from (``origin``): ``session`` for a lesson learned in
a session, ``markdown`` for a first lesson, which is the repository's own text.

A lesson's use count lives in its row's metadata, next to the other lesson facts,
and ``increase_use_counts`` adds one under a row lock, so two increases at the same
moment are both kept.
"""

from typing import Literal, get_args
from uuid import UUID

from cognee.context_global_variables import set_database_global_context_variables
from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.infrastructure.databases.vector import get_vector_engine_async
from cognee.infrastructure.databases.vector.exceptions import CollectionNotFoundError
from cognee.infrastructure.files.utils.open_data_file import open_data_file
from cognee.infrastructure.utils.run_async import run_async
from cognee.modules.data.methods import count_dataset_data
from cognee.modules.data.models import Data
from cognee.modules.improve.constants import SESSION_LEARNINGS_NODE_SET
from cognee.modules.retrieval.exceptions.exceptions import NoDataError
from cognee.modules.search.methods.search import DatasetNoDataError, NoSearchableMemoryError
from cognee.shared.async_utils import gather_with_concurrency_limit
from cognee.shared.logging_utils import get_logger
from cognee.tasks.code_graph import enola_serve

from .lesson_gate import GATE_FAILED, GATE_UNJUDGED
from .lesson_stamps import lesson_status, stamp_statuses
from .lesson_store import (
    LESSON_TYPE_HEADER,
    STATE_KEY_HEADER,
    lesson_origin,
    lessons_in_scope,
    project_node_sets,
)
from .summary import open_todo_items, summaries_in_scope, summary_rows

logger = get_logger("session_distillation.lessons")

# How many lesson files are read at once. Every lesson is read; this only keeps a
# request from opening one file or one storage connection per lesson at a time.
LESSON_READ_CONCURRENCY = 20
# Which projects' lessons a query reads: every project, this project only, or the
# other projects only.
LessonProjects = Literal["all", "own", "others"]
LESSON_PROJECTS = get_args(LessonProjects)


def _has_stamp_on(file: str, dialect: str):
    """The condition that a row's metadata holds a stamp on ``file``.

    ``stamps`` is a JSON array inside a JSON column, and SQL has no common way to look
    into one: PostgreSQL unnests it with ``json_array_elements``, SQLite with
    ``json_each``. A row whose ``stamps`` is not an array has no stamp on any file.
    """
    from sqlalchemy import JSON, case, column, func, select

    if dialect == "postgresql":
        stamps = Data.system_metadata["stamps"]
        # ``json_array_elements`` raises on anything but an array, and PostgreSQL may
        # evaluate it before the other conditions, so the array test is inside its
        # argument: without an array the CASE is NULL, which unnests to no rows.
        stamp = func.json_array_elements(
            case((func.json_typeof(stamps) == "array", stamps))
        ).table_valued(column("value", JSON), name="stamp")
        stamp_file = stamp.c.value["file"].as_string()
    else:
        stamp = func.json_each(Data.system_metadata, "$.stamps").table_valued("value", name="stamp")
        stamp_file = func.json_extract(stamp.c.value, "$.file")
    return select(1).select_from(stamp).where(stamp_file == file).correlate(Data).exists()


async def lesson_rows(dataset_id: UUID, file: str | None = None) -> list[Data]:
    """The dataset's rows that cognee stored as a coding lesson (``system_metadata``
    carries ``lesson_type``; see ``lesson_store``). With ``file``, only the lessons
    with a stamp on that file, selected in the database."""
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine

    engine = get_relational_engine()
    query = select(Data).where(
        Data.dataset_id == dataset_id,
        # NULL (no metadata, no key) compares as unknown, so only lesson rows match.
        Data.system_metadata["lesson_type"].as_string() != "",
    )
    if file is not None:
        query = query.where(_has_stamp_on(file, engine.engine.dialect.name))
    async with engine.get_async_session() as session:
        return list((await session.execute(query)).scalars().all())


def lesson_statement(text: str) -> str:
    """The statement of a lesson document: its text below the headers and the title
    (the layout ``render_coding_lesson_document`` writes)."""
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if line.startswith("# "):
            index += 1
            break
        if line and not line.startswith((LESSON_TYPE_HEADER, STATE_KEY_HEADER)):
            break
        index += 1
    return "\n".join(lines[index:]).strip()


async def read_statement(row) -> str:
    """The statement of a lesson row, read through the storage layer every raw read uses."""
    async with open_data_file(row.raw_data_location, mode="r", encoding="utf-8") as file:
        return lesson_statement(await run_async(file.read))


async def lesson_distances(dataset, query: str) -> dict[str, float]:
    """The distance of every lesson of the dataset from the query, by lesson id.

    Read from the lessons' chunks in the vector store, with no limit; a lesson with
    several chunks gets its smallest distance. A dataset with no chunks has nothing to
    search: it raises the 404 a search of it raises (``NoSearchableMemoryError``), which
    says what the dataset is missing.
    """
    async with set_database_global_context_variables(dataset.id, dataset.owner_id):
        vector_engine = await get_vector_engine_async()
        try:
            results = await vector_engine.search(
                "DocumentChunk_text",
                query_text=query,
                query_vector=None,
                limit=None,
                include_payload=True,
                node_name=[SESSION_LEARNINGS_NODE_SET],
            )
        except CollectionNotFoundError as error:
            graph_is_empty = await (await get_graph_engine()).is_empty()
            data_item_count = await count_dataset_data(dataset.id) if graph_is_empty else None
            missing = NoDataError(f"Dataset '{dataset.name}' has no document chunks to search.")
            raise NoSearchableMemoryError(
                [
                    DatasetNoDataError(
                        dataset,
                        missing,
                        graph_is_empty=graph_is_empty,
                        data_item_count=data_item_count,
                    )
                ]
            ) from error
    distances: dict[str, float] = {}
    for result in results or []:
        document_id = str((result.payload or {}).get("document_id") or "")
        if document_id and result.score < distances.get(document_id, float("inf")):
            distances[document_id] = float(result.score)
    return distances


async def _checked_stamps(checkout: str | None, rows: list) -> dict[UUID, list[dict]] | None:
    """The stamps of ``rows`` with their status in the checkout, by lesson id; None
    when there is no checkout or enola cannot read it.

    The request does not wait for a new index: when files changed since enola built
    its index, it asks for a new one and answers from the index enola has, in which a
    stamp of a function or class in a changed file is ``not_checked``.
    """
    if not checkout:
        return None
    stamps = [stamp for row in rows for stamp in row.system_metadata.get("stamps") or []]
    try:
        # Also without stamps to check, the answer says whether the server may read
        # the checkout.
        root = enola_serve.resolve_checkout_path(checkout)
        changed = await enola_serve.files_changed_since_index(root) if stamps else set()
        if changed:
            enola_serve.request_refresh(checkout)
        checked = iter(await stamp_statuses(root, stamps, changed))
    except enola_serve.EnolaUnavailableError as error:
        logger.info("No stamp status, enola is not available for %s: %s", checkout, error)
        return None
    return {
        row.id: [next(checked) for _ in row.system_metadata.get("stamps") or []] for row in rows
    }


async def read_lessons(
    dataset,
    project: list[str],
    *,
    query: str | None = None,
    checkout: str | None = None,
    git_branch: str | None = None,
    include_failed: bool = False,
    projects: LessonProjects = "all",
    only_unstamped_from_other_projects: bool = False,
    file: str | None = None,
    max_distance: float | None = None,
    limit: int | None = None,
) -> dict:
    """The coding lessons and open to-do items of one project of a dataset.

    ``project`` is the project's node sets (the session's pinned node set); a lesson
    belongs to it when its own project node sets are the same set. The caller has
    checked read permission on ``dataset``.

    Without ``query`` the answer holds the project's lessons, most used first. With
    ``query`` it holds the lessons nearest first, each with its ``distance`` from the
    query: of every project (``projects="all"``), of this project only (``"own"``) or
    of the other projects only (``"others"``). ``only_unstamped_from_other_projects``
    then leaves out the lessons of other projects that have a stamp, since they are
    about code this project does not have, and ``max_distance`` leaves out the
    lessons farther from the query (and those with no distance). ``file`` keeps only
    the lessons with a stamp on that file (its path in the repository, as the stamps
    record it); such a request reads only those lessons, so its answer has no
    ``stamped_files`` and no to-do items. ``limit`` returns at most that many, after
    the order above. Every filter is off by default; ``projects``,
    ``only_unstamped_from_other_projects`` and ``max_distance`` need a ``query``.

    Each lesson is ``{"data_id", "statement", "origin", "project_node_sets", "metadata",
    "gate_status", "gate_reason", "use_count"}`` plus ``"distance"`` with a query.
    ``project_node_sets`` is the project the lesson belongs to, so a lesson of another
    project can be shown with its project. ``total_lessons`` is how many lessons the
    answer would hold without ``limit``. ``origin`` is
    ``session`` or ``markdown`` (a first lesson). ``distance`` is None for a lesson
    with no chunk in the vector store, which is every failed lesson: its memory is
    deleted when it fails (``stored_lessons``). A query on a dataset with no chunks at
    all raises ``NoSearchableMemoryError`` (404), as a search of that dataset does. ``gate_status`` is
    ``passed``, ``failed`` or ``unjudged`` (never put through the quality gate); failed
    lessons are left out unless ``include_failed``. With a ``checkout`` that enola can
    read, each lesson of the project also has ``"stamps"`` (each stamp with its
    ``status``) and, when it has stamps, one ``"stamp_status"``: ``unchanged``,
    ``changed``, ``moved`` (with ``"moved_to"``), ``removed``, ``several_matches`` or
    ``not_checked`` (the code's file changed after enola's last index);
    ``stamps_checked`` says whether that happened.

    ``stamped_files`` are the files that have a stamp of at least one lesson of the
    project, sorted: the values of ``file`` for which a request without ``query`` (and
    with the same ``include_failed``) returns a lesson, so a client asks for no other
    file. It depends on no other option and is not cut by ``limit``.

    ``todo_items`` are the items the project's sessions left unfinished, of
    ``git_branch`` when given: ``{"id", "text", "git_branch", "session_id", "updated_at"}``.
    The empty project (sessions with no pinned node set) has no shared to-do list,
    because such sessions can belong to unrelated repositories.
    """
    if projects not in LESSON_PROJECTS:
        raise ValueError(f"projects must be one of {', '.join(LESSON_PROJECTS)}, not {projects!r}")
    if query is None and (
        projects != "all" or only_unstamped_from_other_projects or max_distance is not None
    ):
        raise ValueError(
            "projects, only_unstamped_from_other_projects and max_distance need a query"
        )
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be at least 1, not {limit}")

    scope = list(project_node_sets(project))
    rows = await lesson_rows(dataset.id, file)
    in_project = {row.id for row in lessons_in_scope(rows, scope)}
    if not include_failed:
        rows = [row for row in rows if row.system_metadata.get("gate_status") != GATE_FAILED]
    stamped_files = sorted(
        {
            stamp["file"]
            for row in rows
            if row.id in in_project
            for stamp in row.system_metadata.get("stamps") or []
            if stamp.get("file")
        }
    )

    distances: dict[str, float] | None = None
    if query is None:
        rows = [row for row in rows if row.id in in_project]
        # Most used first; among equally used lessons, the newest session first.
        rows.sort(key=lambda row: str(row.system_metadata.get("session_date") or ""), reverse=True)
        rows.sort(key=lambda row: int(row.system_metadata.get("use_count") or 0), reverse=True)
    else:
        if projects == "own":
            rows = [row for row in rows if row.id in in_project]
        elif projects == "others":
            rows = [row for row in rows if row.id not in in_project]
        if only_unstamped_from_other_projects:
            rows = [
                row for row in rows if row.id in in_project or not row.system_metadata.get("stamps")
            ]
        distances = await lesson_distances(dataset, query)
        if max_distance is not None:
            rows = [
                row
                for row in rows
                if distances.get(str(row.id)) is not None and distances[str(row.id)] <= max_distance
            ]
        rows.sort(key=lambda row: distances.get(str(row.id), float("inf")))
    total_lessons = len(rows)
    if limit is not None:
        rows = rows[:limit]

    checked = await _checked_stamps(checkout, [row for row in rows if row.id in in_project])
    statements = await gather_with_concurrency_limit(
        [lambda row=row: read_statement(row) for row in rows], LESSON_READ_CONCURRENCY
    )

    lessons = []
    for row, statement in zip(rows, statements, strict=True):
        metadata = row.system_metadata
        lesson = {
            "data_id": str(row.id),
            "statement": statement,
            "origin": lesson_origin(metadata),
            "project_node_sets": list(project_node_sets(row.node_set)),
            "metadata": metadata,
            "gate_status": metadata.get("gate_status") or GATE_UNJUDGED,
            "gate_reason": metadata.get("gate_reason"),
            "use_count": int(metadata.get("use_count") or 0),
        }
        if distances is not None:
            lesson["distance"] = distances.get(str(row.id))
        if checked is not None and row.id in checked:
            lesson["stamps"] = checked[row.id]
            lesson.update(lesson_status(checked[row.id]))
        lessons.append(lesson)

    answer = {
        "dataset_id": str(dataset.id),
        "project_node_sets": scope,
        "stamps_checked": checked is not None,
        "total_lessons": total_lessons,
        "lessons": lessons,
        "todo_items": [],
    }
    if file is None:
        answer["stamped_files"] = stamped_files
        if scope:
            summaries = summaries_in_scope(await summary_rows(dataset.id), scope)
            answer["todo_items"] = open_todo_items(summaries, git_branch)
    return answer


async def update_lesson_metadata(dataset_id: UUID, changes: dict[UUID, dict]) -> list[UUID]:
    """Merge ``changes[id]`` into the metadata of each named lesson row of the dataset.

    Both copies are written: ``system_metadata``, which cognee trusts, and
    ``external_metadata``, which the dataset listing shows. A value that is a callable
    gets the stored value and returns the new one. The rows are locked from before they
    are read until they are written. Returns the ids that are lessons of the dataset.
    """
    from sqlalchemy import select, update

    from cognee.infrastructure.databases.relational import get_relational_engine

    named = (Data.dataset_id == dataset_id, Data.id.in_(list(changes)))
    updated: list[UUID] = []
    async with get_relational_engine().get_async_session() as session:
        # The lock: a write that changes nothing, as the first statement of the
        # transaction. It holds the rows (the whole database on SQLite, where
        # SELECT ... FOR UPDATE does nothing) until the commit, so a second caller
        # reads the metadata only after this one wrote it.
        await session.execute(update(Data).where(*named).values(name=Data.name))
        for row in (await session.execute(select(Data).where(*named))).scalars().all():
            metadata = row.system_metadata
            if not isinstance(metadata, dict) or not metadata.get("lesson_type"):
                continue
            new_values = {
                key: value(metadata.get(key)) if callable(value) else value
                for key, value in changes[row.id].items()
            }
            # A new dict on each column: the ORM writes a JSON column only when its
            # value is replaced.
            row.system_metadata = {**metadata, **new_values}
            external = row.external_metadata if isinstance(row.external_metadata, dict) else {}
            row.external_metadata = {**external, **new_values}
            updated.append(row.id)
        await session.commit()
    return updated


async def increase_use_counts(dataset_id: UUID, lesson_ids: list[UUID | str]) -> dict:
    """Add one use to each named lesson of the dataset.

    Returns ``{"increased": [ids], "unknown": [ids]}``; ``unknown`` are the ids that
    are not lessons of the dataset. An id named twice is counted once.
    """
    wanted = list(dict.fromkeys(UUID(str(lesson_id)) for lesson_id in lesson_ids))
    increased = await update_lesson_metadata(
        dataset_id,
        {lesson_id: {"use_count": lambda count: int(count or 0) + 1} for lesson_id in wanted},
    )
    return {
        "increased": [str(lesson_id) for lesson_id in wanted if lesson_id in increased],
        "unknown": [str(lesson_id) for lesson_id in wanted if lesson_id not in increased],
    }
