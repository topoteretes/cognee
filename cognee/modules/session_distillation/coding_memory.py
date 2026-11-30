"""One read of a project's coding memory: its lessons, open worklist and a revision.

A coding agent's plugin shows a project's coding lessons (``lesson_store``) and open
worklist (``summary``) at session start, per prompt and when a file is read. This is
the one read behind all three: the lesson and summary rows of the dataset are selected
by their ``system_metadata`` in the database, so the cost follows the number of lessons
and summaries, not the number of documents, and each lesson comes back with its
statement, so a client fetches no text of its own.

``revision`` names the state of one (dataset, project scope) pair: a hash over the id,
content hash and ``system_metadata`` of every lesson and summary row in the scope. It
does not depend on ``file``, ``lesson_types`` or ``limit``, and not on a row's
``updated_at``, which also moves when a pipeline stamps its status on the row.
"""

import asyncio
import hashlib
import json
from uuid import UUID

from cognee.infrastructure.files.utils.open_data_file import open_data_file
from cognee.infrastructure.utils.run_async import run_async
from cognee.modules.data.models import Data

from .lesson_store import (
    LESSON_TYPE_HEADER,
    STATE_KEY_HEADER,
    lessons_in_scope,
    project_node_sets,
)
from .summary import SUMMARY_TYPE, open_worklist, summaries_in_scope

# -- Rows ----------------------------------------------------------------------------


async def coding_memory_rows(dataset_id: UUID) -> list[Data]:
    """The dataset's rows that cognee stored as a coding lesson or a session summary.

    Both kinds are read from ``system_metadata`` only (see ``lesson_store``), in one
    query, so the lessons, the worklist and the revision describe one state.
    """
    from sqlalchemy import or_, select

    from cognee.infrastructure.databases.relational import get_relational_engine

    query = select(Data).where(
        Data.dataset_id == dataset_id,
        or_(
            # NULL (no metadata, no key) compares as unknown, so only rows with a type match.
            Data.system_metadata["lesson_type"].as_string() != "",
            Data.system_metadata["summary_type"].as_string() == SUMMARY_TYPE,
        ),
    )
    async with get_relational_engine().get_async_session() as session:
        return list((await session.execute(query)).scalars().all())


def scope_revision(dataset_id: UUID, project: list[str], rows: list) -> str:
    """The revision of one project scope: changes when a lesson or summary row of the
    scope is added, replaced or deleted, or when its text or metadata changes."""
    entries = sorted(
        [str(row.id), str(row.content_hash or ""), row.system_metadata] for row in rows
    )
    state = json.dumps([str(dataset_id), project, entries], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(state.encode()).hexdigest()


# -- Lessons -------------------------------------------------------------------------


def lesson_statement(text: str) -> str:
    """The statement of a lesson document: its text below the headers and the title
    (the layout ``render_coding_lesson_document`` writes). The title is the one
    Markdown heading that follows the headers, whatever it says: a session lesson's
    is ``# Session learning (session <id>)``, and a lesson of another origin has its own."""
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


async def _read_text(raw_data_location: str) -> str:
    """The stored text of a document, through the storage layer every raw read uses."""
    async with open_data_file(raw_data_location, mode="r", encoding="utf-8") as file:
        return await run_async(file.read)


def names_file(name, file: str) -> bool:
    """Whether a lesson's file name means ``file`` (a path from the repository root).

    It does when it is the path or its tail (``store.py``, ``inventory/store.py``),
    case-insensitive, or the module form the distillation also writes
    (``inventory.store``).
    """
    lowered = str(name or "").strip().lower()
    while lowered.startswith("./"):
        lowered = lowered.removeprefix("./")
    if not lowered:
        return False
    path = file.lower()
    if path == lowered or path.endswith("/" + lowered):
        return True
    module = path.rsplit(".", 1)[0].replace("/", ".")
    return "/" not in lowered and (module == lowered or module.endswith("." + lowered))


def symbols_in_file(metadata: dict, file: str) -> list[str] | None:
    """The names of the lesson's stamped symbols that live in ``file``, sorted; None
    when the lesson names neither the file nor a symbol in it."""
    names = {
        str(symbol["name"]).rsplit(".", 1)[-1]
        for symbol in metadata.get("symbols") or []
        if isinstance(symbol, dict) and symbol.get("name") and names_file(symbol.get("file"), file)
    }
    if names or any(names_file(name, file) for name in metadata.get("files") or []):
        return sorted(names)
    return None


def _newest_first(row) -> tuple:
    """The order clients list lessons in: session date, then creation time."""
    created_at = row.created_at.isoformat() if row.created_at else ""
    return (str(row.system_metadata.get("session_date") or ""), created_at, str(row.id))


# -- The read ------------------------------------------------------------------------


async def read_coding_memory(
    dataset_id: UUID,
    project: list[str],
    *,
    file: str | None = None,
    lesson_types: list[str] | None = None,
    if_revision: str | None = None,
    limit: int | None = None,
) -> dict:
    """The coding lessons and open worklist of one project scope of a dataset.

    ``project`` is the scope's node sets; a lesson or summary is in the scope when
    its own project node sets are the same set (an empty list is the scope of
    sessions with no pinned node set). The caller has checked read permission.

    Returns ``{"revision", "unchanged": True}`` when ``if_revision`` is the scope's
    revision, otherwise::

        {"dataset_id", "project_node_sets", "revision", "unchanged": False,
         "lessons": [{"data_id", "created_at", "updated_at", "metadata", "statement",
                      "symbols_in_file"}],          # symbols_in_file only with ``file``
         "lessons_total", "lessons_omitted",
         "worklist": [{"id", "text", "session_id", "updated_at"}]}

    ``lessons`` are newest first (session date, then creation time). ``file`` keeps
    the lessons that name the file or have a stamped symbol in it, ``lesson_types``
    those of the listed types, and ``limit`` the first that many of the rest:
    ``lessons_total`` counts the lessons that matched and ``lessons_omitted`` those
    ``limit`` left out. The worklist is the scope's whole one (``summary.open_worklist``).
    """
    scope = list(project_node_sets(project))
    rows = await coding_memory_rows(dataset_id)
    lessons = lessons_in_scope(rows, scope)
    summary_rows = [row for row in rows if summaries_in_scope([row], scope)]
    revision = scope_revision(dataset_id, scope, lessons + summary_rows)
    if if_revision is not None and if_revision == revision:
        return {"revision": revision, "unchanged": True}

    if lesson_types is not None:
        lessons = [row for row in lessons if row.system_metadata["lesson_type"] in lesson_types]
    in_file: dict[UUID, list[str]] = {}
    if file is not None:
        for row in lessons:
            names = symbols_in_file(row.system_metadata, file)
            if names is not None:
                in_file[row.id] = names
        lessons = [row for row in lessons if row.id in in_file]
    lessons.sort(key=_newest_first, reverse=True)
    listed = lessons if limit is None else lessons[:limit]
    texts = await asyncio.gather(*(_read_text(row.raw_data_location) for row in listed))

    return {
        "dataset_id": str(dataset_id),
        "project_node_sets": scope,
        "revision": revision,
        "unchanged": False,
        "lessons": [
            {
                "data_id": str(row.id),
                "created_at": row.created_at.isoformat() if row.created_at else None,
                "updated_at": row.updated_at.isoformat() if row.updated_at else None,
                "metadata": row.system_metadata,
                "statement": lesson_statement(text),
                **({"symbols_in_file": in_file[row.id]} if file is not None else {}),
            }
            for row, text in zip(listed, texts, strict=True)
        ],
        "lessons_total": len(lessons),
        "lessons_omitted": len(lessons) - len(listed),
        "worklist": open_worklist([row.system_metadata for row in summary_rows]),
    }
