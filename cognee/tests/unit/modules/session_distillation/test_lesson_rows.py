"""Tests of the lesson rows against a real relational database (SDK-2023): the
selection of lesson rows by their metadata and by the file of a stamp, and the
row-locked metadata write behind the use count and the gate's verdict."""

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import event, insert, select

from cognee.infrastructure.databases import relational as relational_module
from cognee.infrastructure.databases.relational.sqlalchemy.SqlAlchemyAdapter import (
    SQLAlchemyAdapter,
)
from cognee.modules.data.models import Data
from cognee.modules.session_distillation import lessons
from cognee.modules.session_distillation.lessons import (
    increase_use_counts,
    lesson_rows,
    read_lessons,
    update_lesson_metadata,
)

DATASET = uuid4()
OTHER_DATASET = uuid4()


@pytest_asyncio.fixture
async def engine(monkeypatch, tmp_path):
    engine = SQLAlchemyAdapter(f"sqlite+aiosqlite:///{tmp_path / 'relational.db'}")
    await engine.create_database()
    monkeypatch.setattr(relational_module, "get_relational_engine", lambda: engine)
    return engine


async def _insert(
    engine, dataset_id=DATASET, system_metadata=None, external_metadata=None, node_set=None
):
    row_id = uuid4()
    async with engine.get_async_session() as session:
        await session.execute(
            insert(Data).values(
                id=row_id,
                name="lesson",
                dataset_id=dataset_id,
                owner_id=uuid4(),
                system_metadata=system_metadata,
                external_metadata=external_metadata,
                node_set=node_set,
            )
        )
        await session.commit()
    return row_id


async def _row(engine, row_id):
    async with engine.get_async_session() as session:
        return (await session.execute(select(Data).where(Data.id == row_id))).scalar_one()


@pytest.mark.asyncio
async def test_lesson_rows_are_the_datasets_rows_cognee_stored_as_lessons(engine):
    lesson = await _insert(engine, system_metadata={"lesson_type": "pitfall"})
    await _insert(engine, system_metadata={"summary_type": "session_summary"})
    await _insert(engine, system_metadata=None)
    # A user can write external_metadata, so it never makes a row a lesson.
    await _insert(engine, external_metadata={"lesson_type": "pitfall"})
    await _insert(engine, OTHER_DATASET, system_metadata={"lesson_type": "pitfall"})

    assert [row.id for row in await lesson_rows(DATASET)] == [lesson]


def _stamped(*stamps):
    return {"lesson_type": "pitfall", "stamps": list(stamps)}


@pytest.mark.asyncio
async def test_the_database_selects_the_lessons_stamped_on_a_file(engine):
    on_function = await _insert(
        engine,
        system_metadata=_stamped(
            {"kind": "file", "file": "README.md"},
            {"kind": "symbol", "id": "1", "name": "send_batch", "file": "src/queue.py"},
        ),
    )
    on_file = await _insert(
        engine, system_metadata=_stamped({"kind": "file", "file": "src/queue.py"})
    )
    await _insert(engine, system_metadata=_stamped({"kind": "file", "file": "src/worker.py"}))
    # The whole path is compared, not its end, and a name is not a file.
    await _insert(engine, system_metadata=_stamped({"kind": "file", "file": "queue.py"}))
    await _insert(engine, system_metadata=_stamped({"kind": "symbol", "name": "src/queue.py"}))
    await _insert(engine, system_metadata=_stamped())
    await _insert(engine, system_metadata={"lesson_type": "pitfall"})
    await _insert(engine, system_metadata=None)
    # Only cognee's own metadata makes a row a lesson with stamps.
    await _insert(engine, system_metadata={"stamps": [{"kind": "file", "file": "src/queue.py"}]})
    await _insert(engine, external_metadata=_stamped({"kind": "file", "file": "src/queue.py"}))
    await _insert(
        engine, OTHER_DATASET, system_metadata=_stamped({"kind": "file", "file": "src/queue.py"})
    )

    assert {row.id for row in await lesson_rows(DATASET, "src/queue.py")} == {on_function, on_file}
    assert [row.id for row in await lesson_rows(DATASET, "README.md")] == [on_function]
    assert await lesson_rows(DATASET, "src/missing.py") == []
    # A path is a value, never a pattern or a JSON path.
    for odd in ("src/%.py", "$.file", "it's.py", ""):
        assert await lesson_rows(DATASET, odd) == []
    assert len(await lesson_rows(DATASET)) == 7


@pytest.mark.asyncio
async def test_a_file_request_is_one_query_that_loads_only_that_files_lessons(engine, monkeypatch):
    """The plugin asks on the first read of each file in each context, so a file
    request must not cost what the session-start request costs."""
    project = ["repo:shop"]
    dataset = SimpleNamespace(id=DATASET, owner_id=uuid4())
    for number in range(40):
        await _insert(
            engine,
            system_metadata=_stamped({"kind": "file", "file": f"src/file_{number}.py"}),
            node_set=["session_learnings", *project],
        )
    for number in range(5):
        await _insert(
            engine,
            system_metadata={
                "summary_type": "session_summary",
                "session_id": f"s-{number}",
                "updated_at": "2026-12-01T10:00:00+00:00",
                "project_node_sets": project,
                "opened_items": [{"id": str(number), "text": "Do it", "git_branch": "main"}],
                "closed_items": [],
            },
        )

    async def fake_statement(row):
        return "Use A."

    monkeypatch.setattr(lessons, "read_statement", fake_statement)
    statements = []
    loaded = []

    def count_statement(connection, cursor, statement, *rest):
        if statement.lstrip().upper().startswith("SELECT"):
            statements.append(statement)

    def count_row(instance, context):
        loaded.append(instance.id)

    event.listen(engine.engine.sync_engine, "before_cursor_execute", count_statement)
    event.listen(Data, "load", count_row)
    try:
        for_file = await read_lessons(dataset, project, file="src/file_7.py")
        file_work = (len(statements), len(loaded))
        statements.clear()
        loaded.clear()
        for_start = await read_lessons(dataset, project)
        start_work = (len(statements), len(loaded))
    finally:
        event.remove(engine.engine.sync_engine, "before_cursor_execute", count_statement)
        event.remove(Data, "load", count_row)

    assert len(for_file["lessons"]) == 1 and for_file["total_lessons"] == 1
    assert file_work == (1, 1)
    # The answer without a file reads every lesson and summary, and names the files.
    assert start_work == (2, 45)
    assert len(for_start["stamped_files"]) == 40 and len(for_start["todo_items"]) == 5


@pytest.mark.asyncio
async def test_a_metadata_write_reaches_both_copies_and_keeps_the_other_keys(engine):
    lesson = await _insert(
        engine,
        system_metadata={"lesson_type": "pitfall", "session_id": "s-1"},
        external_metadata={"lesson_type": "pitfall", "note": "kept"},
    )
    document = await _insert(engine, system_metadata={"source": "upload"})
    elsewhere = await _insert(engine, OTHER_DATASET, system_metadata={"lesson_type": "pitfall"})

    updated = await update_lesson_metadata(
        DATASET,
        {
            lesson: {"gate_status": "failed", "gate_reason": "starts_with_label"},
            document: {"gate_status": "failed"},
            elsewhere: {"gate_status": "failed"},
        },
    )

    assert updated == [lesson]
    row = await _row(engine, lesson)
    assert row.system_metadata == {
        "lesson_type": "pitfall",
        "session_id": "s-1",
        "gate_status": "failed",
        "gate_reason": "starts_with_label",
    }
    assert row.external_metadata["note"] == "kept"
    assert row.external_metadata["gate_status"] == "failed"
    assert "gate_status" not in (await _row(engine, document)).system_metadata
    assert "gate_status" not in (await _row(engine, elsewhere)).system_metadata


@pytest.mark.asyncio
async def test_increases_at_the_same_moment_are_all_counted(engine):
    lesson = await _insert(engine, system_metadata={"lesson_type": "pitfall"})

    answers = await asyncio.gather(*(increase_use_counts(DATASET, [lesson]) for _ in range(10)))

    assert all(answer == {"increased": [str(lesson)], "unknown": []} for answer in answers)
    row = await _row(engine, lesson)
    assert row.system_metadata["use_count"] == 10 and row.external_metadata["use_count"] == 10


@pytest.mark.asyncio
async def test_the_markdown_hashes_of_a_repositorys_newest_completed_run_are_read_back(engine):
    from datetime import datetime, timedelta, timezone

    from cognee.modules.pipelines.models import PipelineRun
    from cognee.modules.session_distillation.first_lessons import (
        FIRST_LESSONS_OPERATION,
        last_markdown_hashes,
    )

    start = datetime(2026, 12, 1, tzinfo=timezone.utc)

    async def record(day, repo, record, outcome="succeeded", dataset_id=DATASET):
        async with engine.get_async_session() as session:
            await session.execute(
                insert(PipelineRun).values(
                    id=uuid4(),
                    dataset_id=dataset_id,
                    operation_name=FIRST_LESSONS_OPERATION,
                    outcome=outcome,
                    ended_at=start + timedelta(days=day),
                    run_info={FIRST_LESSONS_OPERATION: {"repo": repo, "project": [], **record}},
                )
            )
            await session.commit()

    assert await last_markdown_hashes(DATASET, "shop") is None
    await record(1, "shop", {"markdown_hashes": {"README.md": "old"}})
    await record(2, "shop", {"markdown_hashes": {"README.md": "new"}})
    await record(3, "shop", {"markdown_hashes": {"README.md": "failed"}}, outcome="failed")
    # A run that wrote nothing read no file, so the record before it still counts.
    await record(4, "shop", {"skipped": "no_llm_configured"})
    # Two repositories of one project (here: of no project) keep their own record.
    await record(5, "docs", {"markdown_hashes": {}})
    await record(
        6, "shop", {"markdown_hashes": {"README.md": "elsewhere"}}, dataset_id=OTHER_DATASET
    )

    assert await last_markdown_hashes(DATASET, "shop") == {"README.md": "new"}
    # A run that read no Markdown file is a record too.
    assert await last_markdown_hashes(DATASET, "docs") == {}
    assert await last_markdown_hashes(DATASET, "other") is None
