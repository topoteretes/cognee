"""Tests of the lesson rows against a real relational database (SDK-2023): the
selection of lesson rows by their metadata, and the row-locked metadata write behind
the use count and the gate's verdict."""

import asyncio
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import insert, select

from cognee.infrastructure.databases import relational as relational_module
from cognee.infrastructure.databases.relational.sqlalchemy.SqlAlchemyAdapter import (
    SQLAlchemyAdapter,
)
from cognee.modules.data.models import Data
from cognee.modules.session_distillation.lessons import (
    increase_use_counts,
    lesson_rows,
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


async def _insert(engine, dataset_id=DATASET, system_metadata=None, external_metadata=None):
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
