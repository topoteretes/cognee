"""The selection of the lessons stamped on a file, on PostgreSQL.

The unit suite runs it on SQLite (``unit/modules/session_distillation/test_lesson_rows.py``);
PostgreSQL looks into the stamps with another function. Runs against an explicitly
opted-in disposable PostgreSQL, in a schema of its own.
"""

import os
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import ForeignKeyConstraint, MetaData, insert, text
from sqlalchemy.engine import make_url

from cognee.infrastructure.databases import relational as relational_module
from cognee.infrastructure.databases.relational.sqlalchemy.SqlAlchemyAdapter import (
    SQLAlchemyAdapter,
)
from cognee.modules.data.models import Data
from cognee.modules.session_distillation.lessons import lesson_rows

DATASET = uuid4()
OTHER_DATASET = uuid4()


@pytest_asyncio.fixture
async def engine(monkeypatch):
    configured = os.getenv("COGNEE_PG_TEST_URL")
    if not configured:
        pytest.skip("set COGNEE_PG_TEST_URL to a disposable Postgres")
    url = make_url(configured).set(drivername="postgresql+asyncpg")
    schema = "lesson_rows_" + uuid4().hex
    engine = SQLAlchemyAdapter(
        url.render_as_string(hide_password=False),
        connect_args={"server_settings": {"search_path": schema}},
    )
    # The selection reads only the data table: no user or dataset tables.
    table = Data.__table__.to_metadata(MetaData())
    table.indexes.clear()
    for constraint in list(table.constraints):
        if isinstance(constraint, ForeignKeyConstraint):
            table.constraints.remove(constraint)
    async with engine.engine.begin() as connection:
        await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        await connection.run_sync(table.create)
    monkeypatch.setattr(relational_module, "get_relational_engine", lambda: engine)
    try:
        yield engine
    finally:
        async with engine.engine.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        await engine.engine.dispose()


async def _insert(engine, dataset_id=DATASET, system_metadata=None, external_metadata=None):
    row_id = uuid4()
    async with engine.get_async_session() as session:
        await session.execute(
            insert(Data).values(
                id=row_id,
                dataset_id=dataset_id,
                owner_id=uuid4(),
                system_metadata=system_metadata,
                external_metadata=external_metadata,
            )
        )
        await session.commit()
    return row_id


def _stamped(*stamps):
    return {"lesson_type": "pitfall", "stamps": list(stamps)}


@pytest.mark.asyncio
async def test_postgresql_selects_the_lessons_stamped_on_a_file(engine):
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
    # A path is a value, never a pattern.
    for odd in ("src/%.py", "it's.py", ""):
        assert await lesson_rows(DATASET, odd) == []
    assert len(await lesson_rows(DATASET)) == 7


@pytest.mark.asyncio
@pytest.mark.parametrize("stamps", [None, {}, "src/queue.py", 3], ids=repr)
async def test_stamps_that_are_not_a_list_match_no_file_on_postgresql(engine, stamps):
    """``json_array_elements`` raises on anything but an array; such a row, a lesson or
    not, has no stamp and does not fail the request for the other lessons."""
    await _insert(engine, system_metadata={"lesson_type": "pitfall", "stamps": stamps})
    await _insert(engine, system_metadata={"stamps": stamps})
    stamped = await _insert(
        engine, system_metadata=_stamped({"kind": "file", "file": "src/queue.py"})
    )

    assert [row.id for row in await lesson_rows(DATASET, "src/queue.py")] == [stamped]
