"""Exercise the async dataset reader and count ORM materialization, not just SQL ids."""

import importlib
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import ForeignKeyConstraint, MetaData, event, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from cognee.modules.data.models import Data
from cognee.modules.pipelines.models.DataItemStatus import is_data_item_completed

reader = importlib.import_module("cognee.modules.data.methods.get_dataset_data")


@pytest.mark.asyncio
@pytest.mark.parametrize("database", ["sqlite", "postgres-json", "postgres-jsonb"])
@pytest.mark.parametrize("count", [6000, 12000])
async def test_only_changed_failed_and_interrupted_rows_are_materialized(
    monkeypatch, database, count
):
    url = "sqlite+aiosqlite://"
    if database.startswith("postgres"):
        configured = os.getenv("COGNEE_PG_TEST_URL")
        if not configured:
            pytest.skip("COGNEE_PG_TEST_URL must name a disposable PostgreSQL server")
        url = make_url(configured).set(drivername="postgresql+asyncpg")
    engine = create_async_engine(url)
    dataset, other = uuid4(), uuid4()
    complete = "DATA_ITEM_PROCESSING_COMPLETED"
    slots = [None, "failed", {}, {"status": "failed"}, complete, {"status": complete}]
    table = Data.__table__.to_metadata(MetaData())
    table.indexes.clear()  # PostgreSQL-only index DDL is not part of this reader test.
    # This reader needs only the data table; do not create unrelated user/dataset tables.
    for constraint in list(table.constraints):
        if isinstance(constraint, ForeignKeyConstraint):
            table.constraints.remove(constraint)
    if database == "postgres-jsonb":
        table.c.pipeline_status.type = JSONB()
    loaded = []

    def on_load(item, _context):
        loaded.append(item.id)

    event.listen(Data, "load", on_load)
    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()
            try:
                if database.startswith("postgres"):
                    schema = "pending_" + uuid4().hex
                    await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
                    await connection.execute(text(f'SET LOCAL search_path TO "{schema}"'))
                await connection.run_sync(table.create)
                rows = [
                    {
                        "id": uuid4(),
                        "dataset_id": dataset,
                        "pipeline_status": {"cognify_pipeline": {str(dataset): complete}},
                    }
                    for _ in range(count)
                ]
                expected = set()
                for slot in slots:
                    data_id = uuid4()
                    if not is_data_item_completed(slot):
                        expected.add(data_id)
                    rows.append(
                        {
                            "id": data_id,
                            "dataset_id": dataset,
                            "pipeline_status": {"cognify_pipeline": {str(dataset): slot}},
                        }
                    )
                for status in (None, {"cognify_pipeline": {str(other): complete}}):
                    data_id = uuid4()
                    expected.add(data_id)
                    rows.append({"id": data_id, "dataset_id": dataset, "pipeline_status": status})
                rows.append({"id": uuid4(), "dataset_id": other, "pipeline_status": {}})
                await connection.execute(table.insert(), rows)
                monkeypatch.setattr(
                    reader,
                    "get_relational_engine",
                    lambda: SimpleNamespace(
                        get_async_session=async_sessionmaker(connection, expire_on_commit=False)
                    ),
                )
                result = await reader.get_dataset_data(dataset, pending_pipeline="cognify_pipeline")
                assert {item.id for item in result} == expected
                assert set(loaded) == expected
                assert len(loaded) == len(expected)
                # Non-incremental callers still receive the complete dataset.
                all_rows = await reader.get_dataset_data(dataset, pending_pipeline=None)
                assert len(all_rows) == count + len(slots) + 2
            finally:
                # PostgreSQL schema creation is transactional: leave no test tables behind.
                await transaction.rollback()
    finally:
        event.remove(Data, "load", on_load)
        await engine.dispose()
