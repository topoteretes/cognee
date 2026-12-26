"""An existing pgvector collection moves from its full-precision index to the 1-bit one.

Both ways a collection gets there are covered: the ``pgvector_bit_indexes`` migration and
``PGVectorAdapter.run_migrations`` (the runner's version-change sync). Either drops the old
index only once the 1-bit index exists and is valid; a failed build fails the migration and
keeps the old index.

Requires a running Postgres with pgvector (the ``DB_*`` settings). Each test works in a
schema of its own, dropped afterwards.
"""

import os
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter import (
    PGVectorAdapter,
    full_precision_index_name,
    hnsw_index_name,
)
from cognee.infrastructure.engine import DataPoint
from cognee.modules.migrations.migration import MigrationContext
from cognee.modules.migrations.versions import pgvector_bit_indexes

pytestmark = pytest.mark.asyncio

DIMENSIONS = 8
COLLECTION = "Note_text"


def _url() -> str:
    username = os.environ.get("DB_USERNAME", "cognee")
    password = os.environ.get("DB_PASSWORD", "cognee")
    host = os.environ.get("DB_HOST", "localhost")
    port = os.environ.get("DB_PORT", "5432")
    database = os.environ.get("DB_NAME", "cognee_db")
    return f"postgresql+asyncpg://{username}:{password}@{host}:{port}/{database}"


class _Embeddings:
    model = "stub"

    def get_vector_size(self) -> int:
        return DIMENSIONS

    def get_batch_size(self) -> int:
        return 100

    async def embed_text(self, texts: list[str]) -> list[list[float]]:
        return [[float((len(t) + i) % 5) - 2 for i in range(DIMENSIONS)] for t in texts]


class Note(DataPoint):
    text: str
    metadata: dict = {"index_fields": ["text"]}


@pytest_asyncio.fixture
async def earlier_collection():
    """A collection as an earlier release left it: the full-precision index, no 1-bit one."""
    schema = f"bits_{uuid4().hex[:12]}"
    admin = create_async_engine(_url())
    async with admin.begin() as connection:
        await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    adapter = PGVectorAdapter(_url(), None, _Embeddings(), schema=schema)
    await adapter.create_data_points(COLLECTION, [Note(text=f"note {i}") for i in range(20)])
    async with adapter.engine.begin() as connection:
        await connection.execute(text(f'DROP INDEX "{hnsw_index_name(COLLECTION)}"'))
        await connection.execute(
            text(
                f'CREATE INDEX "{full_precision_index_name(COLLECTION)}" ON "{COLLECTION}" '
                "USING hnsw (vector halfvec_cosine_ops)"
            )
        )
    try:
        yield adapter
    finally:
        await adapter.close()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        await admin.dispose()


async def _indexes(adapter) -> dict[str, bool]:
    async with adapter.engine.connect() as connection:
        rows = await connection.execute(
            text(
                "SELECT c.relname, i.indisvalid FROM pg_index i "
                "JOIN pg_class c ON c.oid = i.indexrelid "
                "JOIN pg_class t ON t.oid = i.indrelid "
                "JOIN pg_namespace n ON n.oid = t.relnamespace "
                "WHERE n.nspname = current_schema() AND t.relname = :table AND NOT i.indisprimary"
            ),
            {"table": COLLECTION},
        )
        return dict(rows.all())


async def test_the_migration_swaps_the_full_precision_index_for_the_1_bit_one(earlier_collection):
    assert await _indexes(earlier_collection) == {full_precision_index_name(COLLECTION): True}
    await pgvector_bit_indexes.migrate(MigrationContext(None, earlier_collection))
    assert await _indexes(earlier_collection) == {hnsw_index_name(COLLECTION): True}
    results = await earlier_collection.search(COLLECTION, query_text="note 3", limit=5)
    assert len(results) == 5


async def test_the_version_sync_swaps_the_full_precision_index_too(earlier_collection):
    await earlier_collection.run_migrations()
    assert await _indexes(earlier_collection) == {hnsw_index_name(COLLECTION): True}


async def test_a_failed_build_fails_the_migration_and_keeps_the_old_index(
    earlier_collection, monkeypatch
):
    def build_that_fails(table_name, dimensions):
        return f'CREATE INDEX "{hnsw_index_name(table_name)}" ON "{table_name}" (no_such_column)'

    monkeypatch.setattr(pgvector_bit_indexes, "_bit_index_statement", build_that_fails)
    with pytest.raises(Exception, match="no_such_column"):
        await pgvector_bit_indexes.migrate(MigrationContext(None, earlier_collection))
    assert await _indexes(earlier_collection) == {full_precision_index_name(COLLECTION): True}


async def test_the_index_names_are_the_migrations():
    for table in (COLLECTION, "A" * 70 + "_text"):
        assert pgvector_bit_indexes._full_index_name(table) == full_precision_index_name(table)
        assert pgvector_bit_indexes._bit_index_name(table) == hnsw_index_name(table)
