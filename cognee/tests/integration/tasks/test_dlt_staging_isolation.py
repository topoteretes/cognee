"""dlt staging is one database per dataset id, on SQLite and on a real Postgres.

Two datasets that share a name (two owners' ``main_dataset``) stage a same-named CSV. The
Postgres half is skipped when none answers on localhost:5432 with cognee/cognee.
"""

import uuid

import pytest

from cognee.tasks.ingestion.create_dlt_source import create_dlt_source_from_csv
from cognee.tasks.ingestion.ingest_dlt_source import (
    dlt_staging_db_name,
    drop_dlt_dataset,
    ingest_dlt_source,
)
from cognee.tests.integration.tasks.connectors.test_dlt_forget_residue import (
    PG,
    backend,
)


async def _staging_exists(kind: str, system_root, dataset_id: uuid.UUID) -> bool:
    name = dlt_staging_db_name(dataset_id)
    if kind == "sqlite":
        return any(system_root.rglob(f"{name}*"))
    import asyncpg

    conn = await asyncpg.connect(database="postgres", **PG)
    try:
        return bool(await conn.fetchval("select 1 from pg_database where datname = $1", name))
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_same_named_datasets_stage_apart_and_drop_apart(backend, tmp_path):  # noqa: F811
    kind, system_root, _ = backend
    alice, bob = uuid.uuid4(), uuid.uuid4()

    async def add_customers(owner: str, dataset_id: uuid.UUID, row: str):
        folder = tmp_path / owner
        folder.mkdir(exist_ok=True)
        (folder / "customers.csv").write_text(f"id,name\n{row}\n")
        rows = await ingest_dlt_source(
            create_dlt_source_from_csv(str(folder / "customers.csv"), source_name="customers"),
            "main_dataset",
            dataset_id,
            primary_key="id",
            write_disposition="append",
        )
        return [(row.table_name.split(".")[-1], row.row_data["name"]) for row in rows]

    try:
        assert await add_customers("alice", alice, "1,Alice") == [("customers", "Alice")]
        assert await add_customers("bob", bob, "2,Bob") == [("customers", "Bob")]

        await drop_dlt_dataset(alice)

        assert not await _staging_exists(kind, system_root, alice)
        assert await _staging_exists(kind, system_root, bob)
        # Bob's staged rows are still there: an append adds to them.
        assert await add_customers("bob", bob, "3,Bob again") == [
            ("customers", "Bob"),
            ("customers", "Bob again"),
        ]
    finally:
        await drop_dlt_dataset(alice)
        await drop_dlt_dataset(bob)


@pytest.mark.asyncio
async def test_the_migration_drops_the_name_keyed_postgres_staging_of_its_dataset(
    backend,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    """The database named after the dataset is dropped; the one named after another
    dataset and the id-keyed one stay."""
    import importlib
    from unittest.mock import AsyncMock

    import asyncpg

    from cognee.modules.migrations.migration import MigrationContext
    from cognee.tests.integration.tasks.connectors.test_dlt_forget_residue import _pg_admin

    migration = importlib.import_module(
        "cognee.modules.migrations.versions.drop_name_keyed_dlt_staging"
    )
    if backend[0] != "postgres":
        pytest.skip("SQLite staging is covered by the unit tests of the migration")
    suffix = uuid.uuid4().hex[:8]
    legacy, other = f"dlt_database_legacy_{suffix}", f"dlt_database_other_{suffix}"
    dataset_id = uuid.uuid4()
    (tmp_path / "customers.csv").write_text("id,name\n1,Kept\n")
    monkeypatch.setattr(migration, "_dataset_names", AsyncMock(return_value=[f"legacy_{suffix}"]))

    async def exists(name: str) -> bool:
        conn = await asyncpg.connect(database="postgres", **PG)
        try:
            return bool(await conn.fetchval("select 1 from pg_database where datname = $1", name))
        finally:
            await conn.close()

    try:
        for name in (legacy, other):
            await _pg_admin(f'create database "{name}"')
        await ingest_dlt_source(
            create_dlt_source_from_csv(str(tmp_path / "customers.csv"), source_name="customers"),
            f"legacy_{suffix}",
            dataset_id,
            primary_key="id",
        )

        await migration.migrate(
            MigrationContext(graph_engine=None, vector_engine=None, dataset_id=dataset_id)
        )

        assert not await exists(legacy)
        assert await exists(other)
        assert await exists(dlt_staging_db_name(dataset_id))
    finally:
        for name in (legacy, other):
            await _pg_admin(f'drop database if exists "{name}" with (force)')
        await drop_dlt_dataset(dataset_id)
