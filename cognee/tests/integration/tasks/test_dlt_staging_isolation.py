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
    alice, mallory = uuid.uuid4(), uuid.uuid4()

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
        assert await add_customers("alice", alice, "1,Alice secret") == [
            ("customers", "Alice secret")
        ]
        assert await add_customers("mallory", mallory, "2,Mallory") == [("customers", "Mallory")]

        await drop_dlt_dataset(alice)

        assert not await _staging_exists(kind, system_root, alice)
        assert await _staging_exists(kind, system_root, mallory)
        # Mallory's staged rows are still there: an append adds to them.
        assert await add_customers("mallory", mallory, "3,Mallory again") == [
            ("customers", "Mallory"),
            ("customers", "Mallory again"),
        ]
    finally:
        await drop_dlt_dataset(alice)
        await drop_dlt_dataset(mallory)


@pytest.mark.asyncio
async def test_the_upgrade_drops_name_keyed_postgres_staging_only(backend, tmp_path):  # noqa: F811
    """A name-keyed staging database holds a schema of its own name; a database that only
    shares the prefix is not cognee's, and id-keyed staging is the current layout."""
    import asyncpg

    from cognee.tasks.ingestion.ingest_dlt_source import drop_name_keyed_dlt_staging
    from cognee.tests.integration.tasks.connectors.test_dlt_forget_residue import _pg_admin

    if backend[0] != "postgres":
        pytest.skip("the schema check is how Postgres staging is told from other databases")
    suffix = uuid.uuid4().hex[:8]
    legacy, foreign = f"dlt_database_legacy_{suffix}", f"dlt_database_foreign_{suffix}"
    dataset_id = uuid.uuid4()
    (tmp_path / "customers.csv").write_text("id,name\n1,Kept\n")

    async def exists(name: str) -> bool:
        conn = await asyncpg.connect(database="postgres", **PG)
        try:
            return bool(await conn.fetchval("select 1 from pg_database where datname = $1", name))
        finally:
            await conn.close()

    try:
        for name, schema in ((legacy, f"legacy_{suffix}"), (foreign, "analytics")):
            await _pg_admin(f'create database "{name}"')
            conn = await asyncpg.connect(database=name, **PG)
            try:
                await conn.execute(f'create schema "{schema}"')
            finally:
                await conn.close()
        await ingest_dlt_source(
            create_dlt_source_from_csv(str(tmp_path / "customers.csv"), source_name="customers"),
            "main_dataset",
            dataset_id,
            primary_key="id",
        )

        deleted = await drop_name_keyed_dlt_staging()

        assert legacy in deleted and foreign not in deleted
        assert not await exists(legacy)
        assert await exists(foreign)
        assert await exists(dlt_staging_db_name(dataset_id))
    finally:
        for name in (legacy, foreign):
            await _pg_admin(f'drop database if exists "{name}" with (force)')
        await drop_dlt_dataset(dataset_id)


FORGOTTEN_DATASET = "forgotten_dlt_dataset"


def _pages(rows: list[dict]):
    """A document source of ``rows``; with no rows it is a sync that found no change."""
    import dlt

    from cognee.tasks.ingestion.dlt_utils import DOCUMENT_SOURCE_ATTR, PIPELINE_SCOPE_ATTR

    @dlt.resource(name="pages", primary_key="id", write_disposition="merge")
    def pages():
        yield from rows

    resource = pages()
    setattr(resource, DOCUMENT_SOURCE_ATTR, "notion")
    setattr(resource, PIPELINE_SCOPE_ATTR, "pages")
    return resource


async def _sync_pages(rows: list[dict]) -> None:
    import cognee

    await cognee.add(
        _pages(rows),
        dataset_name=FORGOTTEN_DATASET,
        primary_key="id",
        write_disposition="merge",
        max_rows_per_table=0,
    )


async def _dataset() -> "Dataset | None":  # noqa: F821
    from cognee.modules.data.methods import get_datasets_by_name
    from cognee.modules.users.methods import get_default_user

    datasets = await get_datasets_by_name(FORGOTTEN_DATASET, (await get_default_user()).id)
    return datasets[0] if datasets else None


def _pipeline_dirs(dlt_data_dir) -> list[str]:
    return sorted(path.name for path in (dlt_data_dir / "pipelines").glob("ingest_dlt_*"))


@pytest.mark.asyncio
@pytest.mark.parametrize("everything", [False, True])
async def test_forgetting_a_dataset_leaves_no_dlt_staging_to_read_back(
    backend,  # noqa: F811
    tmp_path,
    monkeypatch,
    everything,
):
    """``forget`` removed the documents, graph and vectors but left the staged rows, the
    sync cursors and the pipeline directories. A dataset created again under the same name
    gets the same id, so a sync that found no change read the deleted rows back."""
    import cognee
    from cognee.modules.data.methods import get_dataset_data

    kind, system_root, _ = backend
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path / "dlt"))
    await _sync_pages([{"id": "1", "title": "Plan", "content": "Deleted on request."}])
    dataset = await _dataset()
    assert len(await get_dataset_data(dataset.id)) == 1
    assert await _staging_exists(kind, system_root, dataset.id)
    assert _pipeline_dirs(tmp_path / "dlt")

    if everything:
        await cognee.forget(everything=True)
    else:
        await cognee.forget(dataset=FORGOTTEN_DATASET)

    assert not await _staging_exists(kind, system_root, dataset.id)
    assert _pipeline_dirs(tmp_path / "dlt") == []

    await _sync_pages([])  # the next sync finds no change at the source

    again = await _dataset()
    assert again is None or await get_dataset_data(again.id) == []
    if again is not None:
        await cognee.forget(dataset=FORGOTTEN_DATASET)


@pytest.mark.asyncio
async def test_forgetting_a_dataset_without_dlt_sources_deletes_no_staging(
    backend,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    """Another dataset's staging and pipeline directory stay when a plain-text dataset goes."""
    import cognee

    kind, system_root, _ = backend
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path / "dlt"))
    await _sync_pages([{"id": "1", "title": "Plan", "content": "Kept."}])
    dataset = await _dataset()
    pipelines = _pipeline_dirs(tmp_path / "dlt")
    await cognee.add("A note that no dlt source staged.", dataset_name="plain_notes")

    await cognee.forget(dataset="plain_notes")

    assert await _staging_exists(kind, system_root, dataset.id)
    assert _pipeline_dirs(tmp_path / "dlt") == pipelines
    await cognee.forget(dataset=FORGOTTEN_DATASET)
