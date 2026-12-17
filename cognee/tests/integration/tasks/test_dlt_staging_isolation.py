"""dlt staging is one database per dataset id, on SQLite and on a real Postgres.

Two datasets that share a name (two owners' ``main_dataset``) stage a same-named CSV. The
Postgres half is skipped when none answers on localhost:5432 with cognee/cognee.
"""

import asyncio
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
async def test_same_named_datasets_stage_apart_and_drop_apart(
    backend,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    from unittest.mock import AsyncMock

    kind, system_root, _ = backend
    # Staged for dataset ids no dataset row exists for.
    monkeypatch.setattr("cognee.tasks.ingestion.ingest_dlt_source._require_dataset", AsyncMock())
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
async def test_the_migration_drops_the_name_keyed_postgres_staging_of_a_dataset_staged_by_id(
    backend,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    """A dataset that has staged under its id since keeps that staging: the database named
    after the dataset is dropped; the one named after another dataset and the id-keyed
    one stay."""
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
    monkeypatch.setattr(
        migration, "_datasets", AsyncMock(return_value=[(dataset_id, f"legacy_{suffix}")])
    )
    monkeypatch.setattr(
        migration,
        "_staging_claims",
        AsyncMock(return_value={dataset_id: migration._StagingClaim()}),
    )
    # Staged for dataset ids no dataset row exists for.
    monkeypatch.setattr("cognee.tasks.ingestion.ingest_dlt_source._require_dataset", AsyncMock())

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


@pytest.mark.asyncio
async def test_the_migration_hands_the_name_keyed_postgres_staging_over_to_its_dataset(
    backend,  # noqa: F811
):
    """A connector that imports its documents in parts was two parts in under the dataset's
    name. The database is renamed to the dataset's id with its rows, and the connector's
    next sync, under the pipeline's id-keyed name, loads the third part."""
    import hashlib
    import importlib
    import json

    import asyncpg
    import dlt

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Data, Dataset
    from cognee.modules.migrations.migration import MigrationContext
    from cognee.tasks.ingestion.dlt_utils import pipeline_name_for_scope
    from cognee.tests.integration.tasks.connectors.test_dlt_forget_residue import _pg_admin

    migration = importlib.import_module(
        "cognee.modules.migrations.versions.drop_name_keyed_dlt_staging"
    )
    if backend[0] != "postgres":
        pytest.skip("SQLite staging is covered by the unit tests of the migration")
    dataset_name, dataset_id = f"legacy_{uuid.uuid4().hex[:8]}", uuid.uuid4()
    name_keyed, id_keyed = f"dlt_database_{dataset_name}", dlt_staging_db_name(dataset_id)
    plain_id = uuid.uuid4()
    engine = get_relational_engine()
    await engine.create_database()
    async with engine.get_async_session() as session:
        for owner in (dataset_id, plain_id):
            session.add(Dataset(id=owner, name=dataset_name, owner_id=uuid.uuid4()))
        session.add(Data(dataset_id=plain_id))
        for number in range(4):
            session.add(
                Data(
                    dataset_id=dataset_id,
                    system_metadata={
                        "source": "notion",
                        "table_name": f"{dataset_name}.pages",
                        "external_id": str(number) if number else None,
                    },
                )
            )
        await session.commit()
    emitted: list[tuple[int, int]] = []

    def connector():
        @dlt.resource(name="pages", write_disposition="merge", primary_key="id")
        def pages():
            state = dlt.current.resource_state()
            start = state.get("next", 0)
            end = min(start + 2, 6)
            emitted.append((start, end))
            yield [{"id": number, "title": f"Page {number}"} for number in range(start, end)]
            state["next"] = end

        return pages()

    def sync(pipeline_name: str, db_name: str) -> None:
        destination = dlt.destinations.sqlalchemy(
            credentials={
                "host": PG["host"],
                "port": PG["port"],
                "username": PG["user"],
                "password": PG["password"],
                "database": db_name,
                "drivername": "postgresql",
            },
            destination_name=db_name,
        )
        dlt.pipeline(
            pipeline_name=pipeline_name, destination=destination, dataset_name=dataset_name
        ).run(connector())

    async def staged(db_name: str) -> list[int] | None:
        """The staged page ids of a database; None when the database does not exist."""
        try:
            conn = await asyncpg.connect(database=db_name, **PG)
        except asyncpg.InvalidCatalogNameError:
            return None
        try:
            rows = await conn.fetch(f'select id from "{dataset_name}".pages order by id')
            return [row["id"] for row in rows]
        finally:
            await conn.close()

    # The name those releases gave the pipeline of the scope "pages" in this dataset.
    digest = hashlib.sha256(json.dumps([dataset_name, "pages"]).encode()).hexdigest()[:32]
    try:
        await _pg_admin(f'create database "{name_keyed}"')
        for _ in range(2):
            await asyncio.to_thread(sync, f"ingest_dlt_{digest}", name_keyed)
        assert await staged(name_keyed) == [0, 1, 2, 3]

        # The plain-text user's migration must leave the other user's cursor intact.
        await migration.migrate(
            MigrationContext(graph_engine=None, vector_engine=None, dataset_id=plain_id)
        )
        assert await staged(name_keyed) == [0, 1, 2, 3]
        await migration.migrate(
            MigrationContext(graph_engine=None, vector_engine=None, dataset_id=dataset_id)
        )

        assert await staged(name_keyed) is None
        assert await staged(id_keyed) == [0, 1, 2, 3]
        await asyncio.to_thread(sync, pipeline_name_for_scope("pages", dataset_id), id_keyed)
        assert emitted == [(0, 2), (2, 4), (4, 6)]
        assert await staged(id_keyed) == [0, 1, 2, 3, 4, 5]
    finally:
        for name in (name_keyed, id_keyed):
            await _pg_admin(f'drop database if exists "{name}" with (force)')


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


async def _sync_pages(rows: list[dict], name: str = FORGOTTEN_DATASET) -> None:
    import cognee

    await cognee.add(
        _pages(rows),
        dataset_name=name,
        primary_key="id",
        write_disposition="merge",
        max_rows_per_table=0,
    )


async def _dataset(name: str = FORGOTTEN_DATASET) -> "Dataset | None":  # noqa: F821
    from cognee.modules.data.methods import get_datasets_by_name
    from cognee.modules.users.methods import get_default_user

    datasets = await get_datasets_by_name(name, (await get_default_user()).id)
    return datasets[0] if datasets else None


def _pipeline_dirs(dlt_data_dir) -> list[str]:
    return sorted(path.name for path in (dlt_data_dir / "pipelines").glob("ingest_dlt_*"))


@pytest.mark.asyncio
async def test_migration_after_forgetting_one_document(
    backend,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    """forget(data_id=...) leaves a staged row from the surviving document's load."""
    import importlib
    from unittest.mock import AsyncMock

    import cognee
    from cognee.modules.data.methods import get_dataset_data
    from cognee.modules.migrations.migration import MigrationContext

    migration = importlib.import_module(
        "cognee.modules.migrations.versions.drop_name_keyed_dlt_staging"
    )
    kind, system_root, _ = backend
    name = f"legacy_{uuid.uuid4().hex[:8]}"
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path / "dlt"))
    # Stage through Cognee with the old names and without the later load ledger.
    with monkeypatch.context() as old:
        ingestion = importlib.import_module("cognee.tasks.ingestion.ingest_dlt_source")
        resolve = importlib.import_module("cognee.tasks.ingestion.resolve_dlt_sources")
        old.setattr(ingestion, "dlt_staging_db_name", lambda dataset_id: f"dlt_database_{name}")
        old.setattr(
            ingestion,
            "pipeline_name_for_source",
            lambda source, dataset_id: migration._frozen_pipeline_name(name, "pages"),
        )
        old.setattr(resolve, "record_committed_document_loads", AsyncMock())
        await _sync_pages(
            [
                {"id": "1", "title": "Plan", "content": "First document."},
                {"id": "2", "title": "Notes", "content": "Second document."},
            ],
            name,
        )
    dataset = await _dataset(name)
    first, second = await get_dataset_data(dataset.id)
    await cognee.forget(data_id=first.id, dataset_id=dataset.id)
    assert [item.id for item in await get_dataset_data(dataset.id)] == [second.id]
    assert not await _staging_exists(kind, system_root, dataset.id)

    await migration.migrate(
        MigrationContext(graph_engine=None, vector_engine=None, dataset_id=dataset.id)
    )
    assert await _staging_exists(kind, system_root, dataset.id)
    assert [item.id for item in await get_dataset_data(dataset.id)] == [second.id]
    await cognee.forget(dataset_id=dataset.id)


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


async def _a_running_load(dataset_id: uuid.UUID):
    """What a dlt run on the dataset holds for its whole walk."""
    from cognee.tasks.ingestion.ingest_dlt_source import _staging

    return _staging("ingest_dlt_other_source", dlt_staging_db_name(dataset_id))


async def _queued_behind_the_load(dataset_id: uuid.UUID) -> None:
    """Return once a delete waits for the staging the running load holds."""
    from cognee.tasks.ingestion.ingest_dlt_source import _staging_lock

    staging = _staging_lock(f"dataset:{dlt_staging_db_name(dataset_id)}")
    for _ in range(1200):
        if staging._waiters:
            return
        await asyncio.sleep(0.05)
    pytest.fail("the delete never queued behind the load")


@pytest.mark.asyncio
async def test_a_delete_during_a_dlt_load_waits_with_nothing_removed(
    backend,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    """The staging drop comes last in a delete and waits for a dlt load running on the
    dataset. Waited for there, the search history, the graph and the vectors were already
    gone: a delete given up on meanwhile left a dataset with its rows and no memory. The
    delete waits first, and removes everything once the load is over."""
    import importlib

    import cognee
    import cognee.modules.search.operations as search_operations
    from cognee.modules.data.methods import get_dataset_data

    kind, system_root, _ = backend
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path / "dlt"))
    await _sync_pages([{"id": "1", "title": "Plan", "content": "Still wanted."}])
    dataset = await _dataset()
    # The module: the package re-exports its ``datasets`` class under the module's name.
    datasets_api = importlib.import_module("cognee.api.v1.datasets.datasets")
    removed = []
    for module, step in (
        (search_operations, "delete_dataset_search_history"),
        (datasets_api, "delete_dataset_nodes_and_edges"),
    ):
        real = getattr(module, step)

        async def recorded(*args, _real=real, _step=step, **kwargs):
            removed.append(_step)
            return await _real(*args, **kwargs)

        monkeypatch.setattr(module, step, recorded)

    async with await _a_running_load(dataset.id):
        given_up = asyncio.create_task(cognee.forget(dataset=FORGOTTEN_DATASET))
        await _queued_behind_the_load(dataset.id)
        given_up.cancel()
        with pytest.raises(asyncio.CancelledError):
            await given_up

        assert removed == [], "the delete given up on had already removed part of the dataset"
        assert len(await get_dataset_data(dataset.id)) == 1
        assert await _staging_exists(kind, system_root, dataset.id)

        waiting = asyncio.create_task(cognee.forget(dataset=FORGOTTEN_DATASET))
        await _queued_behind_the_load(dataset.id)
        assert removed == []

    await asyncio.wait_for(waiting, timeout=120)  # the load is over: the delete goes through

    assert removed == ["delete_dataset_search_history", "delete_dataset_nodes_and_edges"]
    assert await _dataset() is None
    assert not await _staging_exists(kind, system_root, dataset.id)


@pytest.mark.asyncio
async def test_deleting_the_last_item_during_a_dlt_load_waits_with_the_item_in_place(
    backend,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    """``delete_dataset_if_empty`` deletes the dataset with its last item, staging included:
    the load is waited for before the item is removed, not after."""
    import cognee
    from cognee.modules.data.methods import get_dataset_data

    kind, system_root, _ = backend
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path / "dlt"))
    await _sync_pages([{"id": "1", "title": "Plan", "content": "The only page."}])
    dataset = await _dataset()
    (page,) = await get_dataset_data(dataset.id)

    async with await _a_running_load(dataset.id):
        deleting = asyncio.create_task(
            cognee.datasets.delete_data(dataset.id, page.id, delete_dataset_if_empty=True)
        )
        await _queued_behind_the_load(dataset.id)

        assert [item.id for item in await get_dataset_data(dataset.id)] == [page.id]

    receipt = await asyncio.wait_for(deleting, timeout=120)

    assert receipt["dataset_deleted"] is True
    assert not await _staging_exists(kind, system_root, dataset.id)


@pytest.mark.asyncio
async def test_deleting_an_item_that_leaves_the_dataset_waits_for_no_dlt_load(
    backend,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    """Only a delete that removes the dataset drops its staging. One that leaves other
    items goes through while a load runs, with ``delete_dataset_if_empty`` set too."""
    import cognee
    from cognee.modules.data.methods import get_dataset_data

    kind, system_root, _ = backend
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path / "dlt"))
    await _sync_pages(
        [
            {"id": "1", "title": "Plan", "content": "Deleted."},
            {"id": "2", "title": "Notes", "content": "Kept."},
        ]
    )
    dataset = await _dataset()
    first, second = await get_dataset_data(dataset.id)

    async with await _a_running_load(dataset.id):
        receipt = await asyncio.wait_for(
            cognee.datasets.delete_data(dataset.id, first.id, delete_dataset_if_empty=True),
            timeout=120,
        )

    assert receipt["dataset_deleted"] is False
    assert [item.id for item in await get_dataset_data(dataset.id)] == [second.id]
    assert await _staging_exists(kind, system_root, dataset.id)
    await cognee.forget(dataset=FORGOTTEN_DATASET)


@pytest.mark.asyncio
async def test_a_load_that_waited_for_a_delete_stages_nothing_for_the_deleted_dataset(
    backend,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    """A delete holds the dataset's staging until the dataset is gone, so a load that starts
    meanwhile waits for it. It staged its rows once the delete was over: staging of a
    dataset that no longer existed, which a dataset created again under the same name and
    owner would have read back."""
    import asyncio
    import importlib

    import cognee
    from cognee.modules.data.exceptions import DatasetNotFoundError
    from cognee.tasks.ingestion.ingest_dlt_source import _staging_lock

    kind, system_root, _ = backend
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path / "dlt"))
    await _sync_pages([{"id": "1", "title": "Plan", "content": "Deleted with its dataset."}])
    dataset = await _dataset()
    datasets_api = importlib.import_module("cognee.api.v1.datasets.datasets")
    delete_graph = datasets_api.delete_dataset_nodes_and_edges
    halfway, go_on = asyncio.Event(), asyncio.Event()

    async def paused(*args, **kwargs):
        halfway.set()
        await go_on.wait()
        return await delete_graph(*args, **kwargs)

    monkeypatch.setattr(datasets_api, "delete_dataset_nodes_and_edges", paused)
    delete = asyncio.create_task(cognee.forget(dataset=FORGOTTEN_DATASET))
    await asyncio.wait_for(halfway.wait(), timeout=60)
    load = asyncio.create_task(
        _sync_pages([{"id": "2", "title": "Notes", "content": "Loaded during the delete."}])
    )
    staging_lock = _staging_lock(f"dataset:{dlt_staging_db_name(dataset.id)}")

    async def queued_behind_the_delete():
        while not staging_lock._waiters:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(queued_behind_the_delete(), timeout=60)
    go_on.set()
    await delete

    with pytest.raises(DatasetNotFoundError):
        await load

    assert await _dataset() is None
    assert not await _staging_exists(kind, system_root, dataset.id)
    assert _pipeline_dirs(tmp_path / "dlt") == []
