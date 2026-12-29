"""dlt staging belongs to one dataset id, never to a dataset name.

A dataset name is unique only per owner and tenant. Staging keyed by the name put two
users' ``main_dataset`` into one database: a same-named table held both users' rows, the
read-back after a load returned all of them, and a drop removed the staging of both. These
tests run the real pipeline on SQLite with two datasets that share a name.
"""

import asyncio
import importlib
import json
from uuid import UUID

import pytest

from cognee.tasks.ingestion.dlt_utils import (
    DOCUMENT_SOURCE_ATTR,
    PIPELINE_SCOPE_ATTR,
    SOURCE_NAME_ATTR,
    UNSCOPED_PIPELINE_NAME,
    pipeline_name_for_scope,
    pipeline_name_for_source,
)
from cognee.tasks.ingestion.exceptions.exceptions import InvalidDLTArgumentError

ingest = importlib.import_module("cognee.tasks.ingestion.ingest_dlt_source")

ALICE = UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
BOB = UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")


def _customers(rows: list[dict]):
    """A ``customers`` table of one owner: both owners use the same table name."""
    dlt = pytest.importorskip("dlt")

    @dlt.resource(name="customers", primary_key="id")
    def customers():
        yield from rows

    return customers()


def _cursor_source(dlt, emitted: list):
    """An incremental document source: a run emits its rows once, then only its cursor."""

    @dlt.resource(name="pages", primary_key="id", write_disposition="merge")
    def pages():
        state = dlt.current.resource_state()
        if not state.get("synced"):
            state["synced"] = True
            emitted.append("full")
            yield {"id": "1", "title": "Plan", "content": "Body"}

    resource = pages()
    setattr(resource, DOCUMENT_SOURCE_ATTR, "notion")
    setattr(resource, PIPELINE_SCOPE_ATTR, "pages")
    return resource


@pytest.mark.asyncio
@pytest.mark.parametrize("write_disposition", ["append", "merge"])
async def test_a_same_named_dataset_never_reads_another_owners_rows(
    staging, tmp_path, write_disposition
):
    """Two owners' same-named tables in same-named datasets each read back only their own rows."""
    await ingest.ingest_dlt_source(
        _customers([{"id": 1, "name": "Alice"}]), "main_dataset", ALICE, primary_key="id"
    )

    rows = await ingest.ingest_dlt_source(
        _customers([{"id": 2, "name": "Bob"}]),
        "main_dataset",
        BOB,
        primary_key="id",
        write_disposition=write_disposition,
    )

    assert [row.row_data["name"] for row in rows] == ["Bob"]
    assert {row.dlt_db_name for row in rows} == {f"dlt_database_{BOB.hex}"}


@pytest.mark.asyncio
async def test_dropping_a_dataset_keeps_a_same_named_datasets_staging_and_cursor(
    staging, tmp_path, monkeypatch
):
    """The other owner's next unchanged sync reads its staged rows back, with no resync."""
    dlt = pytest.importorskip("dlt")
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path))
    emitted: list = []

    async def sync(dataset_id):
        rows = await ingest.ingest_dlt_source(
            _cursor_source(dlt, emitted),
            "main_dataset",
            dataset_id,
            primary_key="id",
            write_disposition="merge",
            max_rows_per_table=0,
        )
        return [row.row_data["id"] for row in rows]

    assert await sync(ALICE) == ["1"]
    assert await sync(BOB) == ["1"]
    assert emitted == ["full", "full"]  # each dataset has its own cursor

    await ingest.drop_dlt_dataset(ALICE)

    pipelines = tmp_path / "pipelines"
    assert not (pipelines / pipeline_name_for_scope("pages", ALICE)).exists()
    assert (pipelines / pipeline_name_for_scope("pages", BOB)).exists()
    assert not list(tmp_path.glob(f"dlt_database_{ALICE.hex}*"))
    assert await sync(BOB) == ["1"]
    assert emitted == ["full", "full"]


@pytest.mark.asyncio
async def test_a_csv_or_database_load_never_waits_for_another_datasets(
    staging, tmp_path, monkeypatch
):
    """SDK-1465: every source without a scope staged through one pipeline, whose lock a load
    held for its whole run, so one long load held up every other one in the process. Each
    dataset's source has its own pipeline now, and a drop removes that one."""
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path))
    alices = pipeline_name_for_source(_customers([]), ALICE)
    bobs = pipeline_name_for_source(_customers([]), BOB)
    assert len({alices, bobs, UNSCOPED_PIPELINE_NAME}) == 3

    async with ingest._staging(bobs, f"dlt_database_{BOB.hex}"):  # Bob's load is running
        await asyncio.wait_for(
            ingest.ingest_dlt_source(
                _customers([{"id": 1, "name": "Alice"}]), "main_dataset", ALICE, primary_key="id"
            ),
            timeout=5,
        )
        pipelines = tmp_path / "pipelines"
        assert (pipelines / alices).exists()
        assert not (pipelines / UNSCOPED_PIPELINE_NAME).exists()

        await asyncio.wait_for(ingest.drop_dlt_dataset(ALICE), timeout=5)

    assert not list(tmp_path.glob(f"dlt_database_{ALICE.hex}*"))
    assert not (pipelines / alices).exists()


def test_two_databases_of_one_dataset_have_a_pipeline_each():
    """dlt names every database source ``sql_database``. Scoped by that name, two databases
    of one dataset shared a pipeline and with it a cursor, so one was read from the other's
    position. The pipeline follows the name the manifest is stored under."""

    def database(name):
        source = _customers([])
        setattr(source, SOURCE_NAME_ATTR, name)
        return source

    first = pipeline_name_for_source(database("sql_database_0123456789abcdef"), ALICE)
    second = pipeline_name_for_source(database("sql_database_fedcba9876543210"), ALICE)

    assert first != second
    assert first == pipeline_name_for_source(database("sql_database_0123456789abcdef"), ALICE)
    assert first == pipeline_name_for_scope("source:sql_database_0123456789abcdef", ALICE)
    # A source without a name of its own keeps the pipeline of its dlt name.
    assert pipeline_name_for_source(_customers([]), ALICE) == pipeline_name_for_scope(
        "source:customers", ALICE
    )


@pytest.mark.asyncio
async def test_a_drop_removes_what_the_shared_pipeline_of_an_earlier_release_left(
    staging, tmp_path, monkeypatch
):
    """Its directory holds state and schemas of the dataset it last loaded into. A drop
    leaves it to a load running in it, and removes it once it is free."""
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path))
    await ingest.ingest_dlt_source(
        _customers([{"id": 1, "name": "Alice"}]), "main_dataset", ALICE, primary_key="id"
    )
    unscoped_dir = tmp_path / "pipelines" / UNSCOPED_PIPELINE_NAME
    unscoped_dir.mkdir()
    (unscoped_dir / "state.json").write_text(
        json.dumps({"destination_name": f"dlt_database_{ALICE.hex}"})
    )

    async with ingest._staging(UNSCOPED_PIPELINE_NAME, f"dlt_database_{BOB.hex}"):
        await asyncio.wait_for(ingest.drop_dlt_dataset(ALICE), timeout=5)
    assert unscoped_dir.exists()

    await ingest.drop_dlt_dataset(ALICE)

    assert not unscoped_dir.exists()


@pytest.mark.asyncio
async def test_a_drop_during_a_run_on_its_dataset_waits_for_the_run(staging, tmp_path, monkeypatch):
    """A run holds its dataset's staging lock for the whole walk. The drop queues behind
    it, deletes nothing meanwhile and holds no pipeline lock, so CSV and database loads
    into other datasets go on (second review of #6683), and goes through once the run
    is over."""
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path))
    await ingest.ingest_dlt_source(
        _customers([{"id": 1, "name": "Alice"}]), "main_dataset", ALICE, primary_key="id"
    )
    staged = sorted(path.name for path in tmp_path.glob(f"dlt_database_{ALICE.hex}*"))
    assert staged

    async def csv_load_elsewhere():
        async with ingest._staging(UNSCOPED_PIPELINE_NAME, f"dlt_database_{BOB.hex}"):
            pass

    async with ingest._staging("ingest_dlt_a", f"dlt_database_{ALICE.hex}"):  # a connector run
        dropping = asyncio.create_task(ingest.drop_dlt_dataset(ALICE))
        await asyncio.sleep(0.05)  # the drop is queued on the busy dataset

        assert not dropping.done()
        assert sorted(path.name for path in tmp_path.glob(f"dlt_database_{ALICE.hex}*")) == staged
        await asyncio.wait_for(csv_load_elsewhere(), timeout=1)
        # Another dataset's drop is not held up by this run.
        await asyncio.wait_for(ingest.drop_dlt_dataset(BOB), timeout=5)

    await asyncio.wait_for(dropping, timeout=5)

    assert not list(tmp_path.glob(f"dlt_database_{ALICE.hex}*"))
    assert not ingest._staging_lock(f"dataset:dlt_database_{ALICE.hex}").locked()


@pytest.mark.asyncio
async def test_a_claim_waits_for_a_run_and_holds_the_staging_until_it_ends(
    staging, tmp_path, monkeypatch
):
    """A delete claims the staging before it removes anything: it queues behind a run, and
    once in, the drop at the end of the delete runs in the claim and no run can start
    until the delete is over."""
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path))
    await ingest.ingest_dlt_source(
        _customers([{"id": 1, "name": "Alice"}]), "main_dataset", ALICE, primary_key="id"
    )
    alice_staging = ingest._staging_lock(f"dataset:dlt_database_{ALICE.hex}")
    claimed = asyncio.Event()

    async def a_delete():
        async with ingest.claim_dlt_staging(ALICE):
            claimed.set()
            await asyncio.wait_for(ingest.drop_dlt_dataset(ALICE), timeout=5)
            assert not list(tmp_path.glob(f"dlt_database_{ALICE.hex}*"))
            assert alice_staging.locked(), "the drop released the delete's claim"
            async with ingest.claim_dlt_staging(BOB):  # another dataset is not held up
                pass

    async with ingest._staging("ingest_dlt_a", f"dlt_database_{ALICE.hex}"):  # a connector run
        deleting = asyncio.create_task(a_delete())
        await asyncio.sleep(0.05)
        assert not claimed.is_set(), "the claim was given during a run"
        assert list(tmp_path.glob(f"dlt_database_{ALICE.hex}*"))

    await asyncio.wait_for(deleting, timeout=5)

    assert claimed.is_set()
    assert not alice_staging.locked()


@pytest.mark.asyncio
async def test_a_run_whose_dataset_was_deleted_stages_nothing(
    staging, tmp_path, monkeypatch, dataset_exists
):
    """A delete holds the dataset's staging from its first step to its last, so a run that
    waited for it starts with the dataset gone. Staged then, its rows outlived the dataset,
    and a dataset created again under the same name and owner (the same id) read them back."""
    from cognee.modules.data.exceptions import DatasetNotFoundError

    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path))
    dataset_exists.side_effect = DatasetNotFoundError()

    with pytest.raises(DatasetNotFoundError):
        await ingest.ingest_dlt_source(
            _customers([{"id": 1, "name": "Alice"}]), "main_dataset", ALICE, primary_key="id"
        )

    dataset_exists.assert_awaited_once_with(ALICE)
    assert not list(tmp_path.glob("dlt_database_*"))
    assert not (tmp_path / "pipelines").exists()
    assert not ingest._staging_lock(f"dataset:dlt_database_{ALICE.hex}").locked()


@pytest.mark.asyncio
async def test_on_postgres_no_staging_database_is_created_for_a_deleted_dataset(
    monkeypatch, dataset_exists
):
    """The staging database is created inside the dataset's staging lock, after the check:
    created before it, a run that waited for a delete left an empty database behind."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from cognee.modules.data.exceptions import DatasetNotFoundError

    config = SimpleNamespace(
        db_provider="postgres", db_host="db", db_port=5432, db_username="u", db_password="p"
    )
    monkeypatch.setattr(ingest, "get_relational_config", lambda: config)
    monkeypatch.setattr(ingest, "get_dlt_destination", lambda dlt_db_name: object())
    create_database = AsyncMock()
    monkeypatch.setattr(ingest, "create_pg_database_if_not_exists", create_database)
    dataset_exists.side_effect = DatasetNotFoundError()

    with pytest.raises(DatasetNotFoundError):
        await ingest.stage_dlt_source(
            _customers([{"id": 1, "name": "Alice"}]), "main_dataset", ALICE, "id", "replace"
        )

    create_database.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_claim_is_only_its_own_executions(staging):
    """The claim is re-entered by the delete that holds it, never by another one: a second
    delete of the dataset, started on its own, waits for the first like a run would."""
    alice_staging = ingest._staging_lock(f"dataset:dlt_database_{ALICE.hex}")

    other = asyncio.create_task(ingest.drop_dlt_dataset(ALICE))  # started outside the claim
    async with ingest.claim_dlt_staging(ALICE):
        await asyncio.sleep(0.05)
        assert not other.done(), "another delete went through this one's claim"
        async with ingest.claim_dlt_staging(ALICE):  # the same delete, further in
            pass
        assert alice_staging.locked()

    await asyncio.wait_for(other, timeout=5)
    assert not alice_staging.locked()


@pytest.fixture
def postgres_drop(tmp_path, monkeypatch):
    """``drop_dlt_dataset`` on a Postgres relational database; the databases it dropped."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    pytest.importorskip("dlt")
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path))
    config = SimpleNamespace(
        db_provider="postgres", db_host="db", db_port=5432, db_username="u", db_password="p"
    )
    monkeypatch.setattr(ingest, "get_relational_config", lambda: config)
    drop = AsyncMock()
    monkeypatch.setattr(ingest, "drop_pg_database_if_exists", drop)
    return drop


@pytest.mark.asyncio
async def test_a_dataset_without_staging_opens_no_maintenance_connection(
    postgres_drop, monkeypatch
):
    """Dropping a database connects to the server's ``postgres`` database, which a role or
    pooler limited to cognee's own database cannot: a dataset no dlt source wrote into
    must still be deletable there."""
    from unittest.mock import AsyncMock

    exists = AsyncMock(return_value=False)
    monkeypatch.setattr(ingest, "_pg_staging_exists", exists)

    await ingest.drop_dlt_dataset(ALICE)

    exists.assert_awaited_once_with(f"dlt_database_{ALICE.hex}")
    postgres_drop.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_staging_database_that_exists_is_dropped(postgres_drop, monkeypatch):
    from unittest.mock import AsyncMock

    monkeypatch.setattr(ingest, "_pg_staging_exists", AsyncMock(return_value=True))

    await ingest.drop_dlt_dataset(ALICE)

    postgres_drop.assert_awaited_once_with(
        db_name=f"dlt_database_{ALICE.hex}", host="db", port=5432, username="u", password="p"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("found", [1, None])
async def test_the_staging_database_is_looked_up_on_the_relational_connection(monkeypatch, found):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    asked = []

    class Connection:
        async def scalar(self, statement, parameters):
            asked.append((str(statement), parameters))
            return found

    @asynccontextmanager
    async def connect():
        yield Connection()

    monkeypatch.setattr(
        "cognee.infrastructure.databases.relational.get_relational_engine",
        lambda: SimpleNamespace(engine=SimpleNamespace(connect=connect)),
    )

    assert await ingest._pg_staging_exists("dlt_database_x") is bool(found)
    assert asked == [
        ("SELECT 1 FROM pg_database WHERE datname = :name", {"name": "dlt_database_x"})
    ]


@pytest.mark.asyncio
async def test_staging_written_under_the_dataset_name_is_never_read(staging, tmp_path):
    """Name-keyed staging still on disk is untouched and unread: a sync stages under the id
    and reads back only what it staged there."""
    import sqlite3

    legacy = tmp_path / "dlt_database_main_dataset__main_dataset"
    (tmp_path / "dlt_database_main_dataset").write_bytes(b"")
    with sqlite3.connect(legacy) as connection:
        connection.execute("CREATE TABLE customers (id INTEGER, name TEXT)")
        connection.execute("INSERT INTO customers VALUES (1, 'Another owner')")
    before = legacy.read_bytes()

    rows = await ingest.ingest_dlt_source(
        _customers([{"id": 2, "name": "Bob"}]),
        "main_dataset",
        BOB,
        primary_key="id",
        write_disposition="append",
    )

    assert [row.row_data["name"] for row in rows] == ["Bob"]
    assert legacy.read_bytes() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("dataset_id", [None, "main_dataset", str(ALICE)])
async def test_staging_without_a_dataset_id_is_refused(staging, tmp_path, dataset_id):
    """No name-keyed path is left: a caller without the dataset's id stages nothing."""
    with pytest.raises(InvalidDLTArgumentError):
        await ingest.ingest_dlt_source(
            _customers([{"id": 1, "name": "Alice"}]), "main_dataset", dataset_id
        )
    assert not list(tmp_path.glob("dlt_database_*"))
