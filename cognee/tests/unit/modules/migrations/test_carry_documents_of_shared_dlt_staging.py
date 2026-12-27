"""The ``carry_documents_of_shared_dlt_staging`` entry records the documents of each dataset
that shared name-keyed dlt staging with another dataset that imported through dlt.

``drop_name_keyed_dlt_staging`` leaves such staging in place, and each of those datasets
stages from the beginning under its id. These lay the name-keyed staging out by hand on
SQLite, keep the datasets and their records in a real relational store, and read what the
entry wrote into each id-keyed staging database.
"""

import contextlib
import importlib
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine

from cognee.infrastructure.databases.relational.sqlalchemy.SqlAlchemyAdapter import (
    SQLAlchemyAdapter,
)
from cognee.modules.data.models import Data, Dataset
from cognee.modules.migrations.migration import MigrationContext

migration = importlib.import_module(
    "cognee.modules.migrations.versions.carry_documents_of_shared_dlt_staging"
)
admin = importlib.import_module("cognee.infrastructure.databases.postgres.admin")
relational = importlib.import_module("cognee.infrastructure.databases.relational")

DATASET = UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
OTHER_DATASET = UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")
PLAIN_DATASET = UUID("cccccccc-cccc-4ccc-8ccc-cccccccccccc")
# Three names dlt staged under one name: main_dataset.
NAMES = {DATASET: "main_dataset", OTHER_DATASET: "Main Dataset!", PLAIN_DATASET: "MAIN-dataset"}
NAME_KEYED = "dlt_database_main_dataset"


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A SQLite staging directory and a relational store holding the three datasets."""
    databases = tmp_path / "databases"
    databases.mkdir()
    monkeypatch.setattr(
        relational,
        "get_relational_config",
        lambda: SimpleNamespace(db_provider="sqlite", db_path=str(databases)),
    )
    engine = SQLAlchemyAdapter(f"sqlite+aiosqlite:///{tmp_path / 'cognee.db'}")
    monkeypatch.setattr(relational, "get_relational_engine", lambda: engine)

    async def records(*items, name_keyed=NAME_KEYED, names=NAMES):
        if name_keyed:
            (databases / name_keyed).write_bytes(b"")
        await engine.create_database()
        async with engine.get_async_session() as session:
            session.add_all(
                [Dataset(id=key, name=name, owner_id=uuid4()) for key, name in names.items()]
            )
            session.add_all(items)
            await session.commit()

    return SimpleNamespace(databases=databases, records=records)


def _document(dataset_id, key, table="pages", source="notion"):
    return Data(
        dataset_id=dataset_id,
        system_metadata={"source": source, "table_name": table, "external_id": key},
    )


def _manifest(dataset_id):
    """The record of a database or CSV import: it claims staging, and is no document."""
    return Data(
        dataset_id=dataset_id,
        system_metadata={"source": "dlt_source", "tables": ["customers"], "row_count": 3},
    )


def _context(dataset_id):
    return MigrationContext(graph_engine=None, vector_engine=None, dataset_id=dataset_id)


def _carried(databases, dataset_id):
    """The carried (source, table, external id) of ``dataset_id``; None with no staging."""
    path = databases / f"dlt_database_{dataset_id.hex}"
    if not path.exists():
        return None
    with contextlib.closing(sqlite3.connect(path)) as conn:
        rows = conn.execute(
            "SELECT dataset_id, source, table_name, external_id FROM _cognee_carried_documents"
        ).fetchall()
    assert {row[0] for row in rows} <= {str(dataset_id)}
    return sorted(row[1:] for row in rows)


def _stage_under_id(databases, dataset_id, *tables, dataset="main_dataset"):
    """What a sync under the dataset's id leaves: the file dlt attached its dataset as."""
    path = databases / f"dlt_database_{dataset_id.hex}__{dataset}"
    with contextlib.closing(sqlite3.connect(path)) as conn:
        for name in ("_dlt_loads", *tables):
            conn.execute(f'CREATE TABLE IF NOT EXISTS "{name}" (id TEXT)')
        conn.commit()


async def _shared(store):
    await store.records(
        _document(DATASET, "1"),
        _document(DATASET, "2"),
        _document(DATASET, "3", table="blocks"),
        _document(OTHER_DATASET, "1", source="drive", table="files"),
        Data(dataset_id=PLAIN_DATASET, external_metadata={"source": "notion", "table_name": "x"}),
    )


@pytest.mark.asyncio
async def test_each_dataset_that_shared_the_staging_carries_its_own_documents(store):
    await _shared(store)

    for dataset_id in (DATASET, OTHER_DATASET, PLAIN_DATASET):
        await migration.migrate(_context(dataset_id))

    assert _carried(store.databases, DATASET) == [
        ("notion", "blocks", "3"),
        ("notion", "pages", "1"),
        ("notion", "pages", "2"),
    ]
    assert _carried(store.databases, OTHER_DATASET) == [("drive", "files", "1")]
    # A plain-text namesake imported nothing through dlt.
    assert _carried(store.databases, PLAIN_DATASET) is None
    # The shared staging is left as drop_name_keyed_dlt_staging left it.
    assert (store.databases / NAME_KEYED).exists()


@pytest.mark.asyncio
async def test_global_mode_carries_the_documents_of_every_dataset(store):
    await _shared(store)

    await migration.migrate(_context(None))

    assert len(_carried(store.databases, DATASET)) == 3
    assert _carried(store.databases, OTHER_DATASET) == [("drive", "files", "1")]
    assert _carried(store.databases, PLAIN_DATASET) is None


@pytest.mark.asyncio
async def test_a_second_run_records_the_same_documents(store):
    await _shared(store)

    await migration.migrate(_context(DATASET))
    first = _carried(store.databases, DATASET)
    await migration.migrate(_context(DATASET))

    assert _carried(store.databases, DATASET) == first


@pytest.mark.asyncio
async def test_the_one_owner_that_received_the_staging_carries_nothing(store):
    """drop_name_keyed_dlt_staging moved the staging to its id, rows and cursors. Here its
    clean-up also left the name-keyed staging behind."""
    await store.records(
        _document(DATASET, "1"),
        Data(dataset_id=OTHER_DATASET, external_metadata={"source": "notion", "table_name": "x"}),
    )
    _stage_under_id(store.databases, DATASET, "pages")

    await migration.migrate(_context(None))

    assert _carried(store.databases, DATASET) is None
    assert _carried(store.databases, OTHER_DATASET) is None


@pytest.mark.asyncio
async def test_an_owner_whose_namesake_was_deleted_since_still_carries(store):
    """drop_name_keyed_dlt_staging saw two owners and handed the staging to neither. The
    other one is gone now, which hands nothing over: the staging under the id is empty."""
    await store.records(_document(DATASET, "1"), names={DATASET: NAMES[DATASET]})

    await migration.migrate(_context(DATASET))

    assert _carried(store.databases, DATASET) == [("notion", "pages", "1")]


@pytest.mark.asyncio
async def test_the_documents_of_a_table_staged_under_the_id_are_not_carried(store):
    """A release since staged the table under the id: what the dataset holds of it is what
    its syncs kept. A table it never staged there, or only in dlt's merge staging, is not
    covered by another table, a database import or a failed run."""
    await _shared(store)
    _stage_under_id(store.databases, DATASET, "pages", "customers")
    _stage_under_id(store.databases, DATASET, "blocks", dataset="main_dataset_staging")

    await migration.migrate(_context(DATASET))

    assert _carried(store.databases, DATASET) == [("notion", "blocks", "3")]


@pytest.mark.asyncio
async def test_a_later_run_keeps_what_an_earlier_one_carried(store):
    """Once a sync staged the table, a carried document missing from it can no longer be
    told from a deleted one: a run (after a downgrade, say) must not drop it."""
    await _shared(store)
    await migration.migrate(_context(DATASET))
    _stage_under_id(store.databases, DATASET, "pages")

    await migration.downgrade(_context(DATASET))
    await migration.migrate(_context(DATASET))

    assert _carried(store.databases, DATASET) == [
        ("notion", "blocks", "3"),
        ("notion", "pages", "1"),
        ("notion", "pages", "2"),
    ]


@pytest.mark.asyncio
async def test_without_name_keyed_staging_nothing_is_carried(store):
    await store.records(_document(DATASET, "1"), _document(OTHER_DATASET, "1"), name_keyed=None)

    await migration.migrate(_context(None))

    assert _carried(store.databases, DATASET) is None
    assert _carried(store.databases, OTHER_DATASET) is None


@pytest.mark.asyncio
async def test_only_documents_with_an_external_id_are_carried(store):
    """A sync matches stored documents to staged rows by external id; a manifest and a
    record without one are nothing a sync could keep or forget by its key."""
    await store.records(
        _document(DATASET, "1"),
        _document(DATASET, None),
        _manifest(DATASET),
        _manifest(OTHER_DATASET),
    )

    await migration.migrate(_context(DATASET))
    await migration.migrate(_context(OTHER_DATASET))

    assert _carried(store.databases, DATASET) == [("notion", "pages", "1")]
    assert _carried(store.databases, OTHER_DATASET) is None


@pytest.mark.asyncio
async def test_a_dataset_named_like_a_dataset_id_carries_nothing(store):
    """Its name is also the name of an id-keyed staging database, which is left alone."""
    hex_name = uuid4().hex
    await store.records(
        _document(DATASET, "1"),
        _document(OTHER_DATASET, "1"),
        name_keyed=f"dlt_database_{hex_name}",
        names={DATASET: hex_name, OTHER_DATASET: hex_name},
    )

    await migration.migrate(_context(None))

    assert _carried(store.databases, DATASET) is None
    assert _carried(store.databases, OTHER_DATASET) is None


@pytest.mark.asyncio
async def test_downgrade_keeps_the_carried_documents(store):
    await _shared(store)
    await migration.migrate(_context(None))

    await migration.downgrade(_context(DATASET))

    assert len(_carried(store.databases, DATASET)) == 3
    assert _carried(store.databases, OTHER_DATASET) == [("drive", "files", "1")]


@pytest.mark.asyncio
async def test_system_metadata_stored_as_json_text_is_read(store):
    """drop_name_keyed_dlt_staging decodes it when it decides who owns the staging."""
    await store.records(
        _document(DATASET, "1"),
        Data(
            dataset_id=OTHER_DATASET,
            system_metadata=json.dumps(
                {"source": "drive", "table_name": "files", "external_id": "1"}
            ),
        ),
    )

    await migration.migrate(_context(OTHER_DATASET))

    assert _carried(store.databases, OTHER_DATASET) == [("drive", "files", "1")]


@pytest.mark.asyncio
async def test_on_postgres_the_documents_go_into_a_staging_database_named_by_the_id(
    store, tmp_path, monkeypatch
):
    """The database is created when missing, and the table is in its ``public`` schema."""
    await _shared(store)
    monkeypatch.setattr(
        relational,
        "get_relational_config",
        lambda: SimpleNamespace(
            db_provider="postgres",
            db_host="db",
            db_port=5432,
            db_username="cognee",
            db_password="secret",
        ),
    )
    id_keyed = f"dlt_database_{DATASET.hex}"
    monkeypatch.setattr(
        migration, "_pg_database_exists", AsyncMock(side_effect=lambda name: name == NAME_KEYED)
    )
    created = AsyncMock(return_value=True)
    monkeypatch.setattr(admin, "create_pg_database_if_not_exists", created)
    public = tmp_path / "public.db"

    def engine(db_name, *_login):
        assert db_name == id_keyed
        sqlite_engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'main.db'}")

        @event.listens_for(sqlite_engine.sync_engine, "connect")
        def attach_public(dbapi_connection, _record):
            dbapi_connection.execute(f"ATTACH DATABASE '{public}' AS public")

        return sqlite_engine

    monkeypatch.setattr(admin, "create_pg_database_engine", engine)

    await migration.migrate(_context(DATASET))

    created.assert_awaited_once_with(
        db_name=id_keyed, host="db", port=5432, username="cognee", password="secret"
    )
    with contextlib.closing(sqlite3.connect(public)) as conn:
        rows = conn.execute(
            "SELECT source, table_name, external_id FROM _cognee_carried_documents"
        ).fetchall()
    assert sorted(rows) == [
        ("notion", "blocks", "3"),
        ("notion", "pages", "1"),
        ("notion", "pages", "2"),
    ]


@pytest.mark.asyncio
async def test_on_postgres_a_table_staged_under_the_id_is_named_with_its_schema(store, monkeypatch):
    """On PostgreSQL a stored document names its table ``dataset.table``, as the staged
    schema keys it, so the tables staged under the id are compared under that name; dlt's
    merge staging schema still covers nothing."""
    id_keyed = f"dlt_database_{DATASET.hex}"
    await store.records(
        _document(DATASET, "1", table="main_dataset.pages"),
        _document(DATASET, "3", table="main_dataset.blocks"),
    )
    monkeypatch.setattr(
        relational,
        "get_relational_config",
        lambda: SimpleNamespace(
            db_provider="postgres",
            db_host="db",
            db_port=5432,
            db_username="cognee",
            db_password="secret",
        ),
    )
    monkeypatch.setattr(
        migration,
        "_pg_database_exists",
        AsyncMock(side_effect=lambda name: name in (NAME_KEYED, id_keyed)),
    )

    class Catalog:
        async def execute(self, _statement):
            return [
                ("main_dataset", "pages"),
                ("main_dataset", "_dlt_loads"),
                ("main_dataset_staging", "blocks"),
            ]

    class Engine:
        @contextlib.asynccontextmanager
        async def connect(self):
            yield Catalog()

        async def dispose(self):
            pass

    def engine(db_name, *_login):
        assert db_name == id_keyed
        return Engine()

    monkeypatch.setattr(admin, "create_pg_database_engine", engine)
    record = AsyncMock()
    monkeypatch.setattr(migration, "_record", record)

    await migration.migrate(_context(DATASET))

    record.assert_awaited_once()
    assert record.await_args.args[1:] == (
        id_keyed,
        DATASET,
        {("notion", "main_dataset.blocks", "3")},
    )
