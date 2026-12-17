"""The ``drop_name_keyed_dlt_staging`` entry hands a dataset's name-keyed dlt staging over
to the dataset's id only if that dataset alone imported through dlt.

Staging used to be ``dlt_database_<dataset name>``; it is ``dlt_database_<dataset id>``
now. Most of these lay both out by hand on SQLite, with the pipeline directories dlt keeps
beside them, and run the entry on one dataset. The last ones load through dlt itself.
"""

import base64
import contextlib
import hashlib
import importlib
import json
import os
import shutil
import sqlite3
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest

from cognee.infrastructure.databases.relational.sqlalchemy.SqlAlchemyAdapter import (
    SQLAlchemyAdapter,
)
from cognee.modules.data.models import Data, Dataset
from cognee.modules.migrations.migration import MigrationContext
from cognee.tasks.ingestion.dlt_utils import pipeline_name_for_scope

migration = importlib.import_module(
    "cognee.modules.migrations.versions.drop_name_keyed_dlt_staging"
)
admin = importlib.import_module("cognee.infrastructure.databases.postgres.admin")
relational = importlib.import_module("cognee.infrastructure.databases.relational")

DATASET = UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
OTHER_DATASET = UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")
ID_KEYED = f"dlt_database_{DATASET.hex}"
NAME_KEYED = [
    "dlt_database_main_dataset",
    "dlt_database_main_dataset__main_dataset",
    "dlt_database_main_dataset__main_dataset_staging",
]
HANDED_OVER = [ID_KEYED, f"{ID_KEYED}__main_dataset", f"{ID_KEYED}__main_dataset_staging"]
KEPT_FILES = [
    "dlt_database_main_dataset__other",  # the staging database of the dataset of that name
    "dlt_database_other",
    "cognee_db",
]
PIPELINES = {
    # Written before staging was keyed by id: the destination is not a staging database.
    "ingest_dlt_source": {"dataset_name": "main_dataset", "destination_name": "sqlalchemy"},
    "ingest_dlt_0123": {"dataset_name": "main_dataset"},
    "ingest_dlt_4567": {"dataset_name": "main_dataset", "destination_name": ID_KEYED},
    "ingest_dlt_89ab": {"dataset_name": "other", "destination_name": "sqlalchemy"},
    "host_pipeline": {"dataset_name": "main_dataset"},
}
KEPT_PIPELINES = ["host_pipeline", "ingest_dlt_4567", "ingest_dlt_89ab", "ingest_dlt_not_a_state"]
MAIN = [(DATASET, "main_dataset")]
POSTGRES = SimpleNamespace(
    db_provider="postgres", db_host="db", db_port=5432, db_username="cognee", db_password="secret"
)
POSTGRES_LOGIN = {"host": "db", "port": 5432, "username": "cognee", "password": "secret"}


@pytest.fixture
def staging(tmp_path, monkeypatch):
    """A SQLite staging directory and a dlt pipelines directory in the name-keyed layout."""
    pytest.importorskip("dlt")
    before = os.environ.get("LOAD__DELETE_COMPLETED_JOBS")
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(
        relational,
        "get_relational_config",
        lambda: SimpleNamespace(db_provider="sqlite", db_path=str(tmp_path / "databases")),
    )
    (tmp_path / "databases").mkdir()
    for name in NAME_KEYED + KEPT_FILES:
        (tmp_path / "databases" / name).write_bytes(b"")
    for name, state in PIPELINES.items():
        (tmp_path / "pipelines" / name).mkdir(parents=True)
        (tmp_path / "pipelines" / name / "state.json").write_text(
            json.dumps({"pipeline_name": name, **state})
        )
    (tmp_path / "pipelines" / "ingest_dlt_not_a_state").mkdir()
    (tmp_path / "pipelines" / "ingest_dlt_not_a_state" / "state.json").write_text("[]")
    yield tmp_path
    # apply_dlt_runtime_defaults writes the environment with setdefault.
    if before is None:
        os.environ.pop("LOAD__DELETE_COMPLETED_JOBS", None)


def _names(folder) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


async def _migrate(
    monkeypatch,
    datasets: list[tuple[UUID, str]],
    dataset_id: UUID | None = DATASET,
    documents: bool = True,
) -> AsyncMock:
    """Run the entry on ``dataset_id`` in a deployment that holds ``datasets``, each of
    which imported through dlt: documents of a document source, or only databases."""

    async def stored(asked: UUID | None) -> list[tuple[UUID, str]]:
        return [dataset for dataset in datasets if asked is None or dataset[0] == asked]

    # The file-layout tests use empty stand-ins for dlt databases. Who owns staging is
    # exercised below with real Data rows and dlt tables.
    async def owners(ids):
        return {dataset_id: documents for dataset_id in ids}

    monkeypatch.setattr(migration, "_dlt_owners", owners)
    read = AsyncMock(side_effect=stored)
    monkeypatch.setattr(migration, "_datasets", read)
    await migration.migrate(
        MigrationContext(graph_engine=None, vector_engine=None, dataset_id=dataset_id)
    )
    return read


@pytest.mark.asyncio
async def test_the_name_keyed_staging_becomes_the_id_keyed_staging_of_the_dataset(
    staging, monkeypatch
):
    await _migrate(monkeypatch, MAIN)

    assert _names(staging / "databases") == sorted(HANDED_OVER + KEPT_FILES)
    # dlt restores a pipeline's state from its staging database.
    assert _names(staging / "pipelines") == KEPT_PIPELINES


@pytest.mark.asyncio
async def test_a_second_run_changes_nothing(staging, monkeypatch):
    await _migrate(monkeypatch, MAIN)
    await _migrate(monkeypatch, MAIN)

    assert _names(staging / "databases") == sorted(HANDED_OVER + KEPT_FILES)
    assert _names(staging / "pipelines") == KEPT_PIPELINES


@pytest.mark.asyncio
async def test_global_mode_hands_over_the_staging_of_every_dataset(staging, monkeypatch):
    await _migrate(monkeypatch, [*MAIN, (OTHER_DATASET, "other")], dataset_id=None)

    assert _names(staging / "databases") == sorted(
        [*HANDED_OVER, f"dlt_database_{OTHER_DATASET.hex}"]
        + ["dlt_database_main_dataset__other", "cognee_db"]
    )
    assert "ingest_dlt_89ab" not in _names(staging / "pipelines")


@pytest.mark.asyncio
async def test_staging_is_found_under_the_name_as_it_was_staged(staging, monkeypatch):
    """Those releases staged ``Main Dataset!`` as ``main_dataset`` and ``2024 sales`` as
    ``d_2024_sales``; a name they refused to stage has no staging."""
    (staging / "databases" / "dlt_database_d_2024_sales").write_bytes(b"")
    sales = uuid4()

    await _migrate(
        monkeypatch,
        [(DATASET, "Main Dataset!"), (sales, "2024 sales"), (uuid4(), "!!!")],
        dataset_id=None,
    )

    assert _names(staging / "databases") == sorted(
        HANDED_OVER + KEPT_FILES + [f"dlt_database_{sales.hex}"]
    )


@pytest.mark.asyncio
async def test_a_dataset_named_like_a_dataset_id_keeps_its_staging(staging, monkeypatch):
    """``dlt_database_<32 hex>`` is also how id-keyed staging is named."""
    await _migrate(monkeypatch, [(DATASET, DATASET.hex)])

    assert _names(staging / "databases") == sorted(NAME_KEYED + KEPT_FILES)


@pytest.mark.asyncio
@pytest.mark.parametrize("target", [DATASET, OTHER_DATASET, None])
async def test_shared_staging_blocks_its_owners_without_changing_any_files(
    staging, monkeypatch, target
):
    pipelines = _names(staging / "pipelines")
    with pytest.raises(RuntimeError, match="Multiple datasets claim dlt_database_main_dataset"):
        await _migrate(monkeypatch, [*MAIN, (OTHER_DATASET, "Main Dataset!")], target)

    assert _names(staging / "databases") == sorted(NAME_KEYED + KEPT_FILES)
    assert _names(staging / "pipelines") == pipelines


@pytest.mark.asyncio
@pytest.mark.parametrize("target", [DATASET, OTHER_DATASET, None])
async def test_shared_staging_of_database_imports_is_left_and_the_entry_completes(
    staging, monkeypatch, target
):
    """A database or CSV import is not compared with staging, so it loses nothing."""
    pipelines = _names(staging / "pipelines")

    await _migrate(monkeypatch, [*MAIN, (OTHER_DATASET, "Main Dataset!")], target, documents=False)

    assert _names(staging / "databases") == sorted(NAME_KEYED + KEPT_FILES)
    assert _names(staging / "pipelines") == pipelines


@pytest.mark.asyncio
async def test_a_dataset_that_staged_under_its_id_since_keeps_that_staging(staging, monkeypatch):
    (staging / "databases" / ID_KEYED).write_bytes(b"newer")

    await _migrate(monkeypatch, MAIN)

    assert _names(staging / "databases") == sorted([ID_KEYED, *KEPT_FILES])
    assert (staging / "databases" / ID_KEYED).read_bytes() == b"newer"


@pytest.mark.asyncio
async def test_a_hand_over_that_stopped_half_way_is_completed(staging, monkeypatch):
    """The dataset files are renamed first and the database last, so the next run finds
    the name-keyed database and renames what is left."""
    databases = staging / "databases"
    (databases / NAME_KEYED[1]).rename(databases / HANDED_OVER[1])
    (databases / HANDED_OVER[1]).write_bytes(b"staged rows")

    await _migrate(monkeypatch, MAIN)

    assert _names(databases) == sorted(HANDED_OVER + KEPT_FILES)
    assert (databases / HANDED_OVER[1]).read_bytes() == b"staged rows"


def _as_a_killed_writer_left_it(path: Path, rows: list[int]) -> None:
    """Make ``path`` the SQLite database a process killed after committing ``rows`` leaves:
    the rows are in the write-ahead log beside the file, not in the file."""
    scratch = path.with_name("scratch")
    with contextlib.closing(sqlite3.connect(scratch)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE pages (id)")
        writer.executemany("INSERT INTO pages VALUES (?)", [(row,) for row in rows])
        writer.commit()
        for suffix in ("", "-wal", "-shm"):
            shutil.copy(f"{scratch}{suffix}", f"{path}{suffix}")
    scratch.unlink()


def _pages(path: Path) -> list[int]:
    with contextlib.closing(sqlite3.connect(path)) as connection:
        return [row[0] for row in connection.execute("SELECT id FROM pages ORDER BY id")]


@pytest.mark.asyncio
async def test_rows_only_the_write_ahead_log_holds_are_handed_over_too(staging, monkeypatch):
    """SQLite keeps committed rows in a log beside the database until it folds them in. A
    database renamed without its log would lose them."""
    databases = staging / "databases"
    _as_a_killed_writer_left_it(databases / NAME_KEYED[1], [1, 2, 3])

    await _migrate(monkeypatch, MAIN)

    assert _names(databases) == sorted(HANDED_OVER + KEPT_FILES)
    assert _pages(databases / HANDED_OVER[1]) == [1, 2, 3]


@pytest.mark.asyncio
async def test_staging_another_connection_has_open_is_not_renamed_under_it(staging, monkeypatch):
    databases = staging / "databases"
    with contextlib.closing(sqlite3.connect(databases / NAME_KEYED[1])) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE pages (id)")
        writer.commit()

        with pytest.raises(RuntimeError, match="is in use"):
            await _migrate(monkeypatch, MAIN)

        assert set(NAME_KEYED) <= set(_names(databases))
        assert not set(HANDED_OVER) & set(_names(databases))


@pytest.mark.asyncio
async def test_deleted_staging_leaves_no_write_ahead_log_behind(staging, monkeypatch):
    """The log holds the text of staged rows like the database does."""
    _as_a_killed_writer_left_it(staging / "databases" / NAME_KEYED[1], [1, 2, 3])

    (staging / "databases" / ID_KEYED).touch()
    await _migrate(monkeypatch, MAIN)

    assert _names(staging / "databases") == sorted([ID_KEYED, *KEPT_FILES])


@pytest.mark.asyncio
async def test_a_hand_over_that_fails_fails_the_entry_and_deletes_nothing(staging, monkeypatch):
    """A sync into empty staging would forget the dataset's documents, so the dataset's
    writes stay blocked (a failed entry) until a later run hands the staging over."""
    (staging / "databases" / HANDED_OVER[1]).write_bytes(b"in the way")

    with pytest.raises(FileExistsError, match=HANDED_OVER[1]):
        await _migrate(monkeypatch, MAIN)

    assert set(NAME_KEYED) <= set(_names(staging / "databases"))
    assert "ingest_dlt_0123" in _names(staging / "pipelines")


@pytest.mark.asyncio
async def test_a_dataset_without_staging_reads_no_other_dataset(staging, monkeypatch):
    """The entry runs once per dataset, and most datasets never staged through dlt."""
    read = await _migrate(monkeypatch, [(DATASET, "never_staged"), (OTHER_DATASET, "other")])

    read.assert_awaited_once_with(DATASET)
    assert _names(staging / "databases") == sorted(NAME_KEYED + KEPT_FILES)


@pytest.mark.asyncio
async def test_on_postgres_the_database_of_the_datasets_name_is_renamed(staging, monkeypatch):
    monkeypatch.setattr(relational, "get_relational_config", lambda: POSTGRES)
    rename, drop = AsyncMock(), AsyncMock()
    monkeypatch.setattr(admin, "rename_pg_database", rename)
    monkeypatch.setattr(admin, "drop_pg_database_if_exists", drop)
    states = AsyncMock(return_value=["ingest_dlt_0123"])
    monkeypatch.setattr(migration, "_rename_pipeline_states_in_staging", states)
    existing = {"dlt_database_main_dataset"}

    async def exists(db_name):
        return db_name in existing

    async def renamed(db_name, new_name, **login):
        # The states were renamed in the database while it still had its old name.
        states.assert_awaited_once_with(
            POSTGRES, "dlt_database_main_dataset", "main_dataset", "main_dataset", DATASET
        )
        existing.remove(db_name)
        existing.add(new_name)

    rename.side_effect = renamed
    monkeypatch.setattr(migration, "_staging_database_exists", exists)

    await _migrate(monkeypatch, MAIN)

    rename.assert_awaited_once_with(
        db_name="dlt_database_main_dataset", new_name=ID_KEYED, **POSTGRES_LOGIN
    )
    drop.assert_not_awaited()
    assert _names(staging / "pipelines") == KEPT_PIPELINES


@pytest.mark.asyncio
async def test_on_postgres_shared_staging_is_neither_dropped_nor_renamed(staging, monkeypatch):
    monkeypatch.setattr(relational, "get_relational_config", lambda: POSTGRES)
    rename, drop = AsyncMock(), AsyncMock()
    monkeypatch.setattr(admin, "rename_pg_database", rename)
    monkeypatch.setattr(admin, "drop_pg_database_if_exists", drop)
    monkeypatch.setattr(migration, "_staging_database_exists", AsyncMock(return_value=True))

    with pytest.raises(RuntimeError, match="Multiple datasets claim"):
        await _migrate(monkeypatch, [*MAIN, (OTHER_DATASET, "main_dataset")])

    drop.assert_not_awaited()
    rename.assert_not_awaited()


@pytest.mark.asyncio
async def test_on_postgres_a_name_too_long_for_a_database_has_no_staging(monkeypatch):
    """Postgres raises on the lookup of a name over 63 characters, which failed the entry
    of every dataset with a long name."""

    def asked():
        raise AssertionError("Postgres was asked for a name it cannot hold")

    monkeypatch.setattr(relational, "get_relational_engine", asked)

    assert await migration._staging_database_exists(f"dlt_database_{'a' * 51}") is False


@pytest.mark.asyncio
async def test_on_postgres_a_dataset_without_staging_opens_no_maintenance_connection(
    staging, monkeypatch
):
    """Renaming and dropping connect to the server's ``postgres`` database, which a role or
    pooler limited to cognee's own database cannot open. A dataset that never staged
    through dlt failed the entry there, and a failed entry stops every write to the
    dataset."""
    monkeypatch.setattr(relational, "get_relational_config", lambda: POSTGRES)
    refused = PermissionError('permission denied for database "postgres"')
    rename, drop = AsyncMock(side_effect=refused), AsyncMock(side_effect=refused)
    monkeypatch.setattr(admin, "rename_pg_database", rename)
    monkeypatch.setattr(admin, "drop_pg_database_if_exists", drop)
    monkeypatch.setattr(migration, "_staging_database_exists", AsyncMock(return_value=False))

    await _migrate(monkeypatch, MAIN)

    rename.assert_not_awaited()
    drop.assert_not_awaited()


@pytest.mark.asyncio
async def test_on_postgres_a_rename_that_fails_fails_the_entry(staging, monkeypatch):
    monkeypatch.setattr(relational, "get_relational_config", lambda: POSTGRES)
    monkeypatch.setattr(
        admin, "rename_pg_database", AsyncMock(side_effect=OSError("database in use"))
    )
    monkeypatch.setattr(migration, "_rename_pipeline_states_in_staging", AsyncMock(return_value=[]))

    async def exists(db_name):
        return db_name == "dlt_database_main_dataset"

    monkeypatch.setattr(migration, "_staging_database_exists", exists)

    with pytest.raises(OSError, match="database in use"):
        await _migrate(monkeypatch, MAIN)

    assert "ingest_dlt_0123" in _names(staging / "pipelines")


@pytest.mark.asyncio
async def test_a_database_that_cannot_be_dropped_is_left_and_the_entry_completes(
    staging, monkeypatch
):
    """Nothing reads staging that is not handed over, so a failure to delete it is logged
    and skipped: a failed entry would block every write to the dataset over leftovers.
    The other names' staging is still deleted."""
    monkeypatch.setattr(relational, "get_relational_config", lambda: POSTGRES)

    async def drop(db_name, **kwargs):
        if db_name == "dlt_database_main_dataset":
            raise OSError("database in use")

    drop_mock = AsyncMock(side_effect=drop)
    monkeypatch.setattr(admin, "drop_pg_database_if_exists", drop_mock)
    monkeypatch.setattr(migration, "_staging_database_exists", AsyncMock(return_value=True))
    await _migrate(monkeypatch, [*MAIN, (OTHER_DATASET, "other")], dataset_id=None)

    assert drop_mock.await_count == 2
    # The failed name's pipeline directories stay; the other name's go.
    assert "ingest_dlt_0123" in _names(staging / "pipelines")
    assert "ingest_dlt_89ab" not in _names(staging / "pipelines")


@pytest.mark.asyncio
async def test_a_staging_file_that_cannot_be_deleted_is_left_and_the_entry_completes(
    staging, monkeypatch
):
    """The same on SQLite: a file that cannot be removed stays, the entry completes."""
    real_unlink = Path.unlink

    def refuse_main(self, *args, **kwargs):
        if self.name.startswith("dlt_database_main_dataset"):
            raise PermissionError("read-only")
        return real_unlink(self, *args, **kwargs)

    (staging / "databases" / ID_KEYED).touch()
    (staging / "databases" / f"dlt_database_{OTHER_DATASET.hex}").touch()
    monkeypatch.setattr(Path, "unlink", refuse_main)
    await _migrate(monkeypatch, [*MAIN, (OTHER_DATASET, "other")], dataset_id=None)

    assert "dlt_database_main_dataset" in _names(staging / "databases")
    assert "dlt_database_other" not in _names(staging / "databases")


@pytest.mark.asyncio
async def test_the_entry_reads_its_own_dataset_or_every_dataset(tmp_path, monkeypatch):
    engine = SQLAlchemyAdapter(f"sqlite+aiosqlite:///{tmp_path / 'cognee.db'}")
    await engine.create_database()
    monkeypatch.setattr(relational, "get_relational_engine", lambda: engine)
    async with engine.get_async_session() as session:
        session.add_all(
            [
                Dataset(id=DATASET, name="main_dataset", owner_id=uuid4()),
                Dataset(id=OTHER_DATASET, name="other", owner_id=uuid4()),
            ]
        )
        await session.commit()

    assert await migration._datasets(DATASET) == [(DATASET, "main_dataset")]
    assert sorted(await migration._datasets(None)) == [
        (DATASET, "main_dataset"),
        (OTHER_DATASET, "other"),
    ]
    assert await migration._datasets(uuid4()) == []


def _name_keyed_pipeline(dataset_name: str, scope: str) -> str:
    """The name those releases gave the pipeline of one scope."""
    digest = hashlib.sha256(json.dumps([dataset_name, scope]).encode()).hexdigest()[:32]
    return f"ingest_dlt_{digest}"


def test_pipeline_names_are_derived_as_each_release_derives_them():
    # Read from the pipelines directory of cognee 1.6.12 after it staged the scope "docs"
    # for the dataset "connector_docs".
    in_1_6_12 = "ingest_dlt_06d6b9b7e8872fd060a4180c6d06f477"

    assert migration._frozen_pipeline_name("connector_docs", "docs") == in_1_6_12
    # The id-keyed name is the one the next sync asks dlt for.
    assert migration._frozen_pipeline_name(str(DATASET), "docs") == pipeline_name_for_scope(
        "docs", DATASET
    )


def _stored_state(pipeline_name: str, cursors: dict) -> str:
    """A pipeline state as dlt stores it, with a cursor per resource of one source."""
    state = {
        "pipeline_name": pipeline_name,
        "dataset_name": "main_dataset",
        "sources": {"notion": {"resources": cursors}} if cursors else {},
    }
    return base64.b64encode(zlib.compress(json.dumps(state).encode(), level=9)).decode("ascii")


def _state_rows(path) -> list[tuple[str, str, dict]]:
    """(row id, pipeline name on the row, state as dlt reads it) of a staging dataset."""
    from dlt.common.versioned_state import decompress_state

    with contextlib.closing(sqlite3.connect(path)) as connection:
        rows = connection.execute(
            "SELECT _dlt_id, pipeline_name, state FROM _dlt_pipeline_state ORDER BY _dlt_id"
        ).fetchall()
    return [(row_id, name, decompress_state(state)) for row_id, name, state in rows]


@pytest.mark.asyncio
async def test_the_state_of_each_pipeline_is_renamed_to_its_id_keyed_name(staging, monkeypatch):
    """dlt restores a pipeline's state by the pipeline's name and refuses a state that
    names another pipeline, so the row and the state both get the id-keyed name."""
    pages = _name_keyed_pipeline("main_dataset", "pages")
    unproven = _name_keyed_pipeline("main_dataset", "a scope its state does not name")
    rows = [
        # An early state with no cursor yet proves no scope; the pipeline's later one does.
        ("1", pages, _stored_state(pages, {})),
        ("2", pages, _stored_state(pages, {"pages": {"cursor": "2026-01-02"}})),
        ("3", "ingest_dlt_source", _stored_state("ingest_dlt_source", {"rows": {"n": 1}})),
        ("4", unproven, _stored_state(unproven, {"pages": {"cursor": "x"}})),
        ("5", "host_pipeline", _stored_state("host_pipeline", {"pages": {}})),
    ]
    with contextlib.closing(sqlite3.connect(staging / "databases" / NAME_KEYED[1])) as connection:
        connection.execute("CREATE TABLE _dlt_pipeline_state (_dlt_id, pipeline_name, state)")
        connection.executemany("INSERT INTO _dlt_pipeline_state VALUES (?, ?, ?)", rows)
        connection.commit()

    await _migrate(monkeypatch, MAIN)

    id_keyed = pipeline_name_for_scope("pages", DATASET)
    renamed = _state_rows(staging / "databases" / HANDED_OVER[1])
    assert [(row_id, name, state["pipeline_name"]) for row_id, name, state in renamed] == [
        ("1", id_keyed, id_keyed),
        ("2", id_keyed, id_keyed),
        ("3", "ingest_dlt_source", "ingest_dlt_source"),
        ("4", unproven, unproven),
        ("5", "host_pipeline", "host_pipeline"),
    ]
    # Nothing else of a state changes: the cursor is what the next sync continues from.
    assert renamed[1][2]["sources"] == {
        "notion": {"resources": {"pages": {"cursor": "2026-01-02"}}}
    }


@pytest.fixture
def dlt_staging(tmp_path, monkeypatch):
    """Loads through dlt itself into SQLite staging, as each release named it."""
    dlt = pytest.importorskip("dlt")
    before = os.environ.get("LOAD__DELETE_COMPLETED_JOBS")
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(
        relational,
        "get_relational_config",
        lambda: SimpleNamespace(db_provider="sqlite", db_path=str(tmp_path / "databases")),
    )
    (tmp_path / "databases").mkdir()
    emitted: list[tuple[int, int]] = []

    def connector():
        """Emits the next two of six documents and keeps its place in the pipeline state."""

        @dlt.resource(name="pages", write_disposition="merge", primary_key="id")
        def pages():
            state = dlt.current.resource_state()
            start = state.get("next", 0)
            end = min(start + 2, 6)
            emitted.append((start, end))
            yield [{"id": number, "title": f"Page {number}"} for number in range(start, end)]
            state["next"] = end

        return pages()

    def sync(pipeline_name: str, db_name: str, named: bool) -> None:
        destination = dlt.destinations.sqlalchemy(
            credentials={"database": str(tmp_path / "databases" / db_name), "drivername": "sqlite"},
            # Staging has been the destination's name only since it is keyed by id.
            **({"destination_name": db_name} if named else {}),
        )
        pipeline = dlt.pipeline(
            pipeline_name=pipeline_name,
            pipelines_dir=str(tmp_path / "pipelines"),
            destination=destination,
            dataset_name="main_dataset",
        )
        pipeline.run(connector())

    def staged(db_name: str) -> list[int]:
        path = tmp_path / "databases" / f"{db_name}__main_dataset"
        with contextlib.closing(sqlite3.connect(path)) as connection:
            return [row[0] for row in connection.execute("SELECT id FROM pages ORDER BY id")]

    yield SimpleNamespace(sync=sync, staged=staged, emitted=emitted, root=tmp_path)
    if before is None:
        os.environ.pop("LOAD__DELETE_COMPLETED_JOBS", None)


@pytest.mark.asyncio
async def test_a_source_continues_from_its_cursor_and_keeps_its_staged_rows(
    dlt_staging, monkeypatch
):
    """A connector that imports its documents in parts was two parts in when staging
    changed its name: its next sync loads the third part, next to the rows of the first
    two. A document sync forgets a stored document whose row is not staged."""
    name_keyed = _name_keyed_pipeline("main_dataset", "pages")
    dlt_staging.sync(name_keyed, "dlt_database_main_dataset", named=False)
    dlt_staging.sync(name_keyed, "dlt_database_main_dataset", named=False)
    assert dlt_staging.staged("dlt_database_main_dataset") == [0, 1, 2, 3]

    await _migrate(monkeypatch, MAIN)

    assert _names(dlt_staging.root / "pipelines") == []
    dlt_staging.sync(pipeline_name_for_scope("pages", DATASET), ID_KEYED, named=True)
    assert dlt_staging.emitted == [(0, 2), (2, 4), (4, 6)]
    assert dlt_staging.staged(ID_KEYED) == [0, 1, 2, 3, 4, 5]


async def _records(root, monkeypatch, records):
    engine = SQLAlchemyAdapter(f"sqlite+aiosqlite:///{root / 'cognee.db'}")
    await engine.create_database()
    monkeypatch.setattr(relational, "get_relational_engine", lambda: engine)
    async with engine.get_async_session() as session:
        session.add_all(
            [
                Dataset(id=DATASET, name="main_dataset", owner_id=uuid4()),
                Dataset(id=OTHER_DATASET, name="Main Dataset!", owner_id=uuid4()),
                *records,
            ]
        )
        await session.commit()


def _context(dataset_id):
    return MigrationContext(graph_engine=None, vector_engine=None, dataset_id=dataset_id)


def _document(key):
    return Data(
        dataset_id=DATASET,
        system_metadata={
            "source": "notion",
            "table_name": "pages",
            "external_id": str(key) if key else None,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("order", [(OTHER_DATASET, DATASET), (DATASET, OTHER_DATASET), (None,)])
async def test_plain_namesake_keeps_the_owners_rows_and_cursor(dlt_staging, monkeypatch, order):
    db_name = NAME_KEYED[0]
    for _ in range(2):
        dlt_staging.sync(_name_keyed_pipeline("main_dataset", "pages"), db_name, named=False)
    # A user's free-form metadata cannot claim another dataset's staging.
    plain = Data(
        dataset_id=OTHER_DATASET, external_metadata={"source": "notion", "table_name": "pages"}
    )
    await _records(dlt_staging.root, monkeypatch, [plain, *(_document(i) for i in range(4))])
    for target in order:
        await migration.migrate(_context(target))
        if target == OTHER_DATASET and order[0] == OTHER_DATASET:
            assert dlt_staging.staged(db_name) == [0, 1, 2, 3]
            assert _names(dlt_staging.root / "pipelines")

    assert _names(dlt_staging.root / "pipelines") == []
    dlt_staging.sync(pipeline_name_for_scope("pages", DATASET), ID_KEYED, named=True)
    assert dlt_staging.emitted == [(0, 2), (2, 4), (4, 6)]
    assert dlt_staging.staged(ID_KEYED) == [0, 1, 2, 3, 4, 5]


@pytest.mark.asyncio
async def test_reused_name_does_not_adopt_forgotten_staging(dlt_staging, monkeypatch):
    dlt_staging.sync(_name_keyed_pipeline("main_dataset", "pages"), NAME_KEYED[0], named=False)
    await _records(dlt_staging.root, monkeypatch, [Data(dataset_id=DATASET)])
    await migration.migrate(_context(DATASET))
    assert dlt_staging.staged(NAME_KEYED[0]) == [0, 1]
    assert not (dlt_staging.root / "databases" / ID_KEYED).exists()
    assert _names(dlt_staging.root / "pipelines")


def _manifest(dataset_id, row_count=3):
    """The record of a database or CSV import."""
    return Data(
        dataset_id=dataset_id,
        system_metadata={
            "source": "dlt_source",
            "dlt_db_name": NAME_KEYED[0],
            "tables": ["customers", "orders"],
            "row_count": row_count,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("difference", ["extra_table", "extra_row", "missing_row"])
async def test_the_owner_receives_staging_whatever_it_holds(dlt_staging, monkeypatch, difference):
    """Staging is not compared with the dataset: a forgotten document leaves its row
    staged, and a difference is no reason to stop the dataset's writes."""
    pipeline = _name_keyed_pipeline("main_dataset", "pages")
    dlt_staging.sync(pipeline, NAME_KEYED[0], named=False)
    if difference == "extra_row":
        dlt_staging.sync(pipeline, NAME_KEYED[0], named=False)
    rows = dlt_staging.staged(NAME_KEYED[0])
    records = [_document(0), _document(1)]
    if difference == "extra_table":
        path = dlt_staging.root / "databases" / NAME_KEYED[1]
        with contextlib.closing(sqlite3.connect(path)) as conn:
            conn.execute("CREATE TABLE forgotten (id TEXT)")
            conn.commit()
    elif difference == "missing_row":
        records.append(_document(2))
    await _records(dlt_staging.root, monkeypatch, records)

    await migration.migrate(_context(DATASET))

    assert dlt_staging.staged(ID_KEYED) == rows
    assert not (dlt_staging.root / "databases" / NAME_KEYED[0]).exists()
    assert _names(dlt_staging.root / "pipelines") == []


@pytest.mark.asyncio
async def test_shared_staging_fails_only_the_dataset_that_holds_documents(dlt_staging, monkeypatch):
    """One dataset synced a document source and its namesake imported a database into
    the same staging. Nobody receives it; only the documents depend on it."""
    pipeline = _name_keyed_pipeline("main_dataset", "pages")
    dlt_staging.sync(pipeline, NAME_KEYED[0], named=False)
    path = dlt_staging.root / "databases" / NAME_KEYED[1]
    before = _state_rows(path)
    await _records(
        dlt_staging.root, monkeypatch, [_document(0), _document(1), _manifest(OTHER_DATASET)]
    )

    await migration.migrate(_context(OTHER_DATASET))
    for target in (DATASET, None):
        with pytest.raises(RuntimeError, match="Multiple datasets claim .* left in place"):
            await migration.migrate(_context(target))

    assert _state_rows(path) == before
    assert dlt_staging.staged(NAME_KEYED[0]) == [0, 1]
    assert pipeline in _names(dlt_staging.root / "pipelines")


@pytest.mark.asyncio
async def test_database_imports_that_share_staging_fail_no_dataset(staging, monkeypatch):
    await _records(staging, monkeypatch, [_manifest(DATASET), _manifest(OTHER_DATASET)])
    pipelines = _names(staging / "pipelines")

    for target in (DATASET, OTHER_DATASET, None):
        await migration.migrate(_context(target))

    assert _names(staging / "databases") == sorted(NAME_KEYED + KEPT_FILES)
    assert _names(staging / "pipelines") == pipelines


@pytest.mark.asyncio
async def test_a_database_import_is_handed_over_whatever_its_manifest_counts(staging, monkeypatch):
    """The source was added again after its rows changed: three rows are staged and the
    manifest still counts two."""
    with contextlib.closing(sqlite3.connect(staging / "databases" / NAME_KEYED[1])) as connection:
        connection.execute("CREATE TABLE customers (name TEXT)")
        connection.execute("CREATE TABLE orders (item TEXT)")
        connection.execute("INSERT INTO customers VALUES ('A')")
        connection.execute("INSERT INTO orders VALUES ('B'), ('C')")
        connection.commit()
    await _records(
        staging, monkeypatch, [_manifest(DATASET, row_count=2), Data(dataset_id=OTHER_DATASET)]
    )

    await migration.migrate(_context(DATASET))

    assert _names(staging / "databases") == sorted(HANDED_OVER + KEPT_FILES)


@pytest.mark.asyncio
async def test_an_import_kept_as_one_record_per_row_claims_its_staging(staging, monkeypatch):
    """How the releases before manifests kept a database import."""
    record = Data(dataset_id=DATASET, system_metadata={"source": "dlt", "table_name": "customers"})
    await _records(staging, monkeypatch, [record])

    await migration.migrate(_context(DATASET))

    assert _names(staging / "databases") == sorted(HANDED_OVER + KEPT_FILES)
