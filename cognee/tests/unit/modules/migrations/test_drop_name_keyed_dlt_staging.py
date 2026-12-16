"""The ``drop_name_keyed_dlt_staging`` entry deletes a dataset's name-keyed dlt staging.

Staging used to be ``dlt_database_<dataset name>``; it is ``dlt_database_<dataset id>``
now. These lay both out by hand on SQLite, with the pipeline directories dlt keeps beside
them, and run the entry on one dataset.
"""

import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest

from cognee.infrastructure.databases.relational.sqlalchemy.SqlAlchemyAdapter import (
    SQLAlchemyAdapter,
)
from cognee.modules.data.models import Dataset
from cognee.modules.migrations.migration import MigrationContext

migration = importlib.import_module(
    "cognee.modules.migrations.versions.drop_name_keyed_dlt_staging"
)
admin = importlib.import_module("cognee.infrastructure.databases.postgres.admin")
relational = importlib.import_module("cognee.infrastructure.databases.relational")

DATASET = UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
ID_KEYED = f"dlt_database_{DATASET.hex}"
NAME_KEYED = [
    "dlt_database_main_dataset",
    "dlt_database_main_dataset__main_dataset",
    "dlt_database_main_dataset__main_dataset_staging",
]
KEPT_FILES = [
    ID_KEYED,
    f"{ID_KEYED}__main_dataset",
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


@pytest.fixture
def staging(tmp_path, monkeypatch):
    """A SQLite staging directory and a dlt pipelines directory holding both layouts."""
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


async def _migrate(monkeypatch, names: list[str], dataset_id: UUID | None = DATASET) -> None:
    monkeypatch.setattr(migration, "_dataset_names", AsyncMock(return_value=names))
    await migration.migrate(
        MigrationContext(graph_engine=None, vector_engine=None, dataset_id=dataset_id)
    )
    migration._dataset_names.assert_awaited_once_with(dataset_id)


@pytest.mark.asyncio
async def test_the_name_keyed_staging_of_the_dataset_is_deleted_and_nothing_else(
    staging, monkeypatch
):
    await _migrate(monkeypatch, ["main_dataset"])

    assert _names(staging / "databases") == sorted(KEPT_FILES)
    assert _names(staging / "pipelines") == KEPT_PIPELINES


@pytest.mark.asyncio
async def test_a_second_run_changes_nothing(staging, monkeypatch):
    await _migrate(monkeypatch, ["main_dataset"])
    await _migrate(monkeypatch, ["main_dataset"])

    assert _names(staging / "databases") == sorted(KEPT_FILES)
    assert _names(staging / "pipelines") == KEPT_PIPELINES


@pytest.mark.asyncio
async def test_global_mode_deletes_the_staging_of_every_dataset(staging, monkeypatch):
    await _migrate(monkeypatch, ["main_dataset", "other", "main_dataset"], dataset_id=None)

    assert "dlt_database_other" not in _names(staging / "databases")
    assert "ingest_dlt_89ab" not in _names(staging / "pipelines")
    assert not set(NAME_KEYED) & set(_names(staging / "databases"))


@pytest.mark.asyncio
async def test_staging_is_found_under_the_name_as_it_was_staged(staging, monkeypatch):
    """Those releases staged ``Main Dataset!`` as ``main_dataset`` and ``2024 sales`` as
    ``d_2024_sales``; a name they refused to stage has no staging."""
    (staging / "databases" / "dlt_database_d_2024_sales").write_bytes(b"")

    await _migrate(monkeypatch, ["Main Dataset!", "2024 sales", "!!!"], dataset_id=None)

    assert _names(staging / "databases") == sorted(KEPT_FILES)


@pytest.mark.asyncio
async def test_a_dataset_named_like_a_dataset_id_keeps_its_staging(staging, monkeypatch):
    """``dlt_database_<32 hex>`` is also how id-keyed staging is named."""
    await _migrate(monkeypatch, [DATASET.hex])

    assert _names(staging / "databases") == sorted(NAME_KEYED + KEPT_FILES)


@pytest.mark.asyncio
async def test_on_postgres_the_database_of_the_datasets_name_is_dropped(staging, monkeypatch):
    config = SimpleNamespace(
        db_provider="postgres",
        db_host="db",
        db_port=5432,
        db_username="cognee",
        db_password="secret",
    )
    monkeypatch.setattr(relational, "get_relational_config", lambda: config)
    drop = AsyncMock()
    monkeypatch.setattr(admin, "drop_pg_database_if_exists", drop)
    exists = AsyncMock(return_value=True)
    monkeypatch.setattr(migration, "_staging_database_exists", exists)

    await _migrate(monkeypatch, ["main_dataset"])

    exists.assert_awaited_once_with("dlt_database_main_dataset")
    drop.assert_awaited_once_with(
        db_name="dlt_database_main_dataset",
        host="db",
        port=5432,
        username="cognee",
        password="secret",
    )
    assert _names(staging / "pipelines") == KEPT_PIPELINES


@pytest.mark.asyncio
async def test_on_postgres_a_dataset_without_staging_opens_no_maintenance_connection(
    staging, monkeypatch
):
    """Dropping connects to the server's ``postgres`` database, which a role or pooler
    limited to cognee's own database cannot open. A dataset that never staged through dlt
    failed the entry there, and a failed entry stops every write to the dataset."""
    config = SimpleNamespace(
        db_provider="postgres", db_host="db", db_port=5432, db_username="u", db_password="p"
    )
    monkeypatch.setattr(relational, "get_relational_config", lambda: config)
    drop = AsyncMock(side_effect=PermissionError('permission denied for database "postgres"'))
    monkeypatch.setattr(admin, "drop_pg_database_if_exists", drop)
    monkeypatch.setattr(migration, "_staging_database_exists", AsyncMock(return_value=False))

    await _migrate(monkeypatch, ["main_dataset"])

    drop.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_database_that_cannot_be_dropped_is_left_and_the_entry_completes(
    staging, monkeypatch
):
    """Nothing reads the old staging, so a failure to delete it is logged and skipped: a
    failed entry would block every write to the dataset over leftovers. The other names'
    staging is still deleted."""
    config = SimpleNamespace(
        db_provider="postgres", db_host="db", db_port=5432, db_username="u", db_password="p"
    )
    monkeypatch.setattr(relational, "get_relational_config", lambda: config)

    async def drop(db_name, **kwargs):
        if db_name == "dlt_database_main_dataset":
            raise OSError("database in use")

    drop_mock = AsyncMock(side_effect=drop)
    monkeypatch.setattr(admin, "drop_pg_database_if_exists", drop_mock)
    monkeypatch.setattr(migration, "_staging_database_exists", AsyncMock(return_value=True))

    await _migrate(monkeypatch, ["main_dataset", "other"], dataset_id=None)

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

    monkeypatch.setattr(Path, "unlink", refuse_main)

    await _migrate(monkeypatch, ["main_dataset", "other"], dataset_id=None)

    assert "dlt_database_main_dataset" in _names(staging / "databases")
    assert "dlt_database_other" not in _names(staging / "databases")


@pytest.mark.asyncio
async def test_the_entry_reads_the_name_of_its_own_dataset(tmp_path, monkeypatch):
    engine = SQLAlchemyAdapter(f"sqlite+aiosqlite:///{tmp_path / 'cognee.db'}")
    await engine.create_database()
    monkeypatch.setattr(relational, "get_relational_engine", lambda: engine)
    other = uuid4()
    async with engine.get_async_session() as session:
        session.add_all(
            [
                Dataset(id=DATASET, name="main_dataset", owner_id=uuid4()),
                Dataset(id=other, name="other", owner_id=uuid4()),
            ]
        )
        await session.commit()

    assert await migration._dataset_names(DATASET) == ["main_dataset"]
    assert sorted(await migration._dataset_names(None)) == ["main_dataset", "other"]
    assert await migration._dataset_names(uuid4()) == []
