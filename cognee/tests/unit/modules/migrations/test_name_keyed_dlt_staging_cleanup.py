"""The upgrade deletes dlt staging written before it was keyed by dataset id."""

import importlib
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest

startup = importlib.import_module("cognee.modules.migrations.startup")
runner = importlib.import_module("cognee.modules.migrations.runner")
ingest = importlib.import_module("cognee.tasks.ingestion.ingest_dlt_source")


@pytest.fixture
def upgrade(monkeypatch):
    """``apply_all_migrations`` with both chains mocked; the calls it made, in order."""
    calls = []

    @asynccontextmanager
    async def lock():
        calls.append("lock")
        yield
        calls.append("unlock")

    monkeypatch.setattr(runner, "migration_lock", lock)
    monkeypatch.setattr(startup, "_relational_schema_exists", AsyncMock(return_value=True))
    monkeypatch.setattr(
        startup,
        "run_relational_migrations",
        AsyncMock(side_effect=lambda *_: calls.append("relational")),
    )
    monkeypatch.setattr(
        runner,
        "run_database_migrations",
        AsyncMock(side_effect=lambda *_: calls.append("data") or [{"result": "ok"}]),
    )
    return calls


@pytest.mark.asyncio
async def test_the_upgrade_deletes_name_keyed_staging_under_the_migration_lock(
    upgrade, monkeypatch
):
    monkeypatch.setattr(
        ingest,
        "drop_name_keyed_dlt_staging",
        AsyncMock(side_effect=lambda: upgrade.append("staging")),
    )

    assert await startup.apply_all_migrations() == [{"result": "ok"}]

    assert upgrade == ["lock", "relational", "data", "staging", "unlock"]


@pytest.mark.asyncio
async def test_staging_that_cannot_be_deleted_does_not_fail_the_upgrade(
    upgrade, monkeypatch, caplog
):
    """A session of the previous release can still hold a staging database; the databases
    are usable meanwhile and the next upgrade tries again."""
    monkeypatch.setattr(
        ingest, "drop_name_keyed_dlt_staging", AsyncMock(side_effect=OSError("database in use"))
    )

    assert await startup.apply_all_migrations() == [{"result": "ok"}]

    assert "Could not delete dlt staging" in caplog.text
