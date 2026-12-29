"""Fixtures shared by the dlt document-mode ingestion tests."""

import importlib
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID

import pytest

from cognee.tasks.ingestion.dlt_utils import DOCUMENT_SOURCE_ATTR, PIPELINE_SCOPE_ATTR

ingest = importlib.import_module("cognee.tasks.ingestion.ingest_dlt_source")
destination = importlib.import_module("cognee.tasks.ingestion.get_dlt_destination")

# One dataset for every run of a test: staging is keyed by the dataset id.
BRAIN_DATASET_ID = UUID("0b0a1e55-0000-4000-8000-00000000b4a1")


@pytest.fixture(autouse=True)
def dlt_settings_restored():
    """``apply_dlt_runtime_defaults`` writes the environment with ``setdefault``, which
    monkeypatch does not undo, so a test's defaults would reach every later test."""
    names = (
        "RUNTIME__DLTHUB_TELEMETRY",
        "LOAD__DELETE_COMPLETED_JOBS",
        "LOAD__TRUNCATE_STAGING_DATASET",
    )
    before = {name: os.environ.get(name) for name in names}
    yield
    for name, value in before.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@pytest.fixture(autouse=True)
def no_row_state(monkeypatch):
    """A table source is read through the rows cognee applied only where a graph keeps
    them (``stored_table_manifest``). These tests have no graph: sources are read whole."""
    resolve = importlib.import_module("cognee.tasks.ingestion.resolve_dlt_sources")
    monkeypatch.setattr(resolve, "stored_table_manifest", AsyncMock(return_value=None))


@pytest.fixture(autouse=True)
def dataset_exists(monkeypatch):
    """A load checks that its dataset exists before it stages (``_require_dataset``).
    These tests stage for dataset ids no dataset row exists for: no relational database
    is set up for them. A test of the check gives the returned mock a side effect."""
    check = AsyncMock()
    monkeypatch.setattr(ingest, "_require_dataset", check)
    return check


@pytest.fixture
def staging(tmp_path, monkeypatch):
    """The real dlt pipeline on a throwaway SQLite staging database."""
    dlt = pytest.importorskip("dlt")
    config = SimpleNamespace(
        db_provider="sqlite",
        db_path=str(tmp_path),
        db_host="",
        db_port=0,
        db_username="",
        db_password="",
    )
    monkeypatch.setattr(ingest, "get_relational_config", lambda: config)
    # The real destination, uncached: a cached one would point at an earlier test's tmp_path.
    monkeypatch.setattr(destination, "get_relational_config", lambda: config)
    monkeypatch.setattr(ingest, "get_dlt_destination", destination.get_dlt_destination.__wrapped__)
    pipeline_factory = dlt.pipeline
    monkeypatch.setattr(
        dlt,
        "pipeline",
        lambda **kw: pipeline_factory(pipelines_dir=str(tmp_path / "pipelines"), **kw),
    )

    def source(name, rows, tag="notion", declares=None, key="id"):
        hints = {"write_disposition": declares} if declares else {}

        @dlt.resource(name=name, primary_key=key, **hints)
        def documents():
            yield from rows

        resource = documents()
        setattr(resource, DOCUMENT_SOURCE_ATTR, tag)
        setattr(resource, PIPELINE_SCOPE_ATTR, name)
        return resource

    async def run(name, rows, tag="notion", write_disposition="merge", declares=None, key="id"):
        return await ingest.ingest_dlt_source(
            source(name, rows, tag, declares, key),
            "brain",
            BRAIN_DATASET_ID,
            primary_key="id",
            write_disposition=write_disposition,
            max_rows_per_table=0,
        )

    run.source = source
    return run
