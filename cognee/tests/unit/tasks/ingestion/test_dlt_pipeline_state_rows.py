"""SDK-1465: dlt adds a ``_dlt_pipeline_state`` row per state-changing load and never
deletes one, so the table grew with every sync. After a load cognee deletes the rows older
than the one dlt restores from, the one of the newest completed load."""

import shutil
import sqlite3

import pytest

from cognee.tasks.ingestion.dlt_utils import DOCUMENT_SOURCE_ATTR, PIPELINE_SCOPE_ATTR
from cognee.tests.unit.tasks.ingestion.conftest import BRAIN_DATASET_ID, ingest


def _cursor_source(cursor: str, seen: list | None = None):
    """A document source that keeps ``cursor`` in its dlt state, as an incremental one does."""
    import dlt

    @dlt.resource(name="docs", primary_key="id", write_disposition="merge")
    def documents():
        state = dlt.current.resource_state()
        if seen is not None:
            seen.append(state.get("cursor"))
        state["cursor"] = cursor
        yield {"id": cursor, "title": "Plan", "content": f"Version {cursor}."}

    resource = documents()
    setattr(resource, DOCUMENT_SOURCE_ATTR, "notion")
    setattr(resource, PIPELINE_SCOPE_ATTR, "docs")
    return resource


async def _sync(cursor: str, seen: list | None = None):
    return await ingest.ingest_dlt_source(
        _cursor_source(cursor, seen),
        "brain",
        BRAIN_DATASET_ID,
        primary_key="id",
        write_disposition="merge",
        max_rows_per_table=0,
    )


def _state_rows(staging_dir) -> list[tuple[str, int]]:
    """``(pipeline_name, rows)`` of the state table of the ``brain`` dataset."""
    (dataset,) = staging_dir.glob("dlt_database_*__brain")
    with sqlite3.connect(dataset) as connection:
        return connection.execute(
            "SELECT pipeline_name, COUNT(*) FROM _dlt_pipeline_state GROUP BY pipeline_name"
        ).fetchall()


@pytest.mark.asyncio
async def test_a_pipeline_keeps_one_state_row_however_often_it_runs(staging, tmp_path):
    for cursor in ("1", "2", "3"):
        await _sync(cursor)

    assert [count for _, count in _state_rows(tmp_path)] == [1]


@pytest.mark.asyncio
async def test_a_worker_without_a_local_copy_restores_the_last_cursor(staging, tmp_path):
    """The row kept is the one dlt restores from: a pod that lost its pipeline directory
    continues from the last cursor, not from the start."""
    for cursor in ("1", "2"):
        await _sync(cursor)
    shutil.rmtree(tmp_path / "pipelines")
    seen: list = []

    await _sync("3", seen)

    assert seen == ["2"]


@pytest.mark.asyncio
async def test_another_pipelines_state_row_is_left_alone(staging, tmp_path):
    """Staging is shared by the sources of a dataset: one pipeline's load prunes its own rows."""
    await staging("notes", [{"id": "1", "title": "Note", "content": "Kept."}])
    for cursor in ("1", "2"):
        await _sync(cursor)

    assert sorted(count for _, count in _state_rows(tmp_path)) == [1, 1]


@pytest.mark.asyncio
async def test_the_state_row_of_a_load_still_running_is_kept(staging, tmp_path):
    """Another worker's load writes its state row before it marks the load complete: that
    row is the cursor the worker reached, and it is newer than the one dlt restores now."""
    await _sync("1")
    (dataset,) = tmp_path.glob("dlt_database_*__brain")
    with sqlite3.connect(dataset) as connection:
        connection.execute(
            "INSERT INTO _dlt_pipeline_state (version, engine_version, pipeline_name, state, "
            "created_at, _dlt_load_id, _dlt_id) SELECT version + 100, engine_version, "
            "pipeline_name, state, created_at, '9999999999.0', 'still-running' "
            "FROM _dlt_pipeline_state"
        )

    await _sync("2")

    with sqlite3.connect(dataset) as connection:
        load_ids = [
            load_id
            for (load_id,) in connection.execute(
                "SELECT _dlt_load_id FROM _dlt_pipeline_state ORDER BY _dlt_load_id"
            )
        ]
    assert len(load_ids) == 2
    assert load_ids[-1] == "9999999999.0"


@pytest.mark.asyncio
async def test_a_load_with_a_failed_job_keeps_the_state_rows_it_had(staging, tmp_path, monkeypatch):
    """The rows are deleted once the load is known to be good, not before."""
    await _sync("1")
    pruned = []
    monkeypatch.setattr(ingest, "_prune_pipeline_state", pruned.append)

    class _Job:
        failed_message = "rejected"

        class job_file_info:
            table_name = "docs"

    class _Package:
        jobs = {"failed_jobs": [_Job()], "completed_jobs": []}

    class _LoadInfo:
        load_packages = [_Package()]

    async def rejected(pipeline, dlt_source, run_kwargs):
        return _LoadInfo()

    monkeypatch.setattr(ingest, "_run_walk", rejected)

    with pytest.raises(ingest.DLTIngestionError, match="failed job"):
        await _sync("2")

    assert pruned == []


@pytest.mark.asyncio
async def test_a_load_that_stages_nothing_is_not_an_error(staging, tmp_path):
    rows = await staging("docs", [])

    assert list(rows) == []
