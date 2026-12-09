"""Dataset status follows the latest run, not the newest row (FR-0012).

Startup recovery closes an abandoned run with an ERRORED row stamped at recovery
time but carrying the abandoned run's own ``started_at``. The latest-run query
must rank by run start so that row cannot mask a newer run that completed.

Runs against a real temporary SQLite database — no LLM, no network.
"""

import importlib
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
import pytest_asyncio

from cognee.infrastructure.databases.relational import Base
from cognee.infrastructure.databases.relational.create_relational_engine import (
    create_relational_engine,
)
from cognee.modules.pipelines.models.PipelineRun import PipelineRun, PipelineRunStatus
from cognee.modules.pipelines.operations.get_pipeline_status import get_pipeline_status

pipeline_run_methods = importlib.import_module(
    "cognee.modules.pipelines.methods.get_pipeline_run_by_dataset"
)
get_pipeline_run_by_dataset = pipeline_run_methods.get_pipeline_run_by_dataset

PIPELINE_NAME = "add_pipeline"
TWO_HOURS_AGO = datetime.now(timezone.utc) - timedelta(hours=2)


@pytest_asyncio.fixture
async def pipeline_runs_engine(tmp_path, monkeypatch):
    engine = create_relational_engine(
        db_path=str(tmp_path),
        db_name="latest_run_status_test.db",
        db_host="",
        db_port="",
        db_username="",
        db_password="",
        db_provider="sqlite",
    )

    async with engine.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all, tables=[PipelineRun.__table__])

    monkeypatch.setattr(pipeline_run_methods, "get_relational_engine", lambda: engine)

    yield engine

    await engine.engine.dispose()


_UNSET = object()


def _row(dataset_id, *, status, started_at, created_at, pipeline_run_id=_UNSET, **overrides):
    fields = {
        "pipeline_run_id": uuid4() if pipeline_run_id is _UNSET else pipeline_run_id,
        "pipeline_name": PIPELINE_NAME,
        "pipeline_id": uuid4(),
        "dataset_id": dataset_id,
        "status": status,
        "run_info": {},
        "created_at": created_at,
        "started_at": started_at,
    }
    fields.update(overrides)
    return PipelineRun(**fields)


async def _add_rows(engine, rows):
    async with engine.get_async_session() as session:
        session.add_all(rows)
        await session.commit()


@pytest.mark.asyncio
async def test_recovery_row_for_an_older_run_does_not_mask_a_newer_completed_run(
    pipeline_runs_engine,
):
    dataset_id = uuid4()
    abandoned_run_id = uuid4()
    completed_run_id = uuid4()

    await _add_rows(
        pipeline_runs_engine,
        [
            _row(
                dataset_id,
                status=PipelineRunStatus.DATASET_PROCESSING_STARTED,
                pipeline_run_id=abandoned_run_id,
                started_at=TWO_HOURS_AGO,
                created_at=TWO_HOURS_AGO,
            ),
            # Recovery closed the abandoned run at "now" but carried the old start.
            _row(
                dataset_id,
                status=PipelineRunStatus.DATASET_PROCESSING_ERRORED,
                pipeline_run_id=abandoned_run_id,
                started_at=TWO_HOURS_AGO,
                created_at=datetime.now(timezone.utc),
                error_class="AbandonedPipelineRunError",
            ),
            _row(
                dataset_id,
                status=PipelineRunStatus.DATASET_PROCESSING_STARTED,
                pipeline_run_id=completed_run_id,
                started_at=TWO_HOURS_AGO + timedelta(minutes=30),
                created_at=TWO_HOURS_AGO + timedelta(minutes=30),
            ),
            _row(
                dataset_id,
                status=PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
                pipeline_run_id=completed_run_id,
                started_at=TWO_HOURS_AGO + timedelta(minutes=30),
                created_at=TWO_HOURS_AGO + timedelta(minutes=40),
            ),
        ],
    )

    statuses = await get_pipeline_status([dataset_id], PIPELINE_NAME)
    assert statuses[str(dataset_id)] == PipelineRunStatus.DATASET_PROCESSING_COMPLETED

    latest_run = await get_pipeline_run_by_dataset(dataset_id, PIPELINE_NAME)
    assert latest_run.pipeline_run_id == completed_run_id


@pytest.mark.asyncio
async def test_latest_run_that_failed_still_reads_errored(pipeline_runs_engine):
    dataset_id = uuid4()
    completed_run_id = uuid4()
    failed_run_id = uuid4()

    await _add_rows(
        pipeline_runs_engine,
        [
            _row(
                dataset_id,
                status=PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
                pipeline_run_id=completed_run_id,
                started_at=TWO_HOURS_AGO,
                created_at=TWO_HOURS_AGO,
            ),
            _row(
                dataset_id,
                status=PipelineRunStatus.DATASET_PROCESSING_ERRORED,
                pipeline_run_id=failed_run_id,
                started_at=TWO_HOURS_AGO + timedelta(minutes=30),
                created_at=TWO_HOURS_AGO + timedelta(minutes=40),
                error_class="RuntimeError",
            ),
        ],
    )

    statuses = await get_pipeline_status([dataset_id], PIPELINE_NAME)
    assert statuses[str(dataset_id)] == PipelineRunStatus.DATASET_PROCESSING_ERRORED

    latest_run = await get_pipeline_run_by_dataset(dataset_id, PIPELINE_NAME)
    assert latest_run.pipeline_run_id == failed_run_id


@pytest.mark.asyncio
async def test_failed_status_can_include_typed_error_detail(pipeline_runs_engine):
    dataset_id = uuid4()
    await _add_rows(
        pipeline_runs_engine,
        [
            _row(
                dataset_id,
                status=PipelineRunStatus.DATASET_PROCESSING_ERRORED,
                started_at=TWO_HOURS_AGO,
                created_at=TWO_HOURS_AGO,
                error_class="LadybugGraphCapacityError",
                error_message=(
                    "Ladybug graph-store capacity exhausted for dataset "
                    "'git-repository-prose' (graph=100 bytes, "
                    "KUZU_BUFFER_POOL_SIZE=50 bytes)"
                ),
            )
        ],
    )

    statuses = await get_pipeline_status(
        [dataset_id],
        PIPELINE_NAME,
        include_error_detail=True,
    )

    assert statuses[str(dataset_id)] == {
        "status": PipelineRunStatus.DATASET_PROCESSING_ERRORED,
        "reason": "LadybugGraphCapacityError",
        "error": (
            "Ladybug graph-store capacity exhausted for dataset "
            "'git-repository-prose' (graph=100 bytes, KUZU_BUFFER_POOL_SIZE=50 bytes)"
        ),
    }


@pytest.mark.asyncio
async def test_newer_in_flight_run_outranks_an_older_completed_run(pipeline_runs_engine):
    dataset_id = uuid4()
    completed_run_id = uuid4()
    in_flight_run_id = uuid4()

    await _add_rows(
        pipeline_runs_engine,
        [
            _row(
                dataset_id,
                status=PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
                pipeline_run_id=completed_run_id,
                started_at=TWO_HOURS_AGO,
                created_at=TWO_HOURS_AGO,
            ),
            _row(
                dataset_id,
                status=PipelineRunStatus.DATASET_PROCESSING_STARTED,
                pipeline_run_id=in_flight_run_id,
                started_at=TWO_HOURS_AGO + timedelta(minutes=30),
                created_at=TWO_HOURS_AGO + timedelta(minutes=30),
            ),
        ],
    )

    statuses = await get_pipeline_status([dataset_id], PIPELINE_NAME)
    assert statuses[str(dataset_id)] == PipelineRunStatus.DATASET_PROCESSING_STARTED

    latest_run = await get_pipeline_run_by_dataset(dataset_id, PIPELINE_NAME)
    assert latest_run.pipeline_run_id == in_flight_run_id


@pytest.mark.asyncio
async def test_legacy_row_without_started_at_falls_back_to_created_at(pipeline_runs_engine):
    dataset_id = uuid4()
    completed_run_id = uuid4()

    await _add_rows(
        pipeline_runs_engine,
        [
            _row(
                dataset_id,
                status=PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
                pipeline_run_id=completed_run_id,
                started_at=TWO_HOURS_AGO,
                created_at=TWO_HOURS_AGO,
            ),
            _row(
                dataset_id,
                status=PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
                pipeline_run_id=None,
                started_at=None,
                created_at=TWO_HOURS_AGO + timedelta(minutes=30),
            ),
        ],
    )

    statuses = await get_pipeline_status([dataset_id], PIPELINE_NAME)
    assert statuses[str(dataset_id)] == PipelineRunStatus.DATASET_PROCESSING_COMPLETED

    latest_run = await get_pipeline_run_by_dataset(dataset_id, PIPELINE_NAME)
    assert latest_run.pipeline_run_id is None
