"""Journey: a dataset's status is honest from the moment remember() answers.

In the background, remember() answers before its add and its cognify have run. A
client that polls the dataset right away must see both in progress, not the
outcome of the runs before them, and the run id it was handed must be the run
that builds the memory. A remember that fails before its cognify is reached, or
whose process dies, must leave the dataset neither in progress nor done.
"""

from __future__ import annotations

import importlib
from uuid import UUID

import pytest
from sqlalchemy import select

import cognee
from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.pipelines import run_ownership
from cognee.modules.pipelines.models import PipelineRun, PipelineRunStatus
from cognee.modules.pipelines.operations.reserve_pipeline_run import reserve_pipeline_run
from cognee.shared.pipeline_names import ADD_PIPELINE_NAME, COGNIFY_PIPELINE_NAME
from cognee.tests.journeys import _support

DATASET = "journey_background_status"

DOC_A = (
    "Title: Saltmarsh Signal Tower\n\nThe Saltmarsh Signal Tower was rebuilt by engineer "
    "Imogen Rask and flashes amber at low tide."
)
DOC_B = (
    "Title: Kittiwake Ferry\n\nThe Kittiwake Ferry is piloted by Tobias Lund and docks beside "
    "the signal tower."
)
DOC_C = (
    "Title: Harrow Lane Bakery\n\nThe Harrow Lane Bakery is run by Odile Marchetti and bakes "
    "rye for the ferry crew."
)

STARTED = PipelineRunStatus.DATASET_PROCESSING_STARTED
COMPLETED = PipelineRunStatus.DATASET_PROCESSING_COMPLETED
ERRORED = PipelineRunStatus.DATASET_PROCESSING_ERRORED


async def _statuses(dataset_id: UUID) -> dict:
    """The dataset's status per pipeline, as a status poll reads it."""
    statuses = await cognee.datasets.get_status(
        [dataset_id], [ADD_PIPELINE_NAME, COGNIFY_PIPELINE_NAME]
    )
    return dict(statuses.get(str(dataset_id)) or {})


async def _run_rows(dataset_id: UUID, pipeline_name: str) -> list[PipelineRun]:
    async with get_relational_engine().get_async_session() as session:
        rows = await session.execute(
            select(PipelineRun)
            .where(PipelineRun.dataset_id == dataset_id)
            .where(PipelineRun.pipeline_name == pipeline_name)
            .order_by(PipelineRun.created_at)
        )
        return list(rows.scalars().all())


def _held_markers(rows: list[PipelineRun]) -> list[str]:
    """The ownership markers of ``rows`` still on disk: a finished run leaves none."""
    tokens = {(row.run_info or {}).get("recovery_lock") for row in rows} - {None}
    return [token for token in tokens if run_ownership._lock_path(token).exists()]


async def _remember_first_document() -> UUID:
    first = await cognee.remember(DOC_A, dataset_name=DATASET, self_improvement=False)
    assert first.status == "completed", first
    dataset_id = UUID(str(first.dataset_id))
    assert await _statuses(dataset_id) == {
        ADD_PIPELINE_NAME: COMPLETED,
        COGNIFY_PIPELINE_NAME: COMPLETED,
    }
    return dataset_id


@pytest.mark.journey
@pytest.mark.asyncio
async def test_a_background_remember_shows_its_runs_in_progress_from_its_answer(
    clean_env, default_user
):
    dataset_id = await _remember_first_document()

    result = await cognee.remember(
        DOC_B, dataset_name=DATASET, run_in_background=True, self_improvement=False
    )

    # The answer comes before anything ran, and the status already says so: the
    # previous remember's completed runs are not this one's state.
    assert result.status == "running"
    assert result.dataset_id == str(dataset_id)
    run_id = result.pipeline_run_id
    assert run_id is not None, "a background remember must hand out its run id at once"
    assert await _statuses(dataset_id) == {
        ADD_PIPELINE_NAME: STARTED,
        COGNIFY_PIPELINE_NAME: STARTED,
    }

    await result

    assert result.status == "completed", result
    assert result.pipeline_run_id == run_id
    assert await _statuses(dataset_id) == {
        ADD_PIPELINE_NAME: COMPLETED,
        COGNIFY_PIPELINE_NAME: COMPLETED,
    }
    assert (await _support.snapshot_dataset(dataset_id, default_user)).data_rows == 2

    # The run the caller was handed is the one that built the memory: reserved, started
    # when the pipeline reached it, completed, all under the one id.
    for pipeline_name in (ADD_PIPELINE_NAME, COGNIFY_PIPELINE_NAME):
        rows = await _run_rows(dataset_id, pipeline_name)
        this_remember = rows[-3:]
        assert [row.status for row in this_remember] == [STARTED, STARTED, COMPLETED], (
            pipeline_name,
            [(row.pipeline_run_id, row.status) for row in rows],
        )
        assert len({row.pipeline_run_id for row in this_remember}) == 1
        assert _held_markers(rows) == []
    assert str(rows[-1].pipeline_run_id) == run_id


@pytest.mark.journey
@pytest.mark.asyncio
async def test_a_remember_that_fails_before_its_runs_start_closes_them(
    clean_env, default_user, monkeypatch
):
    dataset_id = await _remember_first_document()
    add_module = importlib.import_module("cognee.api.v1.add.add")

    async def refuse(*args, **kwargs):
        raise ValueError("refused before the add pipeline started")

    with monkeypatch.context() as patched:
        # add() fails ahead of its pipeline, so neither reserved run is ever reached.
        patched.setattr(add_module, "refuse_changed_existing_documents", refuse)
        result = await cognee.remember(
            DOC_B, dataset_name=DATASET, run_in_background=True, self_improvement=False
        )
        run_id = result.pipeline_run_id
        assert await _statuses(dataset_id) == {
            ADD_PIPELINE_NAME: STARTED,
            COGNIFY_PIPELINE_NAME: STARTED,
        }
        await result

    # The failure is on the result and on the dataset: neither run stays in
    # progress, and neither reads as the completed runs before them.
    assert result.status == "errored"
    assert "refused before the add pipeline started" in (result.error or "")
    assert await _statuses(dataset_id) == {
        ADD_PIPELINE_NAME: ERRORED,
        COGNIFY_PIPELINE_NAME: ERRORED,
    }
    for pipeline_name in (ADD_PIPELINE_NAME, COGNIFY_PIPELINE_NAME):
        rows = await _run_rows(dataset_id, pipeline_name)
        # Reserved, never started by a pipeline, closed as not started, with the failure.
        assert [row.status for row in rows[-2:]] == [STARTED, ERRORED]
        assert rows[-1].error_class == "PipelineRunNotStartedError"
        assert (
            f"{pipeline_name} did not start: ValueError: refused before the add pipeline started"
            in rows[-1].error_message
        )
        assert rows[-1].pipeline_run_id == rows[-2].pipeline_run_id
        assert _held_markers(rows) == []
    cognify_rows = await _run_rows(dataset_id, COGNIFY_PIPELINE_NAME)
    assert str(cognify_rows[-1].pipeline_run_id) == run_id
    # Nothing of the refused document was stored.
    assert (await _support.snapshot_dataset(dataset_id, default_user)).data_rows == 1

    # The dataset is not stuck: the next remember runs and reports as usual.
    retry = await cognee.remember(DOC_C, dataset_name=DATASET, self_improvement=False)
    assert retry.status == "completed", retry
    assert await _statuses(dataset_id) == {
        ADD_PIPELINE_NAME: COMPLETED,
        COGNIFY_PIPELINE_NAME: COMPLETED,
    }
    assert (await _support.snapshot_dataset(dataset_id, default_user)).data_rows == 2


@pytest.mark.journey
@pytest.mark.asyncio
async def test_a_run_reserved_by_a_process_that_died_is_closed_by_recovery(
    clean_env, default_user, monkeypatch
):
    dataset_id = await _remember_first_document()
    built = await _support.snapshot_dataset(dataset_id, default_user)
    recovery = importlib.import_module("cognee.modules.cognify.recovery")
    monkeypatch.setattr(recovery, "STALE_RUN_MIN_AGE_SECONDS", 0)

    reserved = await reserve_pipeline_run(COGNIFY_PIPELINE_NAME, dataset_id, default_user)
    assert (await _statuses(dataset_id))[COGNIFY_PIPELINE_NAME] == STARTED

    # While the process that reserved the run lives, the run is not recovery's to close.
    await recovery.recover_stale_pipeline_runs_on_startup()
    assert (await _statuses(dataset_id))[COGNIFY_PIPELINE_NAME] == STARTED

    # The process dies before cognify is reached: the OS frees its lock and
    # nothing closes the run.
    run_ownership.release_run_ownership(reserved.ownership)
    await recovery.recover_stale_pipeline_runs_on_startup()

    assert (await _statuses(dataset_id))[COGNIFY_PIPELINE_NAME] == ERRORED
    rows = [
        row
        for row in await _run_rows(dataset_id, COGNIFY_PIPELINE_NAME)
        if row.pipeline_run_id == reserved.pipeline_run_id
    ]
    assert [row.status for row in rows] == [STARTED, ERRORED]
    assert rows[-1].error_class == "AbandonedPipelineRunError"
    assert _held_markers(rows) == []
    # The run had written nothing, so closing it removed nothing the dataset held.
    assert await _support.snapshot_dataset(dataset_id, default_user) == built


@pytest.mark.journey
@pytest.mark.asyncio
async def test_a_run_that_waited_behind_another_is_the_newest_row_once_it_starts(
    clean_env, default_user
):
    """Status is per dataset, so a reserved run that waits while another run finishes
    is hidden behind that run's outcome. Once its own pipeline starts it must show
    again: it records its start under the reserved id, newer than the other's end."""
    dataset_id = await _remember_first_document()
    reserved = await reserve_pipeline_run(COGNIFY_PIPELINE_NAME, dataset_id, default_user)

    # Another remember on the dataset runs to its end while the reserved run waits.
    other = await cognee.remember(DOC_B, dataset_name=DATASET, self_improvement=False)
    assert other.status == "completed", other
    other_end = (await _run_rows(dataset_id, COGNIFY_PIPELINE_NAME))[-1]
    assert other_end.status == COMPLETED
    assert str(other_end.pipeline_run_id) == other.pipeline_run_id

    await cognee.cognify(datasets=[dataset_id], user=default_user, reserved_run=reserved)

    rows = [
        row
        for row in await _run_rows(dataset_id, COGNIFY_PIPELINE_NAME)
        if row.pipeline_run_id == reserved.pipeline_run_id
    ]
    assert [row.status for row in rows] == [STARTED, STARTED, COMPLETED]
    reserved_start, own_start, _end = rows
    assert reserved_start.created_at < other_end.created_at < own_start.created_at
    assert _held_markers(rows) == []
