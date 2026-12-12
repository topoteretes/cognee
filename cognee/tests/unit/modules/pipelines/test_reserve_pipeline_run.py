"""A run recorded as started before its pipeline begins (``reserve_pipeline_run``).

The reservation is the run's STARTED row and its ownership lock. A pipeline
continues it instead of starting a run of its own; one no pipeline continued is
closed with what stopped it.
"""

import importlib
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cognee.modules.pipelines import run_ownership as ownership
from cognee.modules.pipelines.exceptions import PipelineRunNotStartedError
from cognee.modules.pipelines.models.PipelineRunInfo import (
    PipelineRunCompleted,
    PipelineRunStarted,
)
from cognee.modules.pipelines.utils import generate_pipeline_id

reserve_module = importlib.import_module("cognee.modules.pipelines.operations.reserve_pipeline_run")
run_tasks_module = importlib.import_module("cognee.modules.pipelines.operations.run_tasks")

PIPELINE = "cognify_pipeline"


@pytest.fixture(autouse=True)
def system_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(
        ownership, "get_base_config", lambda: SimpleNamespace(system_root_directory=str(tmp_path))
    )


@pytest.fixture
def run_rows(monkeypatch):
    """The run rows a reservation writes, recorded instead of stored."""
    rows = []

    async def log_start(pipeline_id, pipeline_name, dataset_id, *, user=None, recovery_token=None):
        row = SimpleNamespace(
            status="started",
            pipeline_run_id=uuid4(),
            pipeline_id=pipeline_id,
            pipeline_name=pipeline_name,
            dataset_id=dataset_id,
            started_at="reserved-at",
            run_info={"recovery_lock": recovery_token},
        )
        rows.append(row)
        return row

    async def log_error(pipeline_run_id, pipeline_id, pipeline_name, dataset_id, error, **kwargs):
        rows.append(
            SimpleNamespace(
                status="errored",
                pipeline_run_id=pipeline_run_id,
                pipeline_id=pipeline_id,
                pipeline_name=pipeline_name,
                dataset_id=dataset_id,
                error=error,
                started_at=kwargs.get("started_at"),
            )
        )

    monkeypatch.setattr(reserve_module, "log_pipeline_run_start", log_start)
    monkeypatch.setattr(reserve_module, "log_pipeline_run_error", log_error)
    return rows


def _user():
    return SimpleNamespace(id=uuid4(), tenant_id=None)


def _marker(reserved):
    return ownership._lock_path(reserved.ownership.token)


@pytest.mark.asyncio
async def test_a_reserved_run_is_recorded_as_started_and_its_lock_is_held(run_rows):
    user, dataset_id = _user(), uuid4()

    reserved = await reserve_module.reserve_pipeline_run(PIPELINE, dataset_id, user)

    (row,) = run_rows
    assert row.status == "started"
    assert (row.pipeline_name, row.dataset_id) == (PIPELINE, dataset_id)
    assert row.pipeline_id == generate_pipeline_id(user.id, dataset_id, PIPELINE)
    assert reserved.pipeline_run_id == row.pipeline_run_id
    assert not reserved.continued
    # Recovery cannot claim the run while its reserver lives: the row names the held lock.
    with ownership.claim_run_ownership(row) as claim:
        assert claim is None


@pytest.mark.asyncio
async def test_a_run_no_pipeline_continued_is_closed_with_what_stopped_it(run_rows):
    reserved = await reserve_module.reserve_pipeline_run(PIPELINE, uuid4(), _user())
    failure = RuntimeError("add failed before cognify was reached")

    await reserve_module.fail_unstarted_runs([reserved], failure)

    started, errored = run_rows
    assert errored.status == "errored"
    assert errored.pipeline_run_id == started.pipeline_run_id
    # The row names the run as not started and carries the cause, so it does not read
    # as a failure of the pipeline itself.
    assert isinstance(errored.error, PipelineRunNotStartedError)
    assert f"{PIPELINE} did not start: RuntimeError: add failed before cognify was reached" in str(
        errored.error
    )
    assert errored.started_at == "reserved-at"
    # Closed: the lock is released and its marker removed, so nothing is left to recover.
    assert not _marker(reserved).exists()

    # Closing again writes no second row.
    await reserve_module.fail_unstarted_runs([reserved], failure)
    assert len(run_rows) == 2


@pytest.mark.asyncio
async def test_a_continued_run_is_left_to_its_pipeline(run_rows):
    user, dataset_id = _user(), uuid4()
    reserved = await reserve_module.reserve_pipeline_run(PIPELINE, dataset_id, user)

    reserved.require_pipeline(generate_pipeline_id(user.id, dataset_id, PIPELINE))
    reserved.continued = True  # what the pipeline sets once it recorded its start
    await reserve_module.fail_unstarted_runs([reserved], RuntimeError("a later step failed"))

    assert [row.status for row in run_rows] == ["started"]
    # Still the pipeline's lock to release.
    with ownership.claim_run_ownership(run_rows[0]) as claim:
        assert claim is None
    ownership.release_run_ownership(reserved.ownership)


@pytest.mark.asyncio
async def test_only_the_pipeline_dataset_and_user_it_was_reserved_for_continue_a_run(run_rows):
    user, dataset_id = _user(), uuid4()
    reserved = await reserve_module.reserve_pipeline_run(PIPELINE, dataset_id, user)

    for other in (
        generate_pipeline_id(user.id, dataset_id, "add_pipeline"),
        generate_pipeline_id(user.id, uuid4(), PIPELINE),
        generate_pipeline_id(uuid4(), dataset_id, PIPELINE),
    ):
        with pytest.raises(ValueError, match="cannot continue it"):
            reserved.require_pipeline(other)

    its_own = generate_pipeline_id(user.id, dataset_id, PIPELINE)
    reserved.require_pipeline(its_own)
    reserved.continued = True
    with pytest.raises(ValueError, match="already continued"):
        reserved.require_pipeline(its_own)
    ownership.release_run_ownership(reserved.ownership)


@pytest.mark.asyncio
async def test_a_reserved_run_refuses_a_call_over_any_other_dataset(run_rows):
    dataset_id = uuid4()
    reserved = await reserve_module.reserve_pipeline_run(PIPELINE, dataset_id, _user())
    its_dataset, another = SimpleNamespace(id=dataset_id), SimpleNamespace(id=uuid4())

    reserved.require_only_dataset([its_dataset])
    for datasets in ([another], [its_dataset, another], []):
        with pytest.raises(ValueError, match="is reserved for dataset"):
            reserved.require_only_dataset(datasets)
    await reserve_module.fail_unstarted_runs([reserved], RuntimeError("test over"))


@pytest.mark.asyncio
async def test_a_start_row_that_cannot_be_written_leaves_no_marker(monkeypatch, tmp_path):
    async def failing_start(*args, **kwargs):
        raise OSError("database unreachable")

    monkeypatch.setattr(reserve_module, "log_pipeline_run_start", failing_start)

    with pytest.raises(OSError, match="database unreachable"):
        await reserve_module.reserve_pipeline_run(PIPELINE, uuid4(), _user())

    assert list((tmp_path / "pipeline_run_locks").iterdir()) == []


def test_ownership_taken_ahead_is_held_until_it_is_released():
    owner = ownership.take_run_ownership()
    run = SimpleNamespace(run_info={"recovery_lock": owner.token})
    with ownership.claim_run_ownership(run) as claim:
        assert claim is None

    # A pipeline that continues the run holds the same ownership, not a new one.
    with ownership.pipeline_run_ownership(owner) as held:
        assert held is owner
        with ownership.claim_run_ownership(run) as claim:
            assert claim is None
        held.closed = True

    assert not ownership._lock_path(owner.token).exists()
    # Releasing again is a no-op.
    ownership.release_run_ownership(owner)


def test_a_run_closed_after_its_lock_was_released_still_loses_its_marker():
    """A pipeline that fails to record its start releases the lock; the reserver then
    closes the run, and the marker must not outlive it."""
    owner = ownership.take_run_ownership()
    with ownership.pipeline_run_ownership(owner):
        pass
    assert ownership._lock_path(owner.token).exists()

    owner.closed = True
    ownership.release_run_ownership(owner)

    assert not ownership._lock_path(owner.token).exists()


@pytest.mark.asyncio
async def test_a_pipeline_continues_the_reserved_run_instead_of_starting_one(
    monkeypatch, runner_plumbing, run_rows
):
    dataset = SimpleNamespace(id=uuid4(), name="ds", owner_id=uuid4())
    user = _user()
    logs = runner_plumbing(run_tasks_module, dataset)
    monkeypatch.setattr(run_tasks_module, "validate_pipeline_tasks", lambda tasks: None)

    async def item_done(*args, **kwargs):
        return {"run_info": "ok"}

    monkeypatch.setattr(run_tasks_module, "run_tasks_data_item", item_done)
    reserved = await reserve_module.reserve_pipeline_run(PIPELINE, dataset.id, user)
    logs.start.side_effect = lambda *args, pipeline_run_id=None, **kwargs: SimpleNamespace(
        pipeline_run_id=pipeline_run_id or uuid4(), started_at="started-at"
    )

    events = [
        event
        async for event in run_tasks_module.run_tasks(
            tasks=["TASKS"],
            dataset_id=dataset.id,
            data=["item"],
            user=user,
            pipeline_name=PIPELINE,
            reserved_run=reserved,
        )
    ]

    started, completed = events
    assert isinstance(started, PipelineRunStarted) and isinstance(completed, PipelineRunCompleted)
    # One run: its start is recorded under the reserved id and the reserved lock, so the
    # row is the dataset's newest again, and the terminal row closes that same run.
    assert started.pipeline_run_id == completed.pipeline_run_id == reserved.pipeline_run_id
    logs.start.assert_awaited_once()
    assert logs.start.await_args.kwargs["pipeline_run_id"] == reserved.pipeline_run_id
    assert logs.start.await_args.kwargs["recovery_token"] == reserved.ownership.token
    logs.complete.assert_awaited_once()
    assert logs.complete.await_args.args[0] == reserved.pipeline_run_id
    assert logs.complete.await_args.kwargs["started_at"] == "started-at"
    assert reserved.continued
    # The pipeline released the reserved lock and removed the completed run's marker.
    assert not _marker(reserved).exists()


@pytest.mark.asyncio
async def test_a_run_reserved_for_another_pipeline_is_refused_and_stays_its_reservers(
    monkeypatch, runner_plumbing, run_rows
):
    dataset = SimpleNamespace(id=uuid4(), name="ds", owner_id=uuid4())
    user = _user()
    logs = runner_plumbing(run_tasks_module, dataset)
    reserved = await reserve_module.reserve_pipeline_run("add_pipeline", dataset.id, user)

    run = run_tasks_module.run_tasks(
        tasks=["TASKS"],
        dataset_id=dataset.id,
        data=["item"],
        user=user,
        pipeline_name=PIPELINE,
        reserved_run=reserved,
    )
    with pytest.raises(ValueError, match="cannot continue it"):
        await anext(run)

    logs.start.assert_not_awaited()
    assert not reserved.continued
    # Its lock is still held, so its reserver can close it.
    with ownership.claim_run_ownership(run_rows[0]) as claim:
        assert claim is None
    await reserve_module.fail_unstarted_runs([reserved], RuntimeError("refused"))
    assert [row.status for row in run_rows] == ["started", "errored"]
    assert not _marker(reserved).exists()
