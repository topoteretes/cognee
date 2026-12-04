"""Cancelling a background pipeline run stops the task that drives it.

The run holds its dataset lock until it ends, so a cancel must never wait on that
lock (the FR-0027 hang); it cancels the driving task, and the run's own error path
rolls back and records it as cancelled.
"""

import asyncio
import importlib
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from cognee.infrastructure.locks import get_dataset_lock
from cognee.modules.pipelines.exceptions import CancelledPipelineRunError
from cognee.modules.pipelines.layers import pipeline_execution_mode
from cognee.modules.pipelines.layers.pipeline_execution_mode import (
    run_pipeline_as_background_process,
)
from cognee.modules.pipelines.run_cancellation import (
    is_cancel_requested,
    registered_run,
    request_cancel,
)
from cognee.modules.pipelines.tasks.task import Task

run_tasks_module = importlib.import_module("cognee.modules.pipelines.operations.run_tasks")


@pytest.mark.asyncio
async def test_request_cancel_cancels_only_the_registered_run():
    dataset_id, run_id = uuid4(), uuid4()
    task = asyncio.create_task(asyncio.Event().wait())

    assert request_cancel(dataset_id, run_id) is False
    with registered_run(dataset_id, run_id, task):
        assert request_cancel(dataset_id, uuid4()) is False, "another run id is not cancelled"
        assert not is_cancel_requested(dataset_id)
        assert request_cancel(dataset_id, run_id) is True
        assert is_cancel_requested(dataset_id)
        await asyncio.gather(task, return_exceptions=True)
        assert task.cancelled()

    assert not is_cancel_requested(dataset_id), "the entry is removed when the run ends"
    assert request_cancel(dataset_id, run_id) is False


class _RunInfo(SimpleNamespace):
    pass


@pytest.mark.asyncio
async def test_cancel_stops_one_dataset_while_its_lock_is_held_and_the_next_dataset_runs(
    monkeypatch,
):
    pushed = []
    monkeypatch.setattr(
        pipeline_execution_mode, "push_to_queue", lambda run_id, info: pushed.append(info)
    )
    first, second = uuid4(), uuid4()
    run_ids = {first: uuid4(), second: uuid4()}
    first_running = asyncio.Event()
    torn_down = []

    async def pipeline(datasets):
        # Like run_pipeline_per_dataset: the dataset lock is held for the whole run.
        async with await get_dataset_lock(datasets):
            yield _RunInfo(dataset_id=datasets, pipeline_run_id=run_ids[datasets], payload=None)
            try:
                if datasets == first:
                    first_running.set()
                    await asyncio.Event().wait()
                yield _RunInfo(dataset_id=datasets, pipeline_run_id=run_ids[datasets], done=True)
            except asyncio.CancelledError:
                torn_down.append(datasets)
                raise

    await run_pipeline_as_background_process(pipeline, datasets=[first, second])
    background = next(iter(pipeline_execution_mode._BACKGROUND_PIPELINE_TASKS))
    await asyncio.wait_for(first_running.wait(), timeout=10)
    assert (await get_dataset_lock(first)).locked()

    assert request_cancel(first, run_ids[first]) is True
    await asyncio.wait_for(background, timeout=10)

    assert torn_down == [first]
    assert not (await get_dataset_lock(first)).locked(), "the cancelled run released its lock"
    assert [info.dataset_id for info in pushed if getattr(info, "done", False)] == [second]


@pytest.mark.asyncio
async def test_shutdown_still_cancels_the_run_being_driven(monkeypatch):
    monkeypatch.setattr(pipeline_execution_mode, "push_to_queue", lambda *args: None)
    dataset_id, run_id = uuid4(), uuid4()
    running = asyncio.Event()
    torn_down = asyncio.Event()

    async def pipeline(datasets):
        yield _RunInfo(dataset_id=datasets, pipeline_run_id=run_id, payload=None)
        try:
            running.set()
            await asyncio.Event().wait()
            yield _RunInfo(dataset_id=datasets, pipeline_run_id=run_id)  # pragma: no cover
        except asyncio.CancelledError:
            torn_down.set()
            raise

    await run_pipeline_as_background_process(pipeline, datasets=[dataset_id])
    background = next(iter(pipeline_execution_mode._BACKGROUND_PIPELINE_TASKS))
    await asyncio.wait_for(running.wait(), timeout=10)

    background.cancel()
    await asyncio.gather(background, return_exceptions=True)

    assert background.cancelled()
    assert torn_down.is_set()
    assert not is_cancel_requested(dataset_id)


class _FakeSession:
    def __init__(self, dataset):
        self._dataset = dataset

    async def get(self, _model, _dataset_id):
        return self._dataset

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False


@asynccontextmanager
async def _no_op_context(*_args, **_kwargs):
    yield


@pytest.fixture
def blocking_run(monkeypatch):
    """A run_tasks run whose item blocks until cancelled, and what its teardown wrote."""
    dataset = SimpleNamespace(id=uuid4(), name="ds", owner_id=uuid4())
    user = SimpleNamespace(id=uuid4(), tenant_id=None)
    run_id = uuid4()
    item_started = asyncio.Event()
    log_error = AsyncMock()
    rollback = AsyncMock()

    async def item(*_args, **_kwargs):
        item_started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(
        run_tasks_module,
        "get_relational_engine",
        lambda: SimpleNamespace(get_async_session=lambda: _FakeSession(dataset)),
    )
    monkeypatch.setattr(
        run_tasks_module,
        "get_graph_engine",
        AsyncMock(return_value=SimpleNamespace(needs_push_to_s3=lambda: False)),
    )
    monkeypatch.setattr(run_tasks_module, "set_database_global_context_variables", _no_op_context)
    monkeypatch.setattr(
        run_tasks_module,
        "log_pipeline_run_start",
        AsyncMock(return_value=SimpleNamespace(pipeline_run_id=run_id)),
    )
    monkeypatch.setattr(run_tasks_module, "log_pipeline_run_error", log_error)
    monkeypatch.setattr(run_tasks_module, "log_pipeline_run_progress", AsyncMock())
    monkeypatch.setattr(run_tasks_module, "run_tasks_data_item", item)
    monkeypatch.setattr(run_tasks_module, "send_telemetry", lambda *args, **kwargs: None)

    async def drive():
        async for _ in run_tasks_module.run_tasks(
            [Task(lambda x: x)], dataset.id, [1], user, rollback_handler=rollback
        ):
            pass

    return SimpleNamespace(
        dataset=dataset,
        run_id=run_id,
        item_started=item_started,
        log_error=log_error,
        rollback=rollback,
        drive=drive,
    )


@pytest.mark.asyncio
async def test_a_cancelled_run_rolls_back_and_records_the_cancel(blocking_run):
    run = blocking_run
    task = asyncio.create_task(run.drive())
    with registered_run(run.dataset.id, run.run_id, task):
        await asyncio.wait_for(run.item_started.wait(), timeout=10)
        assert request_cancel(run.dataset.id, run.run_id)
        await asyncio.gather(task, return_exceptions=True)

    assert task.cancelled()
    run.rollback.assert_awaited_once()
    assert isinstance(run.rollback.await_args.kwargs["error"], asyncio.CancelledError)
    run.log_error.assert_awaited_once()
    assert isinstance(run.log_error.await_args.args[4], CancelledPipelineRunError)


@pytest.mark.asyncio
async def test_a_run_cancelled_without_a_request_keeps_recording_the_interruption(blocking_run):
    run = blocking_run
    task = asyncio.create_task(run.drive())
    await asyncio.wait_for(run.item_started.wait(), timeout=10)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    run.log_error.assert_awaited_once()
    assert isinstance(run.log_error.await_args.args[4], asyncio.CancelledError)


@pytest.mark.asyncio
async def test_repeated_cancel_does_not_interrupt_rollback(blocking_run):
    run = blocking_run
    rolling_back = asyncio.Event()
    release = asyncio.Event()

    async def rollback(**_kwargs):
        rolling_back.set()
        await release.wait()

    run.rollback.side_effect = rollback
    task = asyncio.create_task(run.drive())
    with registered_run(run.dataset.id, run.run_id, task):
        await asyncio.wait_for(run.item_started.wait(), timeout=10)
        assert request_cancel(run.dataset.id, run.run_id)
        await asyncio.wait_for(rolling_back.wait(), timeout=10)
        assert request_cancel(run.dataset.id, run.run_id)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not task.done(), "a second request must not cancel the rollback"
        release.set()
        await asyncio.gather(task, return_exceptions=True)

    run.log_error.assert_awaited_once()
    assert isinstance(run.log_error.await_args.args[4], CancelledPipelineRunError)


@pytest.mark.asyncio
async def test_immediate_cancel_closes_the_primed_generator_with_its_cancel_reason(monkeypatch):
    monkeypatch.setattr(pipeline_execution_mode, "push_to_queue", lambda *args: None)
    dataset_id, run_id = uuid4(), uuid4()
    closed = []

    async def pipeline(datasets):
        async with await get_dataset_lock(datasets):
            try:
                yield _RunInfo(dataset_id=datasets, pipeline_run_id=run_id, payload=None)
                await asyncio.Event().wait()
            finally:
                closed.append(is_cancel_requested(datasets))

    await run_pipeline_as_background_process(pipeline, datasets=[dataset_id])
    background = next(iter(pipeline_execution_mode._BACKGROUND_PIPELINE_TASKS))
    assert request_cancel(dataset_id, run_id)
    await asyncio.wait_for(background, timeout=10)
    assert closed == [True]
    assert not (await get_dataset_lock(dataset_id)).locked()


@pytest.mark.asyncio
async def test_shutdown_does_not_cancel_an_already_requested_rollback_again(monkeypatch):
    monkeypatch.setattr(pipeline_execution_mode, "push_to_queue", lambda *args: None)
    dataset_id, run_id = uuid4(), uuid4()
    running, rolling_back, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    rolled_back = []

    async def pipeline(datasets):
        yield _RunInfo(dataset_id=datasets, pipeline_run_id=run_id, payload=None)
        try:
            running.set()
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            rolling_back.set()
            await release.wait()
            rolled_back.append(True)
            raise

    await run_pipeline_as_background_process(pipeline, datasets=[dataset_id])
    background = next(iter(pipeline_execution_mode._BACKGROUND_PIPELINE_TASKS))
    await asyncio.wait_for(running.wait(), timeout=10)
    assert request_cancel(dataset_id, run_id)
    await asyncio.wait_for(rolling_back.wait(), timeout=10)
    background.cancel()
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(background, return_exceptions=True)
    assert rolled_back == [True]
    assert background.cancelled()
