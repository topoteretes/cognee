"""Guards the strong-reference anchor for the background pipeline task.

``run_pipeline_as_background_process`` launches the rest of the run with
``asyncio.create_task``. The event loop keeps only a *weak* reference to a
task, so unless the task is anchored somewhere it can be garbage-collected
mid-flight, silently aborting the background run. The fix anchors it in the
module-level ``_BACKGROUND_PIPELINE_TASKS`` set and discards it on completion.
"""

import asyncio
import gc
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from cognee.modules.pipelines.layers import pipeline_execution_mode
from cognee.modules.pipelines.layers.pipeline_execution_mode import (
    run_pipeline_as_background_process,
)


class _FakeRunInfo:
    """Minimal stand-in for the run-info objects the pipeline yields."""

    def __init__(self, dataset_id, payload=None, pipeline_run_id="run-1"):
        self.dataset_id = dataset_id
        self.payload = payload
        self.pipeline_run_id = pipeline_run_id


@pytest.mark.asyncio
async def test_background_pipeline_task_is_anchored_until_done(monkeypatch):
    # The background task pushes run info to a queue; stub it out so the test
    # exercises only the task lifecycle.
    monkeypatch.setattr(pipeline_execution_mode, "push_to_queue", lambda *a, **k: None)

    release = asyncio.Event()

    async def pipeline(**kwargs):
        # First item is consumed synchronously to build the "started" response.
        yield _FakeRunInfo(dataset_id="ds1", payload=["payload"])
        # Block the background task mid-run so the anchor can be observed.
        await release.wait()
        yield _FakeRunInfo(dataset_id="ds1", pipeline_run_id="run-1")

    started = await run_pipeline_as_background_process(pipeline, datasets="ds1")
    assert "ds1" in started

    # While the task is in flight it must be strongly referenced, otherwise the
    # event loop's weak reference lets gc collect it before it finishes.
    assert len(pipeline_execution_mode._BACKGROUND_PIPELINE_TASKS) == 1
    task = next(iter(pipeline_execution_mode._BACKGROUND_PIPELINE_TASKS))

    # The anchor must survive a garbage collection while the task runs.
    gc.collect()
    assert task in pipeline_execution_mode._BACKGROUND_PIPELINE_TASKS

    # Let the task finish; the done-callback must remove it from the anchor set.
    release.set()
    await task
    await asyncio.sleep(0)  # allow the done-callback to run
    assert task not in pipeline_execution_mode._BACKGROUND_PIPELINE_TASKS
    assert len(pipeline_execution_mode._BACKGROUND_PIPELINE_TASKS) == 0


@pytest.mark.asyncio
async def test_user_provided_without_datasets_does_not_raise(monkeypatch):
    # Regression: UnboundLocalError when user is supplied but datasets is omitted.
    # `cognee-cli cognify --background` (no --datasets flag) hits this path.
    monkeypatch.setattr(pipeline_execution_mode, "push_to_queue", lambda *a, **k: None)
    monkeypatch.setattr(
        pipeline_execution_mode,
        "get_authorized_existing_datasets",
        AsyncMock(return_value=[]),
    )
    # Ensure the provided user is used.
    monkeypatch.setattr(
        pipeline_execution_mode,
        "get_default_user",
        AsyncMock(
            side_effect=AssertionError("get_default_user must not be called when user is in params")
        ),
    )

    async def dummy_pipeline(**kwargs):
        yield _FakeRunInfo(dataset_id="ds1")  # pragma: no cover

    result = await run_pipeline_as_background_process(
        dummy_pipeline,
        user=SimpleNamespace(id="test-user-id"),
        # datasets intentionally omitted → params.get("datasets") is None
    )
    await asyncio.sleep(0)  # flush any background no-op task

    assert isinstance(result, dict)


@pytest.mark.asyncio
async def test_omitted_datasets_scopes_each_background_run_to_one_dataset(monkeypatch):
    """#7503: with ``datasets`` omitted, each run must be narrowed to its own dataset.

    ``run_pipeline`` locks the first dataset it runs until its generator is closed. A pipeline
    callable started without ``datasets`` therefore resolved every writable dataset on each
    call: the second call picked the first dataset again and blocked on the lock the paused
    first generator still held.
    """
    monkeypatch.setattr(pipeline_execution_mode, "push_to_queue", lambda *a, **k: None)
    dataset_ids = ["ds1", "ds2"]
    monkeypatch.setattr(
        pipeline_execution_mode,
        "get_authorized_existing_datasets",
        AsyncMock(return_value=[SimpleNamespace(id=dataset) for dataset in dataset_ids]),
    )
    locks = {dataset: asyncio.Lock() for dataset in dataset_ids}
    started_with: list[object] = []

    async def pipeline(**kwargs):
        started_with.append(kwargs.get("datasets"))
        targets = kwargs.get("datasets") or dataset_ids
        targets = [targets] if isinstance(targets, str) else list(targets)
        # Like run_pipeline: the first dataset's lock is held until the generator is closed.
        async with locks[targets[0]]:
            for target in targets:
                yield _FakeRunInfo(dataset_id=target, payload=None, pipeline_run_id=f"run-{target}")

    started = await asyncio.wait_for(
        run_pipeline_as_background_process(pipeline, user=SimpleNamespace(id="test-user-id")),
        timeout=5,
    )

    assert started_with == ["ds1", "ds2"]
    assert sorted(started) == ["ds1", "ds2"]
    await asyncio.gather(*list(pipeline_execution_mode._BACKGROUND_PIPELINE_TASKS))


@pytest.mark.asyncio
async def test_failed_handoff_closes_already_started_runs():
    closed = []

    async def pipeline(datasets):
        try:
            if datasets == "second":
                raise ValueError("second dataset setup failed")
            yield SimpleNamespace(dataset_id=datasets, payload=None)
        finally:
            closed.append(datasets)

    with pytest.raises(ValueError, match="second dataset"):
        await run_pipeline_as_background_process(pipeline, datasets=["first", "second"])
    assert set(closed) == {"first", "second"}


@pytest.mark.asyncio
async def test_callable_without_datasets_keyword_is_called_without_it(monkeypatch):
    """A callable that takes no ``datasets`` keyword is still called as before.

    Passing ``datasets`` explicitly to such a callable has always raised TypeError; with
    ``datasets`` omitted it was called without the keyword and never received one. The
    background runner must not inject ``datasets`` into a callable that cannot accept it.
    """
    monkeypatch.setattr(pipeline_execution_mode, "push_to_queue", lambda *a, **k: None)
    monkeypatch.setattr(
        pipeline_execution_mode,
        "get_authorized_existing_datasets",
        AsyncMock(return_value=[SimpleNamespace(id="ds1")]),
    )
    received: list[dict] = []

    async def pipeline(user=None):
        received.append({"user": user})
        yield _FakeRunInfo(dataset_id="ds1", payload=None, pipeline_run_id="run-ds1")

    started = await run_pipeline_as_background_process(
        pipeline, user=SimpleNamespace(id="test-user-id")
    )

    assert list(started) == ["ds1"]
    assert received == [{"user": SimpleNamespace(id="test-user-id")}]
    await asyncio.gather(*list(pipeline_execution_mode._BACKGROUND_PIPELINE_TASKS))


@pytest.mark.asyncio
async def test_callable_without_datasets_keyword_still_rejects_explicit_datasets():
    # Unchanged contract: naming a dataset for a callable that does not accept ``datasets``
    # has always raised TypeError from the call itself.
    async def pipeline(user=None):
        yield _FakeRunInfo(dataset_id="ds1")  # pragma: no cover

    with pytest.raises(TypeError, match="unexpected keyword argument 'datasets'"):
        await run_pipeline_as_background_process(pipeline, datasets=["ds1"])


@pytest.mark.asyncio
async def test_datasets_keyword_is_injected_for_kwargs_and_named_parameter_callables(monkeypatch):
    monkeypatch.setattr(pipeline_execution_mode, "push_to_queue", lambda *a, **k: None)
    monkeypatch.setattr(
        pipeline_execution_mode,
        "get_authorized_existing_datasets",
        AsyncMock(return_value=[SimpleNamespace(id="ds1"), SimpleNamespace(id="ds2")]),
    )
    received = {"kwargs": [], "named": []}

    async def with_kwargs(**kwargs):
        received["kwargs"].append(kwargs["datasets"])
        yield _FakeRunInfo(dataset_id=kwargs["datasets"], payload=None)

    async def with_named(datasets=None, user=None):
        received["named"].append(datasets)
        yield _FakeRunInfo(dataset_id=datasets, payload=None)

    for pipeline in (with_kwargs, with_named):
        started = await run_pipeline_as_background_process(pipeline, user=SimpleNamespace(id="u"))
        assert sorted(started) == ["ds1", "ds2"]
        await asyncio.gather(*list(pipeline_execution_mode._BACKGROUND_PIPELINE_TASKS))

    assert received == {"kwargs": ["ds1", "ds2"], "named": ["ds1", "ds2"]}
