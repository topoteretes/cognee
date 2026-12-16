"""A batch that is through its pipeline is gone before the next one is gathered.

A ``bounded_by`` task gives a batch's slots back once the tasks after it are done
with the batch. That only bounds memory if the batch is freed by then, so none of
the generators between the task and the reader of the run may keep a batch, or
what the last task made of it, in a loop variable while it waits for the next.
"""

import asyncio
import gc
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from cognee.modules.data.models import Data
from cognee.modules.pipelines.operations import run_tasks_data_item as item_module
from cognee.modules.pipelines.operations import run_tasks_with_telemetry as telemetry_module
from cognee.modules.pipelines.operations.run_tasks_base import run_tasks_base
from cognee.modules.pipelines.tasks.bounded_results import bounded_by
from cognee.modules.pipelines.tasks.task import Task

USER = SimpleNamespace(id=uuid4(), tenant_id=None)
LIMIT = 4
RESULTS = 12
# Before each result is produced, only the ones of the batch being gathered exist.
ONLY_THE_CURRENT_BATCH = [0, 1, 2, 3] * 3


class _Result:
    """What the bounded task produces; it exists for as long as something refers to it."""


class _Summary:
    """What the task after it makes of a result; it refers to the result."""

    def __init__(self, made_from: _Result):
        self.made_from = made_from


def _tasks() -> tuple[list[Task], list[int]]:
    """A pipeline that chunks, and how many results existed before each new one."""
    slots = asyncio.Semaphore(LIMIT)
    existing = weakref.WeakSet()
    existed_before_each: list[int] = []

    async def prepare(items):
        return items

    @bounded_by(lambda: slots)
    async def produce(items):
        for _ in range(RESULTS):
            gc.collect()
            existed_before_each.append(len(existing))
            result = _Result()
            existing.add(result)
            yield result
            del result

    async def summarize(batch):
        return [_Summary(result) for result in batch]

    async def store(summaries):
        await asyncio.sleep(0)
        return summaries

    tasks = [
        Task(prepare),
        Task(produce),
        Task(summarize, task_config={"batch_size": LIMIT}),
        Task(store, task_config={"batch_size": LIMIT}),
    ]
    return tasks, existed_before_each


@pytest.mark.asyncio
async def test_the_task_runner_keeps_no_finished_batch():
    tasks, existed_before_each = _tasks()

    async for result in run_tasks_base(tasks, ["item"], user=USER):
        del result

    assert existed_before_each == ONLY_THE_CURRENT_BATCH


@pytest.mark.parametrize("incremental_loading", [False, True])
@pytest.mark.asyncio
async def test_a_data_item_run_keeps_no_finished_batch(monkeypatch, incremental_loading):
    """The whole way a pipeline run takes a data item through its tasks."""
    tasks, existed_before_each = _tasks()
    item = Data(id=uuid4(), name="doc", pipeline_status={})
    dataset = SimpleNamespace(id=uuid4(), name="ds")
    monkeypatch.setattr(telemetry_module, "get_current_settings", lambda **_: {})
    monkeypatch.setattr(item_module, "get_relational_engine", lambda: _relational_store(item))

    result = await item_module.run_tasks_data_item(
        data_item=item,
        dataset=dataset,
        tasks=tasks,
        pipeline_name="cognify_pipeline",
        pipeline_id=uuid4(),
        pipeline_run_id=uuid4(),
        ctx=None,
        user=USER,
        incremental_loading=incremental_loading,
        data_cache=False,
        pinned_data={},
    )

    assert result["data_id"] == item.id
    assert existed_before_each == ONLY_THE_CURRENT_BATCH


def _relational_store(row: Data) -> MagicMock:
    """A relational engine whose sessions find ``row`` and accept its status write."""
    found = MagicMock()
    found.scalar_one_or_none.return_value = row
    session = MagicMock()
    session.execute = AsyncMock(return_value=found)
    session.merge = AsyncMock()
    session.commit = AsyncMock()
    opened = MagicMock()
    opened.__aenter__ = AsyncMock(return_value=session)
    opened.__aexit__ = AsyncMock(return_value=False)
    engine = MagicMock()
    engine.get_async_session.return_value = opened
    return engine
