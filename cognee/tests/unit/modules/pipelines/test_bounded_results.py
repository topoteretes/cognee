"""A ``bounded_by`` task: each result holds a slot until the tasks after it are done with it."""

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cognee.modules.pipelines.operations.run_tasks_base import run_tasks_base
from cognee.modules.pipelines.tasks.bounded_results import bounded_by
from cognee.modules.pipelines.tasks.task import Task
from cognee.pipelines.types import Drop

USER = SimpleNamespace(id=uuid4(), tenant_id=None)


class Pipeline:
    """``prepare``, ``produce``, ``enrich``, ``store``, counting the results that exist.

    The shape of a pipeline that chunks: a task before the generator and two after it.
    A result exists from the moment ``produce`` makes it until ``store`` has finished
    the batch it is in. ``slots`` is what ``produce`` is bounded by; ``None`` is no bound.
    """

    def __init__(self, slots: asyncio.Semaphore | None, batch_size: int):
        self.slots = slots
        self.held = 0
        self.most_held = 0
        self.batch_sizes: list[int] = []
        self.stored: list = []
        self.fail_on = None
        self.block_store: asyncio.Event | None = None

        async def prepare(items):
            return items

        @bounded_by(lambda: self.slots)
        async def produce(items):
            for item in items:
                if item is Drop:
                    yield Drop
                    continue
                self.held += 1
                self.most_held = max(self.most_held, self.held)
                yield item
                # Other runs get to produce before this one makes its next result.
                await asyncio.sleep(0)

        async def enrich(batch):
            self.batch_sizes.append(len(batch))
            return batch

        async def store(batch):
            if self.block_store is not None:
                await self.block_store.wait()
            # Other runs produce while this batch is stored.
            await asyncio.sleep(0.001)
            if self.fail_on in batch:
                raise RuntimeError("store failed")
            self.stored.extend(batch)
            self.held -= len(batch)
            return batch

        self.tasks = [
            Task(prepare),
            Task(produce),
            Task(enrich, task_config={"batch_size": batch_size}),
            Task(store, task_config={"batch_size": batch_size}),
        ]

    def run(self, items):
        return run_tasks_base(self.tasks, items, user=USER)

    async def drain(self, items):
        async for _ in self.run(items):
            pass


def run_items(run: int, count: int) -> list:
    return [(run, index) for index in range(count)]


def assert_all_slots_free(slots: asyncio.Semaphore, limit: int):
    """Every slot can be taken without waiting, checked without giving the loop a turn."""
    for _ in range(limit):
        assert not slots.locked()
        slots._value -= 1
    assert slots.locked()
    slots._value += limit


@pytest.mark.asyncio
async def test_results_of_all_runs_together_stay_within_the_slots():
    pipeline = Pipeline(asyncio.Semaphore(5), batch_size=8)

    await asyncio.wait_for(
        asyncio.gather(*[pipeline.drain(run_items(run, 30)) for run in range(4)]), timeout=30
    )

    assert pipeline.most_held == 5
    assert max(pipeline.batch_sizes) <= 5
    assert sorted(pipeline.stored) == [(run, index) for run in range(4) for index in range(30)]
    for run in range(4):
        of_run = [index for stored_run, index in pipeline.stored if stored_run == run]
        assert of_run == list(range(30))
    assert_all_slots_free(pipeline.slots, 5)


@pytest.mark.asyncio
async def test_without_slots_every_run_fills_its_own_batches():
    """The same four runs with no bound each hold a batch of their own."""
    pipeline = Pipeline(None, batch_size=8)

    await asyncio.gather(*[pipeline.drain(run_items(run, 30)) for run in range(4)])

    assert pipeline.most_held > 3 * 8
    assert sorted(pipeline.batch_sizes) == sorted([8, 8, 8, 6] * 4)


@pytest.mark.asyncio
async def test_a_batch_is_sent_on_when_no_slot_is_free():
    pipeline = Pipeline(asyncio.Semaphore(3), batch_size=10)

    await pipeline.drain(run_items(0, 10))

    assert pipeline.batch_sizes == [3, 3, 3, 1]
    assert pipeline.stored == run_items(0, 10)


@pytest.mark.asyncio
async def test_free_slots_leave_the_batches_as_they_are():
    pipeline = Pipeline(asyncio.Semaphore(100), batch_size=8)

    await pipeline.drain(run_items(0, 20))

    assert pipeline.batch_sizes == [8, 8, 4]
    assert pipeline.most_held == 8


@pytest.mark.asyncio
async def test_the_last_batch_holds_only_its_own_slots():
    pipeline = Pipeline(asyncio.Semaphore(4), batch_size=4)
    pipeline.block_store = asyncio.Event()
    run = asyncio.create_task(pipeline.drain(run_items(0, 2)))
    while not pipeline.batch_sizes:
        await asyncio.sleep(0)

    assert pipeline.batch_sizes == [2]
    assert pipeline.slots._value == 2

    pipeline.block_store.set()
    await asyncio.wait_for(run, timeout=30)
    assert_all_slots_free(pipeline.slots, 4)


@pytest.mark.asyncio
async def test_more_runs_than_slots_all_finish():
    pipeline = Pipeline(asyncio.Semaphore(1), batch_size=4)

    await asyncio.wait_for(
        asyncio.gather(*[pipeline.drain(run_items(run, 5)) for run in range(6)]), timeout=30
    )

    assert pipeline.most_held == 1
    assert len(pipeline.stored) == 30


@pytest.mark.asyncio
async def test_dropped_results_hold_no_slot():
    pipeline = Pipeline(asyncio.Semaphore(2), batch_size=4)
    items = [item for index in range(6) for item in (Drop, (0, index))]

    await asyncio.wait_for(pipeline.drain(items), timeout=30)

    assert pipeline.stored == run_items(0, 6)
    assert pipeline.batch_sizes == [2, 2, 2]
    assert_all_slots_free(pipeline.slots, 2)


@pytest.mark.asyncio
async def test_a_failed_run_gives_its_slots_back_at_once():
    pipeline = Pipeline(asyncio.Semaphore(4), batch_size=4)
    pipeline.fail_on = (0, 5)

    # The error is kept, and with it the frames of the failed run: the slots must not
    # wait for those to be garbage-collected.
    with pytest.raises(RuntimeError, match="store failed") as failure:
        await pipeline.drain(run_items(0, 12))

    assert_all_slots_free(pipeline.slots, 4)
    assert pipeline.stored == run_items(0, 4)
    assert failure.value is not None


@pytest.mark.asyncio
async def test_a_failed_run_does_not_hold_up_the_others():
    pipeline = Pipeline(asyncio.Semaphore(4), batch_size=4)
    pipeline.fail_on = (0, 2)

    outcomes = await asyncio.wait_for(
        asyncio.gather(
            *[pipeline.drain(run_items(run, 12)) for run in range(3)], return_exceptions=True
        ),
        timeout=30,
    )

    assert isinstance(outcomes[0], RuntimeError)
    assert outcomes[1:] == [None, None]
    assert sorted(item for item in pipeline.stored if item[0] != 0) == [
        (run, index) for run in (1, 2) for index in range(12)
    ]
    assert_all_slots_free(pipeline.slots, 4)


@pytest.mark.asyncio
async def test_a_cancelled_run_gives_its_slots_back():
    pipeline = Pipeline(asyncio.Semaphore(4), batch_size=4)
    pipeline.block_store = asyncio.Event()
    run = asyncio.create_task(pipeline.drain(run_items(0, 12)))
    while not pipeline.batch_sizes:
        await asyncio.sleep(0)
    assert pipeline.slots.locked()

    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    assert_all_slots_free(pipeline.slots, 4)


@pytest.mark.asyncio
async def test_a_run_cancelled_while_it_waits_for_a_slot_takes_none():
    pipeline = Pipeline(asyncio.Semaphore(2), batch_size=2)
    pipeline.block_store = asyncio.Event()
    holder = asyncio.create_task(pipeline.drain(run_items(0, 2)))
    while not pipeline.batch_sizes:
        await asyncio.sleep(0)
    waiter = asyncio.create_task(pipeline.drain(run_items(1, 2)))
    for _ in range(5):
        await asyncio.sleep(0)

    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    pipeline.block_store.set()
    await asyncio.wait_for(holder, timeout=30)

    assert pipeline.stored == run_items(0, 2)
    assert_all_slots_free(pipeline.slots, 2)


@pytest.mark.asyncio
async def test_a_reader_that_stops_early_gives_the_slots_back():
    pipeline = Pipeline(asyncio.Semaphore(4), batch_size=4)
    results = pipeline.run(run_items(0, 12))

    first = await anext(results)
    assert first == run_items(0, 4)
    assert pipeline.slots.locked()
    await results.aclose()

    assert_all_slots_free(pipeline.slots, 4)


@pytest.mark.asyncio
async def test_the_slots_are_read_each_time_the_task_runs():
    pipeline = Pipeline(None, batch_size=8)
    await pipeline.drain(run_items(0, 8))
    assert pipeline.batch_sizes == [8]

    pipeline.slots = asyncio.Semaphore(2)
    pipeline.batch_sizes.clear()
    await pipeline.drain(run_items(1, 8))

    assert pipeline.batch_sizes == [2, 2, 2, 2]


def test_only_an_async_generator_can_be_bounded():
    async def coroutine(items):
        return items

    def generator(items):
        yield from items

    for function in (coroutine, generator):
        with pytest.raises(TypeError, match="async generator"):
            bounded_by(lambda: None)(function)
