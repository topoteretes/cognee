"""Mid-run vector store compaction (FR-0026): cadence, failure isolation, locking.

``PeriodicCompaction`` is awaited after every completed pipeline item. It runs the
same bounded pass as the end-of-run ``compact_vector_store`` once enough items
completed or enough time passed, never fails the run on a compaction error, and
serializes concurrent calls so one pass runs at a time.
"""

import asyncio
import importlib
from types import SimpleNamespace

import pytest

module = importlib.import_module("cognee.infrastructure.databases.vector.compact_vector_store")


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _record_calls(monkeypatch):
    calls = []

    async def compact():
        calls.append(True)
        return {}

    monkeypatch.setattr(module, "compact_vector_store", compact)
    return calls


@pytest.mark.asyncio
async def test_compacts_after_the_configured_number_of_items(monkeypatch):
    calls = _record_calls(monkeypatch)
    compaction = module.PeriodicCompaction(interval_seconds=0, every_n_items=2)

    await compaction.maybe_compact()
    assert calls == []
    await compaction.maybe_compact()
    assert calls == [True]
    await compaction.maybe_compact()
    assert calls == [True]
    await compaction.maybe_compact()
    assert calls == [True, True]


@pytest.mark.asyncio
async def test_a_batch_count_can_cross_the_item_threshold(monkeypatch):
    """A data item executor reports a whole shard at once."""
    calls = _record_calls(monkeypatch)
    compaction = module.PeriodicCompaction(interval_seconds=0, every_n_items=5)

    await compaction.maybe_compact(5)

    assert calls == [True]


@pytest.mark.asyncio
async def test_compacts_once_the_interval_elapsed(monkeypatch):
    calls = _record_calls(monkeypatch)
    clock = _Clock()
    compaction = module.PeriodicCompaction(interval_seconds=10, every_n_items=0, clock=clock)

    clock.now = 9.0
    await compaction.maybe_compact()
    assert calls == []

    clock.now = 10.0
    await compaction.maybe_compact()
    assert calls == [True]


@pytest.mark.asyncio
async def test_both_triggers_zero_disables_it(monkeypatch):
    calls = _record_calls(monkeypatch)
    compaction = module.PeriodicCompaction(interval_seconds=0, every_n_items=0)

    await compaction.maybe_compact(1_000)

    assert calls == []


@pytest.mark.asyncio
async def test_a_periodic_compaction_failure_is_logged_and_never_fails_the_run(monkeypatch):
    async def exploding():
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(module, "compact_vector_store", exploding)
    compaction = module.PeriodicCompaction(interval_seconds=0, every_n_items=1)

    await compaction.maybe_compact()


@pytest.mark.asyncio
async def test_the_final_flush_reports_a_compaction_failure(monkeypatch):
    async def exploding():
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(module, "compact_vector_store", exploding)
    compaction = module.PeriodicCompaction(interval_seconds=3_600, every_n_items=1_000)

    with pytest.raises(RuntimeError, match="disk on fire"):
        await compaction.flush()


@pytest.mark.asyncio
async def test_flush_compacts_regardless_of_the_cadence(monkeypatch):
    calls = _record_calls(monkeypatch)
    compaction = module.PeriodicCompaction(interval_seconds=3_600, every_n_items=1_000)

    await compaction.flush()

    assert calls == [True]


@pytest.mark.asyncio
async def test_concurrent_calls_never_overlap_a_pass(monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()
    active = 0
    most_active = 0

    async def slow_compact():
        nonlocal active, most_active
        active += 1
        most_active = max(most_active, active)
        started.set()
        await release.wait()
        active -= 1

    monkeypatch.setattr(module, "compact_vector_store", slow_compact)
    compaction = module.PeriodicCompaction(interval_seconds=0, every_n_items=1)

    first = asyncio.create_task(compaction.maybe_compact())
    await started.wait()
    second = asyncio.create_task(compaction.maybe_compact())
    await asyncio.sleep(0)
    assert not second.done(), "the second call waits for the first pass"

    release.set()
    await asyncio.gather(first, second)

    assert most_active == 1


def test_from_config_reads_the_env_backed_cadence(monkeypatch):
    import cognee.infrastructure.databases.vector.config as vector_config_module

    values = SimpleNamespace(
        pipeline_compaction_interval_seconds=7,
        pipeline_compaction_every_n_items=3,
    )
    monkeypatch.setattr(vector_config_module, "get_vectordb_config", lambda: values)

    compaction = module.PeriodicCompaction.from_config()

    assert compaction._interval == 7
    assert compaction._every_n == 3
