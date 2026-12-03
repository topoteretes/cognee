"""Opt-in per-step timing of the cognify store step (FR-0026)."""

import asyncio
import inspect
from unittest.mock import MagicMock

import pytest

from cognee.shared import step_timing
from cognee.shared.step_timing import log_step_timings, note_counts, record_step, timed_step
from cognee.tasks.storage.add_data_points import add_data_points


@pytest.fixture
def logger(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr(step_timing, "logger", mock)
    return mock


@log_step_timings("demo")
async def _demo():
    note_counts(nodes=3, edges=2)
    with timed_step("first"):
        await asyncio.sleep(0.01)
    with timed_step("first"):
        await asyncio.sleep(0.01)
    await asyncio.gather(*[_inner() for _ in range(3)])
    return "result"


async def _inner():
    with timed_step("inner"):
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_disabled_by_default_logs_nothing(monkeypatch, logger):
    monkeypatch.delenv("COGNEE_STEP_TIMING", raising=False)
    assert await _demo() == "result"
    logger.info.assert_not_called()


@pytest.mark.asyncio
async def test_enabled_logs_one_line_with_steps_and_counts(monkeypatch, logger):
    monkeypatch.setenv("COGNEE_STEP_TIMING", "true")
    assert await _demo() == "result"

    logger.info.assert_called_once()
    (message,), fields = logger.info.call_args
    assert message == "demo timing"
    assert fields["nodes"] == 3 and fields["edges"] == 2
    assert fields["first"] >= 18  # two sleeps of 10 ms, summed under one name
    assert fields["inner"] >= 25  # three concurrent tasks share the one accumulator
    assert fields["total_ms"] >= fields["first"]


@pytest.mark.asyncio
async def test_outside_a_timed_call_the_helpers_do_nothing(monkeypatch, logger):
    monkeypatch.setenv("COGNEE_STEP_TIMING", "true")
    with timed_step("orphan"):
        record_step("orphan", 1.0)
        note_counts(rows=1)
    logger.info.assert_not_called()


@pytest.mark.asyncio
async def test_timing_is_logged_when_the_call_fails(monkeypatch, logger):
    monkeypatch.setenv("COGNEE_STEP_TIMING", "true")

    @log_step_timings("boom")
    async def failing():
        with timed_step("before"):
            pass
        raise RuntimeError("store failed")

    with pytest.raises(RuntimeError, match="store failed"):
        await failing()
    logger.info.assert_called_once()


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on"])
def test_enabled_values(monkeypatch, value):
    monkeypatch.setenv("COGNEE_STEP_TIMING", value)
    assert step_timing.step_timing_enabled()


@pytest.mark.parametrize("value", ["", "0", "false", "no"])
def test_disabled_values(monkeypatch, value):
    monkeypatch.setenv("COGNEE_STEP_TIMING", value)
    assert not step_timing.step_timing_enabled()


def test_add_data_points_keeps_its_signature_and_summary():
    # The pipeline injects `ctx` and reads the summary template by inspecting the task.
    parameters = inspect.signature(add_data_points).parameters
    assert list(parameters) == [
        "data_points",
        "custom_edges",
        "embed_triplets",
        "ctx",
        "graph_only",
        "index_edges",
        "replace_nodes",
    ]
    assert add_data_points.__task_summary__ == "Stored {n} data point(s)"
    assert inspect.iscoroutinefunction(add_data_points)
