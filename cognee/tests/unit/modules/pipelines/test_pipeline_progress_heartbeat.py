"""FR-0025: bounded item concurrency, richer in-flight progress, and the stalled hint.

Covered:
- ``data_per_batch`` really bounds how many items run at once (1 is a true serial lane).
- Progress snapshots carry ``active_items`` and ``last_progress_at``; ``queued_items`` and
  ``pending_items`` follow from them and always add up.
- A time-based write rule exists next to the count rule, so a slow one-at-a-time run still
  writes progress, while the existing count-throttled behaviour is untouched when it is idle.
- A stage tick (not just an item boundary) is an event.
- ``is_run_stalled`` / ``get_pipeline_progress``: read-time, derived, never stored, never true
  for a terminal run, and judged from the run start when no snapshot was ever written.
"""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

import cognee.modules.pipelines.operations.get_pipeline_status as status_module
import cognee.modules.pipelines.operations.run_tasks as run_tasks_module
from cognee.infrastructure.databases.relational import (
    create_db_and_tables,
    get_relational_engine,
)
from cognee.modules.pipelines.models import PipelineRun, PipelineRunStatus
from cognee.modules.pipelines.models.PipelineRunInfo import PipelineRunYield
from cognee.modules.pipelines.operations.get_pipeline_status import (
    get_pipeline_progress,
    is_run_stalled,
)
from cognee.modules.pipelines.operations.log_pipeline_run_progress import (
    log_pipeline_run_progress,
)
from cognee.modules.pipelines.operations.log_pipeline_run_start import log_pipeline_run_start
from cognee.modules.pipelines.operations.progress_settings import (
    DEFAULT_PROGRESS_INTERVAL_SECONDS,
    DEFAULT_STALLED_AFTER_SECONDS,
    get_progress_interval_seconds,
    get_stalled_after_seconds,
)
from cognee.modules.pipelines.operations.run_tasks_data_item import _drain_item_events

STARTED = PipelineRunStatus.DATASET_PROCESSING_STARTED
NOW = datetime(2026, 11, 24, 12, 0, 0, tzinfo=timezone.utc)


# --- driving run_tasks -----------------------------------------------------------------


async def _drive(monkeypatch, runner_plumbing, items, item_fn, **run_kwargs):
    dataset = SimpleNamespace(id=uuid4(), name="ds", owner_id=uuid4())
    runner_plumbing(run_tasks_module, dataset)
    monkeypatch.setattr(run_tasks_module, "run_tasks_data_item", item_fn)

    progress_calls = []

    async def _fake_log_progress(**kwargs):
        progress_calls.append(kwargs)

    monkeypatch.setattr(run_tasks_module, "log_pipeline_run_progress", _fake_log_progress)

    async for _ in run_tasks_module.run_tasks(
        tasks=[],
        dataset_id=dataset.id,
        data=items,
        user=SimpleNamespace(id=uuid4(), tenant_id=None),
        pipeline_name="cognify_pipeline",
        **run_kwargs,
    ):
        pass
    return progress_calls


def _tracking_item_fn():
    state = {"running": 0, "max": 0}

    async def _item(*_args, **_kwargs):
        state["running"] += 1
        state["max"] = max(state["max"], state["running"])
        await asyncio.sleep(0.01)
        state["running"] -= 1
        return {"run_info": "ok"}

    return state, _item


@pytest.mark.asyncio
@pytest.mark.parametrize("data_per_batch,expected_max", [(1, 1), (3, 3), (20, 20)])
async def test_data_per_batch_bounds_how_many_items_run_at_once(
    monkeypatch, runner_plumbing, data_per_batch, expected_max
):
    state, item_fn = _tracking_item_fn()

    await _drive(
        monkeypatch,
        runner_plumbing,
        [f"item-{i}" for i in range(25)],
        item_fn,
        data_per_batch=data_per_batch,
    )

    assert state["max"] == expected_max


@pytest.mark.asyncio
async def test_default_item_concurrency_is_still_twenty(monkeypatch, runner_plumbing):
    state, item_fn = _tracking_item_fn()

    await _drive(monkeypatch, runner_plumbing, [f"item-{i}" for i in range(30)], item_fn)

    assert state["max"] == 20


# --- richer snapshots ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_snapshots_carry_active_items_and_last_progress_at(monkeypatch, runner_plumbing):
    # A tiny interval makes every event write, so mid-run snapshots are observable.
    monkeypatch.setenv("PIPELINE_PROGRESS_INTERVAL_SECONDS", "1e-9")
    _, item_fn = _tracking_item_fn()

    calls = await _drive(
        monkeypatch,
        runner_plumbing,
        [f"item-{i}" for i in range(6)],
        item_fn,
        data_per_batch=2,
    )

    assert calls, "expected progress writes"
    for call in calls:
        assert 0 <= call["active_items"] <= 2
        assert isinstance(call["last_progress_at"], datetime)
        assert call["last_progress_at"].tzinfo is not None
        assert call["completed_items"] + call["active_items"] <= call["total_items"]
    # Some snapshot was taken while items were actually in flight.
    assert any(call["active_items"] > 0 for call in calls)
    # last_progress_at only moves forward.
    stamps = [call["last_progress_at"] for call in calls]
    assert stamps == sorted(stamps)


@pytest.mark.asyncio
async def test_sequential_lane_never_reports_more_than_one_active_item(
    monkeypatch, runner_plumbing
):
    monkeypatch.setenv("PIPELINE_PROGRESS_INTERVAL_SECONDS", "1e-9")
    _, item_fn = _tracking_item_fn()

    calls = await _drive(
        monkeypatch,
        runner_plumbing,
        [f"item-{i}" for i in range(8)],
        item_fn,
        data_per_batch=1,
    )

    assert max(call["active_items"] for call in calls) == 1


@pytest.mark.asyncio
async def test_default_interval_adds_no_extra_writes_to_a_short_run(monkeypatch, runner_plumbing):
    monkeypatch.delenv("PIPELINE_PROGRESS_INTERVAL_SECONDS", raising=False)
    _, item_fn = _tracking_item_fn()

    calls = await _drive(monkeypatch, runner_plumbing, ["a", "b", "c"], item_fn, data_per_batch=1)

    # Exactly the existing one-write-per-item behaviour: the 30 s rule never fires in ~30 ms.
    assert sorted(call["completed_items"] for call in calls) == [1, 2, 3]


@pytest.mark.asyncio
async def test_time_rule_writes_between_count_ticks_on_a_big_slow_run(monkeypatch, runner_plumbing):
    # 200 items: the count rule alone writes about every 10th completion (~20 writes).
    # With the time rule firing on every event, writes are far more frequent.
    _, item_fn = _tracking_item_fn()
    items = [f"item-{i}" for i in range(200)]

    monkeypatch.delenv("PIPELINE_PROGRESS_INTERVAL_SECONDS", raising=False)
    count_only = await _drive(monkeypatch, runner_plumbing, items, item_fn, data_per_batch=1)

    monkeypatch.setenv("PIPELINE_PROGRESS_INTERVAL_SECONDS", "1e-9")
    with_time = await _drive(monkeypatch, runner_plumbing, items, item_fn, data_per_batch=1)

    assert 15 <= len(count_only) <= 25
    assert len(with_time) > len(count_only) * 2


@pytest.mark.asyncio
async def test_time_rule_never_starts_a_write_while_one_is_running(monkeypatch, runner_plumbing):
    # 400 items keeps the (pre-existing) count rule to about one write per 20 completions, so
    # what overlaps here is the time rule. Events that arrive while a write is awaited must
    # only record last_progress_at, never start a second write.
    monkeypatch.setenv("PIPELINE_PROGRESS_INTERVAL_SECONDS", "1e-9")
    dataset = SimpleNamespace(id=uuid4(), name="ds", owner_id=uuid4())
    runner_plumbing(run_tasks_module, dataset)

    async def _item(*_args, **_kwargs):
        # Items must be slower than a progress write (5 ms below), as real items are, or the
        # count rule's own writes pile up on each other and hide what this test isolates.
        await asyncio.sleep(0.02)
        return {"run_info": "ok"}

    monkeypatch.setattr(run_tasks_module, "run_tasks_data_item", _item)

    overlap = {"in_flight": 0, "max": 0, "writes": 0}

    async def _slow_log_progress(**_kwargs):
        overlap["writes"] += 1
        overlap["in_flight"] += 1
        overlap["max"] = max(overlap["max"], overlap["in_flight"])
        await asyncio.sleep(0.005)
        overlap["in_flight"] -= 1

    monkeypatch.setattr(run_tasks_module, "log_pipeline_run_progress", _slow_log_progress)

    async for _ in run_tasks_module.run_tasks(
        tasks=[],
        dataset_id=dataset.id,
        data=[f"item-{i}" for i in range(400)],
        user=SimpleNamespace(id=uuid4(), tenant_id=None),
        pipeline_name="cognify_pipeline",
        data_per_batch=10,
    ):
        pass

    assert overlap["writes"] > 20  # the time rule was in play, beyond the count rule's ~20
    # One time-rule write plus at most one count-rule write can be in flight together.
    assert overlap["max"] <= 2


@pytest.mark.asyncio
async def test_a_failing_progress_write_never_fails_the_run(monkeypatch, runner_plumbing):
    monkeypatch.setenv("PIPELINE_PROGRESS_INTERVAL_SECONDS", "1e-9")
    dataset = SimpleNamespace(id=uuid4(), name="ds", owner_id=uuid4())
    runner_plumbing(run_tasks_module, dataset)
    _, item_fn = _tracking_item_fn()
    monkeypatch.setattr(run_tasks_module, "run_tasks_data_item", item_fn)

    async def _broken(**_kwargs):
        raise RuntimeError("db unavailable")

    monkeypatch.setattr(run_tasks_module, "log_pipeline_run_progress", _broken)

    events = [
        event
        async for event in run_tasks_module.run_tasks(
            tasks=[],
            dataset_id=dataset.id,
            data=["a", "b"],
            user=SimpleNamespace(id=uuid4(), tenant_id=None),
            pipeline_name="cognify_pipeline",
        )
    ]

    assert any(type(event).__name__ == "PipelineRunCompleted" for event in events)


# --- stage ticks are events ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stage_tick_calls_the_notify_hook():
    notified = []

    async def _notify():
        notified.append(True)

    progress_state = {"current_stage": None, "notify": _notify}
    ctx = SimpleNamespace(task_sequence=["classify_documents"])

    async def _events():
        yield PipelineRunYield(pipeline_run_id=uuid4(), dataset_id=uuid4(), dataset_name="ds")
        yield {"run_info": "final"}

    result = await _drain_item_events(_events(), ctx, [object()], str(uuid4()), progress_state)

    assert result == {"run_info": "final"}
    assert progress_state["current_stage"] == "classify_documents"
    assert notified == [True]


@pytest.mark.asyncio
async def test_a_failing_notify_hook_never_fails_the_item():
    async def _notify():
        raise RuntimeError("boom")

    ctx = SimpleNamespace(task_sequence=["stage"])

    async def _events():
        yield PipelineRunYield(pipeline_run_id=uuid4(), dataset_id=uuid4(), dataset_name="ds")
        yield {"run_info": "final"}

    result = await _drain_item_events(
        _events(), ctx, [object()], str(uuid4()), {"current_stage": None, "notify": _notify}
    )

    assert result == {"run_info": "final"}


@pytest.mark.asyncio
async def test_drain_without_a_progress_state_still_works():
    async def _events():
        yield PipelineRunYield(pipeline_run_id=uuid4(), dataset_id=uuid4(), dataset_name="ds")
        yield {"run_info": "final"}

    assert await _drain_item_events(_events(), None, [], str(uuid4()), None) == {
        "run_info": "final"
    }


# --- persisted snapshot -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_snapshot_derives_queued_and_pending_and_stamps_last_progress_at():
    await create_db_and_tables()
    dataset_id, pipeline_id = uuid4(), uuid4()
    run = await log_pipeline_run_start(pipeline_id, "cognify_pipeline", dataset_id, user=None)

    await log_pipeline_run_progress(
        pipeline_run_id=run.pipeline_run_id,
        pipeline_id=pipeline_id,
        pipeline_name="cognify_pipeline",
        dataset_id=dataset_id,
        completed_items=3,
        total_items=10,
        current_stage="extract_graph",
        active_items=1,
        last_progress_at=NOW,
    )

    from sqlalchemy import select

    async with get_relational_engine().get_async_session() as session:
        row = (
            await session.execute(
                select(PipelineRun).filter(PipelineRun.pipeline_run_id == run.pipeline_run_id)
            )
        ).scalar_one()

    progress = row.run_info["progress"]
    assert progress["completed_items"] == 3
    assert progress["active_items"] == 1
    assert progress["queued_items"] == 6
    assert progress["pending_items"] == 7
    assert progress["queued_items"] + progress["active_items"] + progress["completed_items"] == 10
    assert progress["last_progress_at"] == NOW.isoformat()
    assert progress["current_stage"] == "extract_graph"


@pytest.mark.asyncio
async def test_legacy_three_key_snapshot_is_unchanged_without_the_new_arguments():
    await create_db_and_tables()
    dataset_id, pipeline_id = uuid4(), uuid4()
    run = await log_pipeline_run_start(pipeline_id, "cognify_pipeline", dataset_id, user=None)

    await log_pipeline_run_progress(
        pipeline_run_id=run.pipeline_run_id,
        pipeline_id=pipeline_id,
        pipeline_name="cognify_pipeline",
        dataset_id=dataset_id,
        completed_items=2,
        total_items=4,
        current_stage="s",
    )

    from sqlalchemy import select

    async with get_relational_engine().get_async_session() as session:
        row = (
            await session.execute(
                select(PipelineRun).filter(PipelineRun.pipeline_run_id == run.pipeline_run_id)
            )
        ).scalar_one()

    assert row.run_info["progress"] == {
        "completed_items": 2,
        "total_items": 4,
        "current_stage": "s",
    }


# --- stalled: derived at read time ---------------------------------------------------------------


def _run(status=STARTED, progress=None, created_at=NOW):
    run_info = {"progress": progress} if progress is not None else {}
    return SimpleNamespace(status=status, run_info=run_info, created_at=created_at)


def test_run_with_a_recent_progress_event_is_not_stalled():
    recent = (NOW - timedelta(minutes=2)).isoformat()
    run = _run(progress={"last_progress_at": recent})

    assert is_run_stalled(run, now=NOW, threshold_seconds=900) is False


def test_run_with_an_old_progress_event_is_stalled():
    old = (NOW - timedelta(minutes=16)).isoformat()
    run = _run(progress={"last_progress_at": old})

    assert is_run_stalled(run, now=NOW, threshold_seconds=900) is True


def test_stalled_is_judged_by_the_last_event_not_by_the_run_age():
    # Started hours ago, but progressed a minute ago: working, not stalled.
    run = _run(
        progress={"last_progress_at": (NOW - timedelta(minutes=1)).isoformat()},
        created_at=NOW - timedelta(hours=20),
    )

    assert is_run_stalled(run, now=NOW, threshold_seconds=900) is False


def test_run_that_never_wrote_a_snapshot_is_judged_from_its_start():
    # The incident shape: killed during its first item, so no snapshot and progress is null.
    assert is_run_stalled(_run(created_at=NOW - timedelta(hours=1)), now=NOW) is True
    assert is_run_stalled(_run(created_at=NOW - timedelta(minutes=3)), now=NOW) is False


@pytest.mark.parametrize(
    "status",
    [
        PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
        PipelineRunStatus.DATASET_PROCESSING_ERRORED,
    ],
)
def test_terminal_runs_are_never_stalled(status):
    assert is_run_stalled(_run(status=status, created_at=NOW - timedelta(days=3)), now=NOW) is False


def test_naive_database_timestamps_are_treated_as_utc():
    naive_old = (NOW - timedelta(hours=1)).replace(tzinfo=None)

    assert is_run_stalled(_run(created_at=naive_old), now=NOW, threshold_seconds=900) is True


def test_unparseable_or_missing_reference_is_not_reported_as_stalled():
    assert is_run_stalled(_run(progress={"last_progress_at": "garbage"}, created_at=None)) is False


def test_threshold_comes_from_the_environment(monkeypatch):
    old = (NOW - timedelta(minutes=16)).isoformat()
    run = _run(progress={"last_progress_at": old})

    monkeypatch.setenv("PIPELINE_STALLED_AFTER_SECONDS", "7200")
    assert is_run_stalled(run, now=NOW) is False
    monkeypatch.setenv("PIPELINE_STALLED_AFTER_SECONDS", "60")
    assert is_run_stalled(run, now=NOW) is True


@pytest.mark.asyncio
async def test_get_pipeline_progress_reports_stalled_per_dataset(monkeypatch):
    stuck_id, fine_id, done_id = uuid4(), uuid4(), uuid4()
    old = datetime.now(timezone.utc) - timedelta(hours=2)
    runs = {
        stuck_id: _run(created_at=old, progress={"last_progress_at": old.isoformat()}),
        fine_id: _run(
            created_at=old,
            progress={"last_progress_at": datetime.now(timezone.utc).isoformat()},
        ),
        done_id: _run(status=PipelineRunStatus.DATASET_PROCESSING_COMPLETED, created_at=old),
    }
    monkeypatch.setattr(
        status_module, "get_latest_pipeline_runs_by_datasets", AsyncMock(return_value=runs)
    )

    result = await get_pipeline_progress([stuck_id, fine_id, done_id], "cognify_pipeline")

    assert result[str(stuck_id)]["stalled"] is True
    assert result[str(fine_id)]["stalled"] is False
    assert result[str(done_id)]["stalled"] is False
    # The existing keys are untouched.
    assert set(result[str(stuck_id)]) == {"status", "progress", "stalled"}


# --- settings ---------------------------------------------------------------------------------------


def test_settings_defaults_and_overrides(monkeypatch):
    monkeypatch.delenv("PIPELINE_PROGRESS_INTERVAL_SECONDS", raising=False)
    monkeypatch.delenv("PIPELINE_STALLED_AFTER_SECONDS", raising=False)
    assert get_progress_interval_seconds() == DEFAULT_PROGRESS_INTERVAL_SECONDS == 30.0
    assert get_stalled_after_seconds() == DEFAULT_STALLED_AFTER_SECONDS == 900.0

    monkeypatch.setenv("PIPELINE_PROGRESS_INTERVAL_SECONDS", "5")
    monkeypatch.setenv("PIPELINE_STALLED_AFTER_SECONDS", "120.5")
    assert get_progress_interval_seconds() == 5.0
    assert get_stalled_after_seconds() == 120.5


@pytest.mark.parametrize("bad", ["", "  ", "abc", "0", "-5", "nan-ish"])
def test_bad_settings_fall_back_to_defaults(monkeypatch, bad):
    monkeypatch.setenv("PIPELINE_PROGRESS_INTERVAL_SECONDS", bad)
    monkeypatch.setenv("PIPELINE_STALLED_AFTER_SECONDS", bad)

    assert get_progress_interval_seconds() == DEFAULT_PROGRESS_INTERVAL_SECONDS
    assert get_stalled_after_seconds() == DEFAULT_STALLED_AFTER_SECONDS
