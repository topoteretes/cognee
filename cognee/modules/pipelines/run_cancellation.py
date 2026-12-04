"""Process-local registry of the background tasks that drive pipeline runs.

A run is cancelled by cancelling the task that drives it, never by taking its
dataset lock: the run holds that lock until it ends. The cancelled run tears
itself down through ``run_tasks``' own error path (rollback, terminal ERRORED
row, ownership release), and ``is_cancel_requested`` lets that path record the
run as cancelled rather than interrupted.

Only background runs register (``run_pipeline_as_background_process``), and
only in the process that executes them; a run driven elsewhere is not found.
"""

import asyncio
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from uuid import UUID


@dataclass
class ActiveRun:
    task: asyncio.Task
    pipeline_run_id: UUID
    cancel_requested: bool = False


# Guarded by a threading.Lock like the dataset lock registry: background runs
# may be driven on more than one event loop.
_active_runs: dict[UUID, ActiveRun] = {}
_active_runs_guard = threading.Lock()


@contextmanager
def registered_run(
    dataset_id: UUID, pipeline_run_id: UUID, task: asyncio.Task
) -> Iterator[ActiveRun]:
    """Register ``task`` as the driver of ``pipeline_run_id`` on ``dataset_id`` while the block runs."""
    active = ActiveRun(task=task, pipeline_run_id=pipeline_run_id)
    with _active_runs_guard:
        _active_runs[dataset_id] = active
    try:
        yield active
    finally:
        with _active_runs_guard:
            if _active_runs.get(dataset_id) is active:
                del _active_runs[dataset_id]


def request_cancel(dataset_id: UUID, pipeline_run_id: UUID) -> bool:
    """Cancel the task driving ``pipeline_run_id``; False when this process does not drive it."""
    with _active_runs_guard:
        active = _active_runs.get(dataset_id)
        if active is None or active.pipeline_run_id != pipeline_run_id or active.task.done():
            return False
        if active.cancel_requested:
            return True
        active.cancel_requested = True
        active.task.get_loop().call_soon_threadsafe(active.task.cancel)
    return True


def is_cancel_requested(dataset_id: UUID) -> bool:
    """Whether the run currently driven on ``dataset_id`` in this process was asked to cancel."""
    with _active_runs_guard:
        active = _active_runs.get(dataset_id)
        return active is not None and active.cancel_requested
