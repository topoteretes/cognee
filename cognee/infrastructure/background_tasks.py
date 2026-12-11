"""Process-wide registry of fire-and-forget background tasks.

Cognee runs several operations as detached ``asyncio`` tasks: background
``remember(run_in_background=True)`` runs and the session bridge that
``remember(session_id=...)`` starts, background improve runs, session
agent-context extraction, and integration work (webhook handling, install
hooks, syncs, Slack mention handlers, Linear token-refresh retries).
Registering them here gives one place to wait for all of them. Background
pipeline runs (``cognify``/``add`` with ``run_in_background=True``) and
``cognee.sync()`` anchor their tasks only in their own module-level sets and
are not registered here, so the drain below does not wait for them.

* :func:`register_background_task` holds a strong reference to a task until it
  finishes. The event loop keeps only a weak reference (#4312), so this keeps
  the task from being garbage-collected mid-run. Launchers that keep their own
  set (``remember``, the integrations) call it in addition to that set.
* :func:`start_detached_background_task` starts and registers work that a
  pipeline task leaves behind, without the dataset locks and file claims of
  the run that started it.
* :func:`wait_for_background_tasks` awaits every registered task on the
  current event loop, including tasks they start while it waits. The FastAPI
  lifespan calls it on shutdown, bounded by ``BACKGROUND_DRAIN_TIMEOUT_SECONDS``
  and before closing the database engines, so an in-flight improve is not cut
  off by process exit. It is exported as
  ``cognee.wait_for_background_tasks()`` so scripts and tests can let background
  work finish before reading its results or exiting.
* :func:`pending_background_tasks` reports how many registered tasks are still
  running.

Nothing here cancels a task: a timeout reports ``False`` and leaves the work
running.
"""

from __future__ import annotations

import asyncio
import contextvars
import time
from collections.abc import Coroutine
from typing import Any

from cognee.shared.logging_utils import get_logger

logger = get_logger("background_tasks")

_BACKGROUND_TASKS: set[asyncio.Task] = set()


def register_background_task(task: asyncio.Task) -> asyncio.Task:
    """Anchor ``task`` until it finishes and return it unchanged.

    A registered task is kept alive and awaited by :func:`wait_for_background_tasks`.
    The drain does not re-raise task failures, so the task body must record its own
    errors.
    """
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return task


def start_detached_background_task(work: Coroutine[Any, Any, Any]) -> asyncio.Task:
    """Start ``work`` as a registered background task that is no part of the caller's run.

    For work a pipeline task starts and does not wait for. A task normally
    inherits the caller's context, and with it the dataset locks the caller
    holds and its claims on stored files. The work would then skip the lock of
    a dataset its caller is still writing to, and claim files in a scope that
    ends before it does. Here it starts without both, so it waits for the lock
    like any other operation.
    """
    from cognee.infrastructure.files.stored_file_claims import leave_claim_scope
    from cognee.infrastructure.locks.dataset_lock import held_datasets

    def leave_caller_scopes() -> None:
        held_datasets.set(frozenset())
        leave_claim_scope()

    context = contextvars.copy_context()
    context.run(leave_caller_scopes)
    return register_background_task(context.run(asyncio.create_task, work))


def _pending_on_current_loop() -> set[asyncio.Task]:
    """Registered tasks that are still running on the calling event loop.

    Tasks from another loop (a previous ``asyncio.run``) cannot be awaited
    from here and are left to their own loop.
    """
    loop = asyncio.get_running_loop()
    pending: set[asyncio.Task] = set()
    for task in list(_BACKGROUND_TASKS):
        if task.done():
            _BACKGROUND_TASKS.discard(task)
            continue
        try:
            if task.get_loop() is not loop:
                continue
        except RuntimeError:
            continue
        pending.add(task)
    return pending


def pending_background_tasks() -> int:
    """Number of registered tasks that have not finished yet, across all event loops."""
    return sum(1 for task in _BACKGROUND_TASKS if not task.done())


async def wait_for_background_tasks(timeout: float | None = None) -> bool:
    """Wait until every registered background task has finished.

    Tasks may launch further background tasks while draining (a background
    remember that fires an improve), so the wait loops until the registry is
    empty. Task failures are the launcher's business — each background body
    records its own error — so they are not re-raised here.

    Only tasks on the calling event loop are awaited; tasks left on an earlier
    loop (a previous ``asyncio.run``) are skipped.

    Returns ``True`` when everything finished, ``False`` when ``timeout``
    seconds elapsed with work still pending (``None`` waits without a limit).
    Nothing is cancelled either way.
    """
    deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)

    while True:
        pending = _pending_on_current_loop()
        if not pending:
            return True

        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            logger.warning(
                "wait_for_background_tasks: %d task(s) still running after %.1fs",
                len(pending),
                timeout or 0.0,
            )
            return False

        done, _ = await asyncio.wait(pending, timeout=remaining)
        for task in done:
            # Consume the result so a failed task does not log "exception was
            # never retrieved" — the launcher already recorded the error.
            if not task.cancelled():
                task.exception()
        # A timeout fall-through is reported by the deadline check above.
