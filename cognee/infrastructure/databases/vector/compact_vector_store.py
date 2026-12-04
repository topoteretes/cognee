"""Vector store compaction at the end of a cognify run."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

from cognee.shared.logging_utils import get_logger

from .get_vector_engine import get_vector_engine_async

logger = get_logger("compact_vector_store")


def _summarize(stats: dict) -> str:
    if "skipped" in stats:
        return f"skipped ({stats['skipped']})"
    per_collection = [value for value in stats.values() if isinstance(value, dict)]
    removed = sum(int(value.get("fragments_removed", 0) or 0) for value in per_collection)
    added = sum(int(value.get("fragments_added", 0) or 0) for value in per_collection)
    pending_tasks = sum(
        max(0, int(value.get("planned_tasks", 0) or 0) - int(value.get("executed_tasks", 0) or 0))
        for value in per_collection
    )
    versions = sum(int(value.get("old_versions_removed", 0) or 0) for value in per_collection)
    pending_versions = sum(int(value.get("versions_pending", 0) or 0) for value in per_collection)
    return (
        f"{len(per_collection)} collection(s), fragments {removed} -> {added}, "
        f"{versions} old version(s) removed, left for later runs: {pending_tasks} task(s) "
        f"and {pending_versions} version(s)"
    )


def _did_work(stats: dict) -> bool:
    return any(
        isinstance(value, dict)
        and (
            int(value.get("executed_tasks", 0) or 0) > 0
            or int(value.get("old_versions_removed", 0) or 0) > 0
        )
        for value in stats.values()
    )


async def _wait_out(pass_task: asyncio.Future) -> None:
    """Wait for ``pass_task`` to finish, absorbing any further cancellations."""
    while not pass_task.done():
        try:
            await asyncio.wait({pass_task})
        except asyncio.CancelledError:
            continue


async def compact_vector_store() -> dict | None:
    """Compact the vector store bound to the current (dataset) context.

    Adapters that reclaim nothing on their own (LanceDB) implement ``compact``;
    for the rest it is ``VectorDBInterface``'s no-op. A failure raises; the
    cognify run it follows is already recorded as completed.

    Cancellation is not allowed to leave the pass running: in local mode the
    compaction runs in a thread and in subprocess mode inside the worker, and
    neither stops when this
    coroutine is cancelled. Leaving the dataset context right after would
    close the adapter (and its worker) under a rewrite that is still
    committing. So the pass is shielded and, on cancel, waited out -- through
    any further cancels -- before the cancellation propagates. That wait is
    short because a pass is bounded (``lancedb_compaction_max_tasks_per_run``
    and ``lancedb_compaction_max_versions_per_run`` in ``VectorConfig``).
    """
    vector_engine = await get_vector_engine_async()
    pass_task = asyncio.ensure_future(vector_engine.compact())
    try:
        stats = await asyncio.shield(pass_task)
    except asyncio.CancelledError:
        await _wait_out(pass_task)
        if not pass_task.cancelled() and pass_task.exception() is not None:
            logger.warning(
                "Vector store compaction failed during cancellation: %s", pass_task.exception()
            )
        raise
    if isinstance(stats, dict):
        (logger.info if _did_work(stats) else logger.debug)(
            "Vector store compaction: %s", _summarize(stats)
        )
    return stats


class PeriodicCompaction:
    """Bound a long run's LanceDB version growth by compacting while it works.

    ``maybe_compact`` is awaited after every completed pipeline item (FR-0026);
    it evaluates the cadence at item-completion boundaries and runs the same
    bounded pass as :func:`compact_vector_store` once ``every_n_items`` items
    have completed or ``interval_seconds`` have passed since the previous
    pass, whichever comes first. Both 0 disables the trigger. A periodic-pass
    failure is logged and never fails the item or the run. The explicit
    end-of-run flush propagates its failure.

    Concurrent calls (parallel mode, or an executor reporting a batch) are
    serialized, so only one pass runs at a time and the cadence counters are
    exact.
    """

    def __init__(
        self,
        interval_seconds: int,
        every_n_items: int,
        *,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._interval = interval_seconds
        self._every_n = every_n_items
        self._clock = clock
        self._items = 0
        self._last_pass = clock()
        self._lock = asyncio.Lock()

    @classmethod
    def from_config(cls) -> PeriodicCompaction:
        """The cadence configured by ``VectorConfig`` (env-backed, FR-0026)."""
        from cognee.infrastructure.databases.vector.config import get_vectordb_config

        config = get_vectordb_config()
        return cls(
            interval_seconds=config.pipeline_compaction_interval_seconds,
            every_n_items=config.pipeline_compaction_every_n_items,
        )

    async def maybe_compact(self, items: int = 1) -> None:
        """Count ``items`` completed and compact when the cadence says it is due."""
        if self._every_n <= 0 and self._interval <= 0:
            return
        async with self._lock:
            self._items += max(0, int(items))
            due_by_items = self._every_n > 0 and self._items >= self._every_n
            due_by_time = self._interval > 0 and self._clock() - self._last_pass >= self._interval
            if not (due_by_items or due_by_time):
                return
            await self._pass(suppress_errors=True)

    async def flush(self) -> None:
        """Compact now, regardless of the cadence; report a final-pass failure."""
        async with self._lock:
            await self._pass(suppress_errors=False)

    async def _pass(self, *, suppress_errors: bool) -> None:
        self._items = 0
        self._last_pass = self._clock()
        try:
            await compact_vector_store()
        except Exception:
            if not suppress_errors:
                raise
            logger.exception(
                "Periodic vector store compaction failed; the run continues "
                "(the end-of-run pass reports a failure)."
            )
