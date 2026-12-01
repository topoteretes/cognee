"""Opt-in per-step timing for the cognify store step (FR-0026).

Set ``COGNEE_STEP_TIMING=true`` and every ``add_data_points`` call logs one line,
``add_data_points timing``, with the wall time of each of its steps in milliseconds plus the
node and edge counts. Disabled (the default) the cost is one environment lookup per call and a
``ContextVar`` read per instrumented step; nothing is logged or stored.

Two kinds of numbers appear in the line:

* wall steps (``graph_expand``, ``graph_nodes``, ``vector_nodes``, ...): one timer around a
  stage of ``add_data_points``; they add up to about ``total_ms``.
* inner steps (``lance_embed``, ``lance_lock_wait``, ``lance_lookup``, ``lance_merge``,
  ``lance_optimize``): summed over every call made inside the wall steps. Indexing runs several
  batches concurrently, so their sum can exceed the wall time of the step that contains them.
"""

from __future__ import annotations

import functools
import os
import time
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from cognee.shared.logging_utils import get_logger

logger = get_logger("step_timing")

ENV_VAR = "COGNEE_STEP_TIMING"


class StepTimings:
    """Milliseconds per named step and plain counters for one instrumented call."""

    def __init__(self) -> None:
        self.milliseconds: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    def add(self, name: str, seconds: float) -> None:
        self.milliseconds[name] = self.milliseconds.get(name, 0.0) + seconds * 1000.0


_current: ContextVar[StepTimings | None] = ContextVar("cognee_step_timings", default=None)


def step_timing_enabled() -> bool:
    return os.environ.get(ENV_VAR, "").strip().lower() in ("1", "true", "yes", "on")


def record_step(name: str, seconds: float) -> None:
    """Add ``seconds`` to ``name`` when a timed call is active (otherwise a no-op)."""
    timings = _current.get()
    if timings is not None:
        timings.add(name, seconds)


def note_counts(**counts: int) -> None:
    """Attach counters (rows, nodes, ...) to the active timed call, if any."""
    timings = _current.get()
    if timings is not None:
        timings.counts.update(counts)


@contextmanager
def timed_step(name: str):
    """Time the enclosed block under ``name`` when a timed call is active."""
    if _current.get() is None:
        yield
        return
    started = time.perf_counter()
    try:
        yield
    finally:
        record_step(name, time.perf_counter() - started)


def log_step_timings(label: str) -> Callable:
    """Decorate an async function so each call logs its step timings (see module doc)."""

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            if not step_timing_enabled():
                return await func(*args, **kwargs)

            timings = StepTimings()
            token = _current.set(timings)
            started = time.perf_counter()
            try:
                return await func(*args, **kwargs)
            finally:
                _current.reset(token)
                fields = {name: round(ms, 1) for name, ms in timings.milliseconds.items()}
                logger.info(
                    f"{label} timing",
                    total_ms=round((time.perf_counter() - started) * 1000.0, 1),
                    **timings.counts,
                    **fields,
                )

        return wrapper

    return decorator
