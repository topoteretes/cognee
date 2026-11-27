"""Timing knobs for in-flight pipeline progress (FR-0025).

``PIPELINE_PROGRESS_INTERVAL_SECONDS`` bounds how often ``run_tasks`` writes a progress
snapshot to the relational database, independent of item count: at most one write per interval
per run (plus the existing count-based ticks). ``PIPELINE_STALLED_AFTER_SECONDS`` is how long a
``STARTED`` run may go without any progress event before ``/datasets/status/progress`` reports
``stalled: true``. The hint is derived at read time; it changes no run state.
"""

import os

DEFAULT_PROGRESS_INTERVAL_SECONDS = 30.0
DEFAULT_STALLED_AFTER_SECONDS = 900.0


def _positive_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def get_progress_interval_seconds() -> float:
    return _positive_float_env(
        "PIPELINE_PROGRESS_INTERVAL_SECONDS", DEFAULT_PROGRESS_INTERVAL_SECONDS
    )


def get_stalled_after_seconds() -> float:
    return _positive_float_env("PIPELINE_STALLED_AFTER_SECONDS", DEFAULT_STALLED_AFTER_SECONDS)
