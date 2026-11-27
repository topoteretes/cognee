"""Cognify processing mode: one policy over the existing concurrency knobs (FR-0025).

``processing_mode="sequential"`` is not a second pipeline. It resolves the three controls
that bound memory on a small host to their lowest values and hands them to the machinery that
already exists:

* ``data_per_batch`` -> the ``asyncio.Semaphore`` in ``run_tasks`` (data items at once)
* ``chunks_per_batch`` -> the ``batch_size`` of the extraction / storage tasks
* GLiNER runtime batch -> ``get_gliner_demo_tasks(gliner_batch_size=...)``, internal only

Every surface (SDK, HTTP, CLI, team helper) calls into this module so the rules cannot
diverge:

* An omitted mode resolves to the ``COGNIFY_PROCESSING_MODE`` default, then ``parallel``.
* Within ONE call, ``processing_mode="sequential"`` plus an explicit ``data_per_batch`` or
  ``chunks_per_batch`` above 1 is rejected before any work starts: the mode is a guarantee.
  An explicit ``1`` is redundant but allowed.
* The environment value is only a default. A per-call numeric value overrides it (the mode
  then fills in whatever the caller left unset), and it never causes a conflict error.
* Parallel mode leaves every default exactly as it was.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ProcessingMode = Literal["parallel", "sequential"]
PROCESSING_MODES: tuple[str, ...] = ("parallel", "sequential")

# Existing default for data items processed concurrently within a dataset.
DEFAULT_DATA_PER_BATCH = 20


class ProcessingModeError(ValueError):
    """Raised for an invalid mode, a non-positive numeric control, or a mode/numeric conflict."""


@dataclass(frozen=True)
class ProcessingPlan:
    """The resolved controls for one cognify call.

    ``chunks_per_batch`` is ``None`` when nothing asked for a value, so the task builders keep
    resolving their own existing defaults (config value, then 2000 / 100 / 10 per pipeline).
    ``gliner_batch_size`` is ``None`` outside sequential mode for the same reason.
    """

    mode: ProcessingMode
    data_per_batch: int
    chunks_per_batch: int | None
    gliner_batch_size: int | None


def validate_processing_mode(value: object) -> ProcessingMode | None:
    """Return ``value`` if it is ``None`` or a known mode, else raise ``ProcessingModeError``."""
    if value is None:
        return None
    if value not in PROCESSING_MODES:
        raise ProcessingModeError(
            f"Invalid processing_mode {value!r}; expected one of {list(PROCESSING_MODES)} or None."
        )
    return value  # type: ignore[return-value]


def validate_positive_int(name: str, value: object) -> int | None:
    """Return ``value`` if it is ``None`` or a positive int, else raise ``ProcessingModeError``."""
    if value is None:
        return None
    # bool is an int subclass; True would silently mean 1.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProcessingModeError(f"{name} must be a positive integer, got {value!r}.")
    if value < 1:
        raise ProcessingModeError(f"{name} must be a positive integer, got {value}.")
    return value


def check_processing_request(
    processing_mode: object = None,
    data_per_batch: object = None,
    chunks_per_batch: object = None,
) -> None:
    """Validate one call's arguments. Pure: reads no configuration and starts no work.

    Raises ``ProcessingModeError`` for an unknown mode, a non-positive control, or an explicit
    ``sequential`` combined with a control above 1. HTTP DTOs call this from a model
    validator (HTTP 400 on the real server, which reports validation errors as 400); the SDK
    calls it through ``resolve_processing_plan``.
    """
    mode = validate_processing_mode(processing_mode)
    data = validate_positive_int("data_per_batch", data_per_batch)
    chunks = validate_positive_int("chunks_per_batch", chunks_per_batch)

    if mode != "sequential":
        return
    conflicts = [
        f"{name}={value}"
        for name, value in (("data_per_batch", data), ("chunks_per_batch", chunks))
        if value is not None and value > 1
    ]
    if conflicts:
        raise ProcessingModeError(
            "processing_mode='sequential' processes one data item and one chunk batch at a "
            f"time, so it cannot be combined with {', '.join(conflicts)}. Drop the numeric "
            "value (or pass 1), or use processing_mode='parallel'."
        )


def resolve_processing_mode(
    processing_mode: ProcessingMode | None = None, config=None
) -> ProcessingMode:
    """The effective mode: the explicit argument, else COGNIFY_PROCESSING_MODE, else parallel."""
    explicit = validate_processing_mode(processing_mode)
    if explicit is not None:
        return explicit
    if config is None:
        from cognee.modules.cognify.config import get_cognify_config

        config = get_cognify_config()
    return validate_processing_mode(getattr(config, "processing_mode", None)) or "parallel"


def resolve_processing_plan(
    processing_mode: ProcessingMode | None = None,
    data_per_batch: int | None = None,
    chunks_per_batch: int | None = None,
    config=None,
) -> ProcessingPlan:
    """Resolve one call's arguments plus the environment default into a ``ProcessingPlan``."""
    check_processing_request(processing_mode, data_per_batch, chunks_per_batch)
    mode = resolve_processing_mode(processing_mode, config)

    if mode == "sequential":
        return ProcessingPlan(
            mode=mode,
            data_per_batch=data_per_batch if data_per_batch is not None else 1,
            chunks_per_batch=chunks_per_batch if chunks_per_batch is not None else 1,
            gliner_batch_size=1,
        )
    return ProcessingPlan(
        mode=mode,
        data_per_batch=data_per_batch if data_per_batch is not None else DEFAULT_DATA_PER_BATCH,
        chunks_per_batch=chunks_per_batch,
        gliner_batch_size=None,
    )
