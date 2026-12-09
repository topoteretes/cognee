from datetime import datetime, timezone
from uuid import UUID

from cognee.modules.pipelines.models import PipelineRunStatus
from cognee.modules.pipelines.operations.progress_settings import get_stalled_after_seconds

from ..methods import get_latest_pipeline_runs_by_datasets


def _as_utc(value) -> datetime | None:
    """Parse an ISO string or datetime into an aware UTC datetime; None when unusable."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    return (
        value.replace(tzinfo=timezone.utc)
        if value.tzinfo is None
        else value.astimezone(timezone.utc)
    )


def is_run_stalled(
    run, now: datetime | None = None, threshold_seconds: float | None = None
) -> bool:
    """Whether a STARTED run has shown no progress event for longer than the threshold.

    A read-time judgement that changes no run state. The reference time is the run's last
    progress event (``progress.last_progress_at``), falling back to when the run started: a
    run that never wrote a snapshot (for example one killed during its first item) is judged
    from its start. It says "no progress for a while", not "failed": a single long task
    (one huge batch) emits no events while it works, so tune PIPELINE_STALLED_AFTER_SECONDS to
    the longest task you expect. A terminal run is never stalled.
    """
    if getattr(run, "status", None) != PipelineRunStatus.DATASET_PROCESSING_STARTED:
        return False
    progress = (getattr(run, "run_info", None) or {}).get("progress") or {}
    reference = _as_utc(progress.get("last_progress_at")) or _as_utc(
        getattr(run, "created_at", None)
    )
    if reference is None:
        return False
    now = now or datetime.now(timezone.utc)
    threshold = get_stalled_after_seconds() if threshold_seconds is None else threshold_seconds
    return (now - reference).total_seconds() > threshold


async def get_pipeline_status(
    dataset_ids: list[UUID],
    pipeline_name: str,
    include_error_detail: bool = False,
):
    runs = await get_latest_pipeline_runs_by_datasets(dataset_ids, pipeline_name)

    if include_error_detail:
        return {
            str(dataset_id): (
                {
                    "status": run.status,
                    "reason": run.error_class,
                    "error": run.error_message,
                }
                if run.status == PipelineRunStatus.DATASET_PROCESSING_ERRORED
                else run.status
            )
            for dataset_id, run in runs.items()
        }

    return {str(dataset_id): run.status for dataset_id, run in runs.items()}


async def get_pipeline_progress(
    dataset_ids: list[UUID],
    pipeline_name: str,
    include_error_detail: bool = False,
):
    """Same latest-run lookup as get_pipeline_status, plus the in-flight
    progress snapshot (see log_pipeline_run_progress). A separate function —
    and a separate /status/progress endpoint — rather than a flag on
    get_pipeline_status/get_status, so neither call's response shape ever
    branches at runtime on how it was called.

    run_info["progress"] is written incrementally as items/stages complete
    (see run_tasks.py / run_tasks_data_item.py); it is only present while a
    run is STARTED, so absence just means "no progress ticks yet" rather
    than an error.

    ``stalled`` is derived here, at read time, from the run's last progress event
    (see ``is_run_stalled``); it is False for any run that is not STARTED.
    """
    runs = await get_latest_pipeline_runs_by_datasets(dataset_ids, pipeline_name)

    return {
        str(dataset_id): {
            "status": run.status,
            "progress": (run.run_info or {}).get("progress"),
            "stalled": is_run_stalled(run),
        }
        for dataset_id, run in runs.items()
    }
