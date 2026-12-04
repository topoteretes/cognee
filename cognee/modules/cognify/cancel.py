"""Cancel a running background cognify run.

The run is stopped by cancelling the task that drives it
(``run_cancellation.request_cancel``); the run then rolls back its unfinished
items, keeps the completed ones and records itself ERRORED with
``CancelledPipelineRunError``. This module never takes the dataset lock: the
run holds it until it ends, so waiting for it would wait for the whole run.
"""

from uuid import UUID

from fastapi import status

from cognee.exceptions import CogneeValidationError
from cognee.modules.pipelines.methods import get_pipeline_run_by_dataset
from cognee.modules.pipelines.models import PipelineRunStatus
from cognee.modules.pipelines.run_cancellation import request_cancel
from cognee.shared.logging_utils import get_logger
from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME

logger = get_logger("cognify.cancel")


class CognifyNotRunningError(CogneeValidationError):
    """The dataset has no cognify run in progress."""

    def __init__(self, dataset_id: UUID):
        super().__init__(
            f"Dataset {dataset_id} has no cognify run in progress.",
            "CognifyNotRunningError",
            status.HTTP_409_CONFLICT,
            log_level="INFO",
        )


class CognifyRunNotCancellableError(CogneeValidationError):
    """The dataset's cognify run is in progress but not driven by this process."""

    def __init__(self, dataset_id: UUID, pipeline_run_id: UUID):
        super().__init__(
            f"Cognify run {pipeline_run_id} on dataset {dataset_id} is not a background run "
            "of this API process, so it cannot be cancelled here. Only runs started with "
            "run_in_background=true can be cancelled; a run whose process is gone is closed "
            "by abandoned-run recovery.",
            "CognifyRunNotCancellableError",
            status.HTTP_409_CONFLICT,
            log_level="INFO",
        )


async def request_cognify_cancel(dataset_id: UUID) -> UUID:
    """Ask the dataset's running cognify run to stop; return its ``pipeline_run_id``.

    Returns once the cancel is requested, not when the run has closed: the run's
    rollback can take minutes on a large document. Callers authorize write access
    on the dataset first.

    Raises:
        CognifyNotRunningError: the dataset's latest cognify run is not in progress.
        CognifyRunNotCancellableError: the run is in progress but this process does
            not drive it as a background run.
    """
    latest_run = await get_pipeline_run_by_dataset(dataset_id, COGNIFY_PIPELINE_NAME)
    if latest_run is None or latest_run.status != PipelineRunStatus.DATASET_PROCESSING_STARTED:
        raise CognifyNotRunningError(dataset_id)

    if not request_cancel(dataset_id, latest_run.pipeline_run_id):
        raise CognifyRunNotCancellableError(dataset_id, latest_run.pipeline_run_id)

    logger.info(
        "Cancel requested for cognify run %s on dataset %s",
        latest_run.pipeline_run_id,
        dataset_id,
    )
    return latest_run.pipeline_run_id
