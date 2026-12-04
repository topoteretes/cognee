import asyncio
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable
from typing import Any

from cognee.modules.data.methods.get_authorized_existing_datasets import (
    get_authorized_existing_datasets,
)
from cognee.modules.pipelines.exceptions import AfterRunHookError
from cognee.modules.pipelines.models.PipelineRunInfo import PipelineRunCompleted, PipelineRunErrored
from cognee.modules.pipelines.queues.pipeline_run_info_queues import push_to_queue
from cognee.modules.pipelines.run_cancellation import registered_run
from cognee.modules.users.methods.get_default_user import get_default_user
from cognee.shared.logging_utils import get_logger

logger = get_logger("pipeline_execution_mode")

AsyncGenLike = (
    AsyncIterable[Any]
    | AsyncGenerator[Any, None]
    | Callable[..., AsyncIterable[Any]]
    | Callable[..., AsyncGenerator[Any, None]]
)

# Strong refs for fire-and-forget background pipeline tasks. The event loop only
# keeps weak references to tasks, so without anchoring here Python's gc can collect
# an in-flight task before it completes, silently aborting the background run. Tasks
# remove themselves on done, so this set's size tracks currently-running pipelines.
_BACKGROUND_PIPELINE_TASKS: set[asyncio.Task] = set()


async def run_pipeline_blocking(pipeline: AsyncGenLike, **params) -> dict[str, Any]:
    """
    Execute a pipeline synchronously (blocking until all results are consumed).

    This function iterates through the given pipeline (an async generator/iterable)
    until completion, aggregating the run information for each dataset.

    Args:
        pipeline (AsyncGenLike): The pipeline generator or callable producing async run information.
        **params: Arbitrary keyword arguments to be passed to the pipeline if it is callable.

    Returns:
        Dict[str, Any]:
            - If multiple datasets are processed, a mapping of dataset_id -> last run_info.
            - If no dataset_id is present in run_info, the run_info itself is returned.

    Raises:
        AfterRunHookError: carrying that same mapping as ``run_info``, each failed
            dataset's completed run with its reason as ``after_run_error``.
    """
    agen = pipeline(**params) if callable(pipeline) else pipeline

    total_run_info: dict[str, Any] = {}

    try:
        async for run_info in agen:
            dataset_id = getattr(run_info, "dataset_id", None)
            if dataset_id:
                total_run_info[dataset_id] = run_info
            else:
                total_run_info = run_info
    except AfterRunHookError as error:
        for dataset_id, reason in error.reasons.items():
            run_info = total_run_info.get(dataset_id)
            if isinstance(run_info, PipelineRunCompleted):
                run_info.after_run_error = reason
        error.run_info = total_run_info
        raise

    return total_run_info


async def run_pipeline_as_background_process(
    pipeline: AsyncGenLike,
    **params,
) -> dict[str, Any]:
    """
    Execute one or more pipelines as background tasks.

    This function:
        1. Starts pipelines for each dataset (if multiple datasets are provided).
        2. Returns the initial "started" run information immediately.
        3. Continues executing the pipelines in the background,
           pushing run updates to a queue until each completes.

    Args:
        pipeline (AsyncGenLike): The pipeline generator or callable producing async run information.
        **params: Arbitrary keyword arguments to be passed to the pipeline if it is callable.
                  Expected to include "datasets", which may be a single dataset ID (str)
                  or a list of dataset IDs.

    Returns:
        Dict[str, Any]: A mapping of dataset_id -> initial run_info (with payload removed for serialization).
    """

    datasets = params.get("datasets", None)

    if not datasets:
        # If no datasets are provided, get all datasets user has write access to and run pipelines for all of them
        user = params.get("user", None)
        if user is None:
            user = await get_default_user()
        dataset_objects = await get_authorized_existing_datasets(None, "write", user)
        datasets = [dataset.id for dataset in dataset_objects]
    elif isinstance(datasets, str):
        datasets = [datasets]

    pipeline_run_started_info = {}

    async def close_runs(pipeline_list):
        for pipeline_run in pipeline_list:
            close = getattr(pipeline_run, "aclose", None)
            if close is not None:
                try:
                    await close()
                except Exception:
                    logger.exception("Failed to close a background pipeline")

    async def drain(pipeline_run):
        try:
            async for pipeline_run_info in pipeline_run:
                push_to_queue(pipeline_run_info.pipeline_run_id, pipeline_run_info)
        except AfterRunHookError:
            # The run completed, so the next datasets still run. Nothing
            # awaits this task, so the log is where the failure surfaces.
            logger.exception("The step after a completed background pipeline run failed")

    async def handle_rest_of_the_run(pipeline_list):
        try:
            for pipeline_run, started in zip(pipeline_list, started_runs):
                # Each dataset's run is driven by its own registered task, so a cancel
                # (run_cancellation.request_cancel) stops that run alone; the next
                # datasets still run.
                drain_task = asyncio.create_task(drain(pipeline_run))
                with registered_run(
                    started.dataset_id, started.pipeline_run_id, drain_task
                ) as active:
                    try:
                        await asyncio.wait({drain_task})
                    except asyncio.CancelledError:
                        # Shutdown: stop the run being driven, then stop altogether.
                        if not active.cancel_requested:
                            drain_task.cancel()
                        await asyncio.gather(drain_task, return_exceptions=True)
                        raise
                    finally:
                        # A task cancelled before its first step never enters the
                        # primed generator. Close it while the cancel reason is registered.
                        await close_runs([pipeline_run])
                if drain_task.cancelled():
                    logger.info(
                        "Background pipeline run %s on dataset %s was cancelled",
                        started.pipeline_run_id,
                        started.dataset_id,
                    )
                    continue
                drain_task.result()
        finally:
            await close_runs(pipeline_list)

    # Every primed generator owns a run and must be closed if a later setup fails.
    pipeline_list = []
    started_runs = []
    try:
        for dataset in datasets:
            call_params = dict(params)
            if "datasets" in call_params:
                call_params["datasets"] = dataset
            pipeline_run = pipeline(**call_params) if callable(pipeline) else pipeline
            pipeline_list.append(pipeline_run)
            run_info = await anext(pipeline_run)
            started_runs.append(run_info)
            pipeline_run_started_info[run_info.dataset_id] = run_info
            if run_info.payload:
                run_info.payload = []
    except BaseException:
        await close_runs(pipeline_list)
        raise

    # Send all started pipelines to execute one by one in background
    task = asyncio.create_task(handle_rest_of_the_run(pipeline_list=pipeline_list))
    _BACKGROUND_PIPELINE_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_PIPELINE_TASKS.discard)
    # Publish the active driver's registration before the caller can cancel it.
    await asyncio.sleep(0)

    return pipeline_run_started_info


def get_pipeline_executor(
    run_in_background: bool = False,
) -> Callable[..., Awaitable[dict[str, Any]]]:
    """
    Return the appropriate pipeline runner.

    Usage:
        run_fn = get_run_pipeline_fn(run_in_background=True)
        result = await run_fn(pipeline, **params)
    """
    return run_pipeline_as_background_process if run_in_background else run_pipeline_blocking
