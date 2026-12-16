import asyncio
from contextlib import aclosing

from cognee import __version__ as cognee_version
from cognee.infrastructure.engine import DataPoint
from cognee.modules.observability import (
    COGNEE_PIPELINE_TASK_NAME,
    COGNEE_RESULT_COUNT,
    COGNEE_RESULT_SUMMARY,
    new_span,
)
from cognee.modules.observability import OtelStatusCode as StatusCode
from cognee.modules.pipelines.models import PipelineContext
from cognee.modules.pipelines.provenance_config import get_provenance_config
from cognee.modules.users.models import User
from cognee.shared.logging_utils import get_logger
from cognee.shared.utils import send_telemetry, telemetry_exception_properties, telemetry_guard

from ..tasks.task import Task

logger = get_logger("run_tasks_base")


def _build_result_summary(executable, task_name: str, count: int) -> str:
    """Build a human-readable result summary for a completed task.

    Reads the ``__task_summary__`` attribute set by the ``@task_summary``
    decorator.  Falls back to a generic message when no template is defined.
    """
    template = getattr(executable, "__task_summary__", None)
    if template:
        return template.format(n=count)
    return f"{task_name} produced {count} result(s)"


def _stamp_provenance(
    data,
    pipeline_name,
    task_name,
    visited=None,
    node_set=None,
    user_label=None,
    content_hash=None,
    task_index=None,
):
    """Recursively stamp DataPoints with provenance. Only sets if currently None.

    The ``visited`` set should be persisted across task calls (via
    PipelineContext._provenance_visited) so that DataPoints stamped in
    earlier stages are skipped in later ones.

    ``task_index`` (when provided and > 0) is written to ``topological_rank``
    for any DataPoint whose rank is the default sentinel (None or 0). This lets
    the visualization lay nodes out in pipeline order.
    """
    if visited is None:
        visited = set()

    if isinstance(data, DataPoint):
        obj_id = id(data)
        if obj_id in visited:
            return
        visited.add(obj_id)

        if data.source_pipeline is None:
            data.source_pipeline = pipeline_name
        if data.source_task is None:
            data.source_task = task_name
        if data.source_user is None and user_label is not None:
            data.source_user = user_label

        # topological_rank defaults to 0 on DataPoint; treat 0 the same as
        # None (unset) so legacy pipelines that already produced rank-0 nodes
        # get a real value the first time they pass through this stamper.
        if task_index is not None and task_index > 0:
            current_rank = getattr(data, "topological_rank", None)
            if current_rank is None or current_rank == 0:
                data.topological_rank = task_index

        # Propagate node_set from parent or pick up from this data point
        current_node_set = node_set
        if data.source_node_set is not None:
            current_node_set = data.source_node_set
        elif current_node_set is not None and data.source_node_set is None:
            data.source_node_set = current_node_set

        # Propagate content_hash from parent or pick up from this data point
        current_hash = content_hash
        if data.source_content_hash is not None:
            current_hash = data.source_content_hash
        elif current_hash is not None and data.source_content_hash is None:
            data.source_content_hash = current_hash

        # Recurse into DataPoint model fields to stamp nested DataPoints
        for field_name in data.model_fields:
            field_value = getattr(data, field_name, None)
            if field_value is not None:
                _stamp_provenance(
                    field_value,
                    pipeline_name,
                    task_name,
                    visited,
                    current_node_set,
                    user_label,
                    current_hash,
                    task_index,
                )

    elif isinstance(data, (list, tuple)):
        for item in data:
            _stamp_provenance(
                item,
                pipeline_name,
                task_name,
                visited,
                node_set,
                user_label,
                content_hash,
                task_index,
            )


def _extract_node_set(args):
    """Extract source_node_set from input args to propagate across task boundaries."""
    for arg in args:
        if isinstance(arg, DataPoint) and arg.source_node_set is not None:
            return arg.source_node_set
        if isinstance(arg, (list, tuple)):
            for item in arg:
                if isinstance(item, DataPoint) and item.source_node_set is not None:
                    return item.source_node_set
    return None


def _extract_content_hash(args):
    """Extract content_hash from input Data items to propagate to output DataPoints."""
    from cognee.modules.data.models.Data import Data

    for arg in args:
        if isinstance(arg, Data) and arg.content_hash is not None:
            return arg.content_hash
        if isinstance(arg, DataPoint) and arg.source_content_hash is not None:
            return arg.source_content_hash
        if isinstance(arg, (list, tuple)):
            for item in arg:
                if isinstance(item, Data) and item.content_hash is not None:
                    return item.content_hash
                if isinstance(item, DataPoint) and item.source_content_hash is not None:
                    return item.source_content_hash
    return None


async def handle_task(
    running_task: Task,
    args: list,
    leftover_tasks: list[Task],
    next_task_batch_size: int,
    user: User,
    ctx: PipelineContext | None = None,
):
    """Handle common task workflow with logging, telemetry, and error handling."""
    task_type = running_task.task_type

    # Every ``* Task *`` event of this invocation carries the same properties;
    # pipeline_run_id joins them to their pipeline's events in the warehouse.
    task_properties = {
        "task_name": running_task.executable.__name__,
        "cognee_version": cognee_version,
        "tenant_id": str(user.tenant_id) if user.tenant_id else "Single User Tenant",
    }
    if ctx is not None and ctx.pipeline_run_id is not None:
        task_properties["pipeline_run_id"] = str(ctx.pipeline_run_id)

    logger.info(f"{task_type} task started: `{running_task.executable.__name__}`")
    with telemetry_guard():
        send_telemetry(f"{task_type} Task Started", user, additional_properties=task_properties)

    # Pass ctx only to tasks that declare it in their signature.
    # Task caches this check as accepts_ctx at construction time.
    kwargs = {}
    if ctx is not None and running_task.accepts_ctx:
        kwargs["ctx"] = ctx

    task_name = running_task.executable.__name__

    # Stamp a 1-based pipeline-stage index onto every DataPoint produced by
    # this task. Used by visualization to lay out nodes left-to-right in
    # pipeline order. handle_task can be called many times for one task when
    # an upstream task streams multiple results, so rank is "position in the
    # pipeline" (deduplicated) rather than invocation count. ctx may be None
    # for non-context pipelines; topological_rank is then not written.
    task_index = None
    if ctx is not None:
        if task_name not in ctx.task_sequence:
            ctx.task_sequence.append(task_name)
        task_index = ctx.task_sequence.index(task_name) + 1

    with new_span(f"cognee.pipeline.task.{task_name}") as span:
        span.set_attribute(COGNEE_PIPELINE_TASK_NAME, task_name)

        downstream_failed = False
        try:
            result_count = 0
            pipe_name = ctx.pipeline_name if ctx else None
            input_node_set = _extract_node_set(args)
            input_content_hash = _extract_content_hash(args)
            user_label = getattr(user, "email", None) or (str(user.id) if user else None)
            # Reuse the visited set across tasks so already-stamped
            # DataPoints are skipped in subsequent pipeline stages.
            provenance_visited = ctx._provenance_visited if ctx else None
            _provenance_config = get_provenance_config()
            # Two things keep what a task produced from outliving its use, which a
            # ``bounded_by`` task (chunking under MAX_CONCURRENT_CHUNKS) relies on:
            # - aclosing, here and around the generators below: when a later task
            #   fails, the run is cancelled or its reader stops, the task is closed
            #   now and gives back the slots of the batch it handed over, instead
            #   of when the generator is garbage-collected.
            # - ``del`` of a result once it is handed on: a loop variable would keep
            #   the finished batch in memory until the next one arrives.
            async with aclosing(
                running_task.execute(args, kwargs, next_task_batch_size)
            ) as task_results:
                async for result_data in task_results:
                    if isinstance(result_data, list):
                        result_count += len(result_data)
                    else:
                        result_count += 1

                    if not _provenance_config.is_disabled():
                        _stamp_provenance(
                            result_data,
                            pipe_name,
                            task_name,
                            visited=provenance_visited,
                            node_set=input_node_set,
                            user_label=user_label,
                            content_hash=input_content_hash,
                            task_index=task_index,
                        )

                    try:
                        async with aclosing(
                            run_tasks_base(leftover_tasks, result_data, user, ctx)
                        ) as later_results:
                            async for result in later_results:
                                yield result
                                del result
                    except BaseException:
                        downstream_failed = True
                        raise
                    del result_data

            span.set_attribute(COGNEE_RESULT_COUNT, result_count)
            span.set_attribute(
                COGNEE_RESULT_SUMMARY,
                _build_result_summary(running_task.executable, task_name, result_count),
            )

            logger.info(f"{task_type} task completed: `{task_name}`")
            with telemetry_guard():
                send_telemetry(
                    f"{task_type} Task Completed", user, additional_properties=task_properties
                )

        except BaseException as error:
            if (
                not downstream_failed
                and isinstance(error, (TimeoutError, asyncio.TimeoutError))
                and not str(error)
            ):
                # Keep the original class, cause and traceback for retry policies;
                # name only the failing stage, never its inputs or dataset.
                error.args = (f"Pipeline task '{task_name}' timed out",)
            # BaseException, not Exception: a cancelled or closed task (CancelledError,
            # GeneratorExit) must still emit its terminal event, or its Started event
            # is a permanent silent gap in the warehouse. Re-raised below.
            span.set_status(StatusCode.ERROR, str(error))
            span.record_exception(error)

            if isinstance(error, Exception):
                logger.exception(
                    f"{task_type} task errored: `{task_name}`\n",
                )
            else:
                logger.info(f"{task_type} task cancelled: `{task_name}` ({type(error).__name__})")
            # Tasks nest: this task's loop drives the tasks after it, so one failure
            # unwinds through every upstream task's handler. Only the task where it
            # happened reports it; the ones above re-raise without an event, so
            # "which task failed" has one answer in the warehouse.
            if not downstream_failed:
                with telemetry_guard():
                    send_telemetry(
                        f"{task_type} Task Errored",
                        user,
                        additional_properties=task_properties
                        | telemetry_exception_properties(error),
                    )
            raise


async def run_tasks_base(
    tasks: list[Task],
    data=None,
    user: User = None,
    ctx: PipelineContext | None = None,
):
    """Base function to execute tasks in a pipeline, handling task type detection and execution."""
    if len(tasks) == 0:
        yield data
        return

    args = [data] if data is not None else []

    running_task = tasks[0]
    leftover_tasks = tasks[1:]
    next_task = leftover_tasks[0] if len(leftover_tasks) > 0 else None
    next_task_batch_size = next_task.task_config["batch_size"] if next_task else 1

    async with aclosing(
        handle_task(running_task, args, leftover_tasks, next_task_batch_size, user, ctx)
    ) as results:
        async for result in results:
            yield result
            del result
