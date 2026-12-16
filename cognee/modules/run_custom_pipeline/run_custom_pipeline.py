from collections.abc import Callable
from typing import Any
from uuid import UUID

from cognee.modules.data.constants import DEFAULT_DATASET_NAME
from cognee.modules.pipelines import run_pipeline
from cognee.modules.pipelines.layers.pipeline_execution_mode import get_pipeline_executor
from cognee.modules.pipelines.tasks.task import Task
from cognee.modules.users.models import User
from cognee.shared.logging_utils import get_logger

logger = get_logger()


async def run_custom_pipeline(
    tasks: list[Task] | list[str] | Callable[[Any], list[Task]] | None = None,
    data: Any = None,
    dataset: str | UUID = DEFAULT_DATASET_NAME,
    user: User = None,
    vector_db_config: dict | None = None,
    graph_db_config: dict | None = None,
    incremental_loading: bool = False,
    data_per_batch: int = 20,
    run_in_background: bool = False,
    pipeline_name: str = "custom_pipeline",
    data_cache: bool = False,
    skip_connection_test: bool = False,
):
    """
    Run your own list of Tasks over a dataset with the same run lifecycle as add and cognify.

    Use it to build ingestion, extraction or enrichment flows from your own ``Task``
    objects, or to re-run cognee's task lists (e.g. ``get_default_tasks`` from cognify)
    on data already in a dataset. What the pipeline produces is up to the tasks; the
    shared runner (``cognee.modules.pipelines.run_pipeline``) handles the rest without
    extra code: the first-use LLM/embedding connection check, default-user resolution,
    write-permission checks on the dataset (a new name creates it), the process-local
    per-dataset lock that serializes runs and deletes on one dataset, the dataset's own
    database context for the tasks, a recorded pipeline run, and concurrent processing
    of data items.

    Each data item runs through the task chain on its own: the first task receives a
    one-element list holding the item, and each task's output feeds the next.

    Args:
        tasks: Required (``None`` raises ``TypeError``). The list of ``Task`` objects every
               data item runs (any other element raises WrongTaskTypeError), or a task
               resolver that picks each item's list. A run whose items may go to workers is given the resolver of
               registered task lists (``cognee.modules.pipelines.execution.registered_tasks``).
        data: The items to process; any type your first task accepts, and a single value
              is treated as one item. Omitted, the run covers every Data row in the
              dataset, e.g. to process what ``add`` stored; with incremental_loading or
              data_cache, only the rows this pipeline_name has not completed.
              Data rows (cognee's Data model) are read again under the dataset lock, so tasks get
              their current values; rows deleted since are dropped (a selection left empty runs
              over no data, not the whole dataset), and a row of another dataset raises
              CogneeValidationError.
              A ``UUID`` is read as the id of a Data row and replaced by that row; one that
              names no row of the dataset raises CogneeValidationError. A row selected more
              than once, as a row or by id, runs once.
        dataset: Dataset name or dataset uuid to process.
        user: User whose permissions and data the run uses. Uses the default user if None.
        vector_db_config: Custom vector database configuration for embeddings storage.
        graph_db_config: Custom graph database configuration for relationship storage.
        incremental_loading: If True, an item whose Data row records this pipeline_name as
                            completed in the dataset is skipped, so re-running over a
                            growing dataset processes only new content. A skipped item
                            passed in ``data`` is reported as PipelineRunAlreadyCompleted;
                            with ``data`` omitted, completed rows are left out of the run
                            and of its results. Data rows are matched
                            directly; other items are stored and matched to a Data row by
                            content hash, so they are skipped only once such a row exists.
                            With either flag, every item that is not a Data row is first
                            saved to cognee's storage to hash it, so it must be text, a
                            path or URL, a file or a ``DataItem``; any other type raises
                            ``IngestionError``.
        data_cache: Same skipping behavior as incremental_loading; either flag enables it.
        data_per_batch: Maximum number of data items processed concurrently.
        run_in_background: If False, waits for completion and returns a mapping of
                          dataset_id to the final PipelineRunInfo; a failing task's error
                          is raised after the run is recorded as errored (with
                          incremental_loading or data_cache, only while
                          RAISE_INCREMENTAL_LOADING_ERRORS is "true", the default;
                          otherwise the PipelineRunErrored info is returned). If True,
                          returns a mapping of dataset_id to the PipelineRunStarted info
                          once the run is recorded and continues in the background; use
                          its pipeline_run_id to follow progress.
        skip_connection_test: If True, skip the first-run LLM/embedding connection checks
                          for this pipeline. Use for pipelines whose tasks perform no LLM
                          or embedding calls (e.g. the deterministic code graph pipeline).
                          Pipelines that skip only the LLM probe need no flag: when every
                          task in the list declares needs_llm=False (e.g. the GLiNER list
                          from get_gliner_demo_tasks), run_pipeline derives it and probes only
                          embeddings.
        pipeline_name: Name recorded on the pipeline run.
    """

    custom_tasks = tasks if callable(tasks) else [*tasks]

    # By calling get pipeline executor we get a function that will have the run_pipeline run in the background or a function that we will need to wait for
    pipeline_executor_func = get_pipeline_executor(run_in_background=run_in_background)

    # Run the run_pipeline in the background or blocking based on executor
    return await pipeline_executor_func(
        pipeline=run_pipeline,
        tasks=custom_tasks,
        user=user,
        data=data,
        datasets=dataset,
        vector_db_config=vector_db_config,
        graph_db_config=graph_db_config,
        incremental_loading=incremental_loading,
        data_per_batch=data_per_batch,
        pipeline_name=pipeline_name,
        data_cache=data_cache,
        skip_connection_test=skip_connection_test,
        # run_pipeline reads it off a task list itself; registered tasks carry it.
        needs_llm=getattr(custom_tasks, "needs_llm", True),
    )
