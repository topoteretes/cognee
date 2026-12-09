import asyncio
from collections.abc import Callable, Generator
from typing import Any

from ..tasks.task import Task


def run_tasks_parallel(tasks: list[Task]) -> Callable[[Any], Generator[Any, Any, Any]]:
    """Combine independent tasks into one pipeline step that runs them concurrently.

    The returned ``Task`` goes into a ``list[Task]`` pipeline (``run_tasks`` or
    ``cognee.modules.pipelines.run_pipeline``) like any other step. Each time the runner
    reaches it, every inner task receives the same upstream input, and all of them run at
    once on the event loop through ``asyncio.gather``. Tasks that each spend their time
    awaiting I/O, such as separate storage writes over the same batch, overlap those waits
    instead of running one after another. CPU-bound work in an inner task still blocks the
    loop. Each inner task's own bound positional and keyword arguments are still applied.

    The runner sees only the combined step, so it treats that step as one coroutine task
    with the defaults ``batch_size=1``, ``enriches=False`` and ``needs_llm=True``. The inner
    tasks' ``batch_size``, ``enriches`` and ``needs_llm`` settings are not used, and
    ``PipelineContext`` is not injected as ``ctx``.

    Args:
        tasks: Tasks whose executables are ``async def`` functions. A generator, async
            generator, or plain function that does not return a coroutine fails when the
            step runs, because ``asyncio.create_task`` needs a coroutine.

    Returns:
        A ``Task`` whose result goes downstream. With two or more tasks, that result is the
        return value of the last task in ``tasks``; the other results are discarded. With
        a single task (or none) the result is ``[]``.

    Raises:
        The first exception raised by an inner task fails the step. The other inner
        tasks are not cancelled.
    """

    async def parallel_run(*args, **kwargs):
        parallel_tasks = [asyncio.create_task(task.run(*args, **kwargs)) for task in tasks]

        results = await asyncio.gather(*parallel_tasks)
        return results[len(results) - 1] if len(results) > 1 else []

    return Task(parallel_run)
