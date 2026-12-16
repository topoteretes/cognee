import inspect
from collections.abc import AsyncGenerator, Callable, Coroutine, Generator
from contextlib import aclosing
from typing import Any

from cognee.modules.pipelines.tasks.bounded_results import bounded_batches, result_slots
from cognee.pipelines.types import _Drop


class BoundTask:
    """A Task with pre-bound keyword arguments, ready for pipeline chaining.

    Created by calling a TaskSpec. The first positional argument (pipeline data)
    is supplied at execution time by run_pipeline; all other kwargs are captured
    at definition time. run_pipeline merges the captured kwargs into the inner
    Task (``Task.with_config``), so the same TaskSpec can be bound differently in
    several steps or pipelines.

    Example::

        extract = task(extract_graph, batch_size=20)
        bound = extract(graph_model=KnowledgeGraph)
        # bound.task has batch_size=20
        # bound.kwargs has {"graph_model": KnowledgeGraph}
        # When the pipeline runs: extract_graph(pipeline_data, graph_model=KnowledgeGraph)
    """

    def __init__(self, inner_task: "Task", **kwargs):
        self.task = inner_task
        self.kwargs = kwargs

    def __repr__(self):
        name = self.task.executable.__name__
        params = ", ".join(f"{k}={v!r}" for k, v in self.kwargs.items())
        bs = self.task.task_config.get("batch_size", 1)
        return f"BoundTask({name}({params}), batch_size={bs})"


class TaskSpec:
    """Callable wrapper returned by @task.

    Calling a TaskSpec does NOT execute the function — it returns a BoundTask
    that captures kwargs for later execution by run_pipeline. That runner
    executes the steps through the same ``run_tasks_base`` engine as cognify, so
    a custom step gets streaming between steps, batching, ``Drop`` filtering,
    ``ctx`` injection, provenance stamping and per-task telemetry without extra
    code. The function's name and docstring are copied onto the TaskSpec.

    Supports three usage patterns::

        # As a decorator
        @task(batch_size=20)
        async def extract_graph(chunks, graph_model=None): ...

        # As a functional wrapper
        extract_graph_task = task(extract_graph_existing, batch_size=20)

        # Both produce a TaskSpec. Calling it creates a BoundTask:
        bound = extract_graph_task(graph_model=KnowledgeGraph)
        bound = extract_graph_task(graph_model=KnowledgeGraph, batch_size=5)

        # Use in a pipeline:
        await run_pipeline([
            classify_task(),
            extract_graph_task(graph_model=KnowledgeGraph),
        ], data=raw_input, dataset="main")

    To call the underlying function directly (for testing), use .direct()::

        result = await extract_graph_task.direct(chunks, graph_model=KnowledgeGraph)
    """

    def __init__(self, fn, batch_size=None, enriches=False, needs_llm=True, **default_params):
        self._fn = fn
        self._batch_size = batch_size
        self._enriches = enriches
        self._default_params = default_params

        # Pre-build the base Task
        self._base_task = Task(
            fn, batch_size=batch_size, enriches=enriches, needs_llm=needs_llm, **default_params
        )

        # Copy function metadata for introspection
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__
        self.__module__ = getattr(fn, "__module__", None)
        self.__wrapped__ = fn

    def __call__(self, **kwargs) -> BoundTask:
        """Create a BoundTask with pre-bound kwargs.

        Special kwargs (``None`` keeps the TaskSpec's value):
            batch_size: Override the Task's batch_size for this pipeline step.
            enriches: Override the enriches flag for this pipeline step.
            needs_llm: Override whether this step counts as calling the LLM.

        All other kwargs are passed to the underlying function at execution time,
        overriding defaults given to ``task()`` with the same name.
        """
        batch_size = kwargs.pop("batch_size", None)
        enriches = kwargs.pop("enriches", None)
        needs_llm = kwargs.pop("needs_llm", None)

        if batch_size is not None or enriches is not None or needs_llm is not None:
            inner = self._base_task.with_config(
                **({"batch_size": batch_size} if batch_size is not None else {}),
                **({"enriches": enriches} if enriches is not None else {}),
                **({"needs_llm": needs_llm} if needs_llm is not None else {}),
            )
        else:
            inner = self._base_task

        return BoundTask(inner, **kwargs)

    @property
    def task(self) -> "Task":
        """Access the underlying Task directly (backward compat)."""
        return self._base_task

    def direct(self, *args, **kwargs):
        """Call the underlying function directly (for testing/one-off use).

        Returns the raw coroutine/generator/value — not a BoundTask.
        """
        merged = {**self._default_params, **kwargs}
        return self._fn(*args, **merged)

    def __repr__(self):
        bs = self._batch_size
        return f"TaskSpec({self.__name__}, batch_size={bs})"


def task(fn=None, *, batch_size=None, enriches=False, needs_llm=True, **default_params):
    """Create a TaskSpec from a function.

    Can be used as a decorator or as a functional wrapper::

        # Decorator (with or without arguments)
        @task
        async def classify(data): ...

        @task(batch_size=20)
        async def extract(chunks, graph_model=None): ...

        # Functional wrapper (for functions you don't own)
        extract_task = task(extract_graph_existing, batch_size=20)

    Calling the result returns a BoundTask for use in run_pipeline::

        await run_pipeline([
            classify(),                              # no extra kwargs
            extract(graph_model=KnowledgeGraph),     # bind config
            extract(graph_model=KG, batch_size=5),   # override batch_size
        ], data=input_data)

    To call the function directly (testing): extract.direct(chunks, graph_model=KG)

    Args:
        fn: Plain function, coroutine function, generator function or async
            generator function. Anything else raises ``ValueError``.
        batch_size: How many results of a *previous* generator step are grouped
            into one call of this step (see ``Task``). Defaults to 1.
        enriches: Set for plain or coroutine functions that mutate their input
            and return ``None``; the input then flows on to the next step.
        needs_llm: Set ``False`` when the function never calls the LLM. Leaving
            it ``True`` is the safe default.
        **default_params: Keyword defaults passed on every call; kwargs bound
            later with the same name win.
    """

    def decorator(func):
        return TaskSpec(
            func, batch_size=batch_size, enriches=enriches, needs_llm=needs_llm, **default_params
        )

    if fn is not None:
        return decorator(fn)
    return decorator


def pipeline_needs_llm(tasks) -> bool:
    """Union of ``needs_llm`` over ``tasks``: does any of them call the LLM?

    Anything without the attribute (a ``BoundTask`` is unwrapped to its inner
    ``Task``) counts as needing the LLM — undeclared means conservative.
    """
    return any(getattr(getattr(task, "task", task), "needs_llm", True) for task in tasks)


def task_summary(template: str):
    """Decorator that attaches a human-readable summary template to a task function.

    The template should contain ``{n}`` as a placeholder for the result count.

    Example::

        @task_summary("Classified {n} document(s)")
        async def classify_documents(data_documents):
            ...
    """

    def decorator(func):
        func.__task_summary__ = template
        return func

    return decorator


class Task:
    """Runtime unit of a Cognee pipeline: one callable plus its bound arguments.

    ``cognify``, ``improve``/``memify`` and custom pipelines are lists of Tasks
    executed by ``run_tasks_base``. Wrapping a callable in a Task is how it joins
    that flow: each result streams straight into the rest of the chain, and the
    runner adds logging, telemetry, a tracing span and, unless provenance is
    disabled, provenance stamping on the DataPoints it emits.

    The executable may be a plain function, coroutine function, generator
    function or async generator function; anything else raises ``ValueError``.
    Generators can emit many results, which are grouped by the *next* task's
    ``batch_size``. Functions and coroutines emit their single return value.
    Returning or yielding ``Drop`` removes that item from the stream.

    Args:
        executable: The callable to run. Pipeline data, when not ``None``,
            arrives as its first positional argument. If it declares a parameter
            named ``ctx``, the runner passes the run's ``PipelineContext`` when
            the run has one.
        *args, **kwargs: Arguments bound for every call.
        task_config: Optional config dict; ``batch_size`` defaults to 1.
        batch_size: How many results of a previous generator task are grouped
            into one call of this task. Overrides ``task_config``.
        enriches: When the function or coroutine returns ``None``, pass its input
            on unchanged, for tasks that mutate their input in place.
        needs_llm: Whether the callable calls the LLM. The full ``run_pipeline``
            runs its first-use LLM connection probe only when a task needs it.
    """

    executable: (
        Callable[..., Any]
        | Callable[..., Coroutine[Any, Any, Any]]
        | Generator[Any, Any, Any]
        | AsyncGenerator[Any, Any]
    )
    task_config: dict[str, Any] = {
        "batch_size": 1,
    }
    default_params: dict[str, Any] = {}
    task_type: str = None
    enriches: bool = False
    # Whether the executable makes LLM calls. Defaults to True so an
    # undeclared task is conservatively assumed to need the LLM; a pipeline's
    # need is the union over its tasks (pipeline_needs_llm), which drives the
    # first-run LLM connection probe. Declare needs_llm=False on tasks that
    # never call the LLM (local-model extraction, deterministic graph tasks).
    needs_llm: bool = True
    _execute_method: Callable = None

    def __init__(
        self,
        executable,
        *args,
        task_config=None,
        batch_size=None,
        enriches=False,
        needs_llm=True,
        **kwargs,
    ):
        self.executable = executable
        self.default_params = {"args": args, "kwargs": kwargs}
        self.enriches = enriches
        self.needs_llm = needs_llm

        if inspect.isasyncgenfunction(executable):
            self.task_type = "Async Generator"
            self._execute_method = self.execute_async_generator
        elif inspect.isgeneratorfunction(executable):
            self.task_type = "Generator"
            self._execute_method = self.execute_generator
        elif inspect.iscoroutinefunction(executable):
            self.task_type = "Coroutine"
            self._execute_method = self.execute_coroutine
        elif inspect.isfunction(executable):
            self.task_type = "Function"
            self._execute_method = self.execute_function
        else:
            raise ValueError(f"Unsupported task type: {executable}")

        if task_config is not None:
            self.task_config = task_config
            if "batch_size" not in task_config:
                self.task_config["batch_size"] = 1
        else:
            self.task_config = {"batch_size": 1}

        # Whether the executable accepts a ctx parameter.
        # Used by the pipeline to decide whether to pass PipelineContext.
        try:
            self.accepts_ctx = "ctx" in inspect.signature(executable).parameters
        except (ValueError, TypeError):
            self.accepts_ctx = False

        if batch_size is not None:
            self.task_config["batch_size"] = batch_size

    def with_config(self, **overrides) -> "Task":
        """Return a new Task with overridden config.

        Example:
            base = Task(extract_graph, batch_size=20, graph_model=KnowledgeGraph)
            tasks = [base.with_config(batch_size=10)]
        """
        batch_size = overrides.pop("batch_size", self.task_config["batch_size"])
        enriches = overrides.pop("enriches", self.enriches)
        needs_llm = overrides.pop("needs_llm", self.needs_llm)
        merged_kwargs = {**self.default_params["kwargs"], **overrides}
        return Task(
            self.executable,
            *self.default_params["args"],
            batch_size=batch_size,
            enriches=enriches,
            needs_llm=needs_llm,
            **merged_kwargs,
        )

    def run(self, *args, **kwargs):
        """Execute the underlying task with given arguments.

        Call-time positional args come before the bound ones, so pipeline data,
        when given, is first; call-time kwargs override bound kwargs.
        """
        combined_args = args + self.default_params["args"]
        combined_kwargs = {**self.default_params["kwargs"], **kwargs}

        return self.executable(*combined_args, **combined_kwargs)

    async def execute_async_generator(self, args, kwargs, batch_size):
        """Execute async generator task and collect results in batches."""
        results = []
        async_iterator = self.run(*args, **kwargs)

        async for partial_result in async_iterator:
            if isinstance(partial_result, _Drop):
                continue
            results.append(partial_result)

            if len(results) == batch_size:
                yield results
                results = []

        if results:
            yield results

    async def execute_generator(self, args, kwargs, batch_size):
        """Execute generator task and collect results in batches."""
        results = []

        for partial_result in self.run(*args, **kwargs):
            if isinstance(partial_result, _Drop):
                continue
            results.append(partial_result)

            if len(results) == batch_size:
                yield results
                results = []

        if results:
            yield results

    async def execute_coroutine(self, args, kwargs, batch_size):
        """Execute coroutine task and yield the result."""
        task_result = await self.run(*args, **kwargs)
        if isinstance(task_result, _Drop):
            return
        if self.enriches and task_result is None:
            yield args[0] if args else None
            return
        yield task_result

    async def execute_function(self, args, kwargs, batch_size):
        """Execute function task and yield the result."""
        task_result = self.run(*args, **kwargs)
        if isinstance(task_result, _Drop):
            return
        if self.enriches and task_result is None:
            yield args[0] if args else None
            return
        yield task_result

    async def execute(self, args, kwargs, next_batch_size=None):
        """Execute the task based on its type and yield results with the next task's batch size.

        Generator tasks yield lists of up to ``next_batch_size`` items (default 1);
        function and coroutine tasks yield their single result. ``Drop`` results
        are skipped. The results of a ``bounded_by`` task each hold a slot.
        """
        batch_size = next_batch_size if next_batch_size is not None else 1

        slots = result_slots(self.executable)
        if slots is None:
            results = self._execute_method(args, kwargs, batch_size)
        else:
            results = bounded_batches(self.run(*args, **kwargs), batch_size, slots)

        # Closed with this generator, so held slots are given back then and not
        # when the abandoned generator is garbage-collected. ``del``: a batch is
        # not kept in memory while the next one is gathered.
        async with aclosing(results):
            async for result in results:
                yield result
                del result
