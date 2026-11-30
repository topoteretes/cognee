"""
Type annotations for the simplified pipeline API.

- Drop: Sentinel a task returns or yields to filter an item out of the pipeline stream. Exported
  as ``cognee.Drop`` and ``cognee.pipelines.Drop``.
"""


class _Drop:
    """Sentinel value: return Drop from a step to filter an item out of the pipeline.

    Lets any task act as a filter without the next task having to handle empty input. ``Task``
    execution checks for it, so it works the same in the full ``cognee.modules.pipelines``
    ``run_pipeline`` (``run_custom_pipeline``, memify tasks) and the lightweight
    ``cognee.pipelines.run_pipeline``:

    - A function or coroutine that returns Drop emits nothing, so the rest of the chain does
      not run for that input. This takes precedence over ``enriches=True``, which would
      otherwise pass the input through.
    - A generator or async generator that yields Drop skips that item; the other items still
      flow on, and the dropped one does not count toward the next task's ``batch_size``.

    The filtering happens in the pipeline runner: calling the function directly (for example
    through ``TaskSpec.direct``) returns Drop itself. Drop is a falsy singleton, so
    ``result is Drop`` identifies it.

    Example:
        async def filter_short(text: str) -> str:
            if len(text) < 10:
                return Drop  # This item is removed from the pipeline
            return text
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self):
        return "Drop"

    def __bool__(self):
        return False


Drop = _Drop()
