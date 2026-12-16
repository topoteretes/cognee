"""Bound how many results of an async generator task exist at once.

A generator task's results are gathered into batches for the next task
(``Task.execute_async_generator``). ``bounded_by`` makes each result hold a slot
of a shared semaphore from before it is produced until the tasks after it have
finished with the batch it is in, so the semaphore bounds the results held by
every run that shares it.

Results that wait for their batch to fill hold their slots, so slots cannot
simply be taken by the task and given back at the end of the pipeline: once
they ran out, no batch could fill and nothing would ever give one back.
``bounded_batches`` therefore sends a batch on short when no slot is free.
"""

import asyncio
import inspect
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import aclosing
from typing import Any

from cognee.pipelines.types import _Drop


def bounded_by(slots: Callable[[], asyncio.Semaphore | None]):
    """Decorator for an async generator task whose results each hold a slot.

    ``slots`` is called in the event loop each time the task runs and returns
    the semaphore to take slots of, or ``None`` for no bound.

    Example::

        @bounded_by(chunk_slots)
        async def extract_chunks_from_documents(documents, ...):
            ...
    """

    def decorator(func):
        if not inspect.isasyncgenfunction(func):
            raise TypeError(f"bounded_by() needs an async generator function, got {func!r}")
        func.__result_slots__ = slots
        return func

    return decorator


def result_slots(executable) -> asyncio.Semaphore | None:
    """The semaphore a ``bounded_by`` task's results take slots of now, else ``None``."""
    slots = getattr(executable, "__result_slots__", None)
    return slots() if slots is not None else None


async def bounded_batches(
    results: AsyncGenerator[Any, None], batch_size: int, slots: asyncio.Semaphore
) -> AsyncIterator[list]:
    """Batches of up to ``batch_size`` of ``results``, each result holding one of ``slots``.

    The slots of a batch are given back when the reader asks for the next one,
    which a pipeline does once the tasks after this one have finished with it and
    nothing in the pipeline refers to it any more. A batch is sent on short when
    no slot is free, so this only ever waits for a slot while it holds none and
    runs that share ``slots`` cannot block each other.
    """
    batch = []
    # Slots held here: one per result in ``batch`` or in the batch the reader is
    # working on, plus one while the next result is produced.
    held = 0

    def give_back(count):
        nonlocal held
        for _ in range(count):
            slots.release()
        held -= count

    try:
        async with aclosing(results):
            while True:
                if batch and slots.locked():
                    yield batch
                    give_back(len(batch))
                    batch = []

                await slots.acquire()
                held += 1
                try:
                    result = await anext(results)
                except StopAsyncIteration:
                    give_back(1)
                    break
                if isinstance(result, _Drop):
                    give_back(1)
                    continue
                batch.append(result)
                # Only the batch refers to it, so it goes when the batch does.
                del result

                if len(batch) == batch_size:
                    yield batch
                    give_back(len(batch))
                    batch = []

            if batch:
                yield batch
    finally:
        # Also when the reader failed or was cancelled while it had a batch.
        give_back(held)
