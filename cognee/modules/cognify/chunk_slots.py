"""MAX_CONCURRENT_CHUNKS: how many chunks this process holds at once.

``extract_chunks_from_documents`` is bounded by these slots (``bounded_by``), so
every pipeline that cuts its chunks with that task shares them: a chunk takes a
slot before it is cut and gives it back once the batch it is in has been through
the rest of its pipeline. Memory then follows the setting instead of the number
and size of the documents being processed.
"""

import asyncio

from cognee.modules.cognify.config import get_cognify_config
from cognee.shared.logging_utils import get_logger

logger = get_logger("cognify.chunk_slots")

# asyncio.Semaphore belongs to one event loop, so there is one per loop, like the
# LLM and embedding caps (cognee.shared.rate_limiting). Keyed by loop id; the
# value keeps the loop, so the entry of a closed loop can be found and dropped
# (a semaphore keeps its loop alive).
_slots_by_loop: dict[int, tuple[asyncio.AbstractEventLoop, int, asyncio.Semaphore]] = {}


def chunk_slots() -> asyncio.Semaphore | None:
    """The running event loop's chunk slots, or ``None`` when no limit is set.

    Read when a task starts cutting chunks, so a changed setting applies to the
    tasks that start after it; a task keeps the slots it started with.
    """
    limit = get_cognify_config().max_concurrent_chunks
    if limit == 0:
        return None

    for loop_id, (loop, _, _) in list(_slots_by_loop.items()):
        if loop.is_closed():
            _slots_by_loop.pop(loop_id, None)

    running_loop = asyncio.get_running_loop()
    entry = _slots_by_loop.get(id(running_loop))
    if entry is None or entry[1] != limit:
        logger.info("Holding at most %d chunks at once (MAX_CONCURRENT_CHUNKS)", limit)
        entry = (running_loop, limit, asyncio.Semaphore(limit))
        _slots_by_loop[id(running_loop)] = entry
    return entry[2]
