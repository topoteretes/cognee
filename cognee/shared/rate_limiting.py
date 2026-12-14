"""Rate-limiting and concurrency-capping context managers for LLM and
embedding dispatch.

This module is the pacing seam: adapters wrap each dispatch attempt with
``llm_rate_limiter_context_manager()`` (inside their tenacity retry) or
``embedding_rate_limiter_context_manager()``. Overload detection and reaction
policy live in ``cognee.shared.overload_policy``; each side's policy instance
sits with its config. Configuration is read at use-time, never snapshotted at
import.
"""

import asyncio
from contextlib import asynccontextmanager

from aiolimiter import AsyncLimiter

from cognee.shared.container_limits import available_memory

# Limiters are built lazily on first use so their budgets bind the resolved
# configuration (LLMConfig gives local inference servers a smaller default
# LLM_RATE_LIMIT_REQUESTS) and so importing this module stays dependency-light.
# One per event loop, keyed by loop id like the caps below: aiolimiter binds a
# limiter to the first loop that waits on it, and a waiter on another loop would
# get a future of that loop. So the throttled rate, like the caps, is per loop.
_llm_rate_limiters: "dict[int, AsyncLimiter]" = {}
_embedding_rate_limiters: "dict[int, AsyncLimiter]" = {}

# In-flight caps are asyncio.Semaphores, which are loop-bound and cognee runs
# several event loops (and worker subprocesses) per process, so each cap is
# keyed by (loop id, model). The model is the one an LLM call will actually
# hit (base model, or the model the active pipeline stage is routed to),
# because the cap protects a serving backend: two stages routed to the same
# model share that model's slots. The governing cap comes from the *context*
# config, the one pipeline-stage routing selects. Caps are
# per-process, the same scope as DATASET_QUEUE_MAX_CONCURRENT. The dict keeps
# one (cap, semaphore) per key; the entries of a loop are dropped once it closes.
_concurrency_state: "dict[tuple, tuple]" = {}

# The loops the caches above hold entries for, so the entries of a closed loop can
# be dropped: limiters and semaphores keep their loop alive.
_loops: "dict[int, asyncio.AbstractEventLoop]" = {}


def _running_loop_id() -> int:
    """The running loop's id for the per-loop caches, after dropping closed loops."""
    loop = asyncio.get_running_loop()
    _drop_closed_loops()
    _loops[id(loop)] = loop
    return id(loop)


def _drop_closed_loops() -> None:
    """Remove every cache entry of a loop that has closed, so the loop can be freed.

    Loops run in their own threads, so another thread may add or drop entries while
    this runs: it scans copies and deletes what may already be gone.
    """
    for loop_id, loop in list(_loops.items()):
        if not loop.is_closed():
            continue
        _loops.pop(loop_id, None)
        _llm_rate_limiters.pop(loop_id, None)
        _embedding_rate_limiters.pop(loop_id, None)
        for key in [key for key in list(_concurrency_state) if loop_id in key]:
            _concurrency_state.pop(key, None)


def _get_llm_rate_limiter() -> AsyncLimiter:
    def build() -> AsyncLimiter:
        # NOTE: Import inside function to avoid a circular import at module load.
        from cognee.infrastructure.llm.config import get_llm_config

        llm_config = get_llm_config()
        return AsyncLimiter(llm_config.llm_rate_limit_requests, llm_config.llm_rate_limit_interval)

    return _loop_limiter(_llm_rate_limiters, build)


def _get_embedding_rate_limiter() -> AsyncLimiter:
    def build() -> AsyncLimiter:
        # NOTE: Import inside function to avoid a circular import at module load.
        from cognee.infrastructure.databases.vector.embeddings.config import (
            get_embedding_config,
        )

        embedding_config = get_embedding_config()
        return AsyncLimiter(
            embedding_config.embedding_rate_limit_requests,
            embedding_config.embedding_rate_limit_interval,
        )

    return _loop_limiter(_embedding_rate_limiters, build)


def _loop_limiter(limiters: "dict[int, AsyncLimiter]", build) -> AsyncLimiter:
    """The running event loop's limiter in ``limiters``, built on first use."""
    key = _running_loop_id()
    if key not in limiters:
        limiters[key] = build()
    return limiters[key]


def _llm_concurrency_limit():
    """Return ``(cap, model)`` governing the current call, or ``(0, "")`` when
    the cap is off.

    Reads the *context* config, so pipeline-stage routing decides which
    backend is hit and therefore which model's slots the call takes.
    """
    # NOTE: Imports inside function to avoid circular imports at module load.
    from cognee.infrastructure.llm.config import get_llm_context_config

    config = get_llm_context_config()
    cap = getattr(config, "llm_max_concurrent_requests", 0)
    model = getattr(config, "llm_model", "") or ""
    return cap, model


def _get_semaphore(key, cap):
    entry = _concurrency_state.get(key)
    if entry is None or entry[0] != cap:
        entry = (cap, asyncio.Semaphore(cap))
        _concurrency_state[key] = entry
    return entry[1]


@asynccontextmanager
async def _paced_slot(should_pace, get_limiter, semaphore):
    """Pace (when ``should_pace()``) and then hold one slot of ``semaphore``.

    Pacing comes before the slot, so a task never waits on the token bucket
    while holding a scarce slot. Pacing is decided again once the slot is held:
    throttling can begin while a request waits for its slot, and such a
    request gives the slot back, takes a token, and queues again instead of
    reaching the provider unpaced. An attempt takes at most one token, and
    stops waiting for it once pacing ends.
    ``semaphore`` is None when no in-flight cap applies.
    """
    paced = False
    while True:
        if not paced and should_pace():
            paced = await _take_token_while_paced(should_pace, get_limiter())
        if semaphore is None:
            break
        await semaphore.acquire()
        if paced or not should_pace():
            break
        semaphore.release()
    try:
        yield
    finally:
        if semaphore is not None:
            semaphore.release()


# How often a request waiting for a rate token checks whether pacing has ended.
TOKEN_WAIT_STEP_SECONDS = 1.0


async def _take_token_while_paced(should_pace, limiter) -> bool:
    """Take one token from ``limiter`` while pacing holds.

    True once a token is taken; False when pacing ended first, so a request queued
    while throttled goes on as soon as throttling lapses instead of keeping the
    throttled rate. The wait is one task, checked every step and cancelled only when
    pacing ends (which AsyncLimiter allows), so the request keeps its place in line.
    """

    async def take() -> None:
        async with limiter:
            pass

    waiting = asyncio.ensure_future(take())
    try:
        while True:
            done, _ = await asyncio.wait({waiting}, timeout=TOKEN_WAIT_STEP_SECONDS)
            if done:
                waiting.result()
                return True
            if not should_pace():
                return False
    finally:
        if not waiting.done():
            waiting.cancel()


def _llm_slot_semaphore() -> asyncio.Semaphore | None:
    """The in-flight slots of the model this call hits, or None when the cap is off."""
    cap, model = _llm_concurrency_limit()
    if cap <= 0:
        return None
    key = (_running_loop_id(), model)
    return _get_semaphore(key, cap)


def _embedding_slot_semaphore(cap: int) -> asyncio.Semaphore | None:
    """The embedding request slots of this event loop for ``cap``, or None when the
    cap is off (0).

    Runs share one pool per cap value: a run whose own embedding config sets another
    cap holds a separate pool, rather than rebuilding a shared one. Runs with the same
    cap share a pool even when they reach different servers.
    """
    if cap <= 0:
        return None
    key = ("embedding_requests", _running_loop_id(), cap)
    return _get_semaphore(key, cap)


# Bytes one vector value takes held as a Python float in a list: the float object and
# the list's pointer to it.
BYTES_PER_VECTOR_VALUE = 32


def _uncapped_batch_semaphore(key, embedding_config) -> asyncio.Semaphore:
    """The batch pool of the runs whose request cap is 0 on this event loop.

    One pool for all of them, whatever their vector width or batch size, sized once
    when the loop first needs it, so the pool keeps one size.
    """
    entry = _concurrency_state.get(key)
    if entry is None:
        entry = (0, asyncio.Semaphore(_uncapped_batch_bound(embedding_config)))
        _concurrency_state[key] = entry
    return entry[1]


def _uncapped_batch_bound(embedding_config) -> int:
    """Indexing write batches admitted at once when the request cap is 0 (no cap).

    A deployment sets 0 only with ample resources, but embedded vectors still must not
    pile up without limit: the batches may hold half of the memory free to the process
    (``available_memory``: the machine's, or a container's when that is smaller). A
    batch holds its vectors from their arrival until they are stored; the bound assumes
    the largest batch any run sends: the larger of an index write and a request (the
    rekey migration's batch), at the wider of the common 3,072 and the configured width.
    """
    # NOTE: Imports inside function to avoid circular imports at module load.
    from cognee.infrastructure.databases.vector import get_vectordb_config
    from cognee.infrastructure.databases.vector.embeddings.config import (
        FALLBACK_EMBEDDING_DIMENSIONS,
    )

    rows = max(
        get_vectordb_config().vector_write_batch_size, embedding_config.embedding_batch_size or 0
    )
    dimensions = max(FALLBACK_EMBEDDING_DIMENSIONS, embedding_config.embedding_dimensions or 0)
    batch_bytes = rows * dimensions * BYTES_PER_VECTOR_VALUE
    return max(1, available_memory() // 2 // batch_bytes)


@asynccontextmanager
async def embedding_batch_slot():
    """Hold one of the process-wide slots for an indexing write batch.

    As many slots as the request cap in force (the run's own embedding config), so
    raising the cap raises both, and batches still writing to the store leave request
    slots for the others; when the cap is 0, as many as half of the free memory can
    hold (``_uncapped_batch_bound``). A batch takes this slot before any request slot,
    and requests never take batch slots, so the two cannot deadlock.
    """
    # NOTE: Imports inside function to avoid circular imports at module load.
    from cognee.infrastructure.databases.vector.embeddings.config import (
        effective_max_concurrent_requests,
        get_embedding_context_config,
    )
    from cognee.infrastructure.llm.config import get_llm_config

    embedding_config = get_embedding_context_config()
    cap = effective_max_concurrent_requests(embedding_config, get_llm_config())
    # One pool per cap value, 0 included, whatever the run's vector width.
    key = ("embedding_batches", _running_loop_id(), cap)
    if cap > 0:
        semaphore = _get_semaphore(key, cap)
    else:
        semaphore = _uncapped_batch_semaphore(key, embedding_config)
    async with semaphore:
        yield


@asynccontextmanager
async def _governed_llm_dispatch():
    """Gate one LLM dispatch attempt.

    Everything runs unbounded (the fast path). The RPM limiter paces when
    LLM_RATE_LIMIT_ENABLED is set, or while the overload policy reports an
    active throttling period — evidence being a rate-limit error, an HTTP 503/529,
    or a timeout, with the period lapsing back to the configured state after a
    quiet cooldown. The concurrency cap (LLM_MAX_CONCURRENT_REQUESTS) bounds
    in-flight requests per backend model and applies independently of the RPM
    pacing. Adapters enter this context manager INSIDE their tenacity retry,
    so retried attempts are paced and slotted as well.
    """
    # NOTE: Imports inside function to avoid circular imports at module load.
    from cognee.infrastructure.llm.config import get_llm_config, llm_overload_policy

    llm_config = get_llm_config()

    def should_pace() -> bool:
        return llm_config.llm_rate_limit_enabled or llm_overload_policy.is_paced()

    async with _paced_slot(should_pace, _get_llm_rate_limiter, _llm_slot_semaphore()):
        try:
            yield
        except Exception as error:
            if llm_config.auto_rate_limit:
                llm_overload_policy.on_error(error)
            raise


def llm_rate_limiter_context_manager():
    return _governed_llm_dispatch()


@asynccontextmanager
async def _governed_embedding_dispatch():
    """Gate one embedding request attempt, the embedding twin of the LLM seam.

    The RPM limiter paces when EMBEDDING_RATE_LIMIT_ENABLED is set, or while the
    embedding overload policy reports a throttling period (its own, never the LLM one).
    Then the attempt holds one slot of the process-wide cap
    EMBEDDING_MAX_CONCURRENT_REQUESTS while in flight (none when the cap is 0). Engines enter this INSIDE
    their retry, so retried attempts are paced and slotted as well.
    """
    # NOTE: Imports inside function to avoid a circular import at module load
    # (embedding engines, which EmbeddingConfig is reached through, import
    # this module).
    from cognee.infrastructure.databases.vector.embeddings.config import (
        effective_max_concurrent_requests,
        embedding_overload_policy,
        get_embedding_context_config,
    )
    from cognee.infrastructure.llm.config import get_llm_config

    # The run's own embedding config (a per-call embedding_config included), the one
    # its engine was built from.
    embedding_config = get_embedding_context_config()

    def should_pace() -> bool:
        return embedding_config.embedding_rate_limit_enabled or embedding_overload_policy.is_paced()

    cap = effective_max_concurrent_requests(embedding_config, get_llm_config())
    async with _paced_slot(
        should_pace, _get_embedding_rate_limiter, _embedding_slot_semaphore(cap)
    ):
        try:
            yield
        except Exception as error:
            # AUTO_RATE_LIMIT is one switch for both sides; each throttles on its own.
            if get_llm_config().auto_rate_limit:
                embedding_overload_policy.on_error(error)
            raise


def embedding_rate_limiter_context_manager():
    return _governed_embedding_dispatch()
