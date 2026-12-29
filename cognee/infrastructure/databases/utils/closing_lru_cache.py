"""LRU cache that closes entries after they leave the cache and caller scope.

Cached values are live database engines (in subprocess mode: a worker process
holding an exclusive on-disk file lock), so removal from the cache and death
of the engine are separate events. This module is the single owner of that
lifecycle; the walkthrough below is the end-to-end contract that the engine
handles, the dataset queue, and the delete flows rely on::

    cached --(evict / clear / capacity)--> detached --(last proxy drops)--> closing --> closed
       |                                                                       |          |
       |                                                             pending-close     future
    leased proxies stay usable                                       future            resolves;
                                                                     registered HERE   creators proceed

1. Acquisition. ``get_graph_engine()`` / vector equivalents resolve through
   ``closing_lru_cache``-decorated factories. A cache hit returns the entry's
   single shared lease proxy; engine handles pin that proxy so hot paths skip
   the cache (see ``_GraphEngineHandle`` in ``graph/get_graph_engine.py``).

2. Detach. An entry leaves the cache by capacity eviction (LRU order,
   skipping entries pinned via ``pinned_predicate`` — when every entry is
   pinned, the cache temporarily overflows ``maxsize`` instead of closing an
   engine in use, bounded by the dataset queue's slot count and converging
   once pins lift), by explicit eviction (delete-dataset, queue teardown), or
   by ``cache_clear`` (prune). Explicit eviction and clear ignore pins: those
   are intentional lifecycle events. A detached entry vanishes from lookups
   immediately, but proxies already held stay usable.

3. The close fork at detach:

   - No live proxy: the close starts immediately and registers a fresh
     pending-close future for its key at that moment.
   - Proxy still held: the close is DEFERRED and deliberately NOT registered.
     It starts (and registers itself) only when the last holder drops the
     proxy and the finalizer runs. Nobody ever waits for a close that has not
     started: idle references (a second engine handle, a suspended coroutine
     frame) can hold a proxy indefinitely and can even belong to the would-be
     waiter itself — waiting on that is unbounded and self-deadlocks (this
     once hung CI for the better part of an hour per job).

4. The pending-close registry maps key -> set of IN-FLIGHT close futures.
   Overlapping closes of one key (a deferred close finally firing while its
   successor's close is already running) each get their own future — sharing
   one would wake waiters when the FIRST close finishes while the other still
   holds the resource. A future resolves when its close fully completes; for
   subprocess adapters that means the worker exited and the lock is free.

5. Creating over a closing key. A cache-miss creator checks the registry:

   - ``aget_or_create`` awaits each in-flight close, suspending without
     blocking the loop (the close may run as a task on this same loop).
   - ``get_or_create`` in a thread with no running event loop blocks on them.
   - ``get_or_create`` ON a running loop never waits — the close may need
     this very loop to progress; the worker open-retry is the backstop.

   Every wait is bounded by ``PENDING_CLOSE_WAIT_SECONDS``. On timeout it
   warns with the cache key, drops that future from the registry so later
   lookups for the key are not taxed again, and proceeds behind the worker
   open-retry backstop.

6. Delete flows (``aevict_*_for_database`` + the dataset database handlers)
   evict every engine for a database, await the in-flight closes via
   ``cache_await_closed``, then remove the files directly — never opening a
   DB just to drop it. A close still deferred behind an idle holder is not
   waited on; on POSIX removing files under such an engine is safe (the
   holder keeps the unlinked inodes and its eventual close writes to
   nowhere), which is acceptable for a dataset being deleted.

7. Failure policy. Expected events — bounded-wait timeouts, close tasks
   cancelled at event loop teardown, thread-pool rejection at interpreter
   shutdown — are handled with an explicit reason (timeouts log a WARNING:
   operational, worth watching). Broken invariants — a registry future
   carrying an exception or cancelled (disambiguated from genuine caller
   cancellation, which always propagates) — log at ERROR level with the full
   traceback: an entry there is a defect to root-cause immediately, never
   operational noise. Close failures on any execution path and pool-thread
   ``BaseException``s that would otherwise vanish are logged with tracebacks
   as well. Callers still proceed in every case, because the waits are
   best-effort by design: the system must stay correct even when a wait never
   happens (the sync-on-loop path never waits at all), so an error in wait
   bookkeeping can never justify failing a user operation. No creator, sweep,
   or eviction ever fails over close bookkeeping — and none of it is ever
   silent.
"""

import asyncio
import concurrent.futures
import contextlib
import hashlib
import inspect
import logging
import time
import weakref
from collections import OrderedDict
from functools import wraps
from threading import Lock

logger = logging.getLogger(__name__)


def _key_id(key) -> str:
    """Opaque, stable identifier for a cache key, safe to log.

    Cache keys are factory-argument tuples and can embed connection strings
    or credentials, so the key itself must never reach the logs.
    """
    return hashlib.sha256(repr(key).encode("utf-8", errors="replace")).hexdigest()[:12]


# Every cache created by the ``closing_lru_cache`` decorator registers here so
# the idle-TTL reaper can sweep them all through one entry point
# (``evict_and_close_idle_all``) without knowing which engine modules exist.
# Weak references: a decorated factory that goes out of scope (tests) drops
# its cache from the registry automatically.
_DECORATED_CACHES: "weakref.WeakSet[ClosingLRUCache]" = weakref.WeakSet()


def evict_and_close_idle_all(idle_seconds: float) -> int:
    """Force-close idle subprocess-backed entries across every decorated cache.

    The idle-TTL reaper's single entry point: sweeps each registered cache via
    :meth:`ClosingLRUCache.evict_and_close_idle`, which skips pinned (active)
    keys and any value without ``_subprocess_mode`` — so caches holding
    in-process or remote adapters contribute nothing, and a future
    subprocess-backed engine cache is covered without anyone registering it by
    hand. Returns the total number of entries closed.
    """
    return sum(cache.evict_and_close_idle(idle_seconds) for cache in list(_DECORATED_CACHES))


class CacheInfo(dict):
    """Cache info mapping with functools.lru_cache-style attributes."""

    @property
    def currsize(self):
        return self["size"]

    @property
    def maxsize(self):
        return self["maxsize"]


# Strong refs for fire-and-forget async close() tasks. ``asyncio.create_task``
# returns a task whose only strong reference is our local variable; without
# anchoring here, Python's gc can collect an in-flight eviction task before
# it completes (and the async close never runs). Tasks remove themselves on
# done, so this set's size tracks currently-pending close operations.
_PENDING_CLOSE_TASKS: set = set()


# Upper bound on waiting for an in-flight close before proceeding anyway.
# Real closes finish in milliseconds to a few seconds, so this ceiling is
# generous on purpose: reaching it means the close is wedged or its completion
# signal was lost. Proceeding restores the pre-registry behavior for that one
# case — guarded by the adapters' own open-retry — instead of hanging the
# caller (and CI) forever.
PENDING_CLOSE_WAIT_SECONDS = 300.0


# Dedicated threads for closing subprocess-backed adapters off the caller's
# event loop. Such adapters hold an OS file lock via a worker process; a
# *synchronous* re-resolution for the same DB path (e.g. the engine handle's
# ``__getattr__`` path) blocks the event loop while the new worker waits, which
# would prevent a loop-scheduled close from ever running and releasing the lock.
# Running these closes on their own thread frees the lock regardless of loop
# availability. Safe because the subprocess adapters' ``close()`` is written to
# be event-loop-agnostic (no loop-bound locks; all native teardown via
# ``asyncio.to_thread`` / blocking ``session.shutdown``).
_CLOSE_THREAD_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=4, thread_name_prefix="closing-lru-close"
)


def _run_close_coro_blocking(coro, value_type) -> None:
    # ``BaseException``: this runs on a pool thread whose future's exception
    # is never retrieved, so anything that escapes here would vanish without
    # a trace — log everything.
    try:
        asyncio.run(coro)
    except BaseException:
        logger.warning(
            "Failed to run async close() for %s during eviction",
            value_type,
            exc_info=True,
        )


# Sentinel separating positional from keyword args in cache keys. Mirrors
# ``functools.lru_cache``'s ``_kwd_mark`` so calls like ``fn(("a", 1))``
# and ``fn(a=1)`` map to distinct entries — without it, both would
# produce the key ``("a", 1)`` and collide.
_KW_MARK = object()


def _start_close(value) -> concurrent.futures.Future | None:
    """Begin closing a value and return a ``concurrent.futures.Future`` that
    resolves once the close (including any async worker-process teardown) has
    completed — or ``None`` when there is nothing to wait for (no ``close()``,
    a sync ``close()`` that already finished, or a ``close()`` that raised
    synchronously).

    The returned future lets the cache track "this key is still closing" so a
    later creation for the same key can wait for the lock-holding worker to
    exit before opening the DB again (see ``ClosingLRUCache._track_close`` /
    ``aget_or_create``). It is a thread-safe ``concurrent.futures.Future`` so an
    async waiter on any loop can ``await asyncio.wrap_future(...)`` it and sync
    callers can poll it.

    Execution model is deliberately unchanged from the original
    ``_close_value``: an async ``close()`` is scheduled as a task on the
    *currently running* loop (preserving same-loop semantics for adapters whose
    ``close()`` disposes loop-bound resources, e.g. SQLAlchemy async engines),
    and falls back to ``asyncio.run()`` when no loop is running. Only the
    completion signalling is new.
    """
    if not hasattr(value, "close"):
        return None
    try:
        result = value.close()
    except Exception:
        # A raising close() must not abort the surrounding loop (eviction
        # iteration in ``cache_clear`` or a single eviction in
        # ``get_or_create``). Log and keep going — the caller already lost
        # the reference, and any partial cleanup is better than none.
        logger.warning(
            "Failed to close %s during eviction",
            type(value).__name__,
            exc_info=True,
        )
        return None
    if not asyncio.iscoroutine(result):
        # Sync close() already completed.
        return None

    value_type = type(value).__name__

    # Subprocess-backed adapters must release their OS file lock independently of
    # the caller's event loop (see ``_CLOSE_THREAD_POOL``). Run their close on a
    # dedicated thread so a synchronous re-resolution that blocks the loop can't
    # wedge the lock-release.
    if getattr(value, "_subprocess_mode", False):
        try:
            return _CLOSE_THREAD_POOL.submit(_run_close_coro_blocking, result, value_type)
        except RuntimeError:
            # The pool rejects new work once the interpreter is shutting down
            # (a proxy finalizer can fire at exit). That's fine: harness's
            # atexit reaper force-terminates worker processes and the OS frees
            # their file locks on exit. Close the coroutine to avoid a spurious
            # "coroutine was never awaited" warning and move on.
            result.close()
            return None

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # No running loop: run to completion now (original fallback). Return an
        # already-resolved future so callers see a uniform type and never block
        # on it (it's done before they look).
        cf: concurrent.futures.Future = concurrent.futures.Future()
        try:
            asyncio.run(result)
        except Exception:
            logger.warning(
                "Failed to run async close() for %s during eviction",
                value_type,
                exc_info=True,
            )
        cf.set_result(None)
        return cf

    # Running loop: schedule on this loop and mirror completion into a
    # concurrent.futures.Future. A creator awaiting on the same loop via
    # ``asyncio.wrap_future`` yields control so this task can run (no deadlock).
    cf = concurrent.futures.Future()
    # Waiters check this loop: if it is closed before the task finishes, the
    # task never runs again and ``cf`` never resolves (see
    # ``ClosingLRUCache._resolve_if_close_abandoned``).
    cf.close_loop = loop
    task = loop.create_task(result)
    _PENDING_CLOSE_TASKS.add(task)

    def _on_close_done(done_task, _value_type=value_type, _cf=cf):
        # Always drop the strong ref so the task can be collected.
        _PENDING_CLOSE_TASKS.discard(done_task)
        # Retrieve the result so failures surface through the same structured
        # ``logger.warning`` channel as the ``asyncio.run()`` branch. Without
        # this, an async ``close()`` that raises only surfaces as Python's
        # "Task exception was never retrieved" warning at GC time.
        #
        # The mirror future MUST resolve on every path (hence ``finally``),
        # including cancellation: ``asyncio.run()`` cancels tasks still
        # pending at loop teardown, and ``result()`` then raises
        # ``CancelledError`` — a ``BaseException`` that ``except Exception``
        # misses. Skipping the resolution leaves the pending-close registry
        # entry unresolvable, and the next creation for the same key waits
        # on it forever.
        try:
            done_task.result()
        except asyncio.CancelledError:
            logger.debug(
                "Async close() for %s was cancelled before completing "
                "(typically the event loop shutting down); native resources "
                "are reaped by atexit/OS cleanup",
                _value_type,
            )
        except BaseException:
            logger.warning(
                "Failed to run async close() for %s during eviction",
                _value_type,
                exc_info=True,
            )
        finally:
            # Never propagate close failures to waiters — a creator should
            # proceed regardless; the worker open-retry covers a held lock.
            if not _cf.done():
                _cf.set_result(None)

    task.add_done_callback(_on_close_done)
    return cf


class _LeasedCacheEntry:
    """Own one cached value and close it after cache + returned proxy are gone."""

    def __init__(self, value, key=None, cache=None):
        self.value = value
        # ``key`` + ``cache`` let the deferred close paths (``proxy_released``,
        # ``detach_from_cache``) register the close as in-flight under this
        # entry's cache key, so a later creation for the same key can wait for
        # the lock-holding worker to exit. ``cache`` is the owning
        # ``ClosingLRUCache``; ``None`` keeps the entry usable in isolation
        # (tests construct it directly).
        self.key = key
        self.cache = cache
        self.proxy = None
        self.in_cache = True
        self.close_requested = False
        self.closed = False
        # Last time this entry was used or released, ``time.monotonic()``
        # based. Read by the idle sweep (``evict_and_close_idle``); refreshed
        # on cache hits and via ``touch`` at dataset-queue release, so idle
        # time measures "since the last request finished with it".
        self.last_touched = time.monotonic()
        self._lock = Lock()

    def _close(self, value):
        """Route a close through the owning cache so it is tracked as in-flight
        for this key; fall back to an untracked close when there is no cache."""
        if self.cache is not None:
            self.cache._track_close(self.key, value)
        else:
            _start_close(value)

    def lease(self):
        with self._lock:
            if self.closed:
                raise RuntimeError(f"{type(self.value).__name__} cache entry is already closed")
            if self.proxy is None:
                self.proxy = _LeasedValueProxy(self)
            return self.proxy

    def proxy_released(self):
        value_to_close = None
        with self._lock:
            self.proxy = None
            if self.close_requested and not self.closed:
                self.closed = True
                value_to_close = self.value

        if value_to_close is not None:
            self._close(value_to_close)

    def detach_from_cache(self):
        value_to_close = None
        proxy_to_drop = None
        with self._lock:
            self.in_cache = False
            self.close_requested = True
            proxy_to_drop = self.proxy
            self.proxy = None
            if proxy_to_drop is None and not self.closed:
                self.closed = True
                value_to_close = self.value

        # When the close stays deferred behind live caller proxies, it is
        # deliberately NOT registered as pending: idle holders can keep a
        # proxy alive indefinitely (and may include a would-be waiter itself),
        # so there is no bounded moment to wait for. The close registers
        # itself once it actually starts (``proxy_released`` -> ``_close`` ->
        # ``_track_close``); until then creators proceed and the adapters'
        # open-retry covers the overlap with the old value.
        if value_to_close is not None:
            self._close(value_to_close)
        # Keep ``proxy_to_drop`` alive until after ``self._lock`` is released.
        # If the cache held the last proxy reference, dropping it can run the
        # weakref finalizer, which re-enters ``proxy_released()``.
        del proxy_to_drop


class _LeasedValueProxy:
    """Proxy that keeps a cache entry alive while callers hold it."""

    __slots__ = ("__weakref__", "_entry", "_finalizer")

    def __init__(self, entry: _LeasedCacheEntry):
        object.__setattr__(self, "_entry", entry)
        object.__setattr__(self, "_finalizer", weakref.finalize(self, entry.proxy_released))

    @property
    def __class__(self):
        return self._entry.value.__class__

    @property
    def __wrapped__(self):
        return self._entry.value

    def _leased_entry_active(self):
        """True while this proxy's cache entry is still the live cached value
        (in cache and not pending close). Lets a pinning caller (e.g.
        ``_GraphEngineHandle``) detect that the entry was evicted and re-resolve
        a fresh value instead of holding the lease open — which would keep an
        evicted DB worker alive and block a new worker on the file lock.

        Defined as a real method so normal attribute lookup finds it before the
        ``__getattr__`` forwarding below; the leading underscore + ``_leased``
        prefix makes a collision with a wrapped adapter attribute unlikely.
        """
        entry = self._entry
        return entry.in_cache and not entry.close_requested

    def __repr__(self):
        return repr(self._entry.value)

    def __getattr__(self, name):
        attr = getattr(self._entry.value, name)

        if not callable(attr):
            return attr

        def call_with_lease(*args, **kwargs):
            result = attr(*args, **kwargs)
            if inspect.isawaitable(result):

                async def await_with_lease(_self=self):
                    # The closure keeps ``self`` alive until the awaitable
                    # completes, which matters for one-liners like
                    # ``await get_vector_engine_async().search(...)``.
                    return await result

                return await_with_lease()

            # Async generators and ``@asynccontextmanager`` factories (e.g.
            # ``get_session()``) outlive the call that returned them; hold the
            # lease until they finish, so an evicted adapter is not closed
            # under ``async for`` / ``async with``. Other objects that merely
            # support ``async with`` (e.g. an ``AsyncSession``) pass through.
            if inspect.isasyncgen(result):

                async def iterate_with_lease(_self=self):
                    async with contextlib.aclosing(result):
                        async for item in result:
                            yield item

                return iterate_with_lease()

            if inspect.isasyncgenfunction(getattr(attr, "__wrapped__", None)) and isinstance(
                result, contextlib.AbstractAsyncContextManager
            ):

                @contextlib.asynccontextmanager
                async def enter_with_lease(_self=self):
                    async with result as value:
                        yield value

                return enter_with_lease()

            return result

        return call_with_lease

    def __setattr__(self, name, value):
        # The proxy's own slots (_entry, _finalizer) are only set via
        # object.__setattr__ in __init__, so every write reaching here targets
        # the wrapped value and must forward to it.
        setattr(self._entry.value, name, value)


def weak_pin(value):
    """Reference for a long-lived holder that re-resolves through the cache
    (the graph engine handle).

    A leased proxy closes its value via ``weakref.finalize`` once its last
    reference drops, so it is pinned weakly: while it is the live entry the
    cache keeps it alive, and once evicted an idle holder -- or one only
    reachable from a garbage reference cycle -- cannot defer the close (and
    keep an exclusive file lock held) until the cyclic GC happens to run.
    In-flight calls still hold the proxy through ``call_with_lease``. Any other
    value is pinned strongly, as before.
    """
    if type(value) is _LeasedValueProxy:
        return weakref.ref(value)
    return value


def resolve_pin(pin):
    """Inverse of :func:`weak_pin`: ``None`` once a weakly pinned proxy is gone."""
    return pin() if type(pin) is weakref.ref else pin


class ClosingLRUCache:
    """Thread-safe LRU cache that closes values after cache and caller use.

    By default, cached values are returned through a stable proxy. Evicting
    or clearing an entry removes it from future cache hits immediately, but
    delays ``close()`` until the previously returned proxy is no longer held
    by caller code. This keeps stale-but-live adapter references usable while
    still cleaning up detached entries once they are genuinely unused.
    """

    def __init__(self, maxsize: int | None = 128, lease: bool = True, pinned_predicate=None):
        """``maxsize`` semantics mirror ``functools.lru_cache``:

        - ``int > 0`` — bounded LRU. The least-recently-used entry is evicted
          on insert and its ``close()`` is requested.
        - ``int <= 0`` — cache disabled. ``factory()`` is called on every
          request and the result is returned to the caller without being
          stored. ``close()`` is NOT called: the caller owns the lifecycle,
          just like ``functools.lru_cache(maxsize=0)`` returns a fresh value
          per call.
        - ``None`` — unbounded. Entries are never evicted.

        ``lease=True`` (default) returns a stable proxy per cached entry and
        defers close until cache ownership and caller references are gone.
        ``lease=False`` preserves the old immediate-close-on-eviction mode.

        ``pinned_predicate`` (key -> bool), when given, protects entries from
        capacity eviction while it returns True — e.g. engines of datasets
        that are actively being processed. Pinned entries are skipped in LRU
        order; when every entry is pinned the cache temporarily overflows
        ``maxsize`` rather than closing a value that is still in use.
        Explicit eviction (``evict``, ``evict_where``, ``cache_clear``)
        ignores pins — those are intentional lifecycle events. The predicate
        runs under the cache lock and must not re-enter the cache.
        """
        if isinstance(maxsize, int):
            maxsize = max(maxsize, 0)
        elif maxsize is not None:
            raise TypeError("maxsize must be an int or None")
        self._cache: OrderedDict = OrderedDict()
        self._maxsize = maxsize
        self._lease = lease
        self._pinned_predicate = pinned_predicate
        self._lock = Lock()
        # Keyed registry of pending closes. A key is present here from the
        # moment its ``close()`` STARTS until the close (including async
        # worker-process teardown) completes. Creators wait on the matching
        # futures before constructing a new value, so a new DB worker never
        # opens a file path whose previous worker still holds the on-disk
        # lock. A set per key: two closes of the same key can overlap (a
        # deferred close finally firing while its successor's close is
        # already in flight), and each must be waited on independently —
        # sharing one future would wake waiters when the FIRST close
        # finishes, while the other still holds the underlying resource.
        # Guarded by ``self._lock``.
        self._closing: dict = {}

    def _register_pending_close(self, key) -> concurrent.futures.Future:
        """Record that a close for ``key``'s value is starting and return the
        fresh future that resolves once that close has fully completed. One
        future per close — see the ``_closing`` comment for why overlapping
        closes of the same key must not share one."""
        with self._lock:
            pending = concurrent.futures.Future()
            self._closing.setdefault(key, set()).add(pending)
            return pending

    def _resolve_pending_close(self, key, pending) -> None:
        """Mark one of ``key``'s pending closes as finished and wake its waiters."""
        self._drop_pending_close(key, pending)
        # Resolve outside the lock: done-callbacks run synchronously in the
        # resolving thread and may re-enter the cache.
        try:
            pending.set_result(None)
        except concurrent.futures.InvalidStateError:
            # Already resolved. Several waiters can resolve one abandoned
            # close (``_resolve_if_close_abandoned``); ``set_result`` lets
            # only the first through, and the others have nothing left to do.
            pass

    def _drop_pending_close(self, key, pending) -> None:
        """Forget a pending close without resolving it. Used on bounded-wait
        timeout: the close may still be running, but a signal that already
        overran its budget must not tax every future lookup for this key
        another full wait. Waiters already attached keep their reference."""
        with self._lock:
            futures = self._closing.get(key)
            if futures is not None:
                futures.discard(pending)
                if not futures:
                    self._closing.pop(key, None)

    def _snapshot_pending_closes(self, key) -> tuple:
        """Snapshot the not-yet-done in-flight closes for ``key``.
        Caller must hold ``self._lock``."""
        return tuple(future for future in self._closing.get(key, ()) if not future.done())

    def _block_on_pending_close(self, key, pending) -> None:
        """Sync counterpart of ``_wait_for_pending_close`` for threads with no
        running event loop: block, bounded, and never fail the caller over
        close bookkeeping. Expected exceptions are handled explicitly;
        anything unexpected is surfaced with its traceback."""
        if self._resolve_if_close_abandoned(key, pending):
            return
        try:
            pending.result(timeout=PENDING_CLOSE_WAIT_SECONDS)
        except concurrent.futures.TimeoutError:
            logger.warning(
                "Pending close for cache key %s did not finish within %ss; "
                "proceeding to create a new value",
                _key_id(key),
                PENDING_CLOSE_WAIT_SECONDS,
            )
            # Do not keep taxing every later lookup for this key with another
            # full wait on a signal that already overran its budget.
            self._drop_pending_close(key, pending)
        except concurrent.futures.CancelledError:
            # Nothing in this module cancels registry futures, so a cancelled
            # one means an invariant broke — surface it, then proceed with
            # creation as usual.
            logger.error(
                "BUG: pending close for cache key %s was cancelled unexpectedly — nothing in "
                "cognee cancels registry futures, so the closing-registry contract was "
                "violated and must be root-caused (the operation itself continues safely)",
                _key_id(key),
            )
        except Exception:
            # By construction nothing lands here: close futures resolve with
            # a result, never an exception (see _start_close). Getting here
            # means that invariant broke — surface it loudly, but still
            # proceed: a creator must not fail over close bookkeeping.
            logger.exception(
                "BUG: unexpected error while waiting for pending close of cache key %s — "
                "registry futures must only ever resolve with None (see _start_close), so "
                "the closing-registry contract was violated and must be root-caused "
                "(the operation itself continues safely)",
                _key_id(key),
            )

    def _track_close(self, key, value) -> None:
        """Close ``value`` and resolve ``key``'s pending-close future once the
        close (including async worker-process teardown) has fully completed.

        This is the single point where a close enters the registry: the close
        STARTS here, so the registered future is always backed by an in-flight
        close that will resolve it.
        """
        pending = self._register_pending_close(key)
        cf = _start_close(value)
        if cf is None or cf.done():
            self._resolve_pending_close(key, pending)
            return

        pending.close_loop = getattr(cf, "close_loop", None)

        def _on_close_complete(_done_future, _key=key, _pending=pending):
            self._resolve_pending_close(_key, _pending)

        cf.add_done_callback(_on_close_complete)

    def _resolve_if_close_abandoned(self, key, pending) -> bool:
        """Resolve ``pending`` and return True when its close can never finish.

        An async close scheduled on a running loop only completes while that
        loop runs. If the loop was closed first without cancelling the task
        (pytest-asyncio closes each test's loop this way, and so can an
        application managing its own loop), the task never runs again and
        nothing would resolve ``pending``: every later lookup for the key would
        wait out ``PENDING_CLOSE_WAIT_SECONDS`` for nothing.
        """
        loop = getattr(pending, "close_loop", None)
        if loop is None or not loop.is_closed() or pending.done():
            return False
        logger.warning(
            "Close for cache key %s was scheduled on an event loop that closed before "
            "it finished, so it will never run; proceeding without waiting",
            _key_id(key),
        )
        self._resolve_pending_close(key, pending)
        return True

    async def await_pending_closes(self, predicate=None) -> None:
        """Wait until every pending close whose key satisfies ``predicate``
        (all pending closes when ``None``) has fully completed. Each wait is
        bounded by ``PENDING_CLOSE_WAIT_SECONDS`` so one close whose completion
        signal was lost cannot wedge the caller forever."""
        with self._lock:
            pendings = [
                (key, future)
                for key, futures in self._closing.items()
                if predicate is None or predicate(key)
                for future in futures
                if not future.done()
            ]
        for key, future in pendings:
            await self._wait_for_pending_close(key, future, "giving up the wait")

    async def _wait_for_pending_close(self, key, future, timeout_action: str) -> None:
        """Await one in-flight close, bounded and without ever failing the
        caller over close bookkeeping. Expected exceptions are handled
        explicitly; anything unexpected is surfaced with its traceback."""
        if self._resolve_if_close_abandoned(key, future):
            return
        try:
            # ``shield`` so a timeout cancels only this wait, never the
            # registry future other waiters may be watching.
            await asyncio.wait_for(
                asyncio.shield(asyncio.wrap_future(future)),
                timeout=PENDING_CLOSE_WAIT_SECONDS,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Pending close for cache key %s did not finish within %ss; %s",
                _key_id(key),
                PENDING_CLOSE_WAIT_SECONDS,
                timeout_action,
            )
            # Do not keep taxing every later lookup for this key with another
            # full wait on a signal that already overran its budget.
            self._drop_pending_close(key, future)
        except asyncio.CancelledError:
            # Two distinct cases share this exception. A cancelled REGISTRY
            # future is a broken invariant (nothing in this module cancels
            # them) — surface it and move on. Anything else is the caller's
            # own task being cancelled, which must propagate.
            if not future.cancelled():
                raise
            logger.error(
                "BUG: pending close for cache key %s was cancelled unexpectedly — nothing in "
                "cognee cancels registry futures, so the closing-registry contract was "
                "violated and must be root-caused (the operation itself continues safely)",
                _key_id(key),
            )
        except Exception:
            # By construction nothing lands here: close futures resolve with
            # a result, never an exception (see _start_close). Getting here
            # means that invariant broke — surface it loudly, but let the
            # caller proceed: failing it over close bookkeeping is worse.
            logger.exception(
                "BUG: unexpected error while waiting for pending close of cache key %s — "
                "registry futures must only ever resolve with None (see _start_close), so "
                "the closing-registry contract was violated and must be root-caused "
                "(the operation itself continues safely)",
                _key_id(key),
            )

    def _wrap_cached_value(self, entry):
        if self._lease:
            return entry.lease()
        return entry.value

    def _make_entry(self, key, value):
        return _LeasedCacheEntry(value, key=key, cache=self)

    def _detach_entry(self, entry):
        if self._lease:
            entry.detach_from_cache()
        else:
            self._track_close(entry.key, entry.value)

    def get_or_create(self, key, factory):
        # Disabled-cache mode: act as a pass-through. Caller owns the value's
        # lifecycle — matches ``functools.lru_cache(maxsize=0)``.
        if self._maxsize == 0:
            return factory()

        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._cache[key].last_touched = time.monotonic()
                return self._wrap_cached_value(self._cache[key])
            pending_closes = self._snapshot_pending_closes(key)

        if pending_closes:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                # No loop in this thread: block until the previous values for
                # this key have fully closed (workers exited, locks released),
                # bounded so a wedged close can't hang the caller forever.
                for pending_close in pending_closes:
                    self._block_on_pending_close(key, pending_close)
            # With a running loop we must not block it — the close may be a
            # task scheduled on this very loop. Async callers go through
            # ``aget_or_create``; this residual sync-on-loop window keeps the
            # worker open-retry as its backstop.

        value = factory()
        entry = self._make_entry(key, value)

        # Decide outcome under the lock; defer ``_track_close`` until
        # after release. The close can run arbitrary user code
        # (sync ``close()``, ``asyncio.run`` for an async ``close()``,
        # logging) and even re-enter cache creation in some adapter
        # close paths — running it under ``self._lock`` would either
        # stall every cache user or deadlock outright.
        loser_value = None
        evicted_values = []
        with self._lock:
            # Re-check after releasing lock — another thread may have created it.
            if key in self._cache:
                self._cache.move_to_end(key)
                loser_value = value
                cached = self._wrap_cached_value(self._cache[key])
            else:
                # ``None`` means unbounded — skip the eviction check entirely.
                while self._maxsize is not None and len(self._cache) >= self._maxsize:
                    # Evict the least-recently-used entry that is not pinned.
                    # When every entry is pinned, overflow ``maxsize`` instead
                    # of closing a value that is still actively in use.
                    eviction_key = next(
                        (
                            candidate
                            for candidate in self._cache
                            if self._pinned_predicate is None
                            or not self._pinned_predicate(candidate)
                        ),
                        None,
                    )
                    if eviction_key is None:
                        break
                    evicted_values.append(self._cache.pop(eviction_key))
                self._cache[key] = entry
                cached = self._wrap_cached_value(entry)

        if loser_value is not None:
            self._track_close(key, loser_value)
        for evicted_value in evicted_values:
            self._detach_entry(evicted_value)
        return cached

    async def aget_or_create(self, key, factory):
        """Async counterpart of :meth:`get_or_create` that waits for an in-flight
        close of the same key before constructing a new value.

        The wait is the whole point of the closing registry: when an entry was
        just evicted and its DB worker is still shutting down (and so still holds
        the on-disk file lock), constructing a new value here would spawn a
        second worker that races the first for the lock and fails. Awaiting the
        close future via ``asyncio.wrap_future`` suspends this coroutine without
        blocking the loop, so the close (which may run as a task on this same
        loop) can complete first.

        The actual construction still goes through the synchronous
        :meth:`get_or_create` (which re-checks the cache and only calls
        ``factory`` on a miss) — the residual window between the await and that
        call is covered by the worker's open-retry backstop.
        """
        if self._maxsize == 0:
            return factory()

        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._cache[key].last_touched = time.monotonic()
                return self._wrap_cached_value(self._cache[key])
            pending_closes = self._snapshot_pending_closes(key)

        for pending_close in pending_closes:
            await self._wait_for_pending_close(
                key, pending_close, "proceeding to create a new value"
            )

        return self.get_or_create(key, factory)

    def cache_clear(self):
        """Close and remove all cached entries."""
        # Capture the values under the lock; close them after release so
        # arbitrary close() code can't stall every cache user (or
        # deadlock by re-entering cache creation).
        with self._lock:
            entries = list(self._cache.values())
            self._cache.clear()
        for entry in entries:
            self._detach_entry(entry)

    def evict(self, key) -> bool:
        """Remove a single entry by key and request its close.

        Returns True if an entry was evicted, False if the key wasn't
        cached. Uses the same defer-close-after-lock pattern as
        ``get_or_create`` / ``cache_clear`` so user close() code can't
        deadlock the cache.
        """
        with self._lock:
            entry = self._cache.pop(key, None)
        if entry is None:
            return False
        self._detach_entry(entry)
        return True

    def evict_and_close(self, key) -> bool:
        """Remove *key* and close its value NOW, even while callers still hold
        proxies.

        For deliberate teardown (the dataset-queue release path): the worker
        process must exit and release its on-disk file locks promptly, and an
        idle holder — e.g. a test keeping an engine handle across pipeline
        calls — would otherwise defer the close indefinitely, so the next
        creation for the same database exhausts the worker's open-retry
        against a lock that is never released. Holders of the now-dead value
        re-resolve on next use (the engine handles' re-resolution path).

        Capacity eviction must NOT use this — it would close a value that is
        actively in use mid-call; plain :meth:`evict` defers for those.

        The close is tracked in the pending-close registry (creators for the
        same key wait for it) and, for subprocess-backed values, runs on the
        dedicated close threads. Returns True if the entry was present.
        """
        with self._lock:
            entry = self._cache.pop(key, None)
        if entry is None:
            return False

        value_to_close = None
        with entry._lock:
            entry.in_cache = False
            entry.close_requested = True
            # Marking the entry closed under the lock makes a stray proxy
            # finalizer firing later a no-op (no double close). The proxy ref
            # itself must be held past the lock: if it is the last reference,
            # dropping it runs the weakref finalizer, which re-enters
            # ``proxy_released`` and deadlocks on ``entry._lock`` (same hazard
            # as ``detach_from_cache``).
            proxy_to_drop = entry.proxy
            entry.proxy = None
            if not entry.closed:
                entry.closed = True
                value_to_close = entry.value

        # Outside the locks — close code can log or re-enter cache paths.
        if value_to_close is not None:
            self._track_close(entry.key, value_to_close)
        del proxy_to_drop
        return True

    def touch(self, key) -> bool:
        """Refresh *key*'s idle timestamp without creating or returning it.

        Called at dataset-queue release when the idle-TTL keep-alive is on:
        pinned engine handles bypass cache lookups entirely, so hit-time
        refreshes alone would under-count usage. Returns True if the entry
        exists.
        """
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                return False
            entry.last_touched = time.monotonic()
            return True

    def evict_and_close_idle(self, idle_seconds: float) -> int:
        """Force-close every subprocess-backed entry idle for more than
        *idle_seconds*.

        The idle-TTL reaper's sweep. Two kinds of entries are skipped:

        * Keys matching the pinned predicate — the same live "this dataset
          holds an active queue slot" check that protects entries from
          capacity eviction; a query running longer than the TTL must not
          have its engine closed underneath it.
        * Values without ``_subprocess_mode`` — remote adapters (Postgres,
          Neo4j, ...) hold no worker process and no file locks, so the
          keep-alive lifecycle does not apply to them; they stay cached
          under the LRU capacity rules exactly as before the TTL existed.
          Closing them here would also dispose loop-bound resources (e.g.
          SQLAlchemy pools) from the reaper thread's foreign event loop.

        Each expired entry goes through :meth:`evict_and_close` (immediate
        close despite idle proxy holders, registered in the pending-close
        registry, off-loop on the close threads). A request racing the
        sweep at the exact expiry instant is absorbed by the registry wait,
        the worker open-retry, and handle re-resolution. Returns the number
        of entries closed.
        """
        deadline = time.monotonic() - idle_seconds
        with self._lock:
            expired = [
                key
                for key, entry in self._cache.items()
                if entry.last_touched < deadline
                and getattr(entry.value, "_subprocess_mode", False)
                and (self._pinned_predicate is None or not self._pinned_predicate(key))
            ]
        closed = 0
        for key in expired:
            if self.evict_and_close(key):
                closed += 1
        return closed

    def evict_where(self, predicate) -> int:
        """Remove every entry whose key satisfies *predicate* and request close.

        Returns the number of entries evicted. Uses the same
        defer-close-after-lock pattern as ``evict``. The predicate runs under
        the cache lock, so it must be a pure function of the key.
        """
        with self._lock:
            matched_keys = [key for key in self._cache if predicate(key)]
            entries = [self._cache.pop(key) for key in matched_keys]
        for entry in entries:
            self._detach_entry(entry)
        return len(entries)

    def contains(self, key) -> bool:
        """Check whether *key* is currently in the cache without creating."""
        with self._lock:
            return key in self._cache

    def cache_info(self):
        """Return current size and max size."""
        with self._lock:
            return CacheInfo(size=len(self._cache), maxsize=self._maxsize)


def closing_lru_cache(maxsize: int | None = 128, lease: bool = True, pinned_predicate=None):
    """Decorator that caches return values in a :class:`ClosingLRUCache`.

    Drop-in replacement for ``@functools.lru_cache`` that closes values once
    they are both removed from the cache and no longer held by caller code.
    ``maxsize`` semantics match ``functools.lru_cache``: positive int =
    bounded; ``0`` (or negative) = disabled; ``None`` = unbounded.
    ``pinned_predicate`` protects matching keys from capacity eviction (see
    :class:`ClosingLRUCache`). A predicate that exposes ``bind_signature`` is
    bound to the cached function's parameter-name -> position map at
    decoration time, so it can address key fields by parameter name and fail
    loudly on a name that doesn't exist (e.g.
    ``dataset_queue_pin_predicate("graph_database_name")``).

    The decorated function gains ``cache_clear()`` and ``cache_info()``
    attributes, matching the ``lru_cache`` API, as well as a ``__wrapped__``
    attribute pointing to the original function.
    """

    def decorator(fn):
        # Parameter-name -> positional index of ``fn``, so key-scanning helpers
        # (``cache_evict_matching``) and name-bound pin predicates can resolve
        # named criteria against the positional part of a cache key.
        _param_positions = {
            name: index for index, name in enumerate(inspect.signature(fn).parameters)
        }

        bind_signature = getattr(pinned_predicate, "bind_signature", None)
        if callable(bind_signature):
            bind_signature(_param_positions)

        cache = ClosingLRUCache(maxsize=maxsize, lease=lease, pinned_predicate=pinned_predicate)
        _DECORATED_CACHES.add(cache)

        def _key(args, kwargs):
            # ``_KW_MARK`` separates positional from keyword args so
            # ``fn(("a", 1))`` and ``fn(a=1)`` don't collide.
            if kwargs:
                return args + (_KW_MARK,) + tuple(sorted(kwargs.items()))
            return args

        @wraps(fn)
        def wrapper(*args, **kwargs):
            return cache.get_or_create(_key(args, kwargs), lambda: fn(*args, **kwargs))

        async def acall(*args, **kwargs):
            """Async acquisition that waits for an in-flight close of the same
            key before constructing. Pass exactly the args the sync ``wrapper``
            would use so the cache key matches.
            """
            return await cache.aget_or_create(_key(args, kwargs), lambda: fn(*args, **kwargs))

        def cache_evict(*args, **kwargs) -> bool:
            """Evict a single entry whose key matches the given args.

            Pass exactly the same args the original call used — the key
            is built with the same scheme as ``wrapper``. Returns True
            if the entry was present.
            """
            return cache.evict(_key(args, kwargs))

        def cache_evict_and_close(*args, **kwargs) -> bool:
            """Evict a single entry and close its value immediately, even if
            callers still hold proxies — see ``ClosingLRUCache.evict_and_close``
            for when this is (and is not) appropriate. Key scheme matches
            ``cache_evict``. Returns True if the entry was present.
            """
            return cache.evict_and_close(_key(args, kwargs))

        def cache_touch(*args, **kwargs) -> bool:
            """Refresh the idle timestamp of the entry matching the given
            args (key scheme matches ``cache_evict``). Returns True if the
            entry exists."""
            return cache.touch(_key(args, kwargs))

        def cache_evict_where(predicate) -> int:
            """Evict every cached entry whose key satisfies *predicate*.

            The predicate receives the raw cache key: the positional-args
            tuple, extended with ``(_KW_MARK, *sorted kwarg items)`` when the
            cached call used keyword arguments. Returns the number of
            evicted entries.
            """
            return cache.evict_where(predicate)

        def cache_evict_matching(**criteria) -> int:
            """Evict every cached entry created with ALL the given argument values.

            Criteria are matched by *parameter name* against the cached call's
            arguments, whether they were passed positionally or by keyword —
            e.g. ``cache_evict_matching(graph_database_name="<uuid>")`` evicts
            only entries whose ``graph_database_name`` argument equals that
            value, never entries where the value happens to appear in some
            other field. Callers evicting by a shared identity field (e.g. a
            database name cached under several differently-keyed entries) use
            this instead of reconstructing exact keys.

            Raises ``ValueError`` on no criteria (it would evict the whole
            cache) or on parameter names not in the wrapped function's
            signature (typo protection). Entries whose key does not record a
            criterion's parameter (the call omitted an optional argument) do
            not match. Returns the number of evicted entries.
            """
            return cache.evict_where(_build_matcher(criteria))

        def _build_matcher(criteria):
            if not criteria:
                raise ValueError("cache_evict_matching requires at least one criterion")
            unknown = set(criteria) - set(_param_positions)
            if unknown:
                raise ValueError(f"Unknown parameter name(s) for {fn.__name__}: {sorted(unknown)}")

            def matches(key) -> bool:
                if _KW_MARK in key:
                    marker_index = key.index(_KW_MARK)
                    positional = key[:marker_index]
                    kwarg_values = dict(key[marker_index + 1 :])
                else:
                    positional = key
                    kwarg_values = {}
                for name, expected in criteria.items():
                    if name in kwarg_values:
                        actual = kwarg_values[name]
                    else:
                        position = _param_positions[name]
                        if position >= len(positional):
                            return False
                        actual = positional[position]
                    if actual != expected:
                        return False
                return True

            return matches

        async def cache_await_closed(**criteria) -> None:
            """Wait until every pending close whose cached call matches
            ``criteria`` has fully completed (workers exited, locks released).
            With no criteria, waits for every pending close in this cache.
            """
            predicate = _build_matcher(criteria) if criteria else None
            await cache.await_pending_closes(predicate)

        def cache_contains(*args, **kwargs) -> bool:
            """Return True if the key is cached, without creating."""
            return cache.contains(_key(args, kwargs))

        wrapper.cache_clear = cache.cache_clear
        wrapper.cache_evict = cache_evict
        wrapper.cache_evict_and_close = cache_evict_and_close
        wrapper.cache_touch = cache_touch
        wrapper.cache_evict_where = cache_evict_where
        wrapper.cache_evict_matching = cache_evict_matching
        wrapper.cache_await_closed = cache_await_closed
        wrapper.cache_contains = cache_contains
        wrapper.cache_info = cache.cache_info
        wrapper.acall = acall
        wrapper.__wrapped__ = fn
        return wrapper

    return decorator
