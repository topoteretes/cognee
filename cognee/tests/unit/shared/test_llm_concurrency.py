"""Unit tests for the LLM in-flight concurrency cap (per backend model).

Config defaults for the cap live in
cognee/tests/unit/infrastructure/llm/test_llm_config_rate_limit_defaults.py.

Pure-asyncio tests (no backend): helper tasks hold a "request" open on a
time-based gate (opens on demand, auto-closes after a short window) and
release only when the test says so. Assertions are on OBSERVED concurrency —
how many requests were in flight simultaneously — so the tests prove the cap
holds instead of merely proving a semaphore object was constructed. The
"uncapped" tests prove disabled caps are non-blocking: they complete even
with more tasks open than any plausible cap.
"""

import asyncio
import os
import time
from contextlib import asynccontextmanager

import pytest

import cognee.shared.rate_limiting as rl
from cognee.infrastructure.llm.config import LLMConfig

pytestmark = pytest.mark.asyncio


# --- Fixture: pristine seam state ----------------------------------------------


@pytest.fixture(autouse=True)
def _clean_seam_state():
    """Each test gets fresh limiters/semaphores/policy; nothing leaks."""
    rl._llm_rate_limiters.clear()
    rl._embedding_rate_limiters.clear()
    rl._concurrency_state.clear()
    from cognee.infrastructure.llm.config import llm_overload_policy

    llm_overload_policy._paced_until = 0.0
    yield
    rl._llm_rate_limiters.clear()
    rl._embedding_rate_limiters.clear()
    rl._concurrency_state.clear()
    llm_overload_policy._paced_until = 0.0
    # _set_env builds the cached config from a stripped env (no LLM key);
    # monkeypatch restores the env, so drop the cached config too, or later
    # tests in this process see "no LLM key configured".
    from cognee.infrastructure.llm.config import get_llm_config

    get_llm_config.cache_clear()


# --- Helpers ------------------------------------------------------------------


class _Gate:
    """Time-based open/closed gate.

    ``open_for(seconds)`` lets acquirers through for that window and then
    closes again — so a forgotten open can never hang the suite. ``wait()``
    returns once the gate has been open long enough to be considered in
    flight. A closed gate is re-checked in a loop because asyncio gives
    cancelled waiters no wake-up ordering guarantees.
    """

    def __init__(self):
        self._open_until = 0.0

    def open_for(self, seconds):
        self._open_until = max(self._open_until, time.monotonic() + seconds)

    async def wait(self, timeout=10.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() >= self._open_until:
            if time.monotonic() > deadline:
                raise TimeoutError("_Gate did not open within its timeout")
            await asyncio.sleep(0.01)


class _Held:
    """A dispatch task parked inside the seam, holding its slot + permit."""

    def __init__(self, task, in_flight, handle):
        self._task = task
        self._in_flight = in_flight
        self._handle = handle

    async def entered(self, timeout=10.0):
        """Wait until this request is observably in flight."""
        deadline = time.monotonic() + timeout
        while self._in_flight.value == 0:
            if self._task.done():
                # Surface seam errors immediately instead of timing out.
                exc = self._task.exception()
                if exc is not None:
                    raise exc
                raise RuntimeError("dispatch task ended before entering seam")
            if time.monotonic() > deadline:
                raise TimeoutError("dispatch never reached the seam")
            await asyncio.sleep(0.01)

    async def release(self):
        """Let the dispatch return and wait for the task to finish."""
        self._handle.cancel()
        await self._task


def _hold_open(seam_factory, gate, in_flight, config=None):
    """Start a task that enters ``seam_factory()()`` and parks until released.

    A *factory* (e.g. ``_seam``) is passed, not a context-manager instance:
    each concurrent request needs its own seam object. The gate lives INSIDE
    the context: entering the seam (semaphore acquire + RPM token) happens
    first, then the task waits for "backend ready" while holding its slot —
    like a real dispatch awaiting a slow response. ``config``, when given, is
    bound on the task's own context so the seam reads it (tasks do not
    inherit the caller's ContextVar state).
    """

    async def _request():
        token = None
        if config is not None:
            from cognee.context_global_variables import llm_config as llm_config_ctx

            token = llm_config_ctx.set(config)
        try:
            try:
                async with seam_factory():
                    await gate.wait()
                    in_flight.increment()
                    try:
                        # Parked "in flight": resolved by release() or the test gate.
                        fut = asyncio.get_running_loop().create_future()
                        try:
                            await fut
                        except asyncio.CancelledError:
                            pass
                    finally:
                        in_flight.decrement()
            except asyncio.CancelledError:
                # Normal in this harness: release() cancels a request that is
                # still queued on the seam's semaphore (never entered it).
                pass
        finally:
            if token is not None:
                from cognee.context_global_variables import llm_config as llm_config_ctx

                llm_config_ctx.reset(token)

    task = asyncio.ensure_future(_request())
    return _Held(task, in_flight, task)


class _Counter:
    """Atomic-ish in-flight counter with a high-water mark."""

    def __init__(self):
        self.value = 0
        self.max_seen = 0

    def increment(self):
        self.value += 1
        self.max_seen = max(self.max_seen, self.value)

    def decrement(self):
        self.value -= 1


@asynccontextmanager
async def _seam():
    """The production seam exactly as adapters call it."""
    async with rl.llm_rate_limiter_context_manager():
        yield


def _set_env(monkeypatch, **values):
    # Always clear the credential triple first: cognee loads .env into
    # os.environ at import, and pydantic-settings treats "some but not all"
    # of (LLM_MODEL, LLM_ENDPOINT, LLM_API_KEY) as a validation error. Same
    # isolation trick as test_llm_config_rate_limit_defaults.py.
    for var in ("LLM_PROVIDER", "LLM_MODEL", "LLM_ENDPOINT", "LLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    for key, value in values.items():
        monkeypatch.delenv(key, raising=False)
    for key, value in values.items():
        if value is not None:
            monkeypatch.setenv(key, str(value))
    from cognee.infrastructure.llm import config as llm_config_module

    llm_config_module.get_llm_config.cache_clear()


def _build(**kwargs):
    """Build an LLMConfig from kwargs alone, never the ambient env."""
    defaults = {
        "llm_provider": "openai",
        "llm_model": "gpt-4o-mini",
        "llm_api_key": "test-key",
        "llm_endpoint": "https://api.openai.com",
        "_env_file": None,
    }
    defaults.update(kwargs)
    return LLMConfig(**defaults)


# --- Tests --------------------------------------------------------------------


async def test_unset_cap_lets_unbounded_requests_run(monkeypatch):
    """Cap disabled: 10 simultaneous requests all proceed (fast path)."""
    _set_env(
        monkeypatch,
        LLM_MAX_CONCURRENT_REQUESTS=0,
        LLM_RATE_LIMIT_ENABLED="false",
    )
    counter = _Counter()
    gate = _Gate()
    held = [_hold_open(_seam, gate, counter) for _ in range(10)]
    try:
        gate.open_for(1.0)
        await asyncio.wait_for(asyncio.gather(*(h.entered() for h in held)), timeout=10)
        assert counter.max_seen == 10
    finally:
        for h in held:
            gate.open_for(2.0)
        await asyncio.wait_for(asyncio.gather(*(h.release() for h in held)), timeout=10)


async def test_cap_holds_back_extra_requests(monkeypatch):
    """Cap 2: the 3rd and 4th requests stay outside the seam until slots free."""
    _set_env(
        monkeypatch,
        LLM_MAX_CONCURRENT_REQUESTS=2,
        LLM_RATE_LIMIT_ENABLED="false",
    )
    counter = _Counter()
    gate = _Gate()
    held = [_hold_open(_seam, gate, counter) for _ in range(4)]
    try:
        gate.open_for(1.0)
        await asyncio.wait_for(asyncio.gather(*(h.entered() for h in held[:2])), timeout=10)
        # The extras must still be queued: give them many scheduler slices.
        for _ in range(50):
            await asyncio.sleep(0)
        assert counter.max_seen == 2
        # Free one slot; exactly one extra gets in, no more.
        await asyncio.wait_for(held[0].release(), timeout=10)
        await asyncio.wait_for(held[2].entered(), timeout=10)
        for _ in range(50):
            await asyncio.sleep(0)
        assert counter.max_seen == 2
    finally:
        gate.open_for(2.0)
        await asyncio.wait_for(asyncio.gather(*(h.release() for h in held[1:])), timeout=10)


async def test_backends_do_not_share_slots(monkeypatch):
    """Two models hit their own caps; a capped backend never starves another.

    This is the objection that sank the single-global-gateway semaphore in
    PR #4321: one slow backend must not queue requests aimed at others.
    """
    _set_env(
        monkeypatch,
        LLM_MAX_CONCURRENT_REQUESTS=1,
        LLM_RATE_LIMIT_ENABLED="false",
    )

    slow = _build(llm_provider="ollama", llm_model="slow-llama")
    fast = _build(llm_provider="openai", llm_model="gpt-4o-mini")

    slow_gate = _Gate()
    fast_gate = _Gate()

    slow_counter = _Counter()
    fast_counter = _Counter()

    held_slow_1 = _hold_open(_seam, slow_gate, slow_counter, config=slow)
    held_slow_2 = _hold_open(_seam, slow_gate, slow_counter, config=slow)
    held_fast_1 = _hold_open(_seam, fast_gate, fast_counter, config=fast)
    try:
        fast_gate.open_for(2.0)
        # The fast backend passes immediately despite the slow one being capped.
        await asyncio.wait_for(held_fast_1.entered(), timeout=10)
        assert fast_counter.max_seen == 1

        slow_gate.open_for(2.0)
        await asyncio.wait_for(held_slow_1.entered(), timeout=10)
        for _ in range(50):
            await asyncio.sleep(0)
        assert slow_counter.max_seen == 1
        assert fast_counter.max_seen == 1
    finally:
        await asyncio.wait_for(
            asyncio.gather(*(h.release() for h in (held_slow_1, held_slow_2, held_fast_1))),
            timeout=10,
        )


async def test_slots_released_on_error(monkeypatch):
    """A failing dispatch gives its slot back (retry loops must not leak)."""
    _set_env(
        monkeypatch,
        LLM_MAX_CONCURRENT_REQUESTS=1,
        LLM_RATE_LIMIT_ENABLED="false",
    )

    async def _fail_once():
        try:
            async with _seam():
                raise RuntimeError("429 rate limit")
        except RuntimeError:
            pass

    await asyncio.wait_for(asyncio.gather(*[_fail_once() for _ in range(5)]), timeout=10)

    # A slot is definitely free: a held request still gets in.
    counter = _Counter()
    gate = _Gate()
    held = _hold_open(_seam, gate, counter)
    try:
        gate.open_for(1.0)
        await asyncio.wait_for(held.entered(), timeout=10)
        assert counter.max_seen == 1
    finally:
        gate.open_for(2.0)
        await asyncio.wait_for(held.release(), timeout=10)


async def test_waiting_on_the_rpm_bucket_holds_no_slot(monkeypatch):
    """Pacing runs before the slot is taken: a request queued on the token bucket
    must leave the slot free for whoever already has a token."""
    _set_env(
        monkeypatch,
        LLM_MAX_CONCURRENT_REQUESTS=1,
        LLM_RATE_LIMIT_ENABLED="true",
        LLM_RATE_LIMIT_REQUESTS=1,
        LLM_RATE_LIMIT_INTERVAL=60,
    )
    counter = _Counter()
    gate = _Gate()
    first = _hold_open(_seam, gate, counter)
    gate.open_for(2.0)
    await asyncio.wait_for(first.entered(), timeout=10)
    await asyncio.wait_for(first.release(), timeout=10)

    # The bucket is now empty for ~60s, so this request parks on the limiter.
    second = _hold_open(_seam, gate, _Counter())
    for _ in range(50):
        await asyncio.sleep(0)
    assert not second._task.done()

    (semaphore,) = (entry[1] for entry in rl._concurrency_state.values())
    assert not semaphore.locked(), "a request waiting on the RPM bucket holds a slot"

    second._task.cancel()
    await asyncio.gather(second._task, return_exceptions=True)


async def test_retry_backoff_does_not_hold_a_slot(monkeypatch):
    """Through a real adapter's tenacity retry: a failed attempt frees its slot
    before backing off, so another call runs during the backoff, and the retry
    takes a slot again when it resumes."""
    import litellm

    from cognee.infrastructure.llm.structured_output_framework.litellm_native.native_adapter import (
        NativeLiteLLMAdapter,
    )

    _set_env(
        monkeypatch,
        LLM_MAX_CONCURRENT_REQUESTS=1,
        LLM_RATE_LIMIT_ENABLED="false",
        AUTO_RATE_LIMIT="false",
    )

    # Tenacity sleeps through asyncio.sleep; park the adapter's backoff (>= 1s)
    # on an event instead of waiting it out. Short sleeps run as usual.
    real_sleep = asyncio.sleep
    in_backoff = asyncio.Event()
    resume = asyncio.Event()

    async def _sleep(seconds, *args, **kwargs):
        if seconds >= 1:
            in_backoff.set()
            await resume.wait()
            return
        await real_sleep(seconds, *args, **kwargs)

    monkeypatch.setattr(asyncio, "sleep", _sleep)

    in_flight = _Counter()
    calls = {"n": 0}

    async def _acompletion(**kwargs):
        calls["n"] += 1
        in_flight.increment()
        try:
            await real_sleep(0)
            if calls["n"] == 1:
                raise ConnectionError("backend unavailable")
            return litellm.ModelResponse(
                choices=[{"message": {"role": "assistant", "content": "ok"}}]
            )
        finally:
            in_flight.decrement()

    monkeypatch.setattr(litellm, "acompletion", _acompletion)

    adapter = NativeLiteLLMAdapter(
        api_key="test-key", model="ollama/phi4", max_completion_tokens=256
    )
    retried = asyncio.ensure_future(adapter.acreate_structured_output("q", "s", str))
    await asyncio.wait_for(in_backoff.wait(), timeout=10)

    # The retrying call is backing off; with a cap of 1 this call only gets
    # in if the failed attempt released its slot.
    assert (
        await asyncio.wait_for(adapter.acreate_structured_output("q", "s", str), timeout=5) == "ok"
    )

    resume.set()
    assert await asyncio.wait_for(retried, timeout=5) == "ok"
    assert calls["n"] == 3
    assert in_flight.max_seen == 1


async def test_each_event_loop_gets_its_own_rate_limiter(monkeypatch):
    """aiolimiter binds a limiter to the loop that first waits on it, so a shared
    one made a request on a second loop await a future of the first and raise.
    Each loop gets its own limiter, and its own budget."""
    from types import SimpleNamespace

    import cognee.infrastructure.databases.vector.embeddings.config as embedding_config_module

    config = SimpleNamespace(embedding_rate_limit_requests=1, embedding_rate_limit_interval=60)
    monkeypatch.setattr(embedding_config_module, "get_embedding_config", lambda: config)

    async def take_a_token():
        limiter = rl._get_embedding_rate_limiter()
        await asyncio.wait_for(limiter.acquire(), timeout=2)
        return limiter

    first = await take_a_token()  # this loop's only token for the next minute
    second = await asyncio.to_thread(asyncio.run, take_a_token())

    assert second is not first


async def test_closed_event_loops_are_released(monkeypatch):
    """A limiter keeps its loop alive, so the caches drop the entries of a loop once
    it has closed; finished asyncio.run() calls do not pile up."""
    import gc
    import weakref
    from types import SimpleNamespace

    import cognee.infrastructure.databases.vector.embeddings.config as embedding_config_module

    config = SimpleNamespace(embedding_rate_limit_requests=10, embedding_rate_limit_interval=60)
    monkeypatch.setattr(embedding_config_module, "get_embedding_config", lambda: config)

    async def take_a_token():
        await asyncio.wait_for(rl._get_embedding_rate_limiter().acquire(), timeout=2)
        return weakref.ref(asyncio.get_running_loop())

    loops = [await asyncio.to_thread(asyncio.run, take_a_token()) for _ in range(3)]
    rl._running_loop_id()  # the next use of the caches drops closed loops
    gc.collect()

    assert all(loop() is None for loop in loops)


async def test_closed_loop_cleanup_survives_a_concurrent_cleanup(monkeypatch):
    """Loops run in their own threads, so while one cleanup scans the caches another
    thread may clean up the same loop or register a new one. A fake closed loop does
    both from inside the scan, deterministically."""
    monkeypatch.setattr(rl, "_loops", {})
    monkeypatch.setattr(rl, "_concurrency_state", {})
    monkeypatch.setattr(rl, "_llm_rate_limiters", {})
    monkeypatch.setattr(rl, "_embedding_rate_limiters", {})

    class FakeLoop:
        def __init__(self, closed):
            self.closed = closed

        def is_closed(self):
            return self.closed

    class InterruptingLoop(FakeLoop):
        newcomer = None

        def is_closed(self):
            if self.newcomer is None:
                self.newcomer = FakeLoop(closed=False)
                rl._drop_closed_loops()  # another thread's cleanup
                rl._loops[id(self.newcomer)] = self.newcomer  # another thread's new loop
            return True

    closed = InterruptingLoop(closed=True)
    rl._loops[id(closed)] = closed
    rl._concurrency_state[("embedding_requests", id(closed), 4)] = (4, None)

    rl._drop_closed_loops()

    assert list(rl._loops) == [id(closed.newcomer)]
    assert rl._concurrency_state == {}
