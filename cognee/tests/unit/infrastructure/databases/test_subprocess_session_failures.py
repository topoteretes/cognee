"""Failure-path tests for the subprocess harness.

Covers the scenarios that used to silently hang or leak:
- Worker killed mid-request
- Init timeout
- Per-call timeout on a hung worker
- Non-picklable return value from the worker
- Table-handle release on ``RemoteLanceDBTable``
- Closed-adapter reuse is a hard error in both Kuzu and LanceDB adapters
"""

from __future__ import annotations

import asyncio
import logging
import multiprocessing as mp
import sys
import time

import pytest

from cognee_db_workers.harness import (
    HandleResult,
    ReplayStep,
    Request,
    Response,
    SubprocessSession,
    SubprocessTransportError,
    _describe_exitcode,
    run_worker_loop,
    spawn_without_main,
)

logger = logging.getLogger(__name__)

# These tests construct subprocess workers explicitly, so the
# *_SUBPROCESS_ENABLED=false the Windows CI jobs set cannot keep them from
# spawning. On Windows the spawned child intermittently deadlocks at
# interpreter startup (a python.exe frozen at ~3.8 MB that never signals
# ready) and pytest hangs on it until the job timeout -- observed with the
# watchdog on runs 33643650, 33648260941 and 33729891452. Tracked as
# SDK-540; unskip these when its fix lands. Full coverage continues on the
# ubuntu and macOS legs.
pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="explicit worker spawn deadlocks intermittently on Windows (SDK-540)",
)


# --- helper workers -------------------------------------------------------


OP_ECHO = 1
OP_SLEEP = 2
OP_RETURN_UNPICKLABLE = 3
OP_SLEEP_PARAM = 4
OP_RAISE_PICKLABLE = 5
OP_OPEN_HANDLE = 6
OP_READ_HANDLE = 7
OP_CLOSE_HANDLE = 8


def _echo(registry, req):
    return req.args[0]


def _sleep(registry, req):
    # Sleep forever — simulates a hung native call.
    time.sleep(60.0)


def _sleep_param(registry, req):
    # Bounded sleep used by race-window tests. Caller sets the duration.
    time.sleep(req.args[0])


class _NotPicklable:
    def __reduce__(self):  # pragma: no cover - deliberately broken
        raise TypeError("nope")


def _return_unpicklable(registry, req):
    return _NotPicklable()


def _raise_picklable(registry, req):
    # Raise an ordinary picklable exception with a deep call stack so the
    # remote traceback is non-trivial. Helper functions at module scope
    # so the inner frames show up in the traceback string.
    _layer_a()


def _layer_a():
    _layer_b()


def _layer_b():
    raise ValueError("worker-side boom")


def _open_handle(registry, req):
    hid = registry.register(req.args[0])
    return HandleResult(value=req.args[0], handle_id=hid)


def _read_handle(registry, req):
    return registry.get(req.handle_id)


def _close_handle(registry, req):
    registry.pop(req.handle_id)


DISPATCH = {
    OP_ECHO: _echo,
    OP_SLEEP: _sleep,
    OP_SLEEP_PARAM: _sleep_param,
    OP_RETURN_UNPICKLABLE: _return_unpicklable,
    OP_RAISE_PICKLABLE: _raise_picklable,
    OP_OPEN_HANDLE: _open_handle,
    OP_READ_HANDLE: _read_handle,
    OP_CLOSE_HANDLE: _close_handle,
}


def _worker_main(req_q, resp_q):
    run_worker_loop(DISPATCH, req_q, resp_q)


def _init_that_raises(registry):
    raise RuntimeError("boom during init")


def _failing_init_worker(req_q, resp_q):
    run_worker_loop(DISPATCH, req_q, resp_q, init=_init_that_raises)


def _never_ready_worker(req_q, resp_q):
    # Never emits the ready sentinel; caller is expected to time out.
    time.sleep(60)


def _stillborn_worker(req_q, resp_q):
    # Exits immediately without emitting the ready sentinel. Used to simulate
    # a respawn factory that keeps handing back dead workers.
    return


def _clean_exit_no_ready_worker(req_q, resp_q):
    # Simulates the Docker-PID-1 watchdog bug signature: the worker exits
    # cleanly (exitcode=0) before placing READY on the queue. The parent
    # would have hung for the full init timeout with no useful diagnostic
    # in the old code.
    import os as _os

    _os._exit(0)


def _put_error_then_die_worker(req_q, resp_q):
    # Queues an error Response and exits immediately, racing the
    # ``Queue`` feeder thread's flush against process death. Exercises
    # the post-death drain path in ``wait_for_ready``.
    resp_q.put(Response(error="init-side boom"))


def _signal_killed_worker(req_q, resp_q):
    # Send ourselves SIGTERM before READY to exercise the signal-decoding
    # path in ``_describe_exitcode``. We use SIGTERM rather than SIGKILL so
    # the negative exitcode is portable (SIGKILL=-9 on Linux but the test
    # body inspects whichever signal name appears — see assertions below).
    import os as _os
    import signal as _signal

    _os.kill(_os.getpid(), _signal.SIGTERM)


def _wait_for_worker_exit(session, timeout: float = 5.0) -> None:
    """Poll until the worker process is no longer alive, bounded by ``timeout``.

    Several tests SIGKILL the worker and then need to observe its death
    before issuing the next RPC. An unbounded wait hangs the suite if the
    kill signal is delivered out-of-order or the process never transitions
    (e.g. because it was reaped by another test's cleanup path).
    """
    deadline = time.time() + timeout
    while session._proc.is_alive() and time.time() < deadline:
        time.sleep(0.05)
    assert not session._proc.is_alive(), f"worker did not exit within {timeout}s"


def _start_session(target=_worker_main, **kwargs) -> SubprocessSession:
    ctx = mp.get_context("spawn")
    req_q = ctx.Queue()
    resp_q = ctx.Queue()
    proc = ctx.Process(target=target, args=(req_q, resp_q), daemon=True)
    with spawn_without_main():
        proc.start()
    session = SubprocessSession(proc, req_q, resp_q, **kwargs)
    session.wait_for_ready()
    return session


def _start_retryable_session(
    target=_worker_main,
    max_retries: int = 2,
    init_timeout: float = 10.0,
) -> SubprocessSession:
    """Session whose ``respawn_factory`` spawns an identical fresh worker,
    used to exercise the retry + replay machinery.
    """
    ctx = mp.get_context("spawn")

    def _spawn():
        req_q = ctx.Queue()
        resp_q = ctx.Queue()
        proc = ctx.Process(target=target, args=(req_q, resp_q), daemon=True)
        with spawn_without_main():
            proc.start()
        return proc, req_q, resp_q

    proc, req_q, resp_q = _spawn()
    session = SubprocessSession(
        proc,
        req_q,
        resp_q,
        respawn_factory=_spawn,
        max_retries=max_retries,
        init_timeout=init_timeout,
    )
    session.wait_for_ready()
    return session


# --- tests ---------------------------------------------------------------


def test_call_returns_echo():
    session = _start_session()
    try:
        resp = session.call(Request(op=OP_ECHO, args=("hello",)))
        assert resp.result == "hello"
    finally:
        session.shutdown()


# Note on monotonic-clock testing: ``_resolve_deadline`` and
# ``_wait_response`` switched from ``time.time()`` to ``time.monotonic()``
# (Copilot review comment 3167236652) so deadline math can't be skewed by
# wall-clock jumps. We deliberately don't add a unit test for this: a
# meaningful test would have to monkeypatch ``time.monotonic`` (or both
# clocks together) and inject a clock jump mid-call, which is invasive
# and brittle. The change is a clean swap to a strictly-monotonic source,
# verifiable by code review; the existing timeout/deadline tests
# (``test_call_timeout_on_hung_worker``, ``test_per_call_timeout_override``)
# continue to exercise the deadline path with the new clock domain.


def test_picklable_worker_exception_carries_remote_traceback():
    """When the worker raises a picklable exception, the local caller
    should see the same exception type AND have access to the remote
    traceback via ``__notes__`` (PEP 678). Without preservation, the
    worker-side stack frames are lost and debugging gets harder.
    """
    session = _start_session()
    try:
        with pytest.raises(ValueError, match="worker-side boom") as excinfo:
            session.call(Request(op=OP_RAISE_PICKLABLE))
        notes = getattr(excinfo.value, "__notes__", []) or []
        joined = "\n".join(notes)
        # Note: ``add_note`` is Python 3.11+. On 3.10 the test still
        # asserts the exception type/message but skips the notes check.
        if hasattr(excinfo.value, "add_note"):
            assert "Remote subprocess traceback:" in joined, (
                "remote traceback annotation missing from exception notes"
            )
            assert "_layer_b" in joined, "remote traceback should include worker-side stack frames"
    finally:
        session.shutdown()


def test_worker_killed_mid_request_flips_closed():
    # No respawn factory → no retry. Verify the session surfaces the
    # transport error and flips closed.
    session = _start_session()
    try:
        session._proc.kill()
        deadline = time.time() + 5
        while session._proc.is_alive() and time.time() < deadline:
            time.sleep(0.05)
        assert not session._proc.is_alive(), "worker did not die after kill()"

        with pytest.raises(SubprocessTransportError, match="Subprocess exited unexpectedly"):
            session.call(Request(op=OP_ECHO, args=("hi",)))
        # Session should now be flipped to closed; next call gets the faster,
        # explicit "session is closed" message.
        assert session._closed_event.is_set()
        with pytest.raises(SubprocessTransportError, match="session is closed"):
            session.call(Request(op=OP_ECHO, args=("hi",)))
    finally:
        session.shutdown()


def test_init_timeout_raises():
    """A worker that never puts the ready sentinel times out cleanly."""
    ctx = mp.get_context("spawn")
    req_q = ctx.Queue()
    resp_q = ctx.Queue()
    proc = ctx.Process(target=_never_ready_worker, args=(req_q, resp_q), daemon=True)
    with spawn_without_main():
        proc.start()
    session = SubprocessSession(proc, req_q, resp_q, init_timeout=1.0)
    with pytest.raises(RuntimeError, match="init timed out"):
        session.wait_for_ready()
    assert session._closed_event.is_set()


def test_init_failure_propagates():
    """If the worker's init callback raises, ``wait_for_ready`` should say so."""
    ctx = mp.get_context("spawn")
    req_q = ctx.Queue()
    resp_q = ctx.Queue()
    proc = ctx.Process(target=_failing_init_worker, args=(req_q, resp_q), daemon=True)
    with spawn_without_main():
        proc.start()
    session = SubprocessSession(proc, req_q, resp_q, init_timeout=5.0)
    with pytest.raises(RuntimeError, match="init failed"):
        session.wait_for_ready()
    assert session._closed_event.is_set()


def test_init_clean_exit_before_ready_surfaces_diagnostics():
    """Regression guard for the Docker-PID-1 watchdog bug: a worker that
    exits cleanly (exitcode=0) before emitting READY must surface a
    specific error within seconds, with ``exitcode=0`` embedded in the
    message so the cause is visible from a single log line.

    The old code hung for the full init timeout with the unhelpful
    message ``"Subprocess init timed out after 60.0s"`` — see PR #2830.
    """
    ctx = mp.get_context("spawn")
    req_q = ctx.Queue()
    resp_q = ctx.Queue()
    proc = ctx.Process(target=_clean_exit_no_ready_worker, args=(req_q, resp_q), daemon=True)
    with spawn_without_main():
        proc.start()
    # Use a generous init_timeout so a failure here is the fast-path
    # "exited before ready" error, not the timeout error. The bugfix is
    # specifically that we DON'T wait the full timeout.
    session = SubprocessSession(proc, req_q, resp_q, init_timeout=30.0)
    started = time.monotonic()
    with pytest.raises(SubprocessTransportError, match="exited before signalling ready") as excinfo:
        session.wait_for_ready()
    elapsed = time.monotonic() - started
    assert elapsed < 5.0, f"fast-fail path took too long: {elapsed:.2f}s"
    msg = str(excinfo.value)
    assert "exitcode=0" in msg, f"expected exitcode=0 in diagnostics, got: {msg}"
    assert "alive=False" in msg, f"expected alive=False in diagnostics, got: {msg}"
    assert session._closed is True


def test_init_drain_recovers_late_error_response():
    """When the worker queues an error Response and immediately exits, the
    producer-side feeder thread may not have pushed the pickled bytes onto
    the pipe before the process dies. ``wait_for_ready`` must poll briefly
    after observing death so the error isn't swallowed.

    Without the drain, this test would surface the generic "exited before
    signalling ready" message and lose the worker's actual error text.
    """
    ctx = mp.get_context("spawn")
    req_q = ctx.Queue()
    resp_q = ctx.Queue()
    proc = ctx.Process(target=_put_error_then_die_worker, args=(req_q, resp_q), daemon=True)
    with spawn_without_main():
        proc.start()
    session = SubprocessSession(proc, req_q, resp_q, init_timeout=10.0)
    with pytest.raises(SubprocessTransportError, match="init failed") as excinfo:
        session.wait_for_ready()
    assert "init-side boom" in str(excinfo.value), (
        f"worker-side error text was dropped by the death race: {excinfo.value}"
    )
    assert session._closed is True


def test_pdeathsig_arms_and_skips_polling_watchdog_on_linux():
    """On Linux, ``set_pdeathsig`` arms the kernel parent-death signal and
    ``run_worker_loop`` skips the polling watchdog. Regression guard against
    a re-introduction of the Docker-PID-1 bug, where the polling watchdog's
    ``current_ppid == 1`` heuristic killed workers in containers where the
    legitimate parent is pid 1.
    """
    import sys

    from cognee_db_workers import harness as _harness

    if sys.platform != "linux":
        pytest.skip("pdeathsig is Linux-only")

    assert _harness.set_pdeathsig() is True, (
        "pdeathsig should arm successfully on Linux — if this fails, the polling "
        "watchdog will run and re-expose the PID-1 bug"
    )

    # Verify that ``run_worker_loop`` only starts the polling watchdog when
    # pdeathsig fails. We inspect the call sites directly rather than spawning
    # a child + introspecting threads, which is fragile.
    import inspect

    src = inspect.getsource(_harness.run_worker_loop)
    assert "if not set_pdeathsig():" in src, (
        "run_worker_loop must gate the polling watchdog behind pdeathsig success — "
        "otherwise the PID-1 race in the polling watchdog can fire in Linux containers"
    )


def test_describe_exitcode_decodes_signals():
    """Negative exitcodes are decoded into signal names with a short hint
    so production failure modes (OOM kills, segfaults) are readable in one
    log line. Unknown / non-negative codes pass through unchanged.
    """
    import signal as _signal

    # Round-trip the most common signals. Use the live ``signal.Signals``
    # enum rather than hard-coded numbers so the test is portable across
    # platforms where signal numbering differs.
    sigterm = _describe_exitcode(-int(_signal.SIGTERM))
    assert "SIGTERM" in sigterm and str(-int(_signal.SIGTERM)) in sigterm

    if hasattr(_signal, "SIGKILL"):
        sigkill = _describe_exitcode(-int(_signal.SIGKILL))
        assert "SIGKILL" in sigkill
        assert "OOM" in sigkill, (
            "SIGKILL should be annotated with the most common cause in production"
        )

    # Non-signal cases pass through as plain strings.
    assert _describe_exitcode(None) == "None"
    assert _describe_exitcode(0) == "0"
    assert _describe_exitcode(1) == "1"
    # An out-of-range negative code (no matching ``signal.Signals`` member)
    # must NOT raise and must NOT pretend to know what it is.
    assert _describe_exitcode(-999) == "-999"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason=(
        "POSIX signal-exitcode semantics: os.kill(pid, SIGTERM) maps to "
        "TerminateProcess on Windows with a positive exitcode (no negative "
        "signal number), so signal-name surfacing cannot be guaranteed. "
        "_describe_exitcode's POSIX decoding is covered by "
        "test_describe_exitcode_decodes_signals."
    ),
)
def test_init_signal_killed_worker_surfaces_signal_name():
    """End-to-end: a worker that dies to SIGTERM before READY surfaces
    ``exitcode=-15 (SIGTERM …)`` in the error message. Regression guard
    against the signal-decoding pipeline (faulthandler + ``_describe_exitcode``)
    silently coming undone.
    """
    import signal as _signal

    ctx = mp.get_context("spawn")
    req_q = ctx.Queue()
    resp_q = ctx.Queue()
    proc = ctx.Process(target=_signal_killed_worker, args=(req_q, resp_q), daemon=True)
    with spawn_without_main():
        proc.start()
    session = SubprocessSession(proc, req_q, resp_q, init_timeout=10.0)
    with pytest.raises(SubprocessTransportError, match="exited before signalling ready") as excinfo:
        session.wait_for_ready()
    msg = str(excinfo.value)
    expected_code = -int(_signal.SIGTERM)
    assert f"exitcode={expected_code}" in msg, msg
    assert "SIGTERM" in msg, f"signal name not decoded into diagnostic: {msg}"


def test_call_timeout_on_hung_worker():
    """A request that doesn't return within the deadline raises TimeoutError.

    Under the concurrent-RPC design a per-call timeout no longer marks the
    whole session closed — sibling in-flight calls can still complete and
    callers can issue fresh requests against the same session. The hung
    op stays pending on the worker until ``shutdown()`` reaps it.
    """
    session = _start_session(call_timeout=1.0)
    try:
        with pytest.raises(TimeoutError):
            session.call(Request(op=OP_SLEEP, args=()))
        # Session remains operational despite the per-call timeout.
        assert not session._closed_event.is_set()
    finally:
        session.shutdown()


def test_per_call_timeout_override():
    session = _start_session(call_timeout=60.0)
    try:
        # Override the session default for this one call
        with pytest.raises(TimeoutError):
            session.call(Request(op=OP_SLEEP, args=()), timeout=0.5)
    finally:
        session.shutdown()


def test_unpicklable_return_surfaces_error():
    session = _start_session()
    try:
        # The worker's pickle of the Response will fail when putting on the
        # queue. mp.Queue raises at put time. We just want to ensure it
        # doesn't hang the session.
        with pytest.raises(Exception):  # noqa: B017 - transport or timeout error depending on platform; the test guards against a hang
            session.call(Request(op=OP_RETURN_UNPICKLABLE, args=()), timeout=5.0)
    finally:
        session.shutdown()


# --- adapter integration -------------------------------------------------


@pytest.mark.asyncio
async def test_kuzu_adapter_rejects_use_after_close(tmp_path):
    from cognee.infrastructure.databases.graph.get_graph_engine import (
        create_graph_engine,
    )

    adapter = create_graph_engine(
        graph_database_provider="kuzu",
        graph_file_path=str(tmp_path / "kz"),
        graph_database_subprocess_enabled=True,
    )
    try:
        rows = await adapter.query("RETURN 1 AS x")
        assert rows == [(1,)]

        await adapter.close()

        with pytest.raises(RuntimeError, match="closed"):
            await adapter.query("RETURN 1")
    finally:
        # Idempotent close — guards against early assertion failure
        # leaking the subprocess-backed worker into other tests.
        try:
            await adapter.close()
        except Exception:
            logger.debug(
                "Ignoring exception in test_kuzu_adapter_rejects_use_after_close", exc_info=True
            )


# --- retry / replay -------------------------------------------------------


def test_retry_on_worker_sigkill_succeeds():
    """Kill the worker mid-request; the session respawns and the retry
    completes on the new worker.
    """
    session = _start_retryable_session(max_retries=2)
    try:
        # Prove baseline works
        assert session.call(Request(op=OP_ECHO, args=("a",))).result == "a"
        original_pid = session.pid

        session._proc.kill()
        # Give it a moment so the next call trips is_alive checks, not the
        # faster "already dead on entry" path.
        deadline = time.time() + 3
        while session._proc.is_alive() and time.time() < deadline:
            time.sleep(0.05)

        resp = session.call(Request(op=OP_ECHO, args=("after-respawn",)))
        assert resp.result == "after-respawn"
        assert session.pid != original_pid, "session should have respawned"
    finally:
        session.shutdown()


def test_retry_gives_up_after_max_retries():
    """If every respawn attempt also fails (here: the factory hands back a
    process that exits before sending the ready sentinel), the session
    eventually surfaces the transport error rather than looping forever.
    """
    # Tight init_timeout so the test doesn't sit on the default 60s.
    session = _start_retryable_session(max_retries=1, init_timeout=2.0)
    try:
        ctx = mp.get_context("spawn")

        def _stillborn_spawn():
            req_q = ctx.Queue()
            resp_q = ctx.Queue()
            proc = ctx.Process(target=_stillborn_worker, args=(req_q, resp_q), daemon=True)
            with spawn_without_main():
                proc.start()
            return proc, req_q, resp_q

        session._respawn_factory = _stillborn_spawn

        session._proc.kill()
        _wait_for_worker_exit(session)

        with pytest.raises(SubprocessTransportError):
            session.call(Request(op=OP_ECHO, args=("never",)))
    finally:
        session.shutdown()


def test_retry_does_not_fire_on_application_error():
    """Errors raised inside the worker's handler should NOT trigger a respawn
    — the retry would deterministically fail the same way and waste a full
    worker-start cycle.
    """
    session = _start_retryable_session(max_retries=3)
    try:
        original_pid = session.pid
        # OP 9999 is not registered → the worker returns a Response with
        # error="Unknown op 9999" (application error, not transport).
        with pytest.raises(RuntimeError, match="Unknown op"):
            session.call(Request(op=9999))
        assert session.pid == original_pid, "should NOT have respawned"
        # Session still usable after an application error.
        assert session.call(Request(op=OP_ECHO, args=("still-ok",))).result == "still-ok"
    finally:
        session.shutdown()


def test_replay_steps_fire_on_respawn():
    """Registered replay steps run (in registration order) against the
    freshly spawned worker before the original failing RPC is retried.
    Handle-remap bookkeeping is exercised by the full Kuzu integration
    test below; here we just verify the replay hook runs.
    """
    session = _start_retryable_session(max_retries=2)
    try:
        replay_invocations = []

        def _make_replay_req():
            replay_invocations.append("fired")
            return Request(op=OP_ECHO, args=("replay-run",))

        session.add_replay_step(ReplayStep(make_request=_make_replay_req, apply_new_handle=None))

        session._proc.kill()
        _wait_for_worker_exit(session)

        # First call after crash triggers: respawn → replay (one step) →
        # retry the original request on the new worker.
        resp = session.call(Request(op=OP_ECHO, args=("after",)))
        assert resp.result == "after"
        assert replay_invocations == ["fired"], (
            "Replay step must run exactly once during the respawn"
        )
    finally:
        session.shutdown()


@pytest.mark.asyncio
async def test_kuzu_adapter_survives_worker_sigkill(tmp_path):
    """End-to-end: kill the Kuzu subprocess mid-test; the adapter keeps
    working because the session respawns + replays the database/connection
    setup + retries the failing query.
    """
    from cognee.infrastructure.databases.graph.get_graph_engine import (
        create_graph_engine,
    )

    adapter = create_graph_engine(
        graph_database_provider="kuzu",
        graph_file_path=str(tmp_path / "kz"),
        graph_database_subprocess_enabled=True,
    )
    try:
        # Sanity: create a table + insert.
        await adapter.query("CREATE NODE TABLE IF NOT EXISTS N(id STRING PRIMARY KEY, name STRING)")
        await adapter.query(
            "CREATE (:N {id: $id, name: $name})",
            {"id": "a", "name": "Alice"},
        )
        rows = await adapter.query("MATCH (n:N) RETURN n.id, n.name")
        assert rows == [("a", "Alice")]

        # Now SIGKILL the worker.
        session = adapter._session
        old_pid = session.pid
        session._proc.kill()
        _wait_for_worker_exit(session)

        # Next query should respawn + replay + retry transparently. The Kuzu
        # DB on disk still has our row, so we expect it back.
        rows = await adapter.query("MATCH (n:N) RETURN n.id, n.name")
        assert rows == [("a", "Alice")]
        assert session.pid != old_pid
    finally:
        await adapter.close()


@pytest.mark.asyncio
async def test_lancedb_table_handle_release(tmp_path):
    """Opening a table allocates a worker-side handle; dropping the proxy
    must release it so the worker's handle dict doesn't grow unboundedly.
    """
    import pyarrow as pa

    from cognee.infrastructure.databases.vector.lancedb.subprocess.proxy import (
        LanceDBSubprocessSession,
        RemoteLanceDBConnection,
    )

    session = LanceDBSubprocessSession.start()
    try:
        conn = RemoteLanceDBConnection(session, url=str(tmp_path / "lance"), api_key=None)
        await conn.connect()
        schema = pa.schema(
            [
                ("id", pa.string()),
                ("vector", pa.list_(pa.float32(), 4)),
            ]
        )
        t = await conn.create_table("t", schema=schema, exist_ok=True)
        handle_id = t.handle_id
        assert handle_id is not None

        await t.release()
        # Releasing again is a no-op
        await t.release()

        # handle_id is now cleared; attempting to use the table fails loudly
        # (RuntimeError, not AssertionError — asserts get stripped under -O).
        with pytest.raises(RuntimeError, match="lancedb table handle released"):
            _ = t.handle_id
    finally:
        session.shutdown()


@pytest.mark.asyncio
async def test_lancedb_table_apply_new_handle_after_release_does_not_resurrect(tmp_path):
    """Race-window guard: if ``_respawn`` snapshotted ``_replay_steps`` before
    ``release()`` deregistered ours, the snapshot will replay our OPEN_TABLE
    step and fire ``_apply_new_handle`` on a proxy whose ``_handle_id`` is
    already ``None``. The callback must not write the new id back —
    otherwise the released table is silently resurrected.
    """
    import pyarrow as pa

    from cognee.infrastructure.databases.vector.lancedb.subprocess.proxy import (
        LanceDBSubprocessSession,
        RemoteLanceDBConnection,
    )

    session = LanceDBSubprocessSession.start()
    try:
        conn = RemoteLanceDBConnection(session, url=str(tmp_path / "lance"), api_key=None)
        await conn.connect()
        schema = pa.schema([("id", pa.string()), ("vector", pa.list_(pa.float32(), 4))])
        t = await conn.create_table("t", schema=schema, exist_ok=True)
        await t.release()
        assert t._handle_id is None

        # Simulate the racing replay: callback fires with a fresh handle id.
        result = t._apply_new_handle(99999)
        assert result is None, "released proxy must not register a remap entry"
        assert t._handle_id is None, "released proxy must not be resurrected"
    finally:
        session.shutdown()


@pytest.mark.asyncio
async def test_lancedb_connection_concurrent_connect_registers_one_replay_step(tmp_path):
    """Concurrent ``connect()`` callers must not each append their own
    OP_CONNECT replay step. Without the lock, every coroutine that
    observes ``_connected == False`` before the first one returns will
    register a duplicate, and every respawn then reconnects N times.
    """
    import asyncio as _asyncio

    from cognee.infrastructure.databases.vector.lancedb.subprocess.proxy import (
        LanceDBSubprocessSession,
        RemoteLanceDBConnection,
    )
    from cognee_db_workers.lancedb_protocol import OP_CONNECT

    session = LanceDBSubprocessSession.start()
    try:
        conn = RemoteLanceDBConnection(session, url=str(tmp_path / "lance"), api_key=None)

        # 16 concurrent connect() calls. The first to reach the slow path
        # should do the real work; the rest must be no-ops.
        await _asyncio.gather(*(conn.connect() for _ in range(16)))

        connect_steps = [s for s in session._replay_steps if s.make_request().op == OP_CONNECT]
        assert len(connect_steps) == 1, (
            f"expected exactly one OP_CONNECT replay step, got {len(connect_steps)} — "
            f"concurrent connect() calls are not properly serialized"
        )
        assert conn._connected is True
    finally:
        session.shutdown()


@pytest.mark.asyncio
async def test_lancedb_table_async_with_releases_handle(tmp_path):
    """``async with table:`` must release the worker-side handle on exit.

    Without a proper ``__aexit__``, the handle survives until GC runs and the
    worker's HandleRegistry grows unboundedly across cognify cycles.
    """
    import pyarrow as pa

    from cognee.infrastructure.databases.vector.lancedb.subprocess.proxy import (
        LanceDBSubprocessSession,
        RemoteLanceDBConnection,
    )

    session = LanceDBSubprocessSession.start()
    try:
        conn = RemoteLanceDBConnection(session, url=str(tmp_path / "lance"), api_key=None)
        await conn.connect()
        schema = pa.schema([("id", pa.string()), ("vector", pa.list_(pa.float32(), 4))])
        async with await conn.create_table("t", schema=schema, exist_ok=True) as t:
            assert t.handle_id is not None
        # Block-exit must have released the handle.
        with pytest.raises(RuntimeError, match="lancedb table handle released"):
            _ = t.handle_id
    finally:
        session.shutdown()


@pytest.mark.asyncio
async def test_lancedb_table_sync_with_releases_handle(tmp_path):
    """Sync ``with table:`` must release the handle on exit, matching
    upstream ``lancedb.AsyncTable.__exit__`` semantics. The proxy is
    constructed via the async public API; the sync exit is what we test."""
    import pyarrow as pa

    from cognee.infrastructure.databases.vector.lancedb.subprocess.proxy import (
        LanceDBSubprocessSession,
        RemoteLanceDBConnection,
    )

    session = LanceDBSubprocessSession.start()
    try:
        conn = RemoteLanceDBConnection(session, url=str(tmp_path / "lance"), api_key=None)
        await conn.connect()
        schema = pa.schema([("id", pa.string()), ("vector", pa.list_(pa.float32(), 4))])
        t = await conn.create_table("t", schema=schema, exist_ok=True)
        with t:
            assert t.handle_id is not None
        with pytest.raises(RuntimeError, match="lancedb table handle released"):
            _ = t.handle_id
    finally:
        session.shutdown()


def test_concurrent_shutdown_with_inflight_call_does_not_hang():
    """Stress: race ``shutdown()`` against an in-flight ``call()`` on the
    same session.

    Each iteration starts a fresh session, issues a slow
    ``OP_SLEEP_PARAM`` on a background thread, then fires ``shutdown()``
    while the caller is parked inside ``_resp_q.get()``.

    Important caveat about what this test does and does not catch.
    ``multiprocessing.Queue.get()`` holds an internal ``_rlock`` for the
    duration of the receive, so the consumer that calls ``get()`` first
    blocks any other consumer until it returns — they don't actually
    race byte-for-byte for the next item. The narrow remaining race is
    the window between the caller's ``_req_q.put`` and ``_resp_q.get``;
    it's microseconds wide and OS scheduling typically favors the
    already-parked caller. So in practice this test can't reliably
    *reproduce* the protocol-corruption mode the reviewer described
    against an unsynchronized ``shutdown()``.

    What it does verify: shutdown and call interleave safely under
    heavy contention — no thread hangs, every worker is reaped, no
    spurious exceptions surface. That's a useful regression guard
    against future ``shutdown()`` refactors that would, e.g., swallow
    the in-flight caller's get and cause it to wait until its deadline.
    """
    import threading

    n_iterations = 30
    errors: list[BaseException] = []
    errors_lock = threading.Lock()

    for _ in range(n_iterations):
        session = _start_session()

        def caller(s=session):
            try:
                # Short sleep — wide enough to be parked in ``get()`` when
                # the shutter arrives, but small enough to keep the test
                # quick. ``timeout=1.0`` so a stolen response surfaces as
                # ``TimeoutError`` within the iteration budget.
                s.call(Request(op=OP_SLEEP_PARAM, args=(0.05,)), timeout=1.0)
            except SubprocessTransportError:
                pass  # acceptable: session was closed mid-flight
            except TimeoutError:
                with errors_lock:
                    errors.append(
                        TimeoutError("call() timed out — response likely stolen by shutter")
                    )
            except Exception as exc:
                logger.debug(
                    "Ignoring exception in test_concurrent_shutdown_with_inflight_call_does_not_hang.caller",
                    exc_info=True,
                )
                with errors_lock:
                    errors.append(exc)

        def shutter(s=session):
            try:
                s.shutdown(timeout=1.0)
            except Exception as exc:
                logger.debug(
                    "Ignoring exception in test_concurrent_shutdown_with_inflight_call_does_not_hang.shutter",
                    exc_info=True,
                )
                with errors_lock:
                    errors.append(exc)

        ct = threading.Thread(target=caller)
        st = threading.Thread(target=shutter)
        ct.start()
        # Tiny delay to land the caller inside ``_resp_q.get()`` before
        # ``shutdown()`` puts its SHUTDOWN sentinel — but small enough that
        # the caller has not yet received a response.
        time.sleep(0.01)
        st.start()

        ct.join(timeout=5.0)
        st.join(timeout=5.0)
        assert not ct.is_alive() and not st.is_alive(), "race produced a hang"
        assert not session._proc.is_alive()

    assert not errors, f"unexpected exceptions across {n_iterations} iterations: {errors!r}"


# --- intentional shutdown is terminal ------------------------------------
#
# The retry path treats every transport error as a crash and respawns. A
# session its owner shut down must be the exception: a late RPC (a
# background task that outlived ``close()``) is refused, never recovered,
# because nothing will ever close the worker a respawn would start.


def _count_respawns(session):
    """Wrap the session's respawn factory; returns the list of spawned procs."""
    real_spawn = session._respawn_factory
    spawned = []

    def counting_spawn():
        procs = real_spawn()
        spawned.append(procs[0])
        return procs

    session._respawn_factory = counting_spawn
    return spawned


def _reap(procs):
    for proc in procs:
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5.0)


def test_call_after_intentional_shutdown_is_refused_without_respawn():
    session = _start_retryable_session(max_retries=2)
    spawned = _count_respawns(session)
    try:
        session.shutdown()

        with pytest.raises(SubprocessTransportError):
            session.call(Request(op=OP_ECHO, args=("late",)))

        assert spawned == [], "a call after shutdown() must not respawn the worker"
        assert session._closed
    finally:
        _reap(spawned)
        session.shutdown()


@pytest.mark.asyncio
async def test_call_async_after_intentional_shutdown_is_refused_without_respawn():
    session = _start_retryable_session(max_retries=2)
    spawned = _count_respawns(session)
    try:
        await asyncio.to_thread(session.shutdown)

        with pytest.raises(SubprocessTransportError):
            await session.call_async(Request(op=OP_ECHO, args=("late",)))

        assert spawned == [], "a call after shutdown() must not respawn the worker"
        assert session._closed
    finally:
        _reap(spawned)
        session.shutdown()


def test_shutdown_during_a_respawn_leaves_no_worker_alive():
    """``shutdown()`` that arrives while a retry is respawning must end with the
    new worker torn down as well, not with the dead worker reaped and the new
    one left running."""
    import threading

    session = _start_retryable_session(max_retries=2)
    real_spawn = session._respawn_factory
    gate = threading.Event()
    spawning = threading.Event()
    spawned = []

    def gated_spawn():
        spawning.set()
        assert gate.wait(timeout=10.0), "test did not release the respawn gate"
        procs = real_spawn()
        spawned.append(procs[0])
        return procs

    session._respawn_factory = gated_spawn
    outcomes = []

    def caller():
        try:
            outcomes.append(session.call(Request(op=OP_ECHO, args=("after",))).result)
        except SubprocessTransportError as exc:
            outcomes.append(exc)

    try:
        session._proc.kill()
        _wait_for_worker_exit(session)

        caller_thread = threading.Thread(target=caller)
        caller_thread.start()
        assert spawning.wait(timeout=10.0), "the retry never reached the respawn factory"

        shutter = threading.Thread(target=session.shutdown)
        shutter.start()
        time.sleep(0.2)  # let shutdown() get as far as it will before the respawn completes
        gate.set()

        caller_thread.join(timeout=30.0)
        shutter.join(timeout=30.0)
        assert not caller_thread.is_alive() and not shutter.is_alive(), "shutdown vs respawn hung"
        assert len(spawned) == 1
        assert not spawned[0].is_alive(), "the respawned worker outlived shutdown()"
        assert not session._proc.is_alive()
        assert session._closed
    finally:
        _reap(spawned)
        session.shutdown()


# --- generation-scoped handle remapping ----------------------------------


class _TestHandleProxy:
    """Minimal proxy wrapping a worker-side handle with optional replay."""

    def __init__(self, session: SubprocessSession, label: str) -> None:
        self.session = session
        self.label = label
        self.handle_id: int | None = None
        self.replay_step: ReplayStep | None = None

    def open(self, *, register_replay: bool = True) -> int:
        resp = self.session.call(Request(op=OP_OPEN_HANDLE, args=(self.label,)))
        assert resp.new_handle_id is not None
        self.handle_id = resp.new_handle_id
        if register_replay:
            self.replay_step = ReplayStep(
                make_request=lambda: Request(op=OP_OPEN_HANDLE, args=(self.label,)),
                apply_new_handle=self._apply_new_handle,
            )
            self.session.add_replay_step(self.replay_step)
        return self.handle_id

    def _apply_new_handle(self, new_id: int) -> int | None:
        if self.handle_id is None:
            return None
        old_id = self.handle_id
        self.handle_id = new_id
        return old_id

    def read(self):
        return self.session.call(Request(op=OP_READ_HANDLE, handle_id=self.handle_id)).result

    async def read_async(self):
        resp = await self.session.call_async(Request(op=OP_READ_HANDLE, handle_id=self.handle_id))
        return resp.result

    def close(self) -> None:
        if self.replay_step is not None:
            self.session.remove_replay_step(self.replay_step)
            self.replay_step = None
        if self.handle_id is not None:
            hid = self.handle_id
            self.handle_id = None
            self.session.call(Request(op=OP_CLOSE_HANDLE, handle_id=hid))


@pytest.mark.asyncio
async def test_single_respawn_fresh_handle_id_collision_does_not_remap():
    """After a respawn remaps old handle id 2 -> 1, a fresh handle allocated
    in the new generation with id 2 must NOT be rewritten to 1."""
    session = _start_retryable_session(max_retries=2)
    try:
        # Gen 0: ephemeral gets id=1, P1 gets id=2, then ephemeral closes.
        ephemeral = _TestHandleProxy(session, "ephemeral")
        assert ephemeral.open(register_replay=False) == 1
        p1 = _TestHandleProxy(session, "P1")
        assert p1.open(register_replay=True) == 2
        ephemeral.close()

        # Kill worker and read P1 -> triggers respawn (Gen 0 -> Gen 1).
        # P1 replays into id=1, so remap is {2: 1}.
        session._proc.kill()
        _wait_for_worker_exit(session)

        assert p1.read() == "P1"
        assert p1.handle_id == 1
        assert session._generation == 1
        assert session._generation_remaps == [{2: 1}]

        # Close P1 (id=1) and open fresh Gen 1 handle P2 -> allocates id=2.
        p1.close()
        p2 = _TestHandleProxy(session, "P2")
        assert p2.open(register_replay=False) == 2

        # Reading P2 via both sync and async paths must target id=2, not id=1.
        assert p2.read() == "P2"
        assert await p2.read_async() == "P2"
    finally:
        session.shutdown()


def test_single_respawn_foreign_handle_collision_two_proxies():
    """When P1 is remapped 2 -> 1 on respawn and remains open while P2 is
    opened in Gen 1 with id=2, reads on P1 and P2 must not cross-route."""
    session = _start_retryable_session(max_retries=2)
    try:
        ephemeral = _TestHandleProxy(session, "ephemeral")
        assert ephemeral.open(register_replay=False) == 1
        ephemeral.close()

        p1 = _TestHandleProxy(session, "P1")
        assert p1.open(register_replay=True) == 2

        session._proc.kill()
        _wait_for_worker_exit(session)

        assert p1.read() == "P1"
        assert p1.handle_id == 1

        # Keep P1 open (id=1) and open P2 in Gen 1 -> gets id=2.
        p2 = _TestHandleProxy(session, "P2")
        assert p2.open(register_replay=False) == 2

        assert p1.read() == "P1"
        assert p2.read() == "P2"
    finally:
        session.shutdown()


def test_two_respawn_cross_generation_handle_collision():
    """Across two respawns (Gen 0 -> Gen 1 -> Gen 2), requests carrying the
    same numeric handle_id=2 from different generations must hop through only
    the remaps that occurred after their own generation."""
    session = _start_retryable_session(max_retries=2)
    try:
        # Gen 0: ephemeral=1 (closed), P1=2 (replay registered).
        ephemeral = _TestHandleProxy(session, "ephemeral")
        assert ephemeral.open(register_replay=False) == 1
        ephemeral.close()

        p1 = _TestHandleProxy(session, "P1")
        assert p1.open(register_replay=True) == 2

        # Respawn 1 (Gen 0 -> Gen 1): P1 remaps 2 -> 1.
        session._proc.kill()
        _wait_for_worker_exit(session)
        assert p1.read() == "P1"
        assert session._generation == 1
        assert session._generation_remaps == [{2: 1}]

        # Gen 1: open P2 -> id=2 (replay registered after P1).
        p2 = _TestHandleProxy(session, "P2")
        assert p2.open(register_replay=True) == 2

        # Respawn 2 (Gen 1 -> Gen 2): P1 replays 1 -> 1, P2 replays 2 -> 2.
        session._proc.kill()
        _wait_for_worker_exit(session)
        assert p1.read() == "P1"
        assert p2.read() == "P2"
        assert session._generation == 2
        assert session._generation_remaps == [{2: 1}, {1: 1, 2: 2}]

        # Gen 0 request (handle_id=2, generation=0) -> hops 2 -> 1 -> 1 ("P1").
        req_gen0 = Request(op=OP_READ_HANDLE, handle_id=2)
        assert session._apply_remap(req_gen0, 0).handle_id == 1
        assert session._issue(req_gen0, None, 0).result == "P1"

        # Gen 1 request (handle_id=2, generation=1) -> hops 2 -> 2 ("P2").
        req_gen1 = Request(op=OP_READ_HANDLE, handle_id=2)
        assert session._apply_remap(req_gen1, 1).handle_id == 2
        assert session._issue(req_gen1, None, 1).result == "P2"

        # Gen 2 request (handle_id=2, generation=2) -> untouched ("P2").
        req_gen2 = Request(op=OP_READ_HANDLE, handle_id=2)
        assert session._apply_remap(req_gen2, 2).handle_id == 2
        assert session._issue(req_gen2, None, 2).result == "P2"

        # Unmapped handle_id=99 and handle_id=None are returned unchanged.
        req_unmapped = Request(op=OP_READ_HANDLE, handle_id=99)
        assert session._apply_remap(req_unmapped, 0) is req_unmapped

        req_none = Request(op=OP_ECHO, args=("ok",), handle_id=None)
        assert session._apply_remap(req_none, 0) is req_none
    finally:
        session.shutdown()
