"""The server shuts down when asyncio closes its listening socket."""

import asyncio
import importlib
import signal
from asyncio.proactor_events import BaseProactorEventLoop
from unittest.mock import MagicMock

import pytest

from cognee.api.startup_checks import shut_down_when_listener_is_lost


@pytest.fixture
def received_signals():
    """Handles SIGTERM the way uvicorn does, and records it."""
    received = []
    previous = signal.signal(signal.SIGTERM, lambda signum, frame: received.append(signum))
    yield received
    signal.signal(signal.SIGTERM, previous)


def report_lost_listener():
    asyncio.get_running_loop().call_exception_handler({"message": "Accept failed on a socket"})


@pytest.mark.asyncio
async def test_failed_accept_shuts_the_server_down(received_signals):
    """Runs asyncio's own Windows accept code, so a reworded message fails here."""
    shut_down_when_listener_is_lost()
    listener = MagicMock()
    listener.fileno.return_value = 5
    windows_loop = MagicMock()
    windows_loop.call_soon = lambda callback: callback()
    windows_loop.is_closed.return_value = False
    windows_loop._proactor.accept.side_effect = OSError(64, "network name no longer available")
    windows_loop.call_exception_handler = asyncio.get_running_loop().call_exception_handler

    BaseProactorEventLoop._start_serving(windows_loop, MagicMock(), listener)

    listener.close.assert_called_once()
    assert received_signals == [signal.SIGTERM]


@pytest.mark.asyncio
async def test_other_loop_errors_leave_the_server_running(received_signals):
    shut_down_when_listener_is_lost()

    asyncio.get_running_loop().call_exception_handler(
        {"message": "Task exception was never retrieved"}
    )

    assert received_signals == []


@pytest.mark.asyncio
async def test_a_host_that_does_not_handle_sigterm_is_left_running(received_signals, monkeypatch):
    """uvicorn outside the main thread handles no signals: SIGTERM would end the host."""
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    raised = []
    monkeypatch.setattr(signal, "raise_signal", raised.append)
    shut_down_when_listener_is_lost()

    report_lost_listener()

    assert raised == []


@pytest.mark.asyncio
async def test_the_server_startup_turns_it_on(received_signals, monkeypatch):
    client_module = importlib.import_module("cognee.api.client")

    async def _noop(*args, **kwargs):
        return None

    for module_name, attr in (
        ("cognee.run_migrations", "run_migrations"),
        ("cognee.modules.users.methods", "get_default_user"),
        ("cognee.modules.cognify.recovery", "recover_stale_pipeline_runs_on_startup"),
        ("cognee.shared.utils", "flush_telemetry"),
    ):
        monkeypatch.setattr(importlib.import_module(module_name), attr, _noop)

    async with client_module.lifespan(client_module.app):
        report_lost_listener()

    assert received_signals == [signal.SIGTERM]
