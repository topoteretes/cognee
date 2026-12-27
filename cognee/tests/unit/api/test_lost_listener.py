"""The server shuts down when asyncio closes its listening socket."""

import asyncio
import signal
from asyncio.proactor_events import BaseProactorEventLoop
from unittest.mock import MagicMock

import pytest

from cognee.api.startup_checks import shut_down_when_listener_is_lost


@pytest.fixture
def raised_signals(monkeypatch):
    raised = []
    monkeypatch.setattr(signal, "raise_signal", raised.append)
    return raised


@pytest.mark.asyncio
async def test_failed_accept_shuts_the_server_down(raised_signals):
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
    assert raised_signals == [signal.SIGTERM]


@pytest.mark.asyncio
async def test_other_loop_errors_leave_the_server_running(raised_signals):
    shut_down_when_listener_is_lost()

    asyncio.get_running_loop().call_exception_handler(
        {"message": "Task exception was never retrieved"}
    )

    assert raised_signals == []
