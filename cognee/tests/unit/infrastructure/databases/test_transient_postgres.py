import asyncio
import errno
import socket
from unittest.mock import AsyncMock

import pytest

from cognee.infrastructure.databases.exceptions import EmbeddingException
from cognee.infrastructure.databases.postgres import transient
from cognee.modules.graph.cognee_graph.CogneeGraph import CogneeGraph
from cognee.modules.retrieval.utils.brute_force_triplet_search import get_memory_fragment


class ConnectionLost(Exception):
    sqlstate = "08003"


@pytest.mark.asyncio
async def test_transient_budget_preserves_terminal_error(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(transient.asyncio, "sleep", sleep)
    error = ConnectionLost("connection closed")
    operation = AsyncMock(side_effect=error)
    with pytest.raises(ConnectionLost) as raised:
        await transient.retry_postgres(operation)
    assert raised.value is error
    assert operation.await_count == 3
    assert sleep.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ValueError("invalid query"), asyncio.CancelledError()])
async def test_terminal_errors_and_cancellation_are_not_retried(error):
    operation = AsyncMock(side_effect=error)
    with pytest.raises(type(error)):
        await transient.retry_postgres(operation)
    assert operation.await_count == 1


def test_wrapped_driver_errors_and_cause_cycles():
    outer = RuntimeError("query failed")
    outer.__cause__ = OSError(errno.ECONNRESET, "reset")
    assert not transient.is_transient_postgres_error(outer)
    from sqlalchemy.exc import DBAPIError

    assert transient.is_transient_postgres_error(DBAPIError(None, None, outer))
    outer.__cause__ = outer
    assert not transient.is_transient_postgres_error(outer)


@pytest.mark.asyncio
async def test_exhausted_connection_budget_is_not_multiplied():
    cause = ConnectionLost("closed after three connect attempts")
    cause._cognee_connect_retries_exhausted = True
    outer = RuntimeError("driver wrapper")
    outer.__cause__ = cause
    operation = AsyncMock(side_effect=outer)
    with pytest.raises(RuntimeError):
        await transient.retry_postgres(operation)
    operation.assert_awaited_once()
    assert transient.connection_retry_exhausted(outer)


@pytest.mark.asyncio
async def test_exhausted_connection_timeout_remains_a_failure(monkeypatch):
    cause = TimeoutError()
    cause._cognee_connect_retries_exhausted = True
    project = AsyncMock(side_effect=cause)
    monkeypatch.setattr(CogneeGraph, "project_graph_from_db", project)
    with pytest.raises(TimeoutError):
        await get_memory_fragment(graph_engine=AsyncMock())
    project.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("neighborhood", [False, True])
async def test_unavailable_graph_is_not_reported_as_empty(monkeypatch, neighborhood):
    monkeypatch.setattr(transient.asyncio, "sleep", AsyncMock())
    project = AsyncMock(side_effect=ConnectionLost("connection closed"))
    method = "project_neighborhood_from_db" if neighborhood else "project_graph_from_db"
    monkeypatch.setattr(CogneeGraph, method, project)
    with pytest.raises(ConnectionLost):
        await get_memory_fragment(
            graph_engine=AsyncMock(),
            neighborhood_depth=1 if neighborhood else None,
            relevant_ids_to_filter=["seed"] if neighborhood else None,
        )
    assert project.await_count == 3


class DriverError(Exception):
    def __init__(self, message="", sqlstate=None):
        super().__init__(message)
        self.sqlstate = sqlstate


def _through_driver(error):
    from sqlalchemy.exc import DBAPIError

    return DBAPIError(None, None, error)


@pytest.mark.parametrize(
    ("error", "transient_error"),
    [
        (DriverError(sqlstate="08006"), True),
        (DriverError(sqlstate="57P03"), True),
        (DriverError("authentication timed out", sqlstate="08P01"), True),
        (DriverError("protocol violation", sqlstate="08P01"), False),
        (DriverError("authentication timed out", sqlstate="28000"), False),
        (DriverError(sqlstate="23505"), False),
        (_through_driver(socket.gaierror(socket.EAI_AGAIN, "try again")), True),
        (_through_driver(socket.gaierror(socket.EAI_NONAME, "unknown host")), False),
        (_through_driver(OSError(errno.ECONNREFUSED, "refused")), True),
        (_through_driver(OSError(errno.ENOENT, "missing")), False),
        (socket.gaierror(socket.EAI_AGAIN, "try again"), False),
        (ValueError("invalid query"), False),
    ],
)
def test_only_connection_failures_are_transient(error, transient_error):
    assert transient.is_transient_postgres_error(error) is transient_error


@pytest.mark.asyncio
async def test_a_failed_embedding_is_never_replayed():
    # Replaying would send, and bill, the same embedding request again.
    error = EmbeddingException("provider failed")
    error.__cause__ = DriverError(sqlstate="08006")
    assert transient.is_transient_postgres_error(error) is False
    operation = AsyncMock(side_effect=error)
    with pytest.raises(EmbeddingException):
        await transient.retry_postgres(operation)
    operation.assert_awaited_once()
