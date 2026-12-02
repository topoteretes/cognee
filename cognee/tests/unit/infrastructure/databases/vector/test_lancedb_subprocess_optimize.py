"""The subprocess boundary carries the retention window of ``optimize()`` (FR-0026)."""

from datetime import timedelta

import pytest

from cognee.infrastructure.databases.vector.lancedb.subprocess.proxy import RemoteLanceDBTable
from cognee_db_workers.harness import Request
from cognee_db_workers.lancedb_protocol import OP_TABLE_OPTIMIZE
from cognee_db_workers.lancedb_worker import _op_table_optimize


class RecordingSession:
    def __init__(self):
        self.requests: list[Request] = []

    def register_replay(self, *args, **kwargs):  # pragma: no cover - not used by optimize
        return None

    async def call_async(self, request: Request):
        self.requests.append(request)

    def __getattr__(self, name):
        # The proxy registers a replay step and release hooks on construction; accept them.
        return lambda *args, **kwargs: None


class FakeTable:
    def __init__(self):
        self.calls: list[dict] = []

    async def optimize(self, **kwargs):
        self.calls.append(kwargs)


class FakeRegistry:
    def __init__(self, table):
        self._table = table

    def get(self, handle_id):
        return self._table


def _remote_table(session):
    table = RemoteLanceDBTable.__new__(RemoteLanceDBTable)
    table._session = session
    table._handle_id = 7
    table.name = "t"
    return table


@pytest.mark.asyncio
async def test_proxy_sends_no_args_for_plain_compaction():
    session = RecordingSession()
    await _remote_table(session).optimize()
    (request,) = session.requests
    assert request.op == OP_TABLE_OPTIMIZE
    assert request.args == ()


@pytest.mark.asyncio
async def test_proxy_sends_the_window_in_seconds():
    session = RecordingSession()
    await _remote_table(session).optimize(cleanup_older_than=timedelta(hours=1))
    (request,) = session.requests
    assert request.args == (3600.0,)


@pytest.mark.asyncio
async def test_worker_applies_the_window():
    table = FakeTable()
    await _op_table_optimize(
        FakeRegistry(table), Request(op=OP_TABLE_OPTIMIZE, handle_id=7, args=(3600.0,))
    )
    assert table.calls == [{"cleanup_older_than": timedelta(seconds=3600)}]


@pytest.mark.asyncio
async def test_worker_without_args_keeps_lancedb_default_retention():
    table = FakeTable()
    await _op_table_optimize(FakeRegistry(table), Request(op=OP_TABLE_OPTIMIZE, handle_id=7))
    assert table.calls == [{}]
