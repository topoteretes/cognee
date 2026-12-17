"""With COGNEE_MCP_RECALL_FRESH_SESSION, a recall that sends no session_id gets a session of its own."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from src.cognee_client import CogneeClient


@pytest.fixture(autouse=True)
def _no_recall_defaults(monkeypatch):
    for name in (
        "COGNEE_MCP_RECALL_FRESH_SESSION",
        "COGNEE_MCP_RECALL_SEARCH_TYPE",
        "COGNEE_MCP_RECALL_TOP_K",
        "COGNEE_MCP_RECALL_RETRIEVER_CONFIG",
        "COGNEE_MCP_RECALL_RETRIEVER_CONFIG_FILE",
        "COGNEE_MCP_RECALL_SYSTEM_PROMPT",
        "COGNEE_MCP_RECALL_SYSTEM_PROMPT_FILE",
    ):
        monkeypatch.delenv(name, raising=False)


async def _api_payloads(calls: list[dict], datasets_listed: list[dict] | None = None) -> list[dict]:
    """Run recall once per kwargs dict against a mock API; return the JSON bodies sent."""
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=[])

    client = CogneeClient(api_url="http://cognee.local")
    await client.client.aclose()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client.list_datasets = AsyncMock(return_value=datasets_listed or [])
    try:
        for kwargs in calls:
            await client.recall("q", **kwargs)
    finally:
        await client.close()
    return [json.loads(r.content.decode()) for r in requests]


@pytest.mark.asyncio
async def test_off_by_default_no_session_is_sent():
    sent = await _api_payloads([{"datasets": ["d"]}])
    assert "session_id" not in sent[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["true", "1", "yes", "on", "TRUE"])
async def test_each_call_gets_its_own_session(monkeypatch, value):
    monkeypatch.setenv("COGNEE_MCP_RECALL_FRESH_SESSION", value)
    sent = await _api_payloads([{"datasets": ["d"]}, {"datasets": ["d"]}])
    first, second = sent[0]["session_id"], sent[1]["session_id"]
    assert first.startswith("mcp-recall-") and second.startswith("mcp-recall-")
    assert first != second


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["", "false", "0", "no"])
async def test_falsy_values_leave_requests_unchanged(monkeypatch, value):
    monkeypatch.setenv("COGNEE_MCP_RECALL_FRESH_SESSION", value)
    sent = await _api_payloads([{"datasets": ["d"]}])
    assert "session_id" not in sent[0]


@pytest.mark.asyncio
async def test_a_session_the_caller_sends_is_kept(monkeypatch):
    monkeypatch.setenv("COGNEE_MCP_RECALL_FRESH_SESSION", "true")
    sent = await _api_payloads([{"datasets": ["d"], "session_id": "chat-42"}])
    assert sent[0]["session_id"] == "chat-42"


@pytest.mark.asyncio
async def test_unscoped_call_still_falls_back_to_all_datasets(monkeypatch):
    # No dataset and no session from the caller: the existing fallback to every dataset
    # still applies, and the fresh session is added on top.
    monkeypatch.setenv("COGNEE_MCP_RECALL_FRESH_SESSION", "true")
    sent = await _api_payloads([{}], datasets_listed=[{"name": "a"}, {"name": "b"}])
    assert sent[0]["datasets"] == ["a", "b"]
    assert sent[0]["session_id"].startswith("mcp-recall-")


@pytest.mark.asyncio
async def test_direct_client_uses_a_fresh_session_only_when_set(monkeypatch):
    client = CogneeClient()
    client.cognee = SimpleNamespace(recall=AsyncMock(return_value=[]))

    await client.recall("q", datasets=["d"])
    assert "session_id" not in client.cognee.recall.call_args.kwargs

    monkeypatch.setenv("COGNEE_MCP_RECALL_FRESH_SESSION", "true")
    await client.recall("q", datasets=["d"])
    assert client.cognee.recall.call_args.kwargs["session_id"].startswith("mcp-recall-")

    await client.recall("q", datasets=["d"], session_id="chat-42")
    assert client.cognee.recall.call_args.kwargs["session_id"] == "chat-42"
