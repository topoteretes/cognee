"""Recall can return the retrieved context instead of the answer."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from src import server
from src.cognee_client import CogneeClient


@pytest.mark.asyncio
async def test_recall_tool_forwards_only_context(monkeypatch):
    fake = SimpleNamespace(
        recall=AsyncMock(return_value=[{"source": "graph", "text": "a retrieved passage"}]),
        get_recall_state=AsyncMock(),
    )
    monkeypatch.setattr(server, "cognee_client", fake)

    result = await server.recall("q", search_type="GRAPH_COMPLETION", only_context=True)
    assert fake.recall.call_args.kwargs["only_context"] is True
    assert "a retrieved passage" in result[0].text

    await server.recall("q", search_type="GRAPH_COMPLETION")
    assert fake.recall.call_args.kwargs["only_context"] is False


@pytest.mark.asyncio
async def test_direct_client_passes_only_context_only_when_set():
    client = CogneeClient()
    client.cognee = SimpleNamespace(recall=AsyncMock(return_value=[]))

    await client.recall("q", datasets=["d"], system_prompt="s", only_context=True)
    assert client.cognee.recall.call_args.kwargs["only_context"] is True

    await client.recall("q", datasets=["d"], system_prompt="s")
    assert "only_context" not in client.cognee.recall.call_args.kwargs


@pytest.mark.asyncio
async def test_api_client_sends_only_context_only_when_set():
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=[])

    client = CogneeClient(api_url="http://cognee.local")
    await client.client.aclose()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        await client.recall("q", datasets=["d"], system_prompt="s", only_context=True)
        await client.recall("q", datasets=["d"], system_prompt="s")
    finally:
        await client.close()

    # Fork (FR-0005): recall first lists visible datasets to map names to ids
    # (_dataset_scope), so the recall payloads are the POST requests, not requests[0:2].
    posts = [r for r in requests if r.url.path.endswith("/recall")]
    assert json.loads(posts[0].content.decode())["only_context"] is True
    assert "only_context" not in json.loads(posts[1].content.decode())
