"""MCP reads preserve an omitted scope and never invent a dataset name."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from src.cognee_client import CogneeClient


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["search", "recall"])
async def test_api_unscoped_read_sends_no_filter_and_lists_no_datasets(method):
    requests = []

    async def handler(request):
        requests.append(request)
        return httpx.Response(200, json=[])

    client = CogneeClient(api_url="http://cognee.local")
    await client.client.aclose()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client.list_datasets = AsyncMock(side_effect=AssertionError("scope must resolve server-side"))
    try:
        kwargs = {"query_type": "GRAPH_COMPLETION"} if method == "search" else {}
        await getattr(client, method)("q", **kwargs)
    finally:
        await client.close()
    assert len(requests) == 1
    body = json.loads(requests[0].content)
    assert "datasets" not in body and "dataset_ids" not in body
    client.list_datasets.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["search", "recall"])
async def test_direct_unscoped_read_does_not_invent_main_dataset(method):
    client = CogneeClient()
    operation = AsyncMock(return_value=[])
    client.cognee = SimpleNamespace(**{method: operation})
    kwargs = {"query_type": "GRAPH_COMPLETION"} if method == "search" else {}
    await getattr(client, method)("q", **kwargs)
    assert "datasets" not in operation.call_args.kwargs
    assert "dataset_ids" not in operation.call_args.kwargs
