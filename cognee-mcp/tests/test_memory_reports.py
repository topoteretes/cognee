"""The memory_stats and memory_gaps tools: what they ask the API for, and what they answer."""

import json
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import httpx
import pytest
from src import server
from src.cognee_client import CogneeClient


@pytest.fixture
def api_requests(monkeypatch):
    """An API-mode client whose requests are answered here and recorded."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        report = request.url.path.rsplit("/", 1)[-1]
        body = (
            {"stats": [{"operation": "recall", "calls": 3}]}
            if report == "stats"
            else {"hit_rate": 0.5}
        )
        return httpx.Response(200, json={"since": "s", "until": "u", **body})

    client = CogneeClient(api_url="http://api.test", api_token="token")
    monkeypatch.setattr(client, "client", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(server, "cognee_client", client)
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool, route, expected",
    [
        (server.memory_stats, "stats", {"stats": [{"operation": "recall", "calls": 3}]}),
        (server.memory_gaps, "gaps", {"hit_rate": 0.5}),
    ],
)
async def test_a_report_reads_its_route_over_the_last_days(api_requests, tool, route, expected):
    dataset_id = uuid4()
    before = datetime.now(timezone.utc)

    reply = await tool(days=3, dataset_id=str(dataset_id))

    (request,) = api_requests
    assert request.url.path == f"/api/v1/activity/{route}"
    params = request.url.params
    assert params["dataset_id"] == str(dataset_id)
    since, until = (datetime.fromisoformat(params[name]) for name in ("since", "until"))
    assert until - since == timedelta(days=3)
    assert before <= until <= datetime.now(timezone.utc)
    assert json.loads(reply[0].text) == {"since": "s", "until": "u", **expected}


@pytest.mark.asyncio
async def test_a_malformed_dataset_id_fails_the_call_before_any_request(api_requests):
    reply = await server.memory_gaps(dataset_id="not-a-uuid")

    assert api_requests == []
    assert "dataset" in reply[0].text.lower()


@pytest.mark.asyncio
async def test_an_api_failure_is_an_error_reply(api_requests, monkeypatch):
    def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"detail": "no read permission"})

    monkeypatch.setattr(
        server.cognee_client, "client", httpx.AsyncClient(transport=httpx.MockTransport(refuse))
    )

    reply = await server.memory_stats(dataset_id=str(uuid4()))

    assert reply[0].text.startswith("Error: Memory stats failed")
