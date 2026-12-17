"""Shared datasets must keep their UUID across the MCP, API and SDK boundaries."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID

import httpx
import pytest
import pytest_asyncio
from src import server
from src.cognee_client import CogneeClient

SHARED = UUID("aaaaaaaa-1111-4111-8111-111111111111")
OWNED = UUID("bbbbbbbb-2222-4222-8222-222222222222")

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def requests(monkeypatch):
    """Run the MCP tool and real API client, recording the outgoing HTTP requests."""
    seen = []

    def handle(request):
        seen.append(request)
        if request.url.path == "/api/v1/recall":
            if json.loads(request.content)["query"] == "no hits":
                return httpx.Response(200, json=[])
            return httpx.Response(200, json=[{"text": "a shared note"}])
        if request.url.path == "/api/v1/datasets/status/progress":
            return httpx.Response(200, json={})
        if request.url.path == "/api/v1/datasets/":
            return httpx.Response(
                200,
                json=[{"name": "notes", "id": str(dataset_id)} for dataset_id in (OWNED, SHARED)],
            )
        return httpx.Response(200, json={"status": "completed"})

    client = CogneeClient(api_url="http://cognee.test")
    await client.client.aclose()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(server, "cognee_client", client)
    try:
        yield seen
    finally:
        await client.close()


async def test_explicit_uuids_skip_name_resolution(requests):
    await server.recall(query="q", datasets="notes", dataset_ids=f"{SHARED}, {OWNED}")
    await server.code_search(operation="query_facts", dataset_ids=str(SHARED))
    await server.cognee_client.search("q", "CHUNKS", datasets=["notes"], dataset_ids=[SHARED])

    assert [r.url.path for r in requests] == ["/api/v1/recall", "/api/v1/recall", "/api/v1/search"]
    recall, code, search = [json.loads(r.content) for r in requests]
    assert recall["dataset_ids"] == [str(SHARED), str(OWNED)]
    assert code["dataset_ids"] == search["dataset_ids"] == [str(SHARED)]
    assert all("datasets" not in body for body in (recall, code, search))


async def test_empty_recall_diagnostics_only_probe_the_selected_uuid(requests):
    await server.recall(query="no hits", dataset_ids=str(SHARED))
    assert requests[-1].url.path == "/api/v1/datasets/status/progress"
    assert requests[-1].url.params.get_list("dataset") == [str(SHARED)]


async def test_permanent_and_session_writes_use_their_api_id_fields(requests):
    await server.remember(data="note", dataset_name="notes", dataset_id=str(SHARED))
    await server.remember(data="turn", session_id="s", dataset_id=str(SHARED))
    permanent, session = requests
    assert permanent.url.path == "/api/v1/remember"
    assert b'name="datasetId"' in permanent.content
    assert str(SHARED).encode() in permanent.content
    assert b'name="datasetName"' not in permanent.content
    assert session.url.path == "/api/v1/remember/entry"
    body = json.loads(session.content)
    assert body["dataset_id"] == str(SHARED)
    assert "dataset_name" not in body
    assert body["session_id"] == "s"


async def test_name_only_and_agent_default_writes_are_unchanged(requests, monkeypatch):
    monkeypatch.setattr(server, "_agent_scoped_default_dataset", lambda: "cursor_memory")
    await server.remember(data="first", dataset_name="notes")
    await server.remember(data="second")
    for request, name in zip(requests, (b"notes", b"cursor_memory"), strict=True):
        assert b'name="datasetName"' in request.content
        assert name in request.content
        assert b'name="datasetId"' not in request.content


@pytest.mark.parametrize("bad", ["", " ", "invalid", f"{SHARED},", f"{SHARED},bad"])
async def test_invalid_ids_never_fall_back_to_a_name_or_wider_read(requests, bad):
    read = await server.recall(query="q", datasets="notes", dataset_ids=bad)
    write = await server.remember(data="note", dataset_name="notes", dataset_id=bad)
    turn = await server.remember_turn(session_id="s", question="q", answer="a", dataset_id=bad)
    status = await server.cognify_status(dataset_id=bad)
    for result in (read, write, turn, status):
        assert result[0].text.startswith("Error: invalid UUID")
    assert requests == []


@pytest.mark.parametrize("method", ["recall", "search"])
async def test_empty_id_list_is_not_an_unscoped_read(requests, method):
    kwargs = {"query_type": "CHUNKS"} if method == "search" else {}
    with pytest.raises(ValueError, match="dataset_ids"):
        await getattr(server.cognee_client, method)("q", dataset_ids=[], **kwargs)
    assert requests == []


async def test_direct_mode_passes_native_uuids_to_sdk(monkeypatch):
    client = CogneeClient()
    sdk = SimpleNamespace(
        remember=AsyncMock(return_value={}),
        recall=AsyncMock(return_value=[]),
        search=AsyncMock(return_value=[]),
        forget=AsyncMock(return_value={"status": "success"}),
    )
    client.cognee = sdk
    monkeypatch.setattr(server, "cognee_client", client)

    await client.recall("hello", datasets=["notes"], dataset_ids=[SHARED])
    await client.search("hello", "CHUNKS", datasets=["notes"], dataset_ids=[SHARED])
    for call in (sdk.recall, sdk.search):
        assert call.await_args.kwargs["dataset_ids"] == [SHARED]
        assert "datasets" not in call.await_args.kwargs

    result = await client.remember(data="note", dataset_id=SHARED)
    assert sdk.remember.await_args.kwargs["dataset_id"] == SHARED
    assert "dataset_name" not in sdk.remember.await_args.kwargs
    assert result["dataset_id"] == str(SHARED)
    await server.forget(dataset_id=str(SHARED))
    assert sdk.forget.await_args.kwargs["dataset_id"] == SHARED


async def test_queued_write_and_error_follow_only_the_shared_uuid(monkeypatch):
    client = SimpleNamespace(
        remember=AsyncMock(side_effect=ValueError("write refused")),
        recall=AsyncMock(return_value=[]),
        get_recall_state=AsyncMock(),
        list_datasets=AsyncMock(
            return_value=[{"name": "notes", "id": str(i)} for i in (OWNED, SHARED)]
        ),
        get_pipeline_status=AsyncMock(return_value={}),
    )
    monkeypatch.setattr(server, "cognee_client", client)
    monkeypatch.setattr(server, "_task_errors", {})
    await server.remember(data="note", dataset_id=str(SHARED).upper(), background=True)
    tasks = list(server._background_task_datasets)
    try:
        result = await server.recall("q", dataset_ids=str(SHARED))
        assert result[0].text.startswith("still indexing")
        client.get_recall_state.assert_not_awaited()
    finally:
        await asyncio.gather(*tasks)
    assert client.remember.await_args.kwargs["dataset_id"] == SHARED
    assert "write refused" in (await server.cognify_status(dataset_id=str(SHARED)))[0].text
    assert "write refused" not in (await server.cognify_status(dataset_id=str(OWNED)))[0].text
