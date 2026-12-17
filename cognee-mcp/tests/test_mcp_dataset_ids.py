"""Shared datasets must keep their UUID across the MCP, API and SDK boundaries."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID

import httpx
import pytest
import pytest_asyncio
from fastmcp import Client
from fastmcp.exceptions import ToolError
from src import server
from src.cognee_client import CogneeClient

SHARED = UUID("aaaaaaaa-1111-4111-8111-111111111111")
OWNED = UUID("bbbbbbbb-2222-4222-8222-222222222222")
CREATED = UUID("cccccccc-3333-4333-8333-333333333333")

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def requests(monkeypatch):
    """Run the MCP tool and real API client, recording the outgoing HTTP requests."""
    seen = []
    visible = [
        {"name": "notes", "id": str(OWNED), "ownerId": "caller"},
        {"name": "notes", "id": str(SHARED), "ownerId": "other"},
    ]

    def handle(request):
        seen.append(request)
        if request.url.path == "/api/v1/recall":
            if json.loads(request.content)["query"] == "no hits":
                return httpx.Response(200, json=[])
            return httpx.Response(200, json=[{"text": "a shared note"}])
        if request.url.path == "/api/v1/datasets/status/progress":
            return httpx.Response(200, json={})
        if request.url.path == "/api/v1/datasets" and request.method == "POST":
            created = {"name": "release_notes", "id": str(CREATED)}
            visible.append(created)
            return httpx.Response(200, json=created)
        if request.url.path == "/api/v1/datasets/":
            return httpx.Response(200, json=visible)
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
    await server.recall(query="q", dataset_ids=f"{SHARED}, {OWNED}")
    await server.code_search(operation="query_facts", dataset_ids=str(SHARED))
    await server.cognee_client.search("q", "CHUNKS", dataset_ids=[SHARED])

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
    await server.remember(data="note", dataset_id=str(SHARED))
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


@pytest.mark.parametrize(
    "tool, field, arguments",
    [
        ("recall", "datasets", {"query": "release"}),
        ("code_search", "datasets", {"operation": "explore"}),
        ("remember", "dataset_name", {"data": "release"}),
        ("remember_turn", "dataset_name", {"session_id": "s", "question": "q", "answer": "a"}),
        ("improve", "dataset_name", {}),
        ("cognify_status", "dataset_name", {}),
        ("forget", "dataset", {}),
    ],
)
async def test_name_arguments_rejected_before_any_request(requests, tool, field, arguments):
    """A stale client must never get an unfiltered read, default write or deletion."""
    original = list(server.mcp._transforms)
    try:
        server.apply_tool_mode("all")
        async with Client(server.mcp) as client:
            schemas = {t.name: t.inputSchema["properties"] for t in await client.list_tools()}
            assert field not in schemas[tool]
            param = "dataset_ids" if field == "datasets" else "dataset_id"
            assert "list_datasets" in schemas[tool][param]["description"]
            with pytest.raises(ToolError, match=field):
                await client.call_tool(tool, {field: "notes", **arguments})

        server.apply_tool_mode("minimal")
        async with Client(server.mcp) as client:
            with pytest.raises(ToolError, match=field):
                await client.call_tool(
                    "call_tool", {"name": tool, "arguments": {field: "notes", **arguments}}
                )
        assert not requests
    finally:
        server.mcp._transforms = original


async def test_no_selector_uses_agent_memory(requests, monkeypatch):
    monkeypatch.setattr(server, "_agent_scoped_default_dataset", lambda: "cursor_memory")
    await server.remember(data="personal note")
    assert b"cursor_memory" in requests[0].content


async def test_listing_keeps_readable_ids_if_identity_lookup_times_out(requests, monkeypatch):
    caller = AsyncMock(side_effect=[httpx.ReadTimeout("timeout"), "caller"])
    monkeypatch.setattr(server.cognee_client, "caller_user_id", caller)
    listed = await server.list_datasets()
    for dataset_id in (SHARED, OWNED):
        assert f"(id {dataset_id}), ownership unknown" in listed[0].text
    recovered = await server.list_datasets()
    assert f"(id {SHARED}), shared with you" in recovered[0].text
    assert f"(id {OWNED}), owned by you" in recovered[0].text


async def test_listing_fails_cleanly_if_identity_lookup_breaks(requests, monkeypatch):
    caller = AsyncMock(side_effect=RuntimeError("database unavailable"))
    monkeypatch.setattr(server.cognee_client, "caller_user_id", caller)
    listed = await server.list_datasets()
    assert listed[0].text.startswith("Error: List datasets failed")


async def test_no_identity_lookup_without_dataset_owners(monkeypatch):
    client = SimpleNamespace(
        list_datasets=AsyncMock(return_value=[{"name": "notes", "id": str(SHARED)}]),
        caller_user_id=AsyncMock(),
    )
    monkeypatch.setattr(server, "cognee_client", client)
    result = await server.list_datasets()
    assert f"(id {SHARED}), ownership unknown" in result[0].text
    client.caller_user_id.assert_not_awaited()


async def test_create_dataset_rejects_any_visible_name(requests):
    result = await server.create_dataset(name="notes")
    assert "list_datasets" in result[0].text
    assert all(str(uid) in result[0].text for uid in (SHARED, OWNED))
    assert all(r.method == "GET" for r in requests)


async def test_create_dataset_never_shadows_even_one_shared_dataset(monkeypatch):
    client = SimpleNamespace(
        list_datasets=AsyncMock(
            return_value=[{"name": "runbooks", "id": str(SHARED), "ownerId": "other"}]
        ),
        create_dataset=AsyncMock(),
    )
    monkeypatch.setattr(server, "cognee_client", client)
    reply = await server.create_dataset(name="runbooks")
    assert str(SHARED) in reply[0].text and "No dataset created" in reply[0].text
    client.create_dataset.assert_not_awaited()


async def test_create_dataset_stops_if_the_listing_fails(monkeypatch):
    client = SimpleNamespace(
        list_datasets=AsyncMock(side_effect=RuntimeError("listing unavailable")),
        create_dataset=AsyncMock(),
    )
    monkeypatch.setattr(server, "cognee_client", client)
    reply = await server.create_dataset(name="runbooks")
    assert "listing unavailable" in reply[0].text
    client.create_dataset.assert_not_awaited()


async def test_creation_does_not_advertise_a_uuid_outside_the_current_tenant(requests, monkeypatch):
    monkeypatch.setattr(server.cognee_client, "list_datasets", AsyncMock(return_value=[]))
    result = await server.create_dataset(name="release_notes")
    assert "not visible in the current tenant" in result[0].text
    assert str(CREATED) not in result[0].text
    assert [r.url.path for r in requests] == ["/api/v1/datasets"]


async def test_create_dataset_then_write_by_id(requests):
    async with Client(server.mcp) as mcp:
        created = await mcp.call_tool("create_dataset", {"name": "release_notes"})
        dataset_id = created.content[0].meta["cognee/dataset"]["dataset_id"]
        assert dataset_id == str(CREATED)
        assert dataset_id in created.content[0].text
        await mcp.call_tool("remember", {"data": "note", "dataset_id": dataset_id})
    create, write = [r for r in requests if r.method == "POST"]
    assert create.url.path == "/api/v1/datasets"
    assert json.loads(create.content) == {"name": "release_notes"}
    assert str(CREATED).encode() in write.content and b"datasetName" not in write.content


@pytest.mark.parametrize("bad", ["", " ", "invalid", f"{SHARED},", f"{SHARED},bad"])
async def test_invalid_ids_never_fall_back_to_a_name_or_wider_read(requests, bad):
    read = await server.recall(query="q", dataset_ids=bad)
    write = await server.remember(data="note", dataset_id=bad)
    turn = await server.remember_turn(session_id="s", question="q", answer="a", dataset_id=bad)
    status = await server.cognify_status(dataset_id=bad)
    improved = await server.improve(dataset_id=bad)
    forgotten = await server.forget(dataset_id=bad)
    for result in (read, write, turn, status, improved, forgotten):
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

    await client.recall("hello", dataset_ids=[SHARED])
    await client.search("hello", "CHUNKS", dataset_ids=[SHARED])
    for call in (sdk.recall, sdk.search):
        assert call.await_args.kwargs["dataset_ids"] == [SHARED]
        assert "datasets" not in call.await_args.kwargs

    with pytest.raises(ValueError, match="not both"):
        await client.remember(data="note", dataset_name="notes", dataset_id=SHARED)
    result = await client.remember(data="note", dataset_id=SHARED)
    assert sdk.remember.await_args.kwargs["dataset_id"] == SHARED
    assert "dataset_name" not in sdk.remember.await_args.kwargs
    assert result["dataset_id"] == str(SHARED)
    await server.forget(dataset_id=str(SHARED))
    assert sdk.forget.await_args.kwargs["dataset_id"] == SHARED


async def test_positional_client_arguments_never_reach_the_sdk():
    """forget("engineering") once named a dataset; it must not become everything=True."""
    client = CogneeClient()
    client.cognee = sdk = SimpleNamespace(
        forget=AsyncMock(), recall=AsyncMock(), search=AsyncMock()
    )
    with pytest.raises(TypeError):
        await client.forget("engineering")
    with pytest.raises(TypeError):
        await client.recall("q", None, ["notes"])
    with pytest.raises(TypeError):
        await client.search("q", "CHUNKS", ["notes"])
    for call in (sdk.forget, sdk.recall, sdk.search):
        call.assert_not_awaited()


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


@pytest.mark.parametrize(
    "arguments",
    [
        {"dataset_id": str(OWNED), "data_id": ""},
        {"dataset_id": str(OWNED), "everything": True},
        {"dataset_id": "", "clean_history": True},
    ],
)
async def test_ambiguous_forget_never_expands_the_deletion(requests, arguments):
    result = await server.forget(**arguments)
    assert result[0].text.startswith("Error:")
    assert not requests


@pytest.mark.parametrize("bad", ["", " ", "with space", "with.dot"])
async def test_invalid_new_name_cannot_create_a_dataset(requests, bad):
    result = await server.create_dataset(name=bad)
    assert result[0].text.startswith("Error:")
    assert not requests


async def test_misplaced_selectors_never_widen_the_search(requests):
    code = await server.code_search(operation="explore", arguments={"datasets": "notes"})
    recall = await server.recall("q", retriever_specific_config={"dataset_id": str(OWNED)})
    assert all("top-level" in result[0].text for result in (code, recall))
    assert not requests
