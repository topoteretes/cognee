"""cognify_status without an API URL: local mode and Cloud mode (serve URL).

Cloud mode starts the server with ``COGNEE_SERVICE_URL`` and no API URL, so the
client runs in direct mode while no local database exists. The tool used to
derive the dataset id from the local tables and failed there with
DatabaseNotCreatedError. It now asks ``cognee.datasets`` for both the id and the
status, which the SDK routes to the remote instance under ``serve()``.
"""

import asyncio
import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from src import server
from src.cognee_client import CogneeClient

from cognee.modules.pipelines.models.PipelineRun import PipelineRunStatus


@pytest.fixture
def direct_client(monkeypatch):
    """A direct-mode client whose SDK dataset calls are fakes.

    Any read of the local user table fails the test: in Cloud mode there is no
    local database, so the tool must not depend on one.
    """
    users = importlib.import_module("cognee.modules.users.methods")
    monkeypatch.setattr(
        users, "get_default_user", AsyncMock(side_effect=AssertionError("local database read"))
    )
    client = CogneeClient()
    dataset_id = uuid4()
    sdk_datasets = SimpleNamespace(
        list_datasets=AsyncMock(
            return_value=[SimpleNamespace(id=dataset_id, name="project", created_at=None)]
        ),
        # The SDK returns enum members; the tool prints their string values, as
        # in API mode.
        get_status=AsyncMock(
            return_value={str(dataset_id): PipelineRunStatus.DATASET_PROCESSING_COMPLETED}
        ),
    )
    monkeypatch.setattr(client, "cognee", SimpleNamespace(datasets=sdk_datasets))
    monkeypatch.setattr(server, "cognee_client", client)
    return SimpleNamespace(dataset_id=dataset_id, sdk=sdk_datasets)


@pytest.mark.asyncio
async def test_status_checks_the_uuid_and_reads_status_through_the_sdk(direct_client):
    result = await server.cognify_status(dataset_id=str(direct_client.dataset_id))

    assert result[0].text == str({str(direct_client.dataset_id): "DATASET_PROCESSING_COMPLETED"})
    # list_datasets() hands the id over as a string; the SDK gets it as a UUID.
    direct_client.sdk.get_status.assert_awaited_once_with(
        [direct_client.dataset_id], ["cognify_pipeline"]
    )


@pytest.mark.asyncio
async def test_default_status_selects_the_owned_dataset_among_same_named_shares(
    direct_client, monkeypatch
):
    monkeypatch.setattr(server, "_agent_scoped_default_dataset", lambda: "project")
    caller = AsyncMock(return_value="caller")
    monkeypatch.setattr(server.cognee_client, "caller_user_id", caller)
    sdk = direct_client.sdk
    shared_id = uuid4()
    sdk.list_datasets.return_value[0].owner_id = "caller"
    sdk.list_datasets.return_value.insert(
        0, SimpleNamespace(id=shared_id, name="project", owner_id="other", created_at=None)
    )

    await server.cognify_status()
    sdk.get_status.assert_awaited_once_with([direct_client.dataset_id], ["cognify_pipeline"])
    await server.cognify_status(dataset_id=str(shared_id))
    sdk.get_status.assert_awaited_with([shared_id], ["cognify_pipeline"])
    caller.assert_awaited_once()


@pytest.mark.asyncio
async def test_duplicate_names_require_a_readable_id(direct_client, monkeypatch):
    monkeypatch.setattr(server, "_agent_scoped_default_dataset", lambda: "project")
    sdk = direct_client.sdk
    sdk.list_datasets.return_value.insert(
        0, SimpleNamespace(id=uuid4(), name="project", created_at=None)
    )
    result = await server.cognify_status()
    assert "dataset_id" in result[0].text
    invisible = await server.cognify_status(dataset_id=str(uuid4()))
    assert "not found" in invisible[0].text
    sdk.get_status.assert_not_awaited()

    await server.cognify_status(dataset_id=str(direct_client.dataset_id))
    sdk.get_status.assert_awaited_once_with([direct_client.dataset_id], ["cognify_pipeline"])


@pytest.mark.asyncio
async def test_status_reports_each_requested_pipeline(direct_client):
    result = await server.cognify_status(
        dataset_id=str(direct_client.dataset_id), pipelines=["add_pipeline", "cognify_pipeline"]
    )

    dataset_key = str(direct_client.dataset_id)
    assert result[0].text == str(
        {
            dataset_key: {
                "add_pipeline": "DATASET_PROCESSING_COMPLETED",
                "cognify_pipeline": "DATASET_PROCESSING_COMPLETED",
            }
        }
    )
    requested = [call.args[1] for call in direct_client.sdk.get_status.await_args_list]
    assert requested == [["add_pipeline"], ["cognify_pipeline"]]


@pytest.mark.asyncio
async def test_unknown_dataset_is_not_found(direct_client):
    missing = str(uuid4())
    result = await server.cognify_status(dataset_id=missing)

    assert result[0].text == f"❌ Dataset '{missing}' not found"
    direct_client.sdk.get_status.assert_not_awaited()


@pytest.mark.asyncio
async def test_dataset_of_a_queued_remember_is_reported_as_queued(direct_client):
    """remember(background=True) points here before its dataset exists."""
    gate = asyncio.Event()
    pending = str(uuid4())
    task = server._track_background(gate.wait(), dataset=pending)
    try:
        result = await server.cognify_status(dataset_id=pending)
    finally:
        gate.set()
        await task

    assert result[0].text == f"⏳ Dataset '{pending}' has no status yet: its remember is queued"


@pytest.mark.asyncio
async def test_missing_dataset_still_shows_background_errors(direct_client, monkeypatch):
    """A remember that failed before creating its dataset must stay visible."""
    monkeypatch.setattr(server, "_task_errors", {})
    broken = str(uuid4())
    server._record_task_error(broken, "LLM key rejected")

    result = await server.cognify_status(dataset_id=broken)

    assert result[0].text.startswith(f"❌ Dataset '{broken}' not found\n\nBackground task errors:")
    assert "LLM key rejected" in result[0].text


@pytest.mark.asyncio
async def test_default_status_never_uses_a_shared_dataset(direct_client, monkeypatch):
    monkeypatch.setattr(server, "_agent_scoped_default_dataset", lambda: "project")
    monkeypatch.setattr(server.cognee_client, "caller_user_id", AsyncMock(return_value="caller"))
    direct_client.sdk.list_datasets.return_value[0].owner_id = "other-user"

    result = await server.cognify_status()
    assert result[0].text == "❌ Dataset 'project' not found"

    # The caller's own default does not exist until its queued remember runs.
    gate = asyncio.Event()
    task = server._track_background(gate.wait(), dataset="project")
    try:
        queued = await server.cognify_status()
    finally:
        gate.set()
        await task
    assert queued[0].text == "⏳ Dataset 'project' has no status yet: its remember is queued"
    direct_client.sdk.get_status.assert_not_awaited()


@pytest.mark.asyncio
async def test_default_status_fails_when_the_caller_is_unknown(direct_client, monkeypatch):
    monkeypatch.setattr(server, "_agent_scoped_default_dataset", lambda: "project")
    monkeypatch.setattr(server.cognee_client, "caller_user_id", AsyncMock(return_value=None))
    direct_client.sdk.list_datasets.return_value[0].owner_id = "someone"
    result = await server.cognify_status()
    assert "dataset_id from list_datasets" in result[0].text
    direct_client.sdk.get_status.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_only_match_of_a_listing_without_owners_is_not_assumed_owned(
    direct_client, monkeypatch
):
    """It may be a teammate's shared dataset, while the caller's own does not exist yet."""
    monkeypatch.setattr(server, "_agent_scoped_default_dataset", lambda: "project")
    monkeypatch.setattr(server, "_task_errors", {})
    server._record_task_error("project", "LLM key rejected")

    result = await server.cognify_status()
    assert "dataset_id from list_datasets" in result[0].text
    direct_client.sdk.get_status.assert_not_awaited()

    by_id = await server.cognify_status(dataset_id=str(direct_client.dataset_id))
    assert "LLM key rejected" not in by_id[0].text


@pytest.mark.asyncio
async def test_default_write_is_found_by_the_uuid_of_the_default_dataset(
    direct_client, monkeypatch
):
    """A default write is tracked by name; the agent may look it up by UUID."""
    monkeypatch.setattr(server, "_agent_scoped_default_dataset", lambda: "project")
    monkeypatch.setattr(server.cognee_client, "caller_user_id", AsyncMock(return_value="caller"))
    monkeypatch.setattr(server, "_task_errors", {})
    direct_client.sdk.list_datasets.return_value[0].owner_id = "caller"
    own_id = str(direct_client.dataset_id)
    server._record_task_error("project", "LLM key rejected")
    server._record_task_error(own_id, "disk full")

    for result in (await server.cognify_status(dataset_id=own_id), await server.cognify_status()):
        assert "LLM key rejected" in result[0].text and "disk full" in result[0].text

    monkeypatch.setattr(server.cognee_client, "recall", AsyncMock(return_value=[]))
    probe = AsyncMock(return_value=server.RecallState("none"))
    monkeypatch.setattr(server.cognee_client, "get_recall_state", probe)
    listing = direct_client.sdk.list_datasets
    listing.reset_mock()
    gate = asyncio.Event()
    task = server._track_background(gate.wait(), dataset="project")
    try:
        own = await server.recall("q", dataset_ids=own_id)
        other = await server.recall("q", dataset_ids=str(uuid4()))
    finally:
        gate.set()
        await task
    assert own[0].text.startswith("still indexing")
    assert not other[0].text.startswith("still indexing")
    # One listing per recall: the diagnostics reuse the one the ownership check fetched.
    assert listing.await_count == 2
    assert [d["id"] for d in probe.await_args.kwargs["visible"]] == [own_id]


@pytest.mark.asyncio
async def test_default_write_lookup_stays_within_the_diagnostics_budget(direct_client, monkeypatch):
    monkeypatch.setattr(server, "_agent_scoped_default_dataset", lambda: "project")
    monkeypatch.setattr(server, "_RECALL_STATE_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(server.cognee_client, "recall", AsyncMock(return_value=[]))

    async def stalled(**kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(server.cognee_client, "list_datasets", stalled)
    gate = asyncio.Event()
    task = server._track_background(gate.wait(), dataset="project")
    try:
        result = await asyncio.wait_for(server.recall("q", dataset_ids=str(uuid4())), timeout=2)
    finally:
        gate.set()
        await task
    assert result[0].text == "no matching memories"


@pytest.mark.asyncio
async def test_a_same_named_shared_dataset_does_not_show_default_write_errors(
    direct_client, monkeypatch
):
    monkeypatch.setattr(server, "_agent_scoped_default_dataset", lambda: "project")
    monkeypatch.setattr(server.cognee_client, "caller_user_id", AsyncMock(return_value="caller"))
    monkeypatch.setattr(server, "_task_errors", {})
    direct_client.sdk.list_datasets.return_value[0].owner_id = "other-user"
    server._record_task_error("project", "LLM key rejected")

    result = await server.cognify_status(dataset_id=str(direct_client.dataset_id))
    assert "LLM key rejected" not in result[0].text
