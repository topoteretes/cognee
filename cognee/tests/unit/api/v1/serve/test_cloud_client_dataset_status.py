"""Dataset listing and pipeline status under ``serve()`` go to the remote instance.

A process connected with ``cognee.serve()`` has no local database (cognee-mcp in
Cloud mode skips migrations), so ``datasets.list_datasets``, ``get_status`` and
``get_progress`` reading the local tables failed with DatabaseNotCreatedError
(SDK-1942). These tests pin the routing and the requests the client sends.
"""

from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from cognee.api.v1.datasets.datasets import datasets
from cognee.api.v1.datasets.dto import DatasetDTO
from cognee.api.v1.serve import state as serve_state
from cognee.api.v1.serve.cloud_client import CloudClient
from cognee.modules.pipelines.models.PipelineRun import PipelineRunStatus

COMPLETED = PipelineRunStatus.DATASET_PROCESSING_COMPLETED
STARTED = PipelineRunStatus.DATASET_PROCESSING_STARTED


class _Response:
    def __init__(self, status, payload):
        self.status = status
        self._payload = payload

    async def json(self):
        return self._payload

    async def text(self):
        return str(self._payload)


class _Get:
    def __init__(self, response):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, *exc):
        return False


class _FakeSession:
    def __init__(self, status=200, payload=None):
        self.status = status
        self.payload = payload
        self.requests = []

    def get(self, url, params=None):
        self.requests.append((url, list(params or [])))
        return _Get(_Response(self.status, self.payload))


def _client(session):
    client = CloudClient("https://tenant.example/", "key")
    client._get_session = AsyncMock(return_value=session)
    return client


@pytest.mark.asyncio
async def test_list_datasets_reads_the_collection_route():
    rows = [{"id": str(uuid4()), "name": "project"}]
    session = _FakeSession(payload=rows)

    assert await _client(session).list_datasets() == rows
    # The slash-less form 307-redirects; the collection route has the slash.
    assert session.requests == [("https://tenant.example/api/v1/datasets/", [])]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "route"), [("get_status", "status"), ("get_progress", "status/progress")]
)
async def test_status_sends_each_dataset_and_pipeline(method, route):
    first, second = uuid4(), uuid4()
    session = _FakeSession(payload={})

    await getattr(_client(session), method)([first, second], ["add_pipeline", "cognify_pipeline"])

    assert session.requests == [
        (
            f"https://tenant.example/api/v1/datasets/{route}",
            [
                ("dataset", str(first)),
                ("dataset", str(second)),
                ("pipeline", "add_pipeline"),
                ("pipeline", "cognify_pipeline"),
            ],
        )
    ]


@pytest.mark.asyncio
async def test_status_values_come_back_as_the_local_enum():
    """The route serializes PipelineRunStatus to its value; the local call
    returns the member, so ``== PipelineRunStatus.X`` must hold in both modes."""
    flat, nested, empty = uuid4(), uuid4(), uuid4()
    session = _FakeSession(
        payload={
            str(flat): COMPLETED.value,
            str(nested): {"add_pipeline": COMPLETED.value, "cognify_pipeline": STARTED.value},
            str(empty): {},
        }
    )

    result = await _client(session).get_status([flat, nested, empty])

    assert result == {
        str(flat): COMPLETED,
        str(nested): {"add_pipeline": COMPLETED, "cognify_pipeline": STARTED},
        str(empty): {},
    }


@pytest.mark.asyncio
async def test_progress_values_come_back_as_the_local_enum():
    flat, nested = uuid4(), uuid4()
    tick = {"completed_items": 3, "total_items": 10, "current_stage": "extract_graph"}
    session = _FakeSession(
        payload={
            str(flat): {"status": STARTED.value, "progress": tick},
            str(nested): {
                "add_pipeline": {"status": COMPLETED.value, "progress": None},
                "cognify_pipeline": {"status": STARTED.value, "progress": tick},
            },
        }
    )

    result = await _client(session).get_progress([flat, nested])

    assert result == {
        str(flat): {"status": STARTED, "progress": tick},
        str(nested): {
            "add_pipeline": {"status": COMPLETED, "progress": None},
            "cognify_pipeline": {"status": STARTED, "progress": tick},
        },
    }


@pytest.mark.asyncio
async def test_unknown_status_value_raises():
    dataset_id = uuid4()
    session = _FakeSession(payload={str(dataset_id): "NOT_A_STATUS"})

    with pytest.raises(ValueError):
        await _client(session).get_status([dataset_id])


@pytest.mark.asyncio
async def test_status_without_pipelines_leaves_the_default_to_the_server():
    dataset_id = uuid4()
    session = _FakeSession(payload={})

    await _client(session).get_status([dataset_id])

    assert session.requests[0][1] == [("dataset", str(dataset_id))]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["get_status", "get_progress"])
async def test_status_of_no_datasets_is_empty_without_a_request(method):
    """The route reads no dataset as "all readable"; the local call returns nothing."""
    session = _FakeSession(payload={"other": "DATASET_PROCESSING_COMPLETED"})

    assert await getattr(_client(session), method)([]) == {}
    assert session.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "args"),
    [("list_datasets", ()), ("get_status", ([uuid4()],)), ("get_progress", ([uuid4()],))],
)
async def test_server_errors_raise(method, args):
    session = _FakeSession(status=409, payload={"error": "Unable to retrieve dataset statuses."})

    with pytest.raises(RuntimeError, match="409"):
        await getattr(_client(session), method)(*args)


@pytest.fixture
def remote(monkeypatch):
    client = AsyncMock()
    monkeypatch.setattr(serve_state, "get_remote_client", lambda: client)
    return client


@pytest.mark.asyncio
async def test_sdk_list_datasets_routes_to_the_remote_instance(remote):
    dataset_id, owner_id = uuid4(), uuid4()
    remote.list_datasets.return_value = [
        {
            "id": str(dataset_id),
            "name": "project",
            "createdAt": "2026-12-06T10:00:00Z",
            "updatedAt": None,
            "ownerId": str(owner_id),
        }
    ]

    rows = await datasets.list_datasets()

    assert rows == [
        DatasetDTO(
            id=dataset_id,
            name="project",
            created_at="2026-12-06T10:00:00Z",
            owner_id=owner_id,
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["get_status", "get_progress"])
async def test_sdk_status_routes_to_the_remote_instance(remote, method):
    dataset_id = uuid4()
    payload = {str(dataset_id): "DATASET_PROCESSING_COMPLETED"}
    getattr(remote, method).return_value = payload

    assert await getattr(datasets, method)([dataset_id], ["cognify_pipeline"]) == payload
    getattr(remote, method).assert_awaited_once_with([dataset_id], ["cognify_pipeline"])
