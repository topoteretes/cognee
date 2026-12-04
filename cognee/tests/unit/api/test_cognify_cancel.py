"""POST /api/v1/cognify/{dataset_id}/cancel and cognee.cancel_cognify."""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from cognee.exceptions import CogneeApiError
from cognee.modules.cognify import cancel as cancel_module
from cognee.modules.cognify.cancel import (
    CognifyNotRunningError,
    CognifyRunNotCancellableError,
    request_cognify_cancel,
)
from cognee.modules.pipelines.models import PipelineRunStatus
from cognee.modules.users.exceptions.exceptions import PermissionDeniedError
from cognee.modules.users.methods import get_authenticated_user
from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME

router_module = importlib.import_module("cognee.api.v1.cognify.routers.get_cognify_router")
sdk_cancel_module = importlib.import_module("cognee.api.v1.cognify.cancel")
importlib.import_module("cognee.api.v1.serve.state")

USER = SimpleNamespace(id=uuid4(), email="u@example.com", is_active=True, tenant_id=None)


def _latest_run(dataset_id, status=PipelineRunStatus.DATASET_PROCESSING_STARTED):
    return SimpleNamespace(dataset_id=dataset_id, pipeline_run_id=uuid4(), status=status)


@pytest.mark.asyncio
async def test_cancel_looks_up_the_cognify_pipeline_and_cancels_its_driving_task(monkeypatch):
    dataset_id = uuid4()
    run = _latest_run(dataset_id)
    lookup = AsyncMock(return_value=run)
    requested = []
    monkeypatch.setattr(cancel_module, "get_pipeline_run_by_dataset", lookup)
    monkeypatch.setattr(
        cancel_module, "request_cancel", lambda ds, run_id: requested.append((ds, run_id)) or True
    )

    assert await request_cognify_cancel(dataset_id) == run.pipeline_run_id
    lookup.assert_awaited_once_with(dataset_id, COGNIFY_PIPELINE_NAME)
    assert requested == [(dataset_id, run.pipeline_run_id)]


@pytest.mark.asyncio
@pytest.mark.parametrize("latest", [None, PipelineRunStatus.DATASET_PROCESSING_COMPLETED])
async def test_cancel_without_a_run_in_progress_is_a_conflict(monkeypatch, latest):
    dataset_id = uuid4()
    run = None if latest is None else _latest_run(dataset_id, latest)
    monkeypatch.setattr(cancel_module, "get_pipeline_run_by_dataset", AsyncMock(return_value=run))

    with pytest.raises(CognifyNotRunningError) as raised:
        await request_cognify_cancel(dataset_id)
    assert raised.value.status_code == 409


@pytest.mark.asyncio
async def test_cancel_of_a_run_this_process_does_not_drive_is_a_conflict(monkeypatch):
    dataset_id = uuid4()
    monkeypatch.setattr(
        cancel_module,
        "get_pipeline_run_by_dataset",
        AsyncMock(return_value=_latest_run(dataset_id)),
    )

    with pytest.raises(CognifyRunNotCancellableError) as raised:
        await request_cognify_cancel(dataset_id)
    assert raised.value.status_code == 409


@pytest.fixture
def client(monkeypatch):
    app = FastAPI()
    app.include_router(router_module.get_cognify_router(), prefix="/api/v1/cognify")

    async def override_user():
        return USER

    app.dependency_overrides[get_authenticated_user] = override_user

    # Registered by cognee/api/client.py in the real app.
    @app.exception_handler(CogneeApiError)
    async def cognee_error_handler(_, exc: CogneeApiError):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    monkeypatch.setattr(router_module, "send_telemetry", lambda *args, **kwargs: None)
    return TestClient(app)


def test_cancel_endpoint_accepts_the_cancel(client, monkeypatch):
    dataset_id, run_id = uuid4(), uuid4()
    authorize = AsyncMock(return_value=SimpleNamespace(id=dataset_id))
    monkeypatch.setattr(router_module, "get_authorized_dataset", authorize)
    monkeypatch.setattr(cancel_module, "request_cognify_cancel", AsyncMock(return_value=run_id))

    response = client.post(f"/api/v1/cognify/{dataset_id}/cancel")

    assert response.status_code == 202
    assert response.json() == {
        "status": "cancelling",
        "dataset_id": str(dataset_id),
        "pipeline_run_id": str(run_id),
    }
    authorize.assert_awaited_once_with(USER, dataset_id, permission_type="write")


@pytest.mark.asyncio
@pytest.mark.parametrize("http_status", [202, 403, 409])
async def test_cloud_client_cancel_request_and_errors(http_status):
    from cognee.api.v1.serve.cloud_client import CloudClient

    dataset_id = uuid4()
    payload = {"status": "cancelling", "dataset_id": str(dataset_id)}
    response = SimpleNamespace(
        status=http_status,
        json=AsyncMock(return_value=payload),
        text=AsyncMock(return_value="cannot cancel"),
    )
    request_context = AsyncMock()
    request_context.__aenter__.return_value = response
    session = SimpleNamespace(post=MagicMock(return_value=request_context))
    client = CloudClient.__new__(CloudClient)
    client.service_url = "http://server"
    client._get_session = AsyncMock(return_value=session)

    if http_status == 202:
        assert await client.cancel_cognify(dataset_id) == payload
    else:
        with pytest.raises(RuntimeError, match=f"Remote cognify cancel failed \\({http_status}\\)"):
            await client.cancel_cognify(dataset_id)
    session.post.assert_called_once_with(f"http://server/api/v1/cognify/{dataset_id}/cancel")


def test_cancel_endpoint_without_write_permission_is_forbidden(client, monkeypatch):
    request = AsyncMock()
    monkeypatch.setattr(
        router_module,
        "get_authorized_dataset",
        AsyncMock(side_effect=PermissionDeniedError("no write permission")),
    )
    monkeypatch.setattr(cancel_module, "request_cognify_cancel", request)

    response = client.post(f"/api/v1/cognify/{uuid4()}/cancel")

    assert response.status_code == 403
    request.assert_not_awaited()


def test_cancel_endpoint_for_a_missing_dataset_is_not_found(client, monkeypatch):
    monkeypatch.setattr(router_module, "get_authorized_dataset", AsyncMock(return_value=None))

    assert client.post(f"/api/v1/cognify/{uuid4()}/cancel").status_code == 404


def test_cancel_endpoint_without_a_running_run_is_a_conflict(client, monkeypatch):
    dataset_id = uuid4()
    monkeypatch.setattr(
        router_module,
        "get_authorized_dataset",
        AsyncMock(return_value=SimpleNamespace(id=dataset_id)),
    )
    monkeypatch.setattr(
        cancel_module,
        "request_cognify_cancel",
        AsyncMock(side_effect=CognifyNotRunningError(dataset_id)),
    )

    response = client.post(f"/api/v1/cognify/{dataset_id}/cancel")

    assert response.status_code == 409
    assert "no cognify run in progress" in response.json()["detail"]


@pytest.mark.asyncio
async def test_sdk_cancel_routes_to_a_connected_instance(monkeypatch):
    dataset_id = uuid4()
    remote = SimpleNamespace(cancel_cognify=AsyncMock(return_value={"status": "cancelling"}))
    monkeypatch.setattr(sys.modules["cognee.api.v1.serve.state"], "_remote_client", remote)

    assert await sdk_cancel_module.cancel_cognify(str(dataset_id)) == {"status": "cancelling"}
    remote.cancel_cognify.assert_awaited_once_with(dataset_id)


@pytest.mark.asyncio
async def test_sdk_cancel_authorizes_write_and_requests_the_cancel_locally(monkeypatch):
    import cognee.modules.data.methods as data_methods

    dataset_id, run_id = uuid4(), uuid4()
    authorize = AsyncMock(return_value=SimpleNamespace(id=dataset_id))
    monkeypatch.setattr(sys.modules["cognee.api.v1.serve.state"], "_remote_client", None)
    monkeypatch.setattr(data_methods, "get_authorized_dataset", authorize)
    monkeypatch.setattr(cancel_module, "request_cognify_cancel", AsyncMock(return_value=run_id))

    result = await sdk_cancel_module.cancel_cognify(dataset_id, user=USER)

    assert result == {
        "status": "cancelling",
        "dataset_id": str(dataset_id),
        "pipeline_run_id": str(run_id),
    }
    authorize.assert_awaited_once_with(USER, dataset_id, permission_type="write")
