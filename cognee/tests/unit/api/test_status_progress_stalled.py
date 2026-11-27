"""GET /v1/datasets/status/progress: the `stalled` hint (FR-0025).

`stalled` is optional in the response model and the route uses ``response_model_exclude_unset``,
so a responder that does not compute it leaves the body exactly as before, and one that does
gets it through.
"""

import importlib
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.modules.users.methods import get_authenticated_user


@pytest.fixture
def client(monkeypatch):
    from cognee.api.v1.datasets.routers.get_datasets_router import get_datasets_router

    router_module = importlib.import_module("cognee.api.v1.datasets.routers.get_datasets_router")
    monkeypatch.setattr(router_module, "send_telemetry", lambda *args, **kwargs: None)
    app = FastAPI()
    app.include_router(get_datasets_router(), prefix="/api/v1/datasets")
    app.dependency_overrides[get_authenticated_user] = lambda: SimpleNamespace(
        id=str(uuid.uuid4()), email="u@example.com", is_active=True, tenant_id=str(uuid.uuid4())
    )
    return TestClient(app)


def _serve(monkeypatch, dataset_id, payload):
    router_module = importlib.import_module("cognee.api.v1.datasets.routers.get_datasets_router")
    datasets_module = importlib.import_module("cognee.api.v1.datasets.datasets")
    monkeypatch.setattr(
        router_module,
        "get_authorized_existing_datasets",
        AsyncMock(return_value=[SimpleNamespace(id=dataset_id)]),
    )

    async def _fake(dataset_ids, pipeline_name):
        return {str(dataset_id): payload}

    monkeypatch.setattr(datasets_module, "get_pipeline_progress", _fake)


def test_stalled_true_and_the_new_progress_fields_reach_the_client(client, monkeypatch):
    dataset_id = uuid.uuid4()
    progress = {
        "completed_items": 1,
        "total_items": 6455,
        "current_stage": "prepare_gliner_schema",
        "active_items": 1,
        "queued_items": 6453,
        "pending_items": 6454,
        "last_progress_at": "2026-11-24T22:53:10+00:00",
    }
    _serve(
        monkeypatch,
        dataset_id,
        {"status": "DATASET_PROCESSING_STARTED", "progress": progress, "stalled": True},
    )

    response = client.get("/api/v1/datasets/status/progress", params={"dataset": str(dataset_id)})

    assert response.status_code == 200, response.text
    body = response.json()[str(dataset_id)]
    assert body["stalled"] is True
    assert body["progress"] == progress


def test_stalled_false_is_kept_not_dropped(client, monkeypatch):
    dataset_id = uuid.uuid4()
    _serve(
        monkeypatch,
        dataset_id,
        {"status": "DATASET_PROCESSING_COMPLETED", "progress": None, "stalled": False},
    )

    response = client.get("/api/v1/datasets/status/progress", params={"dataset": str(dataset_id)})

    assert response.json()[str(dataset_id)] == {
        "status": "DATASET_PROCESSING_COMPLETED",
        "progress": None,
        "stalled": False,
    }


def test_body_is_unchanged_when_the_responder_does_not_compute_stalled(client, monkeypatch):
    dataset_id = uuid.uuid4()
    _serve(monkeypatch, dataset_id, {"status": "DATASET_PROCESSING_STARTED", "progress": None})

    response = client.get("/api/v1/datasets/status/progress", params={"dataset": str(dataset_id)})

    assert response.json()[str(dataset_id)] == {
        "status": "DATASET_PROCESSING_STARTED",
        "progress": None,
    }
