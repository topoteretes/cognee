"""POST /api/v1/datasets/coding-memory and its /health capability."""

import importlib
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.modules.data.exceptions import DatasetNotFoundError
from cognee.modules.users.methods import get_authenticated_user

ANSWER = {
    "dataset_id": str(uuid.uuid4()),
    "project_node_sets": ["repo:shop"],
    "revision": "abc",
    "unchanged": False,
    "lessons": [],
    "lessons_total": 0,
    "lessons_omitted": 0,
    "worklist": [],
}


@pytest.fixture(scope="module")
def test_client():
    from cognee.api.v1.datasets.routers.get_datasets_router import get_datasets_router

    app = FastAPI()
    app.include_router(get_datasets_router(), prefix="/api/v1/datasets")
    with TestClient(app) as c:
        yield c


@pytest.fixture
def user():
    return SimpleNamespace(
        id=uuid.uuid4(), email="default@example.com", is_active=True, tenant_id=uuid.uuid4()
    )


@pytest.fixture
def client(test_client, user, monkeypatch):
    router_module = importlib.import_module("cognee.api.v1.datasets.routers.get_datasets_router")
    monkeypatch.setattr(router_module, "send_telemetry", lambda *args, **kwargs: None)
    test_client.app.dependency_overrides[get_authenticated_user] = lambda: user
    yield test_client
    test_client.app.dependency_overrides.pop(get_authenticated_user, None)


@pytest.fixture
def stores(monkeypatch):
    """The two seams below the SDK method: the permission check and the read."""
    datasets_module = importlib.import_module("cognee.api.v1.datasets.datasets")
    memory_module = importlib.import_module("cognee.modules.session_distillation.coding_memory")
    dataset = SimpleNamespace(id=uuid.uuid4())
    authorize = AsyncMock(return_value=[dataset])
    read = AsyncMock(return_value=ANSWER)
    monkeypatch.setattr(datasets_module, "get_authorized_existing_datasets", authorize)
    monkeypatch.setattr(memory_module, "read_coding_memory", read)
    return SimpleNamespace(dataset=dataset, authorize=authorize, read=read)


def test_reads_by_dataset_id_with_read_permission(client, user, stores):
    dataset_id = uuid.uuid4()

    response = client.post(
        "/api/v1/datasets/coding-memory",
        json={"dataset_id": str(dataset_id), "project_node_sets": ["repo:shop"]},
    )

    assert response.status_code == 200
    assert response.json() == ANSWER
    stores.authorize.assert_awaited_once_with([dataset_id], "read", user, strict=True)
    stores.read.assert_awaited_once_with(
        stores.dataset.id,
        ["repo:shop"],
        file=None,
        lesson_types=None,
        if_revision=None,
        limit=None,
    )


def test_reads_by_dataset_name_and_passes_every_parameter(client, user, stores):
    response = client.post(
        "/api/v1/datasets/coding-memory",
        json={
            "datasetName": "agent_sessions",
            "projectNodeSets": [],
            "file": "src/app.py",
            "lessonTypes": ["pitfall"],
            "ifRevision": "abc",
            "limit": 5,
        },
    )

    assert response.status_code == 200
    stores.authorize.assert_awaited_once_with(["agent_sessions"], "read", user, strict=True)
    stores.read.assert_awaited_once_with(
        stores.dataset.id,
        [],
        file="src/app.py",
        lesson_types=["pitfall"],
        if_revision="abc",
        limit=5,
    )


def test_a_dataset_the_caller_cannot_read_is_a_404(client, stores):
    stores.authorize.return_value = []
    dataset_id = uuid.uuid4()

    response = client.post(
        "/api/v1/datasets/coding-memory",
        json={"dataset_id": str(dataset_id), "project_node_sets": []},
    )

    assert response.status_code == 404
    assert response.json() == {"message": f"Dataset ({dataset_id}) not found."}
    stores.read.assert_not_awaited()


def test_an_unknown_dataset_name_is_a_404(client, stores):
    stores.authorize.side_effect = DatasetNotFoundError(message="Dataset(s) not found: 'nope'.")

    response = client.post(
        "/api/v1/datasets/coding-memory",
        json={"dataset_name": "nope", "project_node_sets": []},
    )

    assert response.status_code == 404
    assert response.json() == {"message": "Dataset(s) not found: 'nope'."}


@pytest.mark.parametrize(
    "payload",
    [
        {"project_node_sets": []},
        {"dataset_id": str(uuid.uuid4()), "dataset_name": "both", "project_node_sets": []},
        {"dataset_name": "no_scope"},
        {"dataset_name": "negative", "project_node_sets": [], "limit": -1},
    ],
)
def test_invalid_requests_are_rejected(client, stores, payload):
    response = client.post("/api/v1/datasets/coding-memory", json=payload)

    assert response.status_code == 422
    stores.authorize.assert_not_awaited()


def test_health_advertises_the_coding_memory_capability(monkeypatch):
    from cognee.api.v1.health import HealthStatus

    health_module = importlib.import_module("cognee.api.v1.health.routers.get_health_router")

    monkeypatch.setattr(
        health_module.health_checker,
        "get_health_status",
        AsyncMock(return_value=SimpleNamespace(status=HealthStatus.HEALTHY, version="test")),
    )
    app = FastAPI()
    app.include_router(health_module.get_health_router(), prefix="/health")

    with TestClient(app) as health_client:
        response = health_client.get("/health")

    assert response.status_code == 200
    capabilities = response.json()["capabilities"]
    assert {"session_worklist_v1", "coding_memory_v1"} <= set(capabilities)
