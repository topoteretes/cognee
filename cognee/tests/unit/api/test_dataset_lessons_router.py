"""Unit tests for the lesson routes of the datasets router (SDK-2023):
``POST /{dataset_id}/lessons`` and ``POST /{dataset_id}/lessons/use``."""

import importlib
import uuid
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.modules.users.methods import get_authenticated_user

datasets_module = importlib.import_module("cognee.api.v1.datasets.datasets")
lessons_module = importlib.import_module("cognee.modules.session_distillation.lessons")
router_module = importlib.import_module("cognee.api.v1.datasets.routers.get_datasets_router")

DATASET = SimpleNamespace(id=uuid.uuid4(), name="agent_sessions", owner_id=uuid.uuid4())


@pytest.fixture
def client(monkeypatch):
    from cognee.api.v1.datasets.routers.get_datasets_router import get_datasets_router

    app = FastAPI()
    app.include_router(get_datasets_router(), prefix="/api/v1/datasets")
    app.dependency_overrides[get_authenticated_user] = lambda: SimpleNamespace(
        id=str(uuid.uuid4()), email="default@example.com", is_active=True, tenant_id=None
    )
    monkeypatch.setattr(router_module, "send_telemetry", lambda *args, **kwargs: None)
    with TestClient(app) as test_client:
        yield test_client


def _authorize(monkeypatch, dataset=DATASET):
    permissions = []

    async def fake_authorized(user, dataset_id, permission_type="read"):
        permissions.append(permission_type)
        return dataset

    monkeypatch.setattr(datasets_module, "get_authorized_dataset", fake_authorized)
    return permissions


def test_lessons_forwards_every_option_and_needs_read_access(client, monkeypatch):
    permissions = _authorize(monkeypatch)
    seen = {}

    async def fake_read(dataset, project, **options):
        seen.update(dataset=dataset, project=project, **options)
        return {"lessons": [], "todo_items": []}

    monkeypatch.setattr(lessons_module, "read_lessons", fake_read)

    response = client.post(
        f"/api/v1/datasets/{DATASET.id}/lessons",
        json={
            "projectNodeSets": ["repo:shop"],
            "query": "how do I send a batch?",
            "checkout": "/work/shop",
            "gitBranch": "feature/queue",
            "includeFailed": True,
            "onlyStampedFromOtherProjects": True,
        },
    )

    assert response.status_code == 200 and response.json() == {"lessons": [], "todo_items": []}
    assert permissions == ["read"]
    assert seen == {
        "dataset": DATASET,
        "project": ["repo:shop"],
        "query": "how do I send a batch?",
        "checkout": "/work/shop",
        "git_branch": "feature/queue",
        "include_failed": True,
        "only_stamped_from_other_projects": True,
    }


def test_lessons_defaults_and_requires_the_project(client, monkeypatch):
    _authorize(monkeypatch)
    seen = {}

    async def fake_read(dataset, project, **options):
        seen.update(project=project, **options)
        return {}

    monkeypatch.setattr(lessons_module, "read_lessons", fake_read)

    assert client.post(f"/api/v1/datasets/{DATASET.id}/lessons", json={}).status_code == 422
    response = client.post(f"/api/v1/datasets/{DATASET.id}/lessons", json={"projectNodeSets": []})
    assert response.status_code == 200
    assert seen == {
        "project": [],
        "query": None,
        "checkout": None,
        "git_branch": None,
        "include_failed": False,
        "only_stamped_from_other_projects": False,
    }


def test_lesson_use_increases_the_named_lessons_and_needs_write_access(client, monkeypatch):
    permissions = _authorize(monkeypatch)
    lesson_id = uuid.uuid4()
    seen = {}

    async def fake_increase(dataset_id, lesson_ids):
        seen.update(dataset_id=dataset_id, lesson_ids=lesson_ids)
        return {"increased": [str(lesson_id)], "unknown": []}

    monkeypatch.setattr(lessons_module, "increase_use_counts", fake_increase)

    response = client.post(
        f"/api/v1/datasets/{DATASET.id}/lessons/use", json={"lessonIds": [str(lesson_id)]}
    )

    assert response.status_code == 200
    assert response.json() == {"increased": [str(lesson_id)], "unknown": []}
    assert permissions == ["write"]
    assert seen == {"dataset_id": DATASET.id, "lesson_ids": [lesson_id]}


@pytest.mark.parametrize(
    "path, body",
    [("lessons", {"projectNodeSets": []}), ("lessons/use", {"lessonIds": []})],
)
def test_a_dataset_the_user_cannot_open_is_a_404(client, monkeypatch, path, body):
    _authorize(monkeypatch, dataset=None)
    response = client.post(f"/api/v1/datasets/{DATASET.id}/{path}", json=body)
    assert response.status_code == 404
    assert "not found" in response.json()["message"]


def test_health_advertises_the_lesson_routes(monkeypatch):
    health_module = importlib.import_module("cognee.api.v1.health.routers.get_health_router")
    source = importlib.import_module("inspect").getsource(health_module)
    assert '"coding_lessons_v1"' in source
