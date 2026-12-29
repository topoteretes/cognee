"""Unit tests for the lesson routes of the datasets router (SDK-2023):
``POST /{dataset_id}/lessons`` and ``POST /{dataset_id}/lessons/use``."""

import importlib
import uuid
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.modules.users.exceptions.exceptions import PermissionDeniedError
from cognee.modules.users.methods import get_authenticated_user

datasets_module = importlib.import_module("cognee.api.v1.datasets.datasets")
lessons_module = importlib.import_module("cognee.modules.session_distillation.lessons")
router_module = importlib.import_module("cognee.api.v1.datasets.routers.get_datasets_router")

DATASET = SimpleNamespace(id=uuid.uuid4(), name="agent_sessions", owner_id=uuid.uuid4())


@pytest.fixture
def client(monkeypatch):
    from cognee.api.client import exception_handler
    from cognee.api.v1.datasets.routers.get_datasets_router import get_datasets_router
    from cognee.exceptions import CogneeApiError

    app = FastAPI()
    app.include_router(get_datasets_router(), prefix="/api/v1/datasets")
    # The handler of the real app, which turns a cognee error into its status code.
    app.add_exception_handler(CogneeApiError, exception_handler)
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


LESSON_ID = uuid.uuid4()
# The answer of ``read_lessons``, with the snake_case keys it has in the SDK.
ANSWER = {
    "dataset_id": str(DATASET.id),
    "project_node_sets": ["repo:shop"],
    "stamps_checked": True,
    "total_lessons": 3,
    "lessons": [
        {
            "data_id": str(LESSON_ID),
            "statement": "Call `send_batch` once, because it retries.",
            "origin": "session",
            "project_node_sets": ["repo:shop"],
            "metadata": {"lesson_type": "convention", "session_id": "s-1"},
            "gate_status": "passed",
            "gate_reason": None,
            "use_count": 2,
            "distance": None,
            "stamps": [
                {
                    "kind": "symbol",
                    "id": "1",
                    "name": "queue.send_batch",
                    "file": "queue.py",
                    "body_hash": "h",
                    "status": "moved",
                    "moved_to": "jobs.py",
                }
            ],
            "stamp_status": "moved",
            "moved_to": "jobs.py",
        }
    ],
    "todo_items": [
        {
            "id": "a",
            "text": "Add a retry test",
            "git_branch": "feature/queue",
            "session_id": "s-1",
            "updated_at": "2026-12-01T10:00:00+00:00",
        }
    ],
    "stamped_files": ["queue.py", "src/jobs.py"],
}


def test_lessons_forwards_every_option_and_needs_read_access(client, monkeypatch):
    permissions = _authorize(monkeypatch)
    seen = {}

    async def fake_read(dataset, project, **options):
        seen.update(dataset=dataset, project=project, **options)
        return ANSWER

    monkeypatch.setattr(lessons_module, "read_lessons", fake_read)

    response = client.post(
        f"/api/v1/datasets/{DATASET.id}/lessons",
        json={
            "projectNodeSets": ["repo:shop"],
            "query": "how do I send a batch?",
            "checkout": "/work/shop",
            "gitBranch": "feature/queue",
            "includeFailed": True,
            "projects": "others",
            "onlyUnstampedFromOtherProjects": True,
            "file": "queue.py",
            "maxDistance": 0.8,
            "limit": 5,
        },
    )

    assert response.status_code == 200
    assert permissions == ["read"]
    assert seen == {
        "dataset": DATASET,
        "project": ["repo:shop"],
        "query": "how do I send a batch?",
        "checkout": "/work/shop",
        "git_branch": "feature/queue",
        "include_failed": True,
        "projects": "others",
        "only_unstamped_from_other_projects": True,
        "file": "queue.py",
        "max_distance": 0.8,
        "limit": 5,
    }
    # The answer has camelCase keys, like the rest of the API. Only the stored
    # metadata keeps its own keys.
    assert response.json() == {
        "datasetId": str(DATASET.id),
        "projectNodeSets": ["repo:shop"],
        "stampsChecked": True,
        "totalLessons": 3,
        "lessons": [
            {
                "dataId": str(LESSON_ID),
                "statement": "Call `send_batch` once, because it retries.",
                "origin": "session",
                "projectNodeSets": ["repo:shop"],
                "metadata": {"lesson_type": "convention", "session_id": "s-1"},
                "gateStatus": "passed",
                "gateReason": None,
                "useCount": 2,
                "distance": None,
                "stamps": [
                    {
                        "kind": "symbol",
                        "id": "1",
                        "name": "queue.send_batch",
                        "file": "queue.py",
                        "bodyHash": "h",
                        "status": "moved",
                        "movedTo": "jobs.py",
                    }
                ],
                "stampStatus": "moved",
                "movedTo": "jobs.py",
            }
        ],
        "todoItems": [
            {
                "id": "a",
                "text": "Add a retry test",
                "gitBranch": "feature/queue",
                "sessionId": "s-1",
                "updatedAt": "2026-12-01T10:00:00+00:00",
            }
        ],
        "stampedFiles": ["queue.py", "src/jobs.py"],
    }


def test_lessons_defaults_and_requires_the_project(client, monkeypatch):
    _authorize(monkeypatch)
    seen = {}
    bare_lesson = {
        key: ANSWER["lessons"][0][key]
        for key in (
            "data_id",
            "statement",
            "origin",
            "project_node_sets",
            "metadata",
            "gate_status",
            "gate_reason",
        )
    }

    async def fake_read(dataset, project, **options):
        seen.update(project=project, **options)
        # The answer to a request with a file, which does not name the stamped files.
        return {
            **{key: value for key, value in ANSWER.items() if key != "stamped_files"},
            "project_node_sets": [],
            "stamps_checked": False,
            "total_lessons": 1,
            "lessons": [{**bare_lesson, "use_count": 0}],
            "todo_items": [],
        }

    monkeypatch.setattr(lessons_module, "read_lessons", fake_read)

    assert client.post(f"/api/v1/datasets/{DATASET.id}/lessons", json={}).status_code == 422
    # Options that narrow a query need one, and a limit is at least 1.
    for refused in (
        {"projects": "own"},
        {"onlyUnstampedFromOtherProjects": True},
        {"maxDistance": 0.8},
        {"query": "q", "projects": "mine"},
        {"limit": 0},
    ):
        response = client.post(
            f"/api/v1/datasets/{DATASET.id}/lessons", json={"projectNodeSets": [], **refused}
        )
        assert response.status_code == 422, refused
    assert seen == {}
    response = client.post(f"/api/v1/datasets/{DATASET.id}/lessons", json={"projectNodeSets": []})
    assert response.status_code == 200
    assert seen == {
        "project": [],
        "query": None,
        "checkout": None,
        "git_branch": None,
        "include_failed": False,
        "projects": "all",
        "only_unstamped_from_other_projects": False,
        "file": None,
        "max_distance": None,
        "limit": None,
    }
    # Without a query a lesson has no distance, and without a checked checkout no
    # stamp keys: a key the answer does not hold stays out.
    assert set(response.json()) == {
        "datasetId",
        "projectNodeSets",
        "stampsChecked",
        "totalLessons",
        "lessons",
        "todoItems",
    }
    [lesson] = response.json()["lessons"]
    assert set(lesson) == {
        "dataId",
        "statement",
        "origin",
        "projectNodeSets",
        "metadata",
        "gateStatus",
        "gateReason",
        "useCount",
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
def test_a_dataset_that_is_missing_or_forbidden_is_a_403(client, monkeypatch, path, body):
    """The dataset lookup raises for a dataset that does not exist and for one the user
    may not open, so both answer 403 and neither route can answer 404."""

    async def denied(user, dataset_id, permission_type="read"):
        raise PermissionDeniedError(message=f"Dataset ({dataset_id}) is not accessible.")

    monkeypatch.setattr(datasets_module, "get_authorized_dataset", denied)

    response = client.post(f"/api/v1/datasets/{DATASET.id}/{path}", json=body)

    assert response.status_code == 403


def test_the_openapi_schema_describes_both_answers(client):
    schema = client.app.openapi()
    schemas = schema["components"]["schemas"]
    paths = schema["paths"]

    lessons_route = paths["/api/v1/datasets/{dataset_id}/lessons"]["post"]
    use_route = paths["/api/v1/datasets/{dataset_id}/lessons/use"]["post"]
    for route, model in (
        (lessons_route, "LessonsResponseDTO"),
        (use_route, "LessonUseResponseDTO"),
    ):
        answer = route["responses"]["200"]["content"]["application/json"]["schema"]
        assert answer == {"$ref": f"#/components/schemas/{model}"}
        assert "403" in route["responses"]
    # A query on a dataset with no searchable memory answers as a search does.
    assert "404" in lessons_route["responses"] and "404" not in use_route["responses"]

    assert set(schemas["LessonsResponseDTO"]["properties"]) == {
        "datasetId",
        "projectNodeSets",
        "stampsChecked",
        "totalLessons",
        "lessons",
        "todoItems",
        "stampedFiles",
    }
    # An answer to a request with a file has no list of stamped files.
    assert "stampedFiles" not in schemas["LessonsResponseDTO"]["required"]
    assert {"dataId", "origin", "gateStatus", "useCount", "stampStatus", "movedTo"} <= set(
        schemas["LessonDTO"]["properties"]
    )
    assert {"bodyHash", "contentHash", "movedTo", "status"} <= set(
        schemas["StampDTO"]["properties"]
    )
    assert set(schemas["TodoItemDTO"]["properties"]) == {
        "id",
        "text",
        "gitBranch",
        "sessionId",
        "updatedAt",
    }


def test_health_advertises_the_lesson_routes(monkeypatch):
    from cognee.api.v1.health import HealthStatus, health_checker
    from cognee.api.v1.health.routers.get_health_router import get_health_router

    async def healthy(detailed):
        return SimpleNamespace(status=HealthStatus.HEALTHY, version="test")

    monkeypatch.setattr(health_checker, "get_health_status", healthy)
    app = FastAPI()
    app.include_router(get_health_router(), prefix="/health")

    with TestClient(app) as health_client:
        response = health_client.get("/health")

    assert response.status_code == 200
    assert "coding_lessons_v1" in response.json()["capabilities"]


@pytest.mark.parametrize(
    "env, distillation, auto_feedback",
    [
        ({}, "default", True),
        ({"DISTILLATION_MODE": "coding"}, "coding", True),
        ({"DISTILLATION_MODE": "coding", "AUTO_FEEDBACK": "false"}, "coding", False),
        ({"CACHING": "false"}, "default", False),
    ],
)
def test_health_reports_the_server_modes(monkeypatch, env, distillation, auto_feedback):
    from cognee.api.v1.health import HealthStatus, health_checker
    from cognee.api.v1.health.routers.get_health_router import get_health_router
    from cognee.modules.improve.config import get_improve_config

    async def healthy(detailed):
        return SimpleNamespace(status=HealthStatus.HEALTHY, version="test")

    monkeypatch.setattr(health_checker, "get_health_status", healthy)
    monkeypatch.delenv("DISTILLATION_MODE", raising=False)
    monkeypatch.setenv("AUTO_FEEDBACK", "true")
    monkeypatch.setenv("CACHING", "true")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_improve_config.cache_clear()  # the mode is read from the cached config
    app = FastAPI()
    app.include_router(get_health_router(), prefix="/health")

    try:
        with TestClient(app) as health_client:
            response = health_client.get("/health")
    finally:
        get_improve_config.cache_clear()

    assert response.status_code == 200
    assert response.json()["modes"] == {
        "distillation": distillation,
        "auto_feedback": auto_feedback,
    }
