"""``POST /api/v1/datasets/memory-files``: the request it takes, the report it returns
and the permissions it needs."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.exceptions import CogneeApiError
from cognee.modules.users.methods import get_authenticated_user
from cognee.tests.unit.modules.memory_files import import_env
from cognee.tests.unit.modules.memory_files.import_env import CODE_DATASET, DATASET, USER

FILES = [{"path": "CLAUDE.md", "content": "- `clamp_discount` clamps to 0..50.\n- Use uv.\n"}]


@pytest.fixture
def api(monkeypatch):
    import importlib

    from cognee.api.client import exception_handler
    from cognee.api.v1.datasets.routers.get_datasets_router import get_datasets_router

    monkeypatch.setenv("TELEMETRY_DISABLED", "1")
    router_module = importlib.import_module("cognee.api.v1.datasets.routers.get_datasets_router")
    monkeypatch.setattr(router_module, "send_telemetry", lambda *args, **kwargs: None)
    env = import_env.install(monkeypatch)
    app = FastAPI()
    app.include_router(get_datasets_router(), prefix="/api/v1/datasets")
    app.add_exception_handler(CogneeApiError, exception_handler)
    app.dependency_overrides[get_authenticated_user] = lambda: USER
    with TestClient(app) as client:
        yield client, env


def test_the_endpoint_imports_and_reports(api):
    client, env = api

    response = client.post(
        "/api/v1/datasets/memory-files",
        json={
            "datasetId": str(DATASET.id),
            "projectNodeSets": ["repo:shop"],
            "codeDataset": "code",
            "files": FILES,
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {
        "dataset_id",
        "project_node_sets",
        "code_dataset_id",
        "repo",
        "stamped",
        "llm_enabled",
        "llm_calls",
        "files",
        "lessons",
        "removed",
        "totals",
    }
    assert (body["dataset_id"], body["code_dataset_id"]) == (str(DATASET.id), str(CODE_DATASET.id))
    assert (body["stamped"], body["llm_enabled"], body["llm_calls"]) == (True, True, 1)
    assert body["files"] == [
        {
            "path": "CLAUDE.md",
            "found": 2,
            "stored": 2,
            "replaced": 0,
            "relocated": 0,
            "unchanged": 0,
            "duplicates": 0,
            "removed": 0,
            "dropped": [],
        }
    ]
    first = body["lessons"][0]
    assert set(first) == {
        "id",
        "status",
        "lesson_type",
        "statement",
        "sources",
        "files",
        "anchors",
        "symbols",
        "unresolved",
        "ambiguous",
    }
    assert first["anchors"] == [
        {
            "kind": "symbol",
            "name": "shop/pricing/discounts.clamp_discount",
            "file": "shop/pricing/discounts.py",
            "evidence": "explicit_symbol",
            "matched": "clamp_discount",
            "ambiguous": False,
            "stamp": "stamped",
        }
    ]
    assert first["sources"] == [{"file": "CLAUDE.md", "lines": [1, 1], "section": []}]
    assert len(env.rows) == 2


def test_snake_case_fields_and_the_model_switch_are_accepted(api):
    client, env = api

    response = client.post(
        "/api/v1/datasets/memory-files",
        json={"dataset": "memory", "files": FILES, "use_llm": False, "max_candidates": 3},
    )

    assert response.status_code == 200, response.text
    assert (response.json()["stamped"], response.json()["llm_calls"]) == (False, 0)
    assert env.llm_inputs == []


def test_writing_lessons_needs_write_permission_on_the_dataset(api):
    client, env = api
    env.permissions[DATASET.id] = {"read"}

    response = client.post(
        "/api/v1/datasets/memory-files", json={"datasetId": str(DATASET.id), "files": FILES}
    )

    # Missing and not writable read the same, as on the neighbouring routes.
    assert response.status_code == 404
    assert env.rows == {}


def test_the_code_dataset_needs_read_permission(api):
    client, env = api
    env.permissions[CODE_DATASET.id] = set()

    response = client.post(
        "/api/v1/datasets/memory-files",
        json={"datasetId": str(DATASET.id), "codeDatasetId": str(CODE_DATASET.id), "files": FILES},
    )

    assert response.status_code == 404
    assert env.rows == {}


def test_removing_a_lesson_without_delete_permission_is_forbidden(api):
    client, env = api
    env.permissions[DATASET.id] = {"read", "write"}
    payload = {"datasetId": str(DATASET.id), "files": FILES}
    assert client.post("/api/v1/datasets/memory-files", json=payload).status_code == 200

    payload["files"] = [{"path": "CLAUDE.md", "content": "- Use pip.\n"}]
    response = client.post("/api/v1/datasets/memory-files", json=payload)

    assert response.status_code == 403
    assert len(env.rows) == 2 and env.deleted == []


@pytest.mark.parametrize(
    "payload",
    [
        {"files": FILES},
        {"dataset": "memory", "datasetId": str(DATASET.id), "files": FILES},
        {"dataset": "memory"},
        {"dataset": "memory", "files": [{"path": "CLAUDE.md"}]},
        {"dataset": "memory", "files": FILES, "maxCandidates": 0},
        {
            "dataset": "memory",
            "files": FILES,
            "codeDataset": "code",
            "codeDatasetId": str(CODE_DATASET.id),
        },
        {"dataset": "memory", "files": []},
        {"dataset": "memory", "files": FILES, "repo": "shop"},
        {"dataset": "memory", "files": FILES, "codeDataset": "code", "repo": "nope"},
    ],
)
def test_an_invalid_request_is_a_422(api, payload):
    client, env = api

    response = client.post("/api/v1/datasets/memory-files", json=payload)

    assert response.status_code == 422, response.text
    assert env.rows == {}


def test_the_endpoint_requires_an_authenticated_user(api):
    client, _env = api
    client.app.dependency_overrides.pop(get_authenticated_user)

    response = client.post(
        "/api/v1/datasets/memory-files", json={"dataset": "memory", "files": FILES}
    )

    assert response.status_code == 401
