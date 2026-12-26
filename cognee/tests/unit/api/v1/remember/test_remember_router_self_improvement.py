"""POST /v1/remember accepts the SDK's automatic improvement options."""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.api.v1.remember.routers.get_remember_router import get_remember_router
from cognee.modules.users.methods import get_authenticated_user

# Datasets in this module are stand-ins that exist in no database; entering their
# database context (which remember's session writes now do) is stubbed.
pytestmark = pytest.mark.usefixtures("stub_dataset_context")

MOCK_USER = SimpleNamespace(id=uuid4(), email="test@example.com", is_active=True, tenant_id=uuid4())


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(get_remember_router(), prefix="/remember")

    async def override_user():
        return MOCK_USER

    app.dependency_overrides[get_authenticated_user] = override_user
    return TestClient(app)


@pytest.fixture
def remember_stub(monkeypatch):
    remember_pkg = importlib.import_module("cognee.api.v1.remember")
    result = SimpleNamespace(status="completed", to_dict=lambda: {"status": "completed"})
    stub = AsyncMock(return_value=result)
    monkeypatch.setattr(remember_pkg, "remember", stub)
    return stub


def _post(client, **form):
    return client.post(
        "/remember",
        data={"datasetName": "docs", **form},
        files={"data": ("x.txt", b"hello", "text/plain")},
    )


def test_self_improvement_defaults_to_true(client, remember_stub):
    resp = _post(client)

    assert resp.status_code == 200
    assert remember_stub.call_args.kwargs["self_improvement"] is True


def test_self_improvement_false_is_forwarded(client, remember_stub):
    resp = _post(client, self_improvement="false", distillation_mode="coding")

    assert resp.status_code == 200
    assert remember_stub.call_args.kwargs["self_improvement"] is False
    assert remember_stub.call_args.kwargs["distillation_mode"] == "coding"


def test_openapi_advertises_optional_distillation_mode(client):
    spec = client.get("/openapi.json").json()
    form = spec["paths"]["/remember"]["post"]["requestBody"]["content"]["multipart/form-data"]
    schema = spec["components"]["schemas"][form["schema"]["$ref"].split("/")[-1]]
    assert "distillation_mode" not in schema.get("required", [])
    assert schema["properties"]["distillation_mode"]["anyOf"][0]["enum"] == ["default", "coding"]


def test_invalid_distillation_mode_is_rejected_before_remember(client, remember_stub):
    resp = _post(client, distillation_mode="codign")

    assert resp.status_code == 422
    assert "distillation_mode" in resp.text
    remember_stub.assert_not_awaited()


def test_self_improvement_is_documented():
    router = get_remember_router()
    route = next(r for r in router.routes if getattr(r, "path", None) == "")
    assert "self_improvement" in (route.endpoint.__doc__ or "")
