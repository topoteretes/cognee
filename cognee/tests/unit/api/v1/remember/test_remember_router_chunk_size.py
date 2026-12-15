"""POST /v1/remember leaves the chunk size to the server's default unless the request names one."""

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


def test_a_request_without_a_chunk_size_names_none(client, remember_stub):
    """A size sent by the route itself would override DEFAULT_CHUNK_SIZE on every request."""
    resp = _post(client)

    assert resp.status_code == 200
    assert remember_stub.call_args.kwargs["chunk_size"] is None


def test_a_chunk_size_in_the_request_is_forwarded(client, remember_stub):
    resp = _post(client, chunk_size="300")

    assert resp.status_code == 200
    assert remember_stub.call_args.kwargs["chunk_size"] == 300
