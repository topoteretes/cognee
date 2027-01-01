"""POST /api/v1/configuration/store_user_configuration validates its JSON body.

``StorePrincipalConfigurationPayloadDTO`` declared ``default=(Form(...),)`` on
``name`` and ``config``: non-None tuple defaults that Pydantic accepted, so a
body omitting either field passed validation and a ``(FormInfo(...),)`` tuple
reached ``store_principal_configuration`` (an unhandled 500) instead of the
422 a missing required field gets.
"""

import importlib
import uuid
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

router_module = importlib.import_module("cognee.api.v1.users.routers.get_configuration_router")

USER = SimpleNamespace(id=uuid.uuid4(), email="default@example.com", is_active=True, tenant_id=None)
ENDPOINT = "/api/v1/configuration/store_user_configuration"


@pytest.fixture
def stored(monkeypatch):
    calls = []

    async def fake_store(principal_id, name, configuration):
        calls.append((principal_id, name, configuration))

    monkeypatch.setattr(router_module, "method_store_principal_configuration", fake_store)
    return calls


@pytest.fixture
def client(monkeypatch, stored):
    app = FastAPI()
    app.include_router(router_module.get_configuration_router(), prefix="/api/v1/configuration")
    # The router imports the dependency by name, so it is this attribute the route holds.
    app.dependency_overrides[router_module.get_authenticated_user] = lambda: USER
    with TestClient(app) as test_client:
        yield test_client


def test_dto_fields_are_required():
    dto = router_module.StorePrincipalConfigurationPayloadDTO

    assert dto.model_fields["name"].is_required()
    assert dto.model_fields["config"].is_required()


@pytest.mark.parametrize("body", [{}, {"name": "llm"}, {"config": {"model": "m"}}])
def test_omitting_a_field_is_rejected_with_422(client, stored, body):
    response = client.post(ENDPOINT, json=body)

    assert response.status_code == 422, response.text
    assert stored == []


def test_complete_body_stores_the_configuration(client, stored):
    response = client.post(ENDPOINT, json={"name": "llm", "config": {"model": "m"}})

    assert response.status_code == 200, response.text
    assert stored == [(USER.id, "llm", {"model": "m"})]
