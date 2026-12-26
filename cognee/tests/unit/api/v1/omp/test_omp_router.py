"""``GET /omp/info`` and ``POST /omp/lookup``: the HTTP binding of the OMP runtime surface."""

import importlib
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from cognee.api.client import app
from cognee.modules.users.methods import get_authenticated_user

omp_pkg = importlib.import_module("cognee.api.v1.omp")

# RUNTIME.md 4.7: the six calls, each ``true``, ``false`` or ``"harness-only"``.
CALLS = {"remember", "recall", "lookup", "forget", "observe", "decorate"}
MEMORY = {
    "identifier": "9b2e7c14-3f6a-4d1e-8a5b-2c7f9e0d4b31",
    "rev": "a41c9d02",
    "media_type": "text/plain",
    "body": "Status updates are due Fridays from Sep 15.",
}


@pytest.fixture(scope="module")
def test_client():
    with TestClient(app) as client:
        yield client


@pytest.fixture
def user():
    return SimpleNamespace(id=str(uuid.uuid4()), email="test@example.com", is_active=True)


@pytest.fixture
def client(test_client, user):
    async def override_get_authenticated_user():
        return user

    app.dependency_overrides[get_authenticated_user] = override_get_authenticated_user
    yield test_client
    app.dependency_overrides.pop(get_authenticated_user, None)


def test_info_declares_only_what_exists(test_client):
    response = test_client.get("/omp/info")

    assert response.status_code == 200
    info = response.json()
    assert info == omp_pkg.omp_info()
    assert info["protocol_version"] == "0.6"
    assert info["cogx_version"] == "1.0"
    calls = info["runtime"]["calls"]
    assert set(calls) == CALLS
    assert all(value in (True, False, "harness-only") for value in calls.values())
    # lookup is never false; nothing else is offered in the protocol's shape.
    assert calls == {**dict.fromkeys(CALLS, False), "lookup": True}
    assert info["runtime"]["bindings"] == ["http"]
    # No profile is claimed beyond the runtime's lookup.
    assert set(info) == {"protocol_version", "runtime", "cogx_version"}
    assert set(info["runtime"]) == {"calls", "bindings"}


def test_info_route_is_in_the_openapi_schema(test_client):
    paths = test_client.get("/openapi.json").json()["paths"]

    assert "get" in paths["/omp/info"]
    lookup = paths["/omp/lookup"]["post"]
    assert {"200", "404", "503"} <= set(lookup["responses"])
    schema_name = lookup["requestBody"]["content"]["application/json"]["schema"]["$ref"].split("/")[
        -1
    ]
    schema = test_client.get("/openapi.json").json()["components"]["schemas"][schema_name]
    assert set(schema["properties"]) == {"identifier", "rev", "origin"}
    assert schema["required"] == ["identifier"]


def test_lookup_returns_the_results_for_the_authenticated_user(client, user):
    answer = {"results": [{"memory": MEMORY, "conflict": "c-1"}]}
    with patch.object(omp_pkg, "lookup", AsyncMock(return_value=answer)) as lookup:
        response = client.post(
            "/omp/lookup",
            json={"identifier": MEMORY["identifier"], "rev": "a41c9d02", "origin": "store:x"},
        )

    assert (response.status_code, response.json()) == (200, answer)
    lookup.assert_awaited_once_with(MEMORY["identifier"], "a41c9d02", "store:x", user=user)


@pytest.mark.parametrize(("error", "status"), [("not_found", 404), ("unavailable", 503)])
def test_lookup_errors_keep_the_protocol_body(client, error, status):
    with patch.object(omp_pkg, "lookup", AsyncMock(return_value={"error": error})):
        response = client.post("/omp/lookup", json={"identifier": MEMORY["identifier"]})

    assert (response.status_code, response.json()) == (status, {"error": error})


def test_lookup_needs_an_identifier(client):
    assert client.post("/omp/lookup", json={"rev": "r1"}).status_code in (400, 422)
