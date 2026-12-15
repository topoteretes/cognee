"""What POST /v1/recall answers when the recall raises a ValueError.

Any ValueError used to be answered with "If a scope was given, valid values
are: [...]", also for a request whose scope was valid. A plugin sending
scope ["graph"] got that message for a failure deeper in the recall, and
neither the user nor the docs assistant could tell what was wrong.
"""

import importlib
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.api.v1.recall.routers.get_recall_router import (
    RECALL_VALIDATION_LOG_MESSAGE,
    get_recall_router,
)
from cognee.modules.users.methods import get_authenticated_user

# The package re-exports `recall`, so the module is fetched by name.
recall_pkg = importlib.import_module("cognee.api.v1.recall")

SECRET = "vector column has 1536 dimensions, query has 1024"
STREAM_HEADERS = [{}, {"Accept": "text/event-stream"}]


@pytest.fixture
def recall_calls(monkeypatch):
    calls = []

    async def _fails_below_the_scope_check(**kwargs):
        calls.append(kwargs)
        raise ValueError(SECRET)

    monkeypatch.setattr(recall_pkg, "recall", _fails_below_the_scope_check)
    return calls


@pytest.fixture
def client(recall_calls):
    app = FastAPI()
    app.include_router(get_recall_router(), prefix="/recall")
    app.dependency_overrides[get_authenticated_user] = lambda: SimpleNamespace(id=uuid4())
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize("headers", STREAM_HEADERS)
def test_a_failure_with_a_valid_scope_does_not_blame_the_scope(client, recall_calls, headers):
    response = client.post("/recall", json={"query": "q", "scope": ["graph"]}, headers=headers)

    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert "not about the scope" in error
    assert "valid values" not in error.lower()
    assert RECALL_VALIDATION_LOG_MESSAGE in error
    assert SECRET not in response.text
    assert len(recall_calls) == 1


@pytest.mark.parametrize("headers", STREAM_HEADERS)
@pytest.mark.parametrize("scope", ["bogus", ["graph", "bogus"]])
def test_an_unknown_scope_is_named_before_the_recall_runs(client, recall_calls, headers, scope):
    response = client.post("/recall", json={"query": "q", "scope": scope}, headers=headers)

    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert "Unknown recall scope(s): ['bogus']" in error
    assert "'graph'" in error and "'session_context'" in error
    assert recall_calls == []


@pytest.mark.parametrize("scope", [None, "graph", "graph_context", ["all", "tools", "code"]])
def test_every_scope_the_sdk_accepts_reaches_the_recall(client, recall_calls, scope):
    body = {"query": "q"} if scope is None else {"query": "q", "scope": scope}
    client.post("/recall", json=body)

    assert len(recall_calls) == 1
