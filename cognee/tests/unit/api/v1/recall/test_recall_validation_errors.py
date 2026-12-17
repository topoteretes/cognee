"""What POST /v1/recall answers when the recall raises a ValueError.

Any ValueError used to be answered with "If a scope was given, valid values
are: [...]", also for a request whose scope was valid. A plugin sending
scope ["graph"] got that message for a failure deeper in the recall, and
neither the user nor the docs assistant could tell what was wrong.

Now the exception type decides: an unknown scope raises UnknownRecallScopeError,
a Cognee error whose message the global handler returns with a 422; any other
ValueError gets the generic 409 and its text stays in the server log (SDK-463).
"""

import importlib
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.api.v1.recall.routers.get_recall_router import get_recall_router
from cognee.exceptions import CogneeApiError
from cognee.memory.entries import _VALID_SCOPES, UnknownRecallScopeError, normalize_scope
from cognee.modules.users.methods import get_authenticated_user

# The package re-exports `recall`, so the module is fetched by name.
recall_pkg = importlib.import_module("cognee.api.v1.recall")

SECRET = "vector column has 1536 dimensions, query has 1024"
STREAM_HEADERS = [{}, {"Accept": "text/event-stream"}]


@pytest.fixture
def recall_calls(monkeypatch):
    """Recalls that got past the scope check. The fake checks the scope the way
    ``recall()`` does, then fails the way a deeper part of the recall might."""
    calls = []

    async def _fails_below_the_scope_check(**kwargs):
        normalize_scope(kwargs.get("scope"))
        calls.append(kwargs)
        raise ValueError(SECRET)

    monkeypatch.setattr(recall_pkg, "recall", _fails_below_the_scope_check)
    return calls


@pytest.fixture
def client(recall_calls):
    from cognee.api.client import exception_handler

    app = FastAPI()
    app.include_router(get_recall_router(), prefix="/recall")
    app.add_exception_handler(CogneeApiError, exception_handler)
    app.dependency_overrides[get_authenticated_user] = lambda: SimpleNamespace(id=uuid4())
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize("headers", STREAM_HEADERS)
def test_a_plain_value_error_gets_the_generic_answer(client, recall_calls, headers):
    response = client.post("/recall", json={"query": "q", "scope": ["graph"]}, headers=headers)

    assert response.status_code == 409, response.text
    assert response.json() == {"error": "An error occurred during recall."}
    assert SECRET not in response.text
    assert len(recall_calls) == 1


@pytest.mark.parametrize("headers", STREAM_HEADERS)
@pytest.mark.parametrize("scope", ["bogus", ["graph", "bogus"]])
def test_an_unknown_scope_is_named_and_the_recall_does_not_run(
    client, recall_calls, headers, scope
):
    response = client.post("/recall", json={"query": "q", "scope": scope}, headers=headers)

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert "Unknown recall scope(s): ['bogus']" in detail
    assert "'graph'" in detail and "'session_context'" in detail
    assert recall_calls == []


@pytest.mark.parametrize("scope", [None, *sorted(_VALID_SCOPES), ["all", "tools", "code"]])
def test_every_scope_the_sdk_accepts_reaches_the_recall(client, recall_calls, scope):
    body = {"query": "q"} if scope is None else {"query": "q", "scope": scope}
    response = client.post("/recall", json=body)

    # The fake's ValueError, turned into the generic answer: any rejection of a
    # valid scope by the route would show up as a different status or body.
    assert response.status_code == 409, response.text
    assert response.json() == {"error": "An error occurred during recall."}
    assert len(recall_calls) == 1


@pytest.mark.asyncio
async def test_the_real_recall_rejects_an_unknown_scope_before_any_work(monkeypatch):
    """The tests above use a fake recall that checks the scope itself. This one
    calls the real recall() and pins that the scope check runs before the remote
    branch for serve(), the user lookup and every lane."""
    api_recall_mod = importlib.import_module("cognee.api.v1.recall.recall")
    serve_state = importlib.import_module("cognee.api.v1.serve.state")
    work = []

    def _must_not_run(name):
        def _record(*_args, **_kwargs):
            work.append(name)
            raise AssertionError(f"{name} ran before the scope was checked")

        return _record

    monkeypatch.setattr(serve_state, "get_remote_client", _must_not_run("get_remote_client"))
    for name in ("get_default_user", "_resolve_user_id", "_search_session", "_search_trace"):
        monkeypatch.setattr(api_recall_mod, name, _must_not_run(name))

    with pytest.raises(UnknownRecallScopeError, match=r"\['bogus'\]") as raised:
        await api_recall_mod.recall("q", scope=["graph", "bogus"])

    # The SDK contract on recall(): unknown names raise ValueError.
    assert isinstance(raised.value, ValueError)
    assert work == []
