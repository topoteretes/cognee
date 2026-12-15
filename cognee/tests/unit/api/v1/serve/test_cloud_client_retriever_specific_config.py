"""retriever_specific_config must reach the remote server from both the SDK and CloudClient.

cognee.recall() and cognee.search() delegate to CloudClient when connected via
serve(), and CloudClient serializes the option into the /api/v1/recall and
/api/v1/search request bodies. In recall(), response_model is stripped before
sending because it goes separately as response_schema.
"""

from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from cognee.api.v1.serve.cloud_client import CloudClient


class _Answer(BaseModel):
    answer: str


class _Response:
    def __init__(self, status=200, payload=None):
        self.status = status
        self._payload = payload or []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def json(self):
        return self._payload

    async def text(self):
        return str(self._payload)


class _FakeServer:
    """Records every POST body for inspection."""

    def __init__(self):
        self.posts = []

    def get(self, url, timeout=None):
        # Return a minimal OpenAPI schema so node_type probes don't block.
        return _Response(
            200,
            {
                "paths": {},
                "components": {
                    "schemas": {
                        "SearchPayloadDTO": {"properties": {"query": {}}},
                        "RecallPayloadDTO": {"properties": {"query": {}}},
                    }
                },
            },
        )

    def post(self, url, *, json):
        route = url.rsplit("/", 1)[-1]
        self.posts.append((route, json))
        return _Response(200, [])


def _client():
    server = _FakeServer()
    client = CloudClient("https://example.test", "key")
    client._get_session = AsyncMock(return_value=server)
    return client, server


@pytest.mark.asyncio
async def test_recall_forwards_retriever_specific_config():
    """CloudClient.recall() forwards retriever_specific_config and omits it when None."""
    client, server = _client()
    config = {"chunks_top_k": 5, "entities_top_k": 10}

    await client.recall("what is cognee?", retriever_specific_config=config)
    await client.recall("what is cognee?")

    assert len(server.posts) == 2
    route, body = server.posts[0]
    assert route == "recall"
    assert body.get("retriever_specific_config") == config
    assert "retriever_specific_config" not in server.posts[1][1]


@pytest.mark.asyncio
async def test_search_forwards_retriever_specific_config():
    """CloudClient.search() forwards retrieverSpecificConfig and omits it when None."""
    client, server = _client()
    config = {"chunks_top_k": 20, "facts_top_k": 15}

    await client.search("what is cognee?", retriever_specific_config=config)
    await client.search("what is cognee?")

    assert len(server.posts) == 2
    route, body = server.posts[0]
    assert route == "search"
    assert body.get("retrieverSpecificConfig") == config
    assert "retrieverSpecificConfig" not in server.posts[1][1]
    assert "retriever_specific_config" not in server.posts[1][1]


@pytest.mark.asyncio
async def test_sdk_recall_forwards_retriever_specific_config(monkeypatch):
    """cognee.recall() forwards retriever_specific_config without response_model."""
    import cognee
    from cognee.api.v1.serve import state as serve_state

    client, server = _client()
    monkeypatch.setattr(serve_state, "get_remote_client", lambda: client)

    await cognee.recall(
        "what is cognee?",
        response_model=_Answer,
        retriever_specific_config={"chunks_top_k": 3},
    )
    await cognee.recall("what is cognee?", response_model=_Answer)

    assert len(server.posts) == 2
    route, body = server.posts[0]
    assert route == "recall"
    assert body.get("retriever_specific_config") == {"chunks_top_k": 3}
    assert "response_model" not in body["retriever_specific_config"]
    assert body.get("response_schema") == _Answer.model_json_schema()

    _, only_model_body = server.posts[1]
    assert "retriever_specific_config" not in only_model_body
    assert only_model_body.get("response_schema") == _Answer.model_json_schema()


@pytest.mark.asyncio
async def test_sdk_search_forwards_retriever_specific_config(monkeypatch):
    """cognee.search() forwards retriever_specific_config to the remote server."""
    import cognee
    from cognee.api.v1.serve import state as serve_state

    client, server = _client()
    monkeypatch.setattr(serve_state, "get_remote_client", lambda: client)
    config = {"chunks_top_k": 3, "facts_top_k": 2}

    await cognee.search("what is cognee?", retriever_specific_config=config)

    assert len(server.posts) == 1
    route, body = server.posts[0]
    assert route == "search"
    assert body.get("retrieverSpecificConfig") == config


@pytest.mark.asyncio
async def test_sdk_search_refuses_response_model_on_remote(monkeypatch):
    """cognee.search() refuses response_model over serve() before sending anything."""
    import cognee
    from cognee.api.v1.serve import state as serve_state
    from cognee.exceptions import CogneeValidationError

    client, server = _client()
    monkeypatch.setattr(serve_state, "get_remote_client", lambda: client)

    with pytest.raises(CogneeValidationError, match="recall\\(response_model=...\\)"):
        await cognee.search(
            "what is cognee?",
            retriever_specific_config={"chunks_top_k": 3, "response_model": _Answer},
        )

    assert server.posts == []


@pytest.mark.asyncio
async def test_server_reads_the_bodies_the_client_sends(monkeypatch):
    """The recall (snake_case) and search (camelCase) bodies reach the server's functions."""
    import importlib
    from types import SimpleNamespace
    from uuid import uuid4

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    # The packages re-export same-named functions, so import the modules by dotted path.
    recall_pkg = importlib.import_module("cognee.api.v1.recall")
    search_pkg = importlib.import_module("cognee.api.v1.search")
    search_router = importlib.import_module("cognee.api.v1.search.routers.get_search_router")
    recall_router = importlib.import_module("cognee.api.v1.recall.routers.get_recall_router")

    client, server = _client()
    config = {"chunks_top_k": 4, "entities_top_k": 6}
    await client.recall("what is cognee?", retriever_specific_config=config)
    await client.search("what is cognee?", retriever_specific_config=config)
    bodies = dict(server.posts)

    received = {}

    async def fake_recall(**kwargs):
        received["recall"] = kwargs["retriever_specific_config"]
        return []

    async def fake_search(**kwargs):
        received["search"] = kwargs["retriever_specific_config"]
        return []

    monkeypatch.setattr(recall_pkg, "recall", fake_recall)
    monkeypatch.setattr(search_pkg, "search", fake_search)
    monkeypatch.setattr(recall_router, "send_telemetry", lambda *a, **k: None)
    monkeypatch.setattr(search_router, "send_telemetry", lambda *a, **k: None)

    app = FastAPI()
    app.include_router(recall_router.get_recall_router(), prefix="/api/v1/recall")
    app.include_router(search_router.get_search_router(), prefix="/api/v1/search")
    user = SimpleNamespace(id=uuid4(), tenant_id=None)
    app.dependency_overrides[recall_router.get_authenticated_user] = lambda: user
    app.dependency_overrides[search_router.get_authenticated_user] = lambda: user
    http = TestClient(app)

    for route in ("recall", "search"):
        response = http.post(f"/api/v1/{route}", json=bodies[route])
        assert response.status_code == 200, response.text
        assert received[route] == config
