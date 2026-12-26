"""``codegraph_config`` over ``serve()``: sent to a server that takes it, refused otherwise.

A request ignores a field the server does not know, so a server older than the
field would drop the options and ingest the data its own way without an error.
Declared repositories travel as spec strings in ``raw_data``: uploaded as text
they would become documents.
"""

import json
from unittest.mock import AsyncMock

import pytest

from cognee.api.v1.serve.cloud_client import CloudClient

REPO = "git@github.com:org/repo.git"
CODE_ONLY = {"treat_as_repository": True, "include_documents": False}


def _openapi(with_field=True):
    properties = {"datasets": {}}
    if with_field:
        properties["codegraphConfig"] = {}
    return {"components": {"schemas": {"CognifyPayloadDTO": {"properties": properties}}}}


class _Response:
    def __init__(self, status, payload):
        self.status = status
        self._payload = payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def json(self):
        return self._payload

    async def text(self):
        return str(self._payload)


class _FakeServer:
    def __init__(self, openapi):
        self.openapi = openapi
        self.posts = []

    def get(self, url, timeout=None):
        assert url.endswith("/openapi.json")
        if self.openapi is None:
            return _Response(404, {"detail": "Not Found"})
        return _Response(200, self.openapi)

    def post(self, url, *, data=None, json=None, timeout=None):
        self.posts.append((url.rsplit("/", 1)[-1], data, json))
        return _Response(200, {"status": "completed"})


def _client(openapi):
    server = _FakeServer(openapi)
    client = CloudClient("https://example.test", "key")
    client._get_session = AsyncMock(return_value=server)
    return client, server


def _fields(form) -> dict:
    """The text fields of an aiohttp FormData, name -> values in order (uploads as bytes)."""
    fields = {}
    for options, _headers, value in form._fields:
        fields.setdefault(options["name"], []).append(value)
    return fields


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["add", "remember"])
async def test_declared_repositories_travel_as_specs_with_the_config(call):
    client, server = _client(_openapi())

    await getattr(client, call)([REPO, "/srv/repo"], "repos", codegraph_config=CODE_ONLY)

    ((route, form, _json),) = server.posts
    fields = _fields(form)
    assert route == call
    assert json.loads(fields["codegraph_config"][0]) == CODE_ONLY
    assert fields["raw_data"] == [REPO, "/srv/repo"]
    assert "data" not in fields  # nothing uploaded as a text document


@pytest.mark.asyncio
async def test_a_config_that_declares_nothing_keeps_the_upload_path():
    client, server = _client(_openapi())

    await client.add("a note", "docs", codegraph_config={"include_documents": False})

    fields = _fields(server.posts[0][1])
    assert json.loads(fields["codegraph_config"][0]) == {"include_documents": False}
    assert "raw_data" not in fields and len(fields["data"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["add", "remember"])
@pytest.mark.parametrize(
    "config",
    [{"include_documents": False}, {"repo_credentials": "tok"}, {"branch": "dev"}],
    ids=["code", "token", "branch"],
)
async def test_a_repository_url_the_options_are_for_travels_as_a_spec(call, config):
    """Uploaded as text the server would store a document holding a URL and detect nothing."""
    client, server = _client(_openapi())
    url = "https://github.com/org/repo"

    await getattr(client, call)([url, "a note"], "repos", codegraph_config=config)

    fields = _fields(server.posts[0][1])
    assert json.loads(fields["codegraph_config"][0]) == config
    assert fields["raw_data"] == [url]
    assert len(fields["data"]) == 1  # the note is still a text upload


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["add", "remember"])
async def test_a_repository_url_without_add_options_keeps_the_upload_path(call):
    client, server = _client(_openapi())

    await getattr(client, call)("https://github.com/org/repo", "repos")
    await getattr(client, call)(
        "https://github.com/org/repo", "repos", codegraph_config={"index_vectors": True}
    )

    for _route, form, _json in server.posts:
        fields = _fields(form)
        assert "raw_data" not in fields and len(fields["data"]) == 1


@pytest.mark.asyncio
async def test_cognify_sends_the_config_in_its_body():
    client, server = _client(_openapi())

    await client.cognify(["repos"], codegraph_config={"index_vectors": True})

    assert server.posts[0][2]["codegraph_config"] == {"index_vectors": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("openapi", [_openapi(with_field=False), None], ids=["older", "unknown"])
@pytest.mark.parametrize("call", ["add", "remember", "cognify"])
async def test_a_server_that_would_drop_the_config_is_refused(call, openapi):
    client, server = _client(openapi)

    with pytest.raises(ValueError, match="does not take codegraph_config"):
        await getattr(client, call)([REPO], codegraph_config=CODE_ONLY)

    assert server.posts == []


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["add", "remember", "cognify"])
async def test_a_call_without_a_config_asks_the_server_nothing(call):
    """No schema read and no field: an older server keeps working for everything else."""
    client, server = _client(None)

    await getattr(client, call)(["a note"], codegraph_config=None)

    ((_route, form, body),) = server.posts
    assert "codegraph_config" not in (body if body is not None else _fields(form))


@pytest.mark.asyncio
async def test_the_code_content_type_is_sent_as_itself():
    """An older server reads it too, so it needs no schema check."""
    client, server = _client(None)

    await client.remember(REPO, "repos", content_type="code", index_vectors=True)

    fields = _fields(server.posts[0][1])
    assert fields["content_type"] == ["code"]
    assert fields["raw_data"] == [REPO]
    assert fields["index_vectors"] == ["true"]
    assert "codegraph_config" not in fields


@pytest.mark.asyncio
async def test_a_repo_credentials_keyword_reaches_the_server(monkeypatch):
    """remember(content_type="code", repo_credentials=...) through serve(): the token
    rides in codegraph_config, where the server reads it, instead of being dropped."""
    import cognee
    from cognee.api.v1.serve import state as serve_state

    client, server = _client(_openapi())
    monkeypatch.setattr(serve_state, "get_remote_client", lambda: client)

    with pytest.warns(FutureWarning):
        await cognee.remember(
            REPO, dataset_name="repos", content_type="code", repo_credentials="tok"
        )

    fields = _fields(server.posts[0][1])
    assert fields["content_type"] == ["code"]
    assert json.loads(fields["codegraph_config"][0]) == {"repo_credentials": "tok"}

    with pytest.raises(ValueError, match="repo_credentials given both"):
        await cognee.remember(
            REPO,
            dataset_name="repos",
            content_type="code",
            repo_credentials="tok",
            codegraph_config={"repo_credentials": "other"},
        )
