"""Check that options sent by ``serve()`` reach the corresponding routes.

The client tests fake the server and the route tests fake the client, so neither
sees the wire between them. Here the real ``CloudClient`` posts its own form to
the real add, cognify and remember routes, and the SDK call behind each route is
the only stub.
"""

import importlib
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.api.v1.add.routers.get_add_router import get_add_router
from cognee.api.v1.cognify.routers.get_cognify_router import get_cognify_router
from cognee.api.v1.remember.routers.get_remember_router import get_remember_router
from cognee.api.v1.serve.cloud_client import CloudClient
from cognee.modules.pipelines.models.PipelineRunInfo import PipelineRunCompleted
from cognee.modules.users.methods import get_authenticated_user

pytestmark = pytest.mark.usefixtures("stub_dataset_context")

add_pkg = importlib.import_module("cognee.api.v1.add")
cognify_pkg = importlib.import_module("cognee.api.v1.cognify")
remember_pkg = importlib.import_module("cognee.api.v1.remember")

URL = "https://github.com/org/repo"
SSH = "git@github.com:org/repo.git"


class _Response:
    def __init__(self, response):
        self.status = response.status_code
        self._response = response

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def json(self):
        return self._response.json()

    async def text(self):
        return self._response.text


class _Wire:
    """The aiohttp session of a CloudClient, answered by the routes of a test app."""

    def __init__(self, app):
        self.http = TestClient(app)

    @staticmethod
    def _path(url):
        return "/" + url.split("/", 3)[3]

    def get(self, url, timeout=None):
        return _Response(self.http.get(self._path(url)))

    def post(self, url, *, data=None, json=None, timeout=None):
        if json is not None:
            return _Response(self.http.post(self._path(url), json=json))
        fields, files = [], []
        for options, _headers, value in data._fields:
            if "filename" in options:
                files.append((options["name"], (options["filename"], value)))
            else:
                fields.append((options["name"], value))
        form = {}
        for name, value in fields:
            form.setdefault(name, []).append(value)
        return _Response(self.http.post(self._path(url), data=form, files=files or None))


@pytest.fixture
def served():
    """A CloudClient wired to the routes, and the SDK calls behind them as stubs."""
    app = FastAPI()
    app.include_router(get_add_router(), prefix="/api/v1/add")
    app.include_router(get_cognify_router(), prefix="/api/v1/cognify")
    app.include_router(get_remember_router(), prefix="/api/v1/remember")
    app.dependency_overrides[get_authenticated_user] = lambda: SimpleNamespace(
        id=str(uuid.uuid4()), email="t@example.com", is_active=True, tenant_id=str(uuid.uuid4())
    )
    client = CloudClient("https://example.test", "key")
    client._get_session = AsyncMock(return_value=_Wire(app))
    run = PipelineRunCompleted(
        pipeline_run_id=uuid.uuid4(), dataset_id=uuid.uuid4(), dataset_name="repos"
    )
    remembered = SimpleNamespace(status="completed", to_dict=lambda: {"status": "completed"})
    with (
        patch.object(add_pkg, "add", new_callable=AsyncMock, return_value=run) as add,
        patch.object(cognify_pkg, "cognify", new_callable=AsyncMock, return_value={}) as cognify,
        patch.object(
            remember_pkg, "remember", new_callable=AsyncMock, return_value=remembered
        ) as remember,
    ):
        yield SimpleNamespace(client=client, add=add, cognify=cognify, remember=remember)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [None, "coding", "default"])
async def test_remember_session_mode_reaches_server(served, monkeypatch, mode):
    remember = importlib.import_module("cognee.api.v1.remember.remember").remember
    state = importlib.import_module("cognee.api.v1.serve.state")
    monkeypatch.setattr(state, "get_remote_client", lambda: served.client)

    await remember("hello", "docs", session_id="chat", distillation_mode=mode)

    reached = served.remember.await_args.kwargs
    assert reached["session_id"] == "chat"
    assert reached.get("distillation_mode") == mode


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["add", "remember"])
async def test_declared_repositories_reach_the_call_as_specs(served, call):
    config = {"treat_as_repository": True, "include_documents": False}

    await getattr(served.client, call)([SSH, "/srv/repo"], "repos", codegraph_config=config)

    reached = getattr(served, call).call_args
    assert reached.args[0] == [SSH, "/srv/repo"]
    assert reached.kwargs["codegraph_config"] == config


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["add", "remember"])
async def test_a_detected_repository_url_reaches_the_call_as_a_string(served, call):
    """With the options that are for it: as an upload the call would get a text file."""
    config = {"include_documents": False, "repo_credentials": "tok"}

    await getattr(served.client, call)(URL, "repos", codegraph_config=config)

    reached = getattr(served, call).call_args
    assert reached.args[0] == [URL]
    assert reached.kwargs["codegraph_config"] == config


@pytest.mark.asyncio
async def test_cognify_options_reach_cognify(served):
    config = {"index_vectors": True, "extract_first_lessons": True}
    await served.client.cognify(["repos"], codegraph_config=config)

    assert served.cognify.call_args.kwargs["codegraph_config"] == config


@pytest.mark.asyncio
async def test_first_lessons_opt_in_reaches_remember_for_a_local_repository(served):
    config = {
        "treat_as_repository": True,
        "include_documents": False,
        "extract_first_lessons": True,
    }
    await served.client.remember("/srv/repo", "repos", codegraph_config=config)
    assert served.remember.call_args.kwargs["codegraph_config"] == config


@pytest.mark.asyncio
async def test_the_code_content_type_with_a_config_reaches_remember_without_a_conflict(served):
    """The client sends no index_vectors field, and the route must not invent one."""
    await served.client.remember(
        SSH, "repos", content_type="code", codegraph_config={"index_vectors": True}
    )

    reached = served.remember.call_args
    assert reached.args[0] == [SSH]
    assert reached.kwargs["content_type"] == "code"
    assert reached.kwargs["codegraph_config"] == {"index_vectors": True}
    assert "index_vectors" not in reached.kwargs
