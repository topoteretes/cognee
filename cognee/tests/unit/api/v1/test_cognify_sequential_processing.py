"""FR-0025: processing_mode on cognify() / remember() and their HTTP routes.

What is pinned here: parallel mode (the default) changes nothing; sequential mode resolves
data items, chunk batches and the GLiNER runtime batch to 1 and hands them to the existing
machinery; a conflicting call fails before any work (and, for remember(), before add() stores
a file); the environment value is a default that per-call values override; the remote path
forwards only what the caller passed.
"""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.modules.cognify.config import get_cognify_config
from cognee.modules.users.methods import get_authenticated_user

cognify_module = importlib.import_module("cognee.api.v1.cognify.cognify")
serve_state_module = importlib.import_module("cognee.api.v1.serve.state")
remember_module = importlib.import_module("cognee.api.v1.remember.remember")

MOCK_USER = SimpleNamespace(id=uuid4(), email="test@example.com", is_active=True, tenant_id=uuid4())


@pytest.fixture(autouse=True)
def _clean_mode_env(monkeypatch):
    monkeypatch.delenv("COGNIFY_PROCESSING_MODE", raising=False)
    get_cognify_config.cache_clear()
    yield
    get_cognify_config.cache_clear()


def _set_env_mode(monkeypatch, value):
    monkeypatch.setenv("COGNIFY_PROCESSING_MODE", value)
    get_cognify_config.cache_clear()


@pytest.fixture
def pipeline(monkeypatch):
    """cognify() with the pipeline stubbed: records what it was handed."""
    executor = AsyncMock(return_value={})
    default_tasks = AsyncMock(return_value=[])
    monkeypatch.setattr(serve_state_module, "get_remote_client", lambda: None)
    # Pin the extractor: with no LLM key, GRAPH_EXTRACTOR=auto would resolve to GLiNER and
    # these tests would silently exercise the other branch.
    monkeypatch.setattr(cognify_module, "resolve_extractor", lambda *a, **k: "llm")
    monkeypatch.setattr(cognify_module, "ensure_extractor_runtime", AsyncMock())
    monkeypatch.setattr(cognify_module, "get_pipeline_executor", lambda **_: executor)
    monkeypatch.setattr(cognify_module, "get_default_tasks", default_tasks)
    monkeypatch.setattr(cognify_module, "get_configured_ontology_resolver", lambda *a, **k: None)
    monkeypatch.setattr(cognify_module, "get_configured_ontology_mode", lambda *a, **k: "annotate")
    monkeypatch.setattr("cognee.modules.migrations.startup.run_migrations_and_block", AsyncMock())
    return SimpleNamespace(executor=executor, default_tasks=default_tasks)


# --- SDK cognify(): llm pipeline ---------------------------------------------------


@pytest.mark.asyncio
async def test_omitted_mode_keeps_parallel_defaults(pipeline):
    await cognify_module.cognify(raise_on_error=False)

    assert pipeline.executor.await_args.kwargs["data_per_batch"] == 20
    # None: the pipeline keeps resolving its own chunks_per_batch default.
    assert pipeline.default_tasks.await_args.kwargs["chunks_per_batch"] is None


@pytest.mark.asyncio
async def test_sequential_accepts_a_chunk_batch_and_keeps_one_item_at_a_time(pipeline):
    await cognify_module.cognify(
        processing_mode="sequential", chunks_per_batch=16, raise_on_error=False
    )

    assert pipeline.executor.await_args.kwargs["data_per_batch"] == 1
    assert pipeline.default_tasks.await_args.kwargs["chunks_per_batch"] == 16


@pytest.mark.asyncio
async def test_sequential_sets_item_semaphore_to_one_and_the_default_chunk_batch(pipeline):
    await cognify_module.cognify(processing_mode="sequential", raise_on_error=False)

    assert pipeline.executor.await_args.kwargs["data_per_batch"] == 1
    # COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH default (FR-0026).
    assert pipeline.default_tasks.await_args.kwargs["chunks_per_batch"] == 16


@pytest.mark.asyncio
async def test_explicit_numeric_values_without_a_mode_pass_through(pipeline):
    await cognify_module.cognify(data_per_batch=5, chunks_per_batch=50, raise_on_error=False)

    assert pipeline.executor.await_args.kwargs["data_per_batch"] == 5
    assert pipeline.default_tasks.await_args.kwargs["chunks_per_batch"] == 50


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs", [{"data_per_batch": 20}, {"data_per_batch": 2, "chunks_per_batch": 16}]
)
async def test_sequential_with_data_per_batch_above_one_fails_before_any_work(pipeline, kwargs):
    with pytest.raises(ValueError, match="cannot be combined"):
        await cognify_module.cognify(processing_mode="sequential", **kwargs)

    pipeline.default_tasks.assert_not_awaited()
    pipeline.executor.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs", [{"data_per_batch": 0}, {"chunks_per_batch": -1}])
async def test_non_positive_numeric_controls_fail_before_any_work(pipeline, kwargs):
    with pytest.raises(ValueError, match="positive integer"):
        await cognify_module.cognify(**kwargs)

    pipeline.executor.assert_not_awaited()


@pytest.mark.asyncio
async def test_unknown_mode_fails_before_any_work(pipeline):
    with pytest.raises(ValueError, match="Invalid processing_mode"):
        await cognify_module.cognify(processing_mode="serial")

    pipeline.executor.assert_not_awaited()


@pytest.mark.asyncio
async def test_env_default_sequential_is_applied(pipeline, monkeypatch):
    _set_env_mode(monkeypatch, "sequential")

    await cognify_module.cognify(raise_on_error=False)

    assert pipeline.executor.await_args.kwargs["data_per_batch"] == 1
    assert pipeline.default_tasks.await_args.kwargs["chunks_per_batch"] == 16


@pytest.mark.asyncio
async def test_per_call_values_override_the_env_default(pipeline, monkeypatch):
    _set_env_mode(monkeypatch, "sequential")

    await cognify_module.cognify(data_per_batch=20, chunks_per_batch=36, raise_on_error=False)

    assert pipeline.executor.await_args.kwargs["data_per_batch"] == 20
    assert pipeline.default_tasks.await_args.kwargs["chunks_per_batch"] == 36

    await cognify_module.cognify(processing_mode="parallel", raise_on_error=False)

    assert pipeline.executor.await_args.kwargs["data_per_batch"] == 20
    assert pipeline.default_tasks.await_args.kwargs["chunks_per_batch"] is None


# --- SDK cognify(): GLiNER pipeline ------------------------------------------------


@pytest.fixture
def gliner(pipeline, monkeypatch):
    gliner_tasks = AsyncMock(return_value=[])
    monkeypatch.setattr(cognify_module, "resolve_extractor", lambda *a, **k: "gliner_demo")
    monkeypatch.setattr(cognify_module, "ensure_extractor_runtime", AsyncMock())
    monkeypatch.setattr("cognee.tasks.graph.gliner_demo.tasks.get_gliner_demo_tasks", gliner_tasks)
    return SimpleNamespace(tasks=gliner_tasks, executor=pipeline.executor)


@pytest.mark.asyncio
async def test_sequential_drops_the_gliner_runtime_batch_to_one(gliner):
    await cognify_module.cognify(processing_mode="sequential", raise_on_error=False)

    kwargs = gliner.tasks.await_args.kwargs
    assert kwargs["gliner_batch_size"] == 1
    assert kwargs["chunks_per_batch"] == 16
    assert gliner.executor.await_args.kwargs["data_per_batch"] == 1


@pytest.mark.asyncio
async def test_parallel_leaves_the_gliner_runtime_batch_to_its_own_default(gliner):
    await cognify_module.cognify(raise_on_error=False)

    kwargs = gliner.tasks.await_args.kwargs
    assert "gliner_batch_size" not in kwargs
    assert kwargs["chunks_per_batch"] is None
    assert gliner.executor.await_args.kwargs["data_per_batch"] == 20


@pytest.mark.asyncio
async def test_gliner_batch_size_is_not_a_public_argument(gliner):
    # Internal only: the GLiNER pipeline rejects unknown kwargs, so a caller passing it
    # gets the same clear error as for any other unsupported argument.
    with pytest.raises(ValueError, match="Unsupported arguments"):
        await cognify_module.cognify(gliner_batch_size=1)


# --- remote instance -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_remote_forwards_only_explicit_controls(monkeypatch):
    # The remote resolves its own environment default; this process's must not leak to it.
    _set_env_mode(monkeypatch, "sequential")
    client = SimpleNamespace(cognify=AsyncMock(return_value={}))
    monkeypatch.setattr(serve_state_module, "get_remote_client", lambda: client)

    await cognify_module.cognify(raise_on_error=False)

    sent = client.cognify.await_args.kwargs
    assert sent["processing_mode"] is None
    assert sent["data_per_batch"] is None
    assert sent["chunks_per_batch"] is None

    await cognify_module.cognify(processing_mode="sequential", raise_on_error=False)

    assert client.cognify.await_args.kwargs["processing_mode"] == "sequential"


@pytest.mark.asyncio
async def test_remote_still_rejects_a_conflict_locally(monkeypatch):
    client = SimpleNamespace(cognify=AsyncMock())
    monkeypatch.setattr(serve_state_module, "get_remote_client", lambda: client)

    with pytest.raises(ValueError, match="cannot be combined"):
        await cognify_module.cognify(processing_mode="sequential", data_per_batch=20)

    client.cognify.assert_not_awaited()


@pytest.mark.asyncio
async def test_cloud_client_sends_only_set_fields():
    from cognee.api.v1.serve.cloud_client import CloudClient

    posted = {}

    class _Resp:
        status = 200

        async def json(self):
            return {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class _Session:
        def post(self, url, json=None):
            posted.update(json)
            return _Resp()

    client = CloudClient.__new__(CloudClient)
    client.service_url = "http://remote"
    client._get_session = AsyncMock(return_value=_Session())

    await client.cognify(["ds"], processing_mode="sequential", data_per_batch=None)

    assert posted["processing_mode"] == "sequential"
    assert "data_per_batch" not in posted
    assert "chunks_per_batch" not in posted


# --- HTTP POST /cognify ----------------------------------------------------------------


@pytest.fixture
def cognify_http(monkeypatch):
    from cognee.api.v1.cognify.routers.get_cognify_router import get_cognify_router

    app = FastAPI()
    app.include_router(get_cognify_router(), prefix="/cognify")
    app.dependency_overrides[get_authenticated_user] = lambda: MOCK_USER
    stub = AsyncMock(return_value={})
    monkeypatch.setattr("cognee.api.v1.cognify.cognify", stub)
    return SimpleNamespace(client=TestClient(app), stub=stub)


def _cognify_post(http, **body):
    return http.client.post("/cognify", json={"datasets": ["ds"], **body})


def test_http_cognify_omitted_fields_reach_the_sdk_as_none(cognify_http):
    response = _cognify_post(cognify_http)

    assert response.status_code == 200, response.text
    kwargs = cognify_http.stub.await_args.kwargs
    # The documented default of 20 is applied by the SDK, not baked into the DTO.
    assert kwargs["data_per_batch"] is None
    assert kwargs["processing_mode"] is None
    assert kwargs["chunks_per_batch"] is None


def test_http_cognify_sequential_is_forwarded(cognify_http):
    response = _cognify_post(cognify_http, processing_mode="sequential", run_in_background=True)

    assert response.status_code == 200, response.text
    assert cognify_http.stub.await_args.kwargs["processing_mode"] == "sequential"


def test_http_cognify_accepts_camel_case(cognify_http):
    response = _cognify_post(cognify_http, processingMode="sequential", dataPerBatch=1)

    assert response.status_code == 200, response.text
    kwargs = cognify_http.stub.await_args.kwargs
    assert (kwargs["processing_mode"], kwargs["data_per_batch"]) == ("sequential", 1)


@pytest.mark.parametrize(
    "body",
    [
        {"processing_mode": "sequential", "data_per_batch": 20},
        {"processing_mode": "serial"},
        {"data_per_batch": 0},
        {"chunks_per_batch": -3},
    ],
)
def test_http_cognify_rejects_bad_combinations_before_work(cognify_http, body):
    # A bare router has no global handler, so pydantic's own 422 shows here. The real app
    # answers 400; see the real-app tests at the end of this file.
    response = _cognify_post(cognify_http, **body)

    assert response.status_code == 422, response.text
    cognify_http.stub.assert_not_awaited()


def test_http_cognify_conflict_message_names_the_offending_value(cognify_http):
    response = _cognify_post(cognify_http, processing_mode="sequential", data_per_batch=20)

    assert "data_per_batch=20" in response.text


def test_http_cognify_sequential_with_a_chunk_batch_is_accepted(cognify_http):
    response = _cognify_post(cognify_http, processing_mode="sequential", chunks_per_batch=16)

    assert response.status_code == 200, response.text
    kwargs = cognify_http.stub.await_args.kwargs
    assert (kwargs["processing_mode"], kwargs["chunks_per_batch"]) == ("sequential", 16)


def test_http_remember_sequential_with_a_chunk_batch_is_accepted(remember_http):
    response = _remember_post(remember_http, processing_mode="sequential", chunks_per_batch="16")

    assert response.status_code == 200, response.text
    kwargs = remember_http.stub.await_args.kwargs
    assert (kwargs["processing_mode"], kwargs["chunks_per_batch"]) == ("sequential", 16)


def test_http_cognify_sequential_with_explicit_ones_is_accepted(cognify_http):
    response = _cognify_post(
        cognify_http, processing_mode="sequential", data_per_batch=1, chunks_per_batch=1
    )

    assert response.status_code == 200, response.text


# --- HTTP POST /remember ------------------------------------------------------------------


@pytest.fixture
def remember_http(monkeypatch):
    from cognee.api.v1.remember.routers.get_remember_router import get_remember_router

    app = FastAPI()
    app.include_router(get_remember_router(), prefix="/remember")
    app.dependency_overrides[get_authenticated_user] = lambda: MOCK_USER
    result = SimpleNamespace(status="completed", to_dict=lambda: {"status": "completed"})
    stub = AsyncMock(return_value=result)
    monkeypatch.setattr(importlib.import_module("cognee.api.v1.remember"), "remember", stub)
    return SimpleNamespace(client=TestClient(app), stub=stub)


def _remember_post(http, **form):
    return http.client.post(
        "/remember",
        data={"datasetName": "docs", **form},
        files={"data": ("x.txt", b"hello", "text/plain")},
    )


def test_http_remember_default_still_uses_36_chunks_and_adds_no_mode(remember_http):
    response = _remember_post(remember_http)

    assert response.status_code == 200, response.text
    kwargs = remember_http.stub.await_args.kwargs
    assert kwargs["chunks_per_batch"] == 36
    assert "processing_mode" not in kwargs
    assert "data_per_batch" not in kwargs


def test_http_remember_sequential_does_not_mask_the_mode_with_36(remember_http):
    response = _remember_post(remember_http, processing_mode="sequential")

    assert response.status_code == 200, response.text
    kwargs = remember_http.stub.await_args.kwargs
    assert kwargs["processing_mode"] == "sequential"
    # None, so cognify resolves the sequential chunk batch itself.
    assert kwargs["chunks_per_batch"] is None


def test_http_remember_env_sequential_does_not_get_the_36_default(remember_http, monkeypatch):
    _set_env_mode(monkeypatch, "sequential")

    response = _remember_post(remember_http)

    assert response.status_code == 200, response.text
    kwargs = remember_http.stub.await_args.kwargs
    assert kwargs["chunks_per_batch"] is None
    assert "processing_mode" not in kwargs


def test_http_remember_explicit_parallel_overrides_env_sequential(remember_http, monkeypatch):
    _set_env_mode(monkeypatch, "sequential")

    response = _remember_post(remember_http, processing_mode="parallel")

    assert response.status_code == 200, response.text
    assert remember_http.stub.await_args.kwargs["chunks_per_batch"] == 36


def test_http_remember_explicit_numeric_values_are_forwarded(remember_http):
    response = _remember_post(remember_http, chunks_per_batch=7, data_per_batch=3)

    assert response.status_code == 200, response.text
    kwargs = remember_http.stub.await_args.kwargs
    assert (kwargs["chunks_per_batch"], kwargs["data_per_batch"]) == (7, 3)


@pytest.mark.parametrize(
    "form",
    [
        {"processing_mode": "sequential", "data_per_batch": "20"},
    ],
)
def test_http_remember_conflict_is_400_before_anything_is_stored(remember_http, form):
    response = _remember_post(remember_http, **form)

    assert response.status_code == 400, response.text
    assert "cannot be combined" in response.text
    remember_http.stub.assert_not_awaited()


@pytest.mark.parametrize("form", [{"data_per_batch": "0"}, {"chunks_per_batch": "-1"}])
def test_http_remember_non_positive_numeric_is_rejected(remember_http, form):
    # Bare router: FastAPI's 422. The real app answers 400 (real-app tests below).
    response = _remember_post(remember_http, **form)

    assert response.status_code == 422, response.text
    remember_http.stub.assert_not_awaited()


def test_http_remember_unknown_mode_is_rejected(remember_http):
    response = _remember_post(remember_http, processing_mode="serial")

    assert response.status_code == 422, response.text
    remember_http.stub.assert_not_awaited()


@pytest.mark.parametrize(
    "form",
    [
        {"processing_mode": "sequential", "session_id": "s1"},
        {"data_per_batch": "2", "session_id": "s1"},
        {"processing_mode": "sequential", "content_type": "skills"},
    ],
)
def test_http_remember_rejects_the_mode_on_paths_that_never_cognify(remember_http, form):
    response = _remember_post(remember_http, **form)

    assert response.status_code == 400, response.text
    assert "only apply to normal ingestion" in response.text
    remember_http.stub.assert_not_awaited()


# --- SDK remember(): routing -------------------------------------------------------------------


@pytest.fixture
def remember_pipeline(monkeypatch):
    seen = {"add": [], "cognify": []}

    async def fake_add(*args, **kwargs):
        seen["add"].append(kwargs)

    async def fake_cognify(*args, **kwargs):
        seen["cognify"].append(kwargs)
        return {}

    async def _noop_setup():
        return None

    monkeypatch.setattr("cognee.modules.engine.operations.setup.setup", _noop_setup)
    monkeypatch.setattr("cognee.api.v1.add.add", fake_add)
    monkeypatch.setattr("cognee.api.v1.cognify.cognify", fake_cognify)
    # Upstream remember() reserves its add/cognify runs and resolves the dataset
    # before calling add(); with a fake user that lookup would 404. Stub both so
    # these tests keep pinning only the processing_mode routing.
    async def _fake_reserve(*args, **kwargs):
        return SimpleNamespace(pipeline_run_id=uuid4())

    async def _fake_resolve_authorized(**kwargs):
        return kwargs["user"], SimpleNamespace(id=kwargs.get("dataset_id") or uuid4())

    monkeypatch.setattr(remember_module, "reserve_pipeline_run", _fake_reserve)
    monkeypatch.setattr(remember_module, "resolve_authorized_user_dataset", _fake_resolve_authorized)
    monkeypatch.setattr(
        "cognee.modules.migrations.startup.run_migrations_and_block", AsyncMock()
    )
    return seen


@pytest.mark.asyncio
async def test_remember_routes_processing_mode_to_cognify_only(remember_pipeline):
    await remember_module.remember(
        "note",
        dataset_id=uuid4(),
        user=SimpleNamespace(id=uuid4()),
        processing_mode="sequential",
        self_improvement=False,
    )

    assert "processing_mode" not in remember_pipeline["add"][0]
    assert remember_pipeline["cognify"][0]["processing_mode"] == "sequential"


@pytest.mark.asyncio
async def test_remember_data_per_batch_still_reaches_both_stages(remember_pipeline):
    await remember_module.remember(
        "note",
        dataset_id=uuid4(),
        user=SimpleNamespace(id=uuid4()),
        data_per_batch=3,
        self_improvement=False,
    )

    assert remember_pipeline["add"][0]["data_per_batch"] == 3
    assert remember_pipeline["cognify"][0]["data_per_batch"] == 3


@pytest.mark.asyncio
async def test_remember_conflict_fails_before_add_stores_anything(remember_pipeline):
    with pytest.raises(ValueError, match="cannot be combined"):
        await remember_module.remember(
            "note",
            dataset_id=uuid4(),
            user=SimpleNamespace(id=uuid4()),
            processing_mode="sequential",
            data_per_batch=3,
        )

    assert remember_pipeline["add"] == []
    assert remember_pipeline["cognify"] == []


@pytest.mark.asyncio
async def test_remember_rejects_the_mode_with_a_session(remember_pipeline):
    with pytest.raises(ValueError, match="not supported with session_id"):
        await remember_module.remember(
            "note",
            session_id="s1",
            user=SimpleNamespace(id=uuid4()),
            processing_mode="sequential",
        )

    assert remember_pipeline["add"] == []


@pytest.mark.asyncio
async def test_remember_without_a_mode_does_not_invent_one(remember_pipeline):
    await remember_module.remember(
        "note", dataset_id=uuid4(), user=SimpleNamespace(id=uuid4()), self_improvement=False
    )

    assert "processing_mode" not in remember_pipeline["cognify"][0]
    assert remember_pipeline["cognify"][0]["chunks_per_batch"] == 36


# --- CLI ----------------------------------------------------------------------------------------


def _cli_args(command_cls, argv):
    import argparse

    parser = argparse.ArgumentParser()
    command_cls().configure_parser(parser)
    return parser.parse_args(argv)


@pytest.mark.parametrize(
    "module,cls,extra",
    [
        ("cognee.cli.commands.cognify_command", "CognifyCommand", []),
        ("cognee.cli.commands.remember_command", "RememberCommand", ["some text"]),
    ],
)
def test_cli_exposes_processing_mode_and_data_per_batch(module, cls, extra):
    command = getattr(importlib.import_module(module), cls)

    args = _cli_args(command, ["--processing-mode", "sequential", "--data-per-batch", "1", *extra])

    assert args.processing_mode == "sequential"
    assert args.data_per_batch == 1
    assert _cli_args(command, extra).processing_mode is None


@pytest.mark.parametrize(
    "module,cls,extra",
    [
        ("cognee.cli.commands.cognify_command", "CognifyCommand", []),
        ("cognee.cli.commands.remember_command", "RememberCommand", ["some text"]),
    ],
)
@pytest.mark.parametrize(
    "bad",
    [["--processing-mode", "serial"], ["--data-per-batch", "0"], ["--chunks-per-batch", "-2"]],
)
def test_cli_rejects_bad_values_at_parse_time(module, cls, extra, bad):
    command = getattr(importlib.import_module(module), cls)

    with pytest.raises(SystemExit):
        _cli_args(command, [*bad, *extra])


def test_cli_remote_dispatch_forwards_the_new_controls():
    from cognee.cli import api_dispatch

    client = SimpleNamespace(cognify=lambda **kw: kw, remember=lambda **kw: kw)
    cognify_args = SimpleNamespace(
        datasets=["ds"],
        background=False,
        chunks_per_batch=None,
        data_per_batch=1,
        processing_mode="sequential",
    )
    sent = {}
    client.cognify = lambda **kw: sent.update(kw) or {}

    api_dispatch._dispatch_cognify(client, cognify_args)

    assert sent["processing_mode"] == "sequential"
    assert sent["data_per_batch"] == 1


def test_cli_api_client_sends_the_new_fields():
    from cognee.cli.api_client import CogneeApiClient

    posted = {}

    class _Http:
        def post(self, url, json=None, data=None, files=None):
            posted.update(json or {})
            posted.update(data or {})
            return SimpleNamespace(
                raise_for_status=lambda: None, status_code=200, json=dict, text=""
            )

    client = CogneeApiClient.__new__(CogneeApiClient)
    client._get_client = lambda: _Http()
    client._url = lambda path: path
    client._raise_for_status = lambda response: None

    client.cognify(datasets=["ds"], data_per_batch=1, processing_mode="sequential")
    assert (posted["data_per_batch"], posted["processing_mode"]) == (1, "sequential")

    posted.clear()
    client.remember(["text"], "ds", data_per_batch=2, processing_mode="parallel")
    assert (posted["data_per_batch"], posted["processing_mode"]) == ("2", "parallel")

    posted.clear()
    client.cognify(datasets=["ds"])
    assert "processing_mode" not in posted and "data_per_batch" not in posted


# keep the patch import used (patch is part of this module's toolbox for future cases)
_ = patch


# --- the real server's status codes -------------------------------------------------------
#
# The routers above are tested on a bare FastAPI app, where a pydantic validation error is a
# 422. The real application registers a global handler that reports every request validation
# error as 400 (cognee/api/client.py), so a deployed /cognify answers 400. Pin that contract
# against the full app, with a stubbed cognify so nothing runs.


@pytest.fixture
def real_app_client(monkeypatch):
    from cognee.api.client import app

    app.dependency_overrides[get_authenticated_user] = lambda: MOCK_USER
    stub = AsyncMock(return_value={})
    monkeypatch.setattr("cognee.api.v1.cognify.cognify", stub)
    yield SimpleNamespace(client=TestClient(app, raise_server_exceptions=False), stub=stub)
    app.dependency_overrides.pop(get_authenticated_user, None)


@pytest.mark.parametrize(
    "body",
    [
        {"processing_mode": "sequential", "data_per_batch": 20},
        {"processing_mode": "serial"},
        {"data_per_batch": 0},
    ],
)
def test_real_app_reports_cognify_validation_errors_as_400_before_work(real_app_client, body):
    response = real_app_client.client.post(
        "/api/v1/cognify", json={"dataset_ids": [str(uuid4())], **body}
    )

    assert response.status_code == 400, response.text
    real_app_client.stub.assert_not_awaited()


def test_real_app_conflict_message_names_the_offending_value(real_app_client):
    response = real_app_client.client.post(
        "/api/v1/cognify",
        json={
            "dataset_ids": [str(uuid4())],
            "processing_mode": "sequential",
            "data_per_batch": 20,
        },
    )

    assert response.status_code == 400
    assert "data_per_batch=20" in response.text


@pytest.fixture
def real_app_remember(monkeypatch):
    from cognee.api.client import app

    app.dependency_overrides[get_authenticated_user] = lambda: MOCK_USER
    result = SimpleNamespace(status="completed", to_dict=lambda: {"status": "completed"})
    stub = AsyncMock(return_value=result)
    monkeypatch.setattr(importlib.import_module("cognee.api.v1.remember"), "remember", stub)
    yield SimpleNamespace(client=TestClient(app, raise_server_exceptions=False), stub=stub)
    app.dependency_overrides.pop(get_authenticated_user, None)


@pytest.mark.parametrize(
    "form",
    [
        {"processing_mode": "sequential", "data_per_batch": "20"},
        {"processing_mode": "serial"},
        {"data_per_batch": "0"},
        {"chunks_per_batch": "-1"},
    ],
)
def test_real_app_answers_remember_mistakes_with_400_before_anything_is_stored(
    real_app_remember, form
):
    # Same mistake, same code as /cognify: 400 on both endpoints.
    response = real_app_remember.client.post(
        "/api/v1/remember",
        data={"datasetName": "docs", **form},
        files={"data": ("x.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 400, response.text
    real_app_remember.stub.assert_not_awaited()
