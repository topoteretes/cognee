"""``codegraph_config`` over HTTP: a JSON form field on add and remember, a body field on cognify.

The routes hand the validated dict to the SDK call unchanged. A call that
declares its repositories (``treat_as_repository``) takes them in ``raw_data``,
as ``content_type="code"`` does on the remember route.
"""

import importlib
import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from cognee.api.v1.add.routers.get_add_router import get_add_router
from cognee.api.v1.cognify.routers.get_cognify_router import get_cognify_router
from cognee.api.v1.remember.routers.get_remember_router import get_remember_router
from cognee.exceptions import CogneeApiError
from cognee.modules.pipelines.models.PipelineRunInfo import PipelineRunCompleted
from cognee.modules.users.methods import get_authenticated_user

pytestmark = pytest.mark.usefixtures("stub_dataset_context")

add_pkg = importlib.import_module("cognee.api.v1.add")
cognify_pkg = importlib.import_module("cognee.api.v1.cognify")
remember_pkg = importlib.import_module("cognee.api.v1.remember")

REPO = "git@github.com:org/repo.git"
CODE_ONLY = {"treat_as_repository": True, "include_documents": False}
UPLOAD = ("data", ("notes.txt", b"notes", "text/plain"))


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(get_add_router(), prefix="/api/v1/add")
    app.include_router(get_cognify_router(), prefix="/api/v1/cognify")
    app.include_router(get_remember_router(), prefix="/api/v1/remember")
    app.dependency_overrides[get_authenticated_user] = lambda: SimpleNamespace(
        id=str(uuid.uuid4()), email="t@example.com", is_active=True, tenant_id=str(uuid.uuid4())
    )
    return TestClient(app)


def _run():
    return PipelineRunCompleted(
        pipeline_run_id=uuid.uuid4(), dataset_id=uuid.uuid4(), dataset_name="repos"
    )


def _remembered():
    return SimpleNamespace(status="completed", to_dict=lambda: {"status": "completed"})


def _form(config, **fields):
    return {"datasetName": "repos", "codegraph_config": json.dumps(config), **fields}


# ── add ─────────────────────────────────────────────────────────────────────


def test_add_hands_the_config_and_the_declared_specs_to_add(client):
    with patch.object(add_pkg, "add", new_callable=AsyncMock, return_value=_run()) as add:
        response = client.post("/api/v1/add", data=_form(CODE_ONLY, raw_data=[REPO]))

    assert response.status_code == 200, response.text
    assert add.call_args.args[0] == [REPO]
    assert add.call_args.kwargs["codegraph_config"] == CODE_ONLY


def test_add_without_the_field_passes_no_config(client):
    with patch.object(add_pkg, "add", new_callable=AsyncMock, return_value=_run()) as add:
        client.post("/api/v1/add", data={"datasetName": "repos", "raw_data": ["a note"]})
        # Swagger UI submits an untouched field as "".
        client.post(
            "/api/v1/add",
            data={"datasetName": "repos", "raw_data": ["a note"], "codegraph_config": ""},
        )

    assert all("codegraph_config" not in call.kwargs for call in add.call_args_list)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("{not json", "not valid JSON"),
        ('["include_documents"]', "must be a dict"),
        ('{"depth": 1}', "Unknown codegraph_config keys"),
        ('{"include_documents": "false"}', "must be a bool"),
        ('{"extract_first_lessons": "true"}', "must be a bool"),
        ('{"branch": "-x"}', "Invalid branch name"),
    ],
)
@pytest.mark.parametrize("route", ["/api/v1/add", "/api/v1/remember"])
def test_an_invalid_config_is_a_400_before_anything_runs(client, route, value, message):
    with (
        patch.object(add_pkg, "add", new_callable=AsyncMock) as add,
        patch.object(remember_pkg, "remember", new_callable=AsyncMock) as remember,
    ):
        response = client.post(
            route, data={"datasetName": "repos", "raw_data": [REPO], "codegraph_config": value}
        )

    assert response.status_code == 400, response.text
    assert message in response.json()["detail"]
    add.assert_not_called()
    remember.assert_not_called()


def test_add_takes_declared_repositories_as_specs_not_uploads(client):
    with patch.object(add_pkg, "add", new_callable=AsyncMock) as add:
        response = client.post(
            "/api/v1/add", data=_form(CODE_ONLY, raw_data=[REPO]), files=[UPLOAD]
        )

    assert response.status_code == 400, response.text
    assert "'treat_as_repository' takes repository paths or git URLs" in response.json()["detail"]
    add.assert_not_called()


def _labelled_specs(call) -> list:
    return [(item.data, item.label, item.external_metadata) for item in call]


LABELLED = {
    "raw_data": [REPO, "https://github.com/org/other"],
    "labels": '["payments", ""]',
    "external_metadata": '[{"owner": "team-a"}, {"owner": "team-b"}]',
}
EXPECTED = [
    (REPO, "payments", {"owner": "team-a"}),
    ("https://github.com/org/other", None, {"owner": "team-b"}),
]


def test_add_pairs_labels_and_metadata_with_declared_repositories(client):
    """Each spec carries its own pair; add() gives it to every record the repository produces."""
    with patch.object(add_pkg, "add", new_callable=AsyncMock, return_value=_run()) as add:
        response = client.post("/api/v1/add", data=_form(CODE_ONLY, **LABELLED))

    assert response.status_code == 200, response.text
    assert _labelled_specs(add.call_args.args[0]) == EXPECTED


@pytest.mark.parametrize(
    "fields",
    [
        {"codegraph_config": json.dumps(CODE_ONLY)},
        {"content_type": "code"},
    ],
    ids=["treat_as_repository", "content_type_code"],
)
def test_remember_pairs_labels_and_metadata_with_declared_repositories(client, fields):
    with patch.object(
        remember_pkg, "remember", new_callable=AsyncMock, return_value=_remembered()
    ) as remember:
        response = client.post(
            "/api/v1/remember", data={"datasetName": "repos", **fields, **LABELLED}
        )

    assert response.status_code == 200, response.text
    assert _labelled_specs(remember.call_args.args[0]) == EXPECTED


def test_remember_still_needs_one_label_per_declared_repository(client):
    """A partial list is ambiguous. The error is a 400 under the app's global handler,
    which this test app does not install."""
    from cognee.tasks.ingestion.exceptions import LabelCountMismatchError

    with (
        patch.object(remember_pkg, "remember", new_callable=AsyncMock) as remember,
        pytest.raises(LabelCountMismatchError),
    ):
        client.post(
            "/api/v1/remember",
            data=_form(CODE_ONLY, raw_data=[REPO, REPO + "2"], labels='["only-one"]'),
        )

    remember.assert_not_called()


# ── remember ────────────────────────────────────────────────────────────────


def test_remember_hands_the_config_and_the_declared_specs_to_remember(client):
    with patch.object(
        remember_pkg, "remember", new_callable=AsyncMock, return_value=_remembered()
    ) as remember:
        response = client.post("/api/v1/remember", data=_form(CODE_ONLY, raw_data=[REPO]))

    assert response.status_code == 200, response.text
    assert remember.call_args.args[0] == [REPO]
    assert remember.call_args.kwargs["codegraph_config"] == CODE_ONLY
    assert remember.call_args.kwargs["content_type"] is None
    assert "index_vectors" not in remember.call_args.kwargs


@pytest.mark.parametrize("route", ["/api/v1/add", "/api/v1/remember"])
def test_a_branch_in_the_config_reaches_the_sdk_call(client, route):
    config = {"treat_as_repository": True, "branch": "dev"}
    with (
        patch.object(add_pkg, "add", new_callable=AsyncMock, return_value=_run()) as add,
        patch.object(
            remember_pkg, "remember", new_callable=AsyncMock, return_value=_remembered()
        ) as remember,
    ):
        response = client.post(route, data=_form(config, raw_data=[REPO]))

    assert response.status_code == 200, response.text
    call = add.call_args if route.endswith("add") else remember.call_args
    assert call.args[0] == [REPO]
    assert call.kwargs["codegraph_config"] == config


@pytest.mark.parametrize("with_remote", [False, True], ids=["local", "remote-and-local"])
def test_a_branch_for_a_local_path_is_a_400(client, monkeypatch, tmp_path, with_remote):
    """The real route and remember(): refused before the first add, remote spec included.

    The route passes raise_on_error=False, which isolates per-repository failures.
    """
    code_repo = importlib.import_module("cognee.tasks.code_graph.code_repo")
    # A local server opens the server-path gate; the branch check comes after it.
    monkeypatch.setattr(code_repo, "require_access_for_declared_repositories", lambda specs: None)
    add = AsyncMock()
    monkeypatch.setattr(add_pkg, "add", add)

    @client.app.exception_handler(CogneeApiError)  # as the app's global handler does
    async def handler(_request, exc):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    config = {"treat_as_repository": True, "branch": "dev"}
    specs = [REPO, str(tmp_path)] if with_remote else [str(tmp_path)]
    response = client.post("/api/v1/remember", data=_form(config, raw_data=specs))

    assert response.status_code == 400, response.text
    assert "only supported for remote repositories" in response.json()["detail"]
    add.assert_not_awaited()  # nothing stored or cloned, the remote spec included


def test_remember_keeps_normal_ingestion_for_a_config_that_declares_nothing(client):
    """include_documents alone leaves detection to add(): uploads and text still go in."""
    with patch.object(
        remember_pkg, "remember", new_callable=AsyncMock, return_value=_remembered()
    ) as remember:
        response = client.post(
            "/api/v1/remember",
            data=_form({"include_documents": False}, raw_data=["https://github.com/org/repo"]),
            files=[UPLOAD],
        )

    assert response.status_code == 200, response.text
    assert len(remember.call_args.args[0]) == 2
    assert remember.call_args.kwargs["codegraph_config"] == {"include_documents": False}


@pytest.mark.parametrize(
    ("fields", "files", "message"),
    [
        ({"raw_data": [REPO]}, [UPLOAD], "'treat_as_repository' does not accept file uploads"),
        ({}, None, "'treat_as_repository' requires at least one repository path"),
        ({"raw_data": [REPO], "session_id": "s1"}, None, "only supported for normal ingestion"),
        ({"raw_data": [REPO], "content_type": "skills"}, None, "only supported for normal"),
    ],
    ids=["upload", "no specs", "session", "skills"],
)
def test_remember_refuses_what_declared_repositories_cannot_take(client, fields, files, message):
    with patch.object(remember_pkg, "remember", new_callable=AsyncMock) as remember:
        response = client.post("/api/v1/remember", data=_form(CODE_ONLY, **fields), files=files)

    assert response.status_code == 400, response.text
    assert message in response.json()["detail"]
    remember.assert_not_called()


def test_the_code_content_type_still_reaches_remember_as_itself(client):
    """The deprecated spelling is read as its config by remember(), in one place."""
    with patch.object(
        remember_pkg, "remember", new_callable=AsyncMock, return_value=_remembered()
    ) as remember:
        response = client.post(
            "/api/v1/remember",
            data={
                "datasetName": "repos",
                "content_type": "code",
                "raw_data": [REPO],
                "index_vectors": "true",
                "codegraph_config": json.dumps({"batch_size": 500}),
            },
        )

    assert response.status_code == 200, response.text
    assert remember.call_args.args[0] == [REPO]
    assert remember.call_args.kwargs["content_type"] == "code"
    assert remember.call_args.kwargs["index_vectors"] is True
    assert remember.call_args.kwargs["codegraph_config"] == {"batch_size": 500}


def test_an_omitted_index_vectors_does_not_contradict_the_config(client):
    """Read as False it would conflict with a config that sets the key."""
    with patch.object(
        remember_pkg, "remember", new_callable=AsyncMock, return_value=_remembered()
    ) as remember:
        response = client.post(
            "/api/v1/remember",
            data={
                "datasetName": "repos",
                "content_type": "code",
                "raw_data": [REPO],
                "codegraph_config": json.dumps({"index_vectors": True}),
            },
        )

    assert response.status_code == 200, response.text
    assert "index_vectors" not in remember.call_args.kwargs
    assert remember.call_args.kwargs["codegraph_config"] == {"index_vectors": True}


# ── the clone token ─────────────────────────────────────────────────────────


@pytest.fixture
def echoing_client(client):
    """The routes behind the handler that echoes a rejected request back."""
    from fastapi.exceptions import RequestValidationError

    from cognee.api.client import request_validation_exception_handler

    client.app.add_exception_handler(RequestValidationError, request_validation_exception_handler)
    return client


@pytest.mark.parametrize("route", ["add", "remember"])
def test_a_rejected_form_is_echoed_without_the_clone_token(echoing_client, route):
    response = echoing_client.post(
        f"/api/v1/{route}",
        data={
            "datasetName": "repos",
            "raw_data": [REPO],
            "run_in_background": "not-a-bool",
            "codegraph_config": json.dumps({"repo_credentials": "s3cret-token"}),
        },
    )

    assert response.status_code == 400, response.text
    assert "s3cret-token" not in response.text
    assert json.loads(response.json()["body"]["codegraph_config"]) == {
        "repo_credentials": "[redacted]"
    }


@pytest.mark.parametrize("key", ["codegraph_config", "codegraphConfig"])
def test_a_rejected_cognify_body_is_echoed_without_the_clone_token(echoing_client, key):
    response = echoing_client.post(
        "/api/v1/cognify",
        json={"run_in_background": "not-a-bool", key: {"repo_credentials": "s3cret-token"}},
    )

    assert response.status_code == 400, response.text
    assert "s3cret-token" not in response.text
    assert response.json()["body"][key] == {"repo_credentials": "[redacted]"}


# ── cognify ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("key", ["codegraph_config", "codegraphConfig"])
def test_cognify_takes_the_config_in_its_body(client, key):
    with patch.object(cognify_pkg, "cognify", new_callable=AsyncMock, return_value={}) as cognify:
        response = client.post(
            "/api/v1/cognify", json={"datasets": ["repos"], key: {"index_vectors": True}}
        )

    assert response.status_code == 200, response.text
    assert cognify.call_args.kwargs["codegraph_config"] == {"index_vectors": True}


def test_cognify_rejects_an_invalid_config_and_passes_none_when_omitted(client):
    with patch.object(cognify_pkg, "cognify", new_callable=AsyncMock, return_value={}) as cognify:
        invalid = client.post(
            "/api/v1/cognify", json={"datasets": ["repos"], "codegraph_config": {"batch_size": 0}}
        )
        assert invalid.status_code == 400, invalid.text
        assert "must be >= 1" in invalid.json()["detail"]
        cognify.assert_not_called()

        assert client.post("/api/v1/cognify", json={"datasets": ["repos"]}).status_code == 200
    assert "codegraph_config" not in cognify.call_args.kwargs
