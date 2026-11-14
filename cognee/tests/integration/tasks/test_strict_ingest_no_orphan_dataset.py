"""FR-0019: a refused strict-ingest request must leave no dataset behind.

Drives the real add/remember routers against isolated local stores (no LLM, no
network): refused requests are compared by dataset list before and after, and the
accepted controls prove the same stack does create a dataset when nothing is refused.
"""

import pathlib
from types import SimpleNamespace

import pytest
import pytest_asyncio
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import cognee
from cognee.api.v1.add.routers.get_add_router import get_add_router
from cognee.api.v1.remember.routers.get_remember_router import get_remember_router
from cognee.context_global_variables import graph_db_config, vector_db_config
from cognee.exceptions import CogneeApiError
from cognee.infrastructure.files.utils.local_path_safety import (
    ALLOWED_LOCAL_FILE_ROOTS_ENV,
    STRICT_INGEST_PATHS_ENV,
)
from cognee.modules.data.methods import get_datasets
from cognee.modules.engine.operations.setup import setup as engine_setup
from cognee.modules.users.methods import get_authenticated_user, get_default_user


@pytest_asyncio.fixture
async def stack(tmp_path, monkeypatch):
    pytest.importorskip("ladybug")

    monkeypatch.setenv("COGNEE_SKIP_CONNECTION_TEST", "true")
    monkeypatch.setenv("MOCK_EMBEDDING", "true")
    monkeypatch.setenv("ENABLE_BACKEND_ACCESS_CONTROL", "false")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # no global .cogneeignore
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "databases"))
    sources = tmp_path / "sources"
    sources.mkdir()
    monkeypatch.setenv(ALLOWED_LOCAL_FILE_ROOTS_ENV, str(sources))

    from cognee.infrastructure.databases.graph.get_graph_engine import _create_graph_engine
    from cognee.infrastructure.databases.relational.create_relational_engine import (
        create_relational_engine,
    )
    from cognee.infrastructure.databases.vector.create_vector_engine import _create_vector_engine

    _create_graph_engine.cache_clear()
    _create_vector_engine.cache_clear()
    create_relational_engine.cache_clear()
    graph_db_config.set(None)
    vector_db_config.set(None)

    cognee.config.set_relational_db_config({"db_provider": "sqlite"})
    cognee.config.system_root_directory(str(tmp_path / "system"))
    cognee.config.data_root_directory(str(tmp_path / "data"))
    cognee.config.set_vector_db_url(str(tmp_path / "system" / "databases" / "cognee.lancedb"))

    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)
    await engine_setup()
    user = await get_default_user()

    app = FastAPI()
    app.include_router(get_add_router(), prefix="/api/v1/add")
    app.include_router(get_remember_router(), prefix="/api/v1/remember")

    @app.exception_handler(CogneeApiError)
    async def cognee_error(_request, exc):  # same mapping as cognee/api/client.py
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    async def override_user():
        return user

    app.dependency_overrides[get_authenticated_user] = override_user
    yield SimpleNamespace(
        client=TestClient(app),
        user=user,
        sources=pathlib.Path(sources),
        managed_root=tmp_path / "system",
    )

    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)


async def dataset_names(stack) -> set[str]:
    return {dataset.name for dataset in await get_datasets(stack.user.id)}


def strict(monkeypatch, value: bool = True):
    monkeypatch.setenv(STRICT_INGEST_PATHS_ENV, "true" if value else "false")


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["add", "remember"])
@pytest.mark.parametrize(
    "filename", [".env", ".env.local", "id_rsa.pem", "aws_credentials.json", "../../.env"]
)
async def test_strict_denied_upload_is_400_and_creates_no_dataset(
    stack, monkeypatch, endpoint, filename
):
    strict(monkeypatch)
    before = await dataset_names(stack)

    response = stack.client.post(
        f"/api/v1/{endpoint}",
        files=[("data", (filename, b"SECRET=1", "text/plain"))],
        data={"datasetName": "orphan_probe"},
    )

    assert response.status_code == 400, response.text
    assert "denied by ingest rules" in response.text
    assert "SECRET=1" not in response.text
    assert await dataset_names(stack) == before
    assert "orphan_probe" not in await dataset_names(stack)


def refused_raw_data(stack) -> dict[str, str]:
    """One path-shaped raw_data entry per refusal class named in FR-0019."""
    (stack.sources / ".env").write_text("SECRET=1", encoding="utf-8")
    return {
        "outside-roots": "/etc/hostname",
        "managed-cognee-root": str(stack.managed_root),
        "missing-file": str(stack.sources / "missing.md"),
        "denied-named-file": str(stack.sources / ".env"),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["add", "remember"])
@pytest.mark.parametrize(
    "refusal", ["outside-roots", "managed-cognee-root", "missing-file", "denied-named-file"]
)
async def test_strict_refused_path_is_400_and_creates_no_dataset(
    stack, monkeypatch, endpoint, refusal
):
    strict(monkeypatch)
    raw_entry = refused_raw_data(stack)[refusal]
    before = await dataset_names(stack)

    response = stack.client.post(
        f"/api/v1/{endpoint}",
        data={"datasetName": "orphan_probe", "raw_data": [raw_entry]},
    )

    assert response.status_code == 400, response.text
    assert await dataset_names(stack) == before


@pytest.mark.asyncio
async def test_strict_mixed_request_is_refused_atomically(stack, monkeypatch):
    strict(monkeypatch)
    safe = stack.sources / "notes.md"
    safe.write_text("hello", encoding="utf-8")
    before = await dataset_names(stack)

    response = stack.client.post(
        "/api/v1/remember",
        files=[
            ("data", ("notes.md", b"hello", "text/plain")),
            ("data", (".env", b"S=1", "text/plain")),
        ],
        data={"datasetName": "orphan_probe", "raw_data": [str(safe)]},
    )

    assert response.status_code == 400, response.text
    assert await dataset_names(stack) == before


@pytest.mark.asyncio
async def test_strict_code_remember_with_disallowed_repo_creates_no_dataset(stack, monkeypatch):
    strict(monkeypatch)
    before = await dataset_names(stack)

    response = stack.client.post(
        "/api/v1/remember",
        data={"datasetName": "orphan_probe", "content_type": "code", "raw_data": ["/etc"]},
    )

    assert response.status_code == 400, response.text
    assert await dataset_names(stack) == before


@pytest.mark.asyncio
async def test_strict_safe_upload_is_accepted_and_creates_the_dataset(stack, monkeypatch):
    strict(monkeypatch)

    response = stack.client.post(
        "/api/v1/add",
        files=[("data", ("notes.md", b"# hello", "text/plain"))],
        data={"datasetName": "safe_probe"},
    )

    assert response.status_code == 200, response.text
    assert "safe_probe" in await dataset_names(stack)


@pytest.mark.asyncio
async def test_non_strict_denied_upload_is_still_accepted(stack, monkeypatch):
    strict(monkeypatch, False)

    response = stack.client.post(
        "/api/v1/add",
        files=[("data", (".env", b"SECRET=1", "text/plain"))],
        data={"datasetName": "compat_probe"},
    )

    assert response.status_code == 200, response.text
    assert "compat_probe" in await dataset_names(stack)


@pytest.mark.asyncio
async def test_non_strict_remember_still_creates_the_dataset_and_ingests(stack, monkeypatch):
    """Non-strict remember keeps today's behaviour (cognify is stubbed: no LLM in this suite)."""
    from unittest.mock import AsyncMock, patch

    strict(monkeypatch, False)
    with (
        patch("cognee.api.v1.cognify.cognify", new=AsyncMock(return_value={})),
        patch("cognee.api.v1.improve.improve", new=AsyncMock()),
    ):
        response = stack.client.post(
            "/api/v1/remember",
            files=[("data", (".env", b"SECRET=1", "text/plain"))],
            data={"datasetName": "compat_remember", "self_improvement": "false"},
        )

    assert response.status_code == 200, response.text
    assert "compat_remember" in await dataset_names(stack)


@pytest.mark.asyncio
async def test_strict_code_remember_with_remote_git_url_is_not_preflight_refused(
    stack, monkeypatch
):
    """A remote git URL is not a local path: it passes the preflight and follows the existing path."""
    from unittest.mock import AsyncMock, patch

    from cognee.tasks.code_graph.resolve_repo import CodeRepositoryError

    strict(monkeypatch)
    with patch(
        "cognee.tasks.code_graph.resolve_repo.resolve_repo_source",
        new=AsyncMock(side_effect=CodeRepositoryError(message="stubbed: no network in tests")),
    ):
        response = stack.client.post(
            "/api/v1/remember",
            data={
                "datasetName": "remote_repo_probe",
                "content_type": "code",
                "raw_data": ["https://github.com/org/repo"],
            },
        )

    # The preflight did not refuse (not 400) and the existing route ran: the dataset was
    # resolved and the stubbed clone failure is reported on the item, as before.
    assert response.status_code != 400, response.text
    assert "remote_repo_probe" in await dataset_names(stack)
