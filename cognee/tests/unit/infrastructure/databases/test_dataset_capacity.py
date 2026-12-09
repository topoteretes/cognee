"""CLO-1871: provider capacity is an actionable pre-run refusal, not a 500."""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from sqlalchemy.exc import InternalError, OperationalError

from cognee.infrastructure.databases.exceptions.exceptions import DatasetDatabaseLimitError
from cognee.infrastructure.databases.postgres import admin

preflight = importlib.import_module(
    "cognee.infrastructure.databases.utils.preflight_dataset_storage"
)
registry = importlib.import_module(
    "cognee.infrastructure.databases.utils.get_or_create_dataset_database"
)
pipeline = importlib.import_module("cognee.modules.pipelines.operations.pipeline")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message,expected",
    [
        (
            'Received HTTP code 422 from control plane: {"error":"databases limit exceeded"}',
            DatasetDatabaseLimitError,
        ),
        ("permission denied to create database", InternalError),
        ("connection was closed", InternalError),
    ],
)
async def test_create_maps_only_the_observed_provider_limit(monkeypatch, message, expected):
    connection = AsyncMock()
    connection.execution_options.return_value = connection

    async def execute(statement, *args):
        if isinstance(statement, admin.CreateDatabase):
            raise InternalError("CREATE DATABASE", {}, Exception(message))
        return MagicMock(scalar=lambda: None)

    connection.execute.side_effect = execute
    engine = MagicMock(connect=AsyncMock(return_value=connection), dispose=AsyncMock())
    monkeypatch.setattr(admin, "create_async_engine", lambda *a, **k: engine)
    with pytest.raises(expected) as raised:
        await admin.create_pg_database_if_not_exists("tenant", "host", 5432, "user", "secret")
    if expected is DatasetDatabaseLimitError:
        assert raised.value.status_code == 409
        assert "existing dataset" in raised.value.remediation
        assert "secret" not in str(raised.value)
    assert any("pg_advisory_unlock" in str(c.args[0]) for c in connection.execute.call_args_list)
    connection.close.assert_awaited_once()
    engine.dispose.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_physical_create_never_inserts_registry_row(monkeypatch):
    engine = MagicMock()
    monkeypatch.setattr(registry, "get_relational_engine", lambda: engine)
    monkeypatch.setattr(
        registry, "get_unique_dataset_id", AsyncMock(side_effect=lambda value, owner: value)
    )
    monkeypatch.setattr(registry, "_existing_dataset_database", AsyncMock(return_value=None))
    monkeypatch.setattr(registry, "_get_graph_db_info", AsyncMock(return_value={}))
    monkeypatch.setattr(
        registry, "_get_vector_db_info", AsyncMock(side_effect=DatasetDatabaseLimitError())
    )
    with pytest.raises(DatasetDatabaseLimitError):
        await registry.get_or_create_dataset_database(uuid4(), SimpleNamespace(id=uuid4()))
    engine.get_async_session.assert_not_called()


@pytest.fixture
def pg_storage(monkeypatch):
    dataset = SimpleNamespace(id=uuid4(), owner_id=uuid4())
    row = SimpleNamespace(
        graph_dataset_database_handler="postgres_graph",
        vector_dataset_database_handler="pgvector",
        graph_database_name=str(dataset.id),
        vector_database_name=str(dataset.id),
        graph_database_connection_info={
            "graph_database_host": "stored-host",
            "graph_database_port": 5432,
            "graph_database_username": "owner",
            "graph_database_password": "secret",
        },
        vector_database_connection_info={
            "host": "stored-host",
            "port": 5432,
            "username": "owner",
            "password": "secret",
        },
    )
    monkeypatch.setattr(
        "cognee.context_global_variables.backend_access_control_enabled", lambda: True
    )
    monkeypatch.setattr(
        preflight,
        "get_graph_config",
        lambda: SimpleNamespace(graph_dataset_database_handler="postgres_graph"),
    )
    monkeypatch.setattr(
        preflight,
        "get_vectordb_config",
        lambda: SimpleNamespace(vector_dataset_database_handler="pgvector"),
    )
    monkeypatch.setattr(
        preflight, "get_user", AsyncMock(return_value=SimpleNamespace(id=dataset.owner_id))
    )
    monkeypatch.setattr(preflight, "get_or_create_dataset_database", AsyncMock(return_value=row))
    monkeypatch.setattr(
        preflight, "resolve_dataset_database_connection_info", AsyncMock(return_value=row)
    )
    create = AsyncMock(return_value=False)
    monkeypatch.setattr(preflight, "create_pg_database_if_not_exists", create)
    return dataset, row, create


@pytest.mark.asyncio
async def test_shared_graph_vector_database_checked_once_with_stored_location(pg_storage):
    dataset, _row, create = pg_storage
    await preflight.preflight_dataset_storage(dataset)
    create.assert_awaited_once_with(str(dataset.id), "stored-host", 5432, "owner", "secret")
    preflight.get_user.assert_awaited_once_with(dataset.owner_id)


@pytest.mark.asyncio
async def test_recreated_database_evicts_only_its_cached_adapters(pg_storage):
    dataset, _row, create = pg_storage
    create.return_value = True
    with (
        patch.object(
            importlib.import_module("cognee.infrastructure.databases.graph.get_graph_engine"),
            "graph_engine_cache",
        ) as graph,
        patch.object(
            importlib.import_module("cognee.infrastructure.databases.vector.create_vector_engine"),
            "vector_engine_cache",
        ) as vector,
    ):
        await preflight.preflight_dataset_storage(dataset)
    graph.evict_for_database.assert_called_once_with(str(dataset.id))
    vector.evict_for_database.assert_called_once_with(str(dataset.id))


@pytest.mark.asyncio
async def test_non_postgres_and_shared_schema_do_not_check_database_capacity(
    pg_storage, monkeypatch
):
    dataset, _row, create = pg_storage
    monkeypatch.setattr(
        preflight,
        "get_graph_config",
        lambda: SimpleNamespace(graph_dataset_database_handler="postgres_graph_shared"),
    )
    monkeypatch.setattr(
        preflight,
        "get_vectordb_config",
        lambda: SimpleNamespace(vector_dataset_database_handler="pgvector_shared"),
    )
    await preflight.preflight_dataset_storage(dataset)
    create.assert_not_awaited()
    preflight.get_or_create_dataset_database.assert_not_awaited()


@pytest.mark.asyncio
async def test_capacity_failure_precedes_run_start_and_dataset_payload_read(
    pg_storage, monkeypatch
):
    dataset, _row, create = pg_storage
    create.side_effect = DatasetDatabaseLimitError()
    monkeypatch.setattr(
        pipeline, "get_dataset_data", AsyncMock(side_effect=AssertionError("payload read"))
    )
    monkeypatch.setattr(pipeline, "run_tasks", MagicMock(side_effect=AssertionError("run started")))
    # The outer pipeline already authorizes. Take the normal per-dataset path.
    source = pipeline.run_pipeline_per_dataset(
        dataset=dataset, user=SimpleNamespace(id=uuid4()), tasks=[]
    )
    with pytest.raises(DatasetDatabaseLimitError):
        await anext(source)
    pipeline.run_tasks.assert_not_called()
    pipeline.get_dataset_data.assert_not_awaited()


@pytest.mark.parametrize("operation", ["add", "cognify"])
def test_capacity_error_survives_http_router(monkeypatch, operation):
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

    from cognee.exceptions import CogneeApiError
    from cognee.modules.users.methods import get_authenticated_user

    app = FastAPI()
    module = importlib.import_module(f"cognee.api.v1.{operation}.routers.get_{operation}_router")
    package = importlib.import_module(f"cognee.api.v1.{operation}")
    app.include_router(getattr(module, f"get_{operation}_router")(), prefix=f"/{operation}")
    app.dependency_overrides[get_authenticated_user] = lambda: SimpleNamespace(
        id=uuid4(), tenant_id=uuid4(), email="test@example.com", is_active=True
    )

    @app.exception_handler(CogneeApiError)
    async def handler(request, exc):
        return JSONResponse(status_code=exc.status_code, content={"error": exc.message})

    monkeypatch.setattr(package, operation, AsyncMock(side_effect=DatasetDatabaseLimitError()))
    with TestClient(app) as client:
        response = (
            client.post(
                "/add",
                files={"data": ("test.txt", b"test", "text/plain")},
                data={"datasetName": "test"},
            )
            if operation == "add"
            else client.post("/cognify", json={"datasets": ["test"], "run_in_background": True})
        )
    assert response.status_code == 409
    assert "database limit" in response.json()["error"]
