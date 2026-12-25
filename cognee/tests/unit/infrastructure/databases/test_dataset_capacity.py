"""CLO-1871: provider capacity is an actionable pre-run refusal, not a 500."""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from sqlalchemy.exc import InternalError, OperationalError

from cognee.infrastructure.databases.exceptions.exceptions import (
    DatasetDatabaseLimitError,
    DatasetStorageMissingError,
)
from cognee.infrastructure.databases.postgres import admin

preflight = importlib.import_module(
    "cognee.infrastructure.databases.utils.preflight_dataset_storage"
)
registry = importlib.import_module(
    "cognee.infrastructure.databases.utils.get_or_create_dataset_database"
)
pipeline = importlib.import_module("cognee.modules.pipelines.operations.pipeline")


class _PostgresError(Exception):
    def __init__(self, sqlstate: str, message: str):
        super().__init__(message)
        self.sqlstate = sqlstate


def _missing_tenant_or(maintenance_engine, *, wrapped=False):
    """An engine factory where the database ``tenant`` does not exist yet."""
    error = _PostgresError("3D000", "database does not exist")
    missing = MagicMock(
        connect=AsyncMock(side_effect=OperationalError("connect", {}, error) if wrapped else error),
        dispose=AsyncMock(),
    )
    return lambda url, **k: missing if url.database == "tenant" else maintenance_engine


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["tenant", "cognee.prod"])
async def test_an_existing_database_is_found_without_the_maintenance_database(monkeypatch, name):
    """A role that owns its database but may not CONNECT to 'postgres' (#7354)."""
    own = AsyncMock()
    own_engine = MagicMock(connect=AsyncMock(return_value=own), dispose=AsyncMock())
    urls = []

    def factory(url, **k):
        urls.append(url.database)
        if url.database == "postgres":
            raise AssertionError("the maintenance database was used")
        return own_engine

    monkeypatch.setattr(admin, "create_async_engine", factory)
    created = await admin.create_pg_database_if_not_exists(name, "host", 5432, "user", "secret")
    assert created is False
    assert urls == [name]
    own.close.assert_awaited_once()
    own_engine.dispose.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", [False, True])
async def test_a_missing_database_is_created_through_the_maintenance_database(monkeypatch, wrapped):
    connection = AsyncMock()
    connection.execution_options.return_value = connection
    connection.execute.return_value = MagicMock(scalar=lambda: None)
    engine = MagicMock(connect=AsyncMock(return_value=connection), dispose=AsyncMock())
    monkeypatch.setattr(admin, "create_async_engine", _missing_tenant_or(engine, wrapped=wrapped))
    created = await admin.create_pg_database_if_not_exists("tenant", "host", 5432, "user", "secret")
    assert created is True
    assert any(
        isinstance(c.args[0], admin.CreateDatabase) for c in connection.execute.call_args_list
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        OSError("network"),
        _PostgresError("42501", "permission denied for database"),
        OperationalError("connect", {}, _PostgresError("28P01", "password authentication failed")),
    ],
)
async def test_other_connection_errors_do_not_try_the_maintenance_database(monkeypatch, error):
    engine = MagicMock(connect=AsyncMock(side_effect=error), dispose=AsyncMock())
    factory = MagicMock(return_value=engine)
    monkeypatch.setattr(admin, "create_async_engine", factory)
    with pytest.raises(type(error)) as raised:
        await admin.create_pg_database_if_not_exists("tenant", "host", 5432, "user", "secret")
    assert raised.value is error
    factory.assert_called_once()
    engine.dispose.assert_awaited_once()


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
    monkeypatch.setattr(admin, "create_async_engine", _missing_tenant_or(engine))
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
    monkeypatch.setattr(preflight, "_existing_dataset_database", AsyncMock(return_value=None))
    monkeypatch.setattr(preflight, "get_or_create_dataset_database", AsyncMock(return_value=row))
    monkeypatch.setattr(
        preflight, "resolve_dataset_database_connection_info", AsyncMock(return_value=row)
    )
    check = AsyncMock()
    monkeypatch.setattr(preflight, "ensure_pg_database_exists", check)
    return dataset, row, check


@pytest.mark.asyncio
async def test_shared_graph_vector_database_checked_once_with_stored_location(pg_storage):
    dataset, _row, create = pg_storage
    await preflight.preflight_dataset_storage(dataset)
    create.assert_awaited_once_with(
        str(dataset.id), "stored-host", 5432, "owner", "secret", use_cache=True
    )
    preflight.get_user.assert_awaited_once_with(dataset.owner_id)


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
@pytest.mark.parametrize("error_type", [DatasetDatabaseLimitError, DatasetStorageMissingError])
async def test_storage_failure_precedes_run_start_and_dataset_payload_read(
    pg_storage, monkeypatch, error_type
):
    dataset, _row, check = pg_storage
    if error_type is DatasetDatabaseLimitError:
        preflight.get_or_create_dataset_database.side_effect = error_type()
    else:
        check.side_effect = error_type()
    monkeypatch.setattr(
        pipeline, "get_dataset_data", AsyncMock(side_effect=AssertionError("payload read"))
    )
    monkeypatch.setattr(pipeline, "run_tasks", MagicMock(side_effect=AssertionError("run started")))
    # The outer pipeline already authorizes. Take the normal per-dataset path.
    source = pipeline.run_pipeline_per_dataset(
        dataset=dataset, user=SimpleNamespace(id=uuid4()), tasks=[]
    )
    with pytest.raises(error_type):
        await anext(source)
    pipeline.run_tasks.assert_not_called()
    pipeline.get_dataset_data.assert_not_awaited()


@pytest.mark.parametrize("operation", ["add", "cognify"])
@pytest.mark.parametrize("error_type", [DatasetDatabaseLimitError, DatasetStorageMissingError])
def test_storage_error_survives_http_router(monkeypatch, operation, error_type):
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

    monkeypatch.setattr(package, operation, AsyncMock(side_effect=error_type()))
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
    assert response.json()["error"] == error_type().message


@pytest.mark.asyncio
async def test_nested_pipeline_reuses_outer_preflight(pg_storage, monkeypatch):
    dataset, _row, check = pg_storage
    user = SimpleNamespace(id=uuid4())
    monkeypatch.setattr(pipeline, "get_dataset_data", AsyncMock(return_value=[]))

    async def run_tasks(*args, **kwargs):
        assert dataset.id in pipeline.held_datasets.get()
        if args[4] == "outer":
            async for event in pipeline.run_pipeline_per_dataset(
                dataset=dataset, user=user, tasks=[], pipeline_name="inner"
            ):
                yield event
        yield args[4]

    monkeypatch.setattr(pipeline, "run_tasks", run_tasks)
    assert [
        event
        async for event in pipeline.run_pipeline_per_dataset(
            dataset=dataset, user=user, tasks=[], pipeline_name="outer"
        )
    ] == ["inner", "outer"]
    check.assert_awaited_once()
    preflight.get_user.assert_awaited_once()
    preflight.get_or_create_dataset_database.assert_awaited_once()
    preflight.resolve_dataset_database_connection_info.assert_awaited_once()
    assert dataset.id not in pipeline.held_datasets.get()


@pytest.mark.asyncio
async def test_storage_check_caches_success_only_without_ddl_or_locks(monkeypatch):
    monkeypatch.setattr(admin, "_confirmed_databases", set())
    connection = AsyncMock()
    connection.execute.side_effect = [
        MagicMock(scalar=lambda: None),
        OperationalError("SELECT", {}, Exception("connection lost")),
        MagicMock(scalar=lambda: 1),
        MagicMock(scalar=lambda: 1),
        MagicMock(scalar=lambda: 1),
    ]
    engine = MagicMock(dispose=AsyncMock())
    engine.connect.return_value.__aenter__.return_value = connection
    factory = MagicMock(return_value=engine)
    monkeypatch.setattr(admin, "create_async_engine", factory)
    args = ("dataset", "stored-host", 5432, "owner", "secret")
    with pytest.raises(DatasetStorageMissingError, match="storage is missing"):
        await admin.ensure_pg_database_exists(*args)
    with pytest.raises(OperationalError):
        await admin.ensure_pg_database_exists(*args)
    await admin.ensure_pg_database_exists(*args)
    await admin.ensure_pg_database_exists(*args)
    assert connection.execute.await_count == 3
    # A same-named database on another host/port must still be checked.
    await admin.ensure_pg_database_exists("dataset", "other-host", 5432, "owner", "secret")
    await admin.ensure_pg_database_exists("dataset", "stored-host", 5433, "owner", "secret")
    assert connection.execute.await_count == 5
    for call in connection.execute.call_args_list:
        assert str(call.args[0]) == "SELECT 1 FROM pg_database WHERE datname = :db"
    assert engine.dispose.await_count == 5


def test_missing_storage_remediation_explains_same_name_recovery():
    remediation = DatasetStorageMissingError().remediation
    assert "delete this dataset" in remediation
    assert "original documents" in remediation
    assert "same name without deleting cannot repair" in remediation


@pytest.mark.asyncio
async def test_drop_invalidates_checks_that_complete_during_drop(monkeypatch):
    key = ("host", 5432, "dataset")
    monkeypatch.setattr(admin, "_confirmed_databases", {key})
    connection = AsyncMock()
    connection.execution_options.return_value = connection

    async def execute(statement, *args):
        if isinstance(statement, admin.DropDatabaseIfExists):
            assert key not in admin._confirmed_databases
            admin._confirmed_databases.add(key)  # concurrent successful check

    connection.execute.side_effect = execute
    monkeypatch.setattr(
        admin,
        "create_async_engine",
        lambda *a, **k: MagicMock(connect=AsyncMock(return_value=connection), dispose=AsyncMock()),
    )
    await admin.drop_pg_database_if_exists("dataset", "host", 5432, "owner", "secret")
    assert key not in admin._confirmed_databases


@pytest.mark.asyncio
async def test_preflight_holds_and_releases_queue_slot_on_failure(pg_storage, monkeypatch):
    from contextlib import asynccontextmanager

    dataset, _row, check = pg_storage
    held = False

    @asynccontextmanager
    async def acquire():
        nonlocal held
        held = True
        try:
            yield
        finally:
            held = False

    async def provision(*args):
        assert held
        raise DatasetDatabaseLimitError()

    monkeypatch.setattr(
        "cognee.infrastructure.databases.dataset_queue.dataset_queue",
        lambda: SimpleNamespace(acquire=acquire),
    )
    preflight.get_or_create_dataset_database.side_effect = provision
    with pytest.raises(DatasetDatabaseLimitError):
        await preflight.preflight_dataset_storage(dataset)
    assert not held
    check.assert_not_awaited()


@pytest.mark.asyncio
async def test_existing_storage_preflight_does_not_wait_for_busy_queue(pg_storage, monkeypatch):
    import asyncio

    from cognee.infrastructure.databases.dataset_queue.queue import DatasetQueue

    dataset, row, check = pg_storage
    monkeypatch.setattr(preflight, "_existing_dataset_database", AsyncMock(return_value=row))
    queue = DatasetQueue(enabled=True, max_concurrent=1)
    monkeypatch.setattr(
        "cognee.infrastructure.databases.dataset_queue.dataset_queue", lambda: queue
    )
    async with queue.acquire():
        await asyncio.wait_for(preflight.preflight_dataset_storage(dataset), timeout=0.5)
    check.assert_awaited_once()
    preflight.get_or_create_dataset_database.assert_not_awaited()
