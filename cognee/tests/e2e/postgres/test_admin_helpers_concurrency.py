"""The Postgres create helpers must be idempotent under concurrent callers (SDK-603, CLO-1799).

``CREATE DATABASE`` has no ``IF NOT EXISTS`` in Postgres, and even
``CREATE SCHEMA/EXTENSION IF NOT EXISTS`` can fail with a unique violation when
two transactions race. The helpers, and the stores that take their lock (the
pgvector dataset handler for the extension, the Postgres graph for its tables),
back the first-use provisioning of a dataset's databases, which a query can
trigger at the same moment as the first ingestion, so concurrent calls must all
succeed and create the resource once.

Runs against a live Postgres (default: cognee:cognee@localhost:5432/cognee_db)
and skips if it is unreachable.
"""

import asyncio
import logging
import os
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from cognee.infrastructure.databases.exceptions import DatasetStorageMissingError
from cognee.infrastructure.databases.postgres import (
    create_pg_database_if_not_exists,
    create_pg_schema_if_not_exists,
    drop_pg_database_if_exists,
    drop_pg_schema_if_exists,
    ensure_pg_database_exists,
)

logger = logging.getLogger(__name__)

CONCURRENCY = 6


def _db() -> dict:
    return {
        "host": os.environ.get("DB_HOST", "localhost"),
        "port": os.environ.get("DB_PORT", "5432"),
        "username": os.environ.get("DB_USERNAME", "cognee"),
        "password": os.environ.get("DB_PASSWORD", "cognee"),
        "name": os.environ.get("DB_NAME", "cognee_db"),
    }


def _url(database: str) -> str:
    d = _db()
    return (
        f"postgresql+asyncpg://{d['username']}:{d['password']}@{d['host']}:{d['port']}/{database}"
    )


async def _postgres_reachable() -> bool:
    engine = create_async_engine(_url(_db()["name"]))
    try:
        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
        return True
    except Exception:
        # Any failure to connect means the suite skips, and the cause goes
        # to the log with its traceback rather than being swallowed.
        logger.debug("Postgres not reachable; skipping", exc_info=True)
        return False
    finally:
        await engine.dispose()


async def _count(database: str, query: str, **params) -> int:
    engine = create_async_engine(_url(database))
    try:
        async with engine.connect() as connection:
            return (await connection.execute(text(query), params)).scalar()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_concurrent_create_database_creates_it_once():
    if not await _postgres_reachable():
        pytest.skip("Postgres not reachable")
    d = _db()
    creds = {k: d[k] for k in ("host", "port", "username", "password")}
    db_name = f"sdk603_{uuid.uuid4().hex[:12]}"

    try:
        created = await asyncio.gather(
            *(create_pg_database_if_not_exists(db_name, **creds) for _ in range(CONCURRENCY))
        )

        assert sorted(created) == [False] * (CONCURRENCY - 1) + [True]
        assert (
            await _count(
                d["name"], "SELECT count(*) FROM pg_database WHERE datname = :n", n=db_name
            )
            == 1
        )
    finally:
        await drop_pg_database_if_exists(db_name, **creds)


@pytest.mark.asyncio
async def test_missing_storage_stays_missing_until_explicitly_restored():
    if not await _postgres_reachable():
        pytest.skip("Postgres not reachable")
    d = _db()
    creds = {k: d[k] for k in ("host", "port", "username", "password")}
    db_name = f"clo1871_{uuid.uuid4().hex[:12]}"

    try:
        # Repeated preflights must not create an empty store and make a retry pass.
        for _ in range(2):
            with pytest.raises(DatasetStorageMissingError):
                await ensure_pg_database_exists(db_name, **creds)
        assert (
            await _count(
                d["name"], "SELECT count(*) FROM pg_database WHERE datname = :n", n=db_name
            )
            == 0
        )
        await create_pg_database_if_not_exists(db_name, **creds)
        await ensure_pg_database_exists(db_name, **creds)
        await ensure_pg_database_exists(db_name, **creds)
        # Cognee's delete path invalidates the process-local confirmation.
        await drop_pg_database_if_exists(db_name, **creds)
        with pytest.raises(DatasetStorageMissingError):
            await ensure_pg_database_exists(db_name, **creds)
    finally:
        await drop_pg_database_if_exists(db_name, **creds)


@pytest.mark.asyncio
async def test_concurrent_create_schema_creates_it_once():
    if not await _postgres_reachable():
        pytest.skip("Postgres not reachable")
    d = _db()
    creds = {k: d[k] for k in ("host", "port", "username", "password")}
    schema = f"ds_sdk603_{uuid.uuid4().hex[:12]}"

    try:
        await asyncio.gather(
            *(
                create_pg_schema_if_not_exists(
                    d["name"], schema, with_vector_extension=True, **creds
                )
                for _ in range(CONCURRENCY)
            )
        )

        assert (
            await _count(
                d["name"], "SELECT count(*) FROM pg_namespace WHERE nspname = :n", n=schema
            )
            == 1
        )
    finally:
        await drop_pg_schema_if_exists(d["name"], schema, **creds)


@pytest.mark.asyncio
async def test_concurrent_pgvector_dataset_create_installs_the_extension_once(monkeypatch):
    """Two first uses of a dataset (a recall racing an add) both run the handler (CLO-1799)."""
    if not await _postgres_reachable():
        pytest.skip("Postgres not reachable")

    from cognee.infrastructure.databases.dataset_database_handler import (
        supported_dataset_database_handlers,
    )
    from cognee.infrastructure.databases.vector import get_vectordb_config
    from cognee.infrastructure.databases.vector.create_vector_engine import vector_engine_cache

    handler = supported_dataset_database_handlers["pgvector"]["handler_instance"]
    d = _db()
    creds = {k: d[k] for k in ("host", "port", "username", "password")}
    monkeypatch.setenv("MOCK_EMBEDDING", "true")
    for key, value in {
        "vector_db_provider": "pgvector",
        "vector_dataset_database_handler": "pgvector",
        "vector_db_host": d["host"],
        "vector_db_port": int(d["port"]),
        "vector_db_username": d["username"],
        "vector_db_password": d["password"],
    }.items():
        monkeypatch.setattr(get_vectordb_config(), key, value)
    dataset_id = uuid.uuid4()

    try:
        await asyncio.gather(
            *(handler.create_dataset(dataset_id, None) for _ in range(CONCURRENCY))
        )

        assert (
            await _count(
                str(dataset_id), "SELECT count(*) FROM pg_extension WHERE extname = 'vector'"
            )
            == 1
        )
    finally:
        # As the handler's delete_dataset: drop, then close the engine it cached.
        await drop_pg_database_if_exists(str(dataset_id), **creds)
        await vector_engine_cache.aevict_for_database(str(dataset_id))


@pytest.mark.parametrize("start", ["database", "schema", "unmarked"])
@pytest.mark.asyncio
async def test_concurrent_graph_initialize_sets_the_graph_up_once(start):
    """Two processes that open a dataset's graph each create what it is missing (CLO-1799).

    ``database`` and ``schema`` start with no tables, in the dataset's own database or
    in its schema of a shared one. ``unmarked`` holds the graph tables without the
    layout mark, which is then the one thing left to create.
    """
    if not await _postgres_reachable():
        pytest.skip("Postgres not reachable")

    from cognee.infrastructure.databases.graph.postgres_demo.adapter import PostgresDemoAdapter

    d = _db()
    creds = {k: d[k] for k in ("host", "port", "username", "password")}
    name = f"clo1799_{uuid.uuid4().hex[:12]}"
    if start == "schema":
        database, schema = d["name"], f"ds_{name}"
        await create_pg_schema_if_not_exists(database, schema, **creds)
    else:
        database, schema = name, ""
        await create_pg_database_if_not_exists(database, **creds)
    adapters = []

    def new_adapter() -> PostgresDemoAdapter:
        # One adapter per caller, as in separate processes: an adapter's own lock only
        # serializes the callers that share it.
        adapters.append(PostgresDemoAdapter(_url(database), schema=schema))
        return adapters[-1]

    try:
        if start == "unmarked":
            first = new_adapter()
            await first.initialize()
            async with first.engine.begin() as connection:
                await connection.execute(text("DROP TABLE kg_current_layout"))

        await asyncio.gather(*(new_adapter().initialize() for _ in range(CONCURRENCY)))

        assert (
            await _count(
                database,
                "SELECT count(*) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE c.relname = 'kg_current_layout' AND n.nspname = :schema",
                schema=schema or "public",
            )
            == 1
        )
    finally:
        for adapter in adapters:
            await adapter.close()
        if start == "schema":
            await drop_pg_schema_if_exists(database, schema, **creds)
        else:
            await drop_pg_database_if_exists(database, **creds)


@pytest.mark.asyncio
async def test_missing_dataset_storage_can_be_deleted_and_rebuilt(monkeypatch, tmp_path):
    """Real registry + graph/pgvector lifecycle, including same-name recovery."""
    if not await _postgres_reachable():
        pytest.skip("Postgres not reachable")

    import cognee
    from cognee.base_config import get_base_config
    from cognee.infrastructure.databases.graph.config import get_graph_config
    from cognee.infrastructure.databases.postgres import admin
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.infrastructure.databases.relational.config import get_relational_config
    from cognee.infrastructure.databases.utils.get_or_create_dataset_database import (
        _existing_dataset_database,
    )
    from cognee.infrastructure.databases.utils.preflight_dataset_storage import (
        preflight_dataset_storage,
    )
    from cognee.infrastructure.databases.vector import get_vectordb_config
    from cognee.modules.data.methods import create_authorized_dataset, get_dataset
    from cognee.modules.users.methods import get_default_user

    d = _db()
    creds = {k: d[k] for k in ("host", "port", "username", "password")}
    registry_db = f"clo1871_registry_{uuid.uuid4().hex[:12]}"
    monkeypatch.setenv("ENABLE_BACKEND_ACCESS_CONTROL", "true")
    monkeypatch.setenv("MOCK_EMBEDDING", "true")
    monkeypatch.setenv("COGNEE_SKIP_CONNECTION_TEST", "true")
    monkeypatch.setenv("COGNEE_SKIP_PREFLIGHT", "true")
    for key in ("data_root_directory", "system_root_directory"):
        monkeypatch.setattr(get_base_config(), key, str(tmp_path / key))
    relational = get_relational_config()
    for key, value in {
        "db_provider": "postgres",
        "db_name": registry_db,
        "db_host": d["host"],
        "db_port": str(d["port"]),
        "db_username": d["username"],
        "db_password": d["password"],
    }.items():
        monkeypatch.setattr(relational, key, value)
    for key, value in {
        "graph_database_provider": "postgres",
        "graph_database_name": registry_db,
        "graph_dataset_database_handler": "postgres_graph",
        "graph_database_host": d["host"],
        "graph_database_port": int(d["port"]),
        "graph_database_username": d["username"],
        "graph_database_password": d["password"],
    }.items():
        monkeypatch.setattr(get_graph_config(), key, value)
    for key, value in {
        "vector_db_provider": "pgvector",
        "vector_db_name": registry_db,
        "vector_dataset_database_handler": "pgvector",
        "vector_db_host": d["host"],
        "vector_db_port": int(d["port"]),
        "vector_db_username": d["username"],
        "vector_db_password": d["password"],
    }.items():
        monkeypatch.setattr(get_vectordb_config(), key, value)

    dataset = None
    await create_pg_database_if_not_exists(registry_db, **creds)
    engine = get_relational_engine()
    try:
        await engine.create_database()
        user = await get_default_user()
        name = f"recovery-{uuid.uuid4().hex}"
        dataset = await create_authorized_dataset(name, user)
        source = "Keep this source text for recovery."
        await cognee.add(source, dataset_name=name, user=user)
        row = await _existing_dataset_database(dataset.id)
        assert row is not None
        assert row.graph_database_name == row.vector_database_name
        await drop_pg_database_if_exists(row.graph_database_name, **creds)
        with pytest.raises(DatasetStorageMissingError) as refused:
            await preflight_dataset_storage(dataset)
        assert refused.value.status_code == 409

        # A stale positive from another request must not hide missing storage
        # from deletion, which makes a fresh catalogue check.
        admin._confirmed_databases.add((d["host"], int(d["port"]), row.graph_database_name))
        await cognee.datasets.empty_dataset(dataset.id, user)
        assert await get_dataset(user.id, dataset.id) is None
        assert await _existing_dataset_database(dataset.id) is None

        await cognee.add(source, dataset_name=name, user=user)
        rebuilt = await get_dataset(user.id, dataset.id)  # IDs are deterministic by name/owner.
        assert rebuilt is not None
        await preflight_dataset_storage(rebuilt)
        assert await _existing_dataset_database(dataset.id) is not None
        assert (
            await _count(
                d["name"],
                "SELECT count(*) FROM pg_database WHERE datname = :n",
                n=row.graph_database_name,
            )
            == 1
        )
        await cognee.datasets.empty_dataset(dataset.id, user)
    finally:
        if dataset is not None:
            await drop_pg_database_if_exists(str(dataset.id), **creds)
        await engine.engine.dispose()
        await drop_pg_database_if_exists(registry_db, **creds)
