import importlib
import os
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4

import pytest
import pytest_asyncio

CACHED_CONFIGS = [
    ("cognee.base_config", "get_base_config"),
    ("cognee.infrastructure.databases.relational.config", "get_relational_config"),
    ("cognee.infrastructure.databases.relational.get_relational_engine", "get_relational_engine"),
    ("cognee.infrastructure.databases.graph.config", "get_graph_config"),
    ("cognee.infrastructure.databases.vector.config", "get_vectordb_config"),
    ("cognee.infrastructure.databases.cache.config", "get_cache_config"),
    ("cognee.infrastructure.databases.cache.get_cache_engine", "create_cache_engine"),
    ("cognee.infrastructure.databases.vector.embeddings.config", "get_embedding_config"),
    (
        "cognee.infrastructure.databases.vector.embeddings.get_embedding_engine",
        "create_embedding_engine",
    ),
    ("cognee.infrastructure.llm.config", "get_llm_config"),
]


def _clear_config_caches():
    for module_name, factory_name in CACHED_CONFIGS:
        try:
            getattr(importlib.import_module(module_name), factory_name).cache_clear()
        except (ImportError, AttributeError):
            pass


@pytest.fixture(scope="module")
def local_env():
    """The default local stack (sqlite, lancedb, kuzu) in a directory of its own, with
    mock embeddings and access control off, for the tests of one module. No API keys."""
    root = Path(tempfile.mkdtemp(prefix="cognee_local_env_test_"))
    import cognee  # (cognee's import runs load_dotenv(override=True))

    mp = pytest.MonkeyPatch()
    for key, value in {
        "DB_PROVIDER": "sqlite",
        "VECTOR_DB_PROVIDER": "lancedb",
        "GRAPH_DATABASE_PROVIDER": "kuzu",
        "CACHE_BACKEND": "sqlite",
        "MOCK_EMBEDDING": "true",
        "TELEMETRY_DISABLED": "1",
        "DATA_ROOT_DIRECTORY": str(root / "data"),
        "SYSTEM_ROOT_DIRECTORY": str(root / "system"),
        "ENABLE_BACKEND_ACCESS_CONTROL": "false",
    }.items():
        mp.setenv(key, value)
    _clear_config_caches()
    yield root
    mp.undo()
    _clear_config_caches()
    shutil.rmtree(root, ignore_errors=True)


async def _run_admin(url: str, statement: str) -> None:
    import asyncpg

    admin = await asyncpg.connect(url)
    try:
        await admin.execute(statement)
    finally:
        await admin.close()


@pytest_asyncio.fixture(params=["ladybug", "postgres"])
async def conflict_graph(request, tmp_path):
    """The graph adapter the conflict tests write to: Ladybug, or the Postgres graph
    adapter on a database of its own, which needs ``COGNEE_PG_TEST_URL``."""
    if request.param == "ladybug":
        from cognee.infrastructure.databases.graph.ladybug.adapter import LadybugAdapter

        graph = LadybugAdapter(str(tmp_path / "graph"), kuzu_buffer_pool_size=128 * 1024 * 1024)
        try:
            yield graph
        finally:
            await graph.close()
        return

    url = os.getenv("COGNEE_PG_TEST_URL")
    if not url:
        pytest.skip("set COGNEE_PG_TEST_URL to a disposable Postgres to run the Postgres graph")
    from sqlalchemy.engine import make_url

    from cognee.infrastructure.databases.graph.postgres_demo.adapter import PostgresDemoAdapter

    database = f"conflicts_{uuid4().hex}"
    await _run_admin(url, f'CREATE DATABASE "{database}"')
    graph = PostgresDemoAdapter(
        connection_string=make_url(url)
        .set(drivername="postgresql+asyncpg", database=database)
        .render_as_string(hide_password=False)
    )
    try:
        await graph.initialize()
        yield graph
    finally:
        await graph.close()
        await _run_admin(url, f'DROP DATABASE "{database}" WITH (FORCE)')
