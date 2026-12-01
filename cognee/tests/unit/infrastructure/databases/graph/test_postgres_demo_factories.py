"""Which engines the factories build for a Postgres graph and pgvector vectors.

The Postgres graph is ``PostgresDemoAdapter`` and pgvector is ``PGVectorAdapter``, also
when both are in one database or one schema. They stay two adapters, so the unified
engine gives the pair no hybrid write; a pair in one database can be joined in one
statement and gets the hybrid search capability. Building an adapter opens no connection,
so no database is needed.
"""

import pytest

pytest.importorskip("pgvector")

from cognee.infrastructure.databases.graph.get_graph_engine import create_graph_engine
from cognee.infrastructure.databases.graph.graph_db_interface import GraphDBInterface
from cognee.infrastructure.databases.graph.postgres_demo.adapter import PostgresDemoAdapter
from cognee.infrastructure.databases.vector.create_vector_engine import (
    _create_vector_engine,
    create_vector_engine,
)
from cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter import PGVectorAdapter


@pytest.fixture(autouse=True)
def fresh_engine_cache():
    _create_vector_engine.cache_clear()
    yield
    _create_vector_engine.cache_clear()


def _graph_engine(provider: str = "postgres_demo", database: str = "shared", schema: str = ""):
    return create_graph_engine(
        graph_database_provider=provider,
        graph_file_path="",
        graph_database_name=database,
        graph_database_username="u",
        graph_database_password="p",
        graph_database_host="db.local",
        graph_database_port="5432",
        graph_database_schema=schema,
    )


def _vector_engine(
    database: str = "shared", schema: str = "", handler: str = "pgvector", username: str = "u"
):
    return create_vector_engine(
        vector_db_provider="pgvector",
        vector_db_url="",
        vector_db_name=database,
        vector_db_host="db.local",
        vector_db_port="5432",
        vector_db_username=username,
        vector_db_password="p",
        vector_dataset_database_handler=handler,
        vector_db_schema=schema,
    )


@pytest.mark.parametrize("provider", ["postgres", "postgres_demo"])
def test_both_provider_names_give_the_postgres_demo_adapter(provider):
    engine = _graph_engine(provider, schema="ds_1")
    assert isinstance(engine, PostgresDemoAdapter)
    assert engine.schema == "ds_1"


@pytest.mark.parametrize(("schema", "handler"), [("", "pgvector"), ("ds_1", "pgvector_shared")])
def test_pgvector_in_the_graph_s_database_or_schema_is_pgvector(monkeypatch, schema, handler):
    monkeypatch.setenv("GRAPH_DATABASE_PROVIDER", "postgres")
    graph = _graph_engine(schema=schema)
    vectors = _vector_engine(schema=schema, handler=handler)
    assert isinstance(graph, PostgresDemoAdapter)
    assert vectors.__class__ is PGVectorAdapter
    assert vectors.schema == schema


def test_the_postgres_demo_adapter_is_no_vector_engine():
    """It implements the graph interface only: none of the vector interface's methods."""
    from cognee.infrastructure.databases.vector.vector_db_interface import VectorDBInterface

    vector_only = {
        name
        for name in dir(VectorDBInterface)
        if not name.startswith("_") and callable(getattr(VectorDBInterface, name))
    } - set(dir(GraphDBInterface))
    assert vector_only
    assert not vector_only & set(dir(PostgresDemoAdapter))


async def _unified_engine(monkeypatch, graph, vectors):
    import importlib

    module = importlib.import_module("cognee.infrastructure.databases.unified.get_unified_engine")

    async def graph_engine():
        return graph

    async def vector_engine():
        return vectors

    monkeypatch.setattr(module, "get_graph_engine", graph_engine)
    monkeypatch.setattr(module, "get_vector_engine_async", vector_engine)
    return await module.get_unified_engine()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("graph_schema", "vector_schema", "handler"),
    [
        ("", "", "pgvector"),
        ("ds_1", "ds_1", "pgvector_shared"),
        ("ds_1", "ds_2", "pgvector_shared"),
    ],
)
async def test_the_unified_engine_gives_a_postgres_pair_in_one_database_hybrid_search_only(
    monkeypatch, graph_schema, vector_schema, handler
):
    """One statement can join the graph's edges to the vectors of the same database,
    whatever schemas the two are pinned to; writes stay two adapters' writes."""
    from cognee.infrastructure.databases.unified.capabilities import EngineCapability

    unified = await _unified_engine(
        monkeypatch,
        _graph_engine(schema=graph_schema),
        _vector_engine(schema=vector_schema, handler=handler),
    )

    assert unified.has_capability(EngineCapability.GRAPH)
    assert unified.has_capability(EngineCapability.VECTOR)
    assert unified.has_capability(EngineCapability.HYBRID_SEARCH)
    assert not unified.has_capability(EngineCapability.HYBRID_WRITE)
    assert not unified.is_same_backend


@pytest.mark.asyncio
async def test_a_postgres_pair_in_two_databases_gets_no_hybrid_search(monkeypatch):
    from cognee.infrastructure.databases.unified.capabilities import EngineCapability

    unified = await _unified_engine(monkeypatch, _graph_engine(), _vector_engine(database="other"))

    assert not unified.has_capability(EngineCapability.HYBRID_SEARCH)
    assert not unified.has_capability(EngineCapability.HYBRID_WRITE)


@pytest.mark.asyncio
async def test_a_postgres_pair_with_two_users_gets_no_hybrid_search(monkeypatch):
    """The join runs on the graph's connection, so the graph's user must be the one
    that reads the vector tables."""
    from cognee.infrastructure.databases.unified.capabilities import EngineCapability

    unified = await _unified_engine(monkeypatch, _graph_engine(), _vector_engine(username="other"))

    assert not unified.has_capability(EngineCapability.HYBRID_SEARCH)
