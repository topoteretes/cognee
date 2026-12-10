"""Postgres credentials holding URL syntax reach the pgvector and graph engines intact.

Building an adapter opens no connection, so no database is needed.
"""

from types import SimpleNamespace

import pytest
from sqlalchemy.engine import make_url

pytest.importorskip("pgvector")
pytest.importorskip("asyncpg")

import cognee.context_global_variables as context_module
import cognee.infrastructure.databases.relational as relational_module
from cognee.infrastructure.databases.graph.get_graph_engine import (
    _create_graph_engine,
    create_graph_engine,
)
from cognee.infrastructure.databases.vector.create_vector_engine import (
    _create_vector_engine,
    create_vector_engine,
)

USERNAME = "us:er@tenant%41"
PASSWORD = "p@ss%40w:rd/#?"


@pytest.fixture(autouse=True)
def fresh_engine_caches():
    _create_vector_engine.cache_clear()
    _create_graph_engine.cache_clear()
    yield
    _create_vector_engine.cache_clear()
    _create_graph_engine.cache_clear()


def _vector_url(username: str, password: str) -> str:
    return create_vector_engine(
        vector_db_provider="pgvector",
        vector_db_url="",
        vector_db_name="vectors",
        vector_db_host="db.local" if username else "",
        vector_db_port="5432",
        vector_db_username=username,
        vector_db_password=password,
        vector_dataset_database_handler="pgvector",
    ).db_uri


def _graph_url(username: str, password: str) -> str:
    return create_graph_engine(
        graph_database_provider="postgres",
        graph_file_path="",
        graph_database_name="graph",
        graph_database_host="db.local" if username else "",
        graph_database_port="5432",
        graph_database_username=username,
        graph_database_password=password,
    ).db_uri


@pytest.mark.parametrize("build_url", [_vector_url, _graph_url])
@pytest.mark.parametrize("source", ["access_control", "own_settings", "relational_fallback"])
def test_credentials_are_percent_encoded(monkeypatch, build_url, source):
    monkeypatch.setattr(
        context_module, "backend_access_control_enabled", lambda: source == "access_control"
    )
    username, password = USERNAME, PASSWORD
    if source == "relational_fallback":
        relational_config = SimpleNamespace(
            db_username=USERNAME,
            db_password=PASSWORD,
            db_host="db.local",
            db_port="5432",
            db_name="relational",
        )
        monkeypatch.setattr(relational_module, "get_relational_config", lambda: relational_config)
        username, password = "", ""

    url = make_url(build_url(username, password))

    assert (url.username, url.password) == (USERNAME, PASSWORD)
    assert (url.host, url.port) == ("db.local", 5432)
