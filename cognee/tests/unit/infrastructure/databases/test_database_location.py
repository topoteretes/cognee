"""Check object-store locations for relational, vector, and file-based graph engines."""

from types import SimpleNamespace

import pytest

from cognee.infrastructure.databases.check_database_location import (
    ensure_database_location_allowed,
)
from cognee.infrastructure.databases.exceptions import DatabaseOnObjectStoreError

BUCKET_PATH = "s3://bucket/cognee/system/databases/cognee_db"


@pytest.mark.parametrize("provider", ["sqlite", "ladybug", "kuzu", "turso", "qdrant"])
def test_other_engines_are_refused_on_a_bucket(provider):
    with pytest.raises(DatabaseOnObjectStoreError, match=provider) as refusal:
        ensure_database_location_allowed(provider, BUCKET_PATH)

    assert BUCKET_PATH in str(refusal.value)


@pytest.mark.parametrize("provider", ["lancedb", "postgres", "postgres_demo", "pgvector", "neo4j"])
def test_supported_databases_pass_on_a_bucket(provider):
    ensure_database_location_allowed(provider, BUCKET_PATH)


@pytest.mark.parametrize("location", ["/srv/cognee/databases", "", None])
def test_any_engine_passes_off_the_bucket(location):
    ensure_database_location_allowed("sqlite", location)


@pytest.mark.parametrize("scheme", ["s3", "S3", "AZ", "aZ"])
def test_the_relational_factory_refuses_sqlite_on_a_bucket(monkeypatch, tmp_path, scheme):
    from cognee.infrastructure.databases.relational.create_relational_engine import (
        create_relational_engine,
    )

    monkeypatch.chdir(tmp_path)  # a URL opened as a local path would land here

    with pytest.raises(DatabaseOnObjectStoreError, match="sqlite"):
        create_relational_engine(
            db_path=f"{scheme}://bucket/system/databases",
            db_name="cognee_db",
            db_host="",
            db_port="",
            db_username="",
            db_password="",
            db_provider="sqlite",
        )

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("subprocess_mode", [True, False], ids=["subprocess", "in-process"])
@pytest.mark.parametrize("provider", ["ladybug", "kuzu"])
def test_embedded_graph_refuses_bucket_path(monkeypatch, tmp_path, subprocess_mode, provider):
    from cognee.infrastructure.databases.graph.get_graph_engine import _create_graph_engine

    monkeypatch.chdir(tmp_path)

    with pytest.raises(DatabaseOnObjectStoreError, match=provider):
        _create_graph_engine(
            provider,
            "s3://bucket/system/databases/cognee_graph.lbug",
            graph_database_subprocess_enabled=subprocess_mode,
        )

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("provider", ["ladybug-remote", "kuzu-remote"])
@pytest.mark.parametrize("scheme", ["s3", "az"])
def test_remote_graph_ignores_the_bucket_file_path(provider, scheme):
    from cognee.infrastructure.databases.graph.get_graph_engine import _create_graph_engine

    url = "http://127.0.0.1:8000"
    assert _create_graph_engine(provider, f"{scheme}://bucket/graph", url).api_url == url


def test_registered_graph_ignores_the_bucket_file_path(monkeypatch):
    from cognee.infrastructure.databases.graph.get_graph_engine import _create_graph_engine
    from cognee.infrastructure.databases.graph.supported_databases import supported_databases

    provider = "registered_test_graph"
    url = "https://graph.example.test"
    monkeypatch.setitem(
        supported_databases,
        provider,
        lambda **kwargs: SimpleNamespace(api_url=kwargs["graph_database_url"]),
    )
    assert _create_graph_engine(provider, BUCKET_PATH, url).api_url == url


@pytest.mark.parametrize("url_override", ["", "az://container/graph.db"])
def test_turso_checks_the_effective_graph_file_path(tmp_path, url_override):
    from cognee.infrastructure.databases.graph.get_graph_engine import _create_graph_engine

    default_path = str(tmp_path / "graph.db") if url_override else BUCKET_PATH
    with pytest.raises(DatabaseOnObjectStoreError, match="turso") as refusal:
        _create_graph_engine("turso", default_path, url_override)
    assert (url_override or default_path) in str(refusal.value)


def test_the_vector_factory_checks_before_building_anything():
    from cognee.infrastructure.databases.vector.create_vector_engine import (
        _create_vector_engine,
    )

    with pytest.raises(DatabaseOnObjectStoreError, match="not_a_registered_engine"):
        _create_vector_engine(
            "not_a_registered_engine",
            "s3://bucket/system/databases/cognee.lancedb",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            False,
        )


def test_vector_factory_accepts_mixed_case_lancedb_on_s3(monkeypatch):
    from importlib import import_module

    factory = import_module("cognee.infrastructure.databases.vector.create_vector_engine")
    adapter = import_module("cognee.infrastructure.databases.vector.lancedb.LanceDBAdapter")
    monkeypatch.setattr(factory, "get_embedding_engine", object)
    monkeypatch.setattr(
        adapter, "LanceDBAdapter", lambda **kwargs: SimpleNamespace(url=kwargs["url"])
    )
    engine = factory.create_vector_engine(
        "LanceDB", BUCKET_PATH, "test", vector_db_subprocess_enabled=False
    )
    assert engine.url == BUCKET_PATH


def test_an_azure_container_counts_as_an_object_store():
    container_path = "az://box/system/databases/cognee_graph.lbug"

    with pytest.raises(DatabaseOnObjectStoreError, match="ladybug"):
        ensure_database_location_allowed("ladybug", container_path)
    ensure_database_location_allowed("lancedb", "az://box/system/databases/cognee.lancedb")
