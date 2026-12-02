"""On an object store (s3://), only LanceDB, Postgres, pgvector and Neo4j may be created.

The configs derive every database location from SYSTEM_ROOT_DIRECTORY, so with a bucket
system root even Postgres and Neo4j receive a bucket path, which they ignore. Any other
engine there would open the URL as a local path, or need a whole-file copy of its
database synced to the bucket, which loses writes.
"""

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


def test_the_relational_factory_refuses_sqlite_on_a_bucket(monkeypatch, tmp_path):
    from cognee.infrastructure.databases.relational.create_relational_engine import (
        create_relational_engine,
    )

    monkeypatch.chdir(tmp_path)  # a URL opened as a local path would land here

    with pytest.raises(DatabaseOnObjectStoreError, match="sqlite"):
        create_relational_engine(
            db_path="s3://bucket/system/databases",
            db_name="cognee_db",
            db_host="",
            db_port="",
            db_username="",
            db_password="",
            db_provider="sqlite",
        )

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("subprocess_mode", [True, False], ids=["subprocess", "in-process"])
def test_the_graph_factory_refuses_ladybug_on_a_bucket(monkeypatch, tmp_path, subprocess_mode):
    from cognee.infrastructure.databases.graph.get_graph_engine import _create_graph_engine

    monkeypatch.chdir(tmp_path)

    with pytest.raises(DatabaseOnObjectStoreError, match="ladybug"):
        _create_graph_engine(
            "ladybug",
            "s3://bucket/system/databases/cognee_graph.lbug",
            graph_database_subprocess_enabled=subprocess_mode,
        )

    assert list(tmp_path.iterdir()) == []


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


def test_an_azure_container_counts_as_an_object_store():
    container_path = "az://box/system/databases/cognee_graph.lbug"

    with pytest.raises(DatabaseOnObjectStoreError, match="ladybug"):
        ensure_database_location_allowed("ladybug", container_path)
    ensure_database_location_allowed("lancedb", "az://box/system/databases/cognee.lancedb")
