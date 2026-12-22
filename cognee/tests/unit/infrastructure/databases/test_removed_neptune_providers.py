"""Unregistered providers, including the former Neptune adapters, are rejected."""

import pytest

from cognee.context_global_variables import embedding_config
from cognee.infrastructure.databases.graph.get_graph_engine import create_graph_engine
from cognee.infrastructure.databases.vector import create_vector_engine as vector_factory
from cognee.infrastructure.databases.vector.embeddings.config import get_embedding_context_config

COMMUNITY_REPOSITORY = "https://github.com/topoteretes/cognee-community"


@pytest.mark.parametrize("provider", ["neptune", "neptune_analytics"])
def test_neptune_graph_provider_is_unsupported(provider):
    with pytest.raises(OSError, match=f"Unsupported graph database provider: {provider}") as error:
        create_graph_engine(
            graph_database_provider=provider,
            graph_file_path="",
            graph_database_url="neptune-graph://g-abc123",
        )

    assert COMMUNITY_REPOSITORY in str(error.value)


@pytest.mark.parametrize(
    ("provider", "url"),
    [
        ("neptune_analytics", "neptune-graph://g-abc123"),
        ("unregistered_vector_db", ""),
        ("unregistered_vector_db", "s3://bucket/vectors"),
        ("unregistered_vector_db", "az://container/vectors"),
    ],
)
def test_unsupported_vector_provider_is_reported_first(provider, url):
    original = get_embedding_context_config()
    original_encoding = original.embedding_encoding_format
    original_fields = original.model_fields_set.copy()
    invalid_config = original.model_copy(update={"embedding_encoding_format": "invalid"})
    token = embedding_config.set(invalid_config)
    try:
        with pytest.raises(OSError) as error:
            vector_factory.create_vector_engine(
                vector_db_provider=provider, vector_db_url=url, vector_db_name=""
            )
    finally:
        embedding_config.reset(token)

    assert get_embedding_context_config() is original
    assert original.embedding_encoding_format == original_encoding
    assert original.model_fields_set == original_fields
    supported = [*vector_factory.supported_databases, "LanceDB", "PGVector", "Turso"]
    assert str(error.value) == (
        f"Unsupported vector database provider: {provider}. "
        f"Supported providers are: {', '.join(supported)}. "
        f"Other providers are community adapters that must be installed and registered first: {COMMUNITY_REPOSITORY}"
    )
