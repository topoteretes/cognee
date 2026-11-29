"""The edge-text collection removal and the pgvector 1-bit index migrations, without a store."""

import asyncio

import pytest

from cognee.modules.migrations.migration import MigrationContext
from cognee.modules.migrations.versions import pgvector_bit_indexes, remove_edge_text_vectors


class _VectorStore:
    def __init__(self):
        self.deleted: list[str] = []

    async def delete_collection(self, collection_name: str) -> None:
        self.deleted.append(collection_name)


def test_edge_text_collection_is_deleted_from_the_vector_store():
    store = _VectorStore()
    asyncio.run(remove_edge_text_vectors.migrate(MigrationContext(None, store)))
    assert store.deleted == ["EdgeType_relationship_name"]


def test_bit_index_names_match_the_adapters():
    pytest.importorskip("asyncpg")
    from cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter import hnsw_index_name

    for table in ("Entity_name", "A" * 70 + "_text"):
        assert pgvector_bit_indexes._bit_index_name(table) == hnsw_index_name(table)


def test_full_precision_index_names_match_the_earlier_migration():
    from cognee.modules.migrations.versions.pgvector_hnsw_indexes import _frozen_index_name

    for table in ("Entity_name", "A" * 70 + "_text"):
        assert pgvector_bit_indexes._full_index_name(table) == _frozen_index_name(table)


def test_bit_index_statement_matches_the_adapters():
    pytest.importorskip("asyncpg")
    from cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter import (
        hnsw_index_statement,
    )

    assert pgvector_bit_indexes._bit_index_statement("Entity_name", 1024) == hnsw_index_statement(
        "Entity_name", 1024
    )


def test_full_precision_index_is_built_as_the_earlier_adapter_built_it():
    statement = pgvector_bit_indexes._full_index_statement
    assert "USING hnsw (vector vector_cosine_ops)" in statement("t", "vector", 1024)
    assert "(vector::halfvec(3072)) halfvec_cosine_ops" in statement("t", "vector", 3072)
    assert "USING hnsw (vector halfvec_cosine_ops)" in statement("t", "halfvec", 3072)
    assert statement("t", "halfvec", 5000) is None


def test_other_vector_backends_are_left_alone():
    class LanceDBAdapter:
        pass

    asyncio.run(pgvector_bit_indexes.migrate(MigrationContext(None, LanceDBAdapter())))
    asyncio.run(pgvector_bit_indexes.downgrade(MigrationContext(None, LanceDBAdapter())))
