"""Shorter vectors per collection (``VECTOR_COLLECTION_DIMENSIONS``) on live Postgres.

The pgvector adapter: a collection the setting names
keeps the first numbers of each vector, made unit length again, next to collections at
the model's length; every method that takes or returns its vectors uses that length;
a collection keeps the length it was created with until a re-embed rebuilds it.

Requires a running Postgres with pgvector (the ``DB_*`` settings). Each test works in a
schema of its own, dropped afterwards. Embeddings are a deterministic stub that counts
the texts it embeds.
"""

import hashlib
import json
import math
import os
from unittest.mock import patch
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from cognee.infrastructure.databases.vector.collection_vector_length import shorten_vector
from cognee.infrastructure.databases.vector.config import get_vectordb_config
from cognee.infrastructure.databases.vector.exceptions import CollectionVectorLengthMismatchError
from cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter import PGVectorAdapter
from cognee.infrastructure.engine import DataPoint
from cognee.modules.chunking.models import DocumentChunk
from cognee.modules.data.processing.document_types import TextDocument
from cognee.modules.engine.models import Entity, EntityType
from cognee.modules.graph.utils import get_graph_from_model
from cognee.modules.graph.utils.prepare_edges_for_storage import ensure_default_edge_properties
from cognee.tasks.storage.reembed_collections import (
    get_reembeddable_collection_names,
    replace_collections,
    stage_collections,
)

pytestmark = pytest.mark.asyncio

MODEL_LENGTH = 16
SHORT = 8


def _url() -> str:
    username = os.environ.get("DB_USERNAME", "cognee")
    password = os.environ.get("DB_PASSWORD", "cognee")
    host = os.environ.get("DB_HOST", "localhost")
    port = os.environ.get("DB_PORT", "5432")
    database = os.environ.get("DB_NAME", "cognee_db")
    return f"postgresql+asyncpg://{username}:{password}@{host}:{port}/{database}"


class _Embeddings:
    """Deterministic vectors of ``MODEL_LENGTH`` numbers; counts the texts it embeds."""

    model = "stub"

    def __init__(self):
        self.embedded: list[str] = []

    def get_vector_size(self) -> int:
        return MODEL_LENGTH

    def get_batch_size(self) -> int:
        return 100

    @staticmethod
    def vector(value: str) -> list[float]:
        digest = hashlib.sha256(value.encode()).digest()
        return [(digest[index] - 127.5) / 127.5 for index in range(MODEL_LENGTH)]

    async def embed_text(self, texts: list[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        return [self.vector(value) for value in texts]


@pytest.fixture
def lengths(monkeypatch):
    """Set ``VECTOR_COLLECTION_DIMENSIONS`` for the test; empty again afterwards."""

    def set_lengths(value: dict[str, int]) -> None:
        monkeypatch.setenv("VECTOR_COLLECTION_DIMENSIONS", json.dumps(value))
        get_vectordb_config.cache_clear()

    yield set_lengths
    monkeypatch.delenv("VECTOR_COLLECTION_DIMENSIONS", raising=False)
    get_vectordb_config.cache_clear()


@pytest_asyncio.fixture
async def schema_of():
    """Make an adapter in a schema of its own; the schemas are dropped afterwards."""
    created = []

    async def make():
        schema = f"length_test_{uuid4().hex[:10]}"
        adapter = PGVectorAdapter(_url(), None, _Embeddings(), schema=schema)
        async with adapter.engine.begin() as connection:
            await connection.execute(text(f"CREATE SCHEMA IF NOT EXISTS {schema}"))
        created.append((adapter, schema))
        return adapter

    yield make
    for adapter, schema in created:
        async with adapter.engine.begin() as connection:
            await connection.execute(text(f"DROP SCHEMA IF EXISTS {schema} CASCADE"))
        await adapter.close()


async def _rows(adapter, statement: str, **params) -> list:
    async with adapter.engine.connect() as connection:
        return (await connection.execute(text(statement), params)).all()


def _norm(vector) -> float:
    return math.sqrt(sum(value * value for value in vector))


async def _graph(names: list[str]):
    """A chunk containing one entity per name, every entity of one type."""
    document = TextDocument(
        name="doc.txt", raw_data_location="x", external_metadata=None, mime_type="t"
    )
    person = EntityType(name="person", description="a person")
    entities = [Entity(name=name, description=f"{name} wrote", is_a=person) for name in names]
    chunk = DocumentChunk(
        text=" ".join(names) + " wrote programs.",
        chunk_size=3,
        chunk_index=0,
        cut_type="x",
        is_part_of=document,
        contains=entities,
    )
    nodes, edges = await get_graph_from_model(
        chunk, added_nodes={}, added_edges={}, visited_properties={}
    )
    return nodes, ensure_default_edge_properties(edges, nodes=nodes), entities, chunk


async def test_a_collection_keeps_its_length_until_it_is_reembedded(schema_of, lengths):
    lengths({})
    adapter = await schema_of()
    _nodes, _edges, entities, _chunk = await _graph(["Ada", "Grace"])
    await adapter.index_data_points("Entity", "name", entities)

    lengths({"Entity_name": SHORT})
    with pytest.raises(CollectionVectorLengthMismatchError) as refused:
        await adapter.search("Entity_name", query_text="Ada", limit=1)
    assert refused.value.collection_name == "Entity_name"
    assert (refused.value.stored_dimensions, refused.value.configured_dimensions) == (
        MODEL_LENGTH,
        SHORT,
    )
    assert "reembed_dataset" in str(refused.value)
    newcomer = Entity(name="Hedy", description="Hedy wrote", is_a=entities[0].is_a)
    with pytest.raises(CollectionVectorLengthMismatchError):
        await adapter.index_data_points("Entity", "name", [newcomer])
    with pytest.raises(CollectionVectorLengthMismatchError):
        await adapter.score_by_ids("Entity_name", [str(entities[0].id)], _Embeddings.vector("x"))

    # A re-embed rebuilds every collection at the length set now.
    names = await get_reembeddable_collection_names(adapter)
    await stage_collections(adapter, names)
    await replace_collections(adapter, names)
    (hit,) = await adapter.search("Entity_name", query_text="Ada", limit=1)
    assert hit.id == entities[0].id and hit.score == pytest.approx(0, abs=1e-3)
    (row,) = await adapter.retrieve("Entity_name", [str(entities[0].id)], include_vector=True)
    assert len(row.payload["vector"]) == SHORT
    # Read from the collections that keep the model's length: here there are none.
    assert await adapter.get_stored_vector_size() is None


async def test_pgvector_keeps_shorter_vectors_for_the_collections_set(schema_of, lengths):
    lengths({"Entity_name": SHORT, "DatasetRoute_text": SHORT, "GlobalContextSummary_text": SHORT})
    adapter = await schema_of()
    _nodes, _edges, entities, chunk = await _graph(["Ada", "Grace", "Hedy"])
    await adapter.index_data_points("Entity", "name", entities)
    await adapter.index_data_points("DocumentChunk", "text", [chunk])
    assert sorted(adapter.embedding_engine.embedded) == sorted(["Ada", "Grace", "Hedy", chunk.text])
    widths = dict(
        await _rows(
            adapter,
            "SELECT c.relname, format_type(a.atttypid, a.atttypmod) FROM pg_attribute a "
            "JOIN pg_class c ON c.oid = a.attrelid JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = current_schema() AND a.attname = 'vector' "
            "AND NOT c.relispartition",
        )
    )
    assert widths == {"Entity_name": f"halfvec({SHORT})", "DocumentChunk_text": "halfvec(16)"}
    index = (
        await _rows(
            adapter,
            "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema() "
            "AND tablename = 'Entity_name' AND indexname LIKE '%bit_hnsw'",
        )
    )[0][0]
    assert f"::bit({SHORT})" in index
    assert await adapter.get_stored_vector_size() == MODEL_LENGTH

    (hit,) = await adapter.search("Entity_name", query_text="Ada", limit=1)
    assert hit.id == entities[0].id and hit.score == pytest.approx(0, abs=1e-3)
    everything = await adapter.search("Entity_name", query_text="Grace", limit=None)
    assert everything[0].id == entities[1].id and len(everything) == 3
    batches = await adapter.batch_search("Entity_name", ["Grace", "Hedy"], limit=1)
    assert [batch[0].id for batch in batches] == [entities[1].id, entities[2].id]
    (per_query,) = await adapter.score_by_ids_batch(
        "Entity_name", [str(entities[2].id)], [_Embeddings.vector("Hedy")]
    )
    assert per_query[0].score == pytest.approx(0, abs=1e-3)
    (row,) = await adapter.retrieve("Entity_name", [str(entities[0].id)], include_vector=True)
    assert row.payload["vector"] == pytest.approx(
        shorten_vector(_Embeddings.vector("Ada"), SHORT), abs=2e-3
    )

    full = {"id": str(uuid4()), "vector": _Embeddings.vector("route"), "payload": {"text": "r"}}
    await adapter.upsert_raw_vectors("DatasetRoute_text", [full])
    (scored,) = await adapter.score_by_ids("DatasetRoute_text", [full["id"]], full["vector"])
    assert scored.score == pytest.approx(0, abs=1e-3)


async def test_shortening_shared_routes_preserves_rows_and_rebuilds_partition_indexes(
    schema_of, lengths
):
    lengths({})
    adapter = await schema_of()
    name = "DatasetRoute_text"
    route_ids = [str(uuid4()), str(uuid4())]
    await adapter.upsert_raw_vectors(
        name,
        [
            {"id": key, "vector": [3.0, 4.0] + [1.0] * 14, "payload": {"text": key}}
            for key in route_ids
        ],
    )
    lengths({name: 2, "GlobalContextSummary_text": 2})
    with (
        patch(f"{PGVectorAdapter.__module__}.hnsw_index_statement", return_value="SELECT 1 / 0"),
        pytest.raises(DBAPIError, match="division by zero"),
    ):
        await adapter.shorten_collection_vectors(name, 2)
    assert await adapter.get_collection_vector_size(name) == MODEL_LENGTH
    assert len(await adapter.retrieve(name, route_ids)) == 2
    await adapter.shorten_collection_vectors(name, 2)
    assert await adapter.get_collection_vector_size(name) == 2
    rows = await adapter.retrieve(name, route_ids, include_vector=True)
    assert {str(row.id) for row in rows} == set(route_ids)
    for row in rows:
        assert row.payload["text"] == str(row.id)
        assert row.payload["vector"] == pytest.approx([0.6, 0.8], abs=1e-3)
    indexes = await _rows(
        adapter,
        "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema() "
        "AND tablename = 'DatasetRoute_text' AND indexname LIKE '%bit_hnsw'",
    )
    assert len(indexes) == 1 and "::bit(2)" in indexes[0][0]
    with pytest.raises(ValueError, match="Cannot shorten"):
        await adapter.shorten_collection_vectors(name, 4)
    assert await adapter.get_collection_vector_size(name) == 2
