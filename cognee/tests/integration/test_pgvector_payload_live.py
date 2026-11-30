"""pgvector index rows against a live Postgres: what a row stores of its payload, and that
every read gives the payload back as it was written.

A row keeps only the payload fields that differ from ``IndexSchema``'s defaults; a row for
a node the graph holds (``text_in_graph``) also keeps no copy of its text, which a read
takes from the node. The graph is a stand-in with the nodes' fields. No LLM or embedding
calls. Skipped unless ``TEST_PGVECTOR_URL`` is set.
"""

from __future__ import annotations

import os
import random
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import text

from cognee.infrastructure.engine import DataPoint

PG_URL = os.getenv("TEST_PGVECTOR_URL")

pytestmark = [
    pytest.mark.skipif(not PG_URL, reason="TEST_PGVECTOR_URL not set"),
    pytest.mark.asyncio,
]

try:
    from cognee.infrastructure.databases.vector.payload_text_from_graph import (
        TEXT_FIELD,
        TEXT_HASH,
    )
    from cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter import (
        PGVectorAdapter,
    )
except ModuleNotFoundError:  # postgres extra not installed
    pytestmark.append(pytest.mark.skip(reason="pgvector extra not installed"))

DIMENSIONS = 8


class _Embeddings:
    """Embeddings that differ on every call, so a kept vector is told apart from a new one."""

    def __init__(self):
        self.embedded: dict[str, list[list[float]]] = {}

    def get_vector_size(self) -> int:
        return DIMENSIONS

    def get_batch_size(self) -> int:
        return 100

    async def embed_text(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for value in texts:
            calls = self.embedded.setdefault(value, [])
            rng = random.Random(f"{value}:{len(calls)}")
            calls.append([rng.uniform(-1, 1) for _ in range(DIMENSIONS)])
            vectors.append(calls[-1])
        return vectors


class _Person(DataPoint):
    name: str
    metadata: dict = {"index_fields": ["name"]}


class _Graph:
    """The graph's nodes by id, as ``get_nodes`` returns them."""

    def __init__(self):
        self.nodes: dict[str, dict] = {}

    def add(self, *people: _Person) -> None:
        for person in people:
            self.nodes[str(person.id)] = {"id": str(person.id), "name": person.name, "type": "_Person"}

    async def get_nodes(self, node_ids):
        return [self.nodes[node_id] for node_id in node_ids if node_id in self.nodes]


@pytest.fixture
def embeddings():
    return _Embeddings()


@pytest.fixture
def graph(monkeypatch):
    graph = _Graph()

    async def get_graph_engine():
        return graph

    import cognee.infrastructure.databases.graph as graph_package

    monkeypatch.setattr(graph_package, "get_graph_engine", get_graph_engine)
    return graph


@pytest_asyncio.fixture
async def adapter(embeddings):
    adapter = PGVectorAdapter(connection_string=PG_URL, api_key=None, embedding_engine=embeddings)
    yield adapter
    await adapter.close()


@pytest_asyncio.fixture
async def collection(adapter):
    name = f"PayloadPerson{uuid4().hex[:10]}_name"
    yield name
    await adapter.delete_collection(name)


async def _write(adapter, collection, people, *, text_in_graph):
    index_name, field_name = collection.rsplit("_", 1)
    await adapter.index_data_points(index_name, field_name, people, text_in_graph=text_in_graph)


async def _stored(adapter, collection, person) -> dict:
    """The payload as the row holds it, not as a read gives it back."""
    async with adapter.get_async_session() as session:
        result = await session.execute(
            text(f'SELECT payload FROM "{collection}" WHERE id = :id'), {"id": person.id}
        )
        return result.scalar_one()


async def _vector(adapter, collection, person) -> list[float]:
    (row,) = await adapter.retrieve(collection, [str(person.id)], include_vector=True)
    return row.payload["vector"]


async def test_a_row_stores_only_what_differs_from_the_defaults(adapter, collection, graph):
    ada = _Person(name="Ada", belongs_to_set=["team"])
    await _write(adapter, collection, [ada], text_in_graph=False)

    stored = await _stored(adapter, collection, ada)

    assert set(stored) == {"id", "text", "type", "created_at", "updated_at", "belongs_to_set"}
    (row,) = await adapter.retrieve(collection, [str(ada.id)])
    assert row.payload["text"] == "Ada"
    assert row.payload["version"] == 1 and row.payload["importance_weight"] == 0.5
    assert row.payload["metadata"] == {"index_fields": ["text"]}


async def test_a_graph_node_row_keeps_no_text_and_every_read_gives_it_back(
    adapter, collection, graph
):
    ada, bob = _Person(name="Ada"), _Person(name="Bob")
    graph.add(ada, bob)
    await _write(adapter, collection, [ada, bob], text_in_graph=True)

    stored = await _stored(adapter, collection, ada)
    assert "text" not in stored and stored[TEXT_FIELD] == "name" and TEXT_HASH in stored

    hits = await adapter.search(collection, query_text="Ada", limit=2, include_payload=True)
    assert sorted(hit.payload["text"] for hit in hits) == ["Ada", "Bob"]
    assert all(TEXT_FIELD not in hit.payload for hit in hits)
    rows = await adapter.retrieve(collection, [str(ada.id), str(bob.id)])
    assert sorted(row.payload["text"] for row in rows) == ["Ada", "Bob"]
    (batch,) = await adapter.batch_search(collection, ["Ada"], limit=2, include_payload=True)
    assert sorted(hit.payload["text"] for hit in batch) == ["Ada", "Bob"]


async def test_a_graph_node_row_is_embedded_again_only_when_its_text_changes(
    adapter, collection, graph, embeddings
):
    person_id = uuid4()
    old, same, new = (_Person(id=person_id, name=name) for name in ("old", "old", "new"))
    graph.add(old)
    await _write(adapter, collection, [old], text_in_graph=True)
    first = await _vector(adapter, collection, old)

    await _write(adapter, collection, [same], text_in_graph=True)
    assert await _vector(adapter, collection, old) == pytest.approx(first, abs=1e-3)

    graph.add(new)
    await _write(adapter, collection, [new], text_in_graph=True)
    assert await _vector(adapter, collection, new) == pytest.approx(
        embeddings.embedded["new"][-1], abs=1e-3
    )
    (row,) = await adapter.retrieve(collection, [str(person_id)])
    assert row.payload["text"] == "new"


async def test_a_row_written_with_its_text_moves_it_to_the_graph_on_the_next_write(
    adapter, collection, graph
):
    ada = _Person(name="Ada")
    graph.add(ada)
    await _write(adapter, collection, [ada], text_in_graph=False)
    assert (await _stored(adapter, collection, ada))["text"] == "Ada"

    await _write(adapter, collection, [ada], text_in_graph=True)

    assert "text" not in await _stored(adapter, collection, ada)
    (row,) = await adapter.retrieve(collection, [str(ada.id)])
    assert row.payload["text"] == "Ada"


async def test_a_weight_left_out_as_a_default_can_still_be_updated(adapter, collection, graph):
    ada = _Person(name="Ada")
    graph.add(ada)
    await _write(adapter, collection, [ada], text_in_graph=True)

    await adapter.update_payload(collection, {str(ada.id): {"importance_weight": 0.9}})

    stored = await _stored(adapter, collection, ada)
    assert stored["importance_weight"] == 0.9 and "text" not in stored
    (row,) = await adapter.retrieve(collection, [str(ada.id)])
    assert (row.payload["importance_weight"], row.payload["text"]) == (0.9, "Ada")


async def test_a_hit_whose_node_is_gone_from_the_graph_is_left_out(adapter, collection, graph):
    ada, gone = _Person(name="Ada"), _Person(name="Gone")
    graph.add(ada)
    await _write(adapter, collection, [ada, gone], text_in_graph=True)

    hits = await adapter.search(collection, query_text="Ada", limit=2, include_payload=True)

    assert [hit.payload["text"] for hit in hits] == ["Ada"]
