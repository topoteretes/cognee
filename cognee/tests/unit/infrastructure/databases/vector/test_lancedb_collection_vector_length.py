"""Shorter vectors per collection (``VECTOR_COLLECTION_DIMENSIONS``) on a local LanceDB."""

import hashlib
import json
import math
from uuid import uuid4

import pytest

from cognee.infrastructure.databases.vector.collection_vector_length import shorten_vector
from cognee.infrastructure.databases.vector.config import get_vectordb_config
from cognee.infrastructure.databases.vector.exceptions import CollectionVectorLengthMismatchError
from cognee.infrastructure.engine import DataPoint
from cognee.modules.search.dataset_routing import index as routing_index
from cognee.tasks.storage.reembed_collections import (
    get_reembeddable_collection_names,
    replace_collections,
    stage_collections,
)

try:
    from cognee.infrastructure.databases.vector.lancedb.LanceDBAdapter import LanceDBAdapter

    HAS_LANCEDB = True
except ModuleNotFoundError:
    HAS_LANCEDB = False

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(not HAS_LANCEDB, reason="lancedb not installed"),
]

MODEL_LENGTH = 16
SHORT = 8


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


class _Person(DataPoint):
    name: str
    metadata: dict = {"index_fields": ["name"]}


@pytest.fixture
def lengths(monkeypatch):
    def set_lengths(value: dict[str, int]) -> None:
        monkeypatch.setenv("VECTOR_COLLECTION_DIMENSIONS", json.dumps(value))
        get_vectordb_config.cache_clear()

    yield set_lengths
    monkeypatch.delenv("VECTOR_COLLECTION_DIMENSIONS", raising=False)
    get_vectordb_config.cache_clear()


async def _width(adapter, collection_name: str) -> int:
    collection = await adapter.get_collection(collection_name)
    return (await collection.schema()).field("vector").type.list_size


async def test_a_collection_set_shorter_stores_and_searches_cut_vectors(tmp_path, lengths):
    lengths({"_Person_name": SHORT})
    adapter = LanceDBAdapter(url=str(tmp_path / "db"), api_key=None, embedding_engine=_Embeddings())
    people = [_Person(name=name) for name in ("Ada", "Grace", "Hedy")]
    await adapter.index_data_points("_Person", "name", people)
    await adapter.index_data_points("_Other", "name", [_Person(name="Other")])

    assert adapter.embedding_engine.embedded == ["Ada", "Grace", "Hedy", "Other"]
    assert await _width(adapter, "_Person_name") == SHORT
    assert await _width(adapter, "_Other_name") == MODEL_LENGTH
    assert await adapter.get_stored_vector_size() == MODEL_LENGTH

    (row,) = await adapter.retrieve("_Person_name", [str(people[0].id)], include_vector=True)
    assert list(row.payload["vector"]) == pytest.approx(
        shorten_vector(_Embeddings.vector("Ada"), SHORT), abs=2e-3
    )
    assert math.sqrt(sum(v * v for v in row.payload["vector"])) == pytest.approx(1, abs=2e-3)

    (hit,) = await adapter.search("_Person_name", query_text="Ada", limit=1)
    assert hit.id == people[0].id and hit.score == pytest.approx(0, abs=1e-3)
    batches = await adapter.batch_search("_Person_name", ["Grace", "Hedy"], limit=1)
    assert [batch[0].id for batch in batches] == [people[1].id, people[2].id]
    scores = await adapter.score_by_ids(
        "_Person_name", [str(p.id) for p in people], _Embeddings.vector("Hedy")
    )
    assert min(scores, key=lambda scored: scored.score).id == people[2].id
    (per_query,) = await adapter.score_by_ids_batch(
        "_Person_name", [str(people[1].id)], [_Embeddings.vector("Grace")]
    )
    assert per_query[0].score == pytest.approx(0, abs=1e-3)

    point_id = str(uuid4())
    point = {
        "id": point_id,
        "vector": _Embeddings.vector("raw"),
        "payload": {"id": point_id, "text": "raw"},
    }
    await adapter.upsert_raw_vectors("_Person_name", [point])
    (scored,) = await adapter.score_by_ids("_Person_name", [point["id"]], point["vector"])
    assert scored.score == pytest.approx(0, abs=1e-3)


async def test_a_collection_keeps_its_length_until_it_is_reembedded(tmp_path, lengths):
    lengths({})
    adapter = LanceDBAdapter(url=str(tmp_path / "db"), api_key=None, embedding_engine=_Embeddings())
    people = [_Person(name=name) for name in ("Ada", "Grace")]
    await adapter.index_data_points("_Person", "name", people)

    lengths({"_Person_name": SHORT})
    with pytest.raises(CollectionVectorLengthMismatchError):
        await adapter.search("_Person_name", query_text="Ada", limit=1)
    with pytest.raises(CollectionVectorLengthMismatchError):
        await adapter.index_data_points("_Person", "name", [_Person(name="Hedy")])
    with pytest.raises(CollectionVectorLengthMismatchError):
        await adapter.score_by_ids("_Person_name", [str(people[0].id)], _Embeddings.vector("x"))

    names = await get_reembeddable_collection_names(adapter)
    await stage_collections(adapter, names)
    await replace_collections(adapter, names)
    assert await _width(adapter, "_Person_name") == SHORT
    (hit,) = await adapter.search("_Person_name", query_text="Ada", limit=1)
    assert hit.id == people[0].id and hit.score == pytest.approx(0, abs=1e-3)


async def test_shared_routing_width_is_rebuilt_before_routes_are_refreshed(
    tmp_path, lengths, monkeypatch
):
    lengths({})
    name = "DatasetRoute_text"
    adapter = LanceDBAdapter(str(tmp_path / "db"), None, _Embeddings())
    route_ids = [str(uuid4()), str(uuid4())]
    await adapter.upsert_raw_vectors(
        name,
        [
            {"id": key, "vector": [3.0, 4.0] + [1.0] * 14, "payload": {"id": key, "text": key}}
            for key in route_ids
        ],
    )

    async def route_engine():
        return adapter

    monkeypatch.setattr(routing_index, "get_dataset_route_engine", route_engine)
    monkeypatch.setattr(routing_index, "backend_access_control_enabled", lambda: True)
    lengths({name: 2, "GlobalContextSummary_text": 2})
    assert not await routing_index.routing_width_matches(adapter)
    await routing_index.prepare_dataset_route_width(adapter)
    assert await routing_index.routing_width_matches(adapter)
    rows = await adapter.retrieve(name, route_ids, include_vector=True)
    assert {str(row.id) for row in rows} == set(route_ids)
    for row in rows:
        assert row.payload["text"] == str(row.id)
        assert row.payload["vector"] == pytest.approx([0.6, 0.8], abs=1e-3)
    await adapter.upsert_raw_vectors(
        name,
        [
            {
                "id": route_ids[0],
                "vector": [0.0, 1.0],
                "payload": {"id": route_ids[0], "text": "new"},
            }
        ],
    )
    assert len(await adapter.retrieve(name, route_ids)) == 2


async def test_a_routing_width_raised_above_the_stored_one_leaves_routing_off(
    tmp_path, lengths, monkeypatch
):
    name = "DatasetRoute_text"
    lengths({name: 2, "GlobalContextSummary_text": 2})
    adapter = LanceDBAdapter(str(tmp_path / "db"), None, _Embeddings())
    key = str(uuid4())
    await adapter.upsert_raw_vectors(
        name, [{"id": key, "vector": [0.6, 0.8], "payload": {"id": key, "text": key}}]
    )

    async def route_engine():
        return adapter

    monkeypatch.setattr(routing_index, "get_dataset_route_engine", route_engine)
    monkeypatch.setattr(routing_index, "backend_access_control_enabled", lambda: True)
    lengths({name: 4, "GlobalContextSummary_text": 4})
    await routing_index.prepare_dataset_route_width(adapter)
    assert await adapter.get_collection_vector_size(name) == 2
    assert len(await adapter.retrieve(name, [key])) == 1
    assert not await routing_index.routing_width_matches(adapter)


async def test_routes_of_another_model_are_not_shortened(tmp_path, lengths, monkeypatch):
    name = "DatasetRoute_text"
    lengths({})
    other_model = _Embeddings()
    other_model.get_vector_size = lambda: 12
    key = str(uuid4())
    await LanceDBAdapter(str(tmp_path / "db"), None, other_model).upsert_raw_vectors(
        name, [{"id": key, "vector": [1.0] * 12, "payload": {"id": key, "text": key}}]
    )
    adapter = LanceDBAdapter(str(tmp_path / "db"), None, _Embeddings())

    async def route_engine():
        return adapter

    monkeypatch.setattr(routing_index, "get_dataset_route_engine", route_engine)
    monkeypatch.setattr(routing_index, "backend_access_control_enabled", lambda: True)
    lengths({name: 2, "GlobalContextSummary_text": 2})
    await routing_index.prepare_dataset_route_width(adapter)
    assert await adapter.get_collection_vector_size(name) == 12
    assert not await routing_index.routing_width_matches(adapter)
