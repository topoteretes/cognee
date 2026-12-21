from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

try:
    from cognee.infrastructure.databases.vector.lancedb.LanceDBAdapter import LanceDBAdapter

    HAS_LANCEDB = True
except ModuleNotFoundError:
    HAS_LANCEDB = False

try:
    from cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter import PGVectorAdapter

    HAS_PGVECTOR = True
except ModuleNotFoundError:
    HAS_PGVECTOR = False


def _vector_type():
    from pgvector.sqlalchemy import Vector

    return Vector(3)


class _DummyEmbeddingEngine:
    def get_vector_size(self):
        return 3

    async def embed_text(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]


class _AsyncContextManager:
    def __init__(self, value):
        self._value = value

    async def __aenter__(self):
        return self._value

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakeLanceQuery:
    def __init__(self, results):
        self.results = results
        self.distance_type_value = None
        self.where_value = None
        self.select_value = None

    def distance_type(self, value):
        self.distance_type_value = value
        return self

    def where(self, value):
        self.where_value = value
        return self

    def select(self, columns):
        self.select_value = columns
        return self

    def limit(self, _limit):
        return self

    async def to_list(self):
        return self.results


class _FakeLanceCollection:
    def __init__(self, results):
        self.results = results
        self.queries = []

    async def count_rows(self):
        return len(self.results)

    async def schema(self):
        # The tests' vectors have three numbers, the dummy embedding engine's length.
        import pyarrow as pa

        return pa.schema([pa.field("vector", pa.list_(pa.float16(), 3))])

    def vector_search(self, _query_vector):
        query = _FakeLanceQuery(self.results)
        self.queries.append(query)
        return query


class _FakeColumns:
    def __init__(self, columns):
        self._columns = list(columns)
        self.vector = self._columns[-1]

    def __getitem__(self, index):
        return self._columns[index]


class _FakeSession:
    def __init__(self, rows):
        self._rows = rows

    async def execute(self, _query):
        return SimpleNamespace(all=lambda: self._rows)


class _FakeQuery:
    """A select: every call returns it; ``subquery`` gives the candidate rows of the
    index path, whose columns are the selected ones."""

    def __init__(self, columns=()):
        self.columns = columns

    def where(self, *_args, **_kwargs):
        return self

    def subquery(self, *_args, **_kwargs):
        return SimpleNamespace(c=_FakeColumns(self.columns))

    def order_by(self, *_args, **_kwargs):
        return self

    def limit(self, *_args, **_kwargs):
        return self


@pytest.mark.asyncio
@pytest.mark.skipif(not HAS_LANCEDB, reason="lancedb extra is not installed")
async def test_lancedb_search_returns_raw_distance_and_uses_cosine():
    adapter = LanceDBAdapter(
        url="memory://", api_key=None, embedding_engine=_DummyEmbeddingEngine()
    )

    item_id = str(uuid4())
    collection = _FakeLanceCollection(
        [
            {"id": item_id, "payload": {"text": "x"}, "_distance": 1.42},
            {"id": str(uuid4()), "payload": {"text": "y"}, "_distance": 0.21},
        ]
    )
    adapter.get_collection = AsyncMock(return_value=collection)

    results = await adapter.search(
        collection_name="Entity_name",
        query_vector=[0.1, 0.2, 0.3],
        include_payload=True,
    )

    assert len(results) == 2
    assert [result.score for result in results] == [1.42, 0.21]
    assert any(result.score > 1.0 for result in results)
    assert collection.queries[0].distance_type_value == "cosine"


@pytest.mark.asyncio
@pytest.mark.skipif(not HAS_LANCEDB, reason="lancedb extra is not installed")
async def test_lancedb_search_with_nodeset_filter_uses_cosine():
    adapter = LanceDBAdapter(
        url="memory://", api_key=None, embedding_engine=_DummyEmbeddingEngine()
    )
    item_id = str(uuid4())
    collection = _FakeLanceCollection(
        [{"id": item_id, "payload": {"belongs_to_set": ["A"]}, "_distance": 1.11}]
    )
    adapter.get_collection = AsyncMock(return_value=collection)

    results = await adapter.search(
        collection_name="Entity_name",
        query_vector=[0.1, 0.2, 0.3],
        node_name=["A"],
        include_payload=True,
    )

    assert [result.score for result in results] == [1.11]
    assert collection.queries[0].distance_type_value == "cosine"
    assert "array_has_any" in collection.queries[0].where_value


@pytest.mark.asyncio
@pytest.mark.skipif(not HAS_LANCEDB, reason="lancedb extra is not installed")
@pytest.mark.parametrize("include_payload", [False, True])
@pytest.mark.parametrize("node_name", [None, ["A"]])
async def test_lancedb_search_never_selects_vector_column(include_payload, node_name):
    # A limit=None search reads a whole collection; selecting the vector column
    # there would materialize every stored embedding.
    adapter = LanceDBAdapter(
        url="memory://", api_key=None, embedding_engine=_DummyEmbeddingEngine()
    )
    collection = _FakeLanceCollection(
        [{"id": str(uuid4()), "payload": {"belongs_to_set": ["A"]}, "_distance": 0.3}]
    )
    adapter.get_collection = AsyncMock(return_value=collection)

    results = await adapter.search(
        collection_name="EdgeType_relationship_name",
        query_vector=[0.1, 0.2, 0.3],
        limit=None,
        include_payload=include_payload,
        node_name=node_name,
    )

    assert len(results) == 1
    expected = ["id", "payload", "_distance"] if include_payload else ["id", "_distance"]
    assert collection.queries[0].select_value == expected


@pytest.mark.asyncio
@pytest.mark.skipif(not HAS_PGVECTOR, reason="pgvector extra is not installed")
async def test_pgvector_search_returns_raw_distance(monkeypatch):
    import cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter as pg_module

    monkeypatch.setattr(pg_module, "select", lambda *args, **kwargs: _FakeQuery(args))

    adapter = PGVectorAdapter.__new__(PGVectorAdapter)
    adapter.embedding_engine = _DummyEmbeddingEngine()
    adapter._pgvector_version = AsyncMock(return_value=None)
    adapter.get_table = AsyncMock(
        return_value=SimpleNamespace(
            c=SimpleNamespace(
                id="id_col",
                vector=SimpleNamespace(
                    cosine_distance=lambda _v: SimpleNamespace(label=lambda _l: "x"),
                    # Search reads the column's type: a ``vector`` collection here.
                    type=_vector_type(),
                ),
            )
        )
    )
    adapter.get_async_session = lambda: _AsyncContextManager(
        _FakeSession(
            [
                SimpleNamespace(id=str(uuid4()), similarity=1.19),
                SimpleNamespace(id=str(uuid4()), similarity=0.51),
            ]
        )
    )

    results = await PGVectorAdapter.search(
        adapter,
        collection_name="Entity_name",
        query_vector=[0.1, 0.2, 0.3],
        limit=2,
    )

    # Rows come back sorted by the exact distance, whatever order the database used.
    assert [r.score for r in results] == [0.51, 1.19]
    assert any(r.score > 1.0 for r in results)


@pytest.mark.asyncio
@pytest.mark.skipif(not HAS_PGVECTOR, reason="pgvector extra is not installed")
@pytest.mark.parametrize("include_payload", [False, True])
@pytest.mark.parametrize("node_name", [None, ["A"]])
async def test_pgvector_search_never_selects_vector_column(monkeypatch, include_payload, node_name):
    # A limit=None search reads a whole collection; selecting the vector column
    # there decoded every stored embedding in Python and OOM-killed the process.
    import cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter as pg_module

    selected = []

    def _select(*columns, **_kwargs):
        selected.append(columns)
        return _FakeQuery(columns)

    monkeypatch.setattr(pg_module, "select", _select)

    distance = SimpleNamespace(label=lambda _l: "distance_col")
    vector_col = SimpleNamespace(cosine_distance=lambda _v: distance, type=_vector_type())
    table = SimpleNamespace(
        c=SimpleNamespace(id="id_col", payload="payload_col", vector=vector_col)
    )

    adapter = PGVectorAdapter.__new__(PGVectorAdapter)
    adapter.embedding_engine = _DummyEmbeddingEngine()
    adapter._pgvector_version = AsyncMock(return_value=None)
    adapter.get_table = AsyncMock(return_value=table)
    adapter.get_async_session = lambda: _AsyncContextManager(
        _FakeSession([SimpleNamespace(id=str(uuid4()), payload={"text": "x"}, similarity=0.3)])
    )

    results = await PGVectorAdapter.search(
        adapter,
        collection_name="EdgeType_relationship_name",
        query_vector=[0.1, 0.2, 0.3],
        limit=5,
        include_payload=include_payload,
        node_name=node_name,
    )

    assert len(results) == 1
    # Without a node-set filter the candidates of the 1-bit index are re-ranked on their
    # stored vectors inside the statement: the vector is selected in the candidate
    # subquery only, never in what the rows bring back.
    assert all(table not in columns for columns in selected)
    assert vector_col not in selected[-1]
    expected = ("id_col", "payload_col") if include_payload else ("id_col",)
    assert selected[-1] == (*expected, "distance_col")
    assert results[0].payload == ({"text": "x"} if include_payload else None)
