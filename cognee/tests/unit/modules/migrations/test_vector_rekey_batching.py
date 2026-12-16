"""Batching contract of the migrations' shared vector re-embed path.

``index_data_points_batched`` must mirror cognify's own write path
(``cognee/tasks/storage/index_data_points.py``): embedding-engine-sized
batches, concurrency bounded by the process-wide batch slots
(``EMBEDDING_MAX_CONCURRENT_REQUESTS``).
One unbatched call over a whole collection is what providers reject
(OpenAI caps an embeddings request at 300k tokens total).
"""

import asyncio
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import JSON, Column, Delete, MetaData, Select, String, Table
from sqlalchemy.dialects import postgresql

import cognee.infrastructure.databases.vector.embeddings.config as embedding_config_module
import cognee.modules.migrations.versions._vector_rekey as vector_rekey_module
from cognee.modules.migrations.versions._vector_rekey import (
    PGVECTOR_QUERY_BATCH_SIZE,
    RekeyedPoint,
    index_data_points_batched,
    rekey_pgvector,
)
from cognee.shared import rate_limiting


def _make_points(count: int) -> list:
    return [RekeyedPoint(text=f"text {i}") for i in range(count)]


def _make_engine(batch_size: int) -> AsyncMock:
    engine = AsyncMock()
    engine.embedding_engine.get_batch_size = MagicMock(return_value=batch_size)
    return engine


@contextmanager
def _config_patch(batch_bound: int):
    """Set the request cap, which the bound on admitted batches follows, with fresh
    process-wide slots."""
    config = SimpleNamespace(embedding_max_concurrent_requests=batch_bound, embedding_dimensions=4)
    with (
        patch.object(embedding_config_module, "get_embedding_config", lambda: config),
        patch.object(rate_limiting, "_concurrency_state", {}),
    ):
        yield


@pytest.mark.asyncio
async def test_splits_into_batches_of_engine_batch_size():
    points = _make_points(25)
    engine = _make_engine(batch_size=10)

    with _config_patch(150):
        await index_data_points_batched(engine, "DocumentChunk", "text", points)

    calls = engine.index_data_points.await_args_list
    assert len(calls) == 3
    batches = [call.args[2] for call in calls]
    assert [len(batch) for batch in batches] == [10, 10, 5]
    # Every point indexed exactly once, under the caller's collection kind/field.
    indexed = [point for batch in batches for point in batch]
    assert [point.text for point in indexed] == [point.text for point in points]
    assert all(call.args[:2] == ("DocumentChunk", "text") for call in calls)


@pytest.mark.asyncio
async def test_first_batch_settles_before_others_start():
    """The first batch runs alone so collection creation / lazy schema
    migration settles before concurrent upserts (a concurrent get_collection
    during LanceDB's mismatch-triggered table rewrite raises
    CollectionNotFoundError)."""
    events = []

    async def _index(*args, **kwargs):
        events.append("start")
        await asyncio.sleep(0)
        events.append("end")

    engine = _make_engine(batch_size=2)
    engine.index_data_points = AsyncMock(side_effect=_index)

    with _config_patch(150):
        await index_data_points_batched(engine, "DocumentChunk", "text", _make_points(10))

    assert engine.index_data_points.await_count == 5
    # First call fully completes before any other call starts.
    assert events[0] == "start" and events[1] == "end"


@pytest.mark.asyncio
async def test_concurrent_batches_bounded_by_the_batch_bound():
    """Concurrent batches = the request cap, EMBEDDING_MAX_CONCURRENT_REQUESTS."""
    in_flight = 0
    peak = 0

    async def _index(*args, **kwargs):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0)
        in_flight -= 1

    engine = _make_engine(batch_size=2)
    engine.index_data_points = AsyncMock(side_effect=_index)

    with _config_patch(3):
        await index_data_points_batched(engine, "EdgeType", "relationship_name", _make_points(20))

    assert peak == 3


@pytest.mark.asyncio
async def test_batch_size_above_the_cap_still_runs():
    """A batch larger than the batch bound still runs, not deadlocks."""
    engine = _make_engine(batch_size=100)

    with _config_patch(10):
        await index_data_points_batched(engine, "Triplet", "text", _make_points(5))

    assert engine.index_data_points.await_count == 1


@pytest.mark.asyncio
async def test_no_points_makes_no_calls():
    engine = _make_engine(batch_size=10)

    with _config_patch(150):
        await index_data_points_batched(engine, "DocumentChunk", "text", [])

    engine.index_data_points.assert_not_awaited()
    engine.embedding_engine.get_batch_size.assert_not_called()


# ---------------------------------------------------------------------------
# rekey_pgvector: the SELECT ... WHERE id IN (...) lookups must be chunked so
# a namespace collision of >32,767 distinct edge texts never exceeds asyncpg's
# bound-argument cap, while merge-by-delete and multi-old-to-one-new
# semantics are preserved exactly.
# ---------------------------------------------------------------------------


def _make_rekey_table() -> Table:
    return Table(
        "EdgeType_relationship_name",
        MetaData(),
        Column("id", String, primary_key=True),
        Column("payload", JSON),
    )


def _store_for(id_map: dict, pre_existing: tuple[str, ...] = ()) -> dict[str, dict]:
    store = {old_id: {"id": old_id, "relationship": f"rel {i}"} for i, old_id in enumerate(id_map)}
    for new_id in pre_existing:
        store[new_id] = {"id": new_id, "relationship": "pre-existing"}
    return store


class _FakePgVectorSession:
    """In-memory stand-in for the async SQLAlchemy session over the rekey table.

    Records every IN-list size and enforces Postgres primary-key uniqueness, so
    a duplicate-key regression (moving a row onto an already-occupied id)
    fails the test instead of being silently merged.
    """

    def __init__(self, store: dict[str, dict]):
        self.store = store
        self.new_id_in_batches: list[list[str]] = []
        self.old_id_in_batches: list[list[str]] = []
        self.deleted_ids: list[str] = []
        self.updated: list[tuple[str, str]] = []
        self.committed = False

    async def execute(self, stmt):
        compiled = stmt.compile(dialect=postgresql.dialect())
        if isinstance(stmt, Select):
            batch = list(compiled.params["id_1"])
            if len(stmt.selected_columns) == 1:  # existing-new-id lookup
                self.new_id_in_batches.append(batch)
                return SimpleNamespace(scalars=lambda: [id_ for id_ in batch if id_ in self.store])
            self.old_id_in_batches.append(batch)  # old-row fetch
            return SimpleNamespace(
                all=lambda: [
                    SimpleNamespace(id=id_, payload=self.store[id_])
                    for id_ in batch
                    if id_ in self.store
                ]
            )
        if isinstance(stmt, Delete):
            old_id = compiled.params["id_1"]
            del self.store[old_id]
            self.deleted_ids.append(old_id)
            return SimpleNamespace(rowcount=1)
        old_id = compiled.params["id_1"]
        new_id = compiled.params["id"]
        payload = compiled.params["payload"]
        assert new_id not in self.store, (
            f"duplicate key: moving {old_id!r} onto already-present {new_id!r}"
        )
        del self.store[old_id]
        self.store[new_id] = payload
        self.updated.append((old_id, new_id))
        return SimpleNamespace(rowcount=1)

    async def commit(self):
        self.committed = True


def _make_pgvector_engine(table: Table, session: _FakePgVectorSession):
    engine = SimpleNamespace()
    engine.get_table = AsyncMock(return_value=table)

    @asynccontextmanager
    async def get_async_session():
        yield session

    engine.get_async_session = get_async_session
    return engine


@pytest.mark.asyncio
async def test_rekey_pgvector_chunks_in_queries_above_batch_size():
    """>2x the batch size of ids must be split, IN-lists stay <= the batch size."""
    count = 2 * PGVECTOR_QUERY_BATCH_SIZE + 505  # 2,505 at the default 1000
    id_map = {f"old-{i}": f"new-{i}" for i in range(count)}
    table = _make_rekey_table()
    session = _FakePgVectorSession(_store_for(id_map))

    await rekey_pgvector(
        _make_pgvector_engine(table, session), "EdgeType_relationship_name", id_map
    )

    expected = [PGVECTOR_QUERY_BATCH_SIZE] * (count // PGVECTOR_QUERY_BATCH_SIZE)
    if count % PGVECTOR_QUERY_BATCH_SIZE:
        expected.append(count % PGVECTOR_QUERY_BATCH_SIZE)
    assert [len(batch) for batch in session.new_id_in_batches] == expected
    assert [len(batch) for batch in session.old_id_in_batches] == expected
    for batch in session.new_id_in_batches + session.old_id_in_batches:
        assert len(batch) <= PGVECTOR_QUERY_BATCH_SIZE
    # Every row moved to its new id with the payload id rewritten.
    assert len(session.updated) == count
    assert session.deleted_ids == []
    assert set(session.store) == {f"new-{i}" for i in range(count)}
    assert all(session.store[new_id]["id"] == new_id for new_id in session.store)
    assert session.committed


@pytest.mark.asyncio
async def test_rekey_pgvector_deduplicates_new_ids_preserving_order(monkeypatch):
    monkeypatch.setattr(vector_rekey_module, "PGVECTOR_QUERY_BATCH_SIZE", 2)
    id_map = {
        "old1": "newA",
        "old2": "newB",
        "old3": "newA",
        "old4": "newC",
        "old5": "newB",
    }
    table = _make_rekey_table()
    session = _FakePgVectorSession(_store_for(id_map))

    await rekey_pgvector(
        _make_pgvector_engine(table, session), "EdgeType_relationship_name", id_map
    )

    # Deduplicated and order-preserved, chunked at the patched size.
    assert session.new_id_in_batches == [["newA", "newB"], ["newC"]]
    assert session.updated == [("old1", "newA"), ("old2", "newB"), ("old4", "newC")]
    assert session.deleted_ids == ["old3", "old5"]
    assert set(session.store) == {"newA", "newB", "newC"}
    assert all(session.store[new_id]["id"] == new_id for new_id in session.store)
    assert session.committed


@pytest.mark.asyncio
async def test_rekey_pgvector_merge_by_delete_when_target_exists(monkeypatch):
    monkeypatch.setattr(vector_rekey_module, "PGVECTOR_QUERY_BATCH_SIZE", 2)
    id_map = {
        "old1": "newA",
        "old2": "newB",
        "old3": "newC",
        "old4": "newD",
        "old5": "newE",
    }
    # Pre-existing targets span different chunks (chunk 1 and chunk 2).
    table = _make_rekey_table()
    session = _FakePgVectorSession(_store_for(id_map, pre_existing=("newB", "newD")))

    await rekey_pgvector(
        _make_pgvector_engine(table, session), "EdgeType_relationship_name", id_map
    )

    # Pre-existing target rows untouched; their old rows merge away.
    assert session.deleted_ids == ["old2", "old4"]
    assert session.updated == [("old1", "newA"), ("old3", "newC"), ("old5", "newE")]
    assert session.store["newB"] == {"id": "newB", "relationship": "pre-existing"}
    assert session.store["newD"] == {"id": "newD", "relationship": "pre-existing"}
    for old_id in ("old1", "old2", "old3", "old4", "old5"):
        assert old_id not in session.store
    assert session.committed


@pytest.mark.asyncio
async def test_rekey_pgvector_two_old_ids_to_one_new_id_across_chunks(monkeypatch):
    monkeypatch.setattr(vector_rekey_module, "PGVECTOR_QUERY_BATCH_SIZE", 2)
    shared_new = "shared-new"
    id_map = {
        "old_0": shared_new,  # chunk 1
        "old_1": "n1",
        "old_2": "n2",  # chunk 2
        "old_3": shared_new,  # chunk 2 — same target as old_0
        "old_4": "n3",
    }
    table = _make_rekey_table()
    session = _FakePgVectorSession(_store_for(id_map))

    await rekey_pgvector(
        _make_pgvector_engine(table, session), "EdgeType_relationship_name", id_map
    )

    # old_0 moves first, old_3 merges away — no duplicate key, no second move.
    assert session.updated == [
        ("old_0", shared_new),
        ("old_1", "n1"),
        ("old_2", "n2"),
        ("old_4", "n3"),
    ]
    assert session.deleted_ids == ["old_3"]
    assert sum(batch.count(shared_new) for batch in session.new_id_in_batches) == 1
    assert set(session.store) == {shared_new, "n1", "n2", "n3"}
    assert session.store[shared_new] == {"id": shared_new, "relationship": "rel 0"}
    assert "old_0" not in session.store and "old_3" not in session.store
    assert session.committed
