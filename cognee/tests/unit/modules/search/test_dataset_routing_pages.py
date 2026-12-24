"""The routing rows of a large dataset are compared and copied a page at a time.

A routing row is copied with its vector, so a build that held every row of the
dataset at once would hold every vector of its index. The stores are the fakes of
``test_dataset_routing``, with a record of how many rows each call was given.
"""

from importlib import import_module
from uuid import UUID, uuid4

import pytest

from cognee.modules.search.dataset_routing import (
    DATASET_ROUTE_COLLECTION,
    dataset_route_ids,
    sync_dataset_routes,
)
from cognee.tests.unit.modules.search.test_dataset_routing import (
    FakeEngine,
    FakeIndexStore,
    _patch,
    _summary,
)

index_module = import_module("cognee.modules.search.dataset_routing.index")


class CountingEngine(FakeEngine):
    """The routing store, remembering how many rows each read and write carried."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.read_sizes, self.write_sizes = [], []

    async def retrieve(self, collection_name, data_point_ids):
        self.read_sizes.append(len(data_point_ids))
        return await super().retrieve(collection_name, data_point_ids)

    async def upsert_raw_vectors(self, collection_name, points, payload_schema=None):
        self.write_sizes.append(len(points))
        await super().upsert_raw_vectors(collection_name, points, payload_schema)


class CountingIndexStore(FakeIndexStore):
    def __init__(self, vectors):
        super().__init__(vectors)
        self.read_sizes = []

    async def retrieve(self, collection_name, data_point_ids, *, include_vector=False):
        self.read_sizes.append(len(data_point_ids))
        return await super().retrieve(
            collection_name, data_point_ids, include_vector=include_vector
        )


def build(documents=11):
    """A dataset whose rows are unchanged, changed, missing and stale in turn."""
    dataset_id = uuid4()
    document_ids = [uuid4() for _ in range(documents)]
    root_id, *bucket_ids = dataset_route_ids(dataset_id, document_ids)
    existing, desired, vectors = {root_id: "root"}, [], {root_id: [0.5, 0.5]}
    desired.append(_summary(dataset_id, UUID(root_id), "root", is_root=True))
    for number, bucket_id in enumerate(bucket_ids):
        kind = ("unchanged", "changed", "missing", "stale")[number % 4]
        if kind != "missing":
            existing[bucket_id] = "stored text" if kind == "unchanged" else "old text"
        if kind != "stale":
            desired.append(_summary(dataset_id, UUID(bucket_id), "stored text"))
            vectors[bucket_id] = [float(number), 1.0]
    return dataset_id, document_ids, existing, desired, vectors


async def sync(monkeypatch, rows_per_step, build_result):
    dataset_id, document_ids, existing, desired, vectors = build_result
    engine = CountingEngine(existing=dict(existing))
    _patch(monkeypatch, engine, {dataset_id: document_ids})
    index_store = CountingIndexStore(vectors)
    touched = await sync_dataset_routes(str(dataset_id), desired, index_store, rows_per_step)
    return touched, engine, index_store


@pytest.mark.asyncio
async def test_no_step_reads_or_writes_more_rows_than_a_page(monkeypatch):
    touched, engine, index_store = await sync(monkeypatch, 3, build())

    # 12 addressable rows are compared three at a time.
    assert engine.read_sizes == [3, 3, 3, 3]
    # Three rows are missing and three changed: copied with their vectors in two pages.
    assert index_store.read_sizes == [3, 3]
    assert engine.write_sizes == [3, 3]
    assert len(engine.deleted) == 2  # the stale rows go in one delete: ids carry no vector
    assert touched == 8
    assert engine.compacted == [DATASET_ROUTE_COLLECTION]  # once, after every page


@pytest.mark.asyncio
@pytest.mark.parametrize("rows_per_step", [1, 2, 5])
async def test_pages_leave_the_collection_as_one_step_does(monkeypatch, rows_per_step):
    dataset = build()
    whole_touched, whole, _ = await sync(monkeypatch, 1_000, dataset)
    assert whole.write_sizes == [6]  # everything in one write when a page holds it all

    touched, paged, _ = await sync(monkeypatch, rows_per_step, dataset)

    assert touched == whole_touched
    assert paged.vectors == whole.vectors
    assert sorted(paged.deleted) == sorted(whole.deleted)
    assert sorted(row["id"] for row in paged.created) == sorted(row["id"] for row in whole.created)
    assert max(paged.write_sizes) <= rows_per_step
    assert paged.embedded == []  # still copied, never embedded again


@pytest.mark.asyncio
async def test_a_row_without_a_vector_still_fails_the_sync(monkeypatch):
    dataset_id, document_ids, existing, desired, vectors = build()
    lost = str(desired[-1].id)
    del vectors[lost]

    with pytest.raises(LookupError, match="have no vector"):
        await sync(monkeypatch, 2, (dataset_id, document_ids, existing, desired, vectors))


@pytest.mark.asyncio
async def test_a_step_size_left_out_is_the_index_write_setting(monkeypatch):
    monkeypatch.setattr(index_module, "_index_rows_per_write", lambda: 4)

    _, engine, index_store = await sync(monkeypatch, None, build())

    assert engine.read_sizes == [4, 4, 4]
    assert index_store.read_sizes == [4, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize("rows_per_step", [0, -1])
async def test_a_step_size_below_one_is_refused_and_touches_nothing(monkeypatch, rows_per_step):
    dataset_id, document_ids, existing, desired, vectors = build()
    engine = CountingEngine(existing=dict(existing))
    _patch(monkeypatch, engine, {dataset_id: document_ids})

    with pytest.raises(ValueError, match="rows_per_step must be >= 1"):
        await sync_dataset_routes(
            str(dataset_id), desired, CountingIndexStore(vectors), rows_per_step
        )

    assert (engine.read_sizes, engine.write_sizes, engine.deleted) == ([], [], [])
