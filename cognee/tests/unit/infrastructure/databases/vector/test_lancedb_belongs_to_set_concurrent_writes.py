"""LanceDB upserts keep belongs_to_set tags committed by a concurrent writer."""

from __future__ import annotations

import asyncio
from uuid import UUID

import pytest

try:
    from cognee.infrastructure.databases.vector.lancedb.LanceDBAdapter import (
        IndexSchema,
        LanceDBAdapter,
    )

    HAS_LANCEDB = True
except ModuleNotFoundError:
    HAS_LANCEDB = False

POINT_ID = str(UUID(int=7))
DOCUMENT_ID = str(UUID(int=8))
VECTOR = [0.1, 0.2, 0.3]


class _DelayedEmbedding:
    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    def get_vector_size(self):
        return len(VECTOR)

    def get_batch_size(self):
        return 32

    async def embed_text(self, texts):
        if asyncio.current_task().get_name() == "delayed":
            self.started.set()
            await asyncio.wait_for(self.release.wait(), 30)
        return [VECTOR for _ in texts]


def _make_adapter(tmp_path, embedding, backend):
    path = str(tmp_path / "test.lance.db")
    if backend == "subprocess":
        return LanceDBAdapter.create_subprocess(path, None, embedding)
    return LanceDBAdapter(url=path, api_key=None, embedding_engine=embedding)


async def _read_payload(adapter, collection_name):
    collection = await adapter.get_collection(collection_name)
    rows = await collection.query().where(f"id = '{POINT_ID}'").to_list()
    return rows[0]["payload"]


def _raw_point(tag):
    return {
        "id": POINT_ID,
        "vector": VECTOR,
        "payload": {
            "id": POINT_ID,
            "text": "same",
            "document_id": DOCUMENT_ID,
            "belongs_to_set": [tag],
        },
    }


@pytest.mark.asyncio
@pytest.mark.skipif(not HAS_LANCEDB, reason="lancedb not installed")
@pytest.mark.parametrize("backend", ["local", "subprocess"])
async def test_create_data_points_merges_tags_from_a_concurrent_writer(tmp_path, backend):
    embedding = _DelayedEmbedding()
    adapter = _make_adapter(tmp_path, embedding, backend)

    async def write(tag):
        point = IndexSchema(id=POINT_ID, text="same", belongs_to_set=[tag])
        await adapter.create_data_points("Example", [point])

    delayed = None
    try:
        await write("seed")
        delayed = asyncio.create_task(write("alpha"), name="delayed")
        await asyncio.wait_for(embedding.started.wait(), 30)
        await write("beta")
        assert set((await _read_payload(adapter, "Example"))["belongs_to_set"]) == {
            "seed",
            "beta",
        }
        embedding.release.set()
        await delayed
        assert set((await _read_payload(adapter, "Example"))["belongs_to_set"]) == {
            "seed",
            "beta",
            "alpha",
        }
    finally:
        embedding.release.set()
        if delayed is not None:
            await asyncio.gather(delayed, return_exceptions=True)
        await adapter.close()


async def _gate_delayed_collection_open(adapter):
    original = adapter.get_collection
    opened, release = asyncio.Event(), asyncio.Event()

    async def gated_get_collection(collection_name):
        collection = await original(collection_name)
        if asyncio.current_task().get_name() == "delayed":
            opened.set()
            await asyncio.wait_for(release.wait(), 30)
        return collection

    adapter.get_collection = gated_get_collection
    return opened, release


@pytest.mark.asyncio
@pytest.mark.skipif(not HAS_LANCEDB, reason="lancedb not installed")
async def test_upsert_raw_vectors_merges_tags_from_a_concurrent_writer(tmp_path):
    adapter = _make_adapter(tmp_path, _DelayedEmbedding(), "local")
    delayed = None

    async def write(tag):
        await adapter.upsert_raw_vectors("Example", [_raw_point(tag)])

    try:
        await write("seed")
        opened, release = await _gate_delayed_collection_open(adapter)
        delayed = asyncio.create_task(write("alpha"), name="delayed")
        await asyncio.wait_for(opened.wait(), 30)
        other = asyncio.create_task(write("beta"))
        await asyncio.wait({other}, timeout=0.5)
        release.set()
        await asyncio.gather(delayed, other)
        assert set((await _read_payload(adapter, "Example"))["belongs_to_set"]) == {
            "seed",
            "beta",
            "alpha",
        }
    finally:
        if delayed is not None:
            delayed.cancel()
            await asyncio.gather(delayed, return_exceptions=True)
        await adapter.close()


@pytest.mark.asyncio
@pytest.mark.skipif(not HAS_LANCEDB, reason="lancedb not installed")
async def test_update_payload_reads_latest_rows_from_a_concurrent_writer(tmp_path):
    adapter = _make_adapter(tmp_path, _DelayedEmbedding(), "local")
    delayed = None

    async def update(fields):
        await adapter.update_payload("Example", {POINT_ID: fields})

    try:
        await adapter.create_data_points(
            "Example",
            [IndexSchema(id=POINT_ID, text="same", belongs_to_set=["seed"])],
        )
        opened, release = await _gate_delayed_collection_open(adapter)
        delayed = asyncio.create_task(update({"text": "alpha"}), name="delayed")
        await asyncio.wait_for(opened.wait(), 30)
        other = asyncio.create_task(update({"belongs_to_set": ["beta"]}))
        await asyncio.wait({other}, timeout=0.5)
        release.set()
        await asyncio.gather(delayed, other)
        payload = await _read_payload(adapter, "Example")
        assert payload["text"] == "alpha"
        assert set(payload["belongs_to_set"]) == {"beta"}
    finally:
        if delayed is not None:
            delayed.cancel()
            await asyncio.gather(delayed, return_exceptions=True)
        await adapter.close()


@pytest.mark.asyncio
@pytest.mark.skipif(not HAS_LANCEDB, reason="lancedb not installed")
@pytest.mark.parametrize("backend", ["local", "subprocess"])
async def test_remove_belongs_to_set_tags_keeps_a_tag_from_a_concurrent_writer(tmp_path, backend):
    """The removal deletes the rows it read and adds them again without the tag. Read
    through a handle opened before the lock, a row another writer had since tagged was
    added again from the stale copy, without that writer's tag."""
    adapter = _make_adapter(tmp_path, _DelayedEmbedding(), backend)
    removal = None

    async def write(tags):
        point = IndexSchema(id=POINT_ID, text="same", belongs_to_set=tags)
        await adapter.create_data_points("Example", [point])

    try:
        await write(["removed", "kept"])
        connection = await adapter.get_connection()
        open_table = connection.open_table
        opened, release = asyncio.Event(), asyncio.Event()

        async def gated_open_table(*args, **kwargs):
            table = await open_table(*args, **kwargs)
            if asyncio.current_task().get_name() == "removal":
                opened.set()
                await asyncio.wait_for(release.wait(), 30)
            return table

        connection.open_table = gated_open_table
        removal = asyncio.create_task(
            adapter.remove_belongs_to_set_tags(["removed"]), name="removal"
        )
        await asyncio.wait_for(opened.wait(), 30)
        await write(["added"])
        release.set()
        await removal
        assert set((await _read_payload(adapter, "Example"))["belongs_to_set"]) == {
            "kept",
            "added",
        }
    finally:
        if removal is not None:
            removal.cancel()
            await asyncio.gather(removal, return_exceptions=True)
        await adapter.close()
