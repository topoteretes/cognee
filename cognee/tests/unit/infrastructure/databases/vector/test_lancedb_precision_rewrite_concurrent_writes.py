"""The LanceDB precision rewrite against another writer: a write committed while the table
is rewritten is never lost; the rewrite fails instead, and runs again later."""

import asyncio
import importlib
import threading
from uuid import uuid4

import lance
import numpy as np
import pyarrow as pa
import pytest

from cognee_db_workers.lancedb_vector_precision import (
    VectorPrecisionRewriteError,
    rewrite_vector_precision,
)

DIMENSIONS = 4


def _float32_rows(rows: int) -> pa.Table:
    vectors = np.ones((rows, DIMENSIONS), dtype="float32")
    return pa.table(
        {
            "id": [str(uuid4()) for _ in range(rows)],
            "vector": pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), DIMENSIONS),
        }
    )


def _ids(uri: str) -> set[str]:
    return set(lance.dataset(uri).to_table(columns=["id"]).column("id").to_pylist())


def test_a_row_another_writer_commits_during_the_rewrite_is_kept(tmp_path, monkeypatch):
    uri = str(tmp_path / "t.lance")
    dataset = lance.write_dataset(_float32_rows(30), uri, max_rows_per_file=10)
    appended = _float32_rows(1)
    read_batches = dataset.to_batches

    def batches_with_a_concurrent_append(**kwargs):
        for index, batch in enumerate(read_batches(**kwargs)):
            if index == 1:
                lance.write_dataset(appended, uri, mode="append")
            yield batch

    monkeypatch.setattr(dataset, "to_batches", batches_with_a_concurrent_append)
    with pytest.raises(VectorPrecisionRewriteError, match="run again"):
        rewrite_vector_precision(dataset, "float16", batch_size=10)

    latest = lance.dataset(uri)
    assert latest.count_rows() == 31
    assert appended.column("id")[0].as_py() in _ids(uri)
    assert latest.schema.field("vector").type.value_type == pa.float32()

    # Run again with nobody writing, the rewrite goes through and keeps that row.
    assert rewrite_vector_precision(latest, "float16")["rewritten"]
    assert lance.dataset(uri).count_rows() == 31
    assert lance.dataset(uri).schema.field("vector").type.value_type == pa.float16()


def test_a_stale_handle_of_the_table_is_not_rewritten_over_newer_versions(tmp_path):
    uri = str(tmp_path / "t.lance")
    stale = lance.write_dataset(_float32_rows(5), uri)
    lance.write_dataset(_float32_rows(1), uri, mode="append")

    with pytest.raises(VectorPrecisionRewriteError):
        rewrite_vector_precision(stale, "float16")

    assert lance.dataset(uri).count_rows() == 6


def test_a_write_on_top_of_the_rewritten_version_is_not_undone(tmp_path, monkeypatch):
    """The rewrite is found to have overwritten a concurrent write, but another writer has
    already written on top of it: restoring would undo that too, so it is refused."""
    uri = str(tmp_path / "t.lance")
    dataset = lance.write_dataset(_float32_rows(10), uri)
    read_batches = dataset.to_batches
    real_write = lance.write_dataset

    def batches_with_a_concurrent_append(**kwargs):
        for batch in read_batches(**kwargs):
            real_write(_float32_rows(1), uri, mode="append")
            yield batch

    def write_then_another_append(*args, **kwargs):
        written = real_write(*args, **kwargs)
        real_write(_float32_rows(1).cast(written.schema), uri, mode="append")
        return written

    monkeypatch.setattr(dataset, "to_batches", batches_with_a_concurrent_append)
    monkeypatch.setattr(lance, "write_dataset", write_then_another_append)
    with pytest.raises(VectorPrecisionRewriteError, match="was not undone"):
        rewrite_vector_precision(dataset, "float16")

    assert lance.dataset(uri).count_rows() == 11


class _Embeddings:
    def get_vector_size(self):
        return DIMENSIONS

    def get_batch_size(self):
        return 10


@pytest.mark.asyncio
async def test_a_cancelled_rewrite_keeps_the_write_lock_until_its_thread_ends(
    tmp_path, monkeypatch
):
    """The rewrite runs in a thread, which a cancellation cannot stop. The adapter's
    write lock must stay held until it ends: a delete let in before would be replaced
    by the rewrite's copy of the rows it read earlier."""
    adapter_module = importlib.import_module(
        "cognee.infrastructure.databases.vector.lancedb.LanceDBAdapter"
    )
    adapter = adapter_module.LanceDBAdapter(str(tmp_path / "db"), None, _Embeddings())
    connection = await adapter.get_connection()
    rows = _float32_rows(2)
    await connection.create_table("Index_text", data=rows)
    deleted = rows.column("id")[0].as_py()

    started, proceed = threading.Event(), threading.Event()
    rewrite = adapter_module.rewrite_vector_precision

    def held_rewrite(*args, **kwargs):
        started.set()
        assert proceed.wait(10), "the test did not release the rewrite"
        return rewrite(*args, **kwargs)

    monkeypatch.setattr(adapter_module, "rewrite_vector_precision", held_rewrite)
    try:
        rewriting = asyncio.create_task(adapter.rewrite_vector_precision("Index_text", "float16"))
        assert await asyncio.to_thread(started.wait, 10)
        rewriting.cancel()
        await asyncio.sleep(0.05)
        # Cancelled, but its thread still writes: no other writer may be let in.
        assert not rewriting.done() and adapter.VECTOR_DB_LOCK.locked()

        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await rewriting
        assert not adapter.VECTOR_DB_LOCK.locked()

        await adapter.delete_data_points("Index_text", [deleted])
        collection = await adapter.get_collection("Index_text")
        remaining = (await collection.query().to_arrow()).column("id").to_pylist()
        assert remaining == [rows.column("id")[1].as_py()]
        assert (await collection.schema()).field("vector").type.value_type == pa.float16()
    finally:
        proceed.set()
        await adapter.close()
