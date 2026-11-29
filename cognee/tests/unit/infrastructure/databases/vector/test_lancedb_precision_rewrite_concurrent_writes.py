"""The LanceDB precision rewrite against another writer: a write committed while the table
is rewritten is never lost; the rewrite fails instead, and runs again later."""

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
