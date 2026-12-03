"""LanceDB vectors at half precision: new tables, the rewrite of old ones, the migration."""

from __future__ import annotations

import importlib
from uuid import uuid4

import lance
import numpy as np
import pyarrow as pa
import pytest

from cognee.infrastructure.databases.vector.embeddings.EmbeddingEngine import EmbeddingResult
from cognee.infrastructure.databases.vector.lancedb.LanceDBAdapter import (
    IndexSchema,
    LanceDBAdapter,
)
from cognee.modules.migrations.migration import MigrationContext
from cognee.modules.migrations.versions import lancedb_half_precision_vectors as migration
from cognee_db_workers import lancedb_vector_precision
from cognee_db_workers.lancedb_vector_precision import (
    VectorPrecisionRewriteError,
    rewrite_vector_precision,
)

DIMENSIONS = 8


def _vector(index: int) -> list[float]:
    vector = [0.05] * DIMENSIONS
    vector[index % DIMENSIONS] = 1.0
    return vector


class _Embeddings:
    model = "fake"

    def get_vector_size(self):
        return DIMENSIONS

    def get_batch_size(self):
        return 100

    async def embed_text(self, texts):
        return EmbeddingResult([_vector(len(text)) for text in texts], tokens=0)


def _float32_table(rows: int) -> pa.Table:
    """A collection as an earlier release wrote it: single-precision vectors."""
    vectors = np.array([_vector(i) for i in range(rows)], dtype="float32")
    return pa.table(
        {
            "id": [str(uuid4()) for _ in range(rows)],
            "vector": pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), DIMENSIONS),
            "payload": pa.array([{"id": f"p{i}", "text": f"text {i}"} for i in range(rows)]),
        }
    )


def _vector_type(dataset) -> pa.DataType:
    return dataset.schema.field("vector").type.value_type


def test_the_rewrite_keeps_every_row_and_the_old_version(tmp_path):
    table = _float32_table(50)
    dataset = lance.write_dataset(table, str(tmp_path / "t.lance"), max_rows_per_file=20)

    stats = rewrite_vector_precision(dataset, "float16", batch_size=7)

    rewritten = lance.dataset(str(tmp_path / "t.lance"))
    assert stats == {"rows": 50, "rewritten": True}
    assert _vector_type(rewritten) == pa.float16()
    assert (
        rewritten.to_table(columns=["id", "payload"])
        .sort_by("id")
        .equals(table.select(["id", "payload"]).sort_by("id"))
    )
    stored = np.array(rewritten.to_table().sort_by("id").column("vector").to_pylist())
    original = np.array(table.sort_by("id").column("vector").to_pylist())
    assert np.allclose(stored, original, atol=1e-3)
    # The old version is still there until it is cleaned up.
    old = lance.dataset(str(tmp_path / "t.lance"), version=dataset.version)
    assert _vector_type(old) == pa.float32() and old.count_rows() == 50


def test_a_table_at_the_target_precision_is_left_alone(tmp_path):
    dataset = lance.write_dataset(_float32_table(5), str(tmp_path / "t.lance"))
    rewrite_vector_precision(dataset, "float16")
    version = lance.dataset(str(tmp_path / "t.lance")).version

    stats = rewrite_vector_precision(lance.dataset(str(tmp_path / "t.lance")), "float16")

    assert stats == {"rows": 5, "rewritten": False}
    assert lance.dataset(str(tmp_path / "t.lance")).version == version


def test_a_failed_rewrite_commits_nothing_and_can_run_again(tmp_path, monkeypatch):
    uri = str(tmp_path / "t.lance")
    dataset = lance.write_dataset(_float32_table(30), uri, max_rows_per_file=10)
    read_batches = dataset.to_batches

    def batches_then_failure(**kwargs):
        batches = read_batches(**kwargs)
        yield next(batches)
        raise OSError("disk full")

    monkeypatch.setattr(dataset, "to_batches", batches_then_failure)
    with pytest.raises(OSError, match="disk full"):
        rewrite_vector_precision(dataset, "float16", batch_size=10)

    unchanged = lance.dataset(uri)
    assert unchanged.version == dataset.version
    assert _vector_type(unchanged) == pa.float32() and unchanged.count_rows() == 30
    assert rewrite_vector_precision(unchanged, "float16")["rewritten"]
    assert _vector_type(lance.dataset(uri)) == pa.float16()


def test_a_rewrite_that_loses_rows_restores_the_old_version(tmp_path, monkeypatch):
    uri = str(tmp_path / "t.lance")
    dataset = lance.write_dataset(_float32_table(10), uri)
    ids = iter([pa.array(["a", "b"]), pa.array(["a"])])
    monkeypatch.setattr(lancedb_vector_precision, "_sorted_ids", lambda _dataset: next(ids))

    with pytest.raises(VectorPrecisionRewriteError):
        rewrite_vector_precision(dataset, "float16")

    restored = lance.dataset(uri)
    assert _vector_type(restored) == pa.float32() and restored.count_rows() == 10


def test_the_downgrade_stores_single_precision_again(tmp_path):
    uri = str(tmp_path / "t.lance")
    rewrite_vector_precision(lance.write_dataset(_float32_table(4), uri), "float16")

    assert rewrite_vector_precision(lance.dataset(uri), "float32")["rewritten"]
    assert _vector_type(lance.dataset(uri)) == pa.float32()


async def _seed_old_collection(adapter, name: str, rows: int) -> pa.Table:
    table = _float32_table(rows)
    connection = await adapter.get_connection()
    await connection.create_table(name, data=table)
    return table


def _subprocess_adapter(db_path: str, monkeypatch):
    from cognee.infrastructure.databases.vector.config import VectorConfig

    factory = importlib.import_module("cognee.infrastructure.databases.vector.create_vector_engine")
    monkeypatch.setattr(factory, "get_embedding_engine", _Embeddings)
    config = VectorConfig(
        vector_db_provider="lancedb",
        vector_db_url=db_path,
        vector_db_name="half_precision",
        vector_db_subprocess_enabled=True,
    )
    adapter = factory.create_vector_engine(**config.to_dict())
    assert adapter._subprocess_mode
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("subprocess_mode", [False, True])
async def test_the_migration_rewrites_old_tables_and_they_stay_usable(
    tmp_path, monkeypatch, subprocess_mode
):
    db_path = str(tmp_path / "db")
    seeder = LanceDBAdapter(url=db_path, api_key=None, embedding_engine=_Embeddings())
    old = await _seed_old_collection(seeder, "Entity_name", 12)
    await seeder.close()
    adapter = (
        _subprocess_adapter(db_path, monkeypatch)
        if subprocess_mode
        else LanceDBAdapter(url=db_path, api_key=None, embedding_engine=_Embeddings())
    )
    try:
        before = await adapter.search("Entity_name", query_vector=_vector(3), limit=3)

        context = MigrationContext(graph_engine=None, vector_engine=adapter)
        await migration.migrate(context)
        await migration.migrate(context)  # a second run changes nothing

        schema = await (await adapter.get_collection("Entity_name")).schema()
        assert schema.field("vector").type.value_type == pa.float16()
        after = await adapter.search("Entity_name", query_vector=_vector(3), limit=3)
        assert [str(hit.id) for hit in after] == [str(hit.id) for hit in before]
        assert [hit.score for hit in after] == pytest.approx(
            [hit.score for hit in before], abs=1e-3
        )
        assert len(await adapter.retrieve("Entity_name", old.column("id").to_pylist())) == 12
        # New half-precision rows go into the rewritten table.
        await adapter.create_data_points(
            "Entity_name", [IndexSchema(id=str(uuid4()), text="a new entity")]
        )
        assert len(await adapter.get_data_point_ids("Entity_name")) == 13

        await migration.downgrade(context)
        schema = await (await adapter.get_collection("Entity_name")).schema()
        assert schema.field("vector").type.value_type == pa.float32()
    finally:
        await adapter.close()


@pytest.mark.asyncio
async def test_new_collections_store_half_precision(tmp_path):
    adapter = LanceDBAdapter(url=str(tmp_path / "db"), api_key=None, embedding_engine=_Embeddings())
    try:
        await adapter.create_data_points("Entity_name", [IndexSchema(id=str(uuid4()), text="x")])
        schema = await (await adapter.get_collection("Entity_name")).schema()
        assert schema.field("vector").type.value_type == pa.float16()
        assert await adapter.get_stored_vector_size() == DIMENSIONS
    finally:
        await adapter.close()


@pytest.mark.asyncio
async def test_the_migration_ignores_other_vector_stores():
    await migration.migrate(MigrationContext(graph_engine=None, vector_engine=object()))
