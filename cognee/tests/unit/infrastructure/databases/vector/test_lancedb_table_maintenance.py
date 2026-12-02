"""LanceDB table maintenance (FR-0026): compaction every K writes per table.

Every upsert makes a new table version and data file, and the per-write cost grows with
them. The adapter compacts (and prunes old versions) every K writes to a table, under the
write lock, and never lets a maintenance failure fail the write.
"""

import tempfile
from datetime import timedelta
from pathlib import Path

import pytest
from lancedb.table import AsyncTable
from pydantic import BaseModel

from cognee.infrastructure.databases.vector.config import VectorConfig
from cognee.infrastructure.databases.vector.lancedb.LanceDBAdapter import LanceDBAdapter
from cognee.infrastructure.engine import DataPoint


class MaintPoint(DataPoint):
    text: str
    metadata: dict = {"index_fields": ["text"]}


class RawPayload(BaseModel):
    text: str


class MockEmbedder:
    def __init__(self, dimensions: int = 8):
        self.dimensions = dimensions
        self.tokenizer = None

    async def embed_text(self, texts):
        return [[float(len(t) % 7)] * self.dimensions for t in texts]

    def get_vector_size(self) -> int:
        return self.dimensions

    def get_dimensions(self) -> int:
        return self.dimensions

    @property
    def model(self) -> str:
        return "maintenance-mock"


@pytest.fixture
def adapter():
    with tempfile.TemporaryDirectory() as tmp:
        yield LanceDBAdapter(
            url=str(Path(tmp) / "lance"), api_key=None, embedding_engine=MockEmbedder()
        )


@pytest.fixture
def optimize_calls(monkeypatch):
    """Replace ``AsyncTable.optimize`` with a recorder; ``calls`` holds (kwargs, lock_held)."""
    calls: list = []

    async def recorder(self, **kwargs):
        calls.append((kwargs, recorder.adapter.VECTOR_DB_LOCK.locked()))

    monkeypatch.setattr(AsyncTable, "optimize", recorder)
    return calls, recorder


async def _write(adapter, collection: str, count: int, start: int = 0):
    # create_data_points on a missing table takes VECTOR_DB_LOCK and then calls
    # create_collection, which takes it again; cognee always creates the index first.
    await adapter.create_collection(collection, MaintPoint)
    for index in range(start, start + count):
        await adapter.create_data_points(collection, [MaintPoint(text=f"row {index}")])


def test_defaults_are_pinned(monkeypatch):
    monkeypatch.delenv("LANCEDB_OPTIMIZE_EVERY_N_WRITES", raising=False)
    monkeypatch.delenv("LANCEDB_OPTIMIZE_CLEANUP_OLDER_THAN_SECONDS", raising=False)
    config = VectorConfig()
    # Measured in FR-0026 (experiment 0): K = 20 with a five-minute retention window (stack runs D and D2).
    assert config.lancedb_optimize_every_n_writes == 20
    assert config.lancedb_optimize_cleanup_older_than_seconds == 300


def test_settings_read_from_environment(monkeypatch):
    monkeypatch.setenv("LANCEDB_OPTIMIZE_EVERY_N_WRITES", "0")
    monkeypatch.setenv("LANCEDB_OPTIMIZE_CLEANUP_OLDER_THAN_SECONDS", "120")
    config = VectorConfig()
    assert config.lancedb_optimize_every_n_writes == 0
    assert config.lancedb_optimize_cleanup_older_than_seconds == 120


def test_negative_settings_are_rejected(monkeypatch):
    monkeypatch.setenv("LANCEDB_OPTIMIZE_EVERY_N_WRITES", "-1")
    with pytest.raises(ValueError):
        VectorConfig()


@pytest.mark.asyncio
async def test_adapter_picks_up_default_interval(adapter):
    assert adapter._optimize_every_n_writes == 20
    assert adapter._optimize_cleanup_older_than == timedelta(seconds=300)


@pytest.mark.asyncio
async def test_optimize_runs_every_k_writes_with_retention_window(adapter, optimize_calls):
    calls, recorder = optimize_calls
    recorder.adapter = adapter
    adapter._optimize_every_n_writes = 3

    await _write(adapter, "maint_a", 7)

    assert len(calls) == 2  # after write 3 and write 6
    for kwargs, _ in calls:
        assert kwargs == {"cleanup_older_than": timedelta(seconds=300)}


@pytest.mark.asyncio
async def test_optimize_runs_while_holding_the_write_lock(adapter, optimize_calls):
    calls, recorder = optimize_calls
    recorder.adapter = adapter
    adapter._optimize_every_n_writes = 2

    await _write(adapter, "maint_lock", 2)

    assert [lock_held for _, lock_held in calls] == [True]
    assert not adapter.VECTOR_DB_LOCK.locked()


@pytest.mark.asyncio
async def test_zero_turns_maintenance_off(adapter, optimize_calls):
    calls, recorder = optimize_calls
    recorder.adapter = adapter
    adapter._optimize_every_n_writes = 0

    await _write(adapter, "maint_off", 25)

    assert calls == []


@pytest.mark.asyncio
async def test_counters_are_per_table(adapter, optimize_calls):
    calls, recorder = optimize_calls
    recorder.adapter = adapter
    adapter._optimize_every_n_writes = 3

    await _write(adapter, "maint_x", 2)
    await _write(adapter, "maint_y", 2)
    assert calls == []

    await _write(adapter, "maint_x", 1, start=2)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_no_window_leaves_lancedb_default_retention(adapter, optimize_calls):
    calls, recorder = optimize_calls
    recorder.adapter = adapter
    adapter._optimize_every_n_writes = 1
    adapter._optimize_cleanup_older_than = None

    await _write(adapter, "maint_default", 1)

    assert calls == [({}, True)]


@pytest.mark.asyncio
async def test_maintenance_failure_is_logged_and_the_write_succeeds(adapter, monkeypatch):
    attempts = []

    async def failing_optimize(self, **kwargs):
        attempts.append(kwargs)
        raise RuntimeError("compaction exploded")

    monkeypatch.setattr(AsyncTable, "optimize", failing_optimize)
    adapter._optimize_every_n_writes = 2

    await _write(adapter, "maint_fail", 5)

    assert len(attempts) == 2  # retried after another K writes, not on every write
    collection = await adapter.get_collection("maint_fail")
    assert await collection.count_rows() == 5


@pytest.mark.asyncio
async def test_raw_vector_upserts_count_as_writes(adapter, optimize_calls):
    calls, recorder = optimize_calls
    recorder.adapter = adapter
    adapter._optimize_every_n_writes = 2

    for index in range(2):
        await adapter.upsert_raw_vectors(
            "maint_raw",
            [
                {
                    "id": f"00000000-0000-0000-0000-00000000000{index}",
                    "vector": [0.1] * 8,
                    "payload": {"text": f"row {index}"},
                }
            ],
            payload_schema=RawPayload,
        )

    assert len(calls) == 1


@pytest.mark.asyncio
async def test_real_compaction_keeps_the_fragment_count_small(adapter):
    adapter._optimize_every_n_writes = 5
    await _write(adapter, "maint_real", 12)
    collection = await adapter.get_collection("maint_real")
    stats = await collection.stats()
    fragments = (
        stats["fragment_stats"]["num_fragments"]
        if isinstance(stats, dict)
        else stats.fragment_stats.num_fragments
    )
    # Without maintenance every write is its own fragment (12). Compaction after
    # write 5 and 10 leaves a few merged fragments plus the writes since.
    assert fragments < 6
    assert await collection.count_rows() == 12


@pytest.mark.asyncio
async def test_store_call_reports_its_lance_steps_when_timing_is_on(adapter, monkeypatch):
    from unittest.mock import MagicMock

    from cognee.shared import step_timing

    mock_logger = MagicMock()
    monkeypatch.setattr(step_timing, "logger", mock_logger)
    monkeypatch.setenv("COGNEE_STEP_TIMING", "true")
    adapter._optimize_every_n_writes = 1

    await adapter.create_collection("maint_timing", MaintPoint)
    timed_write = step_timing.log_step_timings("lance_write")(adapter.create_data_points)
    await timed_write("maint_timing", [MaintPoint(text="row")])

    mock_logger.info.assert_called_once()
    fields = mock_logger.info.call_args.kwargs
    for step in ("lance_embed", "lance_lock_wait", "lance_lookup", "lance_merge", "lance_optimize"):
        assert fields[step] >= 0, step
