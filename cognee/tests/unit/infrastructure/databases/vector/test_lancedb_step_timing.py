"""LanceDB write step timing (FR-0026): ``COGNEE_STEP_TIMING`` reports the steps of one store call."""

import tempfile
from pathlib import Path

import pytest

from cognee.infrastructure.databases.vector.lancedb.LanceDBAdapter import LanceDBAdapter
from cognee.infrastructure.engine import DataPoint


class TimingPoint(DataPoint):
    text: str
    metadata: dict = {"index_fields": ["text"]}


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
        return "timing-mock"


@pytest.fixture
def adapter():
    with tempfile.TemporaryDirectory() as tmp:
        yield LanceDBAdapter(
            url=str(Path(tmp) / "lance"), api_key=None, embedding_engine=MockEmbedder()
        )


@pytest.mark.asyncio
async def test_store_call_reports_its_lance_steps_when_timing_is_on(adapter, monkeypatch):
    from unittest.mock import MagicMock

    from cognee.shared import step_timing

    mock_logger = MagicMock()
    monkeypatch.setattr(step_timing, "logger", mock_logger)
    monkeypatch.setenv("COGNEE_STEP_TIMING", "true")

    await adapter.create_collection("timing_collection", TimingPoint)
    timed_write = step_timing.log_step_timings("lance_write")(adapter.create_data_points)
    await timed_write("timing_collection", [TimingPoint(text="row")])

    mock_logger.info.assert_called_once()
    fields = mock_logger.info.call_args.kwargs
    for step in ("lance_embed", "lance_lock_wait", "lance_lookup", "lance_merge"):
        assert fields[step] >= 0, step
