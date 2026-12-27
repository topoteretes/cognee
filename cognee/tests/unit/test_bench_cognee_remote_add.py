"""The cloud perf harness adds its documents in requests a server accepts.

A server caps the documents of one add request. A suite larger than that cap
sent everything at once and got a 413, so its cognify ran on an empty dataset.
"""

import importlib.util
from pathlib import Path

import pytest

import cognee

_BENCH_PATH = (
    Path(__file__).resolve().parents[1]
    / "performance"
    / "statistics_percentile"
    / "bench_cognee.py"
)
_SPEC = importlib.util.spec_from_file_location("bench_cognee_remote_add", _BENCH_PATH)
assert _SPEC is not None and _SPEC.loader is not None
bench = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench)


class FakeCloudClient:
    def __init__(self):
        self.added: list[list[str]] = []

    async def add(self, data, dataset_name):
        self.added.append(list(data))

    async def cognify(self, *a, **k):
        return {}

    async def search(self, *a, **k):
        return []

    async def forget(self, *a, **k):
        return None

    async def close(self):
        return None


@pytest.mark.asyncio
async def test_documents_are_added_in_requests_of_at_most_the_batch_size(monkeypatch):
    fake = FakeCloudClient()

    async def _serve(**k):
        return fake

    async def _done(*a, **k):
        return None

    # `import cognee` happens inside run_benchmark_cloud, so patch the real module.
    monkeypatch.setattr(cognee, "serve", _serve)
    monkeypatch.setattr(bench, "_delete_cloud_dataset_if_exists", _done)
    monkeypatch.setattr(bench, "_wait_for_cloud_cognify", _done)
    memories = [{"title": f"t{i}", "content": f"c{i}"} for i in range(250)]

    results = await bench.run_benchmark_cloud(
        memories, config={"tenant_url": "https://unused", "tenant_api_key": "k"}
    )

    assert [len(batch) for batch in fake.added] == [100, 100, 50]
    sent = [text for batch in fake.added for text in batch]
    assert sent == [bench.memory_to_text(memory) for memory in memories]
    assert results["success"] is True
