"""The global context index is written a batch of nodes at a time.

A write embeds its nodes and holds every vector it made, so a first build of a
large dataset must not hand all of its buckets to one write.
"""

from importlib import import_module
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cognee.modules.pipelines.models import PipelineContext
from cognee.tasks.summarization.models import GlobalContextSummary

persist_module = import_module("cognee.tasks.memify.global_context_index.persist")


def summaries(count, dataset_id):
    return [
        GlobalContextSummary(
            id=uuid4(), text=f"bucket {number}", dataset_id=dataset_id, level=0, is_root=False
        )
        for number in range(count)
    ]


@pytest.fixture
def writes(monkeypatch):
    calls = []

    async def add_data_points(data_points, ctx=None):
        calls.append((list(data_points), ctx))

    monkeypatch.setattr(persist_module, "add_data_points", add_data_points)
    return calls


@pytest.mark.asyncio
async def test_summaries_are_written_a_batch_at_a_time_in_order(writes):
    dataset_id = str(uuid4())
    nodes = summaries(8, dataset_id)
    ctx = PipelineContext(dataset=SimpleNamespace(id=dataset_id))

    await persist_module.persist_context_summaries(nodes, ctx, rows_per_write=3)

    assert [len(batch) for batch, _ in writes] == [3, 3, 2]
    assert [node for batch, _ in writes for node in batch] == nodes  # each once, none lost
    # Every batch is stamped with the same dataset-level owner, as one write was.
    owners = {call_ctx.data_item.id for _, call_ctx in writes}
    assert len(owners) == 1 and None not in owners


@pytest.mark.asyncio
async def test_a_batch_that_fits_is_one_write_and_nothing_is_no_write(writes):
    dataset_id = str(uuid4())
    ctx = PipelineContext(dataset=SimpleNamespace(id=dataset_id))

    await persist_module.persist_context_summaries(summaries(3, dataset_id), ctx, rows_per_write=3)
    assert [len(batch) for batch, _ in writes] == [3]

    writes.clear()
    await persist_module.persist_context_summaries([], ctx, rows_per_write=3)
    assert writes == []


@pytest.mark.asyncio
async def test_a_write_size_left_out_is_the_setting(writes, monkeypatch):
    dataset_id = str(uuid4())
    ctx = PipelineContext(dataset=SimpleNamespace(id=dataset_id))
    monkeypatch.setattr(
        persist_module, "get_improve_config", lambda: SimpleNamespace(index_rows_per_write=5)
    )

    await persist_module.persist_context_summaries(summaries(12, dataset_id), ctx)

    assert [len(batch) for batch, _ in writes] == [5, 5, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize("rows_per_write", [0, -1])
async def test_a_write_size_below_one_is_refused_and_writes_nothing(writes, rows_per_write):
    dataset_id = str(uuid4())
    ctx = PipelineContext(dataset=SimpleNamespace(id=dataset_id))

    with pytest.raises(ValueError, match="rows_per_write must be >= 1"):
        await persist_module.persist_context_summaries(
            summaries(4, dataset_id), ctx, rows_per_write=rows_per_write
        )

    assert writes == []
