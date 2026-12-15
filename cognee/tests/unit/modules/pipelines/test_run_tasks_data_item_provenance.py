import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

module = importlib.import_module("cognee.modules.pipelines.operations.run_tasks_data_item")


async def _completed_regular(**_kwargs):
    yield {"run_info": object()}


@pytest.mark.asyncio
async def test_provenance_flushes_once_at_data_item_completion(monkeypatch):
    flush = AsyncMock()
    monkeypatch.setattr(module, "run_tasks_data_item_regular", _completed_regular)
    monkeypatch.setattr(module, "flush_context_provenance", flush)
    ctx = SimpleNamespace(extras={})

    result = await module.run_tasks_data_item(
        data_item=object(),
        dataset=SimpleNamespace(id=None),
        tasks=[],
        pipeline_name="cognify_pipeline",
        pipeline_id="pipeline",
        pipeline_run_id="run",
        ctx=ctx,
        user=object(),
        incremental_loading=False,
        data_cache=False,
        pinned_data={},
    )

    assert "run_info" in result
    flush.assert_awaited_once_with(ctx)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extras, is_row, recorded",
    [
        ({"item_stamp_fields": {"f": 1}}, True, True),
        ({"item_stamp_fields": {"f": 1}}, False, False),
        ({}, True, False),
    ],
)
async def test_a_regular_run_records_its_stamp_fields_on_the_row_it_processed_again(
    monkeypatch, extras, is_row, recorded
):
    """A regular run writes no completion stamp, but the one an earlier run left
    must describe the run that built the row's data last."""
    from cognee.modules.data.models import Data

    record = AsyncMock()
    # The package rebinds the submodule's name to its function, so take the module itself.
    publish_module = importlib.import_module("cognee.modules.data.methods.publish_updated_data")
    monkeypatch.setattr(publish_module, "record_on_completion_stamps", record)
    monkeypatch.setattr(module, "run_tasks_data_item_regular", _completed_regular)
    monkeypatch.setattr(module, "flush_context_provenance", AsyncMock())
    data_item = Data(id=uuid4()) if is_row else object()
    dataset = SimpleNamespace(id=uuid4())

    await module.run_tasks_data_item(
        data_item=data_item,
        dataset=dataset,
        tasks=[],
        pipeline_name="cognify_pipeline",
        pipeline_id="pipeline",
        pipeline_run_id="run",
        ctx=SimpleNamespace(extras=extras),
        user=object(),
        incremental_loading=False,
        data_cache=False,
        pinned_data={},
    )

    if recorded:
        record.assert_awaited_once_with([data_item.id], dataset.id, "cognify_pipeline", {"f": 1})
    else:
        record.assert_not_awaited()
