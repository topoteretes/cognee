"""An explicitly empty selection must stay empty.

``add()`` can resolve its input to no items (a DLT source that yielded no rows), and
``run_custom_pipeline()`` documents that "a selection left empty runs over no data, not
the whole dataset". Falling back to every row in that case re-runs ``ingest_data`` over
stored ``Data`` rows, which raises ``IngestionError`` 415 "Data type not supported".
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

import cognee.modules.pipelines.operations.pipeline as pipeline_module
from cognee.infrastructure.locks import held_datasets
from cognee.modules.pipelines.models.PipelineRunInfo import PipelineRunCompleted


async def _run(monkeypatch, data):
    """Drive one dataset through the re-entrant path and report what it ran over."""
    dataset = SimpleNamespace(id=uuid4(), name="empty_selection")
    seen = []

    def run_tasks(*args, **kwargs):
        seen.append(args[2])

        async def events():
            yield PipelineRunCompleted(
                pipeline_run_id=uuid4(),
                dataset_id=dataset.id,
                dataset_name=dataset.name,
            )

        return events()

    selected = AsyncMock(return_value=[])
    whole_dataset = AsyncMock(return_value=["stored-row"])
    monkeypatch.setattr(pipeline_module, "run_tasks", run_tasks)
    monkeypatch.setattr(pipeline_module, "get_selected_dataset_data", selected)
    monkeypatch.setattr(pipeline_module, "get_dataset_data", whole_dataset)

    # As inside a run that already holds this dataset's lock.
    token = held_datasets.set(held_datasets.get() | {dataset.id})
    try:
        events = [
            event
            async for event in pipeline_module.run_pipeline_per_dataset(
                dataset=dataset,
                user=SimpleNamespace(id=uuid4()),
                tasks=lambda item: [],
                data=data,
            )
        ]
    finally:
        held_datasets.reset(token)

    return seen, selected, whole_dataset, events


@pytest.mark.asyncio
async def test_empty_selection_runs_over_no_data(monkeypatch):
    seen, selected, whole_dataset, events = await _run(monkeypatch, data=[])

    assert seen == [[]]
    selected.assert_awaited_once()
    whole_dataset.assert_not_awaited()
    assert len(events) == 1


@pytest.mark.asyncio
async def test_no_selection_runs_over_the_whole_dataset(monkeypatch):
    seen, selected, whole_dataset, events = await _run(monkeypatch, data=None)

    assert seen == [["stored-row"]]
    selected.assert_not_awaited()
    whole_dataset.assert_awaited_once()
    assert len(events) == 1
