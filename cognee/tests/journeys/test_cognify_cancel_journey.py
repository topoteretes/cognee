"""Real storage and deterministic AI: cancel, preserve completed work, then resume."""

import asyncio
import importlib
from uuid import UUID

import pytest

import cognee
from cognee.context_global_variables import set_database_global_context_variables
from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.modules.data.methods import create_authorized_dataset, get_dataset_data
from cognee.modules.pipelines.layers.pipeline_execution_mode import _BACKGROUND_PIPELINE_TASKS
from cognee.modules.pipelines.methods import get_pipeline_run_by_dataset
from cognee.modules.pipelines.models import PipelineRunStatus
from cognee.modules.pipelines.models.PipelineRunInfo import (
    PipelineRunAlreadyCompleted,
    PipelineRunCompleted,
)
from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME, INDEXING_PIPELINE_NAME


@pytest.mark.journey
@pytest.mark.asyncio
@pytest.mark.parametrize("early_chunk_indexing", [False, True])
async def test_cancel_keeps_completed_items_and_retry_skips_them(
    clean_env, default_user, monkeypatch, early_chunk_indexing
):
    module = importlib.import_module("cognee.modules.pipelines.operations.run_tasks")
    original = module.run_tasks_data_item
    dataset = await create_authorized_dataset("cancel-journey", default_user)
    await cognee.add(
        [
            "Title: Amber Observatory\n\nMira operates the Amber Observatory in Fairhaven.",
            "Title: Birch Ferry\n\nNolan operates the Birch Ferry in Stonehaven.",
        ],
        dataset_name=dataset.name,
        user=default_user,
    )
    blocked = asyncio.Event()
    finished_ids = []
    should_block = True

    async def controllable_item(data_item, dataset, tasks, pipeline_name, *args, **kwargs):
        if pipeline_name == COGNIFY_PIPELINE_NAME and should_block and finished_ids:
            blocked.set()
            await asyncio.Event().wait()
        result = await original(data_item, dataset, tasks, pipeline_name, *args, **kwargs)
        if pipeline_name == COGNIFY_PIPELINE_NAME and isinstance(
            result["run_info"], PipelineRunCompleted
        ):
            finished_ids.append(data_item.id)
        return result

    monkeypatch.setattr(module, "run_tasks_data_item", controllable_item)
    started = await cognee.cognify(
        datasets=[dataset.id],
        user=default_user,
        run_in_background=True,
        processing_mode="sequential",
        early_chunk_indexing=early_chunk_indexing,
    )
    run_id = next(iter(started.values())).pipeline_run_id
    background = set(_BACKGROUND_PIPELINE_TASKS)
    try:
        await asyncio.wait_for(blocked.wait(), timeout=120)
        kept_id = finished_ids[0]
        async with set_database_global_context_variables(dataset.id, dataset.owner_id):
            before_nodes, before_edges = await (await get_graph_engine()).get_graph_data()
        assert before_nodes

        accepted = await cognee.cancel_cognify(dataset.id, user=default_user)
        assert UUID(accepted["pipeline_run_id"]) == run_id
        await asyncio.wait_for(asyncio.gather(*background), timeout=120)
        terminal = await get_pipeline_run_by_dataset(dataset.id, COGNIFY_PIPELINE_NAME)
        assert terminal.status == PipelineRunStatus.DATASET_PROCESSING_ERRORED
        assert terminal.error_class == "CancelledPipelineRunError"
        async with set_database_global_context_variables(dataset.id, dataset.owner_id):
            after_nodes, after_edges = await (await get_graph_engine()).get_graph_data()
        assert len(after_nodes) == len(before_nodes)
        assert len(after_edges) == len(before_edges)

        should_block = False
        resumed = await cognee.cognify(
            datasets=[dataset.id],
            user=default_user,
            processing_mode="sequential",
            early_chunk_indexing=early_chunk_indexing,
        )
        terminal = await get_pipeline_run_by_dataset(dataset.id, COGNIFY_PIPELINE_NAME)
        assert terminal.status == PipelineRunStatus.DATASET_PROCESSING_COMPLETED
        results = next(iter(resumed.values())).data_ingestion_info
        skipped = [
            item["data_id"]
            for item in results
            if isinstance(item["run_info"], PipelineRunAlreadyCompleted)
        ]
        assert skipped == [kept_id]
        assert len(finished_ids) == 2, "only the unfinished item executes again"
        assert len(await get_dataset_data(dataset.id)) == 2
    finally:
        for task in background:
            if not task.done():
                task.cancel()
        await asyncio.gather(*background, return_exceptions=True)


@pytest.mark.journey
@pytest.mark.asyncio
async def test_cancel_during_indexing_closes_both_runs_and_can_resume(
    clean_env, default_user, monkeypatch
):
    module = importlib.import_module("cognee.modules.pipelines.operations.run_tasks")
    original = module.run_tasks_data_item
    dataset = await create_authorized_dataset("cancel-indexing-journey", default_user)
    await cognee.add(
        "Title: Copper Museum\n\nElena curates the Copper Museum in Brookhaven.",
        dataset_name=dataset.name,
        user=default_user,
    )
    indexing = asyncio.Event()

    async def blocked_indexing(data_item, dataset, tasks, pipeline_name, *args, **kwargs):
        if pipeline_name == INDEXING_PIPELINE_NAME:
            indexing.set()
            await asyncio.Event().wait()
        return await original(data_item, dataset, tasks, pipeline_name, *args, **kwargs)

    monkeypatch.setattr(module, "run_tasks_data_item", blocked_indexing)
    await cognee.cognify(
        datasets=[dataset.id],
        user=default_user,
        run_in_background=True,
        processing_mode="sequential",
        early_chunk_indexing=True,
    )
    background = set(_BACKGROUND_PIPELINE_TASKS)
    try:
        await asyncio.wait_for(indexing.wait(), timeout=120)
        await cognee.cancel_cognify(dataset.id, user=default_user)
        await asyncio.wait_for(asyncio.gather(*background), timeout=120)
        for pipeline in (COGNIFY_PIPELINE_NAME, INDEXING_PIPELINE_NAME):
            terminal = await get_pipeline_run_by_dataset(dataset.id, pipeline)
            assert terminal.status == PipelineRunStatus.DATASET_PROCESSING_ERRORED
            assert terminal.error_class == "CancelledPipelineRunError"

        monkeypatch.setattr(module, "run_tasks_data_item", original)
        await cognee.cognify(
            datasets=[dataset.id],
            user=default_user,
            processing_mode="sequential",
            early_chunk_indexing=True,
        )
        terminal = await get_pipeline_run_by_dataset(dataset.id, COGNIFY_PIPELINE_NAME)
        assert terminal.status == PipelineRunStatus.DATASET_PROCESSING_COMPLETED
    finally:
        for task in background:
            if not task.done():
                task.cancel()
        await asyncio.gather(*background, return_exceptions=True)
