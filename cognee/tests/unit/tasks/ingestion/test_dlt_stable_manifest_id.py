"""Stable manifest identity: idempotent re-adds and loud collisions.

The manifest Data id is seeded from (dataset, source name) — no content hash —
so re-adding a source resolves to the SAME record instead of orphaning it
between add and cognify. Two invariants keep that safe:

1. add() is idempotent: a completed item keeps the fast skip on re-add,
   changed content or not. Updating an existing source is update()'s job
   (explicit UUID), or an explicit re-ingest via
   add(..., incremental_loading=False, data_cache=False).
2. Two sources resolving to one identity in one add() fail loudly instead of
   last-write-wins.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

import cognee.modules.pipelines.operations.run_tasks_data_item as item_module
from cognee.modules.pipelines.models.PipelineRunInfo import (
    PipelineRunAlreadyCompleted,
    PipelineRunCompleted,
)
from cognee.tasks.ingestion.data_item import DataItem
from cognee.tasks.ingestion.dlt_row_data import DltRows


def _incremental_run(monkeypatch, completed=True):
    """Drive run_tasks_data_item_incremental against a mocked Data row."""
    data_id = uuid4()
    dataset = SimpleNamespace(id=uuid4(), name="ds")

    data_point = SimpleNamespace(
        id=data_id,
        content_hash="stored-hash",
        pipeline_status={
            "add_pipeline": {
                str(dataset.id): item_module.DataItemStatus.DATA_ITEM_PROCESSING_COMPLETED
            }
        }
        if completed
        else {},
        name="row",
        label=None,
        external_metadata={},
    )

    session = MagicMock()
    result = MagicMock()
    result.scalar_one_or_none.return_value = data_point
    session.execute = AsyncMock(return_value=result)
    session.merge = AsyncMock()
    session.commit = AsyncMock()
    session_ctx = MagicMock()
    session_ctx.__aenter__ = AsyncMock(return_value=session)
    session_ctx.__aexit__ = AsyncMock(return_value=False)
    engine = MagicMock()
    engine.get_async_session.return_value = session_ctx
    monkeypatch.setattr(item_module, "get_relational_engine", lambda: engine)

    async def _empty_pipeline(**kwargs):
        return
        yield  # pragma: no cover — makes this an async generator

    monkeypatch.setattr(item_module, "run_tasks_with_telemetry", _empty_pipeline)

    data_item = DataItem(data="new text", data_id=data_id)

    async def _collect():
        events = []
        async for event in item_module.run_tasks_data_item_incremental(
            data_item=data_item,
            dataset=dataset,
            tasks=[],
            pipeline_name="add_pipeline",
            pipeline_id=uuid4(),
            pipeline_run_id=uuid4(),
            ctx=None,
            user=SimpleNamespace(id=uuid4()),
            pinned_data={data_id: data_point},
        ):
            events.append(event)
        return events

    return _collect


@pytest.mark.asyncio
async def test_completed_stable_id_item_keeps_the_fast_skip(monkeypatch):
    """add() is idempotent: a completed item is skipped on re-add, changed
    content or not — update() (explicit UUID) or turning off both
    data_cache and incremental_loading are the sanctioned refresh paths."""
    collect = _incremental_run(monkeypatch, completed=True)
    events = await collect()

    run_infos = [e["run_info"] for e in events if isinstance(e, dict) and "run_info" in e]
    assert any(isinstance(info, PipelineRunAlreadyCompleted) for info in run_infos)
    assert not any(isinstance(info, PipelineRunCompleted) for info in run_infos)


@pytest.mark.asyncio
async def test_uncompleted_stable_id_item_processes(monkeypatch):
    collect = _incremental_run(monkeypatch, completed=False)
    events = await collect()

    run_infos = [e["run_info"] for e in events if isinstance(e, dict) and "run_info" in e]
    assert not any(isinstance(info, PipelineRunAlreadyCompleted) for info in run_infos)
    assert any(isinstance(info, PipelineRunCompleted) for info in run_infos)


@pytest.mark.asyncio
async def test_duplicate_source_identity_is_rejected_loudly():
    dlt = pytest.importorskip("dlt")

    import sys

    import cognee.tasks.ingestion.resolve_dlt_sources

    # The package __init__ re-exports the FUNCTION under the module's name,
    # so attribute imports resolve to it; grab the real module for patching.
    resolve_module = sys.modules["cognee.tasks.ingestion.resolve_dlt_sources"]

    @dlt.resource(name="orders")
    def source_a():
        yield {"id": 1}

    @dlt.resource(name="orders")
    def source_b():
        yield {"id": 2}

    shared_id = uuid4()
    duplicate_item = DataItem(
        data="{}",
        system_metadata={"source": "dlt_source", "source_name": "orders"},
        data_id=shared_id,
    )

    with (
        patch.object(
            resolve_module,
            "ingest_dlt_source",
            new=AsyncMock(return_value=DltRows(["row"], loaded_tables=["orders"])),
        ),
        patch.object(resolve_module, "_kept_stored_rows", new=AsyncMock(return_value=None)),
        patch.object(resolve_module, "_tables_left_in_graph", new=AsyncMock(return_value=[])),
        patch.object(
            resolve_module,
            "_build_source_manifest_item",
            new=AsyncMock(return_value=duplicate_item),
        ),
        pytest.raises(ValueError, match="same identity"),
    ):
        await resolve_module.resolve_dlt_sources(
            [source_a(), source_b()], "ds", user=SimpleNamespace(id=uuid4())
        )


@pytest.mark.asyncio
async def test_csv_paths_pass_through_resolve_untouched():
    """resolve no longer converts CSV paths into dlt sources.

    CSVs are owned by the loader engine's dlt_csv_loader (registered above
    csv_loader) inside the ingest pipeline; resolve must leave them exactly
    as they arrived so they reach the loader dispatch.
    """
    pytest.importorskip("dlt")
    import sys

    import cognee.tasks.ingestion.resolve_dlt_sources

    resolve_module = sys.modules["cognee.tasks.ingestion.resolve_dlt_sources"]

    data = ["/data/orders.csv", "just a plain note"]
    result, cleanup = await resolve_module.resolve_dlt_sources(
        data, "ds", user=SimpleNamespace(id=uuid4())
    )

    assert result == data
    assert cleanup is None


@pytest.mark.asyncio
async def test_update_pinned_dlt_source_is_unwrapped_and_resolved():
    """update()'s full rebuild re-adds the replacement as a DataItem wrapping the
    dlt resource, pinned to the manifest's id. resolve must ingest it like a
    bare resource and hand back the manifest, not pass the wrapper through to
    the loader (which cannot read a DltResource)."""
    dlt = pytest.importorskip("dlt")

    import sys

    import cognee.tasks.ingestion.resolve_dlt_sources

    resolve_module = sys.modules["cognee.tasks.ingestion.resolve_dlt_sources"]

    @dlt.resource(name="people")
    def people():
        yield {"id": 1}

    manifest_id = uuid4()
    manifest = DataItem(
        data="{}",
        system_metadata={"source": "dlt_source", "source_name": "people"},
        data_id=manifest_id,
    )
    ingest = AsyncMock(return_value=DltRows(["row"], loaded_tables=["people"]))

    with (
        patch.object(resolve_module, "ingest_dlt_source", new=ingest),
        patch.object(resolve_module, "_kept_stored_rows", new=AsyncMock(return_value=None)),
        patch.object(resolve_module, "_tables_left_in_graph", new=AsyncMock(return_value=[])),
        patch.object(resolve_module, "get_unique_data_id", new=AsyncMock(return_value=manifest_id)),
        patch.object(
            resolve_module, "_build_source_manifest_item", new=AsyncMock(return_value=manifest)
        ),
    ):
        result, _cleanup = await resolve_module.resolve_dlt_sources(
            DataItem(data=people(), data_id=manifest_id), "ds", user=SimpleNamespace(id=uuid4())
        )

    ingest.assert_awaited_once()
    assert result == [manifest]


@pytest.mark.asyncio
async def test_update_pinned_dlt_source_must_keep_its_source_name():
    """A replacement resolving to another manifest identity is a different
    document; rebuilding it under the old id is refused before any write."""
    dlt = pytest.importorskip("dlt")

    import sys

    import cognee.tasks.ingestion.resolve_dlt_sources
    from cognee.exceptions import CogneeValidationError

    resolve_module = sys.modules["cognee.tasks.ingestion.resolve_dlt_sources"]

    @dlt.resource(name="staff")
    def staff():
        yield {"id": 1}

    ingest = AsyncMock(return_value=["row"])
    with (
        patch.object(resolve_module, "ingest_dlt_source", new=ingest),
        patch.object(resolve_module, "get_unique_data_id", new=AsyncMock(return_value=uuid4())),
        pytest.raises(CogneeValidationError, match="same source name"),
    ):
        await resolve_module.resolve_dlt_sources(
            DataItem(data=staff(), data_id=uuid4()), "ds", user=SimpleNamespace(id=uuid4())
        )

    ingest.assert_not_awaited()
