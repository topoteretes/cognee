"""Journey 7: sequential cognify on a low-memory host (FR-0025).

The unit tests pin the arguments each layer hands down. These journeys run the real pipeline, the
real relational database and the real graph/vector stores (only the two AI calls are the
deterministic stand-ins) and check what an operator relies on:

* ``processing_mode="sequential"`` really runs one data item at a time, and the spy that says so
  does see concurrency in parallel mode (so the assertion is not vacuous).
* Cognify over rows that are already stored does not touch ``add`` and builds the same graph
  parallel mode would.
* An identical second request, and a request after more rows arrived, only process what is
  pending. This is the "incremental rerun" criterion, proven without a 6455-row dataset.
* In-flight progress carries active/queued/pending/last_progress_at, and ``stalled`` is derived
  from a real ``STARTED`` run row.
"""

from __future__ import annotations

import asyncio
import importlib
from datetime import datetime, timezone
from uuid import UUID

import pytest

import cognee
from cognee.modules.data.methods import get_dataset_processing_status
from cognee.modules.pipelines.models.PipelineRun import PipelineRunStatus
from cognee.modules.pipelines.operations import (
    log_pipeline_run_complete,
    log_pipeline_run_progress,
    log_pipeline_run_start,
)
from cognee.modules.pipelines.utils import generate_pipeline_id
from cognee.tests.journeys import _support

pytestmark = [
    pytest.mark.journey,
    pytest.mark.skipif(
        not _support.IS_MOCK,
        reason="counts extraction calls on the deterministic mock LLM (COGNEE_JOURNEY_MODE=mock)",
    ),
]

PIPELINE = "cognify_pipeline"

# One chunk each, and titles outside the golden corpus so the mock LLM extracts a graph from the
# text itself.
DOCS = [
    (
        "Title: Quillfeather Archive\n\nThe Quillfeather Archive was catalogued by Ione Vasquez "
        "and stores tide charts."
    ),
    (
        "Title: Ratchet Lantern Guild\n\nThe Ratchet Lantern Guild is led by Mikael Orsted and "
        "meets above the ferry office."
    ),
    (
        "Title: Sorrel Bridge Ledger\n\nThe Sorrel Bridge Ledger records tolls collected by "
        "Tamsin Haldorsen each spring."
    ),
    (
        "Title: Umber Kiln Works\n\nThe Umber Kiln Works fires glazed tiles for the Quillfeather "
        "Archive under foreman Yusuf Adeyemi."
    ),
]


def _extraction_calls(mock_llm) -> int:
    """Graph-extraction LLM calls so far: one per chunk the pipeline actually processes."""
    return sum(1 for name, _ in mock_llm.calls if name == "KnowledgeGraph")


async def _add_docs(dataset: str, docs: list[str]) -> UUID:
    for doc in docs:
        await cognee.add(doc, dataset_name=dataset)
    return UUID(str(await _dataset_id(dataset)))


async def _dataset_id(dataset: str) -> UUID:
    from cognee.modules.users.methods import get_default_user

    found = await _support.dataset_id_by_name(dataset, await get_default_user())
    assert found is not None, f"dataset {dataset!r} was not created"
    return found


async def _item_status(dataset_id: UUID) -> dict:
    return await get_dataset_processing_status(dataset_id, pipeline_name=PIPELINE)


async def _data_ids(dataset_id: UUID, user) -> set[str]:
    return {str(item.id) for item in await cognee.datasets.list_data(dataset_id, user)}


class _ItemSpy:
    """Wraps ``run_tasks_data_item`` to record how many items are in flight at once."""

    def __init__(self, delay: float = 0.05):
        self.delay = delay
        self.running = 0
        self.max_running = 0
        self.started = 0

    def install(self, monkeypatch) -> None:
        module = importlib.import_module("cognee.modules.pipelines.operations.run_tasks")
        original = module.run_tasks_data_item

        async def wrapped(*args, **kwargs):
            pipeline_name = args[3] if len(args) > 3 else kwargs.get("pipeline_name")
            if pipeline_name != PIPELINE:
                return await original(*args, **kwargs)
            self.started += 1
            self.running += 1
            self.max_running = max(self.max_running, self.running)
            try:
                # A beat inside the item lets any concurrent sibling overlap with it.
                await asyncio.sleep(self.delay)
                return await original(*args, **kwargs)
            finally:
                self.running -= 1

        monkeypatch.setattr(module, "run_tasks_data_item", wrapped)


async def _try_progress(dataset_id: UUID) -> dict | None:
    """The ``{status, progress, stalled}`` entry for the dataset's cognify run, if a run exists."""
    shaped = await cognee.datasets.get_progress([dataset_id], [PIPELINE])
    entry = shaped.get(str(dataset_id)) or shaped.get(dataset_id)
    if isinstance(entry, dict) and PIPELINE in entry:
        entry = entry[PIPELINE]
    return entry if isinstance(entry, dict) else None


async def _progress(dataset_id: UUID) -> dict:
    entry = await _try_progress(dataset_id)
    assert entry is not None, f"no cognify run row for dataset {dataset_id}"
    return entry


def _status_text(entry: dict) -> str:
    value = entry["status"]
    return str(getattr(value, "value", value))


# --- one item at a time, and the same graph parallel mode builds ---------------------------


@pytest.mark.asyncio
async def test_sequential_runs_one_item_at_a_time_and_builds_the_parallel_graph(
    clean_env, default_user, mock_llm, monkeypatch
):
    seq_id = await _add_docs("journey_seq", DOCS)
    par_id = await _add_docs("journey_par", DOCS)

    # Rows are stored and untouched by any pipeline yet.
    before_ids = await _data_ids(seq_id, default_user)
    status = await _item_status(seq_id)
    assert (status["total"], status["completed"], status["pending"]) == (4, 0, 4)

    spy = _ItemSpy()
    spy.install(monkeypatch)
    calls_before = _extraction_calls(mock_llm)

    await cognee.cognify(["journey_seq"], processing_mode="sequential")

    assert spy.started == 4
    assert spy.max_running == 1, f"sequential mode ran {spy.max_running} items at once"
    assert _extraction_calls(mock_llm) - calls_before == 4
    status = await _item_status(seq_id)
    assert (status["total"], status["completed"], status["pending"]) == (4, 4, 0)
    # Cognify over stored rows never re-ingests: same rows, same ids.
    assert await _data_ids(seq_id, default_user) == before_ids

    # Control: the spy does see overlap in parallel mode, so the check above is not vacuous.
    par_spy = _ItemSpy()
    par_spy.install(monkeypatch)
    await cognee.cognify(["journey_par"], processing_mode="parallel")
    assert par_spy.max_running > 1, "the spy could not observe concurrency in parallel mode"

    seq = await _support.snapshot_dataset(seq_id, default_user)
    par = await _support.snapshot_dataset(par_id, default_user)
    assert seq.graph_nodes > 0
    assert (seq.graph_nodes, seq.graph_edges) == (par.graph_nodes, par.graph_edges), (
        f"sequential and parallel graphs differ: {seq} vs {par}"
    )
    if seq.vector_rows is not None:
        assert seq.vector_rows == par.vector_rows, (
            f"vector rows differ: {seq.vector_rows} vs {par.vector_rows}"
        )


# --- incremental reruns --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_identical_sequential_rerun_is_a_noop(clean_env, default_user, mock_llm):
    dataset_id = await _add_docs("journey_rerun", DOCS)
    await cognee.cognify(["journey_rerun"], processing_mode="sequential")

    base = await _support.snapshot_dataset(dataset_id, default_user)
    base_ids = await _data_ids(dataset_id, default_user)
    assert (await _item_status(dataset_id))["completed"] == 4
    calls_before = _extraction_calls(mock_llm)

    await cognee.cognify(["journey_rerun"], processing_mode="sequential")

    assert _extraction_calls(mock_llm) == calls_before, (
        "the identical re-run extracted again instead of skipping completed items"
    )
    assert await _support.snapshot_dataset(dataset_id, default_user) == base
    assert await _data_ids(dataset_id, default_user) == base_ids
    status = await _item_status(dataset_id)
    assert (status["total"], status["completed"], status["pending"]) == (4, 4, 0)


@pytest.mark.asyncio
async def test_sequential_resume_processes_only_pending_items(clean_env, default_user, mock_llm):
    dataset_id = await _add_docs("journey_resume", DOCS[:2])
    await cognee.cognify(["journey_resume"], processing_mode="sequential")
    first = await _item_status(dataset_id)
    assert (first["completed"], first["pending"]) == (2, 0)
    done_ids = {item["id"] for item in first["items"] if item["completed"]}

    # More rows arrive later (the 6455-row case: some items completed, the rest waiting).
    await _add_docs("journey_resume", DOCS[2:])
    mid = await _item_status(dataset_id)
    assert (mid["total"], mid["completed"], mid["pending"]) == (4, 2, 2)
    calls_before = _extraction_calls(mock_llm)

    await cognee.cognify(["journey_resume"], processing_mode="sequential")

    assert _extraction_calls(mock_llm) - calls_before == 2, (
        "resume must extract only the two pending items"
    )
    final = await _item_status(dataset_id)
    assert (final["total"], final["completed"], final["pending"]) == (4, 4, 0)
    assert done_ids <= {item["id"] for item in final["items"] if item["completed"]}


# --- progress and the stalled hint over real rows ------------------------------------------


@pytest.mark.asyncio
async def test_progress_snapshots_over_a_real_sequential_run(
    clean_env, default_user, mock_llm, monkeypatch
):
    dataset_id = await _add_docs("journey_progress", DOCS)
    monkeypatch.setenv("PIPELINE_PROGRESS_INTERVAL_SECONDS", "1e-9")  # every event writes
    _ItemSpy(delay=0.3).install(monkeypatch)  # slow enough to poll mid-run

    run = asyncio.create_task(cognee.cognify(["journey_progress"], processing_mode="sequential"))
    snapshots: list[dict] = []
    try:
        while not run.done():
            entry = await _try_progress(dataset_id)  # no run row until cognify starts
            if entry and entry.get("progress"):
                snapshots.append(entry)
            await asyncio.sleep(0.05)
    finally:
        await run

    assert snapshots, "no in-flight progress snapshot was observable during the run"
    last_seen: datetime | None = None
    for entry in snapshots:
        progress = entry["progress"]
        assert progress["total_items"] == 4
        assert progress["active_items"] <= 1, progress
        assert progress["pending_items"] == progress["queued_items"] + progress["active_items"]
        assert progress["completed_items"] + progress["pending_items"] == progress["total_items"], (
            progress
        )
        assert entry["stalled"] is False
        stamp = datetime.fromisoformat(progress["last_progress_at"])
        assert last_seen is None or stamp >= last_seen, "last_progress_at went backwards"
        last_seen = stamp

    final = await _progress(dataset_id)
    assert _status_text(final) == PipelineRunStatus.DATASET_PROCESSING_COMPLETED.value
    assert final["stalled"] is False
    assert (await _item_status(dataset_id))["completed"] == 4


@pytest.mark.asyncio
async def test_stalled_follows_a_real_started_run_row(
    clean_env, default_user, mock_llm, monkeypatch
):
    dataset_id = await _add_docs("journey_stalled", DOCS[:1])
    monkeypatch.setenv("PIPELINE_STALLED_AFTER_SECONDS", "1")
    pipeline_id = generate_pipeline_id(default_user.id, dataset_id, PIPELINE)

    run = await log_pipeline_run_start(pipeline_id, PIPELINE, dataset_id, user=default_user)
    assert (await _progress(dataset_id))["stalled"] is False  # just started

    await asyncio.sleep(1.4)  # no progress event for longer than the threshold
    entry = await _progress(dataset_id)
    assert _status_text(entry) == PipelineRunStatus.DATASET_PROCESSING_STARTED.value
    assert entry["stalled"] is True

    await log_pipeline_run_progress(
        run.pipeline_run_id,
        pipeline_id,
        PIPELINE,
        dataset_id,
        completed_items=0,
        total_items=1,
        current_stage="extract_graph",
        active_items=1,
        last_progress_at=datetime.now(timezone.utc),
    )
    entry = await _progress(dataset_id)
    assert entry["stalled"] is False
    assert entry["progress"]["active_items"] == 1

    await asyncio.sleep(1.4)
    assert (await _progress(dataset_id))["stalled"] is True  # silent again

    await log_pipeline_run_complete(
        run.pipeline_run_id, pipeline_id, PIPELINE, dataset_id, user=default_user
    )
    entry = await _progress(dataset_id)
    assert _status_text(entry) == PipelineRunStatus.DATASET_PROCESSING_COMPLETED.value
    assert entry["stalled"] is False  # a terminal run is never stalled
