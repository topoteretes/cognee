"""What an index build records before it writes, and what its rollback takes back.

Stores are faked here, so each rule is checked on its own. The same rollback on
the real default stores is in
``tests/integration/tasks/test_global_context_index_rollback.py``.
"""

from importlib import import_module
from types import SimpleNamespace

import pytest

from cognee.infrastructure.databases.vector.exceptions import CollectionNotFoundError
from cognee.modules.cognify.recovery import ROLLBACK_HANDLERS
from cognee.modules.pipelines.models import PipelineContext
from cognee.shared.pipeline_names import MEMIFY_PIPELINE_NAME
from cognee.tasks.memify.global_context_index.build_document_index import build_context_summaries
from cognee.tasks.memify.global_context_index.constants import GLOBAL_CONTEXT_SUMMARY_COLLECTION
from cognee.tasks.memify.global_context_index.rollback import (
    IndexBuildRollback,
    remove_summaries_without_vector,
    undo_abandoned_index_build,
)
from cognee.tasks.storage.add_data_points import SEARCH_INDEXED_IDS
from cognee.tests.unit.tasks.memify.test_build_document_index import two_document_content

build_document_index_module = import_module(
    "cognee.tasks.memify.global_context_index.build_document_index"
)
rollback_module = import_module("cognee.tasks.memify.global_context_index.rollback")


class VectorStore:
    """A store that hands back and takes stored vectors, as the core adapters do."""

    def __init__(self, rows: dict[str, dict]):
        self.rows = rows
        self.retrieved: list[tuple] = []
        self.upserted: list[tuple] = []

    async def retrieve(self, collection_name, data_point_ids, *, include_vector=False):
        self.retrieved.append((collection_name, list(data_point_ids), include_vector))
        return [
            SimpleNamespace(id=row_id, payload=self.rows[row_id])
            for row_id in data_point_ids
            if row_id in self.rows
        ]

    async def upsert_raw_vectors(self, collection_name, points):
        self.upserted.append((collection_name, points))


class VectorStoreWithoutStoredVectors:
    """An adapter whose ``retrieve`` cannot hand back a stored vector."""

    async def retrieve(self, collection_name, data_point_ids):
        raise AssertionError("a store that cannot return vectors must not be asked for them")


def changed_and_existing():
    """A build that replaces beta's bucket and the root and adds alpha's bucket."""
    alpha, beta, root = build_context_summaries(two_document_content())
    existing_texts = {str(beta.id): "beta as stored", str(root.id): "root as stored"}
    return alpha, beta, root, existing_texts


def stored_row(text: str, vector: list[float]) -> dict:
    return {"id": "stored", "text": text, "belongs_to_set": [], "vector": vector}


DATASET = SimpleNamespace(id="ds")


@pytest.fixture
def stores(monkeypatch):
    """The rollback's writes, recorded: node removals, node writes and the sweep."""
    calls = SimpleNamespace(removed=[], written=[], swept=[], vector=None)

    async def fake_engine():
        return SimpleNamespace(graph="graph", vector=calls.vector)

    async def fake_delete(unified_engine, node_ids):
        calls.removed.append(list(node_ids))

    async def fake_persist(summaries, ctx):
        calls.written.append((list(summaries), ctx))

    async def fake_sweep(dataset_id):
        calls.swept.append(dataset_id)
        return []

    monkeypatch.setattr(rollback_module, "get_unified_engine", fake_engine)
    monkeypatch.setattr(rollback_module, "delete_context_index_nodes", fake_delete)
    monkeypatch.setattr(rollback_module, "persist_context_summaries", fake_persist)
    monkeypatch.setattr(rollback_module, "remove_summaries_without_vector", fake_sweep)
    return calls


# --- what the build records ---------------------------------------------------


@pytest.mark.asyncio
async def test_record_keeps_the_stored_text_and_vector_of_what_the_build_replaces():
    alpha, beta, root, existing_texts = changed_and_existing()
    vector_store = VectorStore(
        {
            str(beta.id): stored_row("beta as stored", [0.1, 0.2]),
            str(root.id): stored_row("root as stored", [0.3, 0.4]),
        }
    )
    rollback = IndexBuildRollback()

    await rollback.record(vector_store, existing_texts, [alpha, beta, root], ctx=None)

    assert rollback.added_ids == [str(alpha.id)]
    # The replaced summaries as the index held them: same node, stored text.
    assert [(summary.id, summary.text) for summary in rollback.replaced] == [
        (beta.id, "beta as stored"),
        (root.id, "root as stored"),
    ]
    assert beta.text != "beta as stored"  # the build's own summary is untouched
    # One read, of the replaced summaries only, with their vectors.
    assert vector_store.retrieved == [
        (GLOBAL_CONTEXT_SUMMARY_COLLECTION, [str(beta.id), str(root.id)], True)
    ]
    assert rollback.stored_rows[str(beta.id)]["vector"] == [0.1, 0.2]


@pytest.mark.asyncio
async def test_record_holds_no_rows_for_a_store_that_cannot_return_stored_vectors():
    alpha, beta, root, existing_texts = changed_and_existing()
    rollback = IndexBuildRollback()

    await rollback.record(
        VectorStoreWithoutStoredVectors(), existing_texts, [alpha, beta, root], ctx=None
    )

    assert [summary.id for summary in rollback.replaced] == [beta.id, root.id]
    assert rollback.stored_rows == {}


# --- what the rollback takes back --------------------------------------------


@pytest.mark.asyncio
async def test_undo_puts_replaced_summaries_back_and_removes_added_ones(stores):
    alpha, beta, root, existing_texts = changed_and_existing()
    stores.vector = VectorStore(
        {
            str(beta.id): stored_row("beta as stored", [0.1, 0.2]),
            str(root.id): stored_row("root as stored", [0.3, 0.4]),
        }
    )
    ctx = PipelineContext()
    rollback = IndexBuildRollback()
    await rollback.record(stores.vector, existing_texts, [alpha, beta, root], ctx)

    await rollback.undo(
        dataset=DATASET, pipeline_run_id="run", error=RuntimeError("embedding provider is down")
    )

    assert stores.removed == [[str(alpha.id)]]
    (written, written_ctx) = stores.written[0]
    assert [(summary.id, summary.text) for summary in written] == [
        (beta.id, "beta as stored"),
        (root.id, "root as stored"),
    ]
    # Written back without embedding: their stored vectors follow, as they were.
    assert written_ctx.extras[SEARCH_INDEXED_IDS] == {str(beta.id), str(root.id)}
    assert stores.vector.upserted == [
        (
            GLOBAL_CONTEXT_SUMMARY_COLLECTION,
            [
                {
                    "id": beta.id,
                    "vector": [0.1, 0.2],
                    "payload": {"id": "stored", "text": "beta as stored", "belongs_to_set": []},
                },
                {
                    "id": root.id,
                    "vector": [0.3, 0.4],
                    "payload": {"id": "stored", "text": "root as stored", "belongs_to_set": []},
                },
            ],
        )
    ]
    # Then whatever is still without a vector goes.
    assert stores.swept == ["ds"]


@pytest.mark.asyncio
async def test_undo_writes_back_only_a_summary_whose_stored_vector_it_holds(stores):
    """One with no vector to put back is left to the sweep: written back it would have none."""
    alpha, beta, root, existing_texts = changed_and_existing()
    # The root's vector row is missing, as a killed earlier build leaves it.
    stores.vector = VectorStore({str(beta.id): stored_row("beta as stored", [0.1, 0.2])})
    rollback = IndexBuildRollback()
    await rollback.record(stores.vector, existing_texts, [alpha, beta, root], ctx=None)

    await rollback.undo(dataset=DATASET)

    assert stores.removed == [[str(alpha.id)]]
    assert [summary.id for summary in stores.written[0][0]] == [beta.id]
    assert [point["id"] for point in stores.vector.upserted[0][1]] == [beta.id]
    assert stores.swept == ["ds"]


@pytest.mark.asyncio
async def test_undo_only_sweeps_for_a_run_that_recorded_nothing_or_completed(stores):
    alpha, beta, root, existing_texts = changed_and_existing()
    stores.vector = VectorStore({})

    # A run that failed before the build wrote anything.
    await IndexBuildRollback().undo(dataset=DATASET)

    # A run that failed after the build had written everything.
    rollback = IndexBuildRollback()
    await rollback.record(stores.vector, existing_texts, [alpha, beta, root], ctx=None)
    rollback.complete()
    await rollback.undo(dataset=DATASET)

    assert stores.removed == [] and stores.written == [] and stores.vector.upserted == []
    assert stores.swept == ["ds", "ds"]


# --- what is taken back for a killed process ----------------------------------


def index_engine(nodes, embedded_ids, *, hybrid=False, collection_missing=False):
    """A unified engine over index nodes, of which ``embedded_ids`` have a vector row."""
    removed: list[str] = []

    async def get_filtered_graph_data(attribute_filters):
        assert attribute_filters == [{"type": ["GlobalContextSummary"]}]
        return nodes, []

    async def retrieve(collection_name, data_point_ids):
        assert collection_name == GLOBAL_CONTEXT_SUMMARY_COLLECTION
        if collection_missing:
            raise CollectionNotFoundError("no index collection")
        return [SimpleNamespace(id=row_id) for row_id in data_point_ids if row_id in embedded_ids]

    async def delete_nodes(node_ids):
        removed.extend(node_ids)

    async def delete_data_points(collection_name, ids):
        return None

    engine = SimpleNamespace(
        is_hybrid=hybrid,
        graph=SimpleNamespace(
            get_filtered_graph_data=get_filtered_graph_data, delete_nodes=delete_nodes
        ),
        vector=SimpleNamespace(retrieve=retrieve, delete_data_points=delete_data_points),
        removed=removed,
    )
    return engine


INDEX_NODES = [
    ("embedded", {"dataset_id": "ds", "text": "has a vector"}),
    ("half-written", {"dataset_id": "ds", "text": "has none"}),
    ("another-dataset", {"dataset_id": "other", "text": "has none, and is not ours"}),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "engine_options, removed",
    [
        ({}, ["half-written"]),
        # No collection at all: none of the dataset's summaries has a vector.
        ({"collection_missing": True}, ["embedded", "half-written"]),
        # A store that writes node and vector in one call cannot be left half-written.
        ({"hybrid": True}, []),
    ],
)
async def test_only_this_datasets_summaries_without_a_vector_are_removed(
    monkeypatch, engine_options, removed
):
    engine = index_engine(INDEX_NODES, {"embedded"}, **engine_options)

    async def fake_engine():
        return engine

    monkeypatch.setattr(rollback_module, "get_unified_engine", fake_engine)

    assert await remove_summaries_without_vector("ds") == removed
    assert engine.removed == removed


@pytest.mark.asyncio
async def test_startup_recovery_removes_what_a_killed_build_left(stores):
    # Every memify pipeline runs under one name, so this is the handler of them all.
    assert ROLLBACK_HANDLERS[MEMIFY_PIPELINE_NAME] is undo_abandoned_index_build

    # Called as recovery calls a handler: no record of the dead run, only its dataset.
    await undo_abandoned_index_build(
        pipeline_run_id="dead-run", dataset=DATASET, pipeline_name=MEMIFY_PIPELINE_NAME
    )

    assert stores.swept == ["ds"]
    assert stores.removed == [] and stores.written == []


# --- where the build and its pipeline call it ---------------------------------


class RecordingRollback:
    """Stands in for the rollback, to see when the build tells it what."""

    def __init__(self, steps):
        self.steps = steps
        self.recorded = None

    async def record(self, vector_engine, existing_texts, changed, ctx):
        self.steps.append("record")
        self.recorded = (vector_engine, existing_texts, [summary.id for summary in changed])

    def complete(self):
        self.steps.append("complete")


def record_build_steps(monkeypatch, steps, failing=None):
    """Replace the build's writes by recorders of their order; ``failing`` raises there."""

    def step(name):
        async def run(*args, **kwargs):
            steps.append(name)
            if name == failing:
                raise RuntimeError(f"{name} failed")

        return run

    async def fake_engine():
        return SimpleNamespace(graph="graph", vector="vector")

    monkeypatch.setattr(build_document_index_module, "get_unified_engine", fake_engine)
    for name, attribute in (
        ("delete stale nodes", "delete_context_index_nodes"),
        ("drop stored vectors", "safe_delete_context_vectors"),
        ("write summaries", "persist_context_summaries"),
        ("write edges", "persist_context_index_edges"),
        ("sync routes", "sync_dataset_routes"),
    ):
        monkeypatch.setattr(build_document_index_module, attribute, step(name))


def content_with_a_replaced_and_an_added_bucket():
    alpha, beta, root = build_context_summaries(two_document_content())
    content = two_document_content(
        existing_summary_texts={str(beta.id): "beta as stored", str(root.id): root.text}
    )
    return content, alpha, beta


@pytest.mark.asyncio
async def test_the_build_records_before_it_drops_a_vector_and_syncs_routes_last(monkeypatch):
    steps: list[str] = []
    record_build_steps(monkeypatch, steps)
    content, alpha, beta = content_with_a_replaced_and_an_added_bucket()
    rollback = RecordingRollback(steps)

    await build_document_index_module.build_document_index(content, rollback=rollback)

    # Recorded before the first write over a stored summary. The routing rows
    # live in another store, so they are the last write: nothing after them can
    # fail the build and leave them ahead of an index that was put back.
    assert steps == [
        "delete stale nodes",
        "record",
        "drop stored vectors",
        "write summaries",
        "write edges",
        "sync routes",
        "complete",
    ]
    assert rollback.recorded == ("vector", content.existing_summary_texts, [alpha.id, beta.id])


@pytest.mark.asyncio
async def test_a_build_that_fails_stays_recorded_for_the_rollback(monkeypatch):
    steps: list[str] = []
    record_build_steps(monkeypatch, steps, failing="sync routes")
    content, _alpha, _beta = content_with_a_replaced_and_an_added_bucket()

    with pytest.raises(RuntimeError, match="sync routes failed"):
        await build_document_index_module.build_document_index(
            content, rollback=RecordingRollback(steps)
        )

    assert "record" in steps and "complete" not in steps


@pytest.mark.asyncio
@pytest.mark.parametrize("method, rolled_back", [("from_entities", True), ("llm", False)])
async def test_the_pipeline_run_gets_the_build_rollback_as_its_handler(
    monkeypatch, method, rolled_back
):
    pipeline_module = import_module("cognee.memify_pipelines.global_context_index")
    run = {}

    async def fake_run_memify_tasks(**kwargs):
        run.update(kwargs)

    monkeypatch.setattr(pipeline_module, "run_memify_tasks", fake_run_memify_tasks)

    await pipeline_module.global_context_index_pipeline(user="user", dataset="ds", method=method)

    handler = run["rollback_handler"]
    if rolled_back:
        assert isinstance(handler.__self__, IndexBuildRollback) and handler.__name__ == "undo"
    else:
        # The ``llm`` method extends the buckets it finds and records nothing.
        assert handler is None


@pytest.mark.asyncio
async def test_memify_hands_a_pipeline_rollback_handler_to_its_run(monkeypatch):
    run_memify_tasks_module = import_module("cognee.modules.memify.run_memify_tasks")
    run = {}

    async def noop(*args, **kwargs):
        return None

    async def fake_resolve(dataset, user):
        return user, [SimpleNamespace(id="dataset-id")]

    async def fake_executor(**kwargs):
        run.update(kwargs)

    async def rollback_handler(**kwargs):
        return None

    monkeypatch.setattr(run_memify_tasks_module, "setup", noop)
    monkeypatch.setattr(
        "cognee.modules.migrations.startup.run_migrations_and_block", noop, raising=True
    )
    monkeypatch.setattr(run_memify_tasks_module, "resolve_authorized_user_datasets", fake_resolve)
    monkeypatch.setattr(
        run_memify_tasks_module, "get_pipeline_executor", lambda run_in_background: fake_executor
    )

    await run_memify_tasks_module.run_memify_tasks(
        extraction_tasks=["task"],
        enrichment_tasks=[],
        dataset="ds",
        user="user",
        rollback_handler=rollback_handler,
    )

    assert run["rollback_handler"] is rollback_handler
    assert run["pipeline_name"] == MEMIFY_PIPELINE_NAME == "memify_pipeline"
