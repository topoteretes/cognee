"""SDK-1951: the cognify step that gives edited dlt documents their new revision."""

import importlib
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from cognee.modules.pipelines.models.PipelineRunInfo import PipelineRunCompleted

cognify_module = importlib.import_module("cognee.api.v1.cognify.cognify")
incremental_module = importlib.import_module("cognee.api.v1.update.incremental")
update_module = importlib.import_module("cognee.api.v1.update.update")
revisions_module = importlib.import_module("cognee.tasks.ingestion.pending_document_revisions")
context_module = importlib.import_module("cognee.context_global_variables")

BUILD = {
    "graph_model": object,
    "custom_prompt": None,
    "chunker": object,
    "extractor": "llm",
    "vector_db_config": None,
    "graph_db_config": None,
}


def _revision(node_set_changed: bool, node_set: list[str]):
    return SimpleNamespace(
        data_id=uuid4(), item=SimpleNamespace(node_set=node_set), node_set_changed=node_set_changed
    )


@pytest.fixture
def builders(monkeypatch):
    chunk_level, whole = AsyncMock(), AsyncMock()
    monkeypatch.setattr(incremental_module, "incremental_update", chunk_level)
    monkeypatch.setattr(update_module, "replace_document_content", whole)
    return chunk_level, whole


@pytest.mark.asyncio
async def test_a_revision_with_the_same_node_sets_is_built_chunk_by_chunk(builders):
    chunk_level, whole = builders

    await cognify_module._build_revision(
        _revision(False, ["team"]), SimpleNamespace(id=uuid4(), name="ds"), object(), **BUILD
    )

    chunk_level.assert_awaited_once()
    whole.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("node_set", [["other"], []])
async def test_a_revision_with_other_node_sets_is_rebuilt_whole_with_them(builders, node_set):
    """The chunk-level update does not reconcile node sets; an empty list clears them."""
    chunk_level, whole = builders

    await cognify_module._build_revision(
        _revision(True, node_set), SimpleNamespace(id=uuid4(), name="ds"), object(), **BUILD
    )

    chunk_level.assert_not_awaited()
    assert whole.await_args.kwargs["node_set"] == node_set


@pytest.mark.asyncio
async def test_revisions_are_built_with_the_runs_model_settings(monkeypatch):
    dataset = SimpleNamespace(id=uuid4(), owner_id=uuid4(), name="ds")
    llm_config, embedding_config = object(), object()
    entered = []

    @asynccontextmanager
    async def scope(dataset_id, owner_id, llm_config=None, embedding_config=None):
        entered.append((dataset_id, owner_id, llm_config, embedding_config))
        yield

    monkeypatch.setattr(context_module, "set_database_global_context_variables", scope)
    monkeypatch.setattr(
        revisions_module,
        "pending_document_revisions",
        AsyncMock(return_value=[SimpleNamespace(data_id=uuid4(), item=None)]),
    )
    monkeypatch.setattr(
        importlib.import_module("cognee.modules.data.methods"),
        "get_authorized_dataset",
        AsyncMock(return_value=dataset),
    )

    await cognify_module._apply_pending_revisions(
        dataset,
        object(),
        data=None,
        llm_config=llm_config,
        embedding_config=embedding_config,
        failures={},
        **BUILD,
    )

    assert entered == [(dataset.id, dataset.owner_id, llm_config, embedding_config)]


@pytest.mark.asyncio
async def test_a_user_who_may_not_delete_leaves_the_revisions_waiting(monkeypatch, builders):
    """Building a revision replaces a document's graph, which needs delete permission.
    The rest of the run does not: a collaborator who may write still cognifies the new
    documents, and the edited ones are reported as still holding their earlier revision."""
    from cognee.modules.users.exceptions import PermissionDeniedError

    chunk_level, whole = builders
    dataset = SimpleNamespace(id=uuid4(), owner_id=uuid4(), name="ds")
    monkeypatch.setattr(
        revisions_module,
        "pending_document_revisions",
        AsyncMock(return_value=[_revision(False, []), _revision(False, [])]),
    )
    monkeypatch.setattr(
        importlib.import_module("cognee.modules.data.methods"),
        "get_authorized_dataset",
        AsyncMock(return_value=None),
    )
    failures: dict = {}

    await cognify_module._apply_pending_revisions(
        dataset,
        object(),
        data=None,
        llm_config=None,
        embedding_config=None,
        failures=failures,
        **BUILD,
    )

    assert [type(error) for error in failures[dataset.id]] == [PermissionDeniedError] * 2
    chunk_level.assert_not_awaited()
    whole.assert_not_awaited()


def test_revisions_that_could_not_be_built_are_written_on_the_datasets_run():
    failed, fine = uuid4(), uuid4()
    result = {
        dataset_id: PipelineRunCompleted(
            pipeline_run_id=uuid4(), dataset_id=dataset_id, dataset_name="ds"
        )
        for dataset_id in (failed, fine)
    }

    cognify_module._report_revision_failures(
        result, {failed: [ConnectionError("unreachable"), ValueError("second")]}
    )

    assert result[failed].pending_revision_error.startswith("2 edited document(s)")
    assert "ConnectionError" in result[failed].pending_revision_error
    assert result[fine].pending_revision_error is None
