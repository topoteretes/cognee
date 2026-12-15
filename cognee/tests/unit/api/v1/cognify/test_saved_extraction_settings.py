"""cognify() applies each dataset's saved extraction settings (SDK-1952)."""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from cognee.modules.cognify.extraction_settings import (
    EXTRACTION_FINGERPRINT,
    extraction_fingerprint,
)
from cognee.modules.cognify.routing import CognifyRoute
from cognee.modules.pipelines.models.DataItemStatus import ITEM_STAMP_FIELDS
from cognee.modules.users.exceptions import PermissionDeniedError
from cognee.shared.data_models import KnowledgeGraph
from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME

cognify_module = importlib.import_module("cognee.api.v1.cognify.cognify")
serve_state_module = importlib.import_module("cognee.api.v1.serve.state")

pytestmark = pytest.mark.asyncio


def _cognify_without_a_pipeline(executor, groups):
    """cognify() up to its pipeline call, with the saved settings given as ``groups``."""
    return (
        patch.object(serve_state_module, "get_remote_client", return_value=None),
        patch.object(cognify_module, "get_pipeline_executor", return_value=executor),
        patch.object(cognify_module, "get_default_tasks", AsyncMock(return_value=[])),
        patch("cognee.modules.migrations.startup.run_migrations_and_block", AsyncMock()),
        patch.object(cognify_module, "get_configured_ontology_resolver", return_value=None),
        patch.object(cognify_module, "_extraction_settings_groups", groups),
    )


async def _run(patches, **kwargs):
    for active in patches:
        active.start()
    try:
        return await cognify_module.cognify(extractor="llm", **kwargs)
    finally:
        for active in reversed(patches):
            active.stop()


async def test_the_saved_prompt_reaches_the_tasks_and_the_fingerprint():
    dataset_id = uuid4()
    executor = AsyncMock(return_value={})
    groups = AsyncMock(return_value=[([dataset_id], None, "saved prompt")])
    patches = _cognify_without_a_pipeline(executor, groups)

    await _run(patches, datasets=[dataset_id])

    groups.assert_awaited_once_with([dataset_id], None, None, None)
    tasks = patches[2].new
    assert tasks.await_args.kwargs["custom_prompt"] == "saved prompt"
    assert tasks.await_args.kwargs["graph_model"] is KnowledgeGraph
    saved = extraction_fingerprint(KnowledgeGraph, "saved prompt")
    assert executor.await_args.kwargs["before_selection"].keywords["fingerprint"] == saved
    # Every item the run completes records it on its completion stamp.
    assert executor.await_args.kwargs["extras"][ITEM_STAMP_FIELDS] == {
        EXTRACTION_FINGERPRINT: saved
    }


async def test_a_run_that_reprocesses_everything_looks_for_no_changed_documents():
    executor = AsyncMock(return_value={})
    groups = AsyncMock(side_effect=lambda datasets, *_: [(datasets, None, None)])

    await _run(
        _cognify_without_a_pipeline(executor, groups),
        datasets=[uuid4()],
        incremental_loading=False,
        data_cache=False,
    )

    assert executor.await_args.kwargs["before_selection"] is None
    assert executor.await_args.kwargs["extras"][ITEM_STAMP_FIELDS] == {
        EXTRACTION_FINGERPRINT: extraction_fingerprint(KnowledgeGraph, None)
    }


async def test_datasets_with_different_saved_settings_run_one_call_per_setting():
    first, second = uuid4(), uuid4()

    async def groups(datasets, user, graph_model, custom_prompt):
        if datasets == [first, second]:
            return [([first], None, "first prompt"), ([second], None, None)]
        return [(datasets, graph_model, custom_prompt)]

    async def executor(**params):
        return {params["datasets"][0]: params["datasets"][0]}

    recorded = AsyncMock(side_effect=executor)
    patches = _cognify_without_a_pipeline(recorded, AsyncMock(side_effect=groups))

    result = await _run(patches, datasets=[first, second], data_per_batch=7)

    assert result == {first: first, second: second}
    assert [call.kwargs["datasets"] for call in recorded.await_args_list] == [[first], [second]]
    # Every other argument of the call reaches each group's run.
    assert {call.kwargs["data_per_batch"] for call in recorded.await_args_list} == {7}
    prompts = [call.kwargs["custom_prompt"] for call in patches[2].new.await_args_list]
    assert prompts == ["first prompt", None]


async def test_dry_run_refuses_datasets_with_different_saved_settings():
    groups = AsyncMock(return_value=[([uuid4()], None, "a prompt"), ([uuid4()], None, None)])
    patches = _cognify_without_a_pipeline(AsyncMock(), groups)

    with pytest.raises(ValueError, match="different saved extraction settings"):
        await _run(patches, dry_run=True)


# --- The documents another model or prompt built ----------------------------- #


def _reextract(rows, may_delete=True, code_ids=()):
    forget = AsyncMock()
    lookup = AsyncMock(return_value=rows)
    restamp = AsyncMock()

    def route(row):
        return CognifyRoute.CODE if row.id in code_ids else CognifyRoute.STANDARD

    patches = (
        patch("cognee.api.v1.forget.forget", forget),
        patch(
            "cognee.modules.data.methods.get_dataset_data.get_dataset_data_with_changed_stamp",
            lookup,
        ),
        patch(
            "cognee.modules.data.methods.publish_updated_data.record_on_completion_stamps",
            restamp,
        ),
        patch(
            "cognee.modules.data.methods.get_authorized_dataset",
            AsyncMock(return_value=SimpleNamespace() if may_delete else None),
        ),
        patch.object(cognify_module, "cognify_route_for", route),
        patch(
            "cognee.modules.data.methods.get_selected_dataset_data.get_selected_dataset_data",
            AsyncMock(),
        ),
    )
    return forget, lookup, restamp, patches


async def _run_reextract(patches, dataset, user, data=None):
    for active in patches:
        active.start()
    try:
        await cognify_module._reextract_changed_documents(
            dataset, user, fingerprint="now", data=data
        )
    finally:
        for active in reversed(patches):
            active.stop()


async def test_changed_documents_lose_their_memory_so_the_run_extracts_them_again():
    dataset, user = SimpleNamespace(id=uuid4(), name="ds"), SimpleNamespace(id=uuid4())
    changed = [SimpleNamespace(id=uuid4()), SimpleNamespace(id=uuid4())]
    selected = [uuid4()]
    forget, lookup, restamp, patches = _reextract(changed)

    await _run_reextract(patches, dataset, user, data=selected)

    lookup.assert_awaited_once_with(
        dataset.id, COGNIFY_PIPELINE_NAME, EXTRACTION_FINGERPRINT, "now", selected
    )
    assert [call.kwargs for call in forget.await_args_list] == [
        {"data_id": row.id, "dataset_id": dataset.id, "memory_only": True, "user": user}
        for row in changed
    ]
    assert restamp.await_args.args[0] == []


async def test_a_selection_the_run_would_refuse_is_refused_before_anything_is_dropped():
    dataset, user = SimpleNamespace(id=uuid4(), name="ds"), SimpleNamespace(id=uuid4())
    forget, lookup, restamp, patches = _reextract([SimpleNamespace(id=uuid4())])
    patches[-1].new.side_effect = ValueError("not a row of the dataset")

    with pytest.raises(ValueError, match="not a row of the dataset"):
        await _run_reextract(patches, dataset, user, data=[uuid4()])

    lookup.assert_not_awaited()
    forget.assert_not_awaited()
    restamp.assert_not_awaited()


async def test_a_code_file_is_not_processed_again_and_its_stamp_is_brought_up_to_date():
    """Only the standard route extracts with a graph model and prompt. Without
    the new stamp the row would be found again by every later run."""
    dataset, user = SimpleNamespace(id=uuid4(), name="ds"), SimpleNamespace(id=uuid4())
    document, code_file = SimpleNamespace(id=uuid4()), SimpleNamespace(id=uuid4())
    forget, _lookup, restamp, patches = _reextract([document, code_file], code_ids={code_file.id})

    await _run_reextract(patches, dataset, user)

    assert [call.kwargs["data_id"] for call in forget.await_args_list] == [document.id]
    restamp.assert_awaited_once_with(
        [code_file.id], dataset.id, COGNIFY_PIPELINE_NAME, {EXTRACTION_FINGERPRINT: "now"}
    )


async def test_nothing_changed_forgets_nothing_and_checks_no_permission():
    dataset, user = SimpleNamespace(id=uuid4(), name="ds"), SimpleNamespace(id=uuid4())
    forget, _lookup, _restamp, patches = _reextract([], may_delete=False)

    await _run_reextract(patches, dataset, user)

    forget.assert_not_awaited()


async def test_reextraction_needs_delete_permission():
    dataset, user = SimpleNamespace(id=uuid4(), name="ds"), SimpleNamespace(id=uuid4())
    forget, _lookup, _restamp, patches = _reextract([SimpleNamespace(id=uuid4())], may_delete=False)

    with pytest.raises(PermissionDeniedError):
        await _run_reextract(patches, dataset, user)

    forget.assert_not_awaited()
