"""Custom store configs route update() through the full rebuild flow.

The incremental engine resolves its engines from global/dataset context, so
it cannot honor per-call ``vector_db_config``/``graph_db_config`` — running
it anyway would silently read and write the DEFAULT stores while the
caller's stores never see the edit. update() must therefore skip the
incremental attempt whenever either config is provided and take the full
flow, whose pipelines apply the configs. Without configs the incremental
path stays first choice.
"""

import sys
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from pydantic import BaseModel

import cognee.api.v1.update.update  # bind the real submodule
from cognee.api.v1.update.incremental import IncrementalUpdateNotPossible, RefusalReason
from cognee.modules.chunking import chunker_registry
from cognee.modules.chunking.Chunker import Chunker
from cognee.modules.chunking.CsvChunker import CsvChunker
from cognee.modules.chunking.TextChunker import TextChunker
from cognee.modules.cognify.config import get_cognify_config
from cognee.modules.pipelines.models.PipelineRunInfo import PipelineRunCompleted
from cognee.shared.data_models import KnowledgeGraph
from cognee.tasks.ingestion.data_item import DataItem

update_module = sys.modules["cognee.api.v1.update.update"]
data_methods_module = sys.modules["cognee.modules.data.methods"]

pytestmark = pytest.mark.asyncio

FULL_RUN_ID = uuid4()


def _full_result(dataset_id):
    """What cognify() hands back for the rebuild: one completed run per dataset."""
    return {
        dataset_id: PipelineRunCompleted(
            pipeline_run_id=FULL_RUN_ID, dataset_id=dataset_id, dataset_name="ds"
        )
    }


def _engine_summary(status="incremental"):
    """The chunk-level engine's raw summary, as incremental_update() returns it."""
    return {
        "status": status,
        "regions": 1,
        "deleted_chunks": 1,
        "added_chunks": 2,
        "reused_chunks": 0,
        "redated_chunks": 0,
        "kept_chunks": 5,
        "reindexed_chunks": 0,
        "total_chunks": 7,
        "pipeline_run_id": uuid4(),
    }


async def _settings_as_passed(dataset_id, graph_model, custom_prompt):
    """resolve_extraction_settings() for a dataset with nothing saved."""
    return graph_model or KnowledgeGraph, custom_prompt


def _relational_engine_stub(row):
    session = MagicMock()
    session.get = AsyncMock(return_value=row)
    session.commit = AsyncMock()
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=session)
    context.__aexit__ = AsyncMock(return_value=False)
    engine = MagicMock()
    engine.get_async_session = MagicMock(return_value=context)
    return engine


def _patches(
    data_id, incremental, full_result, row=None, extractor="llm", cognify=None, runtime=None
):
    """update() with its collaborators stubbed, as one context manager.

    ``extractor`` is what the (stubbed) resolution returns; ``cognify`` and
    ``runtime`` take the caller's mocks when a test needs to read them back.
    """
    row = row if row is not None else SimpleNamespace(id=data_id, legacy_id=None, owner_id=uuid4())
    relational_module = sys.modules["cognee.infrastructure.databases.relational"]
    cognify = cognify if cognify is not None else AsyncMock(return_value=full_result)
    runtime = runtime if runtime is not None else AsyncMock()
    stack = ExitStack()
    for patched in (
        patch.object(
            data_methods_module,
            "get_authorized_dataset",
            AsyncMock(return_value=SimpleNamespace(id=uuid4(), name="ds")),
        ),
        patch.object(data_methods_module, "resolve_data_id", AsyncMock(return_value=data_id)),
        patch.object(
            relational_module,
            "get_relational_engine",
            MagicMock(return_value=_relational_engine_stub(row)),
        ),
        patch.object(update_module, "incremental_update", incremental),
        patch.object(update_module, "forget", AsyncMock()),
        patch.object(data_methods_module, "reset_data_pipeline_status", AsyncMock()),
        patch.object(update_module, "add", AsyncMock()),
        patch.object(update_module, "cognify", cognify),
        patch.object(update_module, "recorded_chunk_budget", AsyncMock(return_value=None)),
        patch.object(update_module, "resolve_extractor", lambda value, config: extractor),
        patch.object(update_module, "ensure_extractor_runtime", runtime),
        patch.object(update_module, "resolve_extraction_settings", _settings_as_passed),
    ):
        stack.enter_context(patched)
    return stack


async def test_custom_configs_skip_the_incremental_path():
    data_id, dataset_id = uuid4(), uuid4()
    incremental = AsyncMock()
    full_result = _full_result(dataset_id)

    for config_kwargs in (
        {"vector_db_config": {"vector_db_provider": "custom"}},
        {"graph_db_config": {"graph_database_provider": "custom"}},
        {
            "vector_db_config": {"vector_db_provider": "custom"},
            "graph_db_config": {"graph_database_provider": "custom"},
        },
    ):
        incremental.reset_mock()
        with _patches(data_id, incremental, full_result):
            result = await update_module.update(
                data_id=data_id,
                data="new content",
                dataset_id=dataset_id,
                user=SimpleNamespace(id=uuid4()),
                **config_kwargs,
            )
        incremental.assert_not_called()
        assert result["status"] == "full_rebuild", "custom-config updates must run the full flow"
        assert result["fallback"]["reason"] is RefusalReason.PER_CALL_DB_CONFIG
        assert result["pipeline_run_id"] == FULL_RUN_ID


@pytest.mark.parametrize(
    "data, node_set",
    (
        ("new content", ["group"]),
        (DataItem(data="new content", node_set=["notion:ws:root"]), None),
    ),
)
async def test_a_node_set_goes_to_the_engine_which_compares_it_with_the_stored_one(data, node_set):
    """Passing a node set no longer rules the chunk-level path out: the engine
    decides, with the stored row in hand, whether it is a change."""
    data_id, dataset_id = uuid4(), uuid4()
    incremental = AsyncMock(return_value=_engine_summary())

    with _patches(data_id, incremental, _full_result(dataset_id)):
        result = await update_module.update(
            data_id=data_id,
            data=data,
            dataset_id=dataset_id,
            user=SimpleNamespace(id=uuid4()),
            node_set=node_set,
        )

    assert result["status"] == "incremental"
    assert result["fallback"] is None
    assert incremental.await_args.kwargs["node_set"] == node_set
    assert incremental.await_args.kwargs["data"] is data


async def test_node_set_change_is_refused_by_the_engine_and_rebuilt_in_full():
    data_id, dataset_id = uuid4(), uuid4()
    incremental = AsyncMock(
        side_effect=IncrementalUpdateNotPossible(
            "the update changes the document's node set", RefusalReason.UNSUPPORTED_METADATA
        )
    )

    with _patches(data_id, incremental, _full_result(dataset_id)):
        result = await update_module.update(
            data_id=data_id,
            data="new content",
            dataset_id=dataset_id,
            user=SimpleNamespace(id=uuid4()),
            node_set=["updated-group"],
        )
        add = update_module.add

    assert result["status"] == "full_rebuild"
    assert result["fallback"]["reason"] is RefusalReason.UNSUPPORTED_METADATA
    assert "node set" in result["fallback"]["detail"]
    # The rebuild is what applies the new membership.
    assert add.await_args.kwargs["node_set"] == ["updated-group"]


@pytest.mark.parametrize(
    "data",
    (
        DataItem(data="new content", label="renamed"),
        DataItem(data="new content", label=""),
        DataItem(data="new content", external_metadata={"source": "crm"}),
        DataItem(data="new content", external_metadata={}),
    ),
)
async def test_data_item_label_or_metadata_skips_the_incremental_path(data):
    """The chunk-level engine reconciles chunks, not the row's label or
    external_metadata, and an explicit empty value is a request to clear."""
    data_id, dataset_id = uuid4(), uuid4()
    incremental = AsyncMock()

    with _patches(data_id, incremental, _full_result(dataset_id)):
        result = await update_module.update(
            data_id=data_id,
            data=data,
            dataset_id=dataset_id,
            user=SimpleNamespace(id=uuid4()),
        )

    incremental.assert_not_called()
    assert result["status"] == "full_rebuild"
    assert result["fallback"]["reason"] is RefusalReason.UNSUPPORTED_METADATA


_NODE_SET_CHANGE = IncrementalUpdateNotPossible("node set", RefusalReason.UNSUPPORTED_METADATA)
_OTHER_SETTINGS = IncrementalUpdateNotPossible(
    "graph model or prompt", RefusalReason.CUSTOM_EXTRACTION_CONFIG
)


class _CustomGraph(BaseModel):
    name: str


@pytest.mark.parametrize(
    "update_kwargs, engine_refusal",
    (
        ({"node_set": ["updated-group"]}, _NODE_SET_CHANGE),
        ({"data": DataItem(data="new content", label="renamed")}, None),
        ({"graph_model": _CustomGraph}, _OTHER_SETTINGS),
        ({"custom_prompt": "Extract only explicitly stated facts."}, _OTHER_SETTINGS),
        ({"vector_db_config": {"vector_db_provider": "custom"}}, None),
        ({"graph_db_config": {"graph_database_provider": "custom"}}, None),
        ({"chunk_level_diff": False}, None),
    ),
)
async def test_every_full_rebuild_route_keeps_the_recorded_chunk_budget(
    update_kwargs, engine_refusal
):
    """Whichever way the rebuild was decided, the document is cut again at the
    budget its stored chunks record, not at the provider default."""
    data_id, dataset_id = uuid4(), uuid4()
    cognify = AsyncMock(return_value=_full_result(dataset_id))
    incremental = AsyncMock(side_effect=engine_refusal)

    with (
        _patches(data_id, incremental, _full_result(dataset_id), cognify=cognify),
        patch.object(update_module, "recorded_chunk_budget", AsyncMock(return_value=60)),
    ):
        result = await update_module.update(
            **{
                "data_id": data_id,
                "data": "new content",
                "dataset_id": dataset_id,
                "user": SimpleNamespace(id=uuid4()),
                **update_kwargs,
            }
        )

    assert result["status"] == "full_rebuild"
    assert incremental.await_count == (1 if engine_refusal else 0)
    assert cognify.await_args.kwargs["chunk_size"] == 60
    # The rebuild processes this document, not the dataset's other ones.
    assert cognify.await_args.kwargs["data"] == [data_id]


_CUSTOM_SETTINGS = (
    {"graph_model": _CustomGraph},
    {"custom_prompt": "Extract only explicitly stated facts."},
)


@pytest.mark.parametrize("config_kwargs", _CUSTOM_SETTINGS)
async def test_a_custom_model_or_prompt_goes_to_the_engine(config_kwargs):
    """A custom graph model or prompt no longer rules the chunk-level path out:
    the engine compares it with what the document records it was extracted with."""
    data_id, dataset_id = uuid4(), uuid4()
    incremental = AsyncMock(return_value=_engine_summary())

    with _patches(data_id, incremental, _full_result(dataset_id)):
        result = await update_module.update(
            data_id=data_id,
            data="new content",
            dataset_id=dataset_id,
            user=SimpleNamespace(id=uuid4()),
            **config_kwargs,
        )

    assert result["status"] == "incremental"
    assert incremental.await_args.kwargs["graph_model"] is config_kwargs.get(
        "graph_model", KnowledgeGraph
    )
    assert incremental.await_args.kwargs["custom_prompt"] == config_kwargs.get("custom_prompt")


@pytest.mark.parametrize("config_kwargs", _CUSTOM_SETTINGS)
async def test_other_settings_than_the_documents_are_refused_and_rebuilt(config_kwargs):
    data_id, dataset_id = uuid4(), uuid4()
    incremental = AsyncMock(side_effect=_OTHER_SETTINGS)
    cognify = AsyncMock(return_value=_full_result(dataset_id))

    with _patches(data_id, incremental, _full_result(dataset_id), cognify=cognify):
        result = await update_module.update(
            data_id=data_id,
            data="new content",
            dataset_id=dataset_id,
            user=SimpleNamespace(id=uuid4()),
            **config_kwargs,
        )

    assert result["status"] == "full_rebuild"
    assert result["fallback"]["reason"] is RefusalReason.CUSTOM_EXTRACTION_CONFIG
    # The rebuild extracts with the settings the call resolved.
    assert cognify.await_args.kwargs["graph_model"] is config_kwargs.get(
        "graph_model", KnowledgeGraph
    )
    assert cognify.await_args.kwargs["custom_prompt"] == config_kwargs.get("custom_prompt")


async def test_the_datasets_saved_settings_apply_to_both_paths():
    """What the call leaves out is resolved once, from the dataset's saved
    settings, and both the engine and the rebuild get that."""
    data_id, dataset_id = uuid4(), uuid4()
    incremental = AsyncMock(side_effect=_OTHER_SETTINGS)
    cognify = AsyncMock(return_value=_full_result(dataset_id))
    resolve = AsyncMock(return_value=(_CustomGraph, "saved prompt"))

    with (
        _patches(data_id, incremental, _full_result(dataset_id), cognify=cognify),
        patch.object(update_module, "resolve_extraction_settings", resolve),
    ):
        await update_module.update(
            data_id=data_id,
            data="new content",
            dataset_id=dataset_id,
            user=SimpleNamespace(id=uuid4()),
        )

    resolve.assert_awaited_once_with(dataset_id, None, None)
    for call in (incremental, cognify):
        assert call.await_args.kwargs["graph_model"] is _CustomGraph
        assert call.await_args.kwargs["custom_prompt"] == "saved prompt"


async def test_gliner_reads_no_prompt_so_a_saved_one_is_not_compared():
    """cognify() records no prompt for GLiNER. Comparing the saved one here would
    refuse every edit and rebuild the document each time."""
    data_id, dataset_id = uuid4(), uuid4()
    incremental = AsyncMock(return_value=_engine_summary())
    resolve = AsyncMock(return_value=(KnowledgeGraph, "saved prompt"))

    with (
        _patches(data_id, incremental, _full_result(dataset_id), extractor="gliner_demo"),
        patch.object(update_module, "resolve_extraction_settings", resolve),
    ):
        result = await update_module.update(
            data_id=data_id,
            data="new content",
            dataset_id=dataset_id,
            user=SimpleNamespace(id=uuid4()),
        )

    assert result["status"] == "incremental"
    assert incremental.await_args.kwargs["custom_prompt"] is None


async def test_a_model_gliner_cannot_use_is_refused_before_the_document_changes():
    """cognify() refuses a custom model with GLiNER. The rebuild used to drop the
    document's memory first and only then run into that refusal."""
    data_id, dataset_id = uuid4(), uuid4()
    incremental = AsyncMock(return_value=_engine_summary())
    resolve = AsyncMock(return_value=(_CustomGraph, None))

    with (
        _patches(data_id, incremental, _full_result(dataset_id), extractor="gliner_demo"),
        patch.object(update_module, "resolve_extraction_settings", resolve),
    ):
        with pytest.raises(ValueError, match="custom graph_model is only supported"):
            await update_module.update(
                data_id=data_id,
                data="new content",
                dataset_id=dataset_id,
                user=SimpleNamespace(id=uuid4()),
            )
        update_module.forget.assert_not_awaited()

    incremental.assert_not_awaited()


async def test_multi_item_input_is_rejected_not_multiplied():
    """update() is the ONLY place that rejects a multi-item list.

    The incremental engine used to re-check this and raise
    IncrementalUpdateNotPossible — which means "fall back", so a two-item
    update would have been routed into a full flow that had already unwrapped
    it. That copy is gone, which makes this check the only thing standing
    between a caller and a silently multiplied update.
    """
    from cognee.modules.ingestion.exceptions import IngestionError

    data_id, dataset_id = uuid4(), uuid4()
    incremental = AsyncMock()

    with _patches(data_id, incremental, _full_result(dataset_id)), pytest.raises(IngestionError):
        await update_module.update(
            data_id=data_id,
            data=["first document", "second document"],
            dataset_id=dataset_id,
            user=SimpleNamespace(id=uuid4()),
        )

    incremental.assert_not_called()


async def test_single_item_list_is_unwrapped():
    """The permissive shape the HTTP router sends is accepted, not refused."""
    data_id, dataset_id = uuid4(), uuid4()
    incremental = AsyncMock(return_value=_engine_summary())

    with _patches(data_id, incremental, _full_result(dataset_id)):
        await update_module.update(
            data_id=data_id,
            data=["only document"],
            dataset_id=dataset_id,
            user=SimpleNamespace(id=uuid4()),
        )

    assert incremental.await_args.kwargs["data"] == "only document"


async def test_the_full_fallback_keeps_the_original_row_owner():
    """Re-ingestion must not hand the document to whoever updated it.

    The rebuild never deletes the row: it drops the document's memory and
    refreshes the same row with a pinned add(), so a collaborator authorized
    by the dataset ACL keeps editing a document that stays owned by whoever
    ingested it — the incremental branch and the rebuild agree on this.
    """
    data_id, dataset_id, original_owner = uuid4(), uuid4(), uuid4()
    row = SimpleNamespace(id=data_id, legacy_id=None, owner_id=original_owner)
    collaborator = SimpleNamespace(id=uuid4())

    with _patches(data_id, AsyncMock(), _full_result(dataset_id), row=row):
        await update_module.update(
            data_id=data_id,
            data="new content",
            dataset_id=dataset_id,
            user=collaborator,
            chunk_level_diff=False,
        )

    assert row.owner_id == original_owner


async def test_no_configs_take_the_incremental_path():
    data_id, dataset_id = uuid4(), uuid4()
    summary = _engine_summary()
    incremental = AsyncMock(return_value=summary)

    with _patches(data_id, incremental, _full_result(dataset_id)):
        result = await update_module.update(
            data_id=data_id,
            data="new content",
            dataset_id=dataset_id,
            user=SimpleNamespace(id=uuid4()),
        )
    incremental.assert_awaited_once()
    assert result["status"] == "incremental"
    assert result["fallback"] is None
    assert (result["regions"], result["deleted_chunks"], result["added_chunks"]) == (1, 1, 2)
    assert (result["kept_chunks"], result["reindexed_chunks"], result["total_chunks"]) == (5, 0, 7)
    assert result["pipeline_run_id"] == summary["pipeline_run_id"]


async def test_the_extractor_is_resolved_once_and_forwarded_to_both_paths():
    """One extractor decision, made like cognify()'s, drives whichever path runs.

    The chunk-level engine used to hard-wire the LLM step, so a document
    ingested with ``extractor="gliner_demo"`` (or keyless, where ``auto``
    resolves to it) could only be updated with an LLM. The resolved value now
    reaches the engine, and the full rebuild's cognify() gets the same one —
    with the runtime it needs made importable first, on both paths.
    """
    data_id, dataset_id = uuid4(), uuid4()
    incremental = AsyncMock(return_value=_engine_summary())
    cognify_mock = AsyncMock(return_value=_full_result(dataset_id))
    runtime = AsyncMock()

    with _patches(
        data_id,
        incremental,
        _full_result(dataset_id),
        extractor="gliner_demo",
        cognify=cognify_mock,
        runtime=runtime,
    ):
        await update_module.update(
            data_id=data_id,
            data="new content",
            dataset_id=dataset_id,
            user=SimpleNamespace(id=uuid4()),
            extractor="gliner",
        )
        assert incremental.await_args.kwargs["extractor"] == "gliner_demo"
        cognify_mock.assert_not_awaited()
        runtime.assert_awaited_once_with("gliner_demo", ANY)

        incremental.reset_mock()
        await update_module.update(
            data_id=data_id,
            data="new content",
            dataset_id=dataset_id,
            user=SimpleNamespace(id=uuid4()),
            chunk_level_diff=False,
        )
        incremental.assert_not_awaited()
        assert cognify_mock.await_args.kwargs["extractor"] == "gliner_demo"
        assert runtime.await_count == 2


class ClauseChunker(Chunker):
    chunker_id = "clause_chunker_test"


@pytest.fixture
def name_default_chunker(monkeypatch):
    """Call with a registered name to set DEFAULT_CHUNKER; TextChunker until then."""
    monkeypatch.setattr(
        chunker_registry,
        "registered_chunkers",
        {"TextChunker": TextChunker, "ClauseChunker": ClauseChunker},
    )
    monkeypatch.delenv("DEFAULT_CHUNKER", raising=False)
    get_cognify_config.cache_clear()

    def name_default(name):
        monkeypatch.setenv("DEFAULT_CHUNKER", name)
        get_cognify_config.cache_clear()

    yield name_default
    monkeypatch.delenv("DEFAULT_CHUNKER", raising=False)
    get_cognify_config.cache_clear()


@pytest.mark.parametrize("named, expected", [(None, ClauseChunker), (CsvChunker, CsvChunker)])
async def test_one_chunker_is_resolved_and_forwarded_to_both_paths(
    name_default_chunker, named, expected
):
    """The chunker is decided once, like cognify()'s, and drives whichever path runs.

    update() used to default to TextChunker, so a document cut by the deployment's
    default chunker was refused by the chunk-level path and rebuilt on every update.
    The rebuild's cognify() gets the same chunker, so a refused update does not
    leave the document cut by a different one.
    """
    name_default_chunker("ClauseChunker")
    data_id, dataset_id = uuid4(), uuid4()
    incremental = AsyncMock(return_value=_engine_summary())
    cognify_mock = AsyncMock(return_value=_full_result(dataset_id))
    call = {
        "data_id": data_id,
        "data": "new content",
        "dataset_id": dataset_id,
        "user": SimpleNamespace(id=uuid4()),
    }
    if named is not None:
        call["chunker"] = named

    with _patches(data_id, incremental, _full_result(dataset_id), cognify=cognify_mock):
        await update_module.update(**call)
        assert incremental.await_args.kwargs["chunker"] is expected
        cognify_mock.assert_not_awaited()

        await update_module.update(**call, chunk_level_diff=False)
        assert cognify_mock.await_args.kwargs["chunker"] is expected


async def test_update_uses_text_chunker_when_nothing_names_another(name_default_chunker):
    data_id, dataset_id = uuid4(), uuid4()
    incremental = AsyncMock(return_value=_engine_summary())

    with _patches(data_id, incremental, _full_result(dataset_id)):
        await update_module.update(
            data_id=data_id,
            data="new content",
            dataset_id=dataset_id,
            user=SimpleNamespace(id=uuid4()),
        )
    assert incremental.await_args.kwargs["chunker"] is TextChunker
