"""``cognify(data=...)`` checks the providers its selected rows need, not the dataset's.

GitHub sync builds each repository this way: a run over code repositories only
must not probe the LLM or the embeddings, whatever else is pending in the dataset.
The argument's own rules (one dataset, no empty selection, no dry run, no remote
instance) are covered in ``test_data_argument.py``.
"""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

cognify_module = importlib.import_module("cognee.api.v1.cognify.cognify")
migrations = importlib.import_module("cognee.modules.migrations.startup")

DATASET = SimpleNamespace(id=uuid4(), name="repos")


def _item(source="code_repo"):
    return SimpleNamespace(
        id=uuid4(), extension="json", system_metadata={"source": source}, pipeline_status={}
    )


REPO_A = _item()
REPO_B = _item()
DOCUMENT = _item(source=None)


async def _cognify(execute_run=None, **cognify_kwargs):
    async def execute(**kwargs):
        if "before_run" in kwargs:
            # run_pipeline hands before_run the rows it read under the dataset lock.
            await kwargs["before_run"](kwargs["data"], DATASET)
        return {DATASET.id: SimpleNamespace(status="done")}

    pipeline = AsyncMock(side_effect=execute_run or execute)
    runtime = AsyncMock()
    environment = AsyncMock()

    with (
        patch.object(cognify_module, "ensure_extractor_runtime", runtime),
        patch.object(migrations, "run_migrations_and_block", AsyncMock()),
        patch.object(cognify_module, "get_pipeline_executor", return_value=pipeline),
        patch(
            "cognee.modules.pipelines.layers.setup_and_check_environment.setup_and_check_environment",
            environment,
        ),
    ):
        result = await cognify_module.cognify(datasets=["repos"], **cognify_kwargs)
    pipeline.environment = environment
    return result, pipeline, runtime


@pytest.mark.asyncio
async def test_selected_data_is_one_cognify_run_over_those_rows():
    _result, pipeline, runtime = await _cognify(data=[REPO_B], extractor="llm")

    pipeline.assert_awaited_once()
    kwargs = pipeline.await_args.kwargs
    assert kwargs["data"] == [REPO_B]
    # Still the cognify pipeline (status, improve's write gate, the rollback),
    # still under the dataset's lock and permission checks in run_pipeline.
    assert kwargs["pipeline_name"] == "cognify_pipeline"
    assert kwargs["datasets"] == ["repos"]
    assert kwargs["rollback_handler"] is cognify_module.cognify_rollback_handler
    runtime.assert_not_awaited()


@pytest.mark.asyncio
async def test_only_a_run_over_selected_data_names_its_rows_to_the_code_repo_route():
    """The route bounds what such a run rebuilds of the dataset's other repositories."""
    from cognee.modules.data.models import Data

    async def run_only(**_kwargs):
        return {}

    row = Data(id=uuid4(), name="repo")
    _result, by_row, _runtime = await _cognify(data=[row], extractor="llm", execute_run=run_only)
    _result, by_id, _runtime = await _cognify(data=[row.id], extractor="llm", execute_run=run_only)
    _result, whole, _runtime = await _cognify(extractor="llm")

    assert by_row.await_args.kwargs["extras"]["scoped_data_ids"] == [str(row.id)]
    assert by_id.await_args.kwargs["extras"]["scoped_data_ids"] == [str(row.id)]
    assert "scoped_data_ids" not in whole.await_args.kwargs["extras"]


@pytest.mark.asyncio
async def test_a_raw_error_of_the_run_is_wrapped_unless_raw_errors_are_asked_for():
    """GitHub sync relies on this: its per-repository catch sees a cognee error."""
    from cognee.modules.pipelines.exceptions import CognifyFailedError

    async def crash(**_kwargs):
        raise RuntimeError("graph write failed")

    with pytest.raises(CognifyFailedError, match="graph write failed"):
        await _cognify(data=[REPO_A], execute_run=crash, extractor="llm")
    with pytest.raises(RuntimeError, match="graph write failed"):
        await _cognify(data=[REPO_A], execute_run=crash, extractor="llm", raise_on_error=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rows, needs_probes",
    [([REPO_A, REPO_B], False), ([REPO_A, DOCUMENT], True)],
    ids=["code_only", "with_a_document"],
)
async def test_a_run_over_selected_data_probes_providers_only_when_its_rows_need_them(
    rows, needs_probes
):
    """GitHub sync builds code repositories only: with the LLM extractor configured it must
    not probe the LLM or the embeddings, as the rows decide under the dataset lock."""
    _result, pipeline, _runtime = await _cognify(data=rows, extractor="llm")

    assert pipeline.await_args.kwargs["skip_connection_test"] is True
    pipeline.environment.assert_awaited_once()
    kwargs = pipeline.environment.await_args.kwargs
    assert kwargs["skip_connection_test"] is (not needs_probes)
    assert kwargs["needs_llm"] is needs_probes


@pytest.mark.asyncio
async def test_a_code_only_run_that_embeds_keeps_its_embedding_probe():
    """index_vectors embeds the code facts, so only the LLM probe is left out."""
    _result, pipeline, _runtime = await _cognify(
        data=[REPO_A], extractor="llm", codegraph_config={"index_vectors": True}
    )

    kwargs = pipeline.environment.await_args.kwargs
    assert kwargs["skip_connection_test"] is False
    assert kwargs["needs_llm"] is False


@pytest.mark.asyncio
async def test_a_run_without_selected_data_keeps_its_probes_before_the_lock():
    _result, pipeline, _runtime = await _cognify(extractor="llm")

    assert "before_run" not in pipeline.await_args.kwargs
    assert pipeline.await_args.kwargs["needs_llm"] is True
    pipeline.environment.assert_not_awaited()
