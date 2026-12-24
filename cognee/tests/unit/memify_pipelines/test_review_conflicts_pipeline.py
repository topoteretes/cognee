import importlib
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from cognee.exceptions import CogneeValidationError
from cognee.modules.improve import ImproveConfig
from cognee.modules.pipelines.models.PipelineRunInfo import PipelineRunCompleted

module = importlib.import_module("cognee.memify_pipelines.review_conflicts_pipeline")


@pytest.mark.asyncio
async def test_wrapper_passes_work_to_memify_and_reports_failed_entities(monkeypatch):
    dataset_id = uuid4()
    user = SimpleNamespace(id=uuid4())
    since = datetime.now(timezone.utc)
    result = PipelineRunCompleted(
        pipeline_run_id=uuid4(), dataset_id=dataset_id, dataset_name="test"
    )
    authorized = AsyncMock(return_value=[SimpleNamespace(id=dataset_id)])
    monkeypatch.setattr(module, "get_authorized_existing_datasets", authorized)

    async def memify(**kwargs):
        assert kwargs["data"] == [{}]
        assert kwargs["dataset"] == dataset_id
        assert kwargs["user"] is user
        assert not kwargs.get("run_in_background", False)
        plan = kwargs["extraction_tasks"][0]
        # The run is planned first and reviewed batch by batch: no task reads every entity.
        assert plan.executable is module.plan_review
        assert plan.default_params["kwargs"] == {
            "entity_ids": [],
            "since": since,
            "evidence_rows_per_batch": 250,
        }
        assert plan.needs_llm is False
        review, write = kwargs["enrichment_tasks"]
        assert review.executable is module.review_batches
        assert write.executable is module.write_conflicts
        assert write.task_config["batch_size"] == 1
        assert write.needs_llm is False
        assert write.default_params["kwargs"] == {}  # the writer keeps nothing across items
        assert review.default_params["kwargs"]["concurrent_batches"] == 3
        review.default_params["kwargs"]["failed_entity_ids"].extend(["b", "a", "b"])
        review.default_params["kwargs"]["skipped_entity_ids"].extend(["d", "c", "d"])
        return {dataset_id: result}

    monkeypatch.setattr(module, "run_memify_tasks", memify)
    returned = await module.review_conflicts_pipeline(
        "test",
        user,
        entity_ids=[],
        since=since,
        config={"evidence_rows_per_batch": 250, "concurrent_batches": 3},
    )
    assert returned.run_result[dataset_id] is result
    assert returned.failed_entity_ids == ["a", "b"]
    assert returned.skipped_entity_ids == ["c", "d"]
    authorized.assert_awaited_once_with(user=user, datasets=["test"], permission_type="write")


@pytest.mark.asyncio
async def test_wrapper_checks_write_access_before_running(monkeypatch):
    monkeypatch.setattr(module, "get_authorized_existing_datasets", AsyncMock(return_value=[]))
    memify = AsyncMock()
    monkeypatch.setattr(module, "run_memify_tasks", memify)
    with pytest.raises(CogneeValidationError, match="No write access"):
        await module.review_conflicts_pipeline("missing", SimpleNamespace(id=uuid4()))
    memify.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_key_the_call_leaves_out_takes_its_setting(monkeypatch):
    dataset_id = uuid4()
    monkeypatch.setattr(
        module,
        "get_authorized_existing_datasets",
        AsyncMock(return_value=[SimpleNamespace(id=dataset_id)]),
    )
    settings = ImproveConfig(
        _env_file=None, review_evidence_rows_per_batch=400, review_concurrent_batches=5
    )
    monkeypatch.setattr(module, "get_improve_config", lambda: settings)
    completed = PipelineRunCompleted(
        pipeline_run_id=uuid4(), dataset_id=dataset_id, dataset_name="test", status="completed"
    )
    memify = AsyncMock(return_value={dataset_id: completed})
    monkeypatch.setattr(module, "run_memify_tasks", memify)

    def sizes():
        kwargs = memify.await_args.kwargs
        return (
            kwargs["extraction_tasks"][0].default_params["kwargs"]["evidence_rows_per_batch"],
            kwargs["enrichment_tasks"][0].default_params["kwargs"]["concurrent_batches"],
        )

    user = SimpleNamespace(id=uuid4())
    await module.review_conflicts_pipeline("test", user)
    assert sizes() == (400, 5)
    await module.review_conflicts_pipeline("test", user, config={"concurrent_batches": 2})
    assert sizes() == (400, 2)

    # The stage has already validated overrides and filled defaults. The pipeline
    # must use that snapshot even if the global settings have since changed.
    options = settings.review_batch_options({"evidence_rows_per_batch": 5000})
    monkeypatch.setattr(module, "get_improve_config", lambda: pytest.fail("read defaults again"))
    monkeypatch.setattr(
        module, "validate_review_conflicts_config", lambda _: pytest.fail("revalidated")
    )
    await module.review_conflicts_pipeline("test", user, config=options)
    assert sizes() == (5000, 5)


@pytest.mark.asyncio
async def test_an_invalid_config_is_refused_before_the_dataset_is_read(monkeypatch):
    authorized = AsyncMock()
    monkeypatch.setattr(module, "get_authorized_existing_datasets", authorized)
    for refused in (
        0,
        [],
        "",
        {"concurrent_batches": 0},
        {"batches": 2},
        {"evidence_rows_per_batch": "9"},
    ):
        with pytest.raises(ValueError):
            await module.review_conflicts_pipeline("test", SimpleNamespace(), config=refused)
    authorized.assert_not_awaited()


def test_explicit_batch_options_require_positive_integers():
    for refused in (0, -1, True, "1"):
        with pytest.raises(ValueError):
            module.ReviewBatchOptions(evidence_rows_per_batch=5000, concurrent_batches=refused)
