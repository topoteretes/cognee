import importlib
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from cognee.exceptions import CogneeValidationError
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
        assert plan.default_params["kwargs"] == {"entity_ids": [], "since": since}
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
        "test", user, entity_ids=[], since=since, concurrent_batches=3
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
        await module.review_conflicts_pipeline(
            "missing", SimpleNamespace(id=uuid4()), concurrent_batches=1
        )
    memify.assert_not_awaited()
