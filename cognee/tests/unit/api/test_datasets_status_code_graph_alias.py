"""``code_graph_pipeline`` is a deprecated alias of ``cognify_pipeline`` for status (SDK-793).

Code repositories are built under ``cognify_pipeline``. A poller that still asks
for ``code_graph_pipeline`` gets that pipeline's state under the name it asked for,
with one deprecation warning per process. A dataset built before the change and
not cognified since answers with the run recorded under the old name.
"""

import importlib
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

datasets_module = importlib.import_module("cognee.api.v1.datasets.datasets")
router_module = importlib.import_module("cognee.api.v1.datasets.routers.get_datasets_router")

DATASET_ID = uuid4()
LEGACY_DATASET_ID = uuid4()


@pytest.fixture
def runs(monkeypatch):
    """The latest-run lookups behind get_status and get_progress, by pipeline name.

    DATASET_ID has a run under every name but the old one. LEGACY_DATASET_ID was
    built before SDK-793: its only run is recorded under ``code_graph_pipeline``.
    """
    monkeypatch.setattr(datasets_module, "_legacy_alias_warned", False)

    def latest(dataset_ids, pipeline_name):
        dataset_id, run = (
            (LEGACY_DATASET_ID, "code_graph_pipeline:legacy_run")
            if pipeline_name == "code_graph_pipeline"
            else (DATASET_ID, f"{pipeline_name}:run")
        )
        return {str(dataset_id): run} if dataset_id in dataset_ids else {}

    status = AsyncMock(side_effect=latest)
    progress = AsyncMock(
        side_effect=lambda dataset_ids, pipeline_name: {
            dataset_id: {"status": run, "progress": None}
            for dataset_id, run in latest(dataset_ids, pipeline_name).items()
        }
    )
    monkeypatch.setattr(datasets_module, "get_pipeline_status", status)
    monkeypatch.setattr(datasets_module, "get_pipeline_progress", progress)
    return SimpleNamespace(status=status, progress=progress)


@pytest.mark.asyncio
async def test_the_alias_reports_the_cognify_run(runs):
    result = await datasets_module.datasets.get_status([DATASET_ID], ["code_graph_pipeline"])

    assert result[str(DATASET_ID)] == "cognify_pipeline:run"


@pytest.mark.asyncio
async def test_a_dataset_built_before_the_change_reports_its_legacy_run(runs):
    """After an upgrade the old name must not read as a build that never ran."""
    ids = [DATASET_ID, LEGACY_DATASET_ID]

    status = await datasets_module.datasets.get_status(ids, ["code_graph_pipeline"])
    progress = await datasets_module.datasets.get_progress(ids, ["code_graph_pipeline"])

    assert status == {
        str(DATASET_ID): "cognify_pipeline:run",
        str(LEGACY_DATASET_ID): "code_graph_pipeline:legacy_run",
    }
    assert progress[str(LEGACY_DATASET_ID)] == {
        "status": "code_graph_pipeline:legacy_run",
        "progress": None,
    }
    # The canonical name reads its own runs only.
    assert await datasets_module.datasets.get_status(ids, ["cognify_pipeline"]) == {
        str(DATASET_ID): "cognify_pipeline:run"
    }


@pytest.mark.asyncio
async def test_both_spellings_in_one_request_report_one_read(runs):
    """Two reads of cognify_pipeline could straddle a run that ends in between."""
    states = iter(["STARTED", "COMPLETED"])
    runs.status.side_effect = lambda dataset_ids, pipeline_name: (
        {} if pipeline_name == "code_graph_pipeline" else {str(DATASET_ID): next(states)}
    )

    result = await datasets_module.datasets.get_status(
        [DATASET_ID], ["cognify_pipeline", "code_graph_pipeline"]
    )

    assert result == {
        str(DATASET_ID): {"cognify_pipeline": "STARTED", "code_graph_pipeline": "STARTED"}
    }


@pytest.mark.asyncio
async def test_several_pipelines_keep_the_names_that_were_asked_for(runs):
    result = await datasets_module.datasets.get_progress(
        [DATASET_ID], ["add_pipeline", "code_graph_pipeline"]
    )

    assert result == {
        str(DATASET_ID): {
            "add_pipeline": {"status": "add_pipeline:run", "progress": None},
            "code_graph_pipeline": {"status": "cognify_pipeline:run", "progress": None},
        }
    }


@pytest.mark.asyncio
async def test_other_names_are_read_as_given(runs):
    await datasets_module.datasets.get_status([DATASET_ID], ["my_pipeline"])
    await datasets_module.datasets.get_status([DATASET_ID])

    assert [call.kwargs["pipeline_name"] for call in runs.status.await_args_list] == [
        "my_pipeline",
        "cognify_pipeline",
    ]
    runs.status.reset_mock()

    # The old name is read only for the alias.
    await datasets_module.datasets.get_status([DATASET_ID], ["add_pipeline", "cognify_pipeline"])
    assert "code_graph_pipeline" not in [
        call.kwargs["pipeline_name"] for call in runs.status.await_args_list
    ]


@pytest.mark.asyncio
async def test_the_deprecation_is_logged_once_per_process(runs, caplog):
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            await datasets_module.datasets.get_status([DATASET_ID], ["code_graph_pipeline"])
        await datasets_module.datasets.get_status([DATASET_ID], ["cognify_pipeline"])

    warnings = [r for r in caplog.records if "code_graph_pipeline" in r.getMessage()]
    assert len(warnings) == 1
    assert "deprecated" in warnings[0].getMessage()


def test_the_processing_status_route_counts_the_cognify_stamps(monkeypatch):
    """Per-item completion is stamped under cognify_pipeline, so the alias reads those."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from cognee.modules.users.methods import get_authenticated_user

    monkeypatch.setattr(datasets_module, "_legacy_alias_warned", False)
    monkeypatch.setattr(router_module, "send_telemetry", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        router_module,
        "get_authorized_existing_datasets",
        AsyncMock(return_value=[SimpleNamespace(id=DATASET_ID)]),
    )
    processing = AsyncMock(return_value={"total": 1, "completed": 1, "pending": 0, "items": []})
    monkeypatch.setattr("cognee.modules.data.methods.get_dataset_processing_status", processing)

    app = FastAPI()
    app.include_router(router_module.get_datasets_router(), prefix="/api/v1/datasets")
    app.dependency_overrides[get_authenticated_user] = lambda: SimpleNamespace(
        id=str(uuid4()), is_active=True, tenant_id=None
    )
    with TestClient(app) as client:
        response = client.get(
            f"/api/v1/datasets/{DATASET_ID}/processing-status",
            params={"pipeline": "code_graph_pipeline"},
        )

    assert response.status_code == 200, response.text
    assert response.json()["pending"] == 0
    assert processing.await_args.kwargs["pipeline_name"] == "cognify_pipeline"
    # A repository built before SDK-793 is stamped under the old name only.
    assert processing.await_args.kwargs["legacy_pipeline_name"] == "code_graph_pipeline"
