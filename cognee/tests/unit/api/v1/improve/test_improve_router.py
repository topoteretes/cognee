"""POST /v1/improve: every improve() option is reachable and the reply is the ImproveResult.

The orchestrator is stubbed; these tests pin the HTTP surface (plan A4): the
payload fields the router forwards, the defaults it applies, and the shape it
serializes back — one entry per stage, on ``PipelineRunInfo``'s statuses.
"""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.api.v1.improve.routers.get_improve_router import (
    ImprovePayloadDTO,
    get_improve_router,
)
from cognee.modules.improve import ImproveResult, StageResult
from cognee.modules.pipelines.models import PipelineRunCompleted
from cognee.modules.users.methods import get_authenticated_user

MOCK_USER = SimpleNamespace(id=uuid4(), email="test@example.com", is_active=True, tenant_id=uuid4())
DATASET_ID = uuid4()


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(get_improve_router(), prefix="/improve")

    async def override_user():
        return MOCK_USER

    app.dependency_overrides[get_authenticated_user] = override_user
    return TestClient(app)


@pytest.fixture
def improve_stub(monkeypatch):
    """Replace the orchestrator with a mock returning a canned ImproveResult."""
    improve_pkg = importlib.import_module("cognee.api.v1.improve")
    run_info = PipelineRunCompleted(
        pipeline_run_id=uuid4(), dataset_id=DATASET_ID, dataset_name="docs", status="completed"
    )
    enrichment = StageResult.from_pipeline_run("review_conflicts", {DATASET_ID: run_info})
    result = ImproveResult(
        dataset_id=DATASET_ID,
        dataset_name="docs",
        session_ids=["s1"],
        stages=[
            StageResult.skipped("feedback_weights", "backend_unsupported"),
            StageResult.completed("persist_session_qa", entries=3),
            enrichment,
        ],
    )
    stub = AsyncMock(return_value=result)
    monkeypatch.setattr(improve_pkg, "improve", stub)
    return stub


def test_requires_a_dataset(client, improve_stub):
    resp = client.post("/improve", json={})

    assert resp.status_code == 400
    improve_stub.assert_not_called()


def test_response_is_the_improve_result_with_one_entry_per_stage(client, improve_stub):
    resp = client.post("/improve", json={"datasetName": "docs", "sessionIds": ["s1"]})

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert body["dataset_id"] == str(DATASET_ID)
    assert body["session_ids"] == ["s1"]
    assert [stage["stage"] for stage in body["stages"]] == [
        "feedback_weights",
        "persist_session_qa",
        "review_conflicts",
    ]
    assert body["stages"][0] == {
        "stage": "feedback_weights",
        "status": "skipped",
        "reason": "backend_unsupported",
        "error": None,
        "counts": {},
        "duration_ms": 0,
        "run": None,
        "lessons": None,
    }
    assert body["stages"][1]["counts"] == {"entries": 3}
    # A pipeline-backed stage carries its run info.
    assert body["stages"][2]["run"]["status"] == "completed"
    # Deprecated (SDK-1115) but still on the wire for one release.
    assert body["memify_run"] == {}


def test_forwards_every_option_to_improve(client, improve_stub):
    resp = client.post(
        "/improve",
        json={
            "datasetId": str(DATASET_ID),
            "sessionIds": ["s1", "s2"],
            "buildGlobalContextIndex": True,
            "buildTruthSubspace": True,
            "reviewConflicts": True,
            "feedbackAlpha": 0.25,
            "reviewConflictsConfig": {"concurrent_batches": 4, "evidence_rows_per_batch": 500},
            "distillationMode": "coding",
            "runInBackground": True,
            "checkout": "/work/shop",
        },
    )

    assert resp.status_code == 200
    kwargs = improve_stub.call_args.kwargs
    assert kwargs["checkout"] == "/work/shop"
    assert kwargs["dataset"] == DATASET_ID
    assert kwargs["session_ids"] == ["s1", "s2"]
    assert kwargs["build_global_context_index"] is True
    assert kwargs["build_truth_subspace"] is True
    assert kwargs["review_conflicts"] is True
    assert kwargs["feedback_alpha"] == 0.25
    assert kwargs["review_conflicts_config"] == {
        "concurrent_batches": 4,
        "evidence_rows_per_batch": 500,
    }
    assert kwargs["distillation_mode"] == "coding"
    assert kwargs["run_in_background"] is True
    assert kwargs["user"] is MOCK_USER


def test_defaults_leave_feedback_alpha_to_the_server_config(client, improve_stub):
    """No feedback_alpha in the body means the kwarg is not passed, so
    IMPROVE_FEEDBACK_ALPHA applies."""
    resp = client.post("/improve", json={"datasetName": "docs"})

    assert resp.status_code == 200
    kwargs = improve_stub.call_args.kwargs
    assert "feedback_alpha" not in kwargs
    # No key given: every one is left to the server's IMPROVE_REVIEW_* settings.
    assert kwargs["review_conflicts_config"] == {}
    assert "distillation_mode" not in kwargs
    assert not {"data", "node_name", "extraction_tasks", "enrichment_tasks"} & set(kwargs)
    # None, not False: the server's IMPROVE_GLOBAL_CONTEXT_INDEX decides.
    assert kwargs["build_global_context_index"] is None
    assert kwargs["build_truth_subspace"] is False
    assert kwargs["review_conflicts"] is None
    assert kwargs["run_in_background"] is False
    assert kwargs["session_ids"] is None


@pytest.mark.parametrize(
    ("field", "kwarg"),
    [
        ("extractionTasks", "extraction_tasks"),
        ("extraction_tasks", "extraction_tasks"),
        ("enrichmentTasks", "enrichment_tasks"),
        ("enrichment_tasks", "enrichment_tasks"),
        ("nodeName", "node_name"),
        ("data", "data"),
    ],
)
def test_deprecated_fields_are_forwarded_to_improve(client, improve_stub, field, kwarg):
    """Deprecated for one release (SDK-1115): improve() runs custom tasks and warns."""
    value = "seed" if kwarg == "data" else ["extract_subgraph_chunks"]
    resp = client.post("/improve", json={"datasetName": "docs", field: value})

    assert resp.status_code == 200
    assert improve_stub.call_args.kwargs[kwarg] == value


def test_null_deprecated_fields_are_not_forwarded(client, improve_stub):
    """null means "not given" for every deprecated field, as in the SDK."""
    resp = client.post(
        "/improve",
        json={
            "datasetName": "docs",
            "extractionTasks": None,
            "enrichmentTasks": None,
            "nodeName": None,
            "data": None,
        },
    )

    assert resp.status_code == 200
    assert not {"data", "node_name", "extraction_tasks", "enrichment_tasks"} & set(
        improve_stub.call_args.kwargs
    )


def test_openapi_advertises_both_distillation_modes(client):
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    field = schemas["ImprovePayloadDTO"]["properties"]["distillationMode"]
    assert field["anyOf"][0]["enum"] == ["default", "coding"]


def test_distillation_mode_validates_snake_case_input(client, improve_stub):
    payload = {"dataset_name": "docs", "distillation_mode": "codign"}
    assert client.post("/improve", json=payload).status_code == 422
    improve_stub.assert_not_called()

    payload["distillation_mode"] = "default"
    assert client.post("/improve", json=payload).status_code == 200
    assert improve_stub.call_args.kwargs["distillation_mode"] == "default"


@pytest.mark.parametrize("alpha", [0, -0.1, 1.5])
def test_rejects_feedback_alpha_outside_unit_interval(client, improve_stub, alpha):
    resp = client.post("/improve", json={"datasetName": "docs", "feedbackAlpha": alpha})

    assert resp.status_code == 422
    improve_stub.assert_not_called()


@pytest.mark.parametrize(
    "config",
    [
        0,
        "",
        [],
        {"concurrent_batches": 0},
        {"evidence_rows_per_batch": -2},
        {"concurrent_batches": "4"},
        {"batches": 4},  # a misspelled key is refused, not ignored
        {"concurrentBatches": 4},  # the keys inside the object are snake_case only
    ],
)
def test_rejects_a_review_conflicts_config_it_cannot_apply(client, improve_stub, config):
    resp = client.post("/improve", json={"datasetName": "docs", "reviewConflictsConfig": config})

    assert resp.status_code == 422
    improve_stub.assert_not_called()


def test_review_conflicts_config_takes_one_key_and_is_in_the_schema(client, improve_stub):
    resp = client.post(
        "/improve",
        json={"datasetName": "docs", "review_conflicts_config": {"evidence_rows_per_batch": 250}},
    )

    assert resp.status_code == 200
    assert improve_stub.call_args.kwargs["review_conflicts_config"] == {
        "evidence_rows_per_batch": 250
    }
    field = ImprovePayloadDTO.model_json_schema()["properties"]["reviewConflictsConfig"]
    assert "snake_case" in field["description"]
    schema = ImprovePayloadDTO.model_json_schema()["$defs"]["ReviewConflictsConfig"]
    assert sorted(schema["properties"]) == ["concurrent_batches", "evidence_rows_per_batch"]
    assert schema["additionalProperties"] is False


def test_non_fatal_stage_error_is_reported_in_the_body(client, monkeypatch):
    """A stage that errored (fail-open) is visible per stage with a 200; only a
    raised (fatal) error becomes a 4xx."""
    improve_pkg = importlib.import_module("cognee.api.v1.improve")
    result = ImproveResult(
        dataset_id=DATASET_ID,
        dataset_name="docs",
        stages=[
            StageResult.errored("persist_agent_traces", RuntimeError("boom")),
            StageResult.completed("global_context_index"),
        ],
    )
    monkeypatch.setattr(improve_pkg, "improve", AsyncMock(return_value=result))

    resp = client.post("/improve", json={"datasetName": "docs"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "errored"
    assert body["stages"][0]["status"] == "errored"
    assert "boom" in body["stages"][0]["error"]


def test_background_run_reports_running_with_no_stages(client, monkeypatch):
    improve_pkg = importlib.import_module("cognee.api.v1.improve")
    result = ImproveResult(dataset_id=DATASET_ID, dataset_name="docs", background=True)
    result.finished = False
    monkeypatch.setattr(improve_pkg, "improve", AsyncMock(return_value=result))

    resp = client.post("/improve", json={"datasetName": "docs", "runInBackground": True})

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "running"
    assert body["background"] is True
    assert body["stages"] == []


def test_an_all_skipped_run_is_reported_as_skipped(client, monkeypatch):
    improve_pkg = importlib.import_module("cognee.api.v1.improve")
    result = ImproveResult(
        dataset_name="docs",
        stages=[
            StageResult.skipped("feedback_weights", "no_session_ids"),
            StageResult.skipped("global_context_index", "no_session_ids"),
        ],
    )
    monkeypatch.setattr(improve_pkg, "improve", AsyncMock(return_value=result))

    resp = client.post("/improve", json={"datasetName": "docs"})

    body = resp.json()
    assert resp.status_code == 200
    assert body["status"] == "skipped"
    assert {stage["reason"] for stage in body["stages"]} == {"no_session_ids"}


def test_unexpected_error_is_a_generic_409(client, monkeypatch):
    improve_pkg = importlib.import_module("cognee.api.v1.improve")
    monkeypatch.setattr(improve_pkg, "improve", AsyncMock(side_effect=RuntimeError("secret")))

    resp = client.post("/improve", json={"datasetName": "docs"})

    assert resp.status_code == 409
    assert "secret" not in resp.text


def test_docstring_no_longer_promises_a_graph_to_session_sync():
    router = get_improve_router()
    route = next(r for r in router.routes if getattr(r, "path", None) == "")
    doc = (route.endpoint.__doc__ or "").lower()
    assert "sync" not in doc
    assert "build_truth_subspace" in doc
    assert "feedback_alpha" in doc


def test_fatal_stage_failure_returns_409_with_the_partial_result(client, monkeypatch):
    """The documented 409: _abort_run raises a CogneeSystemError carrying the
    partial ImproveResult, which used to reach clients as a bare 500 with no
    body — the router must serialize what ran before the abort."""
    import importlib

    from cognee.exceptions import CogneeSystemError

    improve_pkg = importlib.import_module("cognee.api.v1.improve")
    partial = ImproveResult(
        dataset_id=DATASET_ID,
        dataset_name="docs",
        session_ids=["s1"],
        stages=[
            StageResult.completed("feedback_weights"),
            StageResult.errored("persist_session_qa", RuntimeError("persist failed")),
            StageResult.skipped("persist_agent_traces", "aborted_by_fatal_stage"),
        ],
    )
    error = CogneeSystemError(message="improve aborted: persist_session_qa failed")
    error.improve_result = partial
    monkeypatch.setattr(improve_pkg, "improve", AsyncMock(side_effect=error))

    resp = client.post("/improve", json={"datasetName": "docs", "sessionIds": ["s1"]})

    assert resp.status_code == 409
    body = resp.json()
    assert "persist_session_qa" in body["error"]
    stages = body["improve_result"]["stages"]
    assert [stage["status"] for stage in stages] == ["completed", "errored", "skipped"]


def test_fatal_stage_stopped_on_the_budget_returns_402_with_the_partial_result(client, monkeypatch):
    """An abort on an exhausted LLM budget keeps the error's own 402 instead of
    being flattened to the 409 every other abort gets, with the same body."""
    from cognee.infrastructure.llm.exceptions import LLMPaymentRequiredError

    improve_pkg = importlib.import_module("cognee.api.v1.improve")
    partial = ImproveResult(
        dataset_id=DATASET_ID,
        dataset_name="docs",
        session_ids=["s1"],
        stages=[
            StageResult.completed("feedback_weights"),
            StageResult.errored("persist_session_qa", "LLM budget exhausted"),
            StageResult.skipped("persist_agent_traces", "budget_exhausted"),
        ],
    )
    error = LLMPaymentRequiredError("LLM budget exhausted: persist_session_qa stopped")
    error.improve_result = partial
    monkeypatch.setattr(improve_pkg, "improve", AsyncMock(side_effect=error))

    resp = client.post("/improve", json={"datasetName": "docs", "sessionIds": ["s1"]})

    assert resp.status_code == 402
    body = resp.json()
    assert "persist_session_qa" in body["error"]
    stages = body["improve_result"]["stages"]
    assert [stage["status"] for stage in stages] == ["completed", "errored", "skipped"]
    assert stages[2]["reason"] == "budget_exhausted"


def test_index_config_reaches_improve_and_a_bad_one_is_a_422(client, improve_stub):
    resp = client.post(
        "/improve",
        json={"datasetName": "docs", "globalContextIndexConfig": {"documents_per_page": 200}},
    )

    assert resp.status_code == 200
    kwargs = improve_stub.call_args.kwargs
    assert kwargs["global_context_index_config"] == {"documents_per_page": 200}

    improve_stub.reset_mock()
    assert client.post("/improve", json={"datasetName": "docs"}).status_code == 200
    # No key given: every one is left to the server's IMPROVE_INDEX_* settings.
    assert improve_stub.call_args.kwargs["global_context_index_config"] == {}

    improve_stub.reset_mock()
    resp = client.post(
        "/improve",
        json={"datasetName": "docs", "globalContextIndexConfig": {"documents_per_page": 0}},
    )
    assert resp.status_code == 422
    improve_stub.assert_not_called()
