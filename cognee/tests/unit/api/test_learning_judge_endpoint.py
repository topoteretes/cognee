"""POST /api/v1/improve/learning-judge, its /health capability, its activity row and
the CLI evaluation.

The endpoint runs the real judge over a session built from stored entry models; only
the permission lookup, the session cache, the LLM and the operation record are faked.
"""

import argparse
import importlib
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.cli.commands.sessions_command import SessionsCommand
from cognee.infrastructure.llm.exceptions import LLMPaymentRequiredError
from cognee.modules.data.exceptions import DatasetNotFoundError
from cognee.modules.session_distillation import learning_judge
from cognee.modules.users.methods import get_authenticated_user
from cognee.tests.unit.api.test_get_activity_router_pipeline_runs import (
    _joined,
    _run,
    _stub_engine,
)
from cognee.tests.unit.api.test_get_activity_router_pipeline_runs import (
    router_module as activity_module,
)
from cognee.tests.unit.modules.session_distillation.test_learning_judge import (
    CHAT_TURN,
    FIX_TRACES,
    FIX_TURN,
    FakeLLM,
    Recorder,
    SessionStore,
)

router_module = importlib.import_module("cognee.api.v1.improve.routers.get_improve_router")
URL = "/api/v1/improve/learning-judge"


@pytest.fixture(scope="module")
def test_client():
    app = FastAPI()
    app.include_router(router_module.get_improve_router(), prefix="/api/v1/improve")
    with TestClient(app) as c:
        yield c


@pytest.fixture
def user():
    return SimpleNamespace(
        id=uuid.uuid4(), email="default@example.com", is_active=True, tenant_id=uuid.uuid4()
    )


@pytest.fixture
def client(test_client, user, monkeypatch):
    monkeypatch.setattr(router_module, "send_telemetry", lambda *args, **kwargs: None)
    test_client.app.dependency_overrides[get_authenticated_user] = lambda: user
    yield test_client
    test_client.app.dependency_overrides.pop(get_authenticated_user, None)


@pytest.fixture
def judge(monkeypatch):
    """Everything below the judge: permission, session cache, LLM and record."""
    dataset = SimpleNamespace(id=uuid.UUID("7f0c1c7e-58a3-4e6b-9d55-0c6a3f5b2a10"))
    store = SessionStore()
    store.qa["claude_1234"] = [FIX_TURN, CHAT_TURN]
    store.traces["claude_1234"] = list(FIX_TRACES)
    authorize = AsyncMock(return_value=[dataset])
    llm = FakeLLM()
    recorder = Recorder()
    monkeypatch.setattr(learning_judge, "get_authorized_existing_datasets", authorize)
    monkeypatch.setattr(learning_judge, "get_session_manager", lambda: store)
    monkeypatch.setattr(learning_judge.LLMGateway, "acreate_structured_output", llm)
    monkeypatch.setattr(learning_judge, "record_operation", recorder)
    return SimpleNamespace(
        dataset=dataset, store=store, authorize=authorize, llm=llm, recorder=recorder
    )


def _watermark(judge):
    rows = judge.store.context.get("claude_1234")
    return learning_judge.judge_watermark(judge.dataset.id).value_from_rows(rows)


def test_judges_the_callers_session_with_read_permission(client, user, judge):
    response = client.post(
        URL, json={"dataset_name": "agent_sessions", "session_id": "claude_1234"}
    )

    assert response.status_code == 200
    body = response.json()
    started_at, duration_ms = body.pop("started_at"), body.pop("duration_ms")
    assert started_at.startswith("20") and duration_ms >= 0
    assert body == {
        "session_id": "claude_1234",
        "dataset_id": "7f0c1c7e-58a3-4e6b-9d55-0c6a3f5b2a10",
        "status": "judged",
        "decision": "learn",
        "probability": 0.9,
        "probability_source": "self_reported",
        "threshold": 0.5,
        "worth_learning": True,
        "kinds": ["pitfall"],
        "reason": "Turn 1: pytest failed, fixed.",
        "signals": {
            "turns": 2,
            "tool_calls": 4,
            "tool_calls_failed": 1,
            "failed_calls_then_same_tool_success": 1,
            "failed_calls_then_same_file_success": 0,
            "error_groups": 1,
            "error_groups_fixed": 1,
            "files_edited": ["inventory/store.py"],
            "verify_commands": 2,
            "verify_commands_failed": 1,
            "user_messages_starting_with_negation": 1,
            "request_chars": 54,
            "answer_chars": 105,
        },
        "turns_judged": 2,
        "turns_left_out": 0,
        "tool_calls_left_out": 0,
        "model": "openai/gpt-6-luna",
        "llm_called": True,
        "judged_through": "qa-2",
        "watermark_advanced": True,
        "dry_run": False,
    }
    judge.authorize.assert_awaited_once_with(["agent_sessions"], "read", user, strict=True)
    assert _watermark(judge) == "qa-2"
    assert judge.recorder.operations[0].session_ids == ["claude_1234"]

    again = client.post(URL, json={"dataset_name": "agent_sessions", "session_id": "claude_1234"})
    assert again.json()["status"] == "no_new_turns"
    assert again.json()["decision"] == "skip"
    assert len(judge.llm.calls) == 1


def test_dry_run_and_threshold_are_passed_through(client, judge):
    response = client.post(
        URL,
        json={
            "datasetId": str(judge.dataset.id),
            "sessionId": "claude_1234",
            "dryRun": True,
            "threshold": 0.95,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert (body["decision"], body["threshold"]) == ("skip", 0.95)
    assert (body["dry_run"], body["watermark_advanced"]) == (True, False)
    assert _watermark(judge) is None
    assert judge.recorder.operations == []
    assert judge.authorize.await_args.args[0] == [judge.dataset.id]


def test_another_users_session_has_no_turns_to_judge(client, judge):
    # Sessions are stored per user: the cache is asked for the caller's own.
    response = client.post(URL, json={"dataset_name": "agent_sessions", "session_id": "theirs"})

    assert response.status_code == 200
    assert response.json()["status"] == "no_new_turns"
    assert judge.llm.calls == []


def test_a_dataset_the_caller_cannot_read_is_a_404(client, judge):
    judge.authorize.return_value = []
    dataset_id = uuid.uuid4()

    response = client.post(URL, json={"dataset_id": str(dataset_id), "session_id": "claude_1234"})

    assert response.status_code == 404
    assert response.json() == {"message": f"Dataset ({dataset_id}) not found."}
    assert judge.llm.calls == []

    judge.authorize.side_effect = DatasetNotFoundError(message="Dataset(s) not found: 'nope'.")
    response = client.post(URL, json={"dataset_name": "nope", "session_id": "claude_1234"})
    assert response.status_code == 404
    assert response.json() == {"message": "Dataset(s) not found: 'nope'."}


def test_a_failed_judgement_is_a_500_and_keeps_the_watermark(client, judge):
    judge.llm.result = RuntimeError("provider said: secret detail")

    response = client.post(
        URL, json={"dataset_name": "agent_sessions", "session_id": "claude_1234"}
    )

    assert response.status_code == 500
    assert response.json() == {"error": "The learning-value judgement failed."}
    assert _watermark(judge) is None


def test_a_cognee_error_keeps_its_own_status(client, judge):
    judge.llm.result = LLMPaymentRequiredError("budget exhausted")

    with pytest.raises(LLMPaymentRequiredError):
        client.post(URL, json={"dataset_name": "agent_sessions", "session_id": "claude_1234"})


@pytest.mark.parametrize(
    "payload",
    [
        {"session_id": "s"},
        {"dataset_id": str(uuid.uuid4()), "dataset_name": "both", "session_id": "s"},
        {"dataset_name": "no_session"},
        {"dataset_name": "empty_session", "session_id": ""},
        {"dataset_name": "high", "session_id": "s", "threshold": 1.5},
    ],
)
def test_invalid_requests_are_rejected(client, judge, payload):
    response = client.post(URL, json=payload)

    assert response.status_code == 422
    judge.authorize.assert_not_awaited()


def test_health_advertises_the_learning_judge_capability(monkeypatch):
    from cognee.api.v1.health import HealthStatus

    health_module = importlib.import_module("cognee.api.v1.health.routers.get_health_router")
    monkeypatch.setattr(
        health_module.health_checker,
        "get_health_status",
        AsyncMock(return_value=SimpleNamespace(status=HealthStatus.HEALTHY, version="test")),
    )
    app = FastAPI()
    app.include_router(health_module.get_health_router(), prefix="/health")

    with TestClient(app) as health_client:
        response = health_client.get("/health")

    assert {"coding_memory_v1", "learning_judge_v1"} <= set(response.json()["capabilities"])


def test_activity_returns_the_recorded_judgement_on_its_row_only(monkeypatch):
    user_id = uuid.uuid4()
    judgement = {"session_id": "claude_1234", "decision": "learn", "probability": 0.9}
    rows = [
        _joined(_run(operation_name="learning_judge", run_info={"learning_judge": judgement})),
        _joined(_run(operation_name="learning_judge", run_info=None)),
        _joined(_run(operation_name="improve", run_info={"learning_judge": judgement})),
    ]
    _stub_engine(monkeypatch, rows)
    monkeypatch.setattr(activity_module, "get_visible_user_ids", AsyncMock(return_value=[user_id]))
    monkeypatch.setattr(activity_module, "get_permitted_dataset_ids", AsyncMock(return_value=[]))
    app = FastAPI()
    app.include_router(activity_module.get_activity_router(), prefix="/api/v1/activity")
    app.dependency_overrides[get_authenticated_user] = lambda: SimpleNamespace(id=user_id)

    with TestClient(app) as activity_client:
        body = activity_client.get("/api/v1/activity/pipeline-runs").json()

    assert body[0]["learning_judge"] == judgement
    assert body[1]["learning_judge"] is None
    assert "learning_judge" not in body[2]


def test_cli_evaluates_the_judge_for_the_resolved_user(capsys):
    evaluation = importlib.import_module(
        "cognee.modules.session_distillation.learning_judge_evaluation"
    )
    parser = argparse.ArgumentParser()
    SessionsCommand().configure_parser(parser)
    args = parser.parse_args(
        ["evaluate-judge", "agent_sessions", "--project", "repo:shop", "--turn-by-turn"]
    )
    user = SimpleNamespace(id=uuid.uuid4())
    report = evaluation.LearningJudgeEvaluation(
        dataset_id="d",
        project_node_sets=["repo:shop"],
        threshold=0.5,
        model="small-model",
        sessions_seen=0,
        sessions_evaluated=0,
        sessions_with_lessons=0,
        excluded=evaluation.ExcludedSessions(),
        whole_session=evaluation.judge_metrics([], 0.5, [0.5], 2),
    )
    with (
        patch("cognee.cli.user_resolution.resolve_cli_user", new=AsyncMock(return_value=user)),
        patch.object(
            evaluation, "evaluate_learning_judge", new=AsyncMock(return_value=report)
        ) as run,
    ):
        SessionsCommand().execute(args)

    run.assert_awaited_once_with(
        "agent_sessions", user, project_node_sets_scope=["repo:shop"], turn_by_turn=True
    )
    assert "Learning-value judge evaluation, dataset d" in capsys.readouterr().out
