"""GET /activity/usage, /coverage and /health: the window they pass on, and who may read.

The reports have their own tests against a database
(``modules/operations/test_memory_reports.py``); here they are stood in
for, and the real ``run_visibility`` decides which rows a caller sees.
"""

import importlib
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from sqlalchemy.dialects import sqlite

from cognee.exceptions import CogneeApiError
from cognee.modules.users.exceptions import PermissionDeniedError

router_module = importlib.import_module("cognee.api.v1.activity.routers.get_activity_router")
run_visibility_module = importlib.import_module("cognee.modules.operations.run_visibility")
memory_usage_module = importlib.import_module("cognee.modules.operations.memory_usage")
memory_coverage_module = importlib.import_module("cognee.modules.operations.memory_coverage")
memory_health_module = importlib.import_module("cognee.modules.operations.memory_health")

USER_ID = uuid4()


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(router_module.get_activity_router(), prefix="/activity")
    app.dependency_overrides[router_module.get_authenticated_user] = lambda: SimpleNamespace(
        id=USER_ID
    )

    # Registered by cognee/api/client.py in the real app.
    @app.exception_handler(CogneeApiError)
    async def _cognee_error_handler(_request, exc: CogneeApiError):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    return TestClient(app)


@pytest.fixture
def calls(monkeypatch):
    """Stand in for the three reports and record the arguments each was called with."""
    seen = {}

    async def fake_usage(user_id, since, until, dataset_id=None):
        seen["usage"] = (user_id, since, until, dataset_id)
        return [{"operation": "recall", "calls": 2}]

    async def fake_coverage(user_id, since, until, dataset_id=None):
        seen["coverage"] = (user_id, since, until, dataset_id)
        return {"recalls": 2, "hits": 1, "misses": 1, "hit_rate": 0.5}

    async def fake_health(user_id, since, until, dataset_id=None, stale_after=None):
        seen["health"] = (user_id, since, until, dataset_id, stale_after)
        return {"status": "ok", "sources": [], "datasets": [], "failed_runs": []}

    monkeypatch.setattr(memory_usage_module, "get_memory_usage", fake_usage)
    monkeypatch.setattr(memory_coverage_module, "get_memory_coverage", fake_coverage)
    monkeypatch.setattr(memory_health_module, "get_memory_health", fake_health)
    return seen


def test_usage_defaults_to_the_last_seven_days_for_the_caller(calls):
    before = datetime.now(timezone.utc)

    response = _client().get("/activity/usage")

    assert response.status_code == 200
    user_id, since, until, dataset_id = calls["usage"]
    assert (user_id, dataset_id) == (USER_ID, None)
    assert before <= until <= datetime.now(timezone.utc)
    assert until - since == timedelta(days=7)
    assert response.json() == {
        "since": since.isoformat(),
        "until": until.isoformat(),
        "usage": [{"operation": "recall", "calls": 2}],
    }


def test_coverage_passes_on_the_window_and_dataset_it_was_given(calls):
    dataset_id = uuid4()

    response = _client().get(
        "/activity/coverage",
        params={
            "since": "2026-12-01T00:00:00",
            "until": "2026-12-08T12:00:00+02:00",
            "dataset_id": str(dataset_id),
        },
    )

    assert response.status_code == 200
    _, since, until, seen_dataset = calls["coverage"]
    # A time with no offset is UTC; one with an offset keeps it.
    assert since == datetime(2026, 12, 1, tzinfo=timezone.utc)
    assert until == datetime(2026, 12, 8, 10, tzinfo=timezone.utc)
    assert seen_dataset == dataset_id
    body = response.json()
    assert (body["recalls"], body["hit_rate"]) == (2, 0.5)
    assert body["since"] == "2026-12-01T00:00:00+00:00"


def test_health_defaults_to_the_last_seven_days_and_no_staleness_threshold(calls):
    response = _client().get("/activity/health")

    assert response.status_code == 200
    user_id, since, until, dataset_id, stale_after = calls["health"]
    assert (user_id, dataset_id, stale_after) == (USER_ID, None, None)
    assert until - since == timedelta(days=7)
    assert response.json() == {
        "since": since.isoformat(),
        "until": until.isoformat(),
        "status": "ok",
        "sources": [],
        "datasets": [],
        "failed_runs": [],
    }


def test_health_passes_on_the_window_dataset_and_staleness_threshold(calls):
    dataset_id = uuid4()

    response = _client().get(
        "/activity/health",
        params={
            "since": "2026-12-01T00:00:00",
            "until": "2026-12-08T12:00:00+02:00",
            "dataset_id": str(dataset_id),
            "stale_after_hours": "1.5",
        },
    )

    assert response.status_code == 200
    assert calls["health"] == (
        USER_ID,
        datetime(2026, 12, 1, tzinfo=timezone.utc),
        datetime(2026, 12, 8, 10, tzinfo=timezone.utc),
        dataset_id,
        timedelta(minutes=90),
    )


@pytest.mark.parametrize("hours", ["0", "-1"])
def test_health_refuses_a_staleness_threshold_that_is_not_positive(calls, hours):
    response = _client().get("/activity/health", params={"stale_after_hours": hours})

    assert response.status_code == 422
    assert "health" not in calls


@pytest.mark.parametrize("route", ["usage", "coverage", "health"])
def test_a_dataset_the_caller_cannot_read_is_a_403(monkeypatch, route):
    async def denied(_user_id, _permission, _dataset_ids):
        raise PermissionDeniedError("User does not have read permission on dataset")

    monkeypatch.setattr(run_visibility_module, "get_specific_user_permission_datasets", denied)

    response = _client().get(f"/activity/{route}", params={"dataset_id": str(uuid4())})

    assert response.status_code == 403


def _sql(clause) -> str:
    return str(clause.compile(dialect=sqlite.dialect(), compile_kwargs={"literal_binds": True}))


@pytest.mark.asyncio
async def test_visible_runs_are_the_callers_and_those_of_datasets_shared_with_it(monkeypatch):
    agent_id, shared_dataset = uuid4(), uuid4()

    async def visible_user_ids(user_id):
        return [user_id, agent_id]

    async def permitted_dataset_ids(user_id):
        return [shared_dataset]

    monkeypatch.setattr(run_visibility_module, "get_visible_user_ids", visible_user_ids)
    monkeypatch.setattr(run_visibility_module, "get_permitted_dataset_ids", permitted_dataset_ids)

    clause, readable = await run_visibility_module.visible_runs(USER_ID)

    assert readable == {shared_dataset}
    sql = _sql(clause)
    assert f"pipeline_runs.user_id IN ('{USER_ID.hex}', '{agent_id.hex}')" in sql
    assert f"OR pipeline_runs.dataset_id IN ('{shared_dataset.hex}')" in sql


@pytest.mark.asyncio
async def test_visible_runs_of_one_dataset_are_that_datasets_only(monkeypatch):
    dataset_id = uuid4()

    async def readable_datasets(_user_id, _permission, dataset_ids):
        return [SimpleNamespace(id=dataset_ids[0])]

    monkeypatch.setattr(
        run_visibility_module, "get_specific_user_permission_datasets", readable_datasets
    )

    clause, readable = await run_visibility_module.visible_runs(USER_ID, dataset_id)

    assert readable == {dataset_id}
    assert _sql(clause) == f"pipeline_runs.dataset_id IN ('{dataset_id.hex}')"
