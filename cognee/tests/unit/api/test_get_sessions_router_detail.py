"""GET /api/v1/sessions/{session_id}: who owns the session, and the record-only form.

Writes and deletes reach only sessions stored under the caller, while this route
also shows the caller's agents' sessions and those of readable datasets, so it
says which kind a session is. ``include_entries=false`` answers from the session
row alone, for a caller that only needs the owner and the dataset.
"""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.api.v1.sessions.routers import get_sessions_router as router_module

manager_module = importlib.import_module("cognee.infrastructure.session.get_session_manager")


def _client(user_id) -> TestClient:
    app = FastAPI()
    app.include_router(router_module.get_sessions_router(), prefix="/api/v1/sessions")
    app.dependency_overrides[router_module.get_authenticated_user] = lambda: SimpleNamespace(
        id=user_id, tenant_id=None
    )
    return TestClient(app)


def _row(owner_id, dataset_id):
    return SimpleNamespace(
        user_id=owner_id,
        to_dict=lambda: {
            "session_id": "s1",
            "user_id": str(owner_id),
            "dataset_id": str(dataset_id),
        },
    )


def _session_manager():
    manager = MagicMock()
    manager.is_available = True
    manager.get_session = AsyncMock(
        return_value=[SimpleNamespace(question="Which database?", answer="Postgres.")]
    )
    manager.get_agent_trace_session = AsyncMock(return_value=[])
    return manager


def _get(user_id, row, manager, query=""):
    with (
        patch.object(router_module, "get_permitted_dataset_ids", new=AsyncMock(return_value=[])),
        patch.object(router_module, "get_visible_user_ids", new=AsyncMock(return_value=[user_id])),
        patch.object(router_module, "get_session_row", new=AsyncMock(return_value=row)),
        patch.object(manager_module, "get_session_manager", return_value=manager),
    ):
        return _client(user_id).get(f"/api/v1/sessions/s1{query}")


def test_the_record_only_form_does_not_read_the_session_cache():
    user_id, dataset_id = uuid4(), uuid4()
    manager = _session_manager()

    response = _get(user_id, _row(user_id, dataset_id), manager, "?include_entries=false")

    assert response.status_code == 200
    assert response.json() == {
        "session_id": "s1",
        "user_id": str(user_id),
        "dataset_id": str(dataset_id),
        "owned_by_caller": True,
    }
    manager.get_session.assert_not_awaited()
    manager.get_agent_trace_session.assert_not_awaited()


def test_the_default_form_reads_the_entries_and_says_who_owns_the_session():
    user_id, agent_id = uuid4(), uuid4()
    manager = _session_manager()

    response = _get(user_id, _row(agent_id, uuid4()), manager)

    body = response.json()
    assert body["owned_by_caller"] is False  # an agent's session: readable, not writable
    assert body["label"] == "Which database?"
    assert body["msg_count"] == 1 and len(body["qas"]) == 1
    manager.get_session.assert_awaited_once()


def test_an_unknown_session_is_404_in_the_record_only_form_too():
    response = _get(uuid4(), None, _session_manager(), "?include_entries=false")
    assert response.status_code == 404
