"""Wiring of the per-session delete on its HTTP and CLI surfaces.

The delete itself runs over real stores in
cognee/tests/integration/infrastructure/session/test_session_delete.py; here
the HTTP route and the CLI subcommand are checked to call it for the caller's
own user, and to map "nothing to delete" to 404 / a non-zero exit.
"""

import argparse
import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.api.v1.sessions.routers import get_sessions_router as router_module
from cognee.cli.commands.sessions_command import SessionsCommand
from cognee.cli.exceptions import CliCommandException

delete_module = importlib.import_module("cognee.modules.session_lifecycle.delete_session")


def _client(user_id) -> TestClient:
    app = FastAPI()
    app.include_router(router_module.get_sessions_router(), prefix="/api/v1/sessions")
    app.dependency_overrides[router_module.get_authenticated_user] = lambda: SimpleNamespace(
        id=user_id, tenant_id=None
    )
    return TestClient(app)


def test_http_delete_removes_the_callers_session():
    user_id = uuid4()
    with patch.object(delete_module, "delete_session", new=AsyncMock(return_value=True)) as delete:
        response = _client(user_id).delete("/api/v1/sessions/claude-code-1")

    assert response.status_code == 200
    assert response.json() == {"session_id": "claude-code-1", "deleted": True}
    delete.assert_awaited_once_with(user_id, "claude-code-1")


def test_http_delete_of_an_unknown_session_is_404():
    with patch.object(delete_module, "delete_session", new=AsyncMock(return_value=False)):
        response = _client(uuid4()).delete("/api/v1/sessions/nope")

    assert response.status_code == 404


def _cli_args(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    SessionsCommand().configure_parser(parser)
    return parser.parse_args(list(argv))


def _cli_user():
    user = MagicMock()
    user.id = uuid4()
    return user


@pytest.mark.parametrize("deleted", [True, False])
def test_cli_delete_calls_the_sdk_for_the_resolved_user(deleted):
    user = _cli_user()
    with (
        patch("cognee.cli.user_resolution.resolve_cli_user", new=AsyncMock(return_value=user)),
        patch("cognee.api.v1.session.delete_session", new=AsyncMock(return_value=deleted)) as sdk,
    ):
        args = _cli_args("delete", "s1", "--force")
        if deleted:
            SessionsCommand().execute(args)
        else:
            with pytest.raises(CliCommandException):
                SessionsCommand().execute(args)

    sdk.assert_awaited_once_with(session_id="s1", user=user)


def test_cli_delete_asks_first_and_stops_on_no():
    with (
        patch("cognee.cli.commands.sessions_command.fmt.confirm", return_value=False) as confirm,
        patch("cognee.api.v1.session.delete_session", new=AsyncMock()) as sdk,
    ):
        SessionsCommand().execute(_cli_args("delete", "s1"))

    confirm.assert_called_once()
    sdk.assert_not_awaited()


def _client_with_error_handler(user_id) -> TestClient:
    from fastapi.responses import JSONResponse

    from cognee.exceptions import CogneeApiError

    client = _client(user_id)

    # Registered by the real app in cognee/api/client.py.
    @client.app.exception_handler(CogneeApiError)
    async def handler(_, exc: CogneeApiError):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    return client


def test_http_delete_trims_the_session_id():
    """CLO-1780: the route reads a session id like the SDK's delete_session."""
    user_id = uuid4()
    with patch.object(delete_module, "delete_session", new=AsyncMock(return_value=True)) as delete:
        response = _client(user_id).delete("/api/v1/sessions/%20s1%20")

    assert response.status_code == 200
    delete.assert_awaited_once_with(user_id, "s1")


def test_http_delete_refuses_a_blank_session_id():
    with patch.object(delete_module, "delete_session", new=AsyncMock(return_value=True)) as delete:
        response = _client_with_error_handler(uuid4()).delete("/api/v1/sessions/%20%20")

    assert response.status_code == 422
    delete.assert_not_awaited()


def test_http_get_reads_the_trimmed_session_id():
    seen = {}

    async def no_row(**kwargs):
        seen.update(kwargs)

    with (
        patch.object(router_module, "get_permitted_dataset_ids", new=AsyncMock(return_value=[])),
        patch.object(router_module, "get_visible_user_ids", new=AsyncMock(return_value=[])),
        patch.object(router_module, "get_session_row", new=no_row),
    ):
        response = _client(uuid4()).get("/api/v1/sessions/%20s1%20")

    assert response.status_code == 404
    assert seen["session_id"] == "s1"
