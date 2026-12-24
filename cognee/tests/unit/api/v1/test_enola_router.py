from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.api.v1.enola.routers import get_enola_router
from cognee.modules.users.methods import get_authenticated_user
from cognee.tasks.code_graph import enola_serve

MOCK_USER = SimpleNamespace(id=uuid4(), email="test@example.com", is_active=True, tenant_id=uuid4())


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(get_enola_router(), prefix="/enola")

    async def override_user():
        return MOCK_USER

    app.dependency_overrides[get_authenticated_user] = override_user
    return TestClient(app)


def test_call_returns_the_text_of_enola(client, monkeypatch):
    async def call_tool(checkout, tool, arguments, files):
        assert (checkout, tool, arguments) == ("/repo", "show_symbol", {"name": "main"})
        assert files is None
        return {"is_error": False, "text": "def main(): ...", "indexed_at": 1765000000.5}

    monkeypatch.setattr(enola_serve, "call_tool", call_tool)

    response = client.post(
        "/enola/call",
        json={"checkout": "/repo", "tool": "show_symbol", "arguments": {"name": "main"}},
    )

    assert response.status_code == 200
    assert response.json() == {
        "available": True,
        "is_error": False,
        "text": "def main(): ...",
        "indexed_at": 1765000000.5,
    }


@pytest.mark.parametrize("hashes", [{"a.py": "ab12", "new.py": None}, None])
def test_call_with_files_returns_the_hashes_the_answer_was_computed_from(
    client, monkeypatch, hashes
):
    answer = {"is_error": False, "text": "...", "indexed_at": 1765000000.5, "hashes": hashes}
    call_tool = AsyncMock(return_value=answer)
    monkeypatch.setattr(enola_serve, "call_tool", call_tool)

    response = client.post(
        "/enola/call",
        json={"checkout": "/repo", "tool": "locate", "files": ["a.py", "new.py"]},
    )

    assert response.status_code == 200
    assert response.json() == {"available": True, **answer}
    call_tool.assert_awaited_once_with("/repo", "locate", {}, ["a.py", "new.py"])


def test_call_refuses_a_file_in_another_form(client, monkeypatch):
    call_tool = AsyncMock()
    monkeypatch.setattr(enola_serve, "call_tool", call_tool)

    response = client.post(
        "/enola/call", json={"checkout": "/repo", "tool": "locate", "files": ["/repo/a.py"]}
    )

    assert response.status_code == 422
    call_tool.assert_not_awaited()


def test_refresh_passes_the_checkout_to_the_module(client, monkeypatch):
    request_refresh = Mock()
    monkeypatch.setattr(enola_serve, "request_refresh", request_refresh)

    response = client.post("/enola/refresh", json={"checkout": "/repo"})

    assert response.status_code == 200
    assert response.json() == {"available": True}
    request_refresh.assert_called_once_with("/repo")


def test_refresh_status_returns_the_state_of_the_index(client, monkeypatch):
    state = {
        "hashes": {"a.py": "ab12", "new.py": None},
        "indexed_at": 1765000000.5,
        "refreshing": True,
        "last_error": None,
    }
    index_state = Mock(return_value=state)
    monkeypatch.setattr(enola_serve, "index_state", index_state)

    response = client.post(
        "/enola/refresh/status", json={"checkout": "/repo", "files": ["a.py", "new.py"]}
    )

    assert response.status_code == 200
    assert response.json() == {"available": True, **state}
    index_state.assert_called_once_with("/repo", ["a.py", "new.py"])


@pytest.mark.parametrize(
    "file",
    ["/repo/a.py", "C:/repo/a.py", "pkg\\a.py", "../a.py", "pkg/../a.py", "./a.py", "pkg/", ""],
)
def test_refresh_status_refuses_a_path_in_another_form(client, monkeypatch, file):
    index_state = Mock()
    monkeypatch.setattr(enola_serve, "index_state", index_state)

    response = client.post("/enola/refresh/status", json={"checkout": "/repo", "files": [file]})

    assert response.status_code == 422
    index_state.assert_not_called()


@pytest.mark.parametrize(
    "route, function_name, mock_class, body",
    [
        ("/enola/call", "call_tool", AsyncMock, {"checkout": "/repo", "tool": "show_symbol"}),
        ("/enola/refresh", "request_refresh", Mock, {"checkout": "/repo"}),
        ("/enola/refresh/status", "index_state", Mock, {"checkout": "/repo", "files": ["a.py"]}),
    ],
)
def test_unavailable_is_an_answer_and_not_an_error(
    client, monkeypatch, caplog, route, function_name, mock_class, body
):
    error = enola_serve.EnolaUnavailableError("not a folder")
    monkeypatch.setattr(enola_serve, function_name, mock_class(side_effect=error))

    response = client.post(route, json=body)

    assert response.status_code == 200
    assert response.json() == {"available": False, "reason": "not a folder"}
    assert not [record for record in caplog.records if record.levelname == "ERROR"]


@pytest.mark.parametrize("route", ["/enola/call", "/enola/refresh", "/enola/refresh/status"])
def test_api_schema_describes_both_answers_of_a_route(client, route):
    answers = client.app.openapi()["paths"][route]["post"]["responses"]["200"]["content"]

    assert len(answers["application/json"]["schema"]["anyOf"]) == 2


def test_api_schema_lists_the_index_time_of_an_answer(client):
    schemas = client.app.openapi()["components"]["schemas"]

    assert schemas["EnolaCallAnswerDTO"]["properties"]["indexed_at"]["type"] == "number"
    assert "indexed_at" in schemas["EnolaCallAnswerDTO"]["required"]


def test_api_schema_lists_the_optional_files_and_hashes_of_a_call(client):
    schemas = client.app.openapi()["components"]["schemas"]

    assert "files" in schemas["EnolaCallPayloadDTO"]["properties"]
    assert "files" not in schemas["EnolaCallPayloadDTO"].get("required", [])
    assert "hashes" in schemas["EnolaCallAnswerDTO"]["properties"]
    assert "hashes" not in schemas["EnolaCallAnswerDTO"]["required"]
