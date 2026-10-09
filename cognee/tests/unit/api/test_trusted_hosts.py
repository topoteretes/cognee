"""The API answers 400 to a Host header outside ALLOWED_HOSTS (DNS-rebinding guard)."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from cognee.api.trusted_hosts import (
    DEFAULT_ALLOWED_HOSTS,
    TrustedHostsMiddleware,
    host_without_port,
    is_host_allowed,
    parse_allowed_hosts,
)


def make_client(allowed_hosts=None) -> TestClient:
    app = FastAPI()

    @app.get("/ping")
    def ping():
        return {"ok": True}

    app.add_middleware(TrustedHostsMiddleware, allowed_hosts=allowed_hosts)
    return TestClient(app)


def get(client: TestClient, host: str):
    return client.get("/ping", headers={"Host": host})


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_unset_or_blank_gives_the_defaults(raw):
    assert parse_allowed_hosts(raw) == list(DEFAULT_ALLOWED_HOSTS)


def test_list_is_trimmed_and_lower_cased():
    assert parse_allowed_hosts(" API.Example.com , ,localhost ") == ["api.example.com", "localhost"]


@pytest.mark.parametrize(
    "header, host",
    [
        ("localhost", "localhost"),
        ("127.0.0.1:8000", "127.0.0.1"),
        ("[::1]", "[::1]"),
        ("[::1]:8000", "[::1]"),
        ("Evil.Example:80", "evil.example"),
        ("", ""),
    ],
)
def test_host_without_port(header, host):
    assert host_without_port(header) == host


def test_defaults_allow_local_names_with_any_port():
    client = make_client(parse_allowed_hosts(None))
    for host in ("localhost:8000", "127.0.0.1:8000", "127.0.0.1", "[::1]:8000", "cognee:8000"):
        assert get(client, host).status_code == 200, host


def test_default_rejects_a_foreign_host():
    response = get(make_client(parse_allowed_hosts(None)), "evil.example")
    assert response.status_code == 400
    assert response.text == "Invalid host header"


@pytest.mark.parametrize(
    "host",
    ["evil.example:8000", "127.0.0.1.evil.example", "localhost.evil.example", "evil.localhost"],
)
def test_lookalike_hosts_are_rejected(host):
    assert get(make_client(parse_allowed_hosts(None)), host).status_code == 400


def test_missing_host_is_rejected():
    assert is_host_allowed("", ["localhost"]) is False


def test_configured_list_replaces_the_defaults():
    client = make_client(["api.example.com"])
    assert get(client, "api.example.com").status_code == 200
    assert get(client, "localhost").status_code == 400


def test_subdomain_wildcard_matches_subdomains_only():
    client = make_client(["*.example.com"])
    assert get(client, "a.example.com").status_code == 200
    assert get(client, "example.com").status_code == 400
    assert get(client, "badexample.com").status_code == 400


def test_star_allows_any_host():
    assert get(make_client(["*"]), "evil.example").status_code == 200


def test_env_var_is_read_when_no_list_is_given(monkeypatch):
    monkeypatch.setenv("ALLOWED_HOSTS", "only.example")
    client = make_client()
    assert get(client, "only.example").status_code == 200
    assert get(client, "localhost").status_code == 400


def test_websocket_with_foreign_host_is_refused():
    app = FastAPI()

    @app.websocket("/ws")
    async def ws(websocket):
        await websocket.accept()
        await websocket.close()

    app.add_middleware(TrustedHostsMiddleware, allowed_hosts=["localhost"])
    with (
        pytest.raises(WebSocketDisconnect),
        TestClient(app).websocket_connect("/ws", headers={"Host": "evil.example"}),
    ):
        pass


def test_real_app_registers_the_middleware():
    from cognee.api.client import app

    assert any(m.cls is TrustedHostsMiddleware for m in app.user_middleware)
