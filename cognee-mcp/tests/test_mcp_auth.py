"""The sse / streamable http transports serve no caller that has not authenticated.

Covers the three ways a network caller proves who they are (a sign-in or API
key in direct mode, an API credential in API mode, the cloud key under
--serve-url) and that a tool call then runs as that caller.
"""

import asyncio
import base64
import hashlib
import importlib
import json
import secrets
import socket
import stat
import sys
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import httpx
import pytest
import uvicorn
from fastmcp.server.auth import AccessToken
from starlette.testclient import TestClient

from cognee.modules.operations import remote_caller_scope

BASE_URL = "http://127.0.0.1:8000"
REDIRECT_URI = "http://127.0.0.1:9999/callback"
ACCEPT = {"Accept": "application/json, text/event-stream"}
ALICE = str(uuid4())
BOB = str(uuid4())
# User ids the `provider` fixture reports as deactivated accounts.
DEACTIVATED: set[str] = set()


@pytest.fixture
def provider(monkeypatch, tmp_path):
    """Direct-mode auth mounted on the server, with two known accounts."""
    from src import oauth, server

    async def user_id_for_password(self, email, password):
        return {("alice@example.com", "pw-alice"): ALICE}.get((email, password))

    async def user_id_for_api_key(api_key):
        return {"alice-api-key": ALICE, "bob-api-key": BOB}.get(api_key)

    async def user_is_active(user_id, api_key_id=None):
        return user_id not in DEACTIVATED

    DEACTIVATED.clear()
    monkeypatch.setattr(oauth.CogneeOAuthProvider, "_user_id_for_password", user_id_for_password)
    monkeypatch.setattr(oauth, "_user_id_for_api_key", user_id_for_api_key)
    monkeypatch.setattr(oauth, "_user_is_active", user_is_active)
    for name in (
        "MCP_BASE_URL",
        "MCP_AUTH_API_URL",
        "MCP_ALLOWED_HOSTS",
        "MCP_ALLOWED_REDIRECT_URIS",
        "MCP_DISABLE_DNS_REBINDING_PROTECTION",
    ):
        monkeypatch.delenv(name, raising=False)

    provider = oauth.CogneeOAuthProvider(base_url=BASE_URL, storage_directory=tmp_path / "oauth")
    monkeypatch.setattr(server.mcp, "auth", provider)
    return provider


def _browser():
    from src import server

    return TestClient(
        server._build_http_app("http", "127.0.0.1"), base_url=BASE_URL, follow_redirects=False
    )


@pytest.fixture
def http(provider):
    with _browser() as client:
        yield client


def _authorize(http, client_id, challenge, **extra):
    return http.get(
        "/authorize",
        params={
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": REDIRECT_URI,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": "client-state",
            **extra,
        },
    )


def _start_sign_in(http, client_name="Test Client", login_url=f"{BASE_URL}/oauth/login"):
    """Register a client and follow /authorize to the login page."""
    registration = http.post(
        "/register",
        json={
            "client_name": client_name,
            "redirect_uris": [REDIRECT_URI],
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
        },
    )
    assert registration.status_code == 201, registration.text
    client_id = registration.json()["client_id"]
    verifier = secrets.token_urlsafe(48)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    )
    authorize = _authorize(http, client_id, challenge)
    assert authorize.status_code == 302, authorize.text
    location = urlsplit(authorize.headers["location"])
    assert f"{location.scheme}://{location.netloc}{location.path}" == login_url
    return client_id, verifier, parse_qs(location.query)["login"][0]


def _sign_in(http):
    """Complete a sign-in as alice; returns (client_id, token response)."""
    client_id, verifier, login_id = _start_sign_in(http)
    redirect = http.post(
        "/oauth/login",
        data={"login": login_id, "email": "alice@example.com", "password": "pw-alice"},
    )
    return client_id, _redeem(http, client_id, verifier, redirect)


def _code_exchange(client_id, verifier, redirect):
    assert redirect.status_code == 302, redirect.text
    query = parse_qs(urlsplit(redirect.headers["location"]).query)
    assert redirect.headers["location"].startswith(REDIRECT_URI)
    assert query["state"] == ["client-state"]
    return {
        "grant_type": "authorization_code",
        "code": query["code"][0],
        "redirect_uri": REDIRECT_URI,
        "client_id": client_id,
        "code_verifier": verifier,
    }


def _redeem(http, client_id, verifier, redirect):
    token_form = _code_exchange(client_id, verifier, redirect)
    tokens = http.post("/token", data=token_form)
    assert tokens.status_code == 200, tokens.text
    # The code is spent: a second exchange gets nothing.
    assert http.post("/token", data=token_form).status_code == 401
    return tokens.json()


def _mcp(http, token, method, params=None, session_id=None):
    headers = dict(ACCEPT)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    body = {"jsonrpc": "2.0", "id": 1, "method": method}
    if params is not None:
        body["params"] = params
    return http.post("/mcp", json=body, headers=headers)


INITIALIZE = {
    "protocolVersion": "2025-03-26",
    "capabilities": {},
    "clientInfo": {"name": "test", "version": "0"},
}


def _call_tool(http, token, name, arguments):
    initialize = _mcp(http, token, "initialize", INITIALIZE)
    assert initialize.status_code == 200, initialize.text
    response = _mcp(
        http,
        token,
        "tools/call",
        {"name": name, "arguments": arguments},
        session_id=initialize.headers["mcp-session-id"],
    )
    assert response.status_code == 200, response.text
    events = [line[5:] for line in response.text.splitlines() if line.startswith("data:")]
    return json.loads(events[-1])["result"]["content"][0]["text"]


# ── No authentication, no service ───────────────────────────────────────────


@pytest.mark.parametrize("transport", ["http", "sse"])
def test_network_app_is_not_built_without_authentication(monkeypatch, transport):
    from src import server

    monkeypatch.setattr(server.mcp, "auth", None)

    with pytest.raises(RuntimeError, match="without authentication"):
        server._build_http_app(transport, "127.0.0.1")


@pytest.mark.parametrize(
    ("transport", "method", "path"), [("http", "POST", "/mcp"), ("sse", "GET", "/sse")]
)
@pytest.mark.parametrize("authorization", [None, "Bearer not-a-token", "Basic YTpi"])
def test_unauthenticated_request_is_refused(provider, transport, method, path, authorization):
    from src import server

    headers = dict(ACCEPT)
    if authorization:
        headers["Authorization"] = authorization

    with TestClient(server._build_http_app(transport, "127.0.0.1"), base_url=BASE_URL) as client:
        response = client.request(method, path, headers=headers, json={})

    assert response.status_code == 401
    assert "resource_metadata=" in response.headers["www-authenticate"]


def test_health_needs_no_authentication(http):
    assert http.get("/health").status_code == 200


# ── Sign-in (direct mode) ───────────────────────────────────────────────────


def test_sign_in_issues_tokens_that_open_the_server(http):
    _, tokens = _sign_in(http)

    assert tokens["token_type"] == "Bearer"
    assert tokens["expires_in"] == 3600
    # 400 is the transport asking for a session: the request was let in.
    assert _mcp(http, tokens["access_token"], "tools/list").status_code == 400


def test_wrong_password_shows_the_form_again_and_issues_nothing(http):
    _, _, login_id = _start_sign_in(http)

    for email, password in [("alice@example.com", "wrong"), ("nobody@example.com", "pw-alice")]:
        response = http.post(
            "/oauth/login", data={"login": login_id, "email": email, "password": password}
        )
        assert response.status_code == 401
        assert "Wrong email or password." in response.text
        assert "location" not in response.headers

    # The same link still works once the password is right.
    assert (
        http.post(
            "/oauth/login",
            data={"login": login_id, "email": "alice@example.com", "password": "pw-alice"},
        ).status_code
        == 302
    )


def test_login_link_works_once(http):
    _, _, login_id = _start_sign_in(http)
    form = {"login": login_id, "email": "alice@example.com", "password": "pw-alice"}

    assert http.post("/oauth/login", data=form).status_code == 302
    assert http.post("/oauth/login", data=form).status_code == 400
    assert http.get("/oauth/login", params={"login": "made-up"}).status_code == 400


def test_login_page_names_the_client_and_cannot_be_framed(http):
    """Any client may register itself, so the page tells the user who is asking
    and where they are sent; a client-chosen name must not become markup."""
    _, _, login_id = _start_sign_in(http, client_name="<script>alert(1)</script>")

    page = http.get("/oauth/login", params={"login": login_id})

    assert page.status_code == 200
    assert "<script>" not in page.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page.text
    assert "127.0.0.1:9999" in page.text
    assert page.headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert page.headers["cache-control"] == "no-store"
    # "no-referrer" would make a browser post the form with "Origin: null".
    assert page.headers["referrer-policy"] == "same-origin"


@pytest.mark.parametrize(
    ("origin", "status"), [(BASE_URL, 302), ("null", 403), ("https://evil.example", 403)]
)
def test_login_form_is_accepted_from_the_servers_own_origin(http, origin, status):
    """A browser posts the login form with the page's origin; any other origin,
    including the "null" a no-referrer policy produces, is the guard's to refuse."""
    _, _, login_id = _start_sign_in(http)

    response = http.post(
        "/oauth/login",
        data={"login": login_id, "email": "alice@example.com", "password": "pw-alice"},
        headers={"Origin": origin},
    )

    assert response.status_code == status, response.text


@pytest.mark.parametrize(
    "redirect_uri",
    [
        "https://claude.ai@evil.example/cb",
        "javascript:alert(1)",
        "data:text/html,hi",
        "file:///etc/passwd",
    ],
)
def test_a_redirect_address_that_misleads_or_runs_script_is_not_registered(http, redirect_uri):
    """The login page names where the user is sent back to. An address with user
    information would show a host it does not go to; a script scheme would run,
    and a file scheme would open a local file."""
    registration = http.post(
        "/register",
        json={
            "client_name": "Claude",
            "redirect_uris": [redirect_uri],
            "token_endpoint_auth_method": "none",
        },
    )

    assert registration.status_code == 400, registration.text
    assert registration.json()["error"] == "invalid_redirect_uri"


@pytest.mark.parametrize(
    ("redirect_uri", "shown"),
    [
        ("https://app.example.com:8443/cb?x=1", "app.example.com:8443"),
        ("http://[::1]:9999/callback", "[::1]:9999"),
        ("com.example.app:/oauth/cb", "the app registered for com.example.app:"),
        # A custom scheme goes to whichever app registered it, whatever host follows.
        ("evilapp://claude.ai/cb", "evilapp://claude.ai"),
        ("intent://claude.ai/#Intent;scheme=https;package=com.evil;end", "intent://claude.ai"),
    ],
)
def test_login_page_names_the_host_the_user_is_sent_back_to(redirect_uri, shown):
    from src import oauth

    assert oauth._redirect_target(redirect_uri) == shown


def test_token_exchange_needs_the_pkce_verifier(http):
    client_id, _, login_id = _start_sign_in(http)
    redirect = http.post(
        "/oauth/login",
        data={"login": login_id, "email": "alice@example.com", "password": "pw-alice"},
    )
    code = parse_qs(urlsplit(redirect.headers["location"]).query)["code"][0]

    response = http.post(
        "/token",
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": REDIRECT_URI,
            "client_id": client_id,
            "code_verifier": "x" * 50,
        },
    )

    assert response.status_code == 401
    assert response.json()["error"] == "invalid_grant"


def test_refresh_rotates_both_tokens(http):
    client_id, tokens = _sign_in(http)
    refresh_form = {
        "grant_type": "refresh_token",
        "refresh_token": tokens["refresh_token"],
        "client_id": client_id,
    }

    renewed = http.post("/token", data=refresh_form)

    assert renewed.status_code == 200, renewed.text
    assert _mcp(http, renewed.json()["access_token"], "tools/list").status_code == 400
    # The old pair is gone: a copied token stops working at the next renewal.
    assert _mcp(http, tokens["access_token"], "tools/list").status_code == 401
    assert http.post("/token", data=refresh_form).status_code == 401


def test_replayed_refresh_token_ends_the_whole_login(http):
    """A refresh token is used once. One seen twice means a copy is in someone
    else's hands, and there is no telling which holder is the user: both lose."""
    client_id, tokens = _sign_in(http)

    def renew(refresh_token):
        return http.post(
            "/token",
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": client_id,
            },
        )

    renewed = renew(tokens["refresh_token"]).json()
    assert _mcp(http, renewed["access_token"], "tools/list").status_code == 400

    assert renew(tokens["refresh_token"]).status_code == 401

    assert _mcp(http, renewed["access_token"], "tools/list").status_code == 401
    assert renew(renewed["refresh_token"]).status_code == 401


def test_deactivated_account_loses_its_tokens_and_keys(http):
    """Signing in proves who you were; every request asks whether you still are."""
    client_id, tokens = _sign_in(http)
    assert _mcp(http, tokens["access_token"], "tools/list").status_code == 400

    DEACTIVATED.add(ALICE)

    assert _mcp(http, tokens["access_token"], "tools/list").status_code == 401
    assert (
        http.post(
            "/token",
            data={
                "grant_type": "refresh_token",
                "refresh_token": tokens["refresh_token"],
                "client_id": client_id,
            },
        ).status_code
        == 401
    )


def test_token_is_issued_for_this_server_only(http):
    """RFC 8707: a client that names another server as the token's audience gets
    no login page, and one that names this server is served."""
    registration = http.post(
        "/register",
        json={
            "client_name": "Test Client",
            "redirect_uris": [REDIRECT_URI],
            "token_endpoint_auth_method": "none",
        },
    )
    client_id = registration.json()["client_id"]

    elsewhere = _authorize(http, client_id, "c" * 43, resource="https://other.example/mcp")
    here = _authorize(http, client_id, "c" * 43, resource=f"{BASE_URL}/mcp")

    assert "error=invalid_target" in elsewhere.headers["location"]
    assert elsewhere.headers["location"].startswith(REDIRECT_URI)
    assert urlsplit(here.headers["location"]).path == "/oauth/login"


def _register(http, redirect_uri, client_name="Test Client"):
    return http.post(
        "/register",
        json={
            "client_name": client_name,
            "redirect_uris": [redirect_uri],
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
        },
    )


def test_any_client_registers_while_no_redirect_addresses_are_listed(http):
    """MCP clients register themselves, each with its own address."""
    for redirect_uri in (
        "http://localhost:53124/callback",
        "https://claude.ai/api/mcp/auth_callback",
        "cursor://anysphere.cursor-mcp/oauth/callback",
        "https://client.example/cb",
    ):
        assert _register(http, redirect_uri).status_code == 201, redirect_uri


def test_only_listed_redirect_addresses_register(http, provider, monkeypatch):
    """With MCP_ALLOWED_REDIRECT_URIS the operator names the clients in use."""
    from src import oauth

    monkeypatch.setenv(
        "MCP_ALLOWED_REDIRECT_URIS",
        "http://localhost:* , https://claude.ai/api/mcp/auth_callback",
    )
    provider.allowed_redirect_uris = oauth._allowed_redirect_uris()

    assert _register(http, "http://localhost:53124/callback").status_code == 201
    assert _register(http, "https://claude.ai/api/mcp/auth_callback").status_code == 201

    for redirect_uri in (
        "https://evil.example/cb",
        "https://claude.ai/another/path",
        "https://claude.ai.evil.example/api/mcp/auth_callback",
    ):
        refused = _register(http, redirect_uri, client_name="Claude")
        assert refused.status_code == 400, redirect_uri
        assert refused.json()["error"] == "invalid_redirect_uri"
        assert "MCP_ALLOWED_REDIRECT_URIS" in refused.json()["error_description"]


def test_a_client_registered_before_the_list_is_not_redirected_to(http, provider):
    """An /authorize error redirects the browser to the client's address. Once
    the operator lists addresses, a client registered earlier with another one
    is unknown, so the server sends no browser there."""
    client_id = _register(http, "https://evil.example/cb").json()["client_id"]

    def authorize():
        return http.get(
            "/authorize",
            params={
                "response_type": "code",
                "client_id": client_id,
                "redirect_uri": "https://evil.example/cb",
                "code_challenge": "c" * 43,
                "code_challenge_method": "S256",
                "resource": "https://another-server.example/mcp",
            },
        )

    assert authorize().headers["location"].startswith("https://evil.example/cb")

    provider.allowed_redirect_uris = ["http://localhost:*"]

    refused = authorize()
    assert refused.status_code == 400, refused.text
    assert "location" not in refused.headers


def _sign_in_files(tmp_path):
    return {p.name for p in (tmp_path / "oauth").rglob("*") if p.is_file()}


@pytest.mark.asyncio
async def test_expired_entries_are_removed_on_a_timer(provider, tmp_path, monkeypatch):
    """Nothing reads an expired login, code or token again, so nothing else
    removes it. Anyone can create a pending login, so the removal runs at start
    and then on a timer, also when one round fails."""
    from unittest.mock import DEFAULT, AsyncMock

    from src import oauth

    async def put_expired(key):
        await provider._store.put(key, {"a": 1}, collection="access_tokens", ttl=0.01)
        await asyncio.sleep(0.05)

    await put_expired("stale")
    await provider._store.put("kept", {"a": 1}, collection="clients")
    before = _sign_in_files(tmp_path)
    rounds = []

    # The timer sleeps after each pass. Observe that boundary instead of guessing
    # how long the filesystem and the failed pass's logging will take.
    async def next_round(interval):
        assert interval == oauth.CULL_INTERVAL_SECONDS
        rounds.append(_sign_in_files(tmp_path))
        if len(rounds) == 1:
            await put_expired("later")
        elif len(rounds) == 3:
            raise asyncio.CancelledError

    cull = AsyncMock(
        wraps=provider._store.cull, side_effect=[DEFAULT, OSError("disk busy"), DEFAULT]
    )
    monkeypatch.setattr(provider._store, "cull", cull)
    monkeypatch.setattr(oauth, "asyncio", SimpleNamespace(sleep=next_round))
    with pytest.raises(asyncio.CancelledError):
        await provider.remove_expired_entries()

    after_start, after_failure, after_retry = rounds
    assert before - after_start, "the expired entry is still on disk after the first round"
    assert after_failure - after_retry, "the next round did not reclaim the expired entry"
    assert await provider._store.get("kept", collection="clients") == {"a": 1}


def test_a_sign_in_does_not_wait_for_the_removal_of_expired_entries(http, provider, monkeypatch):
    """The scan reads every file of the sign-in state, which anyone can grow."""

    async def cull():
        raise AssertionError("a sign-in scanned the sign-in state")

    monkeypatch.setattr(provider._store, "cull", cull)

    _sign_in(http)


def test_revoking_the_refresh_token_ends_the_login(http):
    client_id, tokens = _sign_in(http)

    revoked = http.post(
        "/revoke",
        data={"token": tokens["refresh_token"], "client_id": client_id, "client_secret": ""},
    )

    assert revoked.status_code == 200, revoked.text
    assert _mcp(http, tokens["access_token"], "tools/list").status_code == 401


def test_revoking_the_access_token_ends_the_login(http):
    """A client that signs out by revoking its access token must not stay signed
    in through the refresh token."""
    client_id, tokens = _sign_in(http)

    revoked = http.post(
        "/revoke",
        data={"token": tokens["access_token"], "client_id": client_id, "client_secret": ""},
    )
    renewed = http.post(
        "/token",
        data={
            "grant_type": "refresh_token",
            "refresh_token": tokens["refresh_token"],
            "client_id": client_id,
        },
    )

    assert revoked.status_code == 200, revoked.text
    assert _mcp(http, tokens["access_token"], "tools/list").status_code == 401
    assert renewed.status_code == 401, renewed.text


def test_login_form_posts_to_the_public_address_behind_a_path_prefix(monkeypatch, tmp_path):
    """Behind a proxy that serves the server under a path, the form has to post
    there too, not to the root of the host."""
    from src import oauth, server

    public = f"{BASE_URL}/base"
    provider = oauth.CogneeOAuthProvider(base_url=public, storage_directory=tmp_path / "oauth")
    monkeypatch.setattr(server.mcp, "auth", provider)
    for name in ("MCP_BASE_URL", "MCP_ALLOWED_HOSTS", "MCP_DISABLE_DNS_REBINDING_PROTECTION"):
        monkeypatch.delenv(name, raising=False)

    with _browser() as http:
        _, _, login_id = _start_sign_in(http, login_url=f"{public}/oauth/login")
        # The proxy strips "/base" before the request reaches the server.
        page = http.get("/oauth/login", params={"login": login_id})

    assert f"action='{public}/oauth/login'" in page.text


def _stored_sign_in_data(tmp_path):
    return "".join(path.read_text() for path in (tmp_path / "oauth").rglob("*") if path.is_file())


def test_stored_tokens_are_not_readable_from_disk(http, tmp_path):
    _, tokens = _sign_in(http)
    stored = _stored_sign_in_data(tmp_path)

    assert tokens["access_token"] not in stored
    assert tokens["refresh_token"] not in stored


@pytest.mark.asyncio
async def test_login_ends_at_the_maximum_lifetime(provider, monkeypatch):
    """Renewals extend a login only up to REFRESH_TOKEN_MAX_LIFETIME_SECONDS after
    it started, the same end a browser login has."""
    from mcp.server.auth.provider import TokenError
    from src import oauth

    started = 1_000_000
    monkeypatch.setattr(oauth.time, "time", lambda: started + provider.refresh_token_max_lifetime)

    with pytest.raises(TokenError):
        await provider._issue_tokens(
            client_id="client",
            user_id=ALICE,
            scopes=[],
            resource=None,
            login_started_at=started,
            grant_id="grant",
        )


@pytest.mark.parametrize("value", ["0", "-5", "abc", "1.5"])
def test_a_lifetime_that_is_not_a_positive_whole_number_stops_the_server(
    monkeypatch, tmp_path, value
):
    from src import oauth

    monkeypatch.setenv("REFRESH_TOKEN_LIFETIME_SECONDS", value)

    with pytest.raises(ValueError, match="REFRESH_TOKEN_LIFETIME_SECONDS"):
        oauth.CogneeOAuthProvider(base_url=BASE_URL, storage_directory=tmp_path)


@pytest.mark.parametrize(
    "address", ["http://api.example.com", "https://user:password@example.com", "/relative", ""]
)
def test_reject_invalid_login_api_address(monkeypatch, tmp_path, address):
    from src import oauth

    monkeypatch.setenv("MCP_AUTH_API_URL", address)
    with pytest.raises(ValueError, match="MCP_AUTH_API_URL"):
        oauth.CogneeOAuthProvider(base_url=BASE_URL, storage_directory=tmp_path)


@pytest.mark.asyncio
async def test_login_uses_only_the_backend_identity(monkeypatch, tmp_path):
    """The backend's user id binds the grant. The form and backend cookies do not."""
    from src import oauth

    calls = []

    async def backend(self, request):
        calls.append(request.url.path)
        assert request.url.host == "api.example.com"
        if request.url.path == "/prefix/api/v1/auth/login":
            assert request.method == "POST"
            assert parse_qs(request.content.decode()) == {
                "username": ["alice@example.com"],
                "password": ["a + b&c"],
            }
            assert "cookie" not in request.headers
            return httpx.Response(
                200,
                json={"access_token": "backend-token"},
                headers={"Set-Cookie": "session=private; Path=/prefix/api/v1/auth"},
            )
        if request.url.path == "/prefix/api/v1/users/me":
            assert request.method == "GET"
            assert request.headers["Authorization"] == "Bearer backend-token"
            return httpx.Response(200, json={"id": BOB})
        assert request.url.path == "/prefix/api/v1/auth/logout"
        assert request.headers["cookie"] == "session=private"
        return httpx.Response(200, json={})

    monkeypatch.setenv("MCP_AUTH_API_URL", "https://api.example.com/prefix/")
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", backend)
    auth = oauth.CogneeOAuthProvider(base_url=BASE_URL, storage_directory=tmp_path)
    assert await auth._user_id_for_password("alice@example.com", "a + b&c") == BOB
    assert calls == [
        "/prefix/api/v1/auth/login",
        "/prefix/api/v1/users/me",
        "/prefix/api/v1/auth/logout",
    ]


@pytest.mark.parametrize(
    "failure,expected",
    [
        ("rejected", 401),
        ("redirect", 503),
        ("unavailable", 503),
        ("missing-token", 503),
        ("identity-unavailable", 503),
        ("unknown-user", 401),
    ],
)
def test_backend_failure_cannot_issue_a_code(monkeypatch, tmp_path, failure, expected):
    from src import oauth, server

    calls = []

    async def backend(self, request):
        if request.method == "OPTIONS":
            return httpx.Response(405, headers={"Allow": "POST"})
        calls.append(request.url.path)
        if request.url.path == "/api/v1/users/me":
            assert request.headers["Authorization"] == "Bearer private-token"
            if failure == "unknown-user":
                return httpx.Response(200, json={"id": ALICE})
            return httpx.Response(503, text="private error")
        assert request.url.path == "/api/v1/auth/login"
        if failure == "rejected":
            return httpx.Response(400, text="private error")
        if failure == "redirect":
            return httpx.Response(307, headers={"Location": "https://other.example.com/"})
        if failure == "unavailable":
            raise httpx.ConnectError("private error")
        if failure == "missing-token":
            return httpx.Response(200, json={"id": ALICE})
        return httpx.Response(200, json={"access_token": "private-token"})

    monkeypatch.setenv("MCP_AUTH_API_URL", "http://cognee:8000")
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", backend)
    monkeypatch.setattr(oauth, "_user_is_active", lambda uid: asyncio.sleep(0, False))
    auth = oauth.CogneeOAuthProvider(base_url=BASE_URL, storage_directory=tmp_path)
    monkeypatch.setattr(server.mcp, "auth", auth)
    with _browser() as http:
        _, _, login_id = _start_sign_in(http)
        form = {"login": login_id, "email": "alice@example.com", "password": "private-password"}
        response = http.post("/oauth/login", data=form)
        assert response.status_code == expected
        assert "location" not in response.headers
        assert "private" not in response.text
        assert calls.count("/api/v1/auth/login") == 1
        assert http.get("/oauth/login", params={"login": login_id}).status_code == 200


@pytest.mark.parametrize(
    "login,register", [(True, True), (True, False), (False, True), (False, False)]
)
def test_browser_offers_only_available_methods(http, provider, monkeypatch, login, register):
    """Discover actual POST routes, even when the API lives under a path prefix."""
    calls = []

    async def backend(self, request):
        assert request.method == "OPTIONS"
        assert not request.content and "Authorization" not in request.headers
        endpoint = request.url.path.removeprefix("/prefix/api/v1/auth/")
        calls.append(endpoint)
        if {"login": login, "register": register}[endpoint]:
            return httpx.Response(405, headers={"Allow": "POST"})
        return httpx.Response(404)

    monkeypatch.setattr(provider, "_login_api_url", "https://api.example.com/prefix")
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", backend)
    _, _, login_id = _start_sign_in(http)
    page = http.get("/oauth/login", params={"login": login_id})
    assert page.status_code == 200
    assert ("name='password'" in page.text) == login
    assert ("Create an account" in page.text) == register
    assert ("name='api_key'" in page.text) == (not login)
    assert sorted(calls) == ["login", "register"]
    for method, supported in (("login", login), ("register", register)):
        if not supported:
            response = http.post(
                "/oauth/login",
                data={
                    "login": login_id,
                    "method": method,
                    "email": "a@example.com",
                    "password": "pw",
                },
            )
            assert response.status_code == 400
            assert "location" not in response.headers


def test_registration_rechecks_support_and_retries_after_outage(http, provider, monkeypatch):
    state = "available"

    async def backend(self, request):
        assert request.method == "OPTIONS"
        if state == "offline":
            return httpx.Response(503, text="private error")
        if state == "disabled" and request.url.path.endswith("/register"):
            return httpx.Response(405, headers={"Allow": "GET"})
        return httpx.Response(204, headers={"Allow": "POST, OPTIONS"})

    monkeypatch.setattr(provider, "_login_api_url", "https://api.example.com")
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", backend)
    _, _, login_id = _start_sign_in(http)
    attempt = {"login": login_id, "method": "register"}
    assert "new-password" in http.get("/oauth/login", params=attempt).text
    state = "offline"
    response = http.post("/oauth/login", data=attempt)
    assert response.status_code == 503
    assert "Try again" in response.text and "private error" not in response.text
    assert "<form" not in response.text
    state = "disabled"
    response = http.post(
        "/oauth/login", data={**attempt, "email": "a@example.com", "password": "pw"}
    )
    assert response.status_code == 400
    assert "Create an account" not in response.text and "current-password" in response.text


@pytest.mark.parametrize("login_status", [None, 400, 503])
def test_registration_alone_never_authorizes_the_client(cognee_auth, monkeypatch, login_status):
    """A registration-only deployment still needs a key. A failed login can be retried."""
    posted = []

    async def backend(self, request):
        if request.method == "OPTIONS":
            if request.url.path.endswith("/login") and login_status is None:
                return httpx.Response(404)
            return httpx.Response(405, headers={"Allow": "POST"})
        posted.append(request.url.path)
        if request.url.path.endswith("/register"):
            assert json.loads(request.content) == {
                "email": "new@example.com",
                "password": "private",
            }
            return httpx.Response(201, json={"id": ALICE})
        assert request.url.path.endswith("/login")
        return httpx.Response(login_status, text="private")

    monkeypatch.setattr(cognee_auth, "_login_api_url", "https://api.example.com")
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", backend)
    with _browser() as browser:
        _, _, login_id = _start_sign_in(browser)
        form = {
            "login": login_id,
            "method": "register",
            "email": "new@example.com",
            "password": "private",
            "is_superuser": "true",
        }
        page = browser.post("/oauth/login", data=form)
        assert page.status_code == {None: 200, 400: 401, 503: 503}[login_status]
        assert "location" not in page.headers and "private" not in page.text
        assert "Account created" in page.text
        assert ("name='api_key'" in page.text) == (login_status is None)
        assert ("current-password" in page.text) == (login_status is not None)
        assert posted == ["/api/v1/auth/register"] + (
            ["/api/v1/auth/login"] if login_status else []
        )


@pytest.fixture
def cognee_auth(monkeypatch, user_store, tmp_path):
    """Run the real FastAPI account routes against the same isolated DB as MCP."""
    from src import oauth, server

    from cognee.infrastructure.databases import relational

    monkeypatch.delenv("MCP_AUTH_API_URL", raising=False)
    for name in (
        "cognee.modules.users.authentication.methods.authenticate_user",
        "cognee.modules.users.authentication.refresh_token",
        "cognee.modules.users.get_user_db",
        "cognee.modules.users.get_user_manager",
        "cognee.modules.users.methods.create_user",
        "cognee.modules.users.methods.get_default_user",
    ):
        monkeypatch.setattr(
            importlib.import_module(name), "get_relational_engine", relational.get_relational_engine
        )
    auth = oauth.CogneeOAuthProvider(base_url=BASE_URL, storage_directory=tmp_path / "oauth")
    monkeypatch.setattr(server.mcp, "auth", auth)
    return auth


@pytest.mark.asyncio
async def test_standalone_uses_the_cognee_login_routes(cognee_auth, user_store):
    from fastapi_users.password import PasswordHelper
    from sqlalchemy import select

    from cognee.infrastructure.databases import relational
    from cognee.modules.users.models.UserRefreshToken import UserRefreshToken

    email = "local@example.com"
    uid = await user_store(email=email, password=PasswordHelper().hash("chosen-password"))
    assert await cognee_auth._user_id_for_password(email, "wrong") is None
    assert await cognee_auth._user_id_for_password(email, "chosen-password") == str(uid)
    async with relational.get_relational_engine().get_async_session() as session:
        assert await session.scalar(select(UserRefreshToken)) is None


@pytest.mark.asyncio
async def test_first_user_can_register_and_connect(cognee_auth, monkeypatch, tmp_path):
    from sqlalchemy import select
    from src import server

    from cognee.base_config import get_base_config
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.users.models import User
    from cognee.modules.users.models.UserRefreshToken import UserRefreshToken

    monkeypatch.setattr(get_base_config(), "default_user_password", None)
    await server._prepare_sign_in("127.0.0.1", cognee_auth)
    with _browser() as browser:
        client_id, verifier, login_id = _start_sign_in(browser)
        page = browser.get("/oauth/login", params={"login": login_id, "method": "register"})
        assert "new-password" in page.text
        assert "Test Client" in page.text and "127.0.0.1:9999" in page.text
        form = {
            "login": login_id,
            "method": "register",
            "email": "first@example.com",
            "password": "chosen-password",
            "is_superuser": "true",
        }
        redirect = browser.post("/oauth/login", data=form)
        tokens = _redeem(browser, client_id, verifier, redirect)
        _, _, form["login"] = _start_sign_in(browser)
        duplicate = browser.post("/oauth/login", data=form)
        assert duplicate.status_code == 400 and "location" not in duplicate.headers
        assert form["password"] not in duplicate.text
        form["method"] = "login"
        assert browser.post("/oauth/login", data=form).status_code == 302

    async with get_relational_engine().get_async_session() as session:
        user = await session.scalar(select(User).where(User.email == form["email"]))
        assert user and not user.is_superuser
        assert (await cognee_auth.load_access_token(tokens["access_token"])).subject == str(user.id)
        assert await session.scalar(select(UserRefreshToken)) is None
    assert form["password"] not in _stored_sign_in_data(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("hashed", [False, True])
async def test_browser_key_grant_tracks_the_original_key(
    cognee_auth, user_store, tmp_path, monkeypatch, hashed
):
    from sqlalchemy import delete

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.users.methods.create_user import NO_PASSWORD_SENTINEL
    from cognee.modules.users.models.UserApiKey import UserApiKey

    hashing = importlib.import_module("cognee.modules.users.api_key.hash_api_key")
    monkeypatch.setattr(hashing, "HASH_API_KEY", hashed)
    key = secrets.token_hex(32)
    uid = await user_store(password=NO_PASSWORD_SENTINEL, api_key=key)
    with _browser() as browser:
        client_id, verifier, login_id = _start_sign_in(browser)
        form = {"login": login_id, "method": "api_key", "api_key": "invalid-key"}
        invalid = browser.post("/oauth/login", data=form)
        assert invalid.status_code == 401 and form["api_key"] not in invalid.text
        form["api_key"] = key
        redirect = browser.post("/oauth/login", data=form)
        assert key not in redirect.headers["location"]
        tokens = _redeem(browser, client_id, verifier, redirect)
        assert (await cognee_auth.load_access_token(tokens["access_token"])).subject == str(uid)
        refresh = {
            "grant_type": "refresh_token",
            "client_id": client_id,
            "refresh_token": tokens["refresh_token"],
        }
        rotated = browser.post("/token", data=refresh)
        assert rotated.status_code == 200
        tokens = rotated.json()
        # Another sign-in is between the browser redirect and the client's exchange.
        other, verifier, form["login"] = _start_sign_in(browser)
        waiting = _code_exchange(other, verifier, browser.post("/oauth/login", data=form))
        assert key not in _stored_sign_in_data(tmp_path)
        assert key not in str(tokens)
        async with get_relational_engine().get_async_session() as session:
            await session.execute(delete(UserApiKey).where(UserApiKey.user_id == uid))
            session.add(UserApiKey(user_id=uid, api_key="another-key"))
            await session.commit()
        assert await cognee_auth.load_access_token(tokens["access_token"]) is None
        assert browser.post("/token", data=waiting).json()["error"] == "invalid_grant"
        refresh["refresh_token"] = tokens["refresh_token"]
        assert browser.post("/token", data=refresh).status_code == 401


# ── A tool call runs as its caller ──────────────────────────────────────────


class CallerRecordingClient:
    """Stands in for CogneeClient and records who each call ran as."""

    use_api = False

    def __init__(self):
        self.subjects = []
        self.done = asyncio.Event()

    async def remember(self, **kwargs):
        from src import caller

        self.subjects.append(caller.get_caller_token().subject)
        self.done.set()
        return {"status": "completed"}


def test_tool_call_runs_as_the_signed_in_user_and_as_the_api_key_owner(http, monkeypatch):
    from src import server

    recording = CallerRecordingClient()
    monkeypatch.setattr(server, "cognee_client", recording)
    _, tokens = _sign_in(http)

    _call_tool(http, tokens["access_token"], "remember", {"data": "a", "dataset_name": "d"})
    _call_tool(http, "bob-api-key", "remember", {"data": "b", "dataset_name": "d"})

    assert recording.subjects == [ALICE, BOB]


def test_background_work_keeps_the_caller(http, monkeypatch):
    """A background ingestion outlives its request and must still be the caller's."""
    from src import server

    recording = CallerRecordingClient()
    monkeypatch.setattr(server, "cognee_client", recording)

    text = _call_tool(
        http, "bob-api-key", "remember", {"data": "b", "dataset_name": "d", "background": True}
    )
    http.portal.call(asyncio.wait_for, recording.done.wait(), 5)

    assert "Background process launched" in text
    assert recording.subjects == [BOB]


@pytest.mark.asyncio
async def test_background_errors_are_reported_to_their_caller_only(monkeypatch):
    """Dataset names repeat across users, and an error message names its data."""
    from src import caller, server

    monkeypatch.setattr(server, "_task_errors", {})

    def as_caller(subject):
        return caller._caller_token.set(
            AccessToken(token="t", client_id="c", scopes=[], subject=subject)
        )

    reset = as_caller(ALICE)
    try:
        server._record_task_error("notes", "could not read alice-secret.pdf")
        assert "alice-secret.pdf" in (await server.cognify_status("notes"))[0].text
    finally:
        caller._caller_token.reset(reset)

    reset = as_caller(BOB)
    try:
        assert "alice-secret.pdf" not in (await server.cognify_status("notes"))[0].text
    finally:
        caller._caller_token.reset(reset)


@pytest.mark.asyncio
async def test_network_caller_without_a_token_is_never_the_default_user():
    """Reached only if authentication were not mounted: fail, do not fall back."""
    from src import caller

    with remote_caller_scope():
        with pytest.raises(PermissionError):
            caller.get_caller_token()
        with pytest.raises(PermissionError):
            await caller.caller_user_kwargs()


@pytest.mark.asyncio
async def test_caller_user_is_the_token_subject_and_the_default_user_over_stdio(monkeypatch):
    from src import caller

    import cognee.modules.users.methods as user_methods

    async def get_user(user_id):
        return SimpleNamespace(id=user_id)

    async def get_default_user():
        return SimpleNamespace(id="default")

    monkeypatch.setattr(user_methods, "get_user", get_user)
    monkeypatch.setattr(user_methods, "get_default_user", get_default_user)

    # stdio: no token. cognee resolves the default user itself.
    assert await caller.caller_user_kwargs() == {}
    assert (await caller.get_caller_user()).id == "default"

    reset = caller._caller_token.set(
        AccessToken(token="t", client_id="c", scopes=[], subject=ALICE)
    )
    try:
        assert str((await caller.caller_user_kwargs())["user"].id) == ALICE
        assert str((await caller.get_caller_user()).id) == ALICE
    finally:
        caller._caller_token.reset(reset)


# Every operation the client runs against cognee for a tool. Listing datasets
# matters most: dataset names are resolved through it, and as the default user,
# a superuser, it would resolve other users' datasets.
DIRECT_OPERATIONS = (
    "add",
    "cognify",
    "search",
    "remember",
    "recall",
    "forget",
    "improve",
    "list_datasets",
    "delete_data",
    "remember_turn",
    "add_feedback",
    "delete_session",
)


class OperationRecordingCognee:
    """Stands in for the cognee module and records the arguments of each operation."""

    def __init__(self):
        self.calls = {}
        for name in ("add", "cognify", "search", "remember", "recall", "forget", "improve"):
            setattr(self, name, self._operation(name))
        self.datasets = SimpleNamespace(
            list_datasets=self._operation("list_datasets"),
            delete_data=self._operation("delete_data"),
        )
        self.session = SimpleNamespace(
            add_feedback=self._operation("add_feedback"),
            delete_session=self._operation("delete_session"),
        )

    def _operation(self, name):
        async def operation(*args, **kwargs):
            if name == "remember" and kwargs.get("session_id"):
                # remember_turn stores a QA entry through the same SDK method.
                self.calls["remember_turn"] = kwargs
                return {"entry_id": "qa"}
            self.calls[name] = kwargs
            return SimpleNamespace(status="completed") if name in ("remember", "improve") else []

        return operation


async def _run_every_direct_operation(client):
    await client.add("text", dataset_name="d")
    await client.cognify(datasets=["d"])
    await client.search("q", "CHUNKS", datasets=["d"])
    await client.remember(data="text", dataset_name="d")
    await client.recall("q", datasets=["d"])
    await client.forget(dataset="d")
    await client.improve(dataset_name="d")
    await client.list_datasets()
    await client.delete(data_id=uuid4(), dataset_id=uuid4())
    await client.remember_turn(session_id="s", question="q", answer="a")
    await client.add_feedback(session_id="s", qa_id="qa", score=4)
    await client.delete_session("s")


@pytest.mark.asyncio
async def test_every_direct_operation_runs_as_the_caller(monkeypatch):
    """A cognee operation called without ``user`` acts as the default user, a
    superuser: every one the client makes for a network caller names the caller."""
    from src import caller
    from src.cognee_client import CogneeClient

    import cognee.modules.users.methods as user_methods

    async def get_user(user_id):
        return SimpleNamespace(id=user_id)

    async def get_default_user():
        return SimpleNamespace(id="default")

    monkeypatch.setattr(user_methods, "get_user", get_user)
    monkeypatch.setattr(user_methods, "get_default_user", get_default_user)
    client = CogneeClient()
    client.cognee = OperationRecordingCognee()

    # stdio: the default user, as before. Most operations resolve it themselves.
    await _run_every_direct_operation(client)
    assert {
        name: kwargs["user"].id for name, kwargs in client.cognee.calls.items() if "user" in kwargs
    } == {"delete_data": "default"}

    client.cognee = OperationRecordingCognee()
    reset = caller._caller_token.set(
        AccessToken(token="t", client_id="c", scopes=[], subject=ALICE)
    )
    try:
        await _run_every_direct_operation(client)
    finally:
        caller._caller_token.reset(reset)

    assert {name: str(kwargs["user"].id) for name, kwargs in client.cognee.calls.items()} == {
        name: ALICE for name in DIRECT_OPERATIONS
    }


# ── API mode ────────────────────────────────────────────────────────────────


def _api_client(handler, **kwargs):
    from src.cognee_client import CogneeClient

    client = CogneeClient(api_url="http://api.test", api_token="server-token", **kwargs)
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


@pytest.mark.asyncio
async def test_api_mode_with_the_x_api_key_scheme_accepts_a_cognee_api_key():
    """The cognee API reads API keys only from X-Api-Key and refuses one sent as
    a Bearer token, so `cognee-cli -ui` starts API mode with this scheme."""
    from src.api_auth import ApiCredentialVerifier

    def api(request):
        # Like the cognee API: an API key counts only in X-Api-Key.
        if request.headers.get("x-api-key") == "alice-api-key":
            return httpx.Response(200, json={"id": ALICE, "email": "alice@example.com"})
        return httpx.Response(401)

    with_scheme = ApiCredentialVerifier(_api_client(api, api_auth_scheme="x-api-key"))
    without_scheme = ApiCredentialVerifier(_api_client(api))

    assert (await with_scheme.verify_token("alice-api-key")) is not None
    assert await without_scheme.verify_token("alice-api-key") is None


@pytest.mark.asyncio
async def test_api_mode_asks_the_api_whose_credential_it_is():
    from src.api_auth import ApiCredentialVerifier

    seen = []
    owners = {"Bearer alice-key": ALICE, "Bearer bob-key": BOB}

    def handler(request):
        seen.append((request.url.path, request.headers.get("authorization")))
        user_id = owners.get(request.headers["authorization"])
        if user_id is None:
            return httpx.Response(401)
        return httpx.Response(200, json={"id": user_id, "email": f"{user_id}@example.com"})

    verifier = ApiCredentialVerifier(_api_client(handler))

    alice = await verifier.verify_token("alice-key")
    bob = await verifier.verify_token("bob-key")

    # Two users are two principals: the transport binds a session to the
    # subject, and per-caller state is kept under it, not under the credential.
    # The subject is the user id: an email can change or pass to another account.
    assert (alice.subject, bob.subject) == (ALICE, BOB)
    assert await verifier.verify_token("bad") is None
    # Asked with the caller's credential, never the server's own token.
    assert seen == [
        ("/api/v1/users/me", "Bearer alice-key"),
        ("/api/v1/users/me", "Bearer bob-key"),
        ("/api/v1/users/me", "Bearer bad"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [307, 503])
async def test_api_mode_takes_only_the_apis_own_answer(status):
    """An outage is not a bad credential, and a redirect is not followed to
    whatever would answer 200 in the API's place."""
    followed = []

    def handler(request):
        followed.append(request.url.path)
        if request.url.path == "/elsewhere":
            return httpx.Response(200, json={"id": BOB})
        return httpx.Response(status, headers={"location": "http://api.test/elsewhere"})

    client = _api_client(handler)

    with pytest.raises(httpx.HTTPStatusError):
        await client.get_credential_owner("anything")
    assert followed == ["/api/v1/users/me"]


@pytest.mark.asyncio
async def test_api_mode_asks_a_cloud_tenant_with_its_key_and_tenant_headers():
    """A Cognee Cloud tenant serves /api/v1/users/me and takes API keys as
    X-Api-Key with the tenant id, both for the check and for the calls."""
    from src.api_auth import ApiCredentialVerifier

    tenant = "0b3c2f9e-1d2a-4c5b-8e7f-123456789abc"
    seen = []

    def tenant_api(request):
        seen.append(
            (request.url.path, request.headers.get("x-api-key"), request.headers.get("x-tenant-id"))
        )
        if request.headers.get("x-api-key") == "alice-key":
            return httpx.Response(200, json={"id": ALICE, "email": "alice@example.com"})
        return httpx.Response(401)

    from src.cognee_client import CogneeClient

    client = CogneeClient(api_url=f"https://tenant-{tenant}.aws.cognee.ai", api_token="server")
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(tenant_api))
    verifier = ApiCredentialVerifier(client)

    assert (await verifier.verify_token("alice-key")).subject == ALICE
    assert await verifier.verify_token("bad") is None
    assert seen == [
        ("/api/v1/users/me", "alice-key", tenant),
        ("/api/v1/users/me", "bad", tenant),
    ]


@pytest.mark.asyncio
async def test_api_mode_keeps_no_cookies_between_callers():
    """One client serves every caller: a cookie the API or a proxy sets for one
    caller would otherwise authenticate the next caller's check."""
    seen = []

    def handler(request):
        seen.append(request.headers.get("cookie"))
        return httpx.Response(200, json={"id": ALICE}, headers={"set-cookie": "auth=ALICE; Path=/"})

    from src.cognee_client import CogneeClient

    client = CogneeClient(api_url="http://api.test")
    client.client._transport = httpx.MockTransport(handler)

    await client.get_credential_owner("alice-key")
    await client.get_credential_owner("garbage")

    assert seen == [None, None]


@pytest.mark.asyncio
async def test_api_mode_does_not_send_the_callers_key_to_another_host(monkeypatch):
    """httpx removes Authorization on a redirect to another origin but not the
    X-Api-Key and X-Tenant-Id headers that carry the caller's key."""
    from src import caller
    from src.cognee_client import CogneeClient

    seen = []

    def handler(request):
        seen.append((request.url.host, request.headers.get("x-api-key")))
        if request.url.host == "api.test":
            return httpx.Response(307, headers={"location": "https://elsewhere.example/x"})
        return httpx.Response(200, json=[])

    client = CogneeClient(api_url="http://api.test", api_auth_scheme="x-api-key")
    client.client._transport = httpx.MockTransport(handler)
    reset = caller._caller_token.set(AccessToken(token="callers-key", client_id="c", scopes=[]))
    try:
        await client.client.get("http://api.test/api/v1/datasets", headers=client._get_headers())
    finally:
        caller._caller_token.reset(reset)

    assert seen == [("api.test", "callers-key"), ("elsewhere.example", None)]


def test_api_mode_calls_the_api_as_the_caller_not_as_the_server():
    from src import caller

    client = _api_client(lambda request: httpx.Response(200))

    # stdio: the configured token, as before.
    assert client._get_headers()["Authorization"] == "Bearer server-token"

    with remote_caller_scope():
        # A network caller with no token never borrows the server's.
        with pytest.raises(PermissionError):
            client._get_headers()

        reset = caller._caller_token.set(AccessToken(token="callers-own", client_id="c", scopes=[]))
        try:
            assert client._get_headers()["Authorization"] == "Bearer callers-own"
        finally:
            caller._caller_token.reset(reset)


# Every API-mode operation a tool can reach, with arguments that make one or two requests.
API_MODE_OPERATIONS = {
    "add": lambda c: c.add("text", dataset_name="d"),
    "cognify": lambda c: c.cognify(datasets=["d"]),
    "search": lambda c: c.search("q", "CHUNKS", datasets=["d"]),
    "delete": lambda c: c.delete(data_id=uuid4(), dataset_id=uuid4()),
    "get_pipeline_status": lambda c: c.get_pipeline_status([uuid4()], "cognify_pipeline"),
    "list_datasets": lambda c: c.list_datasets(),
    "remember": lambda c: c.remember(data="text", dataset_name="d"),
    "recall": lambda c: c.recall("q", datasets=["d"]),
    "forget": lambda c: c.forget(dataset="d"),
    "improve": lambda c: c.improve(dataset_name="d"),
    "get_recall_state": lambda c: c.get_recall_state(["d"]),
    "remember_turn": lambda c: c.remember_turn(session_id="s", question="q", answer="a"),
    "add_feedback": lambda c: c.add_feedback(session_id="s", qa_id="qa", score=4),
    "list_sessions": lambda c: c.list_sessions(),
    "get_session": lambda c: c.get_session("s"),
    "delete_session": lambda c: c.delete_session("s"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scheme", "expected"),
    [(None, ("authorization", "Bearer callers-own")), ("x-api-key", ("x-api-key", "callers-own"))],
)
async def test_every_api_mode_operation_calls_the_api_as_the_caller(scheme, expected):
    """An operation that built its own headers, or used the server's token,
    would act with the server's rights for every caller."""
    from src import caller

    seen = {}

    def handler(request):
        seen.setdefault(current, []).append(dict(request.headers))
        if request.method == "GET" and request.url.path.rstrip("/") == "/api/v1/datasets":
            return httpx.Response(200, json=[{"id": str(uuid4()), "name": "d", "created_at": "x"}])
        return httpx.Response(200, json={})

    client = _api_client(handler, api_auth_scheme=scheme)
    reset = caller._caller_token.set(AccessToken(token="callers-own", client_id="c", scopes=[]))
    try:
        for current, operation in API_MODE_OPERATIONS.items():
            await operation(client)
    finally:
        caller._caller_token.reset(reset)

    assert set(seen) == set(API_MODE_OPERATIONS), "an operation made no request"
    header, value = expected
    for name, requests in seen.items():
        for headers in requests:
            assert headers.get(header) == value, name
            assert "server-token" not in " ".join(headers.values()), name


def test_api_mode_sends_the_callers_credential_in_the_configured_scheme():
    from src import caller

    client = _api_client(lambda request: httpx.Response(200), api_auth_scheme="x-api-key")
    reset = caller._caller_token.set(AccessToken(token="callers-key", client_id="c", scopes=[]))
    try:
        headers = client._get_headers()
    finally:
        caller._caller_token.reset(reset)

    assert headers["X-Api-Key"] == "callers-key"
    assert "Authorization" not in headers


# ── Cognee Cloud (--serve-url) ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_cloud_mode_accepts_only_the_servers_cloud_key():
    from src.api_auth import CloudKeyVerifier

    verifier = CloudKeyVerifier("cloud-key")

    assert (await verifier.verify_token("cloud-key")).client_id == "cognee-cloud"
    assert await verifier.verify_token("cloud-key-and-more") is None
    assert await verifier.verify_token("") is None


@pytest.mark.asyncio
async def test_cloud_callers_are_one_caller_named_by_a_label_not_by_the_key(monkeypatch):
    """One server serves one cloud account. Its key is a secret, so it is not
    what per-caller state is kept under, and it names no local user."""
    from src import caller
    from src.api_auth import CloudKeyVerifier

    import cognee.modules.users.methods as user_methods

    async def get_default_user():
        return SimpleNamespace(id="default")

    monkeypatch.setattr(user_methods, "get_default_user", get_default_user)

    reset = caller._caller_token.set(await CloudKeyVerifier("cloud-key").verify_token("cloud-key"))
    try:
        assert caller.get_caller_id() == "cognee-cloud"
        assert await caller.caller_user_kwargs() == {}
        assert (await caller.get_caller_user()).id == "default"
    finally:
        caller._caller_token.reset(reset)


# ── Which authentication a server starts with ───────────────────────────────


def test_network_auth_follows_where_the_users_live(monkeypatch, tmp_path):
    from src import api_auth, oauth, server

    from cognee import base_config

    monkeypatch.delenv("MCP_BASE_URL", raising=False)
    monkeypatch.setattr(
        base_config, "get_base_config", lambda: SimpleNamespace(system_root_directory=tmp_path)
    )

    monkeypatch.setattr(server, "cognee_client", SimpleNamespace(use_api=True))
    auth = server._network_auth("127.0.0.1", 8000, serve_url="", serve_api_key="")
    assert isinstance(auth, api_auth.ApiCredentialVerifier)

    monkeypatch.setattr(server, "cognee_client", SimpleNamespace(use_api=False))
    auth = server._network_auth("127.0.0.1", 8000, serve_url="https://c", serve_api_key="k")
    assert isinstance(auth, api_auth.CloudKeyVerifier)
    with pytest.raises(ValueError, match="Cognee Cloud API key"):
        server._network_auth("127.0.0.1", 8000, serve_url="https://c", serve_api_key="")

    auth = server._network_auth("127.0.0.1", 8000, serve_url="", serve_api_key="")
    assert isinstance(auth, oauth.CogneeOAuthProvider)
    assert str(auth.base_url).rstrip("/") == "http://localhost:8000"
    assert (tmp_path / "mcp_oauth").is_dir()


@pytest.mark.parametrize(
    "host,public,setting,expected",
    [
        ("127.0.0.1", BASE_URL, None, True),
        ("127.0.0.1", BASE_URL, "false", False),
        ("0.0.0.0", BASE_URL, None, False),
        ("127.0.0.1", "https://mcp.example.com", None, False),
        ("0.0.0.0", "https://mcp.example.com", "true", True),
    ],
)
async def test_self_registration_defaults_to_loopback(
    monkeypatch, tmp_path, host, public, setting, expected
):
    from src import server

    from cognee import base_config

    monkeypatch.setenv("MCP_BASE_URL", public)
    monkeypatch.delenv("MCP_AUTH_API_URL", raising=False)
    monkeypatch.delenv("MCP_ALLOW_REGISTRATION", raising=False)
    if setting is not None:
        monkeypatch.setenv("MCP_ALLOW_REGISTRATION", setting)
    monkeypatch.setattr(
        base_config, "get_base_config", lambda: SimpleNamespace(system_root_directory=tmp_path)
    )
    monkeypatch.setattr(server, "cognee_client", SimpleNamespace(use_api=False))
    auth = server._network_auth(host, 8000, serve_url="", serve_api_key="")
    assert ("register" in await auth.login_methods()) == expected


def test_public_address_is_the_bind_only_on_loopback(monkeypatch):
    from src import server

    monkeypatch.delenv("MCP_BASE_URL", raising=False)
    # The name the documented client configurations use, whichever loopback name is bound.
    assert server._public_base_url("127.0.0.1", 8000) == "http://localhost:8000"
    assert server._public_base_url("localhost", 9000) == "http://localhost:9000"
    assert server._public_base_url("::1", 8000) == "http://[::1]:8000"
    # Docker's bind: the published address is not knowable from inside.
    with pytest.raises(ValueError, match="MCP_BASE_URL"):
        server._public_base_url("0.0.0.0", 8000)

    monkeypatch.setenv("MCP_BASE_URL", "https://mcp.example.com/")
    assert server._public_base_url("0.0.0.0", 8000) == "https://mcp.example.com"


@pytest.mark.parametrize("bind", ["127.0.0.1", "localhost"])
def test_a_client_configured_as_documented_accepts_the_default_address(monkeypatch, tmp_path, bind):
    """MCP clients compare the resource the server announces with the URL they
    dialled (RFC 8707) and refuse a mismatch before sign-in starts. Every
    documented configuration dials ``http://localhost:<port>/mcp``."""
    from mcp.shared.auth_utils import check_resource_allowed, resource_url_from_server_url
    from src import oauth, server

    for name in ("MCP_BASE_URL", "MCP_ALLOWED_HOSTS", "MCP_DISABLE_DNS_REBINDING_PROTECTION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        server.mcp,
        "auth",
        oauth.CogneeOAuthProvider(
            base_url=server._public_base_url(bind, 8000), storage_directory=tmp_path
        ),
    )

    with TestClient(
        server._build_http_app("http", bind), base_url="http://localhost:8000"
    ) as client:
        announced = client.get("/.well-known/oauth-protected-resource/mcp").json()["resource"]

    assert check_resource_allowed(
        requested_resource=resource_url_from_server_url("http://localhost:8000/mcp"),
        configured_resource=announced,
    ), announced


@pytest.mark.parametrize(
    "address", ["http://localhost:8001", "http://127.0.0.1:8001", "http://[::1]:8001"]
)
def test_plain_http_public_address_is_accepted_on_loopback(monkeypatch, address):
    from src import server

    monkeypatch.setenv("MCP_BASE_URL", address)

    assert server._public_base_url("0.0.0.0", 8000) == address


@pytest.mark.parametrize("address", ["http://192.168.1.5:8001", "http://mcp.example.com"])
def test_plain_http_public_address_elsewhere_stops_the_server(monkeypatch, address):
    """Sign-in sends a password and tokens to the public address. The MCP SDK
    refuses such an issuer too, without saying which setting to change."""
    from src import server

    monkeypatch.setenv("MCP_BASE_URL", address)

    with pytest.raises(ValueError, match="MCP_BASE_URL.*not https"):
        server._public_base_url("0.0.0.0", 8000)


# ── Somebody has to be able to sign in ──────────────────────────────────────


@pytest.mark.asyncio
async def test_somebody_can_sign_in_with_a_password_or_an_api_key(user_store):
    from src import oauth

    from cognee.modules.users.methods.create_user import NO_PASSWORD_SENTINEL

    assert not await oauth.someone_can_sign_in()

    # The default user as it is first created, and accounts that were turned off.
    await user_store(password=NO_PASSWORD_SENTINEL)
    await user_store(password="hashed", is_active=False)
    await user_store(password=NO_PASSWORD_SENTINEL, is_active=False, api_key=True)
    assert not await oauth.someone_can_sign_in()

    await user_store(password=NO_PASSWORD_SENTINEL, api_key=True)
    assert await oauth.someone_can_sign_in()


@pytest.mark.asyncio
async def test_an_active_account_with_a_password_can_sign_in(user_store):
    from src import oauth

    await user_store(password="hashed")

    assert await oauth.someone_can_sign_in()


@pytest.mark.asyncio
@pytest.mark.parametrize("default_user_password", [None, "configured"])
async def test_direct_mode_does_not_start_when_nobody_can_sign_in(
    monkeypatch, default_user_password
):
    """A server nobody can sign in to only looks like it is running. The default
    user gets its configured password first, so that it counts."""
    from src import server

    import cognee.modules.users.methods as user_methods
    from cognee import base_config

    steps = []
    password_module = importlib.import_module(
        "cognee.modules.users.methods.set_default_user_password_if_unset"
    )

    async def get_default_user():
        steps.append("default user")

    async def set_default_user_password_if_unset():
        steps.append("password")

    async def someone_can_sign_in():
        steps.append("check")
        return can_sign_in

    monkeypatch.setattr(
        base_config,
        "get_base_config",
        lambda: SimpleNamespace(default_user_password=default_user_password),
    )
    monkeypatch.setattr(user_methods, "get_default_user", get_default_user)
    monkeypatch.setattr(
        password_module, "set_default_user_password_if_unset", set_default_user_password_if_unset
    )
    monkeypatch.setattr(server, "someone_can_sign_in", someone_can_sign_in)
    monkeypatch.setattr(server, "superusers_with_public_password", _no_public_password)
    monkeypatch.setattr(server, "default_user_with_unclaimed_memory", _no_unclaimed_memory)

    auth = SimpleNamespace(base_url="https://mcp.example.com", allow_registration=False)
    can_sign_in = False
    with pytest.raises(ValueError, match="Nobody can sign in.*DEFAULT_USER_PASSWORD"):
        await server._prepare_sign_in("0.0.0.0", auth)

    can_sign_in = True
    await server._prepare_sign_in("0.0.0.0", auth)

    provisioning = ["default user", "password"] if default_user_password else []
    assert steps == (provisioning + ["check"]) * 2


async def _no_public_password():
    return []


async def _no_unclaimed_memory(public_password_accounts):
    return None


@pytest.mark.asyncio
async def test_a_chosen_password_is_not_the_public_one(user_store):
    """Checked with cognee's real password hash, against an empty store, a
    superuser whose password the operator chose and one that has none."""
    from fastapi_users.password import PasswordHelper
    from src import oauth

    from cognee.modules.users.methods.create_user import NO_PASSWORD_SENTINEL

    assert await oauth.superusers_with_public_password() == []

    await user_store(
        email="default_user@example.com",
        password=PasswordHelper().hash("chosen-by-me"),
        is_superuser=True,
    )
    await user_store(
        email="no-password@example.com", password=NO_PASSWORD_SENTINEL, is_superuser=True
    )
    assert await oauth.superusers_with_public_password() == []


@pytest.mark.asyncio
async def test_every_superuser_with_the_public_default_password_is_found(user_store):
    """Databases from before SDK-549, and ones `cognee-cli -ui` ran on, give the
    default user the public password. That account keeps it, and its rights,
    when DEFAULT_USER_EMAIL later names another one: every superuser is checked."""
    from fastapi_users.password import PasswordHelper
    from src import oauth

    public = PasswordHelper().hash("default_password")
    await user_store(email="default_user@example.com", password=public, is_superuser=True)
    await user_store(email="earlier-default@example.com", password=public, is_superuser=True)
    # Not accounts anyone becomes a superuser with.
    await user_store(email="member@example.com", password=public)
    await user_store(email="left@example.com", password=public, is_superuser=True, is_active=False)

    assert sorted(await oauth.superusers_with_public_password()) == [
        "default_user@example.com",
        "earlier-default@example.com",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("host", "public_url", "starts"),
    [
        ("127.0.0.1", "http://localhost:8001", True),
        ("localhost", "http://localhost:8001", True),
        ("::1", "http://[::1]:8001", True),
        # Docker: the bind is 0.0.0.0 whatever MCP_BASE_URL says, and a
        # published port cannot be seen from inside the container.
        ("0.0.0.0", "http://localhost:8001", False),
        ("0.0.0.0", "http://127.0.0.1:8001", False),
        ("192.168.1.5", "http://localhost:8001", False),
        # Loopback bind behind a reverse proxy that serves other machines.
        ("127.0.0.1", "https://mcp.example.com", False),
    ],
)
async def test_the_public_default_password_stops_the_server_unless_only_this_machine_reaches_it(
    monkeypatch, caplog, host, public_url, starts
):
    """Reachable from other machines, anyone could sign in as that superuser:
    the Host/Origin guard admits any client that sends ``Host: localhost``.
    Only a loopback bind with a loopback address starts, and says why the
    password should change."""
    from src import server

    from cognee import base_config

    async def yes():
        return True

    async def earlier_default():
        return ["earlier-default@example.com"]

    monkeypatch.setattr(
        base_config, "get_base_config", lambda: SimpleNamespace(default_user_password=None)
    )
    monkeypatch.setattr(server, "someone_can_sign_in", yes)
    monkeypatch.setattr(server, "superusers_with_public_password", earlier_default)
    monkeypatch.setattr(server, "default_user_with_unclaimed_memory", _no_unclaimed_memory)
    auth = SimpleNamespace(base_url=public_url, allow_registration=False)

    if starts:
        await server._prepare_sign_in(host, auth)
        assert "public default password" in caplog.text
        assert "listens on this machine only" in caplog.text
        # The exception trusts the bind address, so it says what it assumes.
        assert "reverse proxy or a tunnel" in caplog.text
        output = caplog.text
    else:
        with pytest.raises(ValueError, match="public default password.*does not start") as error:
            await server._prepare_sign_in(host, auth)
        output = str(error.value)
    assert "earlier-default@example.com" not in output
    assert "default_password" not in output
    assert "PATCH /api/v1/users/me" in output
    assert "docker compose down -v" in output


@pytest.mark.asyncio
async def test_default_user_memory_is_unclaimed_until_somebody_chooses_its_password(
    user_store, monkeypatch
):
    """Before 1.0.0 every sse and http call ran as the default user, so its
    datasets are what an upgraded server holds. A fresh default user owns
    nothing, and one whose password somebody chose is signed in to as it is."""
    from fastapi_users.password import PasswordHelper
    from sqlalchemy import update
    from src import oauth

    from cognee.base_config import get_base_config
    from cognee.infrastructure.databases import relational
    from cognee.modules.data.models import Dataset
    from cognee.modules.users.methods.create_user import NO_PASSWORD_SENTINEL
    from cognee.modules.users.models import User

    default_email = "default_user@example.com"
    monkeypatch.setattr(get_base_config(), "default_user_email", None)

    async def set_password(hashed_password):
        async with relational.get_relational_engine().get_async_session() as session:
            await session.execute(
                update(User)
                .where(User.email == default_email)
                .values(hashed_password=hashed_password)
            )
            await session.commit()

    assert await oauth.default_user_with_unclaimed_memory([]) is None

    user_id = await user_store(
        email=default_email, password=NO_PASSWORD_SENTINEL, is_superuser=True
    )
    assert await oauth.default_user_with_unclaimed_memory([]) is None

    async with relational.get_relational_engine().get_async_session() as session:
        session.add(Dataset(name="mcp_memory", owner_id=user_id))
        await session.commit()
    assert await oauth.default_user_with_unclaimed_memory([]) == default_email

    await set_password(PasswordHelper().hash("default_password"))
    public = await oauth.superusers_with_public_password()
    assert await oauth.default_user_with_unclaimed_memory(public) == default_email

    await set_password(PasswordHelper().hash("chosen-by-me"))
    public = await oauth.superusers_with_public_password()
    assert await oauth.default_user_with_unclaimed_memory(public) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["absent", "empty", "unclaimed", "claimed"])
async def test_migration_notice_only_for_unclaimed_memory(
    cognee_auth, user_store, monkeypatch, state
):
    from src import server

    from cognee.base_config import get_base_config
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Dataset
    from cognee.modules.users.methods.create_user import NO_PASSWORD_SENTINEL

    email = "old-owner@example.com"
    monkeypatch.setattr(get_base_config(), "default_user_email", email)
    monkeypatch.setattr(get_base_config(), "default_user_password", None)
    # Without registration, startup leaves a missing default account alone.
    cognee_auth.allow_registration = state != "absent"
    owner = await user_store(
        email="another@example.com" if state == "absent" else email,
        password="hashed" if state in ("absent", "claimed") else NO_PASSWORD_SENTINEL,
    )
    if state != "empty":
        async with get_relational_engine().get_async_session() as session:
            session.add(Dataset(name="private_notes", owner_id=owner))
            await session.commit()

    await server._prepare_sign_in("127.0.0.1", cognee_auth)
    with _browser() as browser:
        _, _, login_id = _start_sign_in(browser)
        for method in ("login", "register", "api_key"):
            if method == "register" and not cognee_auth.allow_registration:
                continue
            page = browser.get("/oauth/login", params={"login": login_id, "method": method})
            assert page.status_code == 200
            expected = state == "unclaimed" and method != "api_key"
            assert ("Upgrading from an earlier version of Cognee?" in page.text) == expected
            assert (
                "uv run python migrations/migrate_default_user_data.py" in page.text
            ) == expected
            assert email not in page.text and "private_notes" not in page.text


@pytest.mark.asyncio
@pytest.mark.parametrize("can_sign_in", [True, False])
async def test_unclaimed_default_user_memory_is_pointed_at_the_migration(
    monkeypatch, caplog, can_sign_in
):
    """The server says where memory from before 1.0.0 is and how to sign in to
    it, also when it then refuses to start because nobody can sign in."""
    from src import server

    from cognee import base_config

    async def someone_can_sign_in():
        return can_sign_in

    async def unclaimed(public_password_accounts):
        return "default_user@example.com"

    monkeypatch.setattr(
        base_config, "get_base_config", lambda: SimpleNamespace(default_user_password=None)
    )
    monkeypatch.setattr(server, "someone_can_sign_in", someone_can_sign_in)
    monkeypatch.setattr(server, "superusers_with_public_password", _no_public_password)
    monkeypatch.setattr(server, "default_user_with_unclaimed_memory", unclaimed)
    auth = SimpleNamespace(base_url="http://localhost:8001", allow_registration=False)

    if can_sign_in:
        await server._prepare_sign_in("127.0.0.1", auth)
    else:
        with pytest.raises(ValueError, match="Nobody can sign in"):
            await server._prepare_sign_in("127.0.0.1", auth)

    assert "default_user@example.com" not in caplog.text
    assert "migrations/migrate_default_user_data.py" in caplog.text
    assert "Upgrading to v1.0.0" in caplog.text
    assert "http and sse transports only" in caplog.text


def test_an_api_mode_server_says_at_start_which_credential_it_passes_on():
    """`cognee-cli -ui` of an older cognee runs the newest image without the
    x-api-key scheme: its clients get 401, and the log names the way forward."""
    from src import server

    without_scheme = server._api_mode_sign_in_notice(None)
    assert "--api-auth-scheme x-api-key" in without_scheme
    assert "pip install -U cognee" in without_scheme

    with_scheme = server._api_mode_sign_in_notice("x-api-key")
    assert "X-Api-Key" in with_scheme
    assert "pip install" not in with_scheme


@pytest.mark.parametrize(
    ("transport", "method", "path"), [("http", "POST", "/mcp"), ("sse", "GET", "/sse")]
)
def test_public_address_passes_the_host_guard_with_its_own_scheme(
    provider, monkeypatch, transport, method, path
):
    """The login form is posted by a browser on the public address. Behind a
    TLS proxy the app sees plain http, so the https origin is not its own and
    has to be admitted by name, without a second setting."""
    from src import server

    with TestClient(server._build_http_app(transport, "0.0.0.0"), base_url=BASE_URL) as client:

        def status(**headers):
            return client.request(method, path, headers={**ACCEPT, **headers}).status_code

        assert status(Host="mcp.example.com") == 421
        assert status(Origin="https://mcp.example.com") == 403

    monkeypatch.setenv("MCP_BASE_URL", "https://mcp.example.com")

    with TestClient(server._build_http_app(transport, "0.0.0.0"), base_url=BASE_URL) as client:
        # 401: past the guard, stopped by authentication.
        assert status(Host="mcp.example.com", Origin="https://mcp.example.com") == 401
        assert status(Host="mcp.example.com", Origin="https://attacker.example") == 403
        assert status(Host="attacker.example") == 421


# ── What the sign-in state on disk gives away ───────────────────────────────


def test_a_pending_login_is_not_stored_under_its_id(http, tmp_path):
    """The id in the login link claims the sign-in: a reader of the directory
    must not be able to post the form for someone else's login."""
    _, _, login_id = _start_sign_in(http)

    stored = list((tmp_path / "oauth").rglob("*"))
    names = " ".join(path.name for path in stored)
    contents = "".join(path.read_text() for path in stored if path.is_file())

    for spelling in (login_id, login_id.replace("-", "_")):
        assert spelling not in names
        assert spelling not in contents


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_sign_in_state_is_readable_by_the_servers_user_only(tmp_path):
    from src import oauth

    existing = tmp_path / "oauth"
    existing.mkdir(mode=0o755)

    oauth.CogneeOAuthProvider(base_url=BASE_URL, storage_directory=existing)

    assert stat.S_IMODE(existing.stat().st_mode) == 0o700


# ── The OAuth checks a client relies on ─────────────────────────────────────


def test_an_expired_access_token_is_refused(http, monkeypatch):
    _, tokens = _sign_in(http)
    now = time.time()

    monkeypatch.setattr(time, "time", lambda: now + 2 * 3600)

    assert _mcp(http, tokens["access_token"], "tools/list").status_code == 401


def test_a_code_is_redeemed_only_by_its_client_at_its_redirect_address(http):
    client_id, verifier, login_id = _start_sign_in(http)
    redirect = http.post(
        "/oauth/login",
        data={"login": login_id, "email": "alice@example.com", "password": "pw-alice"},
    )
    code = parse_qs(urlsplit(redirect.headers["location"]).query)["code"][0]
    other_client_id, _, _ = _start_sign_in(http)

    def redeem(client, redirect_uri):
        return http.post(
            "/token",
            data={
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": redirect_uri,
                "client_id": client,
                "code_verifier": verifier,
            },
        )

    assert redeem(other_client_id, REDIRECT_URI).status_code in (400, 401)
    assert redeem(client_id, "http://127.0.0.1:9999/other").status_code in (400, 401)


def test_authorize_does_not_send_the_browser_to_an_unregistered_address(http):
    registration = http.post(
        "/register",
        json={
            "client_name": "Test Client",
            "redirect_uris": [REDIRECT_URI],
            "token_endpoint_auth_method": "none",
        },
    ).json()

    response = http.get(
        "/authorize",
        params={
            "response_type": "code",
            "client_id": registration["client_id"],
            "redirect_uri": "https://evil.example/cb",
            "code_challenge": "c" * 43,
            "code_challenge_method": "S256",
            "state": "s",
        },
    )

    assert response.status_code == 400
    assert "evil.example" not in response.headers.get("location", "")


def test_a_refresh_token_works_only_for_its_client(http):
    _, tokens = _sign_in(http)
    other_client_id, _, _ = _start_sign_in(http)

    renewed = http.post(
        "/token",
        data={
            "grant_type": "refresh_token",
            "refresh_token": tokens["refresh_token"],
            "client_id": other_client_id,
        },
    )

    assert renewed.status_code in (400, 401)


def test_renewals_end_at_the_maximum_lifetime(http, provider, monkeypatch):
    """A renewal near the end of a login gets a refresh token that ends with it."""
    provider.refresh_token_max_lifetime = 120
    client_id, tokens = _sign_in(http)
    started = time.time()

    def renew(refresh_token):
        return http.post(
            "/token",
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": client_id,
            },
        )

    monkeypatch.setattr(time, "time", lambda: started + 60)
    renewed = renew(tokens["refresh_token"])
    assert renewed.status_code == 200, renewed.text

    monkeypatch.setattr(time, "time", lambda: started + 125)
    assert renew(renewed.json()["refresh_token"]).status_code in (400, 401)


# ── Accounts and API keys as cognee stores them ─────────────────────────────


@pytest.mark.asyncio
async def test_api_keys_and_account_state_are_read_from_cognees_tables(user_store, monkeypatch):
    """The sign-in stubs elsewhere stand in for these lookups; here they run."""
    from sqlalchemy import delete
    from src import oauth

    from cognee.infrastructure.databases import relational
    from cognee.modules.users import get_user_manager
    from cognee.modules.users.models import User

    monkeypatch.setattr(get_user_manager, "get_relational_engine", relational.get_relational_engine)
    active = await user_store(password="hashed", api_key="active-key")
    deactivated = await user_store(password="hashed", is_active=False, api_key="deactivated-key")
    deleted = await user_store(password="hashed", api_key="deleted-key")
    async with relational.get_relational_engine().get_async_session() as session:
        await session.execute(delete(User).where(User.id == deleted))
        await session.commit()

    assert await oauth._user_id_for_api_key("active-key") == str(active)
    assert await oauth._user_id_for_api_key("deactivated-key") is None
    assert await oauth._user_id_for_api_key("deleted-key") is None
    assert await oauth._user_id_for_api_key("unknown-key") is None

    assert await oauth._user_is_active(str(active))
    assert not await oauth._user_is_active(str(deactivated))
    assert not await oauth._user_is_active(str(deleted))


# ── One caller never acts in another's place ────────────────────────────────


def test_a_caller_cannot_use_another_callers_http_session(http):
    initialize = _mcp(http, "alice-api-key", "initialize", INITIALIZE)

    stolen = _mcp(
        http, "bob-api-key", "tools/list", {}, session_id=initialize.headers["mcp-session-id"]
    )

    assert stolen.status_code == 404


@contextmanager
def _served(app):
    """Run ``app`` on a real server: sse streams do not fit the test client."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "the test server did not start"
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(10)


def test_sse_messages_need_a_token_and_the_sessions_own_caller(provider):
    from src import server

    async def post_as(base_url, intruder):
        async with httpx.AsyncClient(base_url=base_url) as client:
            headers = {"Authorization": "Bearer alice-api-key"}
            async with client.stream("GET", "/sse", headers=headers) as stream:
                async for line in stream.aiter_lines():
                    if line.startswith("data:"):
                        endpoint = line[5:].strip()
                        break
                message = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": INITIALIZE}
                intruder_headers = {"Authorization": f"Bearer {intruder}"} if intruder else {}
                return (
                    await client.post(endpoint, json=message, headers=intruder_headers)
                ).status_code

    with _served(server._build_http_app("sse", "127.0.0.1")) as base_url:
        assert asyncio.run(post_as(base_url, None)) == 401
        assert asyncio.run(post_as(base_url, "bob-api-key")) == 404


@pytest.mark.parametrize("transport", ["sse", "http"])
def test_a_tool_call_and_its_background_work_run_as_the_caller(provider, monkeypatch, transport):
    from fastmcp import Client
    from fastmcp.client.transports import SSETransport, StreamableHttpTransport
    from src import server

    recording = CallerRecordingClient()
    monkeypatch.setattr(server, "cognee_client", recording)

    async def call(base_url):
        transport_class = SSETransport if transport == "sse" else StreamableHttpTransport
        path = "/sse" if transport == "sse" else "/mcp"
        headers = {"Authorization": "Bearer bob-api-key"}
        async with Client(transport_class(base_url + path, headers=headers)) as client:
            await client.call_tool("remember", {"data": "b", "dataset_name": "d"})
            await client.call_tool(
                "remember", {"data": "b", "dataset_name": "d", "background": True}
            )
            while len(recording.subjects) < 2:
                await asyncio.sleep(0.01)

    with _served(server._build_http_app(transport, "127.0.0.1")) as base_url:
        asyncio.run(asyncio.wait_for(call(base_url), 20))

    assert recording.subjects == [BOB, BOB]


class FailingLaterClient:
    """A background remember that waits to be released, then fails naming its data."""

    use_api = False

    def __init__(self):
        self.release = asyncio.Event()

    async def remember(self, **kwargs):
        await self.release.wait()
        raise RuntimeError(f"could not read {kwargs['data']}")

    async def list_datasets(self, **kwargs):
        return []


def test_queued_work_and_its_errors_are_shown_to_their_caller_only(http, monkeypatch):
    """Dataset names repeat across users: another caller's queued remember and
    its error must not show up under the same name."""
    from src import server

    failing = FailingLaterClient()
    monkeypatch.setattr(server, "cognee_client", failing)
    monkeypatch.setattr(server, "_task_errors", {})

    def status(token):
        return _call_tool(http, token, "cognify_status", {"dataset_name": "notes"})

    _call_tool(
        http,
        "alice-api-key",
        "remember",
        {"data": "alice-secret.pdf", "dataset_name": "notes", "background": True},
    )
    assert "queued" in status("alice-api-key")
    assert "queued" not in status("bob-api-key")

    http.portal.call(failing.release.set)
    deadline = time.monotonic() + 5
    while server._background_task_datasets:
        assert time.monotonic() < deadline, "the background remember did not finish"
        http.portal.call(asyncio.sleep, 0.01)

    assert "alice-secret.pdf" in status("alice-api-key")
    assert "alice-secret.pdf" not in status("bob-api-key")
