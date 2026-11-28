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
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import httpx
import pytest
from fastmcp.server.auth import AccessToken
from pwdlib.exceptions import UnknownHashError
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

    async def user_id_for_password(email, password):
        return {("alice@example.com", "pw-alice"): ALICE}.get((email, password))

    async def user_id_for_api_key(api_key):
        return {"bob-api-key": BOB}.get(api_key)

    async def user_is_active(user_id):
        return user_id not in DEACTIVATED

    DEACTIVATED.clear()
    monkeypatch.setattr(oauth, "_user_id_for_password", user_id_for_password)
    monkeypatch.setattr(oauth, "_user_id_for_api_key", user_id_for_api_key)
    monkeypatch.setattr(oauth, "_user_is_active", user_is_active)
    for name in ("MCP_BASE_URL", "MCP_ALLOWED_HOSTS", "MCP_DISABLE_DNS_REBINDING_PROTECTION"):
        monkeypatch.delenv(name, raising=False)

    provider = oauth.CogneeOAuthProvider(base_url=BASE_URL, storage_directory=tmp_path / "oauth")
    monkeypatch.setattr(server.mcp, "auth", provider)
    return provider


@pytest.fixture
def http(provider):
    from src import server

    with TestClient(
        server._build_http_app("http", "127.0.0.1"), base_url=BASE_URL, follow_redirects=False
    ) as client:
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


def _start_sign_in(http, client_name="Test Client"):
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
    login_url = urlsplit(authorize.headers["location"])
    assert login_url.path == "/oauth/login"
    return client_id, verifier, parse_qs(login_url.query)["login"][0]


def _sign_in(http):
    """Complete a sign-in as alice; returns (client_id, token response)."""
    client_id, verifier, login_id = _start_sign_in(http)
    redirect = http.post(
        "/oauth/login",
        data={"login": login_id, "email": "alice@example.com", "password": "pw-alice"},
    )
    assert redirect.status_code == 302, redirect.text
    query = parse_qs(urlsplit(redirect.headers["location"]).query)
    assert redirect.headers["location"].startswith(REDIRECT_URI)
    assert query["state"] == ["client-state"]
    token_form = {
        "grant_type": "authorization_code",
        "code": query["code"][0],
        "redirect_uri": REDIRECT_URI,
        "client_id": client_id,
        "code_verifier": verifier,
    }
    tokens = http.post("/token", data=token_form)
    assert tokens.status_code == 200, tokens.text
    # The code is spent: a second exchange gets nothing.
    assert http.post("/token", data=token_form).status_code == 401
    return client_id, tokens.json()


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


def _call_tool(http, token, name, arguments):
    initialize = _mcp(
        http,
        token,
        "initialize",
        {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    )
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


def test_sign_in_removes_expired_entries_from_disk(http, provider, tmp_path):
    """Nothing reads an expired code or token again, so nothing else removes it."""

    def files():
        return {p.name for p in (tmp_path / "oauth").rglob("*") if p.is_file()}

    http.portal.call(
        lambda: provider._store.put("stale", {"a": 1}, collection="access_tokens", ttl=0.01)
    )
    before = files()
    http.portal.call(asyncio.sleep, 0.05)

    _sign_in(http)

    assert before - files(), "the expired entry is still on disk"


def test_revoking_the_refresh_token_ends_the_login(http):
    client_id, tokens = _sign_in(http)

    revoked = http.post(
        "/revoke",
        data={"token": tokens["refresh_token"], "client_id": client_id, "client_secret": ""},
    )

    assert revoked.status_code == 200, revoked.text
    assert _mcp(http, tokens["access_token"], "tools/list").status_code == 401


def test_stored_tokens_are_not_readable_from_disk(http, tmp_path):
    _, tokens = _sign_in(http)

    stored = "".join(path.read_text() for path in (tmp_path / "oauth").rglob("*") if path.is_file())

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


class FakePasswordHelper:
    """Verifies against a stored "hash:<password>" and records where it ran."""

    def __init__(self):
        self.threads = []

    def hash(self, password):
        self.threads.append(threading.get_ident())
        return f"hash:{password}"

    def verify_and_update(self, password, hashed_password):
        self.threads.append(threading.get_ident())
        if not hashed_password.startswith(("hash:", "old:")):
            raise UnknownHashError(hashed_password)
        stored = hashed_password.split(":", 1)[1]
        rehashed = f"hash:{password}" if hashed_password.startswith("old:") else None
        return password == stored, rehashed


@pytest.mark.asyncio
async def test_password_check_runs_off_the_event_loop(monkeypatch):
    """The login page is open to anyone who can reach the server, and hashing is
    slow by design: on the event loop each attempt would stall every request."""
    from src import oauth

    from cognee.infrastructure.databases import relational

    # import_module: the package re-exports functions under these module names.
    get_user_db = importlib.import_module("cognee.modules.users.get_user_db")
    get_user_manager = importlib.import_module("cognee.modules.users.get_user_manager")
    helper = FakePasswordHelper()
    users = {
        "alice@example.com": SimpleNamespace(id=ALICE, hashed_password="hash:pw", is_active=True),
        "old@example.com": SimpleNamespace(id=BOB, hashed_password="old:pw", is_active=True),
        "gone@example.com": SimpleNamespace(id=BOB, hashed_password="hash:pw", is_active=False),
        "nopw@example.com": SimpleNamespace(id=BOB, hashed_password="!", is_active=True),
    }
    updates = []

    class UserDb:
        async def get_by_email(self, email):
            return users.get(email)

        async def update(self, user, values):
            updates.append((user.id, values))

    @asynccontextmanager
    async def session():
        yield object()

    @asynccontextmanager
    async def user_db_context(session):
        yield UserDb()

    @asynccontextmanager
    async def user_manager_context(user_db):
        yield SimpleNamespace(password_helper=helper)

    monkeypatch.setattr(
        relational, "get_relational_engine", lambda: SimpleNamespace(get_async_session=session)
    )
    monkeypatch.setattr(get_user_db, "get_user_db_context", user_db_context)
    monkeypatch.setattr(get_user_manager, "get_user_manager_context", user_manager_context)

    assert await oauth._user_id_for_password("alice@example.com", "pw") == ALICE
    assert await oauth._user_id_for_password("alice@example.com", "wrong") is None
    assert await oauth._user_id_for_password("gone@example.com", "pw") is None
    assert await oauth._user_id_for_password("nopw@example.com", "pw") is None
    # An unknown email costs a hash too, so the delay does not reveal accounts.
    assert await oauth._user_id_for_password("nobody@example.com", "pw") is None
    assert len(helper.threads) == 5
    assert threading.get_ident() not in helper.threads

    # A hash in an outdated format is upgraded on a successful login, as cognee does.
    assert await oauth._user_id_for_password("old@example.com", "pw") == BOB
    assert updates == [(BOB, {"hashed_password": "hash:pw"})]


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


class OperationRecordingCognee:
    """Stands in for the cognee module and records the arguments of each operation."""

    def __init__(self):
        self.calls = {}
        for name in ("add", "cognify", "search", "remember", "recall", "forget", "improve"):
            setattr(self, name, self._operation(name))

    def _operation(self, name):
        async def operation(*args, **kwargs):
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


@pytest.mark.asyncio
async def test_every_direct_operation_runs_as_the_caller(monkeypatch):
    """A cognee operation called without ``user`` acts as the default user, a
    superuser: every one the client makes for a network caller names the caller."""
    from src import caller
    from src.cognee_client import CogneeClient

    import cognee.modules.users.methods as user_methods

    async def get_user(user_id):
        return SimpleNamespace(id=user_id)

    monkeypatch.setattr(user_methods, "get_user", get_user)
    client = CogneeClient()
    client.cognee = OperationRecordingCognee()

    # stdio: no user is named, cognee resolves the default user as before.
    await _run_every_direct_operation(client)
    assert [name for name, kwargs in client.cognee.calls.items() if "user" in kwargs] == []

    client.cognee = OperationRecordingCognee()
    reset = caller._caller_token.set(
        AccessToken(token="t", client_id="c", scopes=[], subject=ALICE)
    )
    try:
        await _run_every_direct_operation(client)
    finally:
        caller._caller_token.reset(reset)

    assert {name: str(kwargs["user"].id) for name, kwargs in client.cognee.calls.items()} == {
        name: ALICE
        for name in ("add", "cognify", "search", "remember", "recall", "forget", "improve")
    }


# ── API mode ────────────────────────────────────────────────────────────────


def _api_client(handler, **kwargs):
    from src.cognee_client import CogneeClient

    client = CogneeClient(api_url="http://api.test", api_token="server-token", **kwargs)
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


@pytest.mark.asyncio
async def test_api_mode_asks_the_api_whose_credential_it_is():
    from src.api_auth import ApiCredentialVerifier

    seen = []
    owners = {"Bearer alice-key": "alice@example.com", "Bearer bob-key": "bob@example.com"}

    def handler(request):
        seen.append((request.url.path, request.headers.get("authorization")))
        email = owners.get(request.headers["authorization"])
        return httpx.Response(200, json={"email": email}) if email else httpx.Response(401)

    verifier = ApiCredentialVerifier(_api_client(handler))

    alice = await verifier.verify_token("alice-key")
    bob = await verifier.verify_token("bob-key")

    # Two users are two principals: the transport binds a session to the
    # subject, and per-caller state is kept under it, not under the credential.
    assert (alice.subject, bob.subject) == ("alice@example.com", "bob@example.com")
    assert await verifier.verify_token("bad") is None
    # Asked with the caller's credential, never the server's own token.
    assert seen == [
        ("/api/v1/auth/me", "Bearer alice-key"),
        ("/api/v1/auth/me", "Bearer bob-key"),
        ("/api/v1/auth/me", "Bearer bad"),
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
            return httpx.Response(200, json={"email": "anyone@example.com"})
        return httpx.Response(status, headers={"location": "http://api.test/elsewhere"})

    client = _api_client(handler)

    with pytest.raises(httpx.HTTPStatusError):
        await client.get_credential_owner("anything")
    assert followed == ["/api/v1/auth/me"]


@pytest.mark.asyncio
async def test_api_mode_is_refused_against_an_api_without_authentication():
    """Such an API answers every request as its default user, whatever the
    credential, so any bearer string would pass as that user."""
    seen = []

    def open_api(request):
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"email": "default_user@example.com"})

    with pytest.raises(ValueError, match="carry no credential"):
        await _api_client(open_api).require_api_authentication()
    # Asked with no credential at all, not with the server's own token.
    assert seen == [None]

    await _api_client(lambda request: httpx.Response(401)).require_api_authentication()

    with pytest.raises(httpx.HTTPStatusError):
        await _api_client(lambda request: httpx.Response(503)).require_api_authentication()


@pytest.mark.asyncio
async def test_network_start_in_api_mode_checks_the_api_first(monkeypatch):
    from src import server

    class OpenApiClient:
        use_api = True

        def __init__(self, **kwargs):
            pass

        async def require_api_authentication(self):
            raise ValueError("answers requests that carry no credential")

    monkeypatch.setattr(server, "CogneeClient", OpenApiClient)
    # main() also selects the tool mode, which would outlive this test.
    monkeypatch.setattr(server, "apply_tool_mode", lambda mode: None)
    monkeypatch.setattr(server.mcp, "auth", None)
    monkeypatch.delenv("COGNEE_SERVICE_URL", raising=False)
    monkeypatch.setattr(
        "sys.argv", ["cognee-mcp", "--transport", "http", "--api-url", "http://api.test"]
    )

    with pytest.raises(ValueError, match="carry no credential"):
        await asyncio.create_task(server.main())
    assert server.mcp.auth is None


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
    assert str(auth.base_url).rstrip("/") == "http://127.0.0.1:8000"
    assert (tmp_path / "mcp_oauth").is_dir()


def test_public_address_is_the_bind_only_on_loopback(monkeypatch):
    from src import server

    monkeypatch.delenv("MCP_BASE_URL", raising=False)
    assert server._public_base_url("127.0.0.1", 8000) == "http://127.0.0.1:8000"
    assert server._public_base_url("localhost", 9000) == "http://localhost:9000"
    assert server._public_base_url("::1", 8000) == "http://[::1]:8000"
    # Docker's bind: the published address is not knowable from inside.
    with pytest.raises(ValueError, match="MCP_BASE_URL"):
        server._public_base_url("0.0.0.0", 8000)

    monkeypatch.setenv("MCP_BASE_URL", "https://mcp.example.com/")
    assert server._public_base_url("0.0.0.0", 8000) == "https://mcp.example.com"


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
