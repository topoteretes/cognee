"""Sign-in for the sse / streamable http transports in direct mode.

The MCP server is its own OAuth authorization server, on FastMCP's
``OAuthProvider``: FastMCP serves the discovery, registration, ``/authorize``,
``/token`` and ``/revoke`` endpoints and rejects a request without a valid
bearer token before any tool runs. This module supplies what is cognee's:

- the login page, which delegates registration and sign-in to the Cognee API;
- the storage of registered clients, authorization codes and tokens;
- the lookup of a bearer token, which is either an access token issued here or
  one of the user's cognee API keys (for clients that cannot open a browser).

Tokens, authorization codes and pending login ids are random strings, and only
their SHA-256 is stored, so neither the files nor their names hold anything a
reader could present. Registered clients are stored as they registered, secret
included, so the directory is readable by the server's own user only. State
lives in files under cognee's system directory, not in cognee's relational
database: the MCP server is pinned to a released cognee and cannot add tables
to it.
"""

import asyncio
import hashlib
import html
import os
import secrets
import time
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

import httpx
from fastmcp.server.auth import AccessToken, OAuthProvider
from fastmcp.server.auth.redirect_validation import validate_redirect_uri
from key_value.aio.stores.filetree import (
    FileTreeStore,
    FileTreeV1CollectionSanitizationStrategy,
    FileTreeV1KeySanitizationStrategy,
)
from mcp.server.auth.provider import (
    AuthorizationCode,
    AuthorizationParams,
    AuthorizeError,
    RefreshToken,
    RegistrationError,
    TokenError,
    construct_redirect_uri,
)
from mcp.server.auth.settings import ClientRegistrationOptions, RevocationOptions
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from mcp.shared.auth_utils import check_resource_allowed
from pwdlib.exceptions import UnknownHashError
from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse
from starlette.routing import Route

try:
    from .cognee_client import get_api_user_id
    from .login_page import render as _page
    from .login_page import render_form
except ImportError:
    from cognee_client import get_api_user_id
    from login_page import render as _page
    from login_page import render_form

from cognee.modules.users.authentication.refresh_token import (
    get_refresh_token_lifetime,
    get_refresh_token_max_lifetime,
)
from cognee.shared.logging_utils import get_logger

logger = get_logger()

LOGIN_PATH = "/oauth/login"

# OAuth 2.1 wants authorization codes short-lived; the code is exchanged by the
# client within seconds of the redirect.
AUTHORIZATION_CODE_LIFETIME_SECONDS = 300
# How long the login page waits for the user to type their password.
PENDING_LOGIN_LIFETIME_SECONDS = 600

# The default user's password before SDK-549, and the one `cognee-cli -ui`
# still gives a password-less default user: it is public knowledge.
PUBLIC_DEFAULT_PASSWORD = "default_password"

# How often entries that expired unread are removed from the sign-in state.
CULL_INTERVAL_SECONDS = 3600

_CLIENTS = "clients"
_PENDING_LOGINS = "pending_logins"
_CODES = "authorization_codes"
_ACCESS_TOKENS = "access_tokens"
_REFRESH_TOKENS = "refresh_tokens"
# One entry per sign-in, naming its current refresh token, so the whole login
# can be ended from any token that ever belonged to it.
_GRANTS = "grants"
_SPENT_REFRESH_TOKENS = "spent_refresh_tokens"


def _allowed_redirect_uris() -> list[str] | None:
    """The patterns of ``MCP_ALLOWED_REDIRECT_URIS``, or None when it is unset.

    Comma-separated, in FastMCP's pattern syntax: ``http://localhost:*`` for
    any port and path, ``https://claude.ai/api/mcp/auth_callback`` for that
    address only.
    """
    patterns = [
        pattern.strip()
        for pattern in os.getenv("MCP_ALLOWED_REDIRECT_URIS", "").split(",")
        if pattern.strip()
    ]
    return patterns or None


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _login_api_url() -> str | None:
    """Read the operator's trusted login destination once, before serving requests."""
    value = os.getenv("MCP_AUTH_API_URL")
    if value is None:
        return None
    url = httpx.URL(value.strip().rstrip("/"))
    # Compose connects to its API service over its private network.
    local = url.host in ("localhost", "127.0.0.1", "::1") or url == "http://cognee:8000"
    if (
        not url.host
        or url.userinfo
        or url.query
        or url.fragment
        or not (url.scheme == "https" or (local and url.scheme == "http"))
    ):
        raise ValueError(
            "MCP_AUTH_API_URL must be an HTTPS API base URL without credentials, query or "
            "fragment. HTTP is allowed on loopback and for the Compose service http://cognee:8000."
        )
    return str(url)


class _LoginCode(AuthorizationCode):
    """A key-backed sign-in must stop working when that particular key is deleted."""

    api_key_id: str | None = None


async def _user_is_active(user_id: str, api_key_id: str | None = None) -> bool:
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.users.models import User
    from cognee.modules.users.models.UserApiKey import UserApiKey

    query = select(User.is_active).where(User.id == UUID(user_id))
    if api_key_id is not None:
        query = query.join(UserApiKey, UserApiKey.user_id == User.id).where(
            UserApiKey.id == UUID(api_key_id)
        )
    async with get_relational_engine().get_async_session() as session:
        return bool(await session.scalar(query))


async def _api_key_id(user_id: str, api_key: str) -> str | None:
    """Keep only the key's database ID so subsequent requests can check revocation."""
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.users.api_key.hash_api_key import prepare_api_key
    from cognee.modules.users.models.UserApiKey import UserApiKey

    prepared = await asyncio.to_thread(prepare_api_key, api_key)
    async with get_relational_engine().get_async_session() as session:
        key_id = await session.scalar(
            select(UserApiKey.id).where(
                UserApiKey.user_id == UUID(user_id), UserApiKey.api_key == prepared
            )
        )
        return str(key_id) if key_id else None


async def someone_can_sign_in() -> bool:
    """Whether any account could authenticate: by password or by API key.

    The default user is created without a password, so a fresh direct-mode
    server has nobody who could sign in until ``DEFAULT_USER_PASSWORD`` gives
    it one, or another account or an API key exists.
    """
    from sqlalchemy import exists, select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.users.methods.create_user import NO_PASSWORD_SENTINEL
    from cognee.modules.users.models import User
    from cognee.modules.users.models.UserApiKey import UserApiKey

    has_password = exists().where(
        User.is_active.is_(True), User.hashed_password != NO_PASSWORD_SENTINEL
    )
    has_api_key = exists().where(UserApiKey.user_id == User.id, User.is_active.is_(True))
    async with get_relational_engine().get_async_session() as session:
        return bool((await session.execute(select(has_password | has_api_key))).scalar())


async def superusers_with_public_password() -> list[str]:
    """The emails of the active superusers who sign in with ``PUBLIC_DEFAULT_PASSWORD``.

    Every superuser is checked, not only the configured default user: the
    default email may have changed since an earlier run created its account,
    and that account keeps its password and its rights. Such a password is
    never replaced from ``DEFAULT_USER_PASSWORD`` once stored, so it stays
    until the operator changes it through the API.
    """
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.users.get_user_db import get_user_db_context
    from cognee.modules.users.get_user_manager import get_user_manager_context
    from cognee.modules.users.models import User

    async with (
        get_relational_engine().get_async_session() as session,
        get_user_db_context(session) as user_db,
        get_user_manager_context(user_db) as user_manager,
    ):
        password_helper = user_manager.password_helper
        superusers = (
            await session.execute(
                select(User.email, User.hashed_password).where(
                    User.is_active.is_(True), User.is_superuser.is_(True)
                )
            )
        ).all()

    emails = []
    for email, hashed_password in superusers:
        try:
            # Keep the startup check off the event loop.
            verified, _ = await asyncio.to_thread(
                password_helper.verify_and_update, PUBLIC_DEFAULT_PASSWORD, hashed_password
            )
        except UnknownHashError:
            # No password at all: nobody signs in as this account.
            continue
        if verified:
            emails.append(email)
    return emails


async def default_user_with_unclaimed_memory(public_password_accounts: list[str]) -> str | None:
    """The default user's email, when it owns datasets and nobody chose its password.

    Before cognee-mcp 1.0.0 the sse and http transports ran every call as the
    default user, so the memory stored through them belongs to that account. It
    is unclaimed while the account has no password, or the public one
    (``public_password_accounts``): nobody signs in to it as themselves, and an
    account created on the sign-in page sees none of its memory. The account is
    looked up, never created.
    """
    from sqlalchemy import exists, select

    from cognee.base_config import get_base_config
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Dataset
    from cognee.modules.users.methods.create_default_user import DEFAULT_USER_EMAIL
    from cognee.modules.users.methods.create_user import NO_PASSWORD_SENTINEL
    from cognee.modules.users.models import User

    email = get_base_config().default_user_email or DEFAULT_USER_EMAIL
    owns_datasets = exists().where(Dataset.owner_id == User.id)
    async with get_relational_engine().get_async_session() as session:
        hashed_password = await session.scalar(
            select(User.hashed_password).where(User.email == email, owns_datasets)
        )
    if hashed_password == NO_PASSWORD_SENTINEL or (
        hashed_password is not None and email in public_password_accounts
    ):
        return email
    return None


async def _user_id_for_api_key(api_key: str) -> str | None:
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.users.get_user_db import get_user_db_context
    from cognee.modules.users.get_user_manager import get_user_manager_context

    async with (
        get_relational_engine().get_async_session() as session,
        get_user_db_context(session) as user_db,
        get_user_manager_context(user_db) as user_manager,
    ):
        user = await user_manager.get_by_token(api_key)
    return str(user.id) if user and user.is_active else None


class CogneeOAuthProvider(OAuthProvider):
    """OAuth authorization server whose accounts are cognee's users."""

    def __init__(self, *, base_url: str, storage_directory: Path, allow_registration: bool = True):
        super().__init__(
            base_url=base_url,
            client_registration_options=ClientRegistrationOptions(enabled=True),
            revocation_options=RevocationOptions(enabled=True),
        )
        # The lifetimes the cognee API gives a browser login, read the way the
        # API reads them, so one deployment has one policy.
        self.access_token_lifetime = int(os.getenv("JWT_LIFETIME_SECONDS", "3600"))
        self.refresh_token_lifetime = int(get_refresh_token_lifetime().total_seconds())
        self.refresh_token_max_lifetime = int(get_refresh_token_max_lifetime().total_seconds())
        # None accepts any address a browser navigates to, as MCP clients
        # expect of a server they register with themselves.
        self.allowed_redirect_uris = _allowed_redirect_uris()
        self._login_api_url = _login_api_url()
        self.allow_registration = allow_registration
        self.has_unclaimed_memory = False
        storage_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Also when it already existed: other users of the machine must not
        # list or read the sign-in state.
        storage_directory.chmod(0o700)
        self._store = FileTreeStore(
            data_directory=storage_directory,
            key_sanitization_strategy=FileTreeV1KeySanitizationStrategy(storage_directory),
            collection_sanitization_strategy=FileTreeV1CollectionSanitizationStrategy(
                storage_directory
            ),
        )

    # ── Housekeeping ─────────────────────────────────────────────────────────

    async def remove_expired_entries(self, interval: float = CULL_INTERVAL_SECONDS) -> None:
        """Remove what expired unread, now and then every ``interval`` seconds.

        Nothing else removes it: the pending login nobody completed, the code
        of a client that never came back, the tokens of a login nobody renewed.
        Anyone who reaches the server can create the first of these, so they
        are removed on a timer and not while a user waits for a sign-in.
        Registered clients do not expire and are kept.
        """
        while True:
            try:
                await self._store.cull()
            except Exception as error:  # noqa: BLE001 - one failed round must not end the timer
                logger.warning("MCP sign-in: removing expired entries failed: %s", error)
            await asyncio.sleep(interval)

    # ── Clients ──────────────────────────────────────────────────────────────

    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        stored = await self._store.get(client_id, collection=_CLIENTS)
        if not stored:
            return None
        client = OAuthClientInformationFull.model_validate(stored)
        # Also for a client that registered before MCP_ALLOWED_REDIRECT_URIS
        # was set: the setting says where this server sends a browser.
        if not all(
            validate_redirect_uri(str(redirect_uri), self.allowed_redirect_uris)
            for redirect_uri in client.redirect_uris or []
        ):
            return None
        return client

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        """Store a client that registered itself.

        The login page names the address the user is sent back to, so that a
        client which is not theirs can be told apart. An address with user
        information (``https://claude.ai@evil.example/``) would show a host it
        does not go to, and a script or ``file:`` scheme would run or open
        instead of navigating.

        With ``MCP_ALLOWED_REDIRECT_URIS`` set, only a client whose every
        address matches one of its patterns registers. A client that cannot
        register cannot start a sign-in, so the server then redirects a browser
        to those addresses only.
        """
        for redirect_uri in client_info.redirect_uris or []:
            if "@" in urlsplit(str(redirect_uri)).netloc or not validate_redirect_uri(
                str(redirect_uri), None
            ):
                raise RegistrationError(
                    error="invalid_redirect_uri",
                    error_description=(
                        f"{redirect_uri} is not accepted as a redirect address: it may not "
                        "carry user information or use a script or file scheme."
                    ),
                )
            if not validate_redirect_uri(str(redirect_uri), self.allowed_redirect_uris):
                raise RegistrationError(
                    error="invalid_redirect_uri",
                    error_description=(
                        f"{redirect_uri} is not a redirect address this server accepts: "
                        "it matches none of the patterns in MCP_ALLOWED_REDIRECT_URIS."
                    ),
                )
        await self._store.put(
            client_info.client_id,
            client_info.model_dump(mode="json"),
            collection=_CLIENTS,
        )

    # ── Login ────────────────────────────────────────────────────────────────

    async def authorize(
        self, client: OAuthClientInformationFull, params: AuthorizationParams
    ) -> str:
        """Park the authorization request and send the browser to the login page."""
        # RFC 8707: a client names the server its token is for. A token asked
        # for another server is not issued here.
        if params.resource is not None and not check_resource_allowed(
            requested_resource=params.resource, configured_resource=str(self.base_url)
        ):
            raise AuthorizeError(
                error="invalid_target",
                error_description=(
                    f"This server issues tokens for {self.base_url} only, not for "
                    f"{params.resource}. Connect to the server at the address in MCP_BASE_URL."
                ),
            )
        login_id = secrets.token_urlsafe(32)
        # Stored under its hash: the id in the login link is what claims the sign-in.
        await self._store.put(
            _hash(login_id),
            {
                "client_id": client.client_id,
                "client_name": client.client_name,
                "params": params.model_dump(mode="json"),
            },
            collection=_PENDING_LOGINS,
            ttl=PENDING_LOGIN_LIFETIME_SECONDS,
        )
        return construct_redirect_uri(self._login_url, login=login_id)

    @property
    def _login_url(self) -> str:
        """The login page at the public address, including any path behind a proxy."""
        return f"{str(self.base_url).rstrip('/')}{LOGIN_PATH}"

    def get_routes(self, mcp_path: str | None = None) -> list[Route]:
        routes = super().get_routes(mcp_path)
        routes.append(Route(LOGIN_PATH, self._login_endpoint, methods=["GET", "POST"]))
        return routes

    def _login_client(self) -> httpx.AsyncClient:
        """Give each attempt its own cookies and a fixed, operator-selected origin."""
        transport = None
        if self._login_api_url is None:
            from cognee.api.client import app

            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        return httpx.AsyncClient(
            base_url=self._login_api_url or "https://localhost",
            transport=transport,
            follow_redirects=False,
            trust_env=False,
        )

    async def login_methods(self) -> set[str]:
        """Discover POST routes without submitting a form or creating an account.

        FastAPI answers plain OPTIONS on a POST-only route with 405 and Allow: POST.
        A missing route is different from an outage, which must remain retryable.
        """
        # The checks are independent. Wait for both before closing their client,
        # even if one endpoint is unreachable.
        async with self._login_client() as client:
            checks = {"login": client.options("/api/v1/auth/login")}
            if self.allow_registration:
                checks["register"] = client.options("/api/v1/auth/register")
            responses = await asyncio.gather(*checks.values(), return_exceptions=True)

        methods = {"api_key"}
        for name, response in zip(checks, responses, strict=True):
            if isinstance(response, BaseException):
                raise response
            if response.status_code in (401, 403, 404, 410):
                continue
            if response.status_code != 405:
                response.raise_for_status()
            if "POST" in response.headers.get_list("allow", split_commas=True):
                methods.add(name)
        return methods

    async def _register_user(self, email: str, password: str) -> bool:
        async with self._login_client() as client:
            response = await client.post(
                "/api/v1/auth/register", json={"email": email, "password": password}
            )
            if response.status_code in (400, 401, 403, 409, 422):
                return False
            response.raise_for_status()
            return True

    async def _user_id_for_password(self, email: str, password: str) -> str | None:
        """Only the identity authenticated by the login endpoint can authorize a client."""
        async with self._login_client() as client:
            response = await client.post(
                "/api/v1/auth/login", data={"username": email, "password": password}
            )
            if response.status_code in (400, 401, 403, 422):
                return None
            response.raise_for_status()
            try:
                token = response.json()["access_token"]
                if not isinstance(token, str) or not token:
                    raise ValueError("Missing Cognee access token")
                user_id = await get_api_user_id(client, {"Authorization": f"Bearer {token}"})
                return str(UUID(user_id)) if user_id else None
            finally:
                # The API sets a refresh cookie. End that session here. Only the
                # MCP authorization code may leave this server.
                if client.cookies:
                    logout = await client.post("/api/v1/auth/logout")
                    logout.raise_for_status()

    async def _key_identity(self, key: str) -> tuple[str, str] | None:
        """Authorize the key with Cognee and bind this login to its revocable record."""
        if not key or not key.isascii() or not key.isprintable():
            return None
        async with self._login_client() as client:
            user_id = await get_api_user_id(client, {"X-Api-Key": key})
        if not user_id:
            return None
        key_id = await _api_key_id(user_id, key)
        return (user_id, key_id) if key_id else None

    async def _login_endpoint(self, request: Request) -> HTMLResponse | RedirectResponse:
        submitted = request.method == "POST"
        fields = await request.form() if submitted else request.query_params
        login_id = str(fields.get("login", ""))
        pending = await self._store.get(_hash(login_id), collection=_PENDING_LOGINS)
        if pending is None:
            return _page(
                "<p class='message'>This sign-in link has expired or was already used. "
                "Start again from your MCP client.</p>",
                status_code=400,
            )

        try:
            methods = await self.login_methods()
        except httpx.HTTPError as exc:
            logger.warning("Cognee sign-in discovery failed (%s)", type(exc).__name__)
            retry = html.escape(construct_redirect_uri(self._login_url, login=login_id))
            return _page(
                f"<p class='message'>Could not reach Cognee. <a href='{retry}'>Try again</a></p>",
                status_code=503,
            )

        primary = "login" if "login" in methods else "api_key"
        method = str(fields.get("method", "login" if submitted else primary))

        def form(mode: str, message: str | None = None, status: int = 200) -> HTMLResponse:
            return render_form(
                login_id,
                client_name=pending["client_name"] or "An MCP client",
                redirect_host=_redirect_target(pending["params"]["redirect_uri"]),
                action=self._login_url,
                methods=methods,
                method=mode,
                has_unclaimed_memory=self.has_unclaimed_memory,
                message=message,
                status_code=status,
            )

        if method not in methods:
            return form(primary, "That option is unavailable on this server.", 400)
        if not submitted:
            return form(method)

        api_key_id = None
        registered = False
        try:
            if method == "api_key":
                identity = await self._key_identity(str(fields.get("api_key", "")).strip())
                if identity is None:
                    return form(method, "Invalid or revoked Cognee API key.", 401)
                user_id, api_key_id = identity
            else:
                email = str(fields.get("email", "")).strip()
                password = str(fields.get("password", ""))
                if not email or not password:
                    return form(method, "Enter your email and password.", 400)
                if method == "register":
                    registered = await self._register_user(email, password)
                    if not registered:
                        return form(
                            method,
                            "Could not create an account. Check your email and password.",
                            400,
                        )
                    if "login" not in methods:
                        return form(
                            "api_key", "Account created. Use your Cognee API key to connect."
                        )
                user_id = await self._user_id_for_password(email, password)
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            # No response body, token or submitted credentials in the logs.
            logger.warning("Cognee sign-in failed (%s)", type(exc).__name__)
            if registered:
                return form("login", "Account created. Please try signing in again.", 503)
            return form(method, "Cognee sign-in is unavailable. Please try again.", 503)

        if user_id is None or not await _user_is_active(user_id):
            if registered:
                return form("login", "Account created. Please sign in to continue.", 401)
            return form(
                method, "Invalid Cognee API key." if api_key_id else "Wrong email or password.", 401
            )

        return await self._authorize_user(login_id, pending, user_id, api_key_id)

    async def _authorize_user(
        self, login_id: str, pending: dict, user_id: str, api_key_id: str | None
    ):
        # The delete is the claim: a form posted twice issues one code.
        if not await self._store.delete(_hash(login_id), collection=_PENDING_LOGINS):
            return _page(
                "<p class='message'>This sign-in was already completed.</p>", status_code=400
            )

        params = AuthorizationParams.model_validate(pending["params"])
        code = secrets.token_urlsafe(32)
        await self._store.put(
            _hash(code),
            _LoginCode(
                code="",
                client_id=pending["client_id"],
                scopes=params.scopes or [],
                expires_at=time.time() + AUTHORIZATION_CODE_LIFETIME_SECONDS,
                code_challenge=params.code_challenge,
                redirect_uri=params.redirect_uri,
                redirect_uri_provided_explicitly=params.redirect_uri_provided_explicitly,
                resource=params.resource,
                subject=user_id,
                api_key_id=api_key_id,
            ).model_dump(mode="json"),
            collection=_CODES,
            ttl=AUTHORIZATION_CODE_LIFETIME_SECONDS,
        )
        logger.info("MCP sign-in: user %s authorized client %s", user_id, pending["client_id"])
        return RedirectResponse(
            construct_redirect_uri(str(params.redirect_uri), code=code, state=params.state),
            status_code=302,
            headers={"Cache-Control": "no-store"},
        )

    # ── Codes and tokens ─────────────────────────────────────────────────────

    async def load_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: str
    ) -> _LoginCode | None:
        stored = await self._store.get(_hash(authorization_code), collection=_CODES)
        if stored is None or stored["client_id"] != client.client_id:
            return None
        return _LoginCode.model_validate({**stored, "code": authorization_code})

    async def exchange_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: _LoginCode
    ) -> OAuthToken:
        if not await self._store.delete(_hash(authorization_code.code), collection=_CODES):
            raise TokenError("invalid_grant", "Authorization code was already used.")
        return await self._issue_tokens(
            client_id=client.client_id,
            user_id=authorization_code.subject,
            api_key_id=authorization_code.api_key_id,
            scopes=authorization_code.scopes,
            resource=authorization_code.resource,
            login_started_at=int(time.time()),
            grant_id=secrets.token_urlsafe(16),
        )

    async def load_refresh_token(
        self, client: OAuthClientInformationFull, refresh_token: str
    ) -> RefreshToken | None:
        key = _hash(refresh_token)
        stored = await self._store.get(key, collection=_REFRESH_TOKENS)
        if stored is None:
            spent = await self._store.get(key, collection=_SPENT_REFRESH_TOKENS)
            if spent is not None:
                # A refresh token is used once. Seeing one again means two
                # parties hold tokens of this login, and one of them is not
                # the user's client: end the login for both.
                logger.warning("MCP sign-in: a spent refresh token was presented; login ended")
                await self._end_grant(spent["grant_id"])
            return None
        if stored["client_id"] != client.client_id:
            return None
        if not await _user_is_active(stored["token"]["subject"], stored.get("api_key_id")):
            return None
        return RefreshToken.model_validate({**stored["token"], "token": refresh_token})

    async def exchange_refresh_token(
        self,
        client: OAuthClientInformationFull,
        refresh_token: RefreshToken,
        scopes: list[str],
    ) -> OAuthToken:
        key = _hash(refresh_token.token)
        stored = await self._store.get(key, collection=_REFRESH_TOKENS)
        # The delete is the claim: a refresh token is good for one exchange.
        if stored is None or not await self._store.delete(key, collection=_REFRESH_TOKENS):
            raise TokenError("invalid_grant", "Refresh token was already used.")
        await self._store.delete(stored["access_token_hash"], collection=_ACCESS_TOKENS)
        # Remembered for as long as the login can last, to recognise a replay.
        await self._store.put(
            key,
            {"grant_id": stored["grant_id"]},
            collection=_SPENT_REFRESH_TOKENS,
            ttl=stored["login_started_at"] + self.refresh_token_max_lifetime - time.time(),
        )
        return await self._issue_tokens(
            client_id=client.client_id,
            user_id=refresh_token.subject,
            api_key_id=stored.get("api_key_id"),
            scopes=scopes or refresh_token.scopes,
            resource=refresh_token.resource,
            login_started_at=stored["login_started_at"],
            grant_id=stored["grant_id"],
        )

    async def _end_grant(self, grant_id: str) -> None:
        """End a login: its current refresh token and access token stop working."""
        grant = await self._store.get(grant_id, collection=_GRANTS)
        if grant is None:
            return
        refresh_key = grant["refresh_token_hash"]
        refresh = await self._store.get(refresh_key, collection=_REFRESH_TOKENS)
        if refresh is not None:
            await self._store.delete(refresh["access_token_hash"], collection=_ACCESS_TOKENS)
            await self._store.delete(refresh_key, collection=_REFRESH_TOKENS)
        await self._store.delete(grant_id, collection=_GRANTS)

    async def _issue_tokens(
        self,
        *,
        client_id: str,
        user_id: str,
        scopes: list[str],
        resource: str | None,
        login_started_at: int,
        grant_id: str,
        api_key_id: str | None = None,
    ) -> OAuthToken:
        """Issue an access token and the refresh token that renews it.

        The refresh token lasts ``REFRESH_TOKEN_LIFETIME_SECONDS`` after its
        last use and the login ends ``REFRESH_TOKEN_MAX_LIFETIME_SECONDS``
        after it started, the same two limits as a browser login.
        """
        now = int(time.time())
        refresh_ttl = min(
            self.refresh_token_lifetime,
            login_started_at + self.refresh_token_max_lifetime - now,
        )
        if refresh_ttl <= 0:
            raise TokenError("invalid_grant", "This login has ended. Sign in again.")
        if api_key_id is not None and not await _user_is_active(user_id, api_key_id):
            raise TokenError("invalid_grant", "This API key is no longer active.")

        access_token = secrets.token_urlsafe(32)
        refresh_token = secrets.token_urlsafe(32)
        owner = {"client_id": client_id, "scopes": scopes, "resource": resource, "subject": user_id}

        await self._store.put(
            _hash(access_token),
            {
                **owner,
                "token": "",
                "expires_at": now + self.access_token_lifetime,
                "grant_id": grant_id,
                "api_key_id": api_key_id,
            },
            collection=_ACCESS_TOKENS,
            ttl=self.access_token_lifetime,
        )
        await self._store.put(
            _hash(refresh_token),
            {
                "client_id": client_id,
                "token": {**owner, "token": "", "expires_at": now + refresh_ttl},
                "access_token_hash": _hash(access_token),
                "login_started_at": login_started_at,
                "grant_id": grant_id,
                "api_key_id": api_key_id,
            },
            collection=_REFRESH_TOKENS,
            ttl=refresh_ttl,
        )
        await self._store.put(
            grant_id,
            {"refresh_token_hash": _hash(refresh_token)},
            collection=_GRANTS,
            ttl=refresh_ttl,
        )
        return OAuthToken(
            access_token=access_token,
            expires_in=self.access_token_lifetime,
            scope=" ".join(scopes) or None,
            refresh_token=refresh_token,
        )

    async def load_access_token(self, token: str) -> AccessToken | None:
        """Resolve a bearer token: an access token issued here, or a cognee API key.

        Either way the account has to be active now, not only when it signed in.
        """
        stored = await self._store.get(_hash(token), collection=_ACCESS_TOKENS)
        if stored is not None:
            if not await _user_is_active(stored["subject"], stored.get("api_key_id")):
                return None
            stored = {
                key: value for key, value in stored.items() if key not in ("grant_id", "api_key_id")
            }
            return AccessToken.model_validate({**stored, "token": token})

        user_id = await _user_id_for_api_key(token)
        if user_id is None:
            return None
        return AccessToken(token=token, client_id="cognee-api-key", scopes=[], subject=user_id)

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        """End the whole login, whichever of its two tokens is presented."""
        key = _hash(token.token)
        stored = await self._store.get(key, collection=_REFRESH_TOKENS) or await self._store.get(
            key, collection=_ACCESS_TOKENS
        )
        if stored is not None:
            await self._end_grant(stored["grant_id"])
        await self._store.delete(key, collection=_ACCESS_TOKENS)


def _redirect_target(redirect_uri: str) -> str:
    """Where a redirect address sends the browser, as the user should read it.

    The host and port only, never the user information before an ``@``. An
    address with an app's own scheme is named by that scheme, also when it has
    a host part: the operating system hands it to whichever app registered the
    scheme, so ``evilapp://claude.ai/cb`` must not read as "claude.ai".
    """
    parts = urlsplit(redirect_uri)
    if not parts.hostname:
        return f"the app registered for {parts.scheme}:"
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    target = f"{host}:{parts.port}" if parts.port else host
    if parts.scheme.lower() not in ("http", "https"):
        return f"{parts.scheme}://{target}"
    return target
