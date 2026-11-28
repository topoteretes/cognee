"""Sign-in for the sse / streamable http transports in direct mode.

The MCP server is its own OAuth authorization server, on FastMCP's
``OAuthProvider``: FastMCP serves the discovery, registration, ``/authorize``,
``/token`` and ``/revoke`` endpoints and rejects a request without a valid
bearer token before any tool runs. This module supplies what is cognee's:

- the login page, which checks the email and password against cognee's users;
- the storage of registered clients, authorization codes and tokens;
- the lookup of a bearer token, which is either an access token issued here or
  one of the user's cognee API keys (for clients that cannot open a browser).

Tokens are random strings and only their SHA-256 is stored, so the files hold
nothing a reader could present. State lives in files under cognee's system
directory, not in cognee's relational database: the MCP server is pinned to a
released cognee and cannot add tables to it.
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

from fastmcp.server.auth import AccessToken, OAuthProvider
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

from cognee.shared.logging_utils import get_logger

logger = get_logger()

LOGIN_PATH = "/oauth/login"

# OAuth 2.1 wants authorization codes short-lived; the code is exchanged by the
# client within seconds of the redirect.
AUTHORIZATION_CODE_LIFETIME_SECONDS = 300
# How long the login page waits for the user to type their password.
PENDING_LOGIN_LIFETIME_SECONDS = 600

_CLIENTS = "clients"
_PENDING_LOGINS = "pending_logins"
_CODES = "authorization_codes"
_ACCESS_TOKENS = "access_tokens"
_REFRESH_TOKENS = "refresh_tokens"
# One entry per sign-in, naming its current refresh token, so the whole login
# can be ended from any token that ever belonged to it.
_GRANTS = "grants"
_SPENT_REFRESH_TOKENS = "spent_refresh_tokens"


def _seconds_setting(name: str, default: str) -> int:
    """A lifetime setting of the cognee API, read with the API's own rule.

    The MCP server issues tokens with the lifetimes the API gives a browser
    login, so one deployment has one policy. cognee's reader of these settings
    is newer than the cognee release this server is pinned to.
    """
    value = os.getenv(name, default)
    if not value.isdecimal() or int(value) == 0:
        raise ValueError(f"{name} must be a positive whole number of seconds, got {value!r}")
    return int(value)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


async def _user_id_for_password(email: str, password: str) -> str | None:
    """The id of the active user with this email and password, or None.

    The same check as cognee's ``authenticate_user``, with the password hashing
    in a worker thread: it is slow by design, and this page is open to anyone
    who can reach the server, so hashing on the event loop would let login
    attempts stall every other request.
    """
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.users.get_user_db import get_user_db_context
    from cognee.modules.users.get_user_manager import get_user_manager_context

    async with (
        get_relational_engine().get_async_session() as session,
        get_user_db_context(session) as user_db,
        get_user_manager_context(user_db) as user_manager,
    ):
        password_helper = user_manager.password_helper
        user = await user_db.get_by_email(email)
        if user is None:
            # Spend the time of a real check, so the delay does not tell which
            # emails have an account.
            await asyncio.to_thread(password_helper.hash, password)
            return None
        try:
            verified, updated_hash = await asyncio.to_thread(
                password_helper.verify_and_update, password, user.hashed_password
            )
        except UnknownHashError:
            # A user without a password: the default user before
            # DEFAULT_USER_PASSWORD is set. The page says the same as for a
            # wrong one.
            return None
        if not verified or not user.is_active:
            return None
        if updated_hash is not None:
            await user_db.update(user, {"hashed_password": updated_hash})
        return str(user.id)


async def _user_is_active(user_id: str) -> bool:
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.users.models import User

    async with get_relational_engine().get_async_session() as session:
        is_active = await session.execute(select(User.is_active).where(User.id == UUID(user_id)))
        return bool(is_active.scalar())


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

    def __init__(self, *, base_url: str, storage_directory: Path):
        super().__init__(
            base_url=base_url,
            client_registration_options=ClientRegistrationOptions(enabled=True),
            revocation_options=RevocationOptions(enabled=True),
        )
        self.access_token_lifetime = _seconds_setting("JWT_LIFETIME_SECONDS", "3600")
        self.refresh_token_lifetime = _seconds_setting("REFRESH_TOKEN_LIFETIME_SECONDS", "604800")
        self.refresh_token_max_lifetime = _seconds_setting(
            "REFRESH_TOKEN_MAX_LIFETIME_SECONDS", "2592000"
        )
        storage_directory.mkdir(parents=True, exist_ok=True)
        self._store = FileTreeStore(
            data_directory=storage_directory,
            key_sanitization_strategy=FileTreeV1KeySanitizationStrategy(storage_directory),
            collection_sanitization_strategy=FileTreeV1CollectionSanitizationStrategy(
                storage_directory
            ),
        )

    # ── Clients ──────────────────────────────────────────────────────────────

    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        stored = await self._store.get(client_id, collection=_CLIENTS)
        return OAuthClientInformationFull.model_validate(stored) if stored else None

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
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
        await self._store.put(
            login_id,
            {
                "client_id": client.client_id,
                "client_name": client.client_name,
                "params": params.model_dump(mode="json"),
            },
            collection=_PENDING_LOGINS,
            ttl=PENDING_LOGIN_LIFETIME_SECONDS,
        )
        return construct_redirect_uri(
            f"{str(self.base_url).rstrip('/')}{LOGIN_PATH}", login=login_id
        )

    def get_routes(self, mcp_path: str | None = None) -> list[Route]:
        routes = super().get_routes(mcp_path)
        routes.append(Route(LOGIN_PATH, self._login_endpoint, methods=["GET", "POST"]))
        return routes

    async def _login_endpoint(self, request: Request):
        if request.method == "GET":
            login_id = request.query_params.get("login", "")
            email = password = None
        else:
            form = await request.form()
            login_id = str(form.get("login", ""))
            email = str(form.get("email", ""))
            password = str(form.get("password", ""))

        pending = await self._store.get(login_id, collection=_PENDING_LOGINS)
        if pending is None:
            return _page(
                "<p>This sign-in link has expired or was already used. "
                "Start again from your MCP client.</p>",
                status_code=400,
            )

        if email is None:
            return _login_form(login_id, pending)

        user_id = await _user_id_for_password(email, password)
        if user_id is None:
            return _login_form(login_id, pending, error="Wrong email or password.", status_code=401)

        # The delete is the claim: a form posted twice issues one code.
        if not await self._store.delete(login_id, collection=_PENDING_LOGINS):
            return _page("<p>This sign-in was already completed.</p>", status_code=400)

        params = AuthorizationParams.model_validate(pending["params"])
        code = secrets.token_urlsafe(32)
        await self._store.put(
            _hash(code),
            AuthorizationCode(
                code="",
                client_id=pending["client_id"],
                scopes=params.scopes or [],
                expires_at=time.time() + AUTHORIZATION_CODE_LIFETIME_SECONDS,
                code_challenge=params.code_challenge,
                redirect_uri=params.redirect_uri,
                redirect_uri_provided_explicitly=params.redirect_uri_provided_explicitly,
                resource=params.resource,
                subject=user_id,
            ).model_dump(mode="json"),
            collection=_CODES,
            ttl=AUTHORIZATION_CODE_LIFETIME_SECONDS,
        )
        logger.info("MCP sign-in: user %s authorized client %s", user_id, pending["client_id"])
        # Nothing else removes what expired unread: the code of a client that
        # never came back, the tokens of a login nobody renewed.
        await self._store.cull()
        return RedirectResponse(
            construct_redirect_uri(str(params.redirect_uri), code=code, state=params.state),
            status_code=302,
            headers={"Cache-Control": "no-store"},
        )

    # ── Codes and tokens ─────────────────────────────────────────────────────

    async def load_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: str
    ) -> AuthorizationCode | None:
        stored = await self._store.get(_hash(authorization_code), collection=_CODES)
        if stored is None or stored["client_id"] != client.client_id:
            return None
        return AuthorizationCode.model_validate({**stored, "code": authorization_code})

    async def exchange_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode
    ) -> OAuthToken:
        if not await self._store.delete(_hash(authorization_code.code), collection=_CODES):
            raise TokenError("invalid_grant", "Authorization code was already used.")
        return await self._issue_tokens(
            client_id=client.client_id,
            user_id=authorization_code.subject,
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
        if not await _user_is_active(stored["token"]["subject"]):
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

        access_token = secrets.token_urlsafe(32)
        refresh_token = secrets.token_urlsafe(32)
        owner = {"client_id": client_id, "scopes": scopes, "resource": resource, "subject": user_id}

        await self._store.put(
            _hash(access_token),
            {**owner, "token": "", "expires_at": now + self.access_token_lifetime},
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
            if not await _user_is_active(stored["subject"]):
                return None
            return AccessToken.model_validate({**stored, "token": token})

        user_id = await _user_id_for_api_key(token)
        if user_id is None:
            return None
        return AccessToken(token=token, client_id="cognee-api-key", scopes=[], subject=user_id)

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        key = _hash(token.token)
        refresh = await self._store.get(key, collection=_REFRESH_TOKENS)
        if refresh is not None:
            await self._end_grant(refresh["grant_id"])
        await self._store.delete(key, collection=_ACCESS_TOKENS)


def _page(body: str, *, status_code: int = 200) -> HTMLResponse:
    return HTMLResponse(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>Sign in to Cognee</title><style>"
        "body{font-family:system-ui,sans-serif;max-width:24rem;margin:10vh auto;padding:0 1rem}"
        "label{display:block;margin-top:1rem}"
        "input{display:block;width:100%;box-sizing:border-box;padding:.5rem;font-size:1rem}"
        "button{margin-top:1.5rem;padding:.6rem 1.2rem;font-size:1rem}"
        ".error{color:#b00020}"
        "</style></head><body><h1>Sign in to Cognee</h1>" + body + "</body></html>",
        status_code=status_code,
        headers={
            "Cache-Control": "no-store",
            # The page must not be framed: a framed login can be clicked blind.
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; "
            "frame-ancestors 'none'",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
        },
    )


def _login_form(
    login_id: str, pending: dict, *, error: str | None = None, status_code: int = 200
) -> HTMLResponse:
    """The login form, naming who gets access: any client may register itself,
    so the user is the one who decides whether this one is theirs."""
    client_name = html.escape(pending["client_name"] or "An MCP client")
    redirect_host = html.escape(urlsplit(pending["params"]["redirect_uri"]).netloc)
    error_html = f"<p class='error' role='alert'>{html.escape(error)}</p>" if error else ""
    return _page(
        f"<p><strong>{client_name}</strong> is asking for access to your Cognee memory. "
        f"After you sign in you are sent back to <strong>{redirect_host}</strong>. "
        "Only continue if you started this from your own MCP client.</p>"
        f"{error_html}"
        f"<form method='post' action='{LOGIN_PATH}'>"
        f"<input type='hidden' name='login' value='{html.escape(login_id)}'>"
        "<label>Email<input type='email' name='email' autocomplete='username' required autofocus>"
        "</label>"
        "<label>Password<input type='password' name='password' "
        "autocomplete='current-password' required></label>"
        "<button type='submit'>Sign in</button></form>",
        status_code=status_code,
    )
