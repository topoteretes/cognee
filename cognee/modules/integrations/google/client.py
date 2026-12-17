"""Small async client for Google OAuth and OpenID Connect endpoints."""

import asyncio
import logging
from typing import Any

import aiohttp

from cognee.modules.integrations.outbound import client_session

logger = logging.getLogger(__name__)

TOKEN_URL = "https://oauth2.googleapis.com/token"
REVOKE_URL = "https://oauth2.googleapis.com/revoke"
USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
TIMEOUT = aiohttp.ClientTimeout(total=60)


class GoogleAuthError(RuntimeError):
    """A stable, log-safe Google OAuth failure."""

    def __init__(self, operation: str, code: str):
        self.code = code
        super().__init__(f"Google {operation} failed: {code}")

    @property
    def retryable(self) -> bool:
        return self.code.startswith("http_5") or self.code in {
            "http_408",
            "http_429",
            "temporarily_unavailable",
            "server_error",
        }


async def _token_request(operation: str, payload: dict[str, str]) -> dict[str, Any]:
    async with (
        client_session("google", timeout=TIMEOUT) as session,
        # The body carries the client secret and a code or refresh token: a
        # redirect must never replay it to the host a Location header names.
        session.post(TOKEN_URL, data=payload, allow_redirects=False) as response,
    ):
        status = response.status
        try:
            body: dict[str, Any] = await response.json()
        except (aiohttp.ClientError, ValueError, asyncio.TimeoutError):
            # Preserve a stable error without exposing response bodies or tokens.
            raise GoogleAuthError(operation, f"http_{status}") from None

    # A gateway can return JSON containing its own error message. Only an
    # OAuth refusal can establish that a grant is no longer valid.
    if status >= 500 or status in (408, 429):
        raise GoogleAuthError(operation, f"http_{status}") from None
    error = body.get("error")
    if error or status != 200:
        raise GoogleAuthError(operation, str(error) if error else f"http_{status}")
    if not body.get("access_token"):
        raise GoogleAuthError(operation, "no_access_token")
    return body


async def exchange_code(
    code: str, *, client_id: str, client_secret: str, redirect_uri: str
) -> dict[str, Any]:
    """Exchange an authorization code for Google tokens."""
    return await _token_request(
        "code exchange",
        {
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        },
    )


async def refresh_access_token(
    refresh_token: str, *, client_id: str, client_secret: str
) -> dict[str, Any]:
    """Refresh an access token while preserving the durable refresh token."""
    return await _token_request(
        "token refresh",
        {
            "refresh_token": refresh_token,
            "client_id": client_id,
            "client_secret": client_secret,
            "grant_type": "refresh_token",
        },
    )


async def revoke_token(token: str) -> None:
    """Best-effort revoke of the grant represented by ``token``."""
    async with (
        client_session("google", timeout=TIMEOUT) as session,
        session.post(REVOKE_URL, data={"token": token}, allow_redirects=False) as response,
    ):
        if response.status != 200:
            logger.warning("Google token revoke returned HTTP %s", response.status)


async def _authorized_get(
    operation: str,
    url: str,
    access_token: str,
    params: dict[str, str] | None = None,
) -> dict[str, Any]:
    async with (
        client_session("google", timeout=TIMEOUT) as session,
        session.get(
            url,
            params=params,
            headers={"Authorization": f"Bearer {access_token}"},
            allow_redirects=False,
        ) as response,
    ):
        if response.status == 401:
            raise GoogleAuthError(operation, "http_401")
        if response.status != 200:
            raise RuntimeError(f"Google {operation} failed: HTTP {response.status}")
        return await response.json()


async def fetch_userinfo(access_token: str) -> dict[str, Any]:
    """Resolve the stable Google subject and display identity."""
    return await _authorized_get("userinfo", USERINFO_URL, access_token)
