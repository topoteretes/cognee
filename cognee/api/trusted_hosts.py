"""Host-header allowlist for the API.

A loopback bind does not stop DNS rebinding: a page the user visits can make the
browser send requests to ``127.0.0.1`` with an attacker-chosen ``Host`` header.
Rejecting any ``Host`` outside an allowlist closes that path.

Starlette's ``TrustedHostMiddleware`` splits the header on the first ``:``, so an
IPv6 literal such as ``[::1]:8000`` becomes ``[`` and never matches. This module
parses the port off properly.
"""

import os
from collections.abc import Iterable
from typing import Optional

from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

ALLOWED_HOSTS_ENV = "ALLOWED_HOSTS"

# Loopback names plus ``cognee``, the API service name inside the Compose stacks
# (the UI container and ``cognee-mcp`` reach the API by that name).
DEFAULT_ALLOWED_HOSTS = ("localhost", "127.0.0.1", "[::1]", "cognee")


def parse_allowed_hosts(raw: str | None) -> list[str]:
    """Turn the ``ALLOWED_HOSTS`` value into a list of lower-case patterns.

    Unset or blank gives the defaults. ``*`` allows every host. ``*.example.com``
    allows any subdomain of ``example.com``.
    """
    if raw is None or not raw.strip():
        return list(DEFAULT_ALLOWED_HOSTS)
    return [item.strip().lower() for item in raw.split(",") if item.strip()]


def get_allowed_hosts() -> list[str]:
    return parse_allowed_hosts(os.getenv(ALLOWED_HOSTS_ENV))


def host_without_port(host_header: str) -> str:
    """``localhost:8000`` -> ``localhost``; ``[::1]:8000`` -> ``[::1]``."""
    host = host_header.strip().lower()
    if host.startswith("["):
        end = host.find("]")
        return host[: end + 1] if end != -1 else host
    return host.split(":", 1)[0]


def is_host_allowed(host_header: str, allowed_hosts: Iterable[str]) -> bool:
    host = host_without_port(host_header)
    if not host:
        return False
    for pattern in allowed_hosts:
        if pattern == "*" or host == pattern:
            return True
        if pattern.startswith("*.") and host.endswith(pattern[1:]):
            return True
    return False


class TrustedHostsMiddleware:
    """Answer 400 to any HTTP or WebSocket request whose ``Host`` is not allowed."""

    def __init__(self, app: ASGIApp, allowed_hosts: Iterable[str] | None = None):
        self.app = app
        self.allowed_hosts = (
            list(allowed_hosts) if allowed_hosts is not None else get_allowed_hosts()
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket") or "*" in self.allowed_hosts:
            await self.app(scope, receive, send)
            return

        host_header = Headers(scope=scope).get("host", "")
        if is_host_allowed(host_header, self.allowed_hosts):
            await self.app(scope, receive, send)
            return

        if scope["type"] == "websocket":
            # Closing before accept makes the server answer the handshake with 403.
            await send({"type": "websocket.close", "code": 1008})
            return

        response = PlainTextResponse("Invalid host header", status_code=400)
        await response(scope, receive, send)
