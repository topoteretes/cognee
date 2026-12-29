"""Who a tool call runs as.

Over sse / streamable http a caller is known by the access token the
transport's authentication verified. ``CallerMiddleware`` binds that token for
the length of the tool call, so the tool, the client methods
it calls and the background tasks it starts all act as that caller. Over stdio
there is no token: the caller is the local process, and acts as the default
user or the configured API token, as before.
"""

from contextvars import ContextVar
from uuid import UUID

from fastmcp.server.auth import AccessToken
from fastmcp.server.dependencies import get_access_token
from fastmcp.server.middleware import Middleware

from cognee.modules.operations import is_remote_caller

_caller_token: ContextVar[AccessToken | None] = ContextVar("cognee_mcp_caller_token", default=None)

# The client id and subject of every Cognee Cloud caller (``CloudKeyVerifier``).
CLOUD_CALLER = "cognee-cloud"


class CallerMiddleware(Middleware):
    """Bind the authenticated caller to everything a tool call does.

    A ContextVar set here is copied into the tasks the tool starts, so a
    background ingestion still runs as the caller after the request is gone.
    """

    async def on_call_tool(self, context, call_next):
        reset_token = _caller_token.set(get_access_token())
        try:
            return await call_next(context)
        finally:
            _caller_token.reset(reset_token)


def get_caller_token() -> AccessToken | None:
    """The network caller's access token, or None for a local (stdio) caller.

    Raises when a network caller has no token: the transport rejects those
    before any tool runs, so reaching here without one means authentication is
    not mounted, and acting as the default user would hand out its data.
    """
    token = _caller_token.get()
    if token is None and is_remote_caller():
        raise PermissionError("This MCP request is not authenticated.")
    return token


def get_caller_id() -> str | None:
    """The caller's identity, for state this process keeps per caller.

    The cognee user id in direct mode, and the API user's id in API mode.
    Cognee Cloud callers all share the server's one cloud account, and so one
    fixed label (``CLOUD_CALLER``).
    """
    token = get_caller_token()
    if token is None:
        return None
    return token.subject


async def get_caller_user():
    """The cognee user a direct-mode call runs as."""
    from cognee.modules.users.methods import get_default_user, get_user

    token = get_caller_token()
    # The Cognee Cloud key names no local user (see ``CloudKeyVerifier``). API
    # mode never gets here: its calls go to the API, which resolves the user
    # from the credential.
    if token is None or token.client_id == CLOUD_CALLER:
        return await get_default_user()
    return await get_user(UUID(token.subject))


async def caller_user_kwargs() -> dict:
    """The ``user=`` argument of a cognee operation that resolves its own user.

    Empty over stdio: the operation then resolves the default user itself,
    after it has set the databases up, which a lookup here would run ahead of.
    """
    token = get_caller_token()
    if token is None or token.client_id == CLOUD_CALLER:
        return {}
    return {"user": await get_caller_user()}
