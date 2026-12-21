"""Access to the host MCP sampling session.

When cognee runs as an MCP server (``cognee-mcp``), the host client can grant a
``sampling/createMessage`` capability (support varies by host). That call must
happen in the server process within the request, where the client connection
lives. This module lets the LLM adapter — built deep in the gateway, far from the
MCP request handler — reach that session without threading it through every
pipeline task.

``get_sampling_session`` reads FastMCP's per-request context, which is where
``cognee-mcp`` serves its tools, and confirms the client actually granted
sampling. The MCP SDK 2.x keeps no per-request context of its own any more.
``fastmcp`` is imported lazily, so core cognee keeps no hard dependency on it.

Sampling needs a connection on which the server can send requests to the
client: stdio, or a client on a protocol revision before 2026-07-28. The
2026-07-28 revision deprecates sampling and gives the server no way to send it.
"""

import importlib.util
from typing import Any


def _client_granted_sampling(session: Any) -> bool:
    """Whether the connected MCP client granted the ``sampling`` capability.

    Real MCP sessions expose ``check_client_capability``; a session stand-in that
    does not is assumed usable. The host SDK does not verify this grant before
    issuing ``sampling/createMessage``, so checking here lets cognee fail with a
    clear error instead of a raw protocol error.
    """
    check = getattr(session, "check_client_capability", None)
    if check is None:
        return True

    from mcp.types import ClientCapabilities, SamplingCapability  # ty:ignore[unresolved-import]

    return bool(check(ClientCapabilities(sampling=SamplingCapability())))


def get_sampling_session() -> Any | None:
    """Return a usable host MCP sampling session, or ``None`` if unavailable.

    Reads FastMCP's per-request context, so in-request LLM calls (and
    background tasks that copy that context) pick up the host session
    automatically, and returns ``None`` unless the client granted sampling.

    ``None`` also when FastMCP is not installed or no MCP request is active:
    cognee is then not serving an MCP client. A FastMCP that is installed but
    no longer has ``get_context`` raises, so an API change is not taken for
    "no session" (the way the MCP SDK 2.x removal of ``request_ctx`` was).
    """
    if importlib.util.find_spec("fastmcp") is None:
        return None
    from fastmcp.server.dependencies import get_context  # ty:ignore[unresolved-import]

    try:
        session = get_context().session
    except RuntimeError:
        # No active MCP request, or one whose session is not established.
        return None

    if not _client_granted_sampling(session):
        return None
    return session
