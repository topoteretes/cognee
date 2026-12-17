"""T3 (#3361): MCP Docker image e2e over streamable HTTP (direct mode).

Drives the built ``cognee/cognee-mcp`` image through a real MCP session: boots it
with ``TRANSPORT_MODE=http``, connects an MCP client at ``/mcp``, asserts the tool
surface (pinned + search transform, with unadvertised tools still callable),
exercises a ``remember`` -> ``recall`` round-trip, and validates
``MCP_ALLOWED_HOSTS`` / DNS-rebinding behaviour on the ``0.0.0.0`` bind.
"""

from __future__ import annotations

import uuid

import httpx
import pytest
from mcp_harness import mcp_client_session, run_mcp_http_container

pytestmark = pytest.mark.deployment

# DANGER: IF THE MCP TOOLING CHANGES, UPDATE THIS LIST OR ELSE IT WILL FAIL!
# What the image advertises in COGNEE_MCP_TOOL_MODE=default: the pinned tools
# plus the two synthetic tools FastMCP's search transform adds. Spelled out
# rather than derived from cognee-mcp's registry because this suite tests the
# container from the outside and its runner installs neither cognee-mcp nor
# fastmcp — see .github/workflows/test_deployment_mcp.yml.
PINNED_TOOLS = {
    "remember",
    "recall",
    "forget",
    "list_datasets",
}
# Advertised alongside the memory API so clients can discover it (#5275); the
# same split as CODE_SEARCH_TOOLS in cognee-mcp/tests/test_mcp_server_hardening.py.
CODE_SEARCH_TOOLS = {"code_search"}
# The per-turn steps of the session loop the Claude Code plugin runs, advertised so
# an agent can run it without searching first; the same set as SESSION_LOOP_TOOLS in
# cognee-mcp/tests/test_tool_search.py.
SESSION_LOOP_TOOLS = {"create_session", "remember_turn", "improve"}
SEARCH_TRANSFORM_TOOLS = {"search_tools", "call_tool"}
EXPECTED_TOOLS = PINNED_TOOLS | CODE_SEARCH_TOOLS | SESSION_LOOP_TOOLS | SEARCH_TRANSFORM_TOOLS

# Registered but deliberately not advertised; reachable by name and via search.
# Not exhaustive on purpose — asserted as a subset, so the catalog can change
# without touching this list.
HIDDEN_TOOLS = {
    "cognify_status",
    "add_feedback",
    "list_sessions",
    "get_session",
    "create_dataset",
}

# The MCP SDK's transport-security middleware rejects a bad Host with 421 (and a
# bad Origin with 403); 400 is its Content-Type/JSON-parse status, so it is left
# out here to avoid misreading a valid-Host protocol error as a Host rejection.
HOST_REJECTION_CODES = {403, 421}

_MCP_POST_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}


def _initialize_body(client_name: str) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": client_name, "version": "0.0.0"},
        },
    }


def _text_of(result) -> str:
    """Flatten an MCP tool-call result into plain text."""
    blocks = getattr(result, "content", None) or []
    return "\n".join(getattr(block, "text", str(block)) for block in blocks)


def _post_initialize_status(client: httpx.Client, url: str, host: str):
    """POST an initialize to ``/mcp`` with a given Host header.

    Returns the HTTP status code, or ``None`` when the request times out while
    reading the body. A timeout means the request passed Host validation and the
    server began streaming a response (a rejected Host is answered immediately
    with a small error body), so ``None`` is treated as "accepted".
    """
    try:
        response = client.post(
            url,
            headers={**_MCP_POST_HEADERS, "Host": host},
            json=_initialize_body("t3-host-probe"),
        )
    except httpx.TimeoutException:
        return None
    return response.status_code


def test_request_without_a_token_is_refused(mcp_http_container):
    """No tool is reachable over HTTP before the caller has authenticated."""
    with httpx.Client(timeout=10) as client:
        anonymous = client.post(
            mcp_http_container.mcp_url,
            headers=_MCP_POST_HEADERS,
            json=_initialize_body("t3-anonymous"),
        )

    assert anonymous.status_code == 401
    assert "resource_metadata=" in anonymous.headers["www-authenticate"]


def test_health_endpoint(mcp_http_container):
    """The container boots in HTTP mode and serves ``/health``."""
    response = httpx.get(mcp_http_container.health_url, timeout=10)
    assert response.status_code == 200
    assert response.json().get("status") == "ok"


@pytest.mark.asyncio
async def test_list_tools_over_http(mcp_http_container):
    """A real MCP client at ``/mcp`` lists exactly the expected tool surface."""
    async with mcp_client_session(
        mcp_http_container.mcp_url, mcp_http_container.sign_in()
    ) as session:
        tools = await session.list_tools()

    names = {tool.name for tool in tools.tools}
    assert names == EXPECTED_TOOLS, (
        f"Tool surface mismatch. "
        f"Missing: {sorted(EXPECTED_TOOLS - names)}. "
        f"Unexpected: {sorted(names - EXPECTED_TOOLS)}."
    )


@pytest.mark.asyncio
async def test_hidden_tools_stay_reachable_over_http(mcp_http_container):
    """Gating ``tools/list`` must not gate calling.

    Unadvertised tools stay callable by name, so a tool that stopped being
    callable would break callers without failing the surface assertion above.
    """
    async with mcp_client_session(
        mcp_http_container.mcp_url, mcp_http_container.sign_in()
    ) as session:
        listed = {tool.name for tool in (await session.list_tools()).tools}
        assert not (HIDDEN_TOOLS & listed), "hidden tools should not be advertised"

        direct = await session.call_tool("cognify_status", arguments={})
        assert not direct.isError, _text_of(direct)

        found = await session.call_tool(
            "search_tools", arguments={"query": "check ingestion status"}
        )

    assert "cognify_status" in _text_of(found), (
        f"search_tools did not surface the hidden tool: {_text_of(found)!r}"
    )


@pytest.mark.asyncio
async def test_remember_recall_roundtrip(mcp_http_container):
    """``remember`` then ``recall`` returns the stored content.

    Uses session mode (keyword session cache) so the assertion targets stable,
    stored text rather than model-generated output.
    """
    session_id = f"t3-{uuid.uuid4().hex}"
    unique_token = f"T3_TOKEN_{uuid.uuid4().hex}"
    memory_text = f"Cognee T3 end-to-end memory {unique_token}"

    async with mcp_client_session(
        mcp_http_container.mcp_url, mcp_http_container.sign_in()
    ) as session:
        remember_result = await session.call_tool(
            "remember",
            arguments={"data": memory_text, "session_id": session_id},
        )
        recall_result = await session.call_tool(
            "recall",
            arguments={"query": unique_token, "session_id": session_id, "top_k": 5},
        )

    remember_text = _text_of(remember_result)
    recall_text = _text_of(recall_result)

    assert "Stored in session cache" in remember_text, remember_text
    assert unique_token in recall_text, (
        f"Stored token {unique_token!r} not retrievable via recall. "
        f"recall returned: {recall_text!r}"
    )


def test_dns_rebinding_rejects_spoofed_host(mcp_http_container):
    """With the server bound to ``0.0.0.0`` a spoofed Host header is rejected.

    Only the Host header differs between the two requests, so loopback-accepted
    vs spoofed-rejected isolates the DNS-rebinding guard as the cause.
    """
    mcp_url = mcp_http_container.mcp_url

    with httpx.Client(timeout=10) as client:
        spoofed_status = _post_initialize_status(client, mcp_url, "evil.example.com")
        control_status = _post_initialize_status(
            client, mcp_url, f"127.0.0.1:{mcp_http_container.host_port}"
        )

    assert spoofed_status in HOST_REJECTION_CODES, (
        f"Spoofed Host was not rejected (status {spoofed_status})"
    )
    assert control_status not in HOST_REJECTION_CODES, (
        f"Loopback Host was rejected like a spoofed one (status {control_status})"
    )


def test_allowed_hosts_env_permits_configured_host(mcp_image):
    """``MCP_ALLOWED_HOSTS`` lets an otherwise-untrusted Host through.

    Boots a dedicated container with ``MCP_ALLOWED_HOSTS`` set and asserts the
    configured host is accepted while a still-unlisted host is rejected.
    """
    allowed_host = "cognee-mcp.test"

    with (
        run_mcp_http_container(
            mcp_image,
            extra_env={"MCP_ALLOWED_HOSTS": f"{allowed_host}:*"},
        ) as container,
        httpx.Client(timeout=10) as client,
    ):
        allowed_status = _post_initialize_status(
            client, container.mcp_url, f"{allowed_host}:{container.host_port}"
        )
        rejected_status = _post_initialize_status(
            client, container.mcp_url, "still-not-allowed.example.com"
        )

    assert rejected_status in HOST_REJECTION_CODES, (
        f"Unlisted Host was not rejected (status {rejected_status})"
    )
    assert allowed_status not in HOST_REJECTION_CODES, (
        f"MCP_ALLOWED_HOSTS host was rejected (status {allowed_status})"
    )
