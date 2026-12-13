"""Protocol negotiation and FastMCP 4 / MCP SDK 2.x regressions (#6831).

Covers the Streamable HTTP transport built by ``src.server._build_http_app()``
across both MCP 2026-07-28 clients (``server/discover`` and per-request
``params._meta`` envelopes) and legacy 2025-11-25 / 2025-03-26 clients
(``initialize`` -> ``tools/list`` -> ``tools/call``), plus real end-to-end
execution of ``_agent_scoped_default_dataset()`` via FastMCP's
``get_context()`` and ``InitializeRequestParams.client_info``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import fastmcp
import pytest
from fastmcp import Client
from starlette.testclient import TestClient

MCP_ROOT = Path(__file__).resolve().parents[1]
if str(MCP_ROOT) not in sys.path:
    sys.path.insert(0, str(MCP_ROOT))

from src import server  # noqa: E402
from src.tool_registry import DEFAULT_TAG, MEMORY_TAG  # noqa: E402

MCP_HEADERS = {
    "content-type": "application/json",
    "accept": "application/json, text/event-stream",
}
SEARCH_TRANSFORM_TOOLS = {"search_tools", "call_tool"}


def _meta_2026(client_name: str | None = "cursor-vscode") -> dict:
    meta: dict = {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    if client_name is not None:
        meta["io.modelcontextprotocol/clientInfo"] = {
            "name": client_name,
            "version": "1.0.0",
        }
    return meta


def _parse_jsonrpc(response) -> dict:
    """Decode a JSON or SSE-framed JSON-RPC response from Streamable HTTP."""
    content_type = response.headers.get("content-type", "")
    if "application/json" in content_type:
        return response.json()
    for line in response.text.splitlines():
        if line.startswith("data:"):
            payload = line[len("data:") :].strip()
            if payload:
                return json.loads(payload)
    raise AssertionError(
        f"Expected JSON or SSE JSON-RPC body, got {content_type!r}: {response.text!r}"
    )


@pytest.fixture(autouse=True)
def _restore_server_state(monkeypatch):
    """Keep tool transforms, HTTP settings, and env vars isolated per test."""
    saved_transforms = list(server.mcp._transforms)
    monkeypatch.delenv("MCP_DISABLE_DNS_REBINDING_PROTECTION", raising=False)
    monkeypatch.delenv("MCP_ALLOWED_HOSTS", raising=False)
    monkeypatch.delenv("COGNEE_MCP_AGENT_SCOPED", raising=False)
    try:
        yield
    finally:
        server.mcp._transforms = saved_transforms


def _build_app(
    monkeypatch, *, stateless: bool, json_response: bool = True, path: str | None = None
):
    monkeypatch.setattr(fastmcp.settings, "stateless_http", stateless)
    monkeypatch.setattr(fastmcp.settings, "json_response", json_response)
    return server._build_http_app("http", "127.0.0.1", path=path)


def _install_fake_remember(monkeypatch) -> list[dict]:
    calls: list[dict] = []

    async def fake_remember(**kwargs):
        calls.append(kwargs)
        return {"status": "completed"}

    monkeypatch.setattr(server, "cognee_client", SimpleNamespace(remember=fake_remember))
    return calls


# ---------------------------------------------------------------------------
# MCP 2026-07-28: server/discover & envelope negotiation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stateless", [False, True])
def test_2026_07_28_server_discover_negotiates_current_protocol(monkeypatch, stateless):
    """A 2026-07-28 server/discover succeeds with HTTP 200 and advertises 2026-07-28."""
    app = _build_app(monkeypatch, stateless=stateless, json_response=True)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.post(
            "/mcp",
            headers={
                **MCP_HEADERS,
                "mcp-protocol-version": "2026-07-28",
                "mcp-method": "server/discover",
            },
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "server/discover",
                "params": {"_meta": _meta_2026()},
            },
        )

    assert response.status_code == 200
    body = _parse_jsonrpc(response)
    result = body["result"]
    assert "2026-07-28" in result["supportedVersions"]
    assert result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "Cognee"
    assert result["_meta"]["io.modelcontextprotocol/serverInfo"]["version"] == server.__version__
    assert "tools" in result["capabilities"]


def test_2026_07_28_server_discover_also_works_with_sse_response_mode(monkeypatch):
    """Default json_response=False (SSE framing) still answers 2026-07-28 server/discover."""
    app = _build_app(monkeypatch, stateless=False, json_response=False)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.post(
            "/mcp",
            headers={
                **MCP_HEADERS,
                "mcp-protocol-version": "2026-07-28",
                "mcp-method": "server/discover",
            },
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "server/discover",
                "params": {"_meta": _meta_2026()},
            },
        )

    assert response.status_code == 200
    body = _parse_jsonrpc(response)
    assert "2026-07-28" in body["result"]["supportedVersions"]


def test_2026_07_28_server_discover_missing_meta_reports_envelope_error_not_unsupported_version(
    monkeypatch,
):
    """MCP 2.x validates params._meta (-32602) instead of rejecting 2026-07-28 as unsupported (-32600)."""
    app = _build_app(monkeypatch, stateless=True, json_response=True)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.post(
            "/mcp",
            headers={**MCP_HEADERS, "mcp-protocol-version": "2026-07-28"},
            json={"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {}},
        )

    assert response.status_code == 400
    error = _parse_jsonrpc(response)["error"]
    assert error["code"] == -32602
    assert "Unsupported protocol version" not in error["message"]
    assert "io.modelcontextprotocol/protocolVersion" in error["message"]


@pytest.mark.parametrize("stateless", [False, True])
def test_2026_07_28_tools_list_advertises_default_mode_surface(monkeypatch, stateless):
    """tools/list over MCP 2026-07-28 preserves Cognee's BM25 tool-search surface."""
    server.apply_tool_mode("default")
    app = _build_app(monkeypatch, stateless=stateless, json_response=True)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.post(
            "/mcp",
            headers={
                **MCP_HEADERS,
                "mcp-protocol-version": "2026-07-28",
                "mcp-method": "tools/list",
            },
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list",
                "params": {"_meta": _meta_2026()},
            },
        )

    assert response.status_code == 200
    names = {tool["name"] for tool in _parse_jsonrpc(response)["result"]["tools"]}
    expected = set(server.registry.names_with_tag(DEFAULT_TAG)) | SEARCH_TRANSFORM_TOOLS
    assert names == expected


def test_2026_07_28_tools_list_all_mode_advertises_full_registry(monkeypatch):
    """tools/list in 'all' mode exposes every tool registered on server.registry."""
    server.apply_tool_mode("all")
    app = _build_app(monkeypatch, stateless=True, json_response=True)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.post(
            "/mcp",
            headers={
                **MCP_HEADERS,
                "mcp-protocol-version": "2026-07-28",
                "mcp-method": "tools/list",
            },
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/list",
                "params": {"_meta": _meta_2026()},
            },
        )

    assert response.status_code == 200
    names = {tool["name"] for tool in _parse_jsonrpc(response)["result"]["tools"]}
    assert names == set(server.registry.tags)


def test_2026_07_28_tools_call_rejects_mismatched_mcp_name_header(monkeypatch):
    """MCP 2026-07-28 enforces the mcp-name routing header against params.name (-32020)."""
    app = _build_app(monkeypatch, stateless=True, json_response=True)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.post(
            "/mcp",
            headers={
                **MCP_HEADERS,
                "mcp-protocol-version": "2026-07-28",
                "mcp-method": "tools/call",
                "mcp-name": "other_tool",
            },
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "remember",
                    "arguments": {"data": "hello"},
                    "_meta": _meta_2026(),
                },
            },
        )

    assert response.status_code == 400
    assert _parse_jsonrpc(response)["error"]["code"] == -32020


def test_2026_07_28_unlisted_tool_remains_callable_in_default_mode(monkeypatch):
    """Hidden tools stay directly callable by name over MCP 2026-07-28."""
    server.apply_tool_mode("default")
    app = _build_app(monkeypatch, stateless=True, json_response=True)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.post(
            "/mcp",
            headers={
                **MCP_HEADERS,
                "mcp-protocol-version": "2026-07-28",
                "mcp-method": "tools/call",
                "mcp-name": "cognify_status",
            },
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "cognify_status",
                    "arguments": {},
                    "_meta": _meta_2026(),
                },
            },
        )

    assert response.status_code == 200
    result = _parse_jsonrpc(response)["result"]
    assert result["isError"] is False


# ---------------------------------------------------------------------------
# Backward compatibility: 2025-11-25 and 2025-03-26 clients
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("legacy_version", ["2025-11-25", "2025-03-26"])
@pytest.mark.parametrize("stateless", [False, True])
def test_legacy_protocol_initialize_list_and_call_roundtrip(monkeypatch, legacy_version, stateless):
    """Older 2025-11-25 and 2025-03-26 clients complete initialize -> list -> call."""
    server.apply_tool_mode("default")
    calls = _install_fake_remember(monkeypatch)
    app = _build_app(monkeypatch, stateless=stateless, json_response=True)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        init_headers = {**MCP_HEADERS, "mcp-protocol-version": legacy_version}
        init_resp = client.post(
            "/mcp",
            headers=init_headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": legacy_version,
                    "capabilities": {},
                    "clientInfo": {"name": "claude-code", "version": "1.0.0"},
                },
            },
        )
        assert init_resp.status_code == 200
        init_result = _parse_jsonrpc(init_resp)["result"]
        assert init_result["protocolVersion"] == legacy_version
        assert init_result["serverInfo"]["name"] == "Cognee"

        session_headers = dict(init_headers)
        session_id = init_resp.headers.get("mcp-session-id")
        if not stateless:
            assert session_id
            session_headers["mcp-session-id"] = session_id

        notif_resp = client.post(
            "/mcp",
            headers=session_headers,
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        assert notif_resp.status_code in (200, 202)

        list_resp = client.post(
            "/mcp",
            headers=session_headers,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert list_resp.status_code == 200
        listed = {t["name"] for t in _parse_jsonrpc(list_resp)["result"]["tools"]}
        assert set(server.registry.names_with_tag(MEMORY_TAG)) <= listed

        call_resp = client.post(
            "/mcp",
            headers=session_headers,
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "remember",
                    "arguments": {"data": f"compat-{legacy_version}"},
                },
            },
        )
        assert call_resp.status_code == 200
        assert _parse_jsonrpc(call_resp)["result"]["isError"] is False

    assert len(calls) == 1
    assert calls[0]["data"] == f"compat-{legacy_version}"


def test_unknown_future_protocol_version_without_envelope_is_rejected(monkeypatch):
    """An unnegotiated unknown protocol version without valid envelope fails cleanly with HTTP 400."""
    app = _build_app(monkeypatch, stateless=True, json_response=True)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.post(
            "/mcp",
            headers={**MCP_HEADERS, "mcp-protocol-version": "2099-01-01"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        )

    assert response.status_code == 400


# ---------------------------------------------------------------------------
# _agent_scoped_default_dataset() under FastMCP 4 / MCP SDK 2.x
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stateless", [False, True])
def test_agent_scoping_reads_client_info_on_2026_07_28_http(monkeypatch, stateless):
    """In both stateful and stateless 2026-07-28 HTTP calls, client_info scopes the dataset."""
    calls = _install_fake_remember(monkeypatch)
    app = _build_app(monkeypatch, stateless=stateless, json_response=True)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.post(
            "/mcp",
            headers={
                **MCP_HEADERS,
                "mcp-protocol-version": "2026-07-28",
                "mcp-method": "tools/call",
                "mcp-name": "remember",
            },
            json={
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "remember",
                    "arguments": {"data": "agent scoped note"},
                    "_meta": _meta_2026("cursor-vscode (via mcp-remote 0.1.37)"),
                },
            },
        )

    assert response.status_code == 200
    assert _parse_jsonrpc(response)["result"]["isError"] is False
    assert calls[0]["dataset_name"] == "cursor_vscode_memory"


def test_agent_scoping_falls_back_when_2026_07_28_omits_client_info(monkeypatch):
    """When a 2026-07-28 caller omits io.modelcontextprotocol/clientInfo, dataset defaults cleanly."""
    calls = _install_fake_remember(monkeypatch)
    app = _build_app(monkeypatch, stateless=True, json_response=True)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.post(
            "/mcp",
            headers={
                **MCP_HEADERS,
                "mcp-protocol-version": "2026-07-28",
                "mcp-method": "tools/call",
                "mcp-name": "remember",
            },
            json={
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "remember",
                    "arguments": {"data": "anonymous caller"},
                    "_meta": _meta_2026(client_name=None),
                },
            },
        )

    assert response.status_code == 200
    assert calls[0]["dataset_name"] == "main_dataset"


def test_agent_scoping_reads_client_info_on_2025_11_25_stateful_http(monkeypatch):
    """Legacy 2025-11-25 stateful sessions still populate client_info via get_context()."""
    calls = _install_fake_remember(monkeypatch)
    app = _build_app(monkeypatch, stateless=False, json_response=True)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        init_headers = {**MCP_HEADERS, "mcp-protocol-version": "2025-11-25"}
        init_resp = client.post(
            "/mcp",
            headers=init_headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "Claude Code", "version": "2.0"},
                },
            },
        )
        sid = init_resp.headers["mcp-session-id"]
        session_headers = {**init_headers, "mcp-session-id": sid}
        client.post(
            "/mcp",
            headers=session_headers,
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        call_resp = client.post(
            "/mcp",
            headers=session_headers,
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "remember", "arguments": {"data": "legacy scoped"}},
            },
        )

    assert call_resp.status_code == 200
    assert calls[0]["dataset_name"] == "claude_code_memory"


def test_agent_scoping_falls_back_on_2025_11_25_stateless_http(monkeypatch):
    """Stateless 2025-11-25 requests have no stored initialize params and fall back safely."""
    calls = _install_fake_remember(monkeypatch)
    app = _build_app(monkeypatch, stateless=True, json_response=True)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.post(
            "/mcp",
            headers={**MCP_HEADERS, "mcp-protocol-version": "2025-11-25"},
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "remember", "arguments": {"data": "stateless legacy"}},
            },
        )

    assert response.status_code == 200
    assert calls[0]["dataset_name"] == "main_dataset"


def test_agent_scoping_disabled_overrides_client_info(monkeypatch):
    """COGNEE_MCP_AGENT_SCOPED=false forces main_dataset even when clientInfo is present."""
    monkeypatch.setenv("COGNEE_MCP_AGENT_SCOPED", "false")
    calls = _install_fake_remember(monkeypatch)
    app = _build_app(monkeypatch, stateless=True, json_response=True)

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.post(
            "/mcp",
            headers={
                **MCP_HEADERS,
                "mcp-protocol-version": "2026-07-28",
                "mcp-method": "tools/call",
                "mcp-name": "remember",
            },
            json={
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "remember",
                    "arguments": {"data": "scoping off"},
                    "_meta": _meta_2026("cursor-vscode"),
                },
            },
        )

    assert response.status_code == 200
    assert calls[0]["dataset_name"] == "main_dataset"


def test_agent_scoping_outside_request_context_falls_back_to_main_dataset():
    """Calling _agent_scoped_default_dataset() outside a request handles RuntimeError safely."""
    assert server._agent_scoped_default_dataset() == "main_dataset"


@pytest.mark.asyncio
async def test_agent_scoping_in_process_fastmcp_client(monkeypatch):
    """FastMCP 4 in-process Client populates client_info and scopes remember()."""
    calls = _install_fake_remember(monkeypatch)
    async with Client(server.mcp) as client:
        result = await client.call_tool("remember", {"data": "inproc"})
        assert not result.is_error

    assert calls[0]["dataset_name"].endswith("_memory")
    assert calls[0]["dataset_name"] != "main_dataset"


# ---------------------------------------------------------------------------
# Security, routing, and tool registration invariants under FastMCP 4
# ---------------------------------------------------------------------------


def test_host_origin_guard_still_blocks_rebinding_on_2026_07_28_discover(monkeypatch):
    """HostOriginGuardMiddleware still rejects spoofed Host (421) and Origin (403) on discover."""
    app = _build_app(monkeypatch, stateless=True, json_response=True)
    discover_payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "server/discover",
        "params": {"_meta": _meta_2026()},
    }
    discover_headers = {
        **MCP_HEADERS,
        "mcp-protocol-version": "2026-07-28",
        "mcp-method": "server/discover",
    }

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        bad_host = client.post(
            "/mcp",
            headers={**discover_headers, "Host": "attacker.example"},
            json=discover_payload,
        )
        bad_origin = client.post(
            "/mcp",
            headers={**discover_headers, "Origin": "http://attacker.example"},
            json=discover_payload,
        )

    assert bad_host.status_code == 421
    assert bad_origin.status_code == 403


def test_health_endpoint_and_custom_path_discover_work_together(monkeypatch):
    """Custom --path moves /mcp while /health stays reachable under FastMCP 4."""
    app = _build_app(monkeypatch, stateless=True, json_response=True, path="/custom-mcp")

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        health = client.get("/health")
        discover = client.post(
            "/custom-mcp",
            headers={
                **MCP_HEADERS,
                "mcp-protocol-version": "2026-07-28",
                "mcp-method": "server/discover",
            },
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "server/discover",
                "params": {"_meta": _meta_2026()},
            },
        )
        default_path = client.post(
            "/mcp",
            headers={
                **MCP_HEADERS,
                "mcp-protocol-version": "2026-07-28",
                "mcp-method": "server/discover",
            },
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "server/discover",
                "params": {"_meta": _meta_2026()},
            },
        )

    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    assert discover.status_code == 200
    assert "2026-07-28" in _parse_jsonrpc(discover)["result"]["supportedVersions"]
    assert default_path.status_code == 404


@pytest.mark.asyncio
async def test_fastmcp4_tool_input_schema_available_without_deprecation_warnings():
    """FastMCP 4 / MCP SDK 2.x exposes snake_case input_schema cleanly across all tools."""
    server.apply_tool_mode("all")
    async with Client(server.mcp) as client:
        tools = await client.list_tools()

    by_name = {tool.name: tool for tool in tools}
    assert set(by_name) == set(server.registry.tags)
    for name in ("remember", "recall", "forget", "improve"):
        assert isinstance(by_name[name].input_schema, dict)
        assert "properties" in by_name[name].input_schema
