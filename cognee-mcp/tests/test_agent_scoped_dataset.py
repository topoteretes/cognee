"""Agent-scoped default dataset under FastMCP 4 / MCP SDK 2.x (#6831).

The default dataset comes from the connected client's ``client_info.name``,
read through ``fastmcp.server.dependencies.get_context()``. These tests drive a
real in-memory FastMCP client so the request context is the one the SDK builds,
not a mock of it.
"""

import importlib
import sys
from pathlib import Path

import pytest
from fastmcp import Client, FastMCP
from mcp.types import Implementation

MCP_ROOT = Path(__file__).resolve().parents[1]  # cognee-mcp/
if str(MCP_ROOT) not in sys.path:
    sys.path.insert(0, str(MCP_ROOT))

server = importlib.import_module("src.server")


def _probe_server() -> FastMCP:
    probe = FastMCP("scope-probe")

    @probe.tool
    def default_dataset() -> str:
        return server._agent_scoped_default_dataset()

    return probe


async def _default_dataset_for(client_name: str) -> str:
    client = Client(_probe_server(), client_info=Implementation(name=client_name, version="1.0.0"))
    async with client:
        result = await client.call_tool("default_dataset", {})
    return result.data


@pytest.mark.asyncio
async def test_default_dataset_uses_client_name(monkeypatch):
    monkeypatch.delenv("COGNEE_MCP_AGENT_SCOPED", raising=False)

    assert await _default_dataset_for("cursor-vscode (via mcp-remote 0.1.37)") == (
        "cursor_vscode_memory"
    )


@pytest.mark.asyncio
async def test_default_dataset_ignores_client_name_when_scoping_disabled(monkeypatch):
    monkeypatch.setenv("COGNEE_MCP_AGENT_SCOPED", "false")

    assert await _default_dataset_for("cursor-vscode") == "main_dataset"


def test_default_dataset_outside_request_is_main_dataset(monkeypatch):
    monkeypatch.delenv("COGNEE_MCP_AGENT_SCOPED", raising=False)

    assert server._agent_scoped_default_dataset() == "main_dataset"
