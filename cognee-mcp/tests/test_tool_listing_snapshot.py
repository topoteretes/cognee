"""What a client sees in ``tools/list``, pinned so that a change to it is deliberate.

Moving to FastMCP 4 changed this listing for every client without any test
failing: ``outputSchema`` disappeared and ``title`` appeared (SDK-1802). The
snapshot holds the listing in the ``default`` tool mode, which clients get
unless the server is configured otherwise, and in ``all``, which lists every
tool with its full schema.

After an intended change, rewrite the snapshot and review its diff:

    cd cognee-mcp && uv run python tests/test_tool_listing_snapshot.py
"""

import asyncio
import json
from pathlib import Path

import pytest

SNAPSHOT = Path(__file__).parent / "snapshots" / "tools_list.json"
MODES = ("default", "all")


async def _listing() -> dict[str, list[dict]]:
    from fastmcp import Client
    from src import server

    listing = {}
    try:
        for mode in MODES:
            server.apply_tool_mode(mode)
            async with Client(server.mcp) as client:
                tools = await client.list_tools()
            listing[mode] = [
                tool.model_dump(mode="json", by_alias=True, exclude_none=True)
                for tool in sorted(tools, key=lambda tool: tool.name)
            ]
    finally:
        # Importing the server installs no transform; leave it that way.
        server.apply_tool_mode("all")
    return listing


@pytest.mark.asyncio
async def test_tools_list_matches_the_snapshot():
    expected = json.loads(SNAPSHOT.read_text())

    actual = await _listing()

    assert actual == expected, (
        f"tools/list changed. If the change is intended, rewrite {SNAPSHOT.name} with "
        "`uv run python tests/test_tool_listing_snapshot.py` and review the diff."
    )


if __name__ == "__main__":
    SNAPSHOT.parent.mkdir(exist_ok=True)
    SNAPSHOT.write_text(json.dumps(asyncio.run(_listing()), indent=2, sort_keys=True) + "\n")
    print(f"wrote {SNAPSHOT}")
