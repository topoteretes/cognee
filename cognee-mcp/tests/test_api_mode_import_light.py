"""API mode must start without importing the cognee SDK (FR-0016).

Importing any ``cognee.*`` module runs ``cognee/__init__.py`` and loads the whole
SDK. That made a cold API-mode start take 33.9 s on macOS, close to or past
Claude Desktop's 60 s ``initialize`` limit. These tests import the server in a
fresh interpreter, because the mode is fixed at import time and this test
process has already imported the server in direct mode (see conftest).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from src._mode import api_mode_requested

MCP_ROOT = Path(__file__).resolve().parents[1]

_PROBE = """
import json, sys
sys.argv = ["cognee-mcp", *json.loads(sys.argv[1])]
import src.server as server
server.logger.info("probe log line")
loaded = sorted(m for m in sys.modules if m == "cognee" or m.startswith("cognee."))
sys.stderr.write("PROBE-RESULT " + json.dumps({"api_mode": server.API_MODE, "loaded": loaded}) + "\\n")
"""


def _import_server(args: list[str], tmp_path: Path) -> tuple[dict, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("COGNEE_BASE_URL", "COGNEE_API_KEY")}
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("")
    env["COGNEE_ENV_FILE"] = str(empty_env)
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, json.dumps(args)],
        cwd=MCP_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    line = next(x for x in proc.stderr.splitlines() if x.startswith("PROBE-RESULT "))
    return json.loads(line.removeprefix("PROBE-RESULT ")), proc.stdout


def test_api_mode_imports_no_cognee_module(tmp_path):
    result, stdout = _import_server(["--api-url", "http://127.0.0.1:9"], tmp_path)
    assert result["api_mode"] is True
    assert result["loaded"] == []
    # stdout is the JSON-RPC channel; the light logger must use stderr only.
    assert stdout == ""


def test_direct_mode_still_loads_cognee(tmp_path):
    result, _ = _import_server([], tmp_path)
    assert result["api_mode"] is False
    assert "cognee.shared.logging_utils" in result["loaded"]


@pytest.mark.parametrize(
    ("argv", "environ", "expected"),
    [
        (["--api-url", "http://127.0.0.1:8000"], {}, True),
        (["--api-url=http://127.0.0.1:8000"], {}, True),
        (["--transport", "stdio"], {"COGNEE_BASE_URL": "http://127.0.0.1:8000"}, True),
        (["--transport", "stdio", "--tool-mode", "all"], {}, False),
        (["--serve-url", "https://example.invalid"], {}, False),
        (["--api-url", ""], {}, False),
    ],
)
def test_api_mode_requested(argv, environ, expected):
    assert api_mode_requested(argv, environ) is expected
