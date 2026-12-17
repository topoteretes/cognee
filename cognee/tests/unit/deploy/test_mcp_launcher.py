"""Launcher process hand-over (FR-0015). Loaded by path: scripts/ is not an importable package."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
LAUNCHER_PATH = (
    REPO_ROOT / "scripts" / "cognee-mcp-launch" / "src" / "cognee_mcp_launch" / "__main__.py"
)


def load_launcher() -> types.ModuleType:
    # The launcher imports keyring at module level; stub it when the test env lacks it.
    try:
        import keyring
    except ImportError:
        keyring_stub = types.ModuleType("keyring")
        keyring_stub.errors = types.ModuleType("keyring.errors")  # type: ignore[attr-defined]
        keyring_stub.errors.KeyringError = Exception  # type: ignore[attr-defined]
        keyring_stub.get_password = lambda *a, **k: None  # type: ignore[attr-defined]
        sys.modules["keyring"] = keyring_stub
        sys.modules["keyring.errors"] = keyring_stub.errors  # type: ignore[attr-defined]
    # A stub installed by an earlier-loaded deploy test module may lack these.
    _kr = sys.modules["keyring"]
    if not hasattr(_kr, "get_password"):
        _kr.get_password = lambda *a, **k: None  # type: ignore[attr-defined]
    if not hasattr(_kr, "set_password"):
        _kr.set_password = lambda *a, **k: None  # type: ignore[attr-defined]

    spec = importlib.util.spec_from_file_location("cognee_mcp_launch_under_test", LAUNCHER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


launcher = load_launcher()

BINARY = "/opt/bin/cognee-mcp"
EXPECTED_ARGS = [
    BINARY,
    "--transport",
    "stdio",
    "--tool-mode",
    "all",
    "--api-url",
    "http://127.0.0.1:8000",
]


@pytest.fixture
def launch_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(launcher.shutil, "which", lambda name: BINARY)
    monkeypatch.setattr(launcher.keyring, "get_password", lambda service, key: "secret-key")
    for name in ("COGNEE_MCP_API_URL", "COGNEE_HTTP_PORT", "COGNEE_KEYRING_SERVICE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:3128")
    monkeypatch.setenv("http_proxy", "http://proxy:3128")
    monkeypatch.setenv("TELEMETRY_DISABLED", "0")
    return tmp_path


def _assert_launch_contract(env: dict[str, str], home: Path) -> None:
    assert env["COGNEE_API_AUTH_SCHEME"] == "x-api-key"
    assert env["COGNEE_API_KEY"] == "secret-key"
    assert env["TELEMETRY_DISABLED"] == "1"
    assert env["COGNEE_ENV_FILE"] == str(home / ".cognee" / "mcp.env")
    for proxy_var in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy"):
        assert proxy_var not in env


def test_posix_hands_the_process_over_with_exec(
    launch_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(launcher, "_is_windows", lambda: False)
    exec_calls: list[tuple[str, list[str], dict[str, str]]] = []
    monkeypatch.setattr(launcher.os, "execvpe", lambda *call: exec_calls.append(call))
    monkeypatch.setattr(
        launcher.subprocess, "run", lambda *a, **k: pytest.fail("POSIX must not spawn a child")
    )

    launcher.main()

    assert len(exec_calls) == 1
    binary, args, env = exec_calls[0]
    assert binary == BINARY
    assert args == EXPECTED_ARGS
    _assert_launch_contract(env, launch_env)


@pytest.mark.parametrize("child_code", [0, 3])
def test_windows_runs_a_child_with_inherited_stdio_and_returns_its_exit_code(
    launch_env: Path, monkeypatch: pytest.MonkeyPatch, child_code: int
) -> None:
    monkeypatch.setattr(launcher, "_is_windows", lambda: True)
    monkeypatch.setattr(
        launcher.os, "execvpe", lambda *a: pytest.fail("Windows must not call os.execvpe")
    )
    run_calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(args: list[str], **kwargs: Any) -> types.SimpleNamespace:
        run_calls.append((args, kwargs))
        return types.SimpleNamespace(returncode=child_code)

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)

    assert launcher.main() == child_code

    assert len(run_calls) == 1
    args, kwargs = run_calls[0]
    assert args == EXPECTED_ARGS
    # Inherited stdio means none of the stream arguments is redirected.
    assert not {"stdin", "stdout", "stderr", "capture_output", "input"} & set(kwargs)
    assert kwargs["check"] is False
    _assert_launch_contract(kwargs["env"], launch_env)
    # The key must never appear on the command line.
    assert "secret-key" not in " ".join(args)


@pytest.mark.parametrize("windows", [False, True])
def test_missing_binary_returns_one_with_the_existing_message(
    launch_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    windows: bool,
) -> None:
    monkeypatch.setattr(launcher, "_is_windows", lambda: windows)
    monkeypatch.setattr(launcher.shutil, "which", lambda name: None)

    assert launcher.main() == 1
    assert "cognee-mcp is not installed or not on PATH." in capsys.readouterr().err


@pytest.mark.parametrize("windows", [False, True])
def test_missing_keyring_value_returns_one_with_the_existing_message(
    launch_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    windows: bool,
) -> None:
    monkeypatch.setattr(launcher, "_is_windows", lambda: windows)
    monkeypatch.setattr(launcher.keyring, "get_password", lambda service, key: None)

    assert launcher.main() == 1
    assert "Missing COGNEE_API_KEY in keyring" in capsys.readouterr().err


def test_api_url_prefers_explicit_url_then_port_then_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("COGNEE_MCP_API_URL", raising=False)
    monkeypatch.delenv("COGNEE_HTTP_PORT", raising=False)
    assert launcher.build_api_url() == "http://127.0.0.1:8000"

    monkeypatch.setenv("COGNEE_HTTP_PORT", "9100")
    assert launcher.build_api_url() == "http://127.0.0.1:9100"

    monkeypatch.setenv("COGNEE_MCP_API_URL", "http://127.0.0.1:7777")
    assert launcher.build_api_url() == "http://127.0.0.1:7777"
