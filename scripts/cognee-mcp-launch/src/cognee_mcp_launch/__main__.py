from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import keyring
from keyring import errors as keyring_errors

KEYRING_SERVICE_ENV = "COGNEE_KEYRING_SERVICE"
KEYRING_KEY_NAME = "COGNEE_API_KEY"


def _is_windows() -> bool:
    # A seam so tests can select the Windows path without patching os.name globally.
    return os.name == "nt"


def build_api_url() -> str:
    explicit_url = os.getenv("COGNEE_MCP_API_URL")
    if explicit_url:
        return explicit_url

    port = os.getenv("COGNEE_HTTP_PORT", "8000")
    return f"http://127.0.0.1:{port}"


def ensure_empty_env_file() -> str:
    env_file = Path.home() / ".cognee" / "mcp.env"
    env_file.parent.mkdir(parents=True, exist_ok=True)
    if not env_file.exists():
        env_file.write_text("", encoding="utf-8")
    return str(env_file)


def load_api_key() -> str:
    service_name = os.getenv(KEYRING_SERVICE_ENV, "cognee-team")
    try:
        token = keyring.get_password(service_name, KEYRING_KEY_NAME)
    except keyring_errors.KeyringError as exc:  # pragma: no cover - backend-specific failures
        raise RuntimeError(f"Unable to read keyring value {KEYRING_KEY_NAME}: {exc}") from exc

    if not token:
        raise RuntimeError(
            "Missing COGNEE_API_KEY in keyring. Mint and store the key before launching."
        )
    return token


def main() -> int:
    binary = shutil.which("cognee-mcp")
    if not binary:
        print("cognee-mcp is not installed or not on PATH.", file=sys.stderr)
        return 1

    try:
        token = load_api_key()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    launch_env = os.environ.copy()
    launch_env["COGNEE_API_AUTH_SCHEME"] = "x-api-key"
    launch_env["COGNEE_API_KEY"] = token
    launch_env["TELEMETRY_DISABLED"] = "1"
    launch_env["COGNEE_ENV_FILE"] = ensure_empty_env_file()

    # Always disable host proxy passthrough for local loopback traffic.
    for proxy_var in (
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "ALL_PROXY",
        "https_proxy",
        "http_proxy",
        "all_proxy",
    ):
        launch_env.pop(proxy_var, None)

    args = [
        binary,
        "--transport",
        "stdio",
        "--tool-mode",
        "all",
        "--api-url",
        build_api_url(),
    ]

    if _is_windows():
        # os.execvpe on Windows starts a new process and ends this one, so the MCP client sees
        # its stdio server exit. Keep this process alive as the parent instead. The child
        # inherits stdin/stdout/stderr, and subprocess.run kills it if this process is
        # interrupted. The API key travels in the child's environment only, never in argv.
        return subprocess.run(args, env=launch_env, check=False).returncode

    os.execvpe(binary, args, launch_env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
