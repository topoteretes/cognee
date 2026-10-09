from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import time
from fnmatch import fnmatch
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import keyring
from keyring import errors as keyring_errors

KEYRING_SERVICE = "cognee-team"
KEY_WRITE_API_KEY = "COGNEE_WRITE_API_KEY"

TEAM_DIR = Path(__file__).resolve().parents[1] / "distributed" / "deploy" / "team"
TEAM_SCRIPT = TEAM_DIR / "cognee_team.py"
TEAM_ENV_FILE = TEAM_DIR / ".env"
GLOBAL_IGNORE_FILE = TEAM_DIR / "global.cogneeignore"

SOURCE_PATH_RE = re.compile(r"^/sources/([1-3])(?:/(.*))?$")
DEFAULT_TIMEOUT_SECONDS = 1800
SKIP_LOG_MARKER = "Skipped "


class IngestError(RuntimeError):
    """Raised when secure ingestion preflight fails."""


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def resolve_container_path(container_path: str, env_values: dict[str, str]) -> tuple[int, Path]:
    matched = SOURCE_PATH_RE.match(container_path)
    if not matched:
        raise IngestError("Ingestion path must be under /sources/1, /sources/2, or /sources/3.")

    slot = int(matched.group(1))
    suffix = matched.group(2) or ""

    source_var = f"COGNEE_SOURCE_{slot}"
    host_root_raw = env_values.get(source_var, "")
    if not host_root_raw:
        raise IngestError(f"{source_var} is not configured in {TEAM_ENV_FILE}.")

    host_root = Path(host_root_raw).expanduser().resolve()
    if not host_root.exists() or not host_root.is_dir():
        raise IngestError(f"Configured source root is missing or not a directory: {host_root}")

    host_path = (host_root / suffix).resolve()
    try:
        host_path.relative_to(host_root)
    except ValueError as exc:
        raise IngestError("Resolved host path escapes the configured source root.") from exc

    if not host_path.exists() or not host_path.is_dir():
        raise IngestError(f"Target must be an existing directory: {host_path}")

    return slot, host_path


def load_global_patterns() -> list[str]:
    if not GLOBAL_IGNORE_FILE.exists():
        raise IngestError(f"Global ignore file not found: {GLOBAL_IGNORE_FILE}")

    patterns: list[str] = []
    for raw_line in GLOBAL_IGNORE_FILE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        patterns.append(line)
    return patterns


def local_reinclude_conflicts(host_path: Path, global_patterns: list[str]) -> list[str]:
    local_ignore = host_path / ".cogneeignore"
    if not local_ignore.exists():
        return []

    conflicts: list[str] = []
    for raw_line in local_ignore.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line.startswith("!"):
            continue
        reinclude_pattern = line[1:].strip()
        if not reinclude_pattern:
            continue
        for global_pattern in global_patterns:
            if fnmatch(reinclude_pattern, global_pattern) or fnmatch(
                global_pattern, reinclude_pattern
            ):
                conflicts.append(line)
                break
    return conflicts


def run_team_check(http_port: int) -> None:
    cmd = [sys.executable, str(TEAM_SCRIPT), "check", "--http-port", str(http_port)]
    result = subprocess.run(cmd, check=False, text=True)
    if result.returncode != 0:
        raise IngestError("Team deployment check failed. Fix the stack before ingesting.")


def run_gitleaks_scan(host_path: Path) -> None:
    if shutil.which("gitleaks") is None:
        raise IngestError("gitleaks is not installed. Install it before ingesting.")

    cmd = ["gitleaks", "detect", "--source", str(host_path), "--no-git"]
    result = subprocess.run(cmd, check=False, text=True, capture_output=True)
    if result.returncode != 0:
        raise IngestError("gitleaks detected potential secrets. Resolve findings before ingesting.")


def get_write_api_key() -> str:
    try:
        token = keyring.get_password(KEYRING_SERVICE, KEY_WRITE_API_KEY)
    except keyring_errors.KeyringError as exc:  # pragma: no cover - backend-specific failures
        raise IngestError(f"Keyring read failed for {KEY_WRITE_API_KEY}: {exc}") from exc

    if not token:
        raise IngestError(
            "Missing COGNEE_WRITE_API_KEY in keyring. Mint/write it before ingestion."
        )
    return token


def post_remember_request(
    http_port: int,
    container_path: str,
    dataset_name: str,
    api_key: str,
    timeout_seconds: int,
    background: bool,
) -> dict[str, object]:
    endpoint = f"http://127.0.0.1:{http_port}/api/v1/remember"
    fields: dict[str, object] = {"raw_data": [container_path], "datasetName": dataset_name}
    if background:
        fields["run_in_background"] = "true"
    form_data = urlencode(fields, doseq=True).encode("utf-8")

    request = Request(endpoint, data=form_data, method="POST")
    request.add_header("Content-Type", "application/x-www-form-urlencoded")
    request.add_header("X-Api-Key", api_key)

    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            payload = response.read().decode("utf-8")
            return json.loads(payload)
    except HTTPError as exc:
        raise IngestError(f"Remember request failed with HTTP {exc.code}.") from exc
    except (TimeoutError, URLError) as exc:
        reason = exc.reason if isinstance(exc, URLError) else exc
        if isinstance(reason, TimeoutError):
            raise IngestError(
                f"Remember request timed out after {timeout_seconds} s. The server may still be "
                "processing (the first run downloads models); check the server log or "
                "cognify_status. Use --background or a larger --timeout."
            ) from exc
        raise IngestError("Remember request failed: API is unreachable.") from exc
    except (ConnectionError, http.client.HTTPException) as exc:
        # The server accepted the request and then dropped it with no reply, for example
        # when a worker is killed for lack of memory (RemoteDisconnected).
        raise IngestError(
            "Remember request failed: the server closed the connection before answering "
            f"({type(exc).__name__}). It may have restarted or run out of memory; check "
            "`docker logs cognee-team` and `docker inspect cognee-team` (OOMKilled). Files "
            "stored before the drop stay in the dataset. Re-run with --background."
        ) from exc
    except json.JSONDecodeError as exc:
        raise IngestError("Remember request returned a response that is not JSON.") from exc


def log_dir_from_env(env_values: dict[str, str]) -> Path | None:
    home_raw = env_values.get("COGNEE_HOME_DIR", "")
    if not home_raw:
        return None
    return Path(home_raw).expanduser() / "logs"


def snapshot_log_sizes(log_dir: Path | None) -> dict[Path, int]:
    if log_dir is None or not log_dir.is_dir():
        return {}
    return {path: path.stat().st_size for path in log_dir.glob("*.log")}


def read_new_skip_lines(log_dir: Path | None, before: dict[Path, int]) -> list[str]:
    """Return skip lines the server logged after ``before`` was taken."""
    if log_dir is None or not log_dir.is_dir():
        return []

    lines: list[str] = []
    for path in sorted(log_dir.glob("*.log")):
        offset = before.get(path, 0)
        with path.open("rb") as handle:
            handle.seek(offset)
            chunk = handle.read().decode("utf-8", errors="replace")
        lines.extend(line for line in chunk.splitlines() if SKIP_LOG_MARKER in line)
    return lines


def print_result(response_payload: dict[str, object]) -> None:
    print("Ingestion request accepted.")
    for key in ("status", "dataset_name", "pipeline_run_id", "items_processed", "elapsed_seconds"):
        if key in response_payload:
            print(f"{key}: {response_payload[key]}")


def print_skip_summary(skip_lines: list[str], log_dir: Path | None) -> None:
    # The API response carries no skip fields; the server logs them when it resolves the
    # directory, and that log is bind-mounted on the host.
    if log_dir is None:
        print("skip_summary: unavailable (COGNEE_HOME_DIR is not set in .env)")
        return
    if not skip_lines:
        print(
            f"skip_summary: no skip lines found in {log_dir} (nothing skipped, or not yet logged)"
        )
        return
    print("skip_summary (from server log):")
    for line in skip_lines:
        print(f"  {line}")


def detect_http_port(cli_port: int | None, env_values: dict[str, str]) -> int:
    if cli_port is not None:
        return cli_port

    raw = env_values.get("HTTP_PORT", "8000")
    try:
        return int(raw)
    except ValueError as exc:
        raise IngestError(f"Invalid HTTP_PORT in {TEAM_ENV_FILE}: {raw!r}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Secure local ingestion helper for team cognee stack."
    )
    parser.add_argument("path", help="Container path under /sources/<n>/..., e.g. /sources/1/docs")
    parser.add_argument("--dataset", required=True, help="Dataset name for ingestion")
    parser.add_argument(
        "--http-port",
        type=int,
        default=None,
        help="API port (defaults to HTTP_PORT from distributed/deploy/team/.env)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Seconds to wait for the API (default {DEFAULT_TIMEOUT_SECONDS})",
    )
    parser.add_argument(
        "--background",
        action="store_true",
        help="Return once the files are stored; cognify continues on the server",
    )
    args = parser.parse_args()

    try:
        env_values = parse_env_file(TEAM_ENV_FILE)
        http_port = detect_http_port(args.http_port, env_values)

        _, host_path = resolve_container_path(args.path, env_values)
        global_patterns = load_global_patterns()
        conflicts = local_reinclude_conflicts(host_path, global_patterns)
        if conflicts:
            raise IngestError(
                "Local .cogneeignore re-includes globally denied patterns: " + ", ".join(conflicts)
            )

        run_team_check(http_port=http_port)
        run_gitleaks_scan(host_path)
        api_key = get_write_api_key()

        log_dir = log_dir_from_env(env_values)
        log_sizes = snapshot_log_sizes(log_dir)

        try:
            response_payload = post_remember_request(
                http_port=http_port,
                container_path=args.path,
                dataset_name=args.dataset,
                api_key=api_key,
                timeout_seconds=args.timeout,
                background=args.background,
            )
        except IngestError as exc:
            # Skips are logged before cognify starts, so show them even when the call fails.
            print(f"ERROR: {exc}", file=sys.stderr)
            time.sleep(1)
            print_skip_summary(read_new_skip_lines(log_dir, log_sizes), log_dir)
            return 1

        print_result(response_payload)
        time.sleep(1)
        print_skip_summary(read_new_skip_lines(log_dir, log_sizes), log_dir)
    except IngestError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
