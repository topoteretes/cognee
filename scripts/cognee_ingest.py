from __future__ import annotations

import argparse
import ast
import http.client
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import types
from datetime import date
from fnmatch import fnmatch
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

import keyring
from keyring import errors as keyring_errors

KEY_WRITE_API_KEY = "COGNEE_WRITE_API_KEY"

TEAM_DIR = Path(__file__).resolve().parents[1] / "distributed" / "deploy" / "team"
TEAM_SCRIPT = TEAM_DIR / "cognee_team.py"
GLOBAL_IGNORE_FILE = TEAM_DIR / "global.cogneeignore"
INGEST_IGNORE_SOURCE = (
    Path(__file__).resolve().parents[1] / "cognee" / "tasks" / "ingestion" / "ignore.py"
)

SOURCE_PATH_RE = re.compile(r"^/sources/([1-3])(?:/(.*))?$")
DEFAULT_TIMEOUT_SECONDS = 1800
GITLEAKS_IGNORE_FILE = "gitleaks.ignore"
GITLEAKS_REPORT_FILE = "gitleaks-report.json"
GITLEAKS_REVIEW_RE = re.compile(
    r"^# reviewed (?P<date>\d{4}-\d{2}-\d{2}) (?P<reviewer>[^:]+): (?P<reason>\S.*)$"
)


class IngestError(RuntimeError):
    """Raised when secure ingestion preflight fails."""


def _load_module(name: str, path: Path) -> types.ModuleType:
    """Load a repository file by path, so this script never imports the cognee package."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise IngestError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


_team = _load_module("cognee_team_deploy", TEAM_SCRIPT)


def load_stack(env_name: str) -> tuple[Any, dict[str, str]]:
    """The stack started with ``cognee_team.py up --env-name`` and the settings it saved."""
    try:
        stack = _team.Stack(env_name)
        _team.require_known_stack(stack)
    except _team.TeamDeployError as exc:
        raise IngestError(str(exc)) from exc
    return stack, _team.parse_env_file(stack.env_file)


def resolve_container_path(container_path: str, env_values: dict[str, str]) -> tuple[int, Path]:
    matched = SOURCE_PATH_RE.match(container_path)
    if not matched:
        raise IngestError("Ingestion path must be under /sources/1, /sources/2, or /sources/3.")

    slot = int(matched.group(1))
    suffix = matched.group(2) or ""

    source_var = f"COGNEE_SOURCE_{slot}"
    host_root_raw = env_values.get(source_var, "")
    if not host_root_raw:
        raise IngestError(
            f"No folder is mounted at /sources/{slot}. Run cognee_team.py up again with --source."
        )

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


_NESTED_SCAN_PRUNE = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__"})


def _ignore_files_under(host_path: Path) -> list[Path]:
    """Root and nested `.cogneeignore` files (FR-0033), skipping dependency trees."""
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(host_path):
        dirnames[:] = [d for d in dirnames if d not in _NESTED_SCAN_PRUNE]
        if ".cogneeignore" in filenames:
            found.append(Path(dirpath) / ".cogneeignore")
    return found


def local_reinclude_conflicts(host_path: Path, global_patterns: list[str]) -> list[str]:
    conflicts: list[str] = []
    for local_ignore in _ignore_files_under(host_path):
        where = (
            ""
            if local_ignore.parent == host_path
            else f" ({local_ignore.parent.relative_to(host_path)})"
        )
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
                    conflicts.append(f"{line}{where}")
                    break
    return conflicts


def default_ignore_template_text() -> str:
    """The standard template text, read from its source like built_in_patterns()."""
    tree = ast.parse(INGEST_IGNORE_SOURCE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "DEFAULT_COGNEEIGNORE_TEXT"
                for t in node.targets
            )
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            return node.value.value
    raise IngestError(
        "DEFAULT_COGNEEIGNORE_TEXT not found; cannot create a standard .cogneeignore."
    )


def reconcile_host_cogneeignore(host_path: Path, choice: str | None, from_file: str | None) -> None:
    """FR-0033 host-side gate: the target folder must carry a `.cogneeignore`."""
    target = host_path / ".cogneeignore"
    if target.exists():
        return
    if from_file:
        text = Path(from_file).expanduser().read_text(encoding="utf-8")
        choice = "custom"
    elif choice is None and sys.stdin.isatty():
        print(f"No .cogneeignore at {target}. Cognee would create the standard one there.")
        answer = input("Choose [1] default template, [2] deny/block: ").strip().lower()
        choice = "default" if answer in ("1", "default") else "deny"
    if choice == "custom" and not from_file:
        raise IngestError(
            f"Blocked: custom .cogneeignore for {host_path} needs --cogneeignore-from <file> "
            "in non-interactive runs. Create the file at the target root, then retry."
        )
    if choice != "default" and choice != "custom":
        raise IngestError(
            f"Blocked: `.cogneeignore` is required to ingest {host_path} and creation was "
            "declined or unavailable. Create the standard file with --cogneeignore default, "
            f"or place any `.cogneeignore` (an empty one is accepted) at {target}, then retry."
        )
    text = default_ignore_template_text() if choice == "default" else text
    fd, temp_name = tempfile.mkstemp(dir=host_path, prefix=".cogneeignore-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        try:
            os.link(temp_name, target)
        except FileExistsError:
            pass
    finally:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
    print(f"Created .cogneeignore at {target}")


def run_team_check(env_name: str, http_port: int) -> None:
    cmd = [sys.executable, str(TEAM_SCRIPT), "check", "--env-name", env_name]
    cmd += ["--http-port", str(http_port)]
    result = subprocess.run(cmd, check=False, text=True)
    if result.returncode != 0:
        raise IngestError("Team deployment check failed. Fix the stack before ingesting.")


def built_in_patterns() -> list[str]:
    """The server's built-in skip patterns, read from its source so the two cannot drift.

    Importing ``cognee`` here would load the whole package, so the tuple is parsed instead. Only
    string literals count; the ignore file's own name is a constant and is not a directory rule.
    """
    try:
        tree = ast.parse(INGEST_IGNORE_SOURCE.read_text(encoding="utf-8"))
    except (OSError, SyntaxError) as exc:
        raise IngestError(f"Cannot read the built-in ignore patterns: {exc}") from exc
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "BUILT_IN_PATTERNS" for t in node.targets)
            and isinstance(node.value, ast.Tuple)
        ):
            return [
                element.value
                for element in node.value.elts
                if isinstance(element, ast.Constant) and isinstance(element.value, str)
            ]
    raise IngestError("BUILT_IN_PATTERNS not found; cannot build the gitleaks allowlist.")


# The single allowlist implementation, shared with the server.
_gitleaks_allowlist = _load_module(
    "cognee_gitleaks_allowlist",
    Path(__file__).resolve().parents[1]
    / "cognee"
    / "modules"
    / "integrations"
    / "local_folder"
    / "gitleaks_allowlist.py",
)
_glob_to_regex = _gitleaks_allowlist.glob_to_regex


def directory_allowlist_regexes(
    patterns: list[str], host_path: Path, ignore_case: bool = False
) -> list[str]:
    return _gitleaks_allowlist.directory_allowlist_regexes(patterns, host_path, ignore_case)


def gitleaks_config_text(host_path: Path, global_patterns: list[str]) -> tuple[str, int]:
    """A gitleaks config that scans everything except the directories cognee never ingests."""
    return _gitleaks_allowlist.gitleaks_config_text(host_path, global_patterns, built_in_patterns())


def _fingerprint_parts(fingerprint: str) -> tuple[str, str, int]:
    return _gitleaks_allowlist.fingerprint_parts(fingerprint)


def load_reviewed_fingerprints(ignore_path: Path) -> set[str]:
    try:
        return _gitleaks_allowlist.load_reviewed_fingerprints(ignore_path)
    except ValueError as exc:
        raise IngestError(str(exc)) from exc


def get_write_api_key(service: str) -> str:
    try:
        token = keyring.get_password(service, KEY_WRITE_API_KEY)
    except keyring_errors.KeyringError as exc:  # pragma: no cover - backend-specific failures
        raise IngestError(f"Keyring read failed for {KEY_WRITE_API_KEY}: {exc}") from exc

    if not token:
        raise IngestError(
            f"Missing {KEY_WRITE_API_KEY} in keyring service {service!r}. Mint/write it "
            "before ingestion."
        )
    return token


PROCESSING_MODES = ("parallel", "sequential")


def positive_int(value: str) -> int:
    """argparse ``type=`` for controls that must be a positive integer."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value!r}") from None
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return number


def check_processing_options(
    processing_mode: str | None,
    data_per_batch: int | None,
    chunks_per_batch: int | None,
) -> None:
    """Reject a conflicting combination before gitleaks, the stack check, or any request.

    Mirrors ``cognee.modules.cognify.processing_mode.check_processing_request``, which the
    server applies again (HTTP 400). This script stays stdlib-only, so it cannot import it.
    Sequential means one data item at a time; a chunk batch above 1 is allowed (FR-0026).
    """
    if processing_mode not in (None, "parallel", "sequential"):
        raise IngestError(
            f"Invalid --processing-mode {processing_mode!r}; expected parallel, sequential, or none."
        )

    for name, value in (
        ("--data-per-batch", data_per_batch),
        ("--chunks-per-batch", chunks_per_batch),
    ):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise IngestError(f"{name} must be a positive integer, got {value!r}")

    if processing_mode != "sequential":
        return
    if data_per_batch is not None and data_per_batch > 1:
        raise IngestError(
            "--processing-mode sequential processes one data item at a time, so it cannot be "
            f"combined with --data-per-batch={data_per_batch}. Drop the value (or pass 1), or "
            "use --processing-mode parallel. --chunks-per-batch may be raised with sequential."
        )


def _error_detail(exc: HTTPError) -> str:
    try:
        body = json.loads(exc.read().decode("utf-8"))
    except (OSError, ValueError):
        return ""
    if isinstance(body, dict):
        detail = body.get("detail")
        if isinstance(detail, str):
            return detail
        if detail is not None:
            return json.dumps(detail)
    return ""


def _conflicting_files(detail: str) -> list[str]:
    """File names named in a 409 DocumentUpdateRequired detail, one per line when listed."""
    names: list[str] = []
    for line in detail.replace(",", "\n").splitlines():
        cleaned = line.strip(" \t-•\"'")
        if cleaned and ("." in cleaned or "/" in cleaned):
            names.append(cleaned)
    return names


def post_remember_request(
    http_port: int,
    container_path: str,
    dataset_name: str,
    api_key: str,
    timeout_seconds: int,
    background: bool,
    documents_only: bool = False,
    processing_mode: str | None = None,
    data_per_batch: int | None = None,
    chunks_per_batch: int | None = None,
) -> dict[str, object]:
    endpoint = f"http://127.0.0.1:{http_port}/api/v1/remember"
    fields: dict[str, object] = {"raw_data": [container_path], "datasetName": dataset_name}
    if background:
        fields["run_in_background"] = "true"
    if documents_only:
        fields["documents_only"] = "true"
    if processing_mode is not None:
        fields["processing_mode"] = processing_mode
    if data_per_batch is not None:
        fields["data_per_batch"] = str(data_per_batch)
    if chunks_per_batch is not None:
        fields["chunks_per_batch"] = str(chunks_per_batch)
    form_data = urlencode(fields, doseq=True).encode("utf-8")

    request = Request(endpoint, data=form_data, method="POST")
    request.add_header("Content-Type", "application/x-www-form-urlencoded")
    request.add_header("X-Api-Key", api_key)

    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            payload = response.read().decode("utf-8")
            return json.loads(payload)
    except HTTPError as exc:
        detail = _error_detail(exc)
        if exc.code == 409:
            files = _conflicting_files(detail)
            listing = "\n".join(f"  {name}" for name in files) if files else "  (see server detail)"
            raise IngestError(
                "Documents changed since their last ingest (HTTP 409); nothing was written:\n"
                f"{listing}\n"
                f"detail: {detail[:400]}\n"
                "Create a folder source for this root and sync it instead:\n"
                f"  python scripts/cognee_ingest.py source add --root {container_path} "
                f"--dataset-id <dataset-id-for-{dataset_name}>\n"
                "  python scripts/cognee_ingest.py sync preview <source-id>\n"
                "  python scripts/cognee_ingest.py sync run <source-id>"
            ) from exc
        if exc.code == 400 and "preflight" in detail.lower():
            raise IngestError(
                f"Remember request refused by the server-side preflight scan (HTTP 400): "
                f"{detail[:400]}"
            ) from exc
        # Show the server's message only when it is one of ours about the processing
        # options: it names no secret or host path. Other 400s (strict ingest, uploads)
        # can mention paths, so they keep the generic message below.
        if exc.code in (400, 422) and any(
            name in detail for name in ("processing_mode", "data_per_batch", "chunks_per_batch")
        ):
            raise IngestError(
                f"Remember request rejected with HTTP {exc.code}: {detail[:400]}"
            ) from exc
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
            "`docker logs` and `docker inspect` (OOMKilled) for the stack's API container. Files "
            "stored before the drop stay in the dataset. Re-run with --background."
        ) from exc
    except json.JSONDecodeError as exc:
        raise IngestError("Remember request returned a response that is not JSON.") from exc


def print_result(response_payload: dict[str, object]) -> None:
    print("Ingestion request accepted.")
    for key in ("status", "dataset_name", "pipeline_run_id", "items_processed", "elapsed_seconds"):
        if key in response_payload:
            print(f"{key}: {response_payload[key]}")


SUBCOMMANDS = ("source", "sync", "schedule")


def api_request(
    http_port: int,
    api_key: str,
    method: str,
    path: str,
    payload: dict[str, object] | None = None,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, object]:
    """One REST call to the local-folder API; the server's refusal is the message."""
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = Request(f"http://127.0.0.1:{http_port}/api/v1{path}", data=body, method=method)
    request.add_header("X-Api-Key", api_key)
    if body is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            raw = response.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except HTTPError as exc:
        detail = _error_detail(exc)
        raise IngestError(f"{method} {path} failed with HTTP {exc.code}: {detail[:400]}") from exc
    except (TimeoutError, URLError, ConnectionError, http.client.HTTPException) as exc:
        raise IngestError(
            f"{method} {path} failed: API is unreachable ({type(exc).__name__})."
        ) from exc
    except json.JSONDecodeError as exc:
        raise IngestError(f"{method} {path} returned a response that is not JSON.") from exc


def _print_payload(payload: dict[str, object]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


def _print_counts(run: dict[str, object]) -> None:
    print(
        f"run {run.get('id')}  state={run.get('state')}  mode={run.get('mode')}  trigger={run.get('trigger')}"
    )
    counts = run.get("counts") or {}
    if isinstance(counts, dict):
        for name in ("new", "changed", "incomplete", "unchanged", "missing", "skipped"):
            if name in counts:
                print(f"  {name}: {counts[name]}")
    if run.get("scan_status"):
        print(f"  scan: {run['scan_status']} ({run.get('scan_finding_count', 0)} finding(s))")
    if run.get("error_message"):
        print(f"  error: {run.get('error_class')}: {run['error_message']}")


def _options_from_args(args: argparse.Namespace) -> dict[str, object]:
    options: dict[str, object] = {}
    # Tri-state (FR-0035): omitted leaves the server default (prose under the
    # documents-only pin) or, on edit, the stored value; an explicit False widens
    # a source to every document type and must be sent.
    documents_only = getattr(args, "documents_only", None)
    if documents_only is not None:
        options["documents_only"] = documents_only
    for name in ("processing_mode", "data_per_batch", "chunks_per_batch"):
        value = getattr(args, name, None)
        if value is not None:
            options[name] = value
    if getattr(args, "exclude", None):
        options["exclude"] = list(args.exclude)
    if getattr(args, "node_set", None):
        options["node_set"] = list(args.node_set)
    if getattr(args, "cogneeignore", None):
        options["cogneeignore_choice"] = args.cogneeignore
    if getattr(args, "cogneeignore_from", None):
        options["custom_cogneeignore_text"] = (
            Path(args.cogneeignore_from).expanduser().read_text(encoding="utf-8")
        )
        options["cogneeignore_choice"] = "custom"
    return options


def _add_option_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--documents-only",
        dest="documents_only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "--documents-only: only .md/.mdx/.html. --no-documents-only: every document "
            "type (pdf, docx, xlsx, pptx, txt, csv, ...); code stays refused by the "
            "server's COGNEE_DOCUMENTS_ONLY pin. Omitted: the server default (prose "
            "under the pin), or the stored value on edit."
        ),
    )
    parser.add_argument("--processing-mode", choices=PROCESSING_MODES, default=None)
    parser.add_argument("--data-per-batch", type=positive_int, default=None)
    parser.add_argument("--chunks-per-batch", type=positive_int, default=None)
    parser.add_argument(
        "--exclude", action="append", default=None, help="Repeatable exclude pattern."
    )
    parser.add_argument(
        "--node-set", action="append", default=None, help="Repeatable node set label."
    )
    parser.add_argument(
        "--cogneeignore",
        choices=["default", "custom", "deny"],
        default=None,
        help="FR-0033 reconcile choice when the source root has no .cogneeignore.",
    )
    parser.add_argument(
        "--cogneeignore-from",
        default=None,
        metavar="FILE",
        help="Copy this file into the source root as its custom .cogneeignore.",
    )


def run_subcommand(argv: list[str]) -> int:
    """``source``/``sync``/``schedule`` subcommands over the local-folder REST API (FR-0032 P3).

    Exit codes: 0 success, 1 refusal or failure, 2 usage (argparse).
    """
    parser = argparse.ArgumentParser(prog="cognee_ingest.py")
    parser.add_argument("--http-port", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    groups = parser.add_subparsers(dest="group", required=True)

    source = groups.add_parser("source")
    _team.add_env_name_argument(source)
    source_sub = source.add_subparsers(dest="source_command", required=True)
    add_parser = source_sub.add_parser("add")
    add_parser.add_argument("--root", required=True, help="Container root under /sources/<n>/...")
    add_parser.add_argument("--dataset-id", required=True)
    _add_option_args(add_parser)
    source_sub.add_parser("list")
    show_parser = source_sub.add_parser("show")
    show_parser.add_argument("source_id")
    edit_parser = source_sub.add_parser("edit")
    edit_parser.add_argument("source_id")
    _add_option_args(edit_parser)
    rebind_parser = source_sub.add_parser("rebind")
    rebind_parser.add_argument("source_id")
    remove_parser = source_sub.add_parser("remove")
    remove_parser.add_argument("source_id")
    remove_parser.add_argument("--forget-documents", action="store_true")

    sync = groups.add_parser("sync")
    _team.add_env_name_argument(sync)
    sync_sub = sync.add_subparsers(dest="sync_command", required=True)
    for name in ("preview", "run", "stop", "status"):
        sub = sync_sub.add_parser(name)
        sub.add_argument("source_id")
        if name in ("preview", "run"):
            sub.add_argument(
                "--cogneeignore",
                choices=["default", "custom", "deny"],
                default=None,
                help="FR-0033: reconcile the source root's .cogneeignore host-side first.",
            )
            sub.add_argument(
                "--cogneeignore-from",
                default=None,
                metavar="FILE",
                help="Copy this file into the source root as its custom .cogneeignore.",
            )
    history_parser = sync_sub.add_parser("history")
    history_parser.add_argument("source_id")
    history_parser.add_argument("--run", default=None, help="Run id (default: latest)")

    schedule = groups.add_parser("schedule")
    _team.add_env_name_argument(schedule)
    schedule_sub = schedule.add_subparsers(dest="schedule_command", required=True)
    set_parser = schedule_sub.add_parser("set")
    set_parser.add_argument("source_id")
    set_parser.add_argument("--interval-minutes", type=int, required=True)
    set_parser.add_argument("--weekdays", default=None, help="Comma list 0 (Mon) .. 6 (Sun).")
    set_parser.add_argument("--timezone", default="UTC")
    for name in ("pause", "resume", "clear"):
        sub = schedule_sub.add_parser(name)
        sub.add_argument("source_id")

    args = parser.parse_args(argv)
    try:
        check_processing_options(
            getattr(args, "processing_mode", None),
            getattr(args, "data_per_batch", None),
            getattr(args, "chunks_per_batch", None),
        )
        stack, env_values = load_stack(args.env_name)
        http_port = detect_http_port(args.http_port, env_values)
        api_key = get_write_api_key(stack.instance)
        base = "/integrations/local_folder"

        if args.group == "source":
            if args.source_command == "add":
                _slot, host_path = resolve_container_path(args.root, env_values)
                reconcile_host_cogneeignore(host_path, args.cogneeignore, args.cogneeignore_from)
                payload = api_request(
                    http_port,
                    api_key,
                    "POST",
                    f"{base}/sources",
                    {
                        "root": args.root,
                        "dataset_id": args.dataset_id,
                        "options": _options_from_args(args),
                    },
                    args.timeout,
                )
            elif args.source_command == "list":
                payload = api_request(
                    http_port, api_key, "GET", f"{base}/sources", None, args.timeout
                )
            elif args.source_command == "show":
                payload = api_request(
                    http_port,
                    api_key,
                    "GET",
                    f"{base}/sources/{args.source_id}",
                    None,
                    args.timeout,
                )
            elif args.source_command == "edit":
                payload = api_request(
                    http_port,
                    api_key,
                    "PATCH",
                    f"{base}/sources/{args.source_id}",
                    _options_from_args(args),
                    args.timeout,
                )
            elif args.source_command == "rebind":
                payload = api_request(
                    http_port,
                    api_key,
                    "POST",
                    f"{base}/sources/{args.source_id}/rebind",
                    {},
                    args.timeout,
                )
            else:  # remove
                suffix = "?forget_documents=true" if args.forget_documents else ""
                payload = api_request(
                    http_port,
                    api_key,
                    "DELETE",
                    f"{base}/sources/{args.source_id}{suffix}",
                    None,
                    args.timeout,
                )
            _print_payload(payload)
            return 0

        if args.group == "sync":
            if args.sync_command in ("preview", "run"):
                # FR-0033: reconcile host-side before the server previews/applies
                # (the container mount is read-only; the server cannot write).
                source_view = api_request(
                    http_port,
                    api_key,
                    "GET",
                    f"{base}/sources/{args.source_id}",
                    None,
                    args.timeout,
                )
                root_uri = str(source_view.get("root_uri") or "")
                container_root = urlparse(root_uri).path if root_uri else ""
                _slot, host_path = resolve_container_path(container_root, env_values)
                reconcile_host_cogneeignore(host_path, args.cogneeignore, args.cogneeignore_from)
            if args.sync_command == "preview":
                _print_payload(
                    api_request(
                        http_port,
                        api_key,
                        "POST",
                        f"{base}/sources/{args.source_id}/preview",
                        {"trigger": "cli"},
                        args.timeout,
                    )
                )
            elif args.sync_command == "run":
                _print_payload(
                    api_request(
                        http_port,
                        api_key,
                        "POST",
                        f"{base}/sources/{args.source_id}/sync",
                        {"trigger": "cli"},
                        args.timeout,
                    )
                )
            elif args.sync_command == "stop":
                _print_payload(
                    api_request(
                        http_port,
                        api_key,
                        "POST",
                        f"{base}/sources/{args.source_id}/stop",
                        {},
                        args.timeout,
                    )
                )
            elif args.sync_command == "status":
                source_view = api_request(
                    http_port,
                    api_key,
                    "GET",
                    f"{base}/sources/{args.source_id}",
                    None,
                    args.timeout,
                )
                _print_payload(source_view)
                if isinstance(source_view.get("last_run"), dict):
                    _print_counts(source_view["last_run"])
            else:  # history
                if args.run:
                    run = api_request(
                        http_port, api_key, "GET", f"{base}/runs/{args.run}", None, args.timeout
                    )
                else:
                    runs = api_request(
                        http_port,
                        api_key,
                        "GET",
                        f"{base}/sources/{args.source_id}/runs?limit=1",
                        None,
                        args.timeout,
                    )
                    rows = runs.get("runs") or []
                    if not rows:
                        print("no runs yet")
                        return 0
                    run = rows[0]
                _print_counts(run)
                offset = 0
                while True:
                    page = api_request(
                        http_port,
                        api_key,
                        "GET",
                        f"{base}/runs/{run['id']}/files?offset={offset}&limit=200",
                        None,
                        args.timeout,
                    )
                    files = page.get("files") or []
                    if not files:
                        break
                    for row in files:
                        print(
                            f"  {row.get('relative_path')}  {row.get('class')}  {row.get('planned_action')}  {row.get('outcome')}"
                        )
                    offset += len(files)
            return 0

        # schedule
        policy_path = f"/integrations/local_folder/sync/policy?account_id={args.source_id}"
        if args.schedule_command == "set":
            body: dict[str, object] = {
                "interval_minutes": args.interval_minutes,
                "timezone": args.timezone,
            }
            if args.weekdays:
                body["weekdays"] = [int(day) for day in args.weekdays.split(",") if day.strip()]
            _print_payload(api_request(http_port, api_key, "PUT", policy_path, body, args.timeout))
        elif args.schedule_command == "pause":
            _print_payload(
                api_request(http_port, api_key, "POST", f"{policy_path}/pause", {}, args.timeout)
            )
        elif args.schedule_command == "resume":
            _print_payload(
                api_request(http_port, api_key, "POST", f"{policy_path}/resume", {}, args.timeout)
            )
        else:  # clear
            api_request(http_port, api_key, "DELETE", policy_path, None, args.timeout)
            print("schedule cleared")
        return 0
    except IngestError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def detect_http_port(cli_port: int | None, env_values: dict[str, str]) -> int:
    if cli_port is not None:
        return cli_port

    raw = env_values.get("HTTP_PORT", "8000")
    try:
        return int(raw)
    except ValueError as exc:
        raise IngestError(f"Invalid HTTP_PORT in the saved stack settings: {raw!r}") from exc


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] in SUBCOMMANDS:
        return run_subcommand(sys.argv[1:])
    parser = argparse.ArgumentParser(
        description="Secure local ingestion helper for team cognee stack."
    )
    parser.add_argument("path", help="Container path under /sources/<n>/..., e.g. /sources/1/docs")
    parser.add_argument("--dataset", required=True, help="Dataset name for ingestion")
    _team.add_env_name_argument(parser)
    parser.add_argument(
        "--http-port",
        type=int,
        default=None,
        help="API port (defaults to the port the stack was started with)",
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
    parser.add_argument(
        "--documents-only",
        dest="documents_only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "--documents-only: only .md, .mdx and .html files from the repository. "
            "Omitted or --no-documents-only: every document type the server allows "
            "(the COGNEE_DOCUMENTS_ONLY pin is the server's setting, not this shell's)."
        ),
    )
    parser.add_argument(
        "--cogneeignore",
        choices=["default", "custom", "deny"],
        default=None,
        help=(
            "FR-0033: when the target folder has no .cogneeignore, create the standard "
            "template ('default'), copy --cogneeignore-from as custom, or block ('deny'). "
            "Default: prompt on a TTY, otherwise block."
        ),
    )
    parser.add_argument(
        "--cogneeignore-from",
        default=None,
        metavar="FILE",
        help="Copy this file into the target folder as its custom .cogneeignore.",
    )
    parser.add_argument(
        "--processing-mode",
        choices=PROCESSING_MODES,
        default=None,
        help=(
            "'sequential' makes cognify process one data item and one GLiNER runtime batch at a "
            "time (for 16 GB hosts); --chunks-per-batch sets how many chunks share one storage "
            "batch (default: the server's COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH, 16). Default mode: "
            "the server's COGNIFY_PROCESSING_MODE (parallel). Not combinable with "
            "--data-per-batch above 1."
        ),
    )
    parser.add_argument(
        "--data-per-batch",
        type=positive_int,
        default=None,
        help="Maximum data items cognify processes concurrently (server default 20).",
    )
    parser.add_argument(
        "--chunks-per-batch",
        type=positive_int,
        default=None,
        help="Chunks per cognify task batch (server default 36).",
    )
    args = parser.parse_args()

    try:
        check_processing_options(args.processing_mode, args.data_per_batch, args.chunks_per_batch)
        stack, env_values = load_stack(args.env_name)
        http_port = detect_http_port(args.http_port, env_values)

        _, host_path = resolve_container_path(args.path, env_values)
        reconcile_host_cogneeignore(host_path, args.cogneeignore, args.cogneeignore_from)
        global_patterns = load_global_patterns()
        conflicts = local_reinclude_conflicts(host_path, global_patterns)
        if conflicts:
            raise IngestError(
                "Local .cogneeignore re-includes globally denied patterns: " + ", ".join(conflicts)
            )

        # The secret scan and skip accounting run on the server now (FR-0032):
        # this script no longer scans the folder or reads the server log.
        run_team_check(env_name=stack.name, http_port=http_port)
        api_key = get_write_api_key(stack.instance)

        try:
            response_payload = post_remember_request(
                http_port=http_port,
                container_path=args.path,
                dataset_name=args.dataset,
                api_key=api_key,
                timeout_seconds=args.timeout,
                background=args.background,
                documents_only=args.documents_only is True,
                processing_mode=args.processing_mode,
                data_per_batch=args.data_per_batch,
                chunks_per_batch=args.chunks_per_batch,
            )
        except IngestError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

        print_result(response_payload)
    except IngestError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
