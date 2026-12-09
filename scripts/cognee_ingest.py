from __future__ import annotations

import argparse
import ast
import http.client
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import date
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
INGEST_IGNORE_SOURCE = (
    Path(__file__).resolve().parents[1] / "cognee" / "tasks" / "ingestion" / "ignore.py"
)

SOURCE_PATH_RE = re.compile(r"^/sources/([1-3])(?:/(.*))?$")
DEFAULT_TIMEOUT_SECONDS = 1800
SKIP_LOG_MARKER = "Skipped "
GITLEAKS_IGNORE_FILE = "gitleaks.ignore"
GITLEAKS_REPORT_FILE = "gitleaks-report.json"
GITLEAKS_REVIEW_RE = re.compile(
    r"^# reviewed (?P<date>\d{4}-\d{2}-\d{2}) (?P<reviewer>[^:]+): (?P<reason>\S.*)$"
)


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


def _glob_to_regex(body: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif body[i] == "*":
            out.append("[^/]*")
            i += 1
        elif body[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(body[i]))
            i += 1
    return "".join(out)


def directory_allowlist_regexes(
    patterns: list[str], host_path: Path, ignore_case: bool = False
) -> list[str]:
    """Gitleaks path regexes for the directory rules cognee applies, and nothing else.

    Only directory patterns (a trailing ``/``) become allowlist entries, and any pattern that is
    re-included somewhere (``!pattern``) is left out. File rules (``.env``, ``*.pem``, ``*.html``)
    are not allowlisted, so those files are still scanned: the preflight stays at least as strict
    as the ingest for everything that would actually be read.
    """
    reincluded = {p.strip()[1:].strip() for p in patterns if p.strip().startswith("!")}
    prefix = "(?i)" if ignore_case else ""
    regexes: list[str] = []
    for raw in patterns:
        line = raw.strip()
        if not line or line.startswith(("#", "!")) or not line.endswith("/"):
            continue
        if line in reincluded:
            continue
        body = line.rstrip("/").lstrip("/")
        if not body:
            continue
        converted = _glob_to_regex(body)
        if "/" in body:  # anchored to the ingestion root, like the server's matcher
            regexes.append(f"{prefix}^{re.escape(str(host_path))}/{converted}/")
        else:
            regexes.append(f"{prefix}(?:^|/){converted}/")
    return regexes


def gitleaks_config_text(host_path: Path, global_patterns: list[str]) -> tuple[str, int]:
    """A gitleaks config that scans everything except the directories cognee never ingests."""
    local_ignore = host_path / ".cogneeignore"
    local_patterns = (
        [line.strip() for line in local_ignore.read_text(encoding="utf-8").splitlines()]
        if local_ignore.exists()
        else []
    )
    regexes = (
        directory_allowlist_regexes(built_in_patterns(), host_path, ignore_case=True)
        + directory_allowlist_regexes(global_patterns, host_path)
        + directory_allowlist_regexes(local_patterns, host_path)
    )
    lines = [
        'title = "cognee ingest preflight"',
        "",
        "[extend]",
        "useDefault = true",
        "",
        "[allowlist]",
        'description = "Directories the cognee ingest skips (built-in, global and local rules)"',
        "paths = [",
        *[f"  {json.dumps(regex)}," for regex in regexes],
        "]",
        "",
    ]
    return "\n".join(lines), len(regexes)


def gitleaks_state_root(env_values: dict[str, str]) -> Path:
    home_raw = env_values.get("COGNEE_HOME_DIR", "").strip()
    if not home_raw:
        raise IngestError(
            "gitleaks preflight requires COGNEE_HOME_DIR in "
            f"{TEAM_ENV_FILE}. Start the team stack with cognee_team.py up."
        )
    state_root = Path(home_raw).expanduser().resolve().parent
    if not state_root.is_dir():
        raise IngestError(f"Gitleaks state root is missing or not a directory: {state_root}")
    for slot in range(1, 4):
        source_raw = env_values.get(f"COGNEE_SOURCE_{slot}", "").strip()
        if not source_raw:
            continue
        source_root = Path(source_raw).expanduser().resolve()
        if _paths_overlap(state_root, source_root):
            raise IngestError(
                f"Gitleaks state root overlaps COGNEE_SOURCE_{slot}: {state_root} vs {source_root}"
            )
    return state_root


def _paths_overlap(first: Path, second: Path) -> bool:
    try:
        first.relative_to(second)
        return True
    except ValueError:
        pass
    try:
        second.relative_to(first)
        return True
    except ValueError:
        return False


def _fingerprint_parts(fingerprint: str) -> tuple[str, str, int]:
    if "\n" in fingerprint or "\r" in fingerprint:
        raise ValueError("fingerprint contains a line break")
    try:
        file_name, rule_id, line_raw = fingerprint.rsplit(":", 2)
        line = int(line_raw)
    except (ValueError, TypeError) as exc:
        raise ValueError("fingerprint must end in :rule-id:line") from exc
    if not file_name or not Path(file_name).is_absolute():
        raise ValueError("fingerprint file must be absolute")
    if not rule_id or any(character.isspace() for character in rule_id):
        raise ValueError("fingerprint rule ID is empty or contains whitespace")
    if line < 1:
        raise ValueError("fingerprint line must be positive")
    return file_name, rule_id, line


def load_reviewed_fingerprints(ignore_path: Path) -> set[str]:
    if not ignore_path.exists():
        return set()
    try:
        file_stat = ignore_path.stat()
    except OSError as exc:
        raise IngestError(f"invalid suppression file: cannot inspect {ignore_path}: {exc}") from exc
    if not stat.S_ISREG(file_stat.st_mode):
        raise IngestError(f"invalid suppression file: {ignore_path} is not a regular file")
    mode = stat.S_IMODE(file_stat.st_mode)
    if mode != 0o600:
        raise IngestError(
            f"invalid suppression file: {ignore_path} must have mode 0600 (current {mode:04o})"
        )

    fingerprints: set[str] = set()
    reviewed = False
    try:
        lines = ignore_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise IngestError(f"invalid suppression file: cannot read {ignore_path}: {exc}") from exc

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            reviewed = False
            continue
        if line.startswith("#"):
            matched = GITLEAKS_REVIEW_RE.fullmatch(line)
            if matched is None:
                raise IngestError(
                    f"invalid suppression file {ignore_path}:{line_number}: "
                    "expected '# reviewed YYYY-MM-DD reviewer: reason'"
                )
            try:
                date.fromisoformat(matched.group("date"))
            except ValueError as exc:
                raise IngestError(
                    f"invalid suppression file {ignore_path}:{line_number}: invalid review date"
                ) from exc
            reviewed = True
            continue
        if not reviewed:
            raise IngestError(
                f"invalid suppression file {ignore_path}:{line_number}: "
                "fingerprint has no review comment"
            )
        if "#" in line:
            raise IngestError(
                f"invalid suppression file {ignore_path}:{line_number}: "
                "trailing comments are not allowed"
            )
        try:
            _fingerprint_parts(line)
        except ValueError as exc:
            raise IngestError(
                f"invalid suppression file {ignore_path}:{line_number}: {exc}"
            ) from exc
        if line in fingerprints:
            raise IngestError(
                f"invalid suppression file {ignore_path}:{line_number}: duplicate fingerprint"
            )
        fingerprints.add(line)
    return fingerprints


def _secure_write_json(path: Path, payload: object) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.chmod(path, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            descriptor = -1
            handle.write(json.dumps(payload, indent=2) + "\n")
    finally:
        if descriptor != -1:
            os.close(descriptor)


def _reset_gitleaks_report(report_path: Path) -> None:
    report_path.unlink(missing_ok=True)
    _secure_write_json(report_path, [])


def _parse_gitleaks_report(report_path: Path, host_path: Path) -> list[dict[str, str | int]]:
    try:
        raw_findings = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IngestError(f"gitleaks scan failed: cannot read JSON report: {exc}") from exc
    if not isinstance(raw_findings, list):
        raise IngestError("gitleaks scan failed: JSON report must contain a list")

    findings: list[dict[str, str | int]] = []
    for index, raw in enumerate(raw_findings):
        if not isinstance(raw, dict):
            raise IngestError(f"gitleaks scan failed: finding {index} is not an object")
        values: dict[str, str | int] = {}
        for field in ("RuleID", "Description", "File", "Fingerprint"):
            value = raw.get(field)
            if not isinstance(value, str) or not value:
                raise IngestError(f"gitleaks scan failed: finding {index} has invalid {field}")
            values[field] = value
        line = raw.get("StartLine")
        if isinstance(line, bool) or not isinstance(line, int) or line < 1:
            raise IngestError(f"gitleaks scan failed: finding {index} has invalid StartLine")
        values["StartLine"] = line
        try:
            file_name, rule_id, fingerprint_line = _fingerprint_parts(values["Fingerprint"])
        except ValueError as exc:
            raise IngestError(
                f"gitleaks scan failed: finding {index} has invalid Fingerprint: {exc}"
            ) from exc
        if file_name != values["File"] or rule_id != values["RuleID"] or fingerprint_line != line:
            raise IngestError(
                f"gitleaks scan failed: finding {index} has an inconsistent Fingerprint"
            )
        if not _path_under_root(file_name, host_path):
            raise IngestError(
                f"gitleaks scan failed: finding {index} is outside the scanned source"
            )
        values["Secret"] = "REDACTED"
        values["Match"] = "REDACTED"
        findings.append(values)
    return findings


def _finding_directory(host_path: Path, file_name: str) -> str:
    try:
        relative = Path(file_name).relative_to(host_path)
    except ValueError:
        return "<outside source>"
    return relative.parts[0] if len(relative.parts) > 1 else "."


def _format_gitleaks_findings(
    host_path: Path, report_path: Path, findings: list[dict[str, str | int]]
) -> str:
    rules = Counter(str(finding["RuleID"]) for finding in findings)
    directories = Counter(
        _finding_directory(host_path, str(finding["File"])) for finding in findings
    )
    lines = [
        (
            f"gitleaks findings detected: {len(findings)} unreviewed finding(s); "
            f"report: {report_path}"
        )
    ]
    lines.append("by rule:")
    lines.extend(f"  {rule}: {count}" for rule, count in sorted(rules.items()))
    lines.append("by top-level directory:")
    lines.extend(f"  {directory}: {count}" for directory, count in sorted(directories.items()))
    lines.append("findings:")
    for finding in findings:
        description = " ".join(str(finding["Description"]).split())
        lines.append(
            f"  {finding['RuleID']}  {finding['File']}:{finding['StartLine']}  "
            f"{finding['Fingerprint']}  {description}"
        )
    return "\n".join(lines)


def _path_under_root(file_name: str, root: Path) -> bool:
    try:
        Path(file_name).relative_to(root)
    except ValueError:
        return False
    return True


def run_gitleaks_scan(
    host_path: Path,
    state_root: Path,
    global_patterns: list[str] | None = None,
) -> None:
    if _paths_overlap(state_root, host_path):
        raise IngestError(
            f"Gitleaks state root overlaps the scanned source: {state_root} vs {host_path}"
        )
    report_path = state_root / GITLEAKS_REPORT_FILE
    ignore_path = state_root / GITLEAKS_IGNORE_FILE
    try:
        _reset_gitleaks_report(report_path)
    except OSError as exc:
        raise IngestError(f"gitleaks report setup failed: {exc}") from exc

    if shutil.which("gitleaks") is None:
        report_path.unlink(missing_ok=True)
        raise IngestError(
            "gitleaks unavailable: gitleaks is not installed. Install it before ingesting."
        )

    source_ignore = host_path / ".gitleaksignore"
    if source_ignore.exists():
        report_path.unlink(missing_ok=True)
        raise IngestError(f"source-controlled suppression present: {source_ignore}")

    try:
        reviewed = load_reviewed_fingerprints(ignore_path)
    except IngestError:
        report_path.unlink(missing_ok=True)
        raise

    config_text, skipped = gitleaks_config_text(
        host_path, load_global_patterns() if global_patterns is None else global_patterns
    )
    with tempfile.TemporaryDirectory(prefix="cognee-gitleaks-") as temporary:
        temporary_path = Path(temporary)
        config_path = temporary_path / "config.toml"
        empty_ignore_dir = temporary_path / "ignore"
        config_path.write_text(config_text, encoding="utf-8")
        empty_ignore_dir.mkdir()
        print(
            f"gitleaks preflight: scanning {host_path} except {skipped} directory rules cognee "
            "never ingests."
        )
        cmd = [
            "gitleaks",
            "detect",
            "--source",
            str(host_path),
            "--no-git",
            "--config",
            str(config_path),
            "--gitleaks-ignore-path",
            str(empty_ignore_dir),
            "--ignore-gitleaks-allow",
            "--redact",
            "--exit-code",
            "0",
            "--report-format",
            "json",
            "--report-path",
            str(report_path),
            "--no-banner",
            "--no-color",
        ]
        try:
            result = subprocess.run(cmd, check=False, text=True, capture_output=True)
        except OSError as exc:
            report_path.unlink(missing_ok=True)
            raise IngestError(f"gitleaks scan failed: {exc}") from exc

    if source_ignore.exists():
        report_path.unlink(missing_ok=True)
        raise IngestError(f"source-controlled suppression present: {source_ignore}")
    if result.returncode != 0:
        _secure_write_json(report_path, [])
        raise IngestError(
            f"gitleaks scan failed (exit {result.returncode}); failing closed.\n"
            + (result.stderr or "").strip()[-1500:]
        )
    try:
        findings = _parse_gitleaks_report(report_path, host_path)
        _secure_write_json(report_path, findings)
    except IngestError:
        _secure_write_json(report_path, [])
        raise

    finding_fingerprints = {str(finding["Fingerprint"]) for finding in findings}
    suppressed = reviewed & finding_fingerprints
    unreviewed = [finding for finding in findings if str(finding["Fingerprint"]) not in suppressed]
    stale = sorted(
        fingerprint
        for fingerprint in reviewed - finding_fingerprints
        if _path_under_root(_fingerprint_parts(fingerprint)[0], host_path)
    )
    if stale:
        print(f"gitleaks stale reviewed fingerprints in {ignore_path}:")
        for fingerprint in stale:
            print(f"  {fingerprint}")

    if unreviewed:
        raise IngestError(_format_gitleaks_findings(host_path, report_path, unreviewed))

    print(
        f"gitleaks preflight: passed; {len(suppressed)} reviewed finding(s) suppressed, "
        f"{skipped} directory rules skipped."
    )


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
        if exc.code in (400, 422):
            # Show the server's message only when it is one of ours about the processing
            # options: it names no secret or host path. Other 400s (strict ingest, uploads)
            # can mention paths, so they keep the generic message below.
            detail = ""
            try:
                body = json.loads(exc.read().decode("utf-8"))
                raw = body.get("detail") if isinstance(body, dict) else None
                if isinstance(raw, str) and any(
                    name in raw
                    for name in ("processing_mode", "data_per_batch", "chunks_per_batch")
                ):
                    detail = f": {raw}"[:400]
            except (OSError, ValueError):
                pass
            if detail:
                raise IngestError(
                    f"Remember request rejected with HTTP {exc.code}{detail}"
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
    parser.add_argument(
        "--documents-only",
        action="store_true",
        help="Ingest only .md, .mdx, and .html files from the repository.",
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
        env_values = parse_env_file(TEAM_ENV_FILE)
        http_port = detect_http_port(args.http_port, env_values)

        _, host_path = resolve_container_path(args.path, env_values)
        global_patterns = load_global_patterns()
        conflicts = local_reinclude_conflicts(host_path, global_patterns)
        if conflicts:
            raise IngestError(
                "Local .cogneeignore re-includes globally denied patterns: " + ", ".join(conflicts)
            )

        state_root = gitleaks_state_root(env_values)
        run_team_check(http_port=http_port)
        run_gitleaks_scan(host_path, state_root, global_patterns)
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
                documents_only=args.documents_only,
                processing_mode=args.processing_mode,
                data_per_batch=args.data_per_batch,
                chunks_per_batch=args.chunks_per_batch,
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
