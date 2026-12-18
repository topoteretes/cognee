"""The team stack's Gitleaks preflight hook (FR-0032 D2, P2 — proprietary).

Scans a staging directory with the generated allowlist, translates findings
through the origin map and the slot host paths (``COGNEE_SOURCE_<n>_HOST``)
to the host paths reviewed fingerprints use, applies the read-only reviewed
file, and writes a redacted per-run report (mode 0600). Any unreviewed
finding blocks the run whole. The binary is version-pinned: a missing or
wrong-version gitleaks refuses startup (fail closed).

Environment:
- ``COGNEE_GITLEAKS_BINARY`` (default ``gitleaks``)
- ``COGNEE_GITLEAKS_EXPECTED_VERSION`` (default ``8.30.1``)
- ``COGNEE_GITLEAKS_IGNORE_FILE`` — the reviewed-fingerprints file (mounted
  read-only on the team stack); unset means nothing is reviewed.
- ``COGNEE_GITLEAKS_REPORT_DIR`` — writable per-run report directory.
"""

import asyncio
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from uuid import uuid4

from cognee.shared.logging_utils import get_logger

from .gitleaks_allowlist import (
    directory_allowlist_regexes,
    fingerprint_parts,
    gitleaks_config_text,
    load_reviewed_fingerprints,
)
from .preflight import PreflightResult

logger = get_logger("local_folder.gitleaks_preflight")

DEFAULT_EXPECTED_VERSION = "8.30.1"


def _binary() -> str:
    return os.getenv("COGNEE_GITLEAKS_BINARY", "gitleaks")


def _expected_version() -> str:
    return os.getenv("COGNEE_GITLEAKS_EXPECTED_VERSION", DEFAULT_EXPECTED_VERSION).strip()


def _version_output(binary: str) -> str:
    result = subprocess.run(
        [binary, "version"], capture_output=True, text=True, timeout=30, check=False
    )
    return (result.stdout or result.stderr or "").strip()


def validate_gitleaks_installation() -> None:
    """Fail closed unless the pinned gitleaks binary is present and current."""
    binary = _binary()
    if shutil.which(binary) is None and not Path(binary).is_file():
        raise RuntimeError(
            f"COGNEE_INGEST_PREFLIGHT=gitleaks but {binary!r} is not installed; refusing to start"
        )
    try:
        output = _version_output(binary)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"gitleaks version check failed: {error}") from error
    match = re.search(r"\d+\.\d+\.\d+", output)
    found = match.group(0) if match else ""
    if found != _expected_version():
        raise RuntimeError(
            f"gitleaks {_expected_version()} is required (found {found or output!r}); "
            "refusing to start"
        )


def _slot_host_path(origin: str) -> str:
    """Map a container path under ``/sources/<n>`` to its host path, if a slot env pins it."""
    path = Path(origin)
    parts = path.parts
    if (
        len(parts) >= 3
        and parts[0] == "/"
        and parts[1] == "sources"
        and parts[2] in ("1", "2", "3")
    ):
        host = os.getenv(f"COGNEE_SOURCE_{parts[2]}_HOST", "").strip()
        if host:
            suffix = Path(*parts[3:]) if len(parts) > 3 else Path()
            return str(Path(host) / suffix)
    return origin


def _report_dir() -> Path:
    raw = os.getenv("COGNEE_GITLEAKS_REPORT_DIR", "").strip()
    directory = Path(raw) if raw else Path(tempfile.gettempdir()) / "cognee-gitleaks-reports"
    directory.mkdir(parents=True, exist_ok=True)
    try:
        directory.chmod(0o700)
    except OSError:
        pass
    return directory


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


def _scan_blocking(scan_dir: Path, report_path: Path, config_path: Path) -> int:
    result = subprocess.run(
        [
            _binary(),
            "detect",
            "--source",
            str(scan_dir),
            "--config",
            str(config_path),
            "--report-format",
            "json",
            "--report-path",
            str(report_path),
            "--no-git",
            "--ignore-gitleaks-allow",
        ],
        capture_output=True,
        text=True,
        timeout=3600,
        check=False,
    )
    return result.returncode


async def gitleaks_hook(scan_dir: Path, origin_map: dict[Path, str]) -> PreflightResult:
    """Scan ``scan_dir``; block on any finding not in the reviewed file."""
    from cognee.tasks.ingestion.ignore import BUILT_IN_PATTERNS, _global_ignore_text

    validate_gitleaks_installation()
    run_token = uuid4().hex[:12]
    report_path = _report_dir() / f"gitleaks-report-{run_token}.json"
    config_text, _skipped = gitleaks_config_text(
        scan_dir,
        global_patterns=[
            line.strip()
            for line in _global_ignore_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ],
        built_in_patterns=list(BUILT_IN_PATTERNS),
    )
    # The allowlist regexes are rooted at the scan dir, which is a staging
    # copy — directory rules still apply relative to it.
    _ = directory_allowlist_regexes  # generation lives in the shared module

    ignore_raw = os.getenv("COGNEE_GITLEAKS_IGNORE_FILE", "").strip()
    try:
        reviewed = load_reviewed_fingerprints(Path(ignore_raw)) if ignore_raw else set()
    except ValueError as error:
        return PreflightResult(
            status="blocked",
            finding_count=1,
            report_ref=str(report_path),
            details=[f"reviewed-fingerprints file invalid: {error}"],
        )

    with tempfile.TemporaryDirectory(prefix="cognee-gitleaks-cfg-") as temporary:
        config_path = Path(temporary) / "gitleaks.toml"
        config_path.write_text(config_text, encoding="utf-8")
        _secure_write_json(report_path, [])
        exit_code = await asyncio.to_thread(_scan_blocking, scan_dir, report_path, config_path)

    if exit_code not in (0, 1):
        return PreflightResult(
            status="blocked",
            finding_count=1,
            report_ref=str(report_path),
            details=[f"gitleaks scan failed (exit {exit_code}); failing closed"],
        )

    try:
        raw_findings = json.loads(report_path.read_text(encoding="utf-8") or "[]")
    except (OSError, json.JSONDecodeError):
        return PreflightResult(
            status="blocked",
            finding_count=1,
            report_ref=str(report_path),
            details=["gitleaks report unreadable; failing closed"],
        )
    if not isinstance(raw_findings, list):
        raw_findings = []

    findings: list[dict] = []
    unreviewed = 0
    for raw in raw_findings:
        if not isinstance(raw, dict):
            continue
        scanned_file = str(raw.get("File") or "")
        origin = origin_map.get(Path(scanned_file))
        if origin is None:
            # The finding's file is under the scan dir; recover the relative part.
            try:
                relative = Path(scanned_file).relative_to(scan_dir)
                origin = str(scan_dir / relative)
            except ValueError:
                origin = scanned_file
        host_file = _slot_host_path(origin)
        rule_id = str(raw.get("RuleID") or "")
        line = raw.get("StartLine") or 0
        fingerprint = f"{host_file}:{rule_id}:{line}"
        try:
            fingerprint_parts(fingerprint)
            fingerprint_valid = True
        except ValueError:
            # Uploads and literal text have no absolute host path, so their
            # fingerprint is not reviewable — but the finding is real. An
            # invalid fingerprint can never match the reviewed set, so it
            # must count as unreviewed (fail closed), never be skipped:
            # skipping it let planted-secret uploads through unscanned
            # (live 2026-12-17).
            fingerprint_valid = False
        redacted = {
            "RuleID": rule_id,
            "Description": " ".join(str(raw.get("Description") or "").split()),
            "File": host_file,
            "StartLine": line,
            "Fingerprint": fingerprint,
            "Secret": "REDACTED",
            "Match": "REDACTED",
        }
        findings.append(redacted)
        if not fingerprint_valid or fingerprint not in reviewed:
            unreviewed += 1

    _secure_write_json(report_path, findings)
    if unreviewed:
        return PreflightResult(
            status="blocked",
            finding_count=unreviewed,
            report_ref=str(report_path),
            details=[f"{f['RuleID']} {f['File']}:{f['StartLine']}" for f in findings[:5]],
        )
    return PreflightResult(status="passed", finding_count=0, report_ref=str(report_path))
