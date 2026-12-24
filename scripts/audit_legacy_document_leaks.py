"""Read-only legacy document leak audit (FR-0035).

Rescans what a Cognee deployment already holds, so secrets ingested before the
documents-only pin and the mandatory preflight scan are dispositioned finding
by finding by a human. Two inputs, either or both:

- ``--db``: the team's relational SQLite file, opened read-only. For every
  ``data`` row both files are rescanned: the stored copy, which is the text
  Cognee holds, and the original, which may have changed since. A row whose
  stored copy is not on this host is listed as unscannable, never skipped.
- ``--source-root``: host folders whose document files are rescanned.

gitleaks cannot read text inside binary formats (PDF, Office, EPUB). A binary
original is covered by the row's stored text copy; any other binary file is
listed as unscannable.

Findings use the reviewed-fingerprint format (``host_file:rule:line``) of the
team preflight, so a reviewed finding is marked as such and the same file is
reusable as the quarterly fingerprint-prune audit.

Read-only: sources and the database are only read; files are copied into a
private temporary directory for scanning, and the report may not be written
inside a scanned folder. Like ``cognee_ingest.py``, this script does not import
the ``cognee`` package; it loads the shared ``gitleaks_allowlist`` module by path.

Exit codes: 0 every finding reviewed and nothing unscannable; 1 unreviewed
findings or unscannable entries; 2 usage or input error (nothing reported).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import ModuleType
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

# Mirrors cognee.tasks.ingestion.resolve_data_directories.DOCUMENT_EXTENSIONS;
# a unit test keeps the two equal.
DOCUMENT_EXTENSIONS = frozenset(
    {
        "csv",
        "doc",
        "docx",
        "epub",
        "html",
        "htm",
        "md",
        "mdx",
        "odt",
        "odp",
        "ods",
        "pdf",
        "ppt",
        "pptx",
        "rtf",
        "rst",
        "tex",
        "txt",
        "xls",
        "xlsx",
    }
)
# Compressed or binary containers: gitleaks sees no text in them.
BINARY_EXTENSIONS = frozenset(
    {"doc", "docx", "epub", "odt", "odp", "ods", "pdf", "ppt", "pptx", "xls", "xlsx"}
)
SKIPPED_DIRECTORIES = frozenset({".git", ".venv", "node_modules", "__pycache__"})
TEAM_SLOTS = ("1", "2", "3")
CONTAINER_STORAGE_ROOT = "/cognee-storage"
SCAN_BATCH_SIZE = 500
SCAN_TIMEOUT_SECONDS = 3600


class AuditInputError(Exception):
    """Bad arguments or unreadable inputs: exit 2, no report written."""


def _load_allowlist_module() -> ModuleType:
    path = (
        Path(__file__).resolve().parents[1]
        / "cognee"
        / "modules"
        / "integrations"
        / "local_folder"
        / "gitleaks_allowlist.py"
    )
    spec = importlib.util.spec_from_file_location("cognee_gitleaks_allowlist", path)
    if spec is None or spec.loader is None:
        raise AuditInputError(f"cannot load the shared gitleaks allowlist module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_allowlist = _load_allowlist_module()


@dataclass
class HostPaths:
    """Maps container locations stored in the database to this host."""

    slots: dict[str, Path] = field(default_factory=dict)
    storage_root: Path | None = None

    def to_host(self, location: str | None) -> Path | None:
        if not location:
            return None
        text = location
        path = Path(location)
        if text.startswith("file://"):
            url_path = urlparse(text).path
            text = unquote(url_path)
            path = Path(url2pathname(url_path))
        elif "://" in text:
            return None  # s3://, http(s):// and other remote originals
        # Container locations are POSIX paths, also when this host is Windows.
        container_path = PurePosixPath(text)
        parts = container_path.parts
        if (
            container_path.is_absolute()
            and len(parts) >= 3
            and parts[1] == "sources"
            and parts[2] in TEAM_SLOTS
        ):
            host = self.slots.get(parts[2])
            return host.joinpath(*parts[3:]) if host is not None else None
        if text == CONTAINER_STORAGE_ROOT or text.startswith(f"{CONTAINER_STORAGE_ROOT}/"):
            if self.storage_root is None:
                return None
            return self.storage_root.joinpath(*parts[2:])
        # A host path already (a local, non-team install).
        return path if path.is_absolute() else None


@dataclass
class Target:
    path: Path
    origin: str  # "source-root" | "original" | "stored-copy"
    row_ids: list[str] = field(default_factory=list)


@dataclass
class AuditReport:
    findings: list[dict[str, object]] = field(default_factory=list)
    unscannable: list[dict[str, object]] = field(default_factory=list)
    scanned_files: int = 0

    def as_dict(self) -> dict[str, object]:
        unreviewed = sum(1 for finding in self.findings if not finding["reviewed"])
        return {
            "summary": {
                "scanned_files": self.scanned_files,
                "findings": len(self.findings),
                "unreviewed_findings": unreviewed,
                "unscannable": len(self.unscannable),
            },
            "findings": self.findings,
            "unscannable": self.unscannable,
        }


def _is_document(path: Path) -> bool:
    return path.suffix.lstrip(".").lower() in DOCUMENT_EXTENSIONS


def _is_binary(path: Path) -> bool:
    return path.suffix.lstrip(".").lower() in BINARY_EXTENSIONS


def _regular_file(path: Path) -> bool:
    return not path.is_symlink() and path.is_file()


def source_root_targets(root: Path, report: AuditReport) -> list[Target]:
    """Document files under ``root``; symlinks are never followed."""
    if root.is_symlink() or not root.is_dir():
        report.unscannable.append(
            {"kind": "source-root", "location": str(root), "reason": "not a directory"}
        )
        return []
    targets: list[Target] = []

    def walk_error(error: OSError) -> None:
        report.unscannable.append(
            {"kind": "source-root", "location": str(error.filename), "reason": str(error)}
        )

    for directory, subdirectories, files in os.walk(root, onerror=walk_error):
        subdirectories[:] = sorted(
            name
            for name in subdirectories
            if name not in SKIPPED_DIRECTORIES and not Path(directory, name).is_symlink()
        )
        for name in sorted(files):
            path = Path(directory, name)
            if _is_document(path) and _regular_file(path):
                targets.append(Target(path=path, origin="source-root"))
    return targets


def _data_columns(connection: sqlite3.Connection) -> set[str]:
    return {row[1] for row in connection.execute("PRAGMA table_info(data)").fetchall()}


def database_targets(
    database: Path, host_paths: HostPaths, report: AuditReport, dataset_id: str | None
) -> list[Target]:
    """Targets for each ``data`` row's stored copy and original; unreachable rows are reported."""
    if not _regular_file(database):
        raise AuditInputError(f"database is not a regular file: {database}")
    try:
        connection = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error as error:
        raise AuditInputError(f"cannot open database read-only: {error}") from error
    try:
        columns = _data_columns(connection)
        required = {"id", "original_data_location", "raw_data_location"}
        if not required <= columns:
            raise AuditInputError(f"database has no data table with columns {sorted(required)}")
        query = "SELECT id, original_data_location, raw_data_location FROM data"
        parameters: tuple[str, ...] = ()
        if dataset_id is not None:
            if "dataset_id" not in columns:
                raise AuditInputError("database data table has no dataset_id column")
            query += " WHERE replace(dataset_id, '-', '') = replace(?, '-', '')"
            parameters = (dataset_id,)
        rows = connection.execute(f"{query} ORDER BY id", parameters).fetchall()
    except sqlite3.Error as error:
        raise AuditInputError(f"cannot read the data table: {error}") from error
    finally:
        connection.close()

    targets: dict[Path, Target] = {}
    for row_id, original, raw in rows:
        row = str(row_id)
        found: dict[str, Path] = {}
        for location, origin in ((raw, "stored-copy"), (original, "original")):
            host = host_paths.to_host(location)
            if host is not None and _regular_file(host):
                found[origin] = host
        copy = found.get("stored-copy")
        if copy is None and (raw or not found):
            report.unscannable.append(
                {
                    "kind": "row",
                    "row_id": row,
                    "original_data_location": original,
                    "raw_data_location": raw,
                    "reason": "the content Cognee holds is not a file on this host",
                }
            )
        if copy is not None and not _is_binary(copy) and _is_binary(found.get("original", copy)):
            del found["original"]  # its text is the stored copy
        for origin, path in found.items():
            target = targets.setdefault(path, Target(path=path, origin=origin))
            if row not in target.row_ids:
                target.row_ids.append(row)
    return list(targets.values())


def _run_gitleaks(binary: str, scan_dir: Path, report_path: Path) -> int:
    try:
        result = subprocess.run(
            [
                binary,
                "detect",
                "--source",
                str(scan_dir),
                "--report-format",
                "json",
                "--report-path",
                str(report_path),
                "--no-git",
                "--redact",
                "--ignore-gitleaks-allow",
            ],
            capture_output=True,
            text=True,
            timeout=SCAN_TIMEOUT_SECONDS,
            check=False,
        )
    except FileNotFoundError as error:
        raise AuditInputError(f"gitleaks not found: {binary}") from error
    except subprocess.TimeoutExpired:
        return -1
    return result.returncode


def _mark_batch_unscannable(report: AuditReport, batch: list[Target], reason: str) -> None:
    for target in batch:
        report.unscannable.append({"kind": "file", "location": str(target.path), "reason": reason})


def _scan_batch(
    binary: str, batch: list[Target], reviewed: set[str], report: AuditReport, work: Path
) -> None:
    scan_dir = work / "scan"
    scan_dir.mkdir()
    staged: dict[Path, Target] = {}
    for index, target in enumerate(batch):
        destination = scan_dir / str(index) / target.path.name
        destination.parent.mkdir()
        try:
            shutil.copyfile(target.path, destination)
        except OSError as error:
            _mark_batch_unscannable(report, [target], f"cannot read: {error}")
            continue
        staged[destination.resolve()] = target
    report_path = work / "gitleaks.json"
    exit_code = _run_gitleaks(binary, scan_dir, report_path)
    if exit_code not in (0, 1):
        # Fail closed: a crashed or timed-out scan never reads as clean.
        _mark_batch_unscannable(report, list(staged.values()), f"gitleaks exit {exit_code}")
        return
    try:
        raw_findings = json.loads(report_path.read_text(encoding="utf-8") or "[]")
    except (OSError, json.JSONDecodeError):
        _mark_batch_unscannable(report, list(staged.values()), "gitleaks report unreadable")
        return
    report.scanned_files += len(staged)
    for raw in raw_findings if isinstance(raw_findings, list) else []:
        if isinstance(raw, dict):
            report.findings.append(_finding(raw, staged, reviewed))


def _finding(raw: dict, staged: dict[Path, Target], reviewed: set[str]) -> dict[str, object]:
    scanned = Path(str(raw.get("File") or ""))
    target = staged.get(scanned.resolve()) if scanned.is_absolute() else None
    host_file = str(target.path) if target is not None else str(scanned)
    rule_id = str(raw.get("RuleID") or "")
    line = raw.get("StartLine") or 0
    fingerprint = f"{host_file}:{rule_id}:{line}"
    try:
        _allowlist.fingerprint_parts(fingerprint)
        valid = True
    except ValueError:
        valid = False  # never matches the reviewed set, so it stays unreviewed
    return {
        "fingerprint": fingerprint,
        "rule": rule_id,
        "file": host_file,
        "line": line,
        "reviewed": valid and fingerprint in reviewed,
        "origin": target.origin if target is not None else "unknown",
        "row_ids": list(target.row_ids) if target is not None else [],
    }


def scan_targets(
    binary: str, targets: list[Target], reviewed: set[str], report: AuditReport
) -> None:
    binary_files = [target for target in targets if _is_binary(target.path)]
    _mark_batch_unscannable(report, binary_files, "binary format: gitleaks cannot read its text")
    targets = [target for target in targets if not _is_binary(target.path)]
    for start in range(0, len(targets), SCAN_BATCH_SIZE):
        batch = targets[start : start + SCAN_BATCH_SIZE]
        with tempfile.TemporaryDirectory(prefix="cognee-leak-audit-") as temporary:
            work = Path(temporary)
            work.chmod(0o700)
            _scan_batch(binary, batch, reviewed, report, work)


def _merge(groups: list[list[Target]]) -> list[Target]:
    merged: dict[Path, Target] = {}
    for group in groups:
        for target in group:
            existing = merged.get(target.path)
            if existing is None:
                merged[target.path] = target
            else:
                existing.row_ids.extend(target.row_ids)
                if existing.origin == "source-root":
                    existing.origin = target.origin
    return list(merged.values())


def _parse_slot(value: str) -> tuple[str, Path]:
    slot, separator, host = value.partition("=")
    if not separator or slot not in TEAM_SLOTS or not host:
        raise argparse.ArgumentTypeError("expected N=HOST_PATH with N in 1, 2, 3")
    return slot, Path(host).expanduser().resolve()


def _write_report(path: Path, content: dict[str, object], protected: list[Path]) -> None:
    resolved = path.expanduser().resolve()
    for root in protected:
        if resolved.is_relative_to(root):
            raise AuditInputError(f"report must not be written inside a scanned folder: {root}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(resolved, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(content, indent=2) + "\n")
    resolved.chmod(0o600)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only rescan of documents Cognee already holds (FR-0035)."
    )
    parser.add_argument("--db", type=Path, help="Team relational SQLite file (opened read-only).")
    parser.add_argument("--dataset-id", help="Only audit data rows of this dataset.")
    parser.add_argument(
        "--source-root",
        action="append",
        type=Path,
        default=[],
        help="Host folder whose document files are rescanned. Repeatable.",
    )
    parser.add_argument(
        "--slot",
        action="append",
        type=_parse_slot,
        default=[],
        metavar="N=HOST_PATH",
        help="Host path of container slot /sources/N (default: COGNEE_SOURCE_N_HOST).",
    )
    parser.add_argument(
        "--storage-root",
        type=Path,
        help="Host path of the container's /cognee-storage (for example ~/.cognee/<env>).",
    )
    parser.add_argument(
        "--reviewed",
        type=Path,
        help="Reviewed-fingerprints file (mode 0600), the team's gitleaks.ignore.",
    )
    parser.add_argument("--report", type=Path, required=True, help="JSON report to write (0600).")
    parser.add_argument("--gitleaks", default="gitleaks", help="gitleaks binary.")
    return parser


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.db is None and not args.source_root:
        raise AuditInputError("give --db, --source-root, or both")
    slots = {
        slot: Path(host).expanduser().resolve()
        for slot in TEAM_SLOTS
        if (host := os.getenv(f"COGNEE_SOURCE_{slot}_HOST", "").strip())
    }
    slots.update(dict(args.slot))
    storage_root = args.storage_root.expanduser().resolve() if args.storage_root else None
    host_paths = HostPaths(slots=slots, storage_root=storage_root)
    try:
        reviewed = (
            _allowlist.load_reviewed_fingerprints(args.reviewed.expanduser())
            if args.reviewed
            else set()
        )
    except ValueError as error:
        raise AuditInputError(str(error)) from error

    report = AuditReport()
    roots = [root.expanduser().resolve() for root in args.source_root]
    groups = [source_root_targets(root, report) for root in roots]
    if args.db is not None:
        groups.append(database_targets(args.db.expanduser(), host_paths, report, args.dataset_id))
    scan_targets(args.gitleaks, _merge(groups), reviewed, report)

    content = report.as_dict()
    protected = [*roots, *slots.values(), *([storage_root] if storage_root else [])]
    _write_report(args.report, content, protected)
    summary = content["summary"]
    print(json.dumps(summary))
    return 1 if summary["unreviewed_findings"] or summary["unscannable"] else 0  # type: ignore[index]


def main(argv: list[str] | None = None) -> int:
    try:
        return run(argv)
    except AuditInputError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
