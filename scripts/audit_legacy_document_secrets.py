from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import tempfile
from pathlib import Path

DOCUMENT_EXTENSIONS = {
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


def _document_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lstrip(".").lower() not in DOCUMENT_EXTENSIONS:
            continue
        if any(part in {".git", ".venv", "node_modules", "__pycache__"} for part in path.parts):
            continue
        found.append(path)
    return found


def _read_only_sqlite_rows(database: Path) -> list[str]:
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        tables = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND lower(name)='data'"
        ).fetchall()
        if not tables:
            return []
        columns = {row[1] for row in connection.execute("PRAGMA table_info(data)").fetchall()}
        location_column = next(
            (
                name
                for name in ("original_data_location", "data_location", "file_path")
                if name in columns
            ),
            None,
        )
        if location_column is None:
            return []
        return [
            str(row[0])
            for row in connection.execute(
                f"SELECT {location_column} FROM data WHERE {location_column} IS NOT NULL"
            )
        ]
    finally:
        connection.close()


def audit(root_paths: list[Path], database: Path | None) -> dict[str, object]:
    findings: list[dict[str, object]] = []
    unscannable: list[str] = []
    for root in root_paths:
        if not root.is_dir():
            unscannable.append(str(root))
            continue
        for path in _document_files(root):
            with tempfile.TemporaryDirectory(prefix="cognee-audit-") as temp_dir:
                report = Path(temp_dir) / "gitleaks.json"
                try:
                    subprocess.run(
                        [
                            "gitleaks",
                            "detect",
                            "--source",
                            str(path),
                            "--no-git",
                            "--report-format",
                            "json",
                            "--report-path",
                            str(report),
                        ],
                        check=False,
                        capture_output=True,
                        text=True,
                    )
                except OSError:
                    unscannable.append(str(path))
                    continue
                if not report.is_file():
                    continue
                for finding in json.loads(report.read_text(encoding="utf-8")):
                    findings.append(
                        {
                            "fingerprint": (
                                f"{finding.get('File', str(path))}:"
                                f"{finding.get('RuleID', 'unknown')}:"
                                f"{finding.get('StartLine', 0)}"
                            ),
                            "rule": finding.get("RuleID", "unknown"),
                            "file": str(path),
                            "line": finding.get("StartLine", 0),
                        }
                    )

    database_locations: list[str] = []
    if database is not None:
        if not database.is_file():
            unscannable.append(str(database))
        else:
            database_locations = _read_only_sqlite_rows(database)
    return {
        "findings": findings,
        "unscannable": list(dict.fromkeys(unscannable)),
        "database_locations": database_locations,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only legacy document secret audit.")
    parser.add_argument("--source-root", action="append", type=Path, required=True)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    report = audit(args.source_root, args.db)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 1 if report["findings"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
