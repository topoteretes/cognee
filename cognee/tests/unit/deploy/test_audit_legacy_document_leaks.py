"""FR-0035: the read-only legacy document leak audit script."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import secrets
import shutil
import sqlite3
import stat
import string
import sys
import types
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[4] / "scripts" / "audit_legacy_document_leaks.py"
MARKER = "LEAK-MARKER"

FAKE_GITLEAKS = f"""#!{sys.executable}
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
log = os.environ.get("FAKE_GITLEAKS_LOG")
if log:
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(args) + "\\n")
forced = os.environ.get("FAKE_GITLEAKS_EXIT")
if forced:
    sys.exit(int(forced))
source = Path(args[args.index("--source") + 1])
findings = []
for path in sorted(p for p in source.rglob("*") if p.is_file()):
    for number, line in enumerate(path.read_text(errors="replace").splitlines(), start=1):
        if "{MARKER}" in line:
            findings.append({{"File": str(path), "RuleID": "fake-rule", "StartLine": number}})
Path(args[args.index("--report-path") + 1]).write_text(json.dumps(findings))
sys.exit(1 if findings else 0)
"""


def load_audit_module() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("audit_leaks_under_test", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve string annotations through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


audit = load_audit_module()


@pytest.fixture
def fake_gitleaks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    binary = tmp_path / "bin" / "gitleaks"
    binary.parent.mkdir()
    binary.write_text(FAKE_GITLEAKS, encoding="utf-8")
    binary.chmod(0o755)
    if os.name == "nt":  # Windows ignores the shebang; start the script through a command file.
        script, binary = binary, binary.with_suffix(".cmd")
        binary.write_text(f'@"{sys.executable}" "{script}" %*\n', encoding="utf-8")
    log = tmp_path / "gitleaks-calls.jsonl"
    monkeypatch.setenv("FAKE_GITLEAKS_LOG", str(log))
    monkeypatch.delenv("FAKE_GITLEAKS_EXIT", raising=False)
    for slot in ("1", "2", "3"):
        monkeypatch.delenv(f"COGNEE_SOURCE_{slot}_HOST", raising=False)
    return binary


def _tree(root: Path) -> Path:
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "notes.md").write_text(f"intro\n{MARKER}\n", encoding="utf-8")
    (root / "docs" / "clean.txt").write_text("nothing here\n", encoding="utf-8")
    (root / "tool.py").write_text(f"{MARKER}\n", encoding="utf-8")  # not a document
    (root / ".git").mkdir()
    (root / ".git" / "leak.md").write_text(f"{MARKER}\n", encoding="utf-8")
    return root


def _report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _reviewed_file(path: Path, fingerprints: list[str]) -> Path:
    body = "".join(f"# reviewed 2026-12-23 tester: fixture\n{fp}\n\n" for fp in fingerprints)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o600)
    return path


def test_document_extensions_match_the_server_ceiling() -> None:
    from cognee.tasks.ingestion.resolve_data_directories import DOCUMENT_EXTENSIONS

    assert audit.DOCUMENT_EXTENSIONS == DOCUMENT_EXTENSIONS


def test_source_root_findings_use_host_fingerprints_and_fail_unreviewed(
    tmp_path: Path, fake_gitleaks: Path
) -> None:
    root = _tree(tmp_path / "root").resolve()
    (root / "docs" / "linked.md").symlink_to(root / "docs" / "notes.md")
    report_path = tmp_path / "out" / "report.json"

    code = audit.main(
        ["--source-root", str(root), "--report", str(report_path), "--gitleaks", str(fake_gitleaks)]
    )

    assert code == 1
    report = _report(report_path)
    assert report["summary"]["scanned_files"] == 2  # notes.md, clean.txt; no .py, .git, symlink
    [finding] = report["findings"]
    assert finding["fingerprint"] == f"{root / 'docs' / 'notes.md'}:fake-rule:2"
    assert finding["reviewed"] is False
    assert finding["origin"] == "source-root"
    if os.name != "nt":  # Windows has no POSIX file modes
        assert stat.S_IMODE(report_path.stat().st_mode) == 0o600


@pytest.mark.skipif(
    os.name == "nt", reason="a reviewed file must have mode 0600, which Windows cannot set"
)
def test_reviewed_fingerprints_clear_the_audit(tmp_path: Path, fake_gitleaks: Path) -> None:
    root = _tree(tmp_path / "root").resolve()
    reviewed = _reviewed_file(
        tmp_path / "gitleaks.ignore", [f"{root / 'docs' / 'notes.md'}:fake-rule:2"]
    )
    report_path = tmp_path / "report.json"

    code = audit.main(
        [
            "--source-root",
            str(root),
            "--reviewed",
            str(reviewed),
            "--report",
            str(report_path),
            "--gitleaks",
            str(fake_gitleaks),
        ]
    )

    assert code == 0
    assert _report(report_path)["findings"][0]["reviewed"] is True


def test_invalid_reviewed_file_is_an_input_error(tmp_path: Path, fake_gitleaks: Path) -> None:
    root = _tree(tmp_path / "root")
    reviewed = _reviewed_file(tmp_path / "gitleaks.ignore", [])
    reviewed.chmod(0o644)
    report_path = tmp_path / "report.json"

    code = audit.main(
        [
            "--source-root",
            str(root),
            "--reviewed",
            str(reviewed),
            "--report",
            str(report_path),
            "--gitleaks",
            str(fake_gitleaks),
        ]
    )

    assert code == 2
    assert not report_path.exists()


def _team_db(path: Path, rows: list[tuple[str, str | None, str | None, str]]) -> Path:
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE data (id TEXT PRIMARY KEY, original_data_location TEXT, "
        "raw_data_location TEXT, dataset_id TEXT)"
    )
    connection.executemany("INSERT INTO data VALUES (?, ?, ?, ?)", rows)
    connection.commit()
    connection.close()
    return path


def test_database_rows_rescan_originals_and_stored_copies_and_list_unscannable(
    tmp_path: Path, fake_gitleaks: Path
) -> None:
    slot_host = _tree(tmp_path / "slot2").resolve()
    storage = (tmp_path / "state").resolve()
    (storage / "data").mkdir(parents=True)
    (storage / "data" / "text_abc.txt").write_text(f"{MARKER}\n", encoding="utf-8")
    database = _team_db(
        tmp_path / "cognee_db",
        [
            ("row-original", "file:///sources/2/docs/notes.md", None, "ds-1"),
            ("row-copy", "/sources/2/docs/deleted.md", "/cognee-storage/data/text_abc.txt", "ds-1"),
            ("row-gone", "/sources/3/missing.md", "/cognee-storage/data/missing.txt", "ds-1"),
            ("row-remote", "s3://bucket/key.pdf", None, "ds-1"),
            ("row-other", "file:///sources/2/docs/notes.md", None, "ds-2"),
        ],
    )
    before = {"db": hashlib.sha256(database.read_bytes()).hexdigest(), "src": _digest(slot_host)}
    report_path = tmp_path / "report.json"

    code = audit.main(
        [
            "--db",
            str(database),
            "--dataset-id",
            "ds-1",
            "--slot",
            f"2={slot_host}",
            "--storage-root",
            str(storage),
            "--report",
            str(report_path),
            "--gitleaks",
            str(fake_gitleaks),
        ]
    )

    assert code == 1
    report = _report(report_path)
    by_origin = {finding["origin"]: finding for finding in report["findings"]}
    assert by_origin["original"]["row_ids"] == ["row-original"]
    assert by_origin["original"]["file"] == str(slot_host / "docs" / "notes.md")
    assert by_origin["stored-copy"]["row_ids"] == ["row-copy"]
    assert by_origin["stored-copy"]["file"] == str(storage / "data" / "text_abc.txt")
    unscannable_rows = {entry["row_id"] for entry in report["unscannable"]}
    assert unscannable_rows == {"row-gone", "row-remote"}
    # Read-only: the database and the sources are byte-identical afterwards.
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before["db"]
    assert _digest(slot_host) == before["src"]


def _audit_rows(tmp_path: Path, gitleaks: Path, rows: list[tuple]) -> tuple[int, dict]:
    report_path = tmp_path / "report.json"
    code = audit.main(
        [
            "--db",
            str(_team_db(tmp_path / "cognee_db", rows)),
            "--slot",
            f"1={tmp_path / 'slot'}",
            "--storage-root",
            str(tmp_path / "state"),
            "--report",
            str(report_path),
            "--gitleaks",
            str(gitleaks),
        ]
    )
    return code, _report(report_path)


@pytest.fixture
def stored(tmp_path: Path) -> Path:
    (tmp_path / "slot").mkdir()
    data = tmp_path / "state" / "data"
    data.mkdir(parents=True)
    return data.resolve()


def test_a_secret_removed_from_the_original_is_still_found_in_the_stored_copy(
    tmp_path: Path, fake_gitleaks: Path, stored: Path
) -> None:
    (tmp_path / "slot" / "notes.md").write_text("cleaned up\n", encoding="utf-8")
    (stored / "text_1.txt").write_text(f"{MARKER}\n", encoding="utf-8")

    code, report = _audit_rows(
        tmp_path,
        fake_gitleaks,
        [("row", "/sources/1/notes.md", "/cognee-storage/data/text_1.txt", "ds")],
    )

    assert code == 1
    assert [finding["origin"] for finding in report["findings"]] == ["stored-copy"]
    assert report["summary"]["scanned_files"] == 2


def test_a_missing_stored_copy_is_unscannable_even_when_the_original_is_clean(
    tmp_path: Path, fake_gitleaks: Path, stored: Path
) -> None:
    (tmp_path / "slot" / "notes.md").write_text("clean\n", encoding="utf-8")

    code, report = _audit_rows(
        tmp_path,
        fake_gitleaks,
        [("row", "/sources/1/notes.md", "/cognee-storage/data/gone.txt", "ds")],
    )

    assert code == 1
    assert [entry["row_id"] for entry in report["unscannable"]] == ["row"]


def test_a_binary_document_is_audited_through_its_stored_text(
    tmp_path: Path, fake_gitleaks: Path, stored: Path
) -> None:
    (tmp_path / "slot" / "report.pdf").write_bytes(b"%PDF")
    (stored / "text_1.txt").write_text("clean\n", encoding="utf-8")

    code, report = _audit_rows(
        tmp_path,
        fake_gitleaks,
        [("row", "/sources/1/report.pdf", "/cognee-storage/data/text_1.txt", "ds")],
    )

    assert code == 0
    assert report["summary"]["scanned_files"] == 1


def test_a_binary_document_without_stored_text_is_never_reported_as_scanned(
    tmp_path: Path, fake_gitleaks: Path
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "report.pdf").write_bytes(b"%PDF")
    report_path = tmp_path / "report.json"

    code = audit.main(
        ["--source-root", str(root), "--report", str(report_path), "--gitleaks", str(fake_gitleaks)]
    )

    assert code == 1
    report = _report(report_path)
    assert report["summary"]["scanned_files"] == 0
    assert "binary format" in report["unscannable"][0]["reason"]


def test_report_inside_a_scanned_folder_is_refused(tmp_path: Path, fake_gitleaks: Path) -> None:
    root = _tree(tmp_path / "root")

    code = audit.main(
        [
            "--source-root",
            str(root),
            "--report",
            str(root / "report.json"),
            "--gitleaks",
            str(fake_gitleaks),
        ]
    )

    assert code == 2
    assert not (root / "report.json").exists()


@pytest.mark.parametrize("exit_code", ["2", "126"])
def test_a_failed_scan_fails_closed(
    tmp_path: Path, fake_gitleaks: Path, monkeypatch: pytest.MonkeyPatch, exit_code: str
) -> None:
    root = _tree(tmp_path / "root")
    monkeypatch.setenv("FAKE_GITLEAKS_EXIT", exit_code)
    report_path = tmp_path / "report.json"

    code = audit.main(
        ["--source-root", str(root), "--report", str(report_path), "--gitleaks", str(fake_gitleaks)]
    )

    assert code == 1
    report = _report(report_path)
    assert report["summary"]["scanned_files"] == 0
    assert {entry["reason"] for entry in report["unscannable"]} == {f"gitleaks exit {exit_code}"}


def test_scan_redacts_and_ignores_inline_allow_comments(
    tmp_path: Path, fake_gitleaks: Path
) -> None:
    root = _tree(tmp_path / "root")
    report_path = tmp_path / "report.json"

    audit.main(
        ["--source-root", str(root), "--report", str(report_path), "--gitleaks", str(fake_gitleaks)]
    )

    calls = [
        json.loads(line) for line in (tmp_path / "gitleaks-calls.jsonl").read_text().splitlines()
    ]
    assert calls
    for call in calls:
        assert {"--no-git", "--redact", "--ignore-gitleaks-allow"} <= set(call)


def test_missing_gitleaks_and_missing_inputs_are_input_errors(tmp_path: Path) -> None:
    root = _tree(tmp_path / "root")
    report_path = tmp_path / "report.json"

    assert audit.main(["--report", str(report_path)]) == 2
    missing = str(tmp_path / "no-such-gitleaks")
    assert (
        audit.main(
            ["--source-root", str(root), "--report", str(report_path), "--gitleaks", missing]
        )
        == 2
    )
    assert not report_path.exists()


@pytest.mark.skipif(shutil.which("gitleaks") is None, reason="gitleaks not installed")
def test_real_gitleaks_finding_maps_back_to_the_host_file(tmp_path: Path) -> None:
    # The token is generated at run time, so no secret-shaped literal lives in the repo.
    alphabet = string.ascii_letters + string.digits
    token = "ghp_" + "".join(secrets.choice(alphabet) for _ in range(36))
    root = (tmp_path / "root").resolve()
    root.mkdir()
    (root / "leak.md").write_text(f"# notes\n\ntoken = {token}\n", encoding="utf-8")
    report_path = tmp_path / "report.json"

    code = audit.main(["--source-root", str(root), "--report", str(report_path)])

    assert code == 1
    report = _report(report_path)
    assert [finding["file"] for finding in report["findings"]] == [str(root / "leak.md")]
    assert report["findings"][0]["line"] == 3
    assert token not in report_path.read_text(encoding="utf-8")
