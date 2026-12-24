"""Preflight hook seam and the Gitleaks hook's translation/suppression (FR-0032 P2)."""

import json
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from cognee.modules.integrations.local_folder import gitleaks_preflight
from cognee.modules.integrations.local_folder.gitleaks_allowlist import fingerprint_parts
from cognee.modules.integrations.local_folder.preflight import (
    IngestPreflightBlockedError,
    PreflightResult,
    collect_preflight_inputs,
    load_preflight_hook_from_env,
    preflight_ingest_data,
    preflight_staged_inputs,
    register_preflight_hook,
)
from cognee.tasks.ingestion.data_item import DataItem


@pytest.fixture(autouse=True)
def _reset_hook(monkeypatch):
    register_preflight_hook(None)
    monkeypatch.delenv("COGNEE_INGEST_PREFLIGHT", raising=False)
    yield
    register_preflight_hook(None)


def test_no_hook_registered_passes(monkeypatch):
    monkeypatch.setattr(
        "cognee.modules.integrations.local_folder.preflight.load_preflight_hook_from_env",
        lambda: None,
    )
    result = PreflightResult()
    assert result.status == "passed"


@pytest.mark.asyncio
async def test_blocking_hook_refuses_the_ingest(tmp_path, monkeypatch):
    def fake_load() -> None:
        return None

    monkeypatch.setattr(
        "cognee.modules.integrations.local_folder.preflight.load_preflight_hook_from_env",
        fake_load,
    )

    async def blocking_hook(scan_dir, origin_map):
        return PreflightResult(status="blocked", finding_count=2)

    register_preflight_hook(blocking_hook)
    target = tmp_path / "doc.md"
    target.write_text("token = 'x'")
    with pytest.raises(IngestPreflightBlockedError):
        await preflight_ingest_data(str(target))


@pytest.mark.asyncio
async def test_passing_hook_allows_the_ingest(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "cognee.modules.integrations.local_folder.preflight.load_preflight_hook_from_env",
        lambda: None,
    )

    async def passing_hook(scan_dir, origin_map):
        assert origin_map
        return PreflightResult(status="passed")

    register_preflight_hook(passing_hook)
    target = tmp_path / "doc.md"
    target.write_text("hello")
    await preflight_ingest_data(str(target))


def test_documents_pin_requires_gitleaks_preflight(monkeypatch):
    from cognee.modules.integrations.local_folder import preflight

    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    monkeypatch.delenv("COGNEE_INGEST_PREFLIGHT", raising=False)
    preflight._loaded_from_env = False
    with pytest.raises(RuntimeError, match="requires COGNEE_INGEST_PREFLIGHT=gitleaks"):
        preflight.validate_preflight_configuration()
    preflight._loaded_from_env = False


def test_unknown_hook_name_fails_closed(monkeypatch):
    monkeypatch.setenv("COGNEE_INGEST_PREFLIGHT", "bogus")
    from cognee.modules.integrations.local_folder import preflight

    preflight._loaded_from_env = False
    with pytest.raises(RuntimeError):
        load_preflight_hook_from_env()
    preflight._loaded_from_env = False


def _fake_scan(findings):
    def _scan(scan_dir, report_path, config_path):
        report_path.write_text(json.dumps(findings), encoding="utf-8")
        return 1 if findings else 0

    return _scan


@pytest.mark.asyncio
async def test_gitleaks_hook_translates_slots_and_suppresses_reviewed(tmp_path, monkeypatch):
    monkeypatch.setattr(gitleaks_preflight, "validate_gitleaks_installation", lambda: None)
    monkeypatch.setattr(
        gitleaks_preflight,
        "_scan_blocking",
        _fake_scan(
            [
                {
                    "RuleID": "generic-api-key",
                    "Description": "Generic API key",
                    "File": "STAGED",
                    "StartLine": 3,
                    "Fingerprint": "STAGED:generic-api-key:3",
                    "Secret": "should-never-be-stored",
                }
            ]
        ),
    )
    monkeypatch.setenv("COGNEE_SOURCE_1_HOST", "/host/docs-root")
    monkeypatch.setenv("COGNEE_GITLEAKS_REPORT_DIR", str(tmp_path / "reports"))

    staged = tmp_path / "stage" / "doc.md"
    staged.parent.mkdir(parents=True)
    staged.write_text("x")
    origin = "/sources/1/docs/doc.md"
    # Point the finding at the staged path the origin map knows.
    monkeypatch.setattr(
        gitleaks_preflight,
        "_scan_blocking",
        _fake_scan(
            [
                {
                    "RuleID": "generic-api-key",
                    "Description": "Generic API key",
                    "File": str(staged),
                    "StartLine": 3,
                    "Fingerprint": f"{staged}:generic-api-key:3",
                    "Secret": "should-never-be-stored",
                }
            ]
        ),
    )
    result = await gitleaks_preflight.gitleaks_hook(tmp_path / "stage", {staged: origin})
    assert result.blocked
    assert result.finding_count == 1
    report = json.loads(Path(result.report_ref).read_text())
    assert report[0]["File"] == "/host/docs-root/docs/doc.md"
    assert report[0]["Fingerprint"] == "/host/docs-root/docs/doc.md:generic-api-key:3"
    assert report[0]["Secret"] == "REDACTED"
    assert "should-never-be-stored" not in Path(result.report_ref).read_text()

    # The exact reviewed fingerprint (host path, mode 0600) suppresses it.
    ignore = tmp_path / "gitleaks.ignore"
    ignore.write_text(
        "# reviewed 2026-12-14 tester: false positive\n"
        "/host/docs-root/docs/doc.md:generic-api-key:3\n"
    )
    os.chmod(ignore, 0o600)
    monkeypatch.setenv("COGNEE_GITLEAKS_IGNORE_FILE", str(ignore))
    result = await gitleaks_preflight.gitleaks_hook(tmp_path / "stage", {staged: origin})
    assert not result.blocked


@pytest.mark.asyncio
async def test_gitleaks_hook_blocks_upload_origin_findings(tmp_path, monkeypatch):
    """Regression (live 2026-12-17): an upload's origin is a bare filename, so
    its fingerprint is not absolute and `fingerprint_parts` raised — the
    finding was silently skipped and a planted-secret upload was accepted.
    A non-reviewable fingerprint must count as unreviewed (fail closed)."""
    monkeypatch.setattr(gitleaks_preflight, "validate_gitleaks_installation", lambda: None)
    monkeypatch.setenv("COGNEE_GITLEAKS_REPORT_DIR", str(tmp_path / "reports"))
    monkeypatch.delenv("COGNEE_GITLEAKS_IGNORE_FILE", raising=False)
    staged = tmp_path / "stage" / "0-LEAK2.md"
    staged.parent.mkdir(parents=True)
    staged.write_text("x")
    monkeypatch.setattr(
        gitleaks_preflight,
        "_scan_blocking",
        _fake_scan(
            [
                {
                    "RuleID": "generic-api-key",
                    "Description": "Generic API key",
                    "File": str(staged),
                    "StartLine": 3,
                    "Fingerprint": f"{staged}:generic-api-key:3",
                    "Secret": "should-never-be-stored",
                }
            ]
        ),
    )
    result = await gitleaks_preflight.gitleaks_hook(tmp_path / "stage", {staged: "LEAK2.md"})
    assert result.blocked
    assert result.finding_count == 1
    report = json.loads(Path(result.report_ref).read_text())
    assert report[0]["File"] == "LEAK2.md"
    assert report[0]["Secret"] == "REDACTED"


@pytest.mark.asyncio
async def test_a_file_url_is_scanned_as_the_file_it_names(tmp_path):
    # On Windows the URL is file:///C:/..., whose path is not the file's path as it stands.
    document = tmp_path / "my notes.md"
    document.write_text("content to scan", encoding="utf-8")

    inputs = await collect_preflight_inputs(document.as_uri())

    assert inputs == [(document.resolve(), None, str(document.resolve()), document.name)]


@pytest.mark.asyncio
async def test_literal_text_is_scanned_as_text(tmp_path):
    document = tmp_path / "notes.md"
    document.write_text("not what is stored", encoding="utf-8")

    for text in (str(document), "file:///no/such/file.md"):
        inputs = await collect_preflight_inputs(DataItem(data=text, literal_text=True))
        assert [(path, content) for path, content, _, _ in inputs] == [(None, text.encode())]


@pytest.mark.asyncio
async def test_only_a_server_file_can_match_a_reviewed_fingerprint(tmp_path, monkeypatch):
    # The origin becomes the finding's file name: in the report, in the error, and in the
    # fingerprint that is looked up in the reviewed file. Callers choose texts and upload names.
    reviewed = "/sources/1/notes.md"
    text = "/sources/1".ljust(80 - len("notes.md"), "/") + "notes.md secret-value"
    upload = SimpleNamespace(filename=reviewed, read=lambda: b"secret-value")
    literal = DataItem(data=text, literal_text=True)
    monkeypatch.delenv("COGNEE_STRICT_INGEST_PATHS", raising=False)

    for item in (text, literal, "secret-value", upload):
        [(_, _, origin, _)] = await collect_preflight_inputs(item)
        host_file = gitleaks_preflight._slot_host_path(origin)
        assert "secret-value" not in origin
        with pytest.raises(ValueError, match="absolute"):
            fingerprint_parts(f"{host_file}:rule:1")


def test_gitleaks_version_gate(monkeypatch):
    monkeypatch.setenv("COGNEE_GITLEAKS_BINARY", "definitely-not-a-real-binary-xyz")
    monkeypatch.setenv("COGNEE_GITLEAKS_EXPECTED_VERSION", "8.30.1")
    with pytest.raises(RuntimeError):
        gitleaks_preflight.validate_gitleaks_installation()


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("gitleaks") is None, reason="needs the gitleaks binary")
@pytest.mark.parametrize(
    ("global_rules", "temp_folder"),
    [("tmp/\n", "tmp"), ("", ".idea")],
    ids=["global-rule", "built-in-rule"],
)
async def test_folder_rules_never_match_above_the_scan_folder(
    tmp_path, monkeypatch, global_rules, temp_folder
):
    # The scan folder is created in the system temp folder. A rule naming a folder on the way
    # there ("tmp/" for /tmp/...) must not allowlist everything that is staged.
    (tmp_path / ".cognee").mkdir()
    (tmp_path / ".cognee" / ".cogneeignore").write_text(global_rules, encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("COGNEE_GITLEAKS_REPORT_DIR", str(tmp_path / "reports"))
    monkeypatch.delenv("COGNEE_GITLEAKS_IGNORE_FILE", raising=False)
    (tmp_path / temp_folder).mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / temp_folder))
    monkeypatch.setattr(gitleaks_preflight, "validate_gitleaks_installation", lambda: None)
    register_preflight_hook(gitleaks_preflight.gitleaks_hook)
    token = "ghp_" + "aZ3kP9qL2mX7vB4nR8" + "tY1cW6dF5hJ0sGuE2i"  # not a real one

    result = await preflight_staged_inputs(
        [(None, f"token = {token}\n".encode(), "upload:notes.md", "notes.md")]
    )

    assert result.status == "blocked"
