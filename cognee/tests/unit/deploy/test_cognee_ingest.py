from __future__ import annotations

import http.client
import importlib.util
import json
import stat
import sys
import types
from pathlib import Path
from typing import Self
from urllib.error import URLError

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT_PATH = REPO_ROOT / "scripts" / "cognee_ingest.py"


def load_ingest_module() -> types.ModuleType:
    # The script imports keyring at module level; stub it when the test env lacks it.
    try:
        import keyring
    except ImportError:
        keyring_stub = types.ModuleType("keyring")
        keyring_stub.errors = types.ModuleType("keyring.errors")  # type: ignore[attr-defined]
        keyring_stub.errors.KeyringError = Exception  # type: ignore[attr-defined]
        sys.modules["keyring"] = keyring_stub
        sys.modules["keyring.errors"] = keyring_stub.errors  # type: ignore[attr-defined]

    spec = importlib.util.spec_from_file_location("cognee_ingest_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ingest = load_ingest_module()


def post(**overrides: object) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "http_port": 8000,
        "container_path": "/sources/1/docs",
        "dataset_name": "d",
        "api_key": "k",
        "timeout_seconds": 5,
        "background": False,
    }
    kwargs.update(overrides)
    return ingest.post_remember_request(**kwargs)


def test_timeout_becomes_ingest_error_not_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_timeout(*_args: object, **_kwargs: object) -> None:
        raise TimeoutError("timed out")

    monkeypatch.setattr(ingest, "urlopen", raise_timeout)

    with pytest.raises(ingest.IngestError, match="timed out after 5 s"):
        post()


def test_wrapped_timeout_is_also_reported_as_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_wrapped(*_args: object, **_kwargs: object) -> None:
        raise URLError(TimeoutError("timed out"))

    monkeypatch.setattr(ingest, "urlopen", raise_wrapped)

    with pytest.raises(ingest.IngestError, match="timed out"):
        post()


def test_unreachable_api_is_not_called_a_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_refused(*_args: object, **_kwargs: object) -> None:
        raise URLError(ConnectionRefusedError("refused"))

    monkeypatch.setattr(ingest, "urlopen", raise_refused)

    with pytest.raises(ingest.IngestError, match="unreachable"):
        post()


@pytest.mark.parametrize(
    "error",
    [
        http.client.RemoteDisconnected("Remote end closed connection without response"),
        ConnectionResetError("reset by peer"),
        http.client.IncompleteRead(b"partial"),
    ],
    ids=["remote-disconnected", "connection-reset", "incomplete-read"],
)
def test_dropped_connection_becomes_ingest_error_not_traceback(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    # A killed server worker (for example out of memory) drops the connection with no reply.
    def raise_dropped(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(ingest, "urlopen", raise_dropped)

    with pytest.raises(ingest.IngestError, match="closed the connection"):
        post()


def test_dropped_connection_message_is_not_called_a_timeout_or_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_dropped(*_args: object, **_kwargs: object) -> None:
        raise http.client.RemoteDisconnected("no response")

    monkeypatch.setattr(ingest, "urlopen", raise_dropped)

    with pytest.raises(ingest.IngestError) as excinfo:
        post()
    assert "timed out" not in str(excinfo.value)
    assert "unreachable" not in str(excinfo.value)
    assert "docker logs" in str(excinfo.value)


def test_background_flag_is_sent_only_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[bytes] = []

    class FakeResponse:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"status": "running"}'

    def fake_urlopen(request: object, timeout: int) -> FakeResponse:
        sent.append(request.data)  # type: ignore[attr-defined]
        return FakeResponse()

    monkeypatch.setattr(ingest, "urlopen", fake_urlopen)

    post(background=False)
    post(background=True)

    assert b"run_in_background" not in sent[0]
    assert b"run_in_background=true" in sent[1]


def test_documents_only_flag_is_sent_only_when_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[bytes] = []

    class FakeResponse:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"status": "completed"}'

    def fake_urlopen(request: object, timeout: int) -> FakeResponse:
        sent.append(request.data)  # type: ignore[attr-defined]
        return FakeResponse()

    monkeypatch.setattr(ingest, "urlopen", fake_urlopen)

    post(documents_only=False)
    post(documents_only=True)

    assert b"documents_only" not in sent[0]
    assert b"documents_only=true" in sent[1]


def test_skip_lines_come_only_from_bytes_written_after_the_snapshot(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    old_log = log_dir / "old.log"
    old_log.write_text("Skipped 9 files (old run)\n", encoding="utf-8")

    before = ingest.snapshot_log_sizes(log_dir)

    with old_log.open("a", encoding="utf-8") as handle:
        handle.write("unrelated line\nSkipped 3 files (3 .cogneeignore: *.pem, .env)\n")
    (log_dir / "new.log").write_text("Skipped 1 files (new file)\n", encoding="utf-8")

    lines = ingest.read_new_skip_lines(log_dir, before)

    assert lines == [
        "Skipped 1 files (new file)",
        "Skipped 3 files (3 .cogneeignore: *.pem, .env)",
    ]


def test_skip_lines_are_empty_without_a_log_dir() -> None:
    assert ingest.read_new_skip_lines(None, {}) == []
    assert ingest.log_dir_from_env({}) is None


# --- FR-0025: processing mode ---------------------------------------------------------------


def _capture_requests(monkeypatch: pytest.MonkeyPatch) -> list[bytes]:
    sent: list[bytes] = []

    class FakeResponse:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"status": "completed"}'

    def fake_urlopen(request: object, timeout: int) -> FakeResponse:
        sent.append(request.data)  # type: ignore[attr-defined]
        return FakeResponse()

    monkeypatch.setattr(ingest, "urlopen", fake_urlopen)
    return sent


def test_processing_fields_are_sent_only_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _capture_requests(monkeypatch)

    post()
    post(processing_mode="sequential")
    post(data_per_batch=1, chunks_per_batch=1)

    for field in (b"processing_mode", b"data_per_batch", b"chunks_per_batch"):
        assert field not in sent[0]
    assert b"processing_mode=sequential" in sent[1]
    assert b"data_per_batch" not in sent[1]
    assert b"data_per_batch=1" in sent[2]
    assert b"chunks_per_batch=1" in sent[2]


def test_processing_option_rejection_detail_is_shown_to_the_operator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    from urllib.error import HTTPError

    def reject(request: object, timeout: int) -> None:
        raise HTTPError(
            "http://x",
            400,
            "Bad Request",
            {},  # type: ignore[arg-type]
            io.BytesIO(b'{"detail": "processing_mode=sequential cannot be combined"}'),
        )

    monkeypatch.setattr(ingest, "urlopen", reject)

    with pytest.raises(ingest.IngestError, match="HTTP 400: processing_mode=sequential"):
        post(processing_mode="sequential")


def test_other_http_errors_still_do_not_echo_the_response_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    from urllib.error import HTTPError

    def fail(request: object, timeout: int) -> None:
        raise HTTPError(
            "http://x",
            500,
            "boom",
            {},  # type: ignore[arg-type]
            io.BytesIO(b'{"detail": "secret /Users/someone/path"}'),
        )

    monkeypatch.setattr(ingest, "urlopen", fail)

    with pytest.raises(ingest.IngestError) as error:
        post()
    assert str(error.value) == "Remember request failed with HTTP 500."


@pytest.mark.parametrize(
    "mode,data,chunks",
    [("sequential", 20, None), ("sequential", 2, None), ("sequential", 2, 2)],
)
def test_conflicting_processing_options_are_rejected_before_any_request(
    mode: str, data: int | None, chunks: int | None
) -> None:
    with pytest.raises(ingest.IngestError, match="cannot be combined"):
        ingest.check_processing_options(mode, data, chunks)


@pytest.mark.parametrize(
    "mode,data,chunks",
    [
        (None, None, None),
        ("sequential", None, None),
        ("sequential", 1, 1),
        ("sequential", None, 16),
        ("parallel", 50, 50),
    ],
)
def test_compatible_processing_options_are_accepted(
    mode: str | None, data: int | None, chunks: int | None
) -> None:
    ingest.check_processing_options(mode, data, chunks)


def test_helper_rules_match_the_server_rules() -> None:
    # The helper is stdlib-only and re-implements the check; this pins it to the server's.
    from cognee.modules.cognify.processing_mode import ProcessingModeError, check_processing_request

    cases = [
        (mode, data, chunks)
        for mode in (None, "parallel", "sequential")
        for data in (None, 1, 2, 20)
        for chunks in (None, 1, 2, 36)
    ]
    for mode, data, chunks in cases:
        try:
            check_processing_request(mode, data, chunks)
            server_rejects = False
        except ProcessingModeError:
            server_rejects = True
        try:
            ingest.check_processing_options(mode, data, chunks)
            helper_rejects = False
        except ingest.IngestError:
            helper_rejects = True
        assert helper_rejects == server_rejects, (mode, data, chunks)


@pytest.mark.parametrize("bad", ["0", "-1", "x", "1.5"])
def test_helper_positive_int_rejects_bad_values(bad: str) -> None:
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        ingest.positive_int(bad)
    assert ingest.positive_int("3") == 3


@pytest.mark.parametrize(
    "mode,data,chunks",
    [
        ("serial", None, None),
        ("sequential", 0, None),
        ("parallel", True, None),
        ("parallel", None, -1),
    ],
)
def test_helper_rejects_bad_modes_and_numeric_values(
    mode: str, data: int | None, chunks: int | None
) -> None:
    with pytest.raises(ingest.IngestError):
        ingest.check_processing_options(mode, data, chunks)


def test_unrelated_400_detail_is_not_echoed(monkeypatch: pytest.MonkeyPatch) -> None:
    # Other 400s (strict ingest, uploads) can name host paths; only processing-option messages
    # are shown.
    import io
    from urllib.error import HTTPError

    def reject(request: object, timeout: int) -> None:
        raise HTTPError(
            "http://x",
            400,
            "Bad Request",
            {},  # type: ignore[arg-type]
            io.BytesIO(b'{"detail": "Path /Users/someone/secret is outside allowed roots"}'),
        )

    monkeypatch.setattr(ingest, "urlopen", reject)

    with pytest.raises(ingest.IngestError) as error:
        post()
    assert str(error.value) == "Remember request failed with HTTP 400."
    assert "/Users/someone" not in str(error.value)


# gitleaks preflight controls (FR-0024, FR-0026)

import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402


def _matches(regexes: list[str], path: str) -> bool:
    return any(re.search(regex, path) for regex in regexes)


def test_built_in_patterns_are_read_from_the_server_source_without_importing_cognee() -> None:
    patterns = ingest.built_in_patterns()

    assert {".git/", ".venv/", "venv/", "node_modules/", "__pycache__/"} <= set(patterns)
    assert ".cogneeignore" not in patterns  # a Name node in the source, not a literal


def test_only_directory_rules_become_allowlist_paths(tmp_path: Path) -> None:
    regexes = ingest.directory_allowlist_regexes(
        [".local-cache/", ".env", "*.pem", "*.html", "*.tfstate"], tmp_path
    )

    assert len(regexes) == 1  # file rules are still scanned
    assert _matches(regexes, f"{tmp_path}/OPENSRC/cognee/.local-cache/uv/a.md")
    assert not _matches(regexes, f"{tmp_path}/OPENSRC/local-cache/a.md")
    assert not _matches(regexes, f"{tmp_path}/docs/not.local-cache.md")


def test_glob_and_anchored_directory_rules(tmp_path: Path) -> None:
    regexes = ingest.directory_allowlist_regexes(
        ["*-worktrees/", "**/build/lib/", "a/b/"], tmp_path
    )

    assert _matches(regexes, f"{tmp_path}/ProjectMeta-worktrees/x/docs/a.md")
    assert not _matches(regexes, f"{tmp_path}/ProjectMeta/worktrees-notes/a.md")
    assert _matches(regexes, f"{tmp_path}/pkg/build/lib/x.py")
    assert _matches(regexes, f"{tmp_path}/a/b/file.md")  # anchored to the root
    assert not _matches(regexes, f"{tmp_path}/other/a/b/file.md")


def test_a_reincluded_directory_is_not_allowlisted(tmp_path: Path) -> None:
    regexes = ingest.directory_allowlist_regexes([".cache/", "!.cache/", "dist/"], tmp_path)

    assert not _matches(regexes, f"{tmp_path}/x/.cache/a.md")
    assert _matches(regexes, f"{tmp_path}/x/dist/a.md")


def test_built_in_rules_are_case_insensitive_like_the_server(tmp_path: Path) -> None:
    regexes = ingest.directory_allowlist_regexes(["node_modules/"], tmp_path, ignore_case=True)

    assert _matches(regexes, f"{tmp_path}/web/Node_Modules/pkg/README.md")


def test_config_extends_only_the_default_ruleset(tmp_path: Path) -> None:
    text, count = ingest.gitleaks_config_text(tmp_path, [".cache/"])
    assert "useDefault = true" in text
    assert count >= 2  # built-ins plus the global rule

    source_config = tmp_path / ".gitleaks.toml"
    source_config.write_text("this is not valid toml\n")
    text, _ = ingest.gitleaks_config_text(tmp_path, [".cache/"])
    assert "useDefault = true" in text
    assert str(source_config) not in text


def test_config_includes_the_target_directorys_own_cogneeignore(tmp_path: Path) -> None:
    (tmp_path / ".cogneeignore").write_text("scratch/\n*.html\n")

    text, _ = ingest.gitleaks_config_text(tmp_path, [])

    assert "scratch" in text
    assert "html" not in text


def _finding(
    file_path: Path,
    *,
    rule_id: str = "generic-api-key",
    line: int = 1,
    description: str = "Generic API key",
    secret: str = "sk_live_unredacted",
) -> dict[str, object]:
    return {
        "RuleID": rule_id,
        "Description": description,
        "File": str(file_path),
        "StartLine": line,
        "Fingerprint": f"{file_path}:{rule_id}:{line}",
        "Secret": secret,
        "Match": f'token = "{secret}"',
    }


def _run_with_result(
    monkeypatch: pytest.MonkeyPatch,
    *,
    returncode: int = 0,
    stderr: str = "",
    report: object = (),
) -> list[list[str]]:
    calls: list[list[str]] = []
    monkeypatch.setattr(ingest.shutil, "which", lambda _: "/usr/bin/gitleaks")

    def fake_run(cmd: list[str], **_: object) -> types.SimpleNamespace:
        calls.append(cmd)
        config = Path(cmd[cmd.index("--config") + 1])
        assert config.exists()  # present while gitleaks runs
        ignore_dir = Path(cmd[cmd.index("--gitleaks-ignore-path") + 1])
        assert ignore_dir.is_dir()
        assert not any(ignore_dir.iterdir())
        report_path = Path(cmd[cmd.index("--report-path") + 1])
        if isinstance(report, str):
            report_path.write_text(report, encoding="utf-8")
        elif report != ():
            report_path.write_text(json.dumps(report), encoding="utf-8")
        return types.SimpleNamespace(returncode=returncode, stderr=stderr, stdout="")

    monkeypatch.setattr(ingest.subprocess, "run", fake_run)
    return calls


def _state_and_source(tmp_path: Path) -> tuple[Path, Path]:
    state_root = tmp_path / ".cognee" / "test"
    state_root.mkdir(parents=True)
    host_path = tmp_path / "source"
    host_path.mkdir()
    return state_root, host_path


def _scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    report: object = (),
    returncode: int = 0,
    stderr: str = "",
) -> tuple[Path, Path, list[list[str]]]:
    state_root, host_path = _state_and_source(tmp_path)
    calls = _run_with_result(monkeypatch, report=report, returncode=returncode, stderr=stderr)
    return state_root, host_path, calls


def test_state_root_comes_from_cognee_home_dir(tmp_path: Path) -> None:
    state_root = tmp_path / ".cognee" / "team"
    home = state_root / "home"
    home.mkdir(parents=True)

    assert ingest.gitleaks_state_root({"COGNEE_HOME_DIR": str(home)}) == state_root
    with pytest.raises(ingest.IngestError, match="requires COGNEE_HOME_DIR"):
        ingest.gitleaks_state_root({})


def test_state_root_must_exist(tmp_path: Path) -> None:
    with pytest.raises(ingest.IngestError, match="state root is missing"):
        ingest.gitleaks_state_root({"COGNEE_HOME_DIR": str(tmp_path / "missing-state" / "home")})


def test_state_root_cannot_overlap_any_source_slot(tmp_path: Path) -> None:
    state_root = tmp_path / "sources"
    (state_root / "home").mkdir(parents=True)
    with pytest.raises(ingest.IngestError, match="overlaps COGNEE_SOURCE_3"):
        ingest.gitleaks_state_root(
            {
                "COGNEE_HOME_DIR": str(state_root / "home"),
                "COGNEE_SOURCE_3": str(state_root / "nested"),
            }
        )


def test_direct_scan_rejects_overlapping_state_root(tmp_path: Path) -> None:
    host_path = tmp_path / "source"
    state_root = host_path / ".state"
    state_root.mkdir(parents=True)

    with pytest.raises(ingest.IngestError, match="overlaps the scanned source"):
        ingest.run_gitleaks_scan(host_path, state_root, [])

    assert not (state_root / ingest.GITLEAKS_REPORT_FILE).exists()


def test_scan_uses_team_config_redacted_report_and_empty_ignore_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root, host_path, calls = _scan(tmp_path, monkeypatch, report=[])

    ingest.run_gitleaks_scan(host_path, state_root, [".cache/"])

    assert calls[0][:5] == ["gitleaks", "detect", "--source", str(host_path), "--no-git"]
    assert not Path(calls[0][calls[0].index("--config") + 1]).exists()
    assert "--ignore-gitleaks-allow" in calls[0]
    assert calls[0][calls[0].index("--exit-code") + 1] == "0"
    assert "--redact" in calls[0]
    assert calls[0][calls[0].index("--report-path") + 1] == str(
        state_root / ingest.GITLEAKS_REPORT_FILE
    )
    report = state_root / ingest.GITLEAKS_REPORT_FILE
    assert stat.S_IMODE(report.stat().st_mode) == 0o600


def test_scan_failure_is_distinct_from_findings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root, host_path, _ = _scan(
        tmp_path, monkeypatch, returncode=126, stderr="invalid generated config"
    )
    with pytest.raises(ingest.IngestError, match=r"(?s)scan failed.*invalid generated config"):
        ingest.run_gitleaks_scan(host_path, state_root, [])

    assert json.loads((state_root / ingest.GITLEAKS_REPORT_FILE).read_text()) == []


def test_scan_spawn_failure_removes_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state_root, host_path = _state_and_source(tmp_path)
    monkeypatch.setattr(ingest.shutil, "which", lambda _: "/usr/bin/gitleaks")

    def fail_to_spawn(*_args: object, **_kwargs: object) -> types.SimpleNamespace:
        raise FileNotFoundError("gitleaks disappeared")

    monkeypatch.setattr(ingest.subprocess, "run", fail_to_spawn)

    with pytest.raises(ingest.IngestError, match="gitleaks disappeared"):
        ingest.run_gitleaks_scan(host_path, state_root, [])

    assert not (state_root / ingest.GITLEAKS_REPORT_FILE).exists()


def test_unavailable_gitleaks_removes_a_stale_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root, host_path = _state_and_source(tmp_path)
    report_path = state_root / ingest.GITLEAKS_REPORT_FILE
    report_path.write_text('[{"stale": true}]', encoding="utf-8")
    monkeypatch.setattr(ingest.shutil, "which", lambda _: None)

    with pytest.raises(ingest.IngestError, match="gitleaks unavailable"):
        ingest.run_gitleaks_scan(host_path, state_root, [])

    assert not report_path.exists()


def test_source_gitleaksignore_fails_closed_and_removes_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root, host_path = _state_and_source(tmp_path)
    (host_path / ".gitleaksignore").write_text("anything\n", encoding="utf-8")
    calls = _run_with_result(monkeypatch, report=[])

    with pytest.raises(ingest.IngestError, match="source-controlled suppression present"):
        ingest.run_gitleaks_scan(host_path, state_root, [])

    assert calls == []
    assert not (state_root / ingest.GITLEAKS_REPORT_FILE).exists()


@pytest.mark.parametrize(
    "contents",
    [
        "/tmp/source/a.md:generic-api-key:1\n",
        "# reviewed 2026-12-09 reviewer\n/tmp/source/a.md:generic-api-key:1\n",
        "# reviewed 2026-02-31 reviewer: test\n/tmp/source/a.md:generic-api-key:1\n",
        "# reviewed 2026-12-09 reviewer: test\nrelative.md:generic-api-key:1\n",
        ("# reviewed 2026-12-09 reviewer: test\n/tmp/source/a.md:generic-api-key:1 # approved\n"),
        (
            "# reviewed 2026-12-09 reviewer: test\n"
            "/tmp/source/a.md:generic-api-key:1\n"
            "/tmp/source/a.md:generic-api-key:1\n"
        ),
    ],
    ids=[
        "missing-review",
        "malformed-review",
        "invalid-date",
        "relative-path",
        "trailing-comment",
        "duplicate",
    ],
)
def test_invalid_review_file_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contents: str
) -> None:
    state_root, host_path = _state_and_source(tmp_path)
    ignore_path = state_root / ingest.GITLEAKS_IGNORE_FILE
    ignore_path.write_text(contents, encoding="utf-8")
    ignore_path.chmod(0o600)
    calls = _run_with_result(monkeypatch, report=[])

    with pytest.raises(ingest.IngestError, match="invalid suppression file"):
        ingest.run_gitleaks_scan(host_path, state_root, [])

    assert calls == []
    assert not (state_root / ingest.GITLEAKS_REPORT_FILE).exists()


def test_review_file_requires_mode_0600(tmp_path: Path) -> None:
    ignore_path = tmp_path / ingest.GITLEAKS_IGNORE_FILE
    ignore_path.write_text(
        "# reviewed 2026-12-09 reviewer: synthetic fixture\n/tmp/source/a.md:generic-api-key:1\n",
        encoding="utf-8",
    )
    ignore_path.chmod(0o640)

    with pytest.raises(ingest.IngestError, match=r"mode 0600"):
        ingest.load_reviewed_fingerprints(ignore_path)


def test_unreviewed_report_is_sanitized_and_actionable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root, host_path = _state_and_source(tmp_path)
    source_file = host_path / "docs" / "a.md"
    source_file.parent.mkdir()
    raw_secret = "sk_live_unredacted"
    finding = _finding(source_file, secret=raw_secret)
    _run_with_result(monkeypatch, report=[finding])

    with pytest.raises(ingest.IngestError) as error:
        ingest.run_gitleaks_scan(host_path, state_root, [])

    message = str(error.value)
    assert "gitleaks findings detected: 1" in message
    assert "generic-api-key: 1" in message
    assert "docs: 1" in message
    assert finding["Fingerprint"] in message
    assert "Generic API key" in message
    assert raw_secret not in message

    report_path = state_root / ingest.GITLEAKS_REPORT_FILE
    report_text = report_path.read_text(encoding="utf-8")
    assert raw_secret not in report_text
    report_data = json.loads(report_text)
    assert report_data[0]["Secret"] == "REDACTED"
    assert report_data[0]["Match"] == "REDACTED"
    assert stat.S_IMODE(report_path.stat().st_mode) == 0o600


def test_exact_review_suppresses_only_that_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root, host_path = _state_and_source(tmp_path)
    synthetic = _finding(host_path / "tests" / "fixture.md")
    new_finding = _finding(host_path / "docs" / "live.md", line=4)
    ignore_path = state_root / ingest.GITLEAKS_IGNORE_FILE
    ignore_path.write_text(
        f"# reviewed 2026-12-09 reviewer: synthetic fixture\n{synthetic['Fingerprint']}\n",
        encoding="utf-8",
    )
    ignore_path.chmod(0o600)
    _run_with_result(monkeypatch, report=[synthetic])

    ingest.run_gitleaks_scan(host_path, state_root, [])

    _run_with_result(monkeypatch, report=[synthetic, new_finding])
    with pytest.raises(ingest.IngestError) as error:
        ingest.run_gitleaks_scan(host_path, state_root, [])

    assert new_finding["Fingerprint"] in str(error.value)
    assert synthetic["Fingerprint"] not in str(error.value)


def test_stale_reviewed_fingerprints_warn_without_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    state_root, host_path = _state_and_source(tmp_path)
    stale = _finding(host_path / "tests" / "old.md")["Fingerprint"]
    ignore_path = state_root / ingest.GITLEAKS_IGNORE_FILE
    ignore_path.write_text(
        f"# reviewed 2026-12-09 reviewer: synthetic fixture\n{stale}\n",
        encoding="utf-8",
    )
    ignore_path.chmod(0o600)
    _run_with_result(monkeypatch, report=[])

    ingest.run_gitleaks_scan(host_path, state_root, [])

    output = capsys.readouterr().out
    assert "gitleaks stale reviewed fingerprints" in output
    assert stale in output


def test_unparseable_report_fails_as_scan_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root, host_path, _ = _scan(tmp_path, monkeypatch, report="{not json")

    with pytest.raises(ingest.IngestError, match="cannot read JSON report"):
        ingest.run_gitleaks_scan(host_path, state_root, [])

    assert json.loads((state_root / ingest.GITLEAKS_REPORT_FILE).read_text()) == []


def test_report_rejects_findings_outside_the_scanned_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root, host_path, _ = _scan(
        tmp_path,
        monkeypatch,
        report=[_finding(tmp_path / "outside" / "a.md")],
    )

    with pytest.raises(ingest.IngestError, match="outside the scanned source"):
        ingest.run_gitleaks_scan(host_path, state_root, [])

    assert json.loads((state_root / ingest.GITLEAKS_REPORT_FILE).read_text()) == []


@pytest.mark.skipif(shutil.which("gitleaks") is None, reason="gitleaks is not installed")
def test_real_gitleaks_ignores_skipped_directories_but_still_catches_ingested_files(
    tmp_path: Path,
) -> None:
    state_root = tmp_path / "state"
    state_root.mkdir()
    source_root = tmp_path / "source"
    body = "\n".join("".join(chr(65 + (i * 7 + j * 13) % 26) for j in range(64)) for i in range(8))
    secret = f"-----BEGIN RSA PRIVATE KEY-----\n{body}\n-----END RSA PRIVATE KEY-----\n"
    (source_root / ".cache" / "uv").mkdir(parents=True)
    (source_root / ".cache" / "uv" / "fixture.md").write_text(secret)
    (source_root / "docs").mkdir()
    (source_root / "docs" / "clean.md").write_text("# nothing here\n")

    # The secret sits only in a directory cognee skips: the preflight passes.
    ingest.run_gitleaks_scan(source_root, state_root, [".cache/"])

    # The same secret in a file cognee would ingest: the preflight blocks.
    (source_root / "docs" / "leak.md").write_text(secret)
    with pytest.raises(ingest.IngestError, match="findings detected"):
        ingest.run_gitleaks_scan(source_root, state_root, [".cache/"])

    # And without the allowlist the cached file alone would have blocked it.
    (source_root / "docs" / "leak.md").unlink()
    result = subprocess.run(
        ["gitleaks", "detect", "--source", str(source_root), "--no-git"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1


@pytest.mark.skipif(shutil.which("gitleaks") is None, reason="gitleaks is not installed")
def test_real_gitleaks_exact_review_blocks_new_findings(tmp_path: Path) -> None:
    state_root = tmp_path / "state"
    state_root.mkdir()
    source_root = tmp_path / "source"
    (source_root / "tests").mkdir(parents=True)
    (source_root / "docs").mkdir()
    body = "\n".join("A" * 64 for _ in range(8))
    secret = f"-----BEGIN RSA PRIVATE KEY-----\n{body}\n-----END RSA PRIVATE KEY-----\n"
    synthetic = source_root / "tests" / "fixture.md"
    live = source_root / "docs" / "leak.md"
    synthetic.write_text(secret)
    live.write_text(secret)

    with pytest.raises(ingest.IngestError, match="findings detected"):
        ingest.run_gitleaks_scan(source_root, state_root, [])

    report = json.loads((state_root / ingest.GITLEAKS_REPORT_FILE).read_text())
    synthetic_fingerprint = next(
        finding["Fingerprint"] for finding in report if finding["File"] == str(synthetic)
    )
    ignore_path = state_root / ingest.GITLEAKS_IGNORE_FILE
    ignore_path.write_text(
        f"# reviewed 2026-12-09 reviewer: synthetic private-key fixture\n{synthetic_fingerprint}\n",
        encoding="utf-8",
    )
    ignore_path.chmod(0o600)

    with pytest.raises(ingest.IngestError) as error:
        ingest.run_gitleaks_scan(source_root, state_root, [])
    assert str(live) in str(error.value)
    assert synthetic_fingerprint not in str(error.value)

    live.unlink()
    ingest.run_gitleaks_scan(source_root, state_root, [])
    (source_root / "docs" / "new.md").write_text(secret)

    with pytest.raises(ingest.IngestError, match="findings detected"):
        ingest.run_gitleaks_scan(source_root, state_root, [])


@pytest.mark.skipif(shutil.which("gitleaks") is None, reason="gitleaks is not installed")
def test_real_gitleaks_ignores_source_and_cwd_suppression_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_root = tmp_path / "state"
    state_root.mkdir()
    source_root = tmp_path / "source"
    source_root.mkdir()
    body = "\n".join("".join(chr(65 + (i * 7 + j * 13) % 26) for j in range(64)) for i in range(8))
    secret = (
        f"-----BEGIN RSA PRIVATE KEY----- # gitleaks:allow\n{body}\n-----END RSA PRIVATE KEY-----\n"
    )
    source_file = source_root / "token.md"
    source_file.write_text(secret)
    (source_root / ".gitleaks.toml").write_text("invalid source config\n")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    with pytest.raises(ingest.IngestError, match="findings detected"):
        ingest.run_gitleaks_scan(source_root, state_root, [])

    report = json.loads((state_root / ingest.GITLEAKS_REPORT_FILE).read_text())
    fingerprint = report[0]["Fingerprint"]
    (cwd / ".gitleaksignore").write_text(f"{fingerprint}\n", encoding="utf-8")

    with pytest.raises(ingest.IngestError, match="findings detected"):
        ingest.run_gitleaks_scan(source_root, state_root, [])
