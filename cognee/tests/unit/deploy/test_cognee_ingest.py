from __future__ import annotations

import http.client
import importlib.util
import json
import stat
import sys
import tempfile
import types
from pathlib import Path, PureWindowsPath
from typing import Any
from urllib.error import URLError

import pytest
from typing_extensions import Self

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
    # A stub installed by an earlier-loaded deploy test module may lack these.
    _kr = sys.modules["keyring"]
    if not hasattr(_kr, "get_password"):
        _kr.get_password = lambda *a, **k: None  # type: ignore[attr-defined]
    if not hasattr(_kr, "set_password"):
        _kr.set_password = lambda *a, **k: None  # type: ignore[attr-defined]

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
    assert _matches(regexes, f"{tmp_path.as_posix()}/OPENSRC/cognee/.local-cache/uv/a.md")
    assert not _matches(regexes, f"{tmp_path.as_posix()}/OPENSRC/local-cache/a.md")
    assert not _matches(regexes, f"{tmp_path.as_posix()}/docs/not.local-cache.md")


def test_glob_and_anchored_directory_rules(tmp_path: Path) -> None:
    regexes = ingest.directory_allowlist_regexes(
        ["*-worktrees/", "**/build/lib/", "a/b/"], tmp_path
    )

    assert _matches(regexes, f"{tmp_path.as_posix()}/ProjectMeta-worktrees/x/docs/a.md")
    assert not _matches(regexes, f"{tmp_path.as_posix()}/ProjectMeta/worktrees-notes/a.md")
    assert _matches(regexes, f"{tmp_path.as_posix()}/pkg/build/lib/x.py")
    assert _matches(regexes, f"{tmp_path.as_posix()}/a/b/file.md")  # anchored to the root
    assert not _matches(regexes, f"{tmp_path.as_posix()}/other/a/b/file.md")


def test_a_reincluded_directory_is_not_allowlisted(tmp_path: Path) -> None:
    regexes = ingest.directory_allowlist_regexes([".cache/", "!.cache/", "dist/"], tmp_path)

    assert not _matches(regexes, f"{tmp_path.as_posix()}/x/.cache/a.md")
    assert _matches(regexes, f"{tmp_path.as_posix()}/x/dist/a.md")


def test_folder_rules_match_only_inside_the_scan_folder() -> None:
    regexes = ingest.directory_allowlist_regexes(["tmp/", "scan/"], Path("/tmp/scan"))

    assert not _matches(regexes, "/tmp/scan/0-notes.md")
    assert _matches(regexes, "/tmp/scan/tmp/notes.md")
    assert _matches(regexes, "/tmp/scan/docs/scan/notes.md")

    # Gitleaks reports "/" separators on Windows too.
    windows = ingest.directory_allowlist_regexes(["dist/"], PureWindowsPath("C:/Temp/scan"))
    assert _matches(windows, "C:/Temp/scan/x/dist/notes.md")


def test_built_in_rules_are_case_insensitive_like_the_server(tmp_path: Path) -> None:
    regexes = ingest.directory_allowlist_regexes(["node_modules/"], tmp_path, ignore_case=True)

    assert _matches(regexes, f"{tmp_path.as_posix()}/web/Node_Modules/pkg/README.md")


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
    assert "\\.html" not in text  # file patterns stay out; FR-0033 htmlcov/ dir is built-in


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


def test_review_file_requires_mode_0600(tmp_path: Path) -> None:
    ignore_path = tmp_path / ingest.GITLEAKS_IGNORE_FILE
    ignore_path.write_text(
        "# reviewed 2026-12-09 reviewer: synthetic fixture\n/tmp/source/a.md:generic-api-key:1\n",
        encoding="utf-8",
    )
    ignore_path.chmod(0o640)

    with pytest.raises(ingest.IngestError, match=r"mode 0600"):
        ingest.load_reviewed_fingerprints(ignore_path)


# --- FR-0032 P3: subcommands over REST -------------------------------------


def _subcommand_env(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, str, object]]:
    """Stub env/key lookup and record api_request calls as (method, path, payload)."""
    calls: list[tuple[str, str, str, object]] = []
    # FR-0033: host-side reconcile resolves /sources/1/docs against this host root.
    host_root = Path(tempfile.mkdtemp()) / "host"
    (host_root / "docs").mkdir(parents=True)
    (host_root / "docs" / ".cogneeignore").write_text("")
    monkeypatch.setattr(
        ingest,
        "load_stack",
        lambda env_name: (
            types.SimpleNamespace(name=env_name, instance=f"cognee-{env_name}"),
            {"HTTP_PORT": "8000", "COGNEE_SOURCE_1": str(host_root)},
        ),
    )
    monkeypatch.setattr(ingest, "get_write_api_key", lambda service: "test-key")
    return calls


def _fake_api(monkeypatch: pytest.MonkeyPatch, handler) -> list[tuple[str, str, str, object]]:
    calls: list[tuple[str, str, str, object]] = []

    def fake_request(http_port, api_key, method, path, payload=None, timeout_seconds=0):
        calls.append((method, path, payload))
        assert api_key == "test-key"
        return handler(method, path, payload)

    monkeypatch.setattr(ingest, "api_request", fake_request)
    _subcommand_env(monkeypatch)
    return calls


def test_subcommand_source_list_and_add_map_to_one_rest_call(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = _fake_api(monkeypatch, lambda m, p, b: {"ok": True})
    assert ingest.run_subcommand(["source", "list"]) == 0
    assert (
        ingest.run_subcommand(
            [
                "source",
                "add",
                "--root",
                "/sources/1/docs",
                "--dataset-id",
                "ds-1",
                "--processing-mode",
                "sequential",
                "--data-per-batch",
                "1",
            ]
        )
        == 0
    )
    assert calls[0][0:2] == ("GET", "/integrations/local_folder/sources")
    method, path, payload = calls[1]
    assert (method, path) == ("POST", "/integrations/local_folder/sources")
    assert payload["root"] == "/sources/1/docs"  # type: ignore[index]
    assert payload["options"]["processing_mode"] == "sequential"  # type: ignore[index]
    assert '"ok": true' in capsys.readouterr().out


_ABSENT = object()


@pytest.mark.parametrize("command", ["add", "edit"])
@pytest.mark.parametrize(
    ("flags", "expected"),
    [([], _ABSENT), (["--documents-only"], True), (["--no-documents-only"], False)],
)
def test_subcommand_documents_only_is_tri_state(
    monkeypatch: pytest.MonkeyPatch, command: str, flags: list[str], expected: object
) -> None:
    # FR-0035 review D3: the host shell's pin must not pick the default, and an
    # explicit --no-documents-only must reach the server as False.
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    calls = _fake_api(monkeypatch, lambda m, p, b: {"ok": True})
    target = (
        ["add", "--root", "/sources/1/docs", "--dataset-id", "ds-1"]
        if command == "add"
        else ["edit", "src-1"]
    )

    assert ingest.run_subcommand(["source", *target, *flags]) == 0

    payload = calls[-1][2]
    options = payload["options"] if command == "add" else payload  # type: ignore[index]
    assert options.get("documents_only", _ABSENT) == expected  # type: ignore[union-attr]


def test_subcommand_has_no_doubled_negative_documents_only_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_api(monkeypatch, lambda m, p, b: {"ok": True})
    with pytest.raises(SystemExit) as exc:
        ingest.run_subcommand(["source", "edit", "src-1", "--no-no-documents-only"])
    assert exc.value.code == 2


def test_subcommand_sync_preview_and_run_send_cli_trigger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(method, path, payload):
        if method == "GET":  # FR-0033 host-side reconcile lookup
            return {"root_uri": "file:///sources/1/docs"}
        return {"accepted": True}

    calls = _fake_api(monkeypatch, handler)
    assert ingest.run_subcommand(["sync", "preview", "src-1"]) == 0
    assert ingest.run_subcommand(["sync", "run", "src-1"]) == 0
    posts = [call for call in calls if call[0] == "POST"]
    assert posts[0] == (
        "POST",
        "/integrations/local_folder/sources/src-1/preview",
        {"trigger": "cli"},
    )
    assert posts[1][1] == "/integrations/local_folder/sources/src-1/sync"


def test_subcommand_sync_history_pages_through_all_file_rows(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pages = {
        0: [
            {
                "relative_path": "a.md",
                "class": "new",
                "planned_action": "add",
                "outcome": "applied",
            },
            {
                "relative_path": "b.md",
                "class": "changed",
                "planned_action": "update",
                "outcome": "applied",
            },
        ],
        2: [
            {
                "relative_path": "c.md",
                "class": "missing",
                "planned_action": "forget",
                "outcome": "applied",
            }
        ],
        3: [],
    }

    def handler(method, path, payload):
        if path.endswith("/runs?limit=1"):
            return {
                "runs": [
                    {
                        "id": "run-1",
                        "state": "done",
                        "mode": "apply",
                        "trigger": "cli",
                        "counts": {"new": 1, "changed": 1, "missing": 1},
                    }
                ]
            }
        if "/files?" in path:
            offset = int(path.split("offset=")[1].split("&")[0])
            return {"files": pages[offset]}
        raise AssertionError(f"unexpected path {path}")

    _fake_api(monkeypatch, handler)
    assert ingest.run_subcommand(["sync", "history", "src-1"]) == 0
    out = capsys.readouterr().out
    assert "new: 1" in out and "changed: 1" in out and "missing: 1" in out
    for name in ("a.md", "b.md", "c.md"):
        assert name in out


def test_subcommand_schedule_set_pause_resume_clear(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = _fake_api(monkeypatch, lambda m, p, b: {"ok": True})
    assert (
        ingest.run_subcommand(
            ["schedule", "set", "src-1", "--interval-minutes", "60", "--weekdays", "0,2"]
        )
        == 0
    )
    assert ingest.run_subcommand(["schedule", "pause", "src-1"]) == 0
    assert ingest.run_subcommand(["schedule", "resume", "src-1"]) == 0
    assert ingest.run_subcommand(["schedule", "clear", "src-1"]) == 0
    base = "/integrations/local_folder/sync/policy?account_id=src-1"
    assert calls[0][0:2] == ("PUT", base)
    assert calls[0][2]["interval_minutes"] == 60  # type: ignore[index]
    assert calls[0][2]["weekdays"] == [0, 2]  # type: ignore[index]
    assert calls[1] == ("POST", f"{base}/pause", {})
    assert calls[2] == ("POST", f"{base}/resume", {})
    assert calls[3][0:2] == ("DELETE", base)
    assert "schedule cleared" in capsys.readouterr().out


def test_subcommand_refusal_exit_1_and_usage_exit_2(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(method, path, payload):
        raise ingest.IngestError("HTTP 409: a run is already active")

    _fake_api(monkeypatch, lambda m, p, b: refuse(m, p, b))
    assert ingest.run_subcommand(["sync", "run", "src-1"]) == 1
    with pytest.raises(SystemExit) as exited:
        ingest.run_subcommand(["source"])
    assert exited.value.code == 2


def test_one_shot_409_prints_conflicting_files_and_sync_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    from urllib.error import HTTPError

    detail = "Changed documents require update: /sources/1/docs/a.md, /sources/1/docs/b.md"
    body = json.dumps({"detail": detail}).encode("utf-8")

    def raise_conflict(request, timeout=0):
        raise HTTPError(request.full_url, 409, "Conflict", {}, io.BytesIO(body))  # type: ignore[attr-defined]

    monkeypatch.setattr(ingest, "urlopen", raise_conflict)
    with pytest.raises(ingest.IngestError) as excinfo:
        post()
    message = str(excinfo.value)
    assert "/sources/1/docs/a.md" in message
    assert "/sources/1/docs/b.md" in message
    assert "source add --root /sources/1/docs" in message
    assert "sync preview <source-id>" in message
    assert "sync run <source-id>" in message


# --- FR-0036: one stack per --env-name ------------------------------------------------------


@pytest.mark.parametrize("env_name, port", [("team", 8000), ("fr0036", 8100)])
def test_env_name_selects_the_port_the_key_and_the_checked_stack(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, env_name: str, port: int
) -> None:
    source = tmp_path / "docs"
    source.mkdir()
    (source / ".cogneeignore").write_text("", encoding="utf-8")
    for name, saved_port in (("team", 8000), ("fr0036", 8100)):
        settings = tmp_path / ".cognee" / name / "compose.env"
        settings.parent.mkdir(parents=True)
        settings.write_text(f"HTTP_PORT={saved_port}\nCOGNEE_SOURCE_1={source}\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(ingest.keyring, "get_password", lambda service, key: f"key-of-{service}")
    commands: list[list[str]] = []
    monkeypatch.setattr(
        ingest.subprocess,
        "run",
        lambda cmd, **_: commands.append(cmd) or types.SimpleNamespace(returncode=0),
    )
    posted: list[dict[str, Any]] = []
    monkeypatch.setattr(ingest, "post_remember_request", lambda **k: posted.append(k) or {})
    monkeypatch.setattr(
        sys,
        "argv",
        ["cognee_ingest.py", "/sources/1", "--dataset", "d", "--env-name", env_name],
    )

    assert ingest.main() == 0

    assert commands[0][2:] == ["check", "--env-name", env_name, "--http-port", str(port)]
    assert posted[0]["http_port"] == port
    assert posted[0]["api_key"] == f"key-of-cognee-{env_name}"


@pytest.mark.parametrize(
    "argv",
    [
        ["/sources/1", "--dataset", "d", "--env-name", "typo"],
        ["source", "--env-name", "typo", "list"],
        ["sync", "--env-name", "typo", "status", "some-source"],
        ["schedule", "--env-name", "typo", "clear", "some-source"],
    ],
)
def test_an_unknown_stack_is_refused_before_any_request(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(ingest, "urlopen", lambda *a, **k: pytest.fail("a request was sent"))

    monkeypatch.setattr(sys, "argv", ["cognee_ingest.py", *argv])

    assert ingest.main() == 1
    assert "No stack named 'typo'" in capsys.readouterr().err
