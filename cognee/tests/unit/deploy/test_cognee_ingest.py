from __future__ import annotations

import http.client
import importlib.util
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
    [("sequential", 20, None), ("sequential", None, 36), ("sequential", 2, 2)],
)
def test_conflicting_processing_options_are_rejected_before_any_request(
    mode: str, data: int | None, chunks: int | None
) -> None:
    with pytest.raises(ingest.IngestError, match="cannot be combined"):
        ingest.check_processing_options(mode, data, chunks)


@pytest.mark.parametrize(
    "mode,data,chunks",
    [(None, None, None), ("sequential", None, None), ("sequential", 1, 1), ("parallel", 50, 50)],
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
