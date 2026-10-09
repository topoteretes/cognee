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
