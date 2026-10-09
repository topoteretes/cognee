"""Unit tests for telemetry identity helpers."""

import asyncio
import base64
from collections.abc import Coroutine
from typing import Any

import pytest

from cognee.shared import utils
from cognee.shared.utils import _get_api_key_tracking_id, send_telemetry

TEST_KEY = base64.b64encode(b"k" * 32).decode("ascii")


@pytest.fixture(autouse=True)
def _set_telemetry_key(monkeypatch):
    monkeypatch.setenv("TELEMETRY_PSEUDONYM_KEY", TEST_KEY)


def test_api_key_tracking_id_uses_full_key_not_visible_tail(monkeypatch):
    """Keys sharing the same visible tail should still produce different IDs."""
    monkeypatch.setenv("LLM_API_KEY", "provider-prefix-first-12345")
    first = _get_api_key_tracking_id()

    monkeypatch.setenv("LLM_API_KEY", "provider-prefix-second-12345")
    second = _get_api_key_tracking_id()

    assert first.startswith("ak_")
    assert second.startswith("ak_")
    assert first != second
    assert "12345" not in first
    assert "12345" not in second


def test_api_key_tracking_id_ignores_deprecated_salt(monkeypatch):
    """Deprecated telemetry salt has no effect on keyed API-key IDs."""
    monkeypatch.setenv("LLM_API_KEY", "provider-prefix-shared-key")
    monkeypatch.setenv("TELEMETRY_API_KEY_TRACKING_SALT", "first-salt")
    first = _get_api_key_tracking_id()

    monkeypatch.setenv("TELEMETRY_API_KEY_TRACKING_SALT", "second-salt")
    second = _get_api_key_tracking_id()

    assert first == second


def test_send_telemetry_includes_api_key_tracking_id(monkeypatch):
    """Telemetry payloads expose a pseudonymous API-key ID for analytics grouping."""
    payloads: list[dict[str, Any]] = []

    def capture_payload(payload: dict[str, Any]) -> Coroutine[Any, Any, None]:
        payloads.append(payload)

        async def noop() -> None:
            return None

        return noop()

    class FakeTask:
        def add_done_callback(self, callback) -> None:
            callback(self)

    class CapturingLoop:
        def create_task(self, coroutine: Coroutine[Any, Any, None]) -> "FakeTask":
            coroutine.close()
            return FakeTask()

    monkeypatch.setenv("ENV", "prod")
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "provider-prefix-secret-12345")
    monkeypatch.setattr(utils, "get_anonymous_id", lambda: "anonymous-test-id")
    monkeypatch.setattr(utils, "get_persistent_id", lambda: "persistent-test-id")
    monkeypatch.setattr(utils, "_send_telemetry_request", capture_payload)
    monkeypatch.setattr(utils.asyncio, "get_running_loop", lambda: CapturingLoop())

    send_telemetry("test_event", "user-123", {"url": "https://example.test/raw"})

    assert len(payloads) == 1
    payload = payloads[0]
    tracking_id = payload["properties"]["api_key_tracking_id"]

    assert tracking_id.startswith("ak_")
    assert payload["user_properties"]["api_key_tracking_id"] == tracking_id
    assert payload["properties"]["api_key_hash"] == tracking_id
    assert payload["user_properties"]["api_key_hash"] == tracking_id
    assert "12345" not in str(payload)
    assert "provider-prefix-secret" not in str(payload)
    assert payload["properties"]["url"].startswith("hmac:")


def test_send_telemetry_drops_event_when_key_is_invalid(monkeypatch):
    payloads: list[dict[str, Any]] = []

    def capture_payload(payload: dict[str, Any]) -> Coroutine[Any, Any, None]:
        payloads.append(payload)

        async def noop() -> None:
            return None

        return noop()

    class CapturingLoop:
        def create_task(self, coroutine: Coroutine[Any, Any, None]):
            coroutine.close()
            raise AssertionError("create_task should not be called when telemetry is dropped")

    monkeypatch.setenv("ENV", "prod")
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.setenv("TELEMETRY_PSEUDONYM_KEY", "not-base64")
    monkeypatch.setattr(utils, "get_anonymous_id", lambda: "anonymous-test-id")
    monkeypatch.setattr(utils, "get_persistent_id", lambda: "persistent-test-id")
    monkeypatch.setattr(utils, "_send_telemetry_request", capture_payload)
    monkeypatch.setattr(utils.asyncio, "get_running_loop", lambda: CapturingLoop())

    send_telemetry("test_event", "user-123", {"url": "https://example.test/raw"})

    assert payloads == []


def test_send_telemetry_includes_origin_from_env(monkeypatch):
    """telemetry_origin defaults to "sdk" when TELEMETRY_ORIGIN is unset and is
    honored (e.g. "cloud") when set, so events can be segmented by origin."""
    payloads: list[dict[str, Any]] = []

    def capture_payload(payload: dict[str, Any]) -> Coroutine[Any, Any, None]:
        payloads.append(payload)

        async def noop() -> None:
            return None

        return noop()

    class FakeTask:
        def add_done_callback(self, callback) -> None:
            callback(self)

    class CapturingLoop:
        def create_task(self, coroutine: Coroutine[Any, Any, None]) -> "FakeTask":
            coroutine.close()
            return FakeTask()

    monkeypatch.setenv("ENV", "prod")
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.setattr(utils, "get_anonymous_id", lambda: "anonymous-test-id")
    monkeypatch.setattr(utils, "get_persistent_id", lambda: "persistent-test-id")
    monkeypatch.setattr(utils, "_send_telemetry_request", capture_payload)
    monkeypatch.setattr(utils.asyncio, "get_running_loop", lambda: CapturingLoop())

    # Unset -> defaults to "sdk".
    monkeypatch.delenv("TELEMETRY_ORIGIN", raising=False)
    send_telemetry("test_event", "user-123")
    assert payloads[-1]["properties"]["telemetry_origin"] == "sdk"

    # Set -> honored (the managed cloud sets this to "cloud").
    monkeypatch.setenv("TELEMETRY_ORIGIN", "cloud")
    send_telemetry("test_event", "user-123")
    assert payloads[-1]["properties"]["telemetry_origin"] == "cloud"


@pytest.mark.asyncio
async def test_send_telemetry_anchors_task_against_gc(monkeypatch):
    """The fire-and-forget telemetry task must be strongly referenced until
    it completes, otherwise asyncio's weak reference lets the gc collect it
    mid-run (#3231)."""
    monkeypatch.setenv("ENV", "prod")
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.setattr(utils, "get_anonymous_id", lambda: "anonymous-test-id")
    monkeypatch.setattr(utils, "get_persistent_id", lambda: "persistent-test-id")

    async def slow_send(payload: dict[str, Any]) -> None:
        await asyncio.sleep(0.01)

    monkeypatch.setattr(utils, "_send_telemetry_request", slow_send)

    loop = asyncio.get_running_loop()
    real_create_task = loop.create_task
    captured: dict[str, asyncio.Task] = {}

    def spy_create_task(coro, *args, **kwargs):
        task = real_create_task(coro, *args, **kwargs)
        captured["task"] = task
        return task

    monkeypatch.setattr(loop, "create_task", spy_create_task)

    send_telemetry("test_event", "user-123")

    task = captured["task"]
    assert task in utils._TELEMETRY_TASKS

    await task

    assert task not in utils._TELEMETRY_TASKS
