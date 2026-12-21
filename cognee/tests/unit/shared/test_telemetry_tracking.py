"""Unit tests for telemetry identity helpers."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cognee.shared import telemetry_schema, utils
from cognee.shared.telemetry_schema import CLOUD_EVENT_MODELS
from cognee.shared.utils import _get_api_key_tracking_id, send_telemetry


def test_api_key_tracking_id_uses_full_key_not_visible_tail(monkeypatch):
    """Keys sharing the same visible tail should still produce different IDs."""
    monkeypatch.setenv("TELEMETRY_API_KEY_TRACKING_ENABLED", "1")
    monkeypatch.setenv("LLM_API_KEY", "provider-prefix-first-12345")
    first = _get_api_key_tracking_id()

    monkeypatch.setenv("LLM_API_KEY", "provider-prefix-second-12345")
    second = _get_api_key_tracking_id()

    assert first.startswith("ak_")
    assert second.startswith("ak_")
    assert first != second
    assert "12345" not in first
    assert "12345" not in second


def test_api_key_tracking_id_supports_deployment_salt(monkeypatch):
    """Deployments can isolate analytics IDs by setting a telemetry salt."""
    monkeypatch.setenv("TELEMETRY_API_KEY_TRACKING_ENABLED", "1")
    monkeypatch.setenv("LLM_API_KEY", "provider-prefix-shared-key")
    monkeypatch.setenv("TELEMETRY_API_KEY_TRACKING_SALT", "first-salt")
    first = _get_api_key_tracking_id()

    monkeypatch.setenv("TELEMETRY_API_KEY_TRACKING_SALT", "second-salt")
    second = _get_api_key_tracking_id()

    assert first != second


def test_api_key_tracking_id_is_derived_once_per_key(monkeypatch):
    """PBKDF2 runs once per key, not on every telemetry event."""
    monkeypatch.setenv("TELEMETRY_API_KEY_TRACKING_ENABLED", "1")
    monkeypatch.setenv("LLM_API_KEY", "provider-prefix-cached-key")
    utils._derive_api_key_tracking_id.cache_clear()

    first = _get_api_key_tracking_id()

    assert _get_api_key_tracking_id() == first
    assert utils._derive_api_key_tracking_id.cache_info().hits == 1


def test_send_telemetry_includes_api_key_tracking_id(monkeypatch):
    """Telemetry payloads expose a pseudonymous API-key ID for analytics grouping."""
    monkeypatch.setenv("TELEMETRY_API_KEY_TRACKING_ENABLED", "1")
    payloads: list[dict[str, Any]] = []

    monkeypatch.setenv("ENV", "prod")
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "provider-prefix-secret-12345")
    monkeypatch.setattr(utils, "get_anonymous_id", lambda: "anonymous-test-id")
    monkeypatch.setattr(utils, "get_persistent_id", lambda: "persistent-test-id")
    monkeypatch.setattr(utils._telemetry_sender, "enqueue", payloads.append)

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


def test_api_key_tracking_id_is_opt_in_by_default(monkeypatch):
    """Default local installs send no key-derived identifier."""
    monkeypatch.setenv("LLM_API_KEY", "provider-prefix-secret-12345")
    monkeypatch.delenv("TELEMETRY_API_KEY_TRACKING_ENABLED", raising=False)
    assert _get_api_key_tracking_id() == ""


def test_default_local_telemetry_excludes_tracking_identifiers(monkeypatch):
    payloads: list[dict[str, Any]] = []
    monkeypatch.setenv("ENV", "prod")
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.delenv("TELEMETRY_API_KEY_TRACKING_ENABLED", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "provider-prefix-secret-12345")
    monkeypatch.setattr(utils, "get_anonymous_id", lambda: "anonymous-test-id")
    monkeypatch.setattr(utils, "get_persistent_id", lambda: "persistent-test-id")
    monkeypatch.setattr(utils._telemetry_sender, "enqueue", payloads.append)

    send_telemetry("test_event", "user-123")

    assert len(payloads) == 1
    assert payloads[0]["properties"]["api_key_tracking_id"] == ""
    assert payloads[0]["properties"]["api_key_hash"] == ""
    assert payloads[0]["user_properties"]["api_key_tracking_id"] == ""
    assert "provider-prefix-secret" not in str(payloads[0])


def test_telemetry_disabled_prevents_transmission(monkeypatch):
    payloads: list[dict[str, Any]] = []
    monkeypatch.setenv("ENV", "prod")
    monkeypatch.setenv("TELEMETRY_DISABLED", "1")
    monkeypatch.setenv("TELEMETRY_API_KEY_TRACKING_ENABLED", "1")
    monkeypatch.setenv("LLM_API_KEY", "provider-prefix-secret-12345")
    monkeypatch.setattr(utils._telemetry_sender, "enqueue", payloads.append)

    send_telemetry("test_event", "user-123")

    assert payloads == []


def test_send_telemetry_includes_origin_from_env(monkeypatch):
    """telemetry_origin defaults to "sdk" when TELEMETRY_ORIGIN is unset and is
    honored (e.g. "cloud") when set, so events can be segmented by origin."""
    payloads: list[dict[str, Any]] = []

    monkeypatch.setenv("ENV", "prod")
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.setattr(utils, "get_anonymous_id", lambda: "anonymous-test-id")
    monkeypatch.setattr(utils, "get_persistent_id", lambda: "persistent-test-id")
    monkeypatch.setattr(utils._telemetry_sender, "enqueue", payloads.append)

    # Unset -> defaults to "sdk".
    monkeypatch.delenv("TELEMETRY_ORIGIN", raising=False)
    send_telemetry("test_event", "user-123")
    assert payloads[-1]["properties"]["telemetry_origin"] == "sdk"

    # Set -> honored (the managed cloud sets this to "cloud").
    monkeypatch.setenv("TELEMETRY_ORIGIN", "cloud")
    send_telemetry("Pipeline Run Started", "sdk")
    assert payloads[-1]["properties"]["telemetry_origin"] == "cloud"


def test_cloud_origin_sends_only_allowlisted_events(monkeypatch):
    sent: list[str] = []
    monkeypatch.setenv("ENV", "prod")
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.setattr(utils._telemetry_sender, "enqueue", lambda p: sent.append(p["event_name"]))

    monkeypatch.setenv("TELEMETRY_ORIGIN", "cloud")
    send_telemetry("Task Started", "sdk")
    send_telemetry("Pipeline Run Started", "sdk")
    monkeypatch.setenv("TELEMETRY_ORIGIN", "sdk")
    send_telemetry("Task Started", "user-123")

    assert sent == ["Pipeline Run Started", "Task Started"]


def test_cloud_allowlist_names_only_events_cognee_emits():
    package = Path(utils.__file__).resolve().parents[1]
    listing = {Path(utils.__file__).resolve(), Path(telemetry_schema.__file__).resolve()}
    sources = [
        path.read_text()
        for path in package.rglob("*.py")
        if "tests" not in path.parts and path not in listing
    ]

    missing = {name for name in CLOUD_EVENT_MODELS if not any(f'"{name}"' in s for s in sources)}

    assert not missing, f"Allowlisted events nothing emits: {missing}"


def test_event_properties_cannot_override_the_origin(monkeypatch):
    payloads: list[dict[str, Any]] = []
    monkeypatch.setenv("ENV", "prod")
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.setenv("TELEMETRY_ORIGIN", "cloud")
    monkeypatch.setattr(utils._telemetry_sender, "enqueue", payloads.append)

    send_telemetry("cognee.recall", "sdk", {"telemetry_origin": "sdk"})

    assert payloads[0]["properties"]["telemetry_origin"] == "cloud"


def test_send_telemetry_stamps_event_time(monkeypatch):
    """Batching delays delivery, so the event carries when it happened (SDK-1082)."""
    payloads: list[dict[str, Any]] = []
    monkeypatch.setenv("ENV", "prod")
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.setattr(utils._telemetry_sender, "enqueue", payloads.append)

    before = datetime.now(timezone.utc)
    send_telemetry("test_event", "user-123")
    event_time = datetime.fromisoformat(payloads[0]["event_time"])

    assert event_time.tzinfo == timezone.utc
    assert before <= event_time <= datetime.now(timezone.utc)
