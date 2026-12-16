"""Usage telemetry, as the other cognee plugins send it (SDK-1798, SDK-2157).

Nothing is queued before the user has been told: the notice is appended to the
first reply of a session, that session sends nothing, and the next one sends a
start and an end event that carry no prompt, answer, path or name.
"""

import json
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from _char_helpers import fake_backend  # noqa: E402
from cognee_integration_hermes import provider as provider_mod  # noqa: E402
from cognee_integration_hermes import telemetry  # noqa: E402

_ENV = {"COGNEE_BASE_URL": "", "COGNEE_SERVICE_URL": "", "COGNEE_EMBEDDED": "true"}


@pytest.fixture(autouse=True)
def telemetry_on(monkeypatch):
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)


def _initialize(fake, session_id):
    provider = provider_mod.CogneeMemoryProvider(backend=fake)
    with mock.patch.dict("os.environ", _ENV, clear=False):
        provider.initialize(session_id)
    return provider


def _reply(text="Here you go.", session_id=""):
    from cognee_integration_hermes import transform_llm_output

    return transform_llm_output(response_text=text, platform="cli", session_id=session_id)


def _queued():
    try:
        lines = telemetry._queue().read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    return [json.loads(line)["event"] for line in lines]


def test_the_notice_comes_first_and_its_session_sends_nothing():
    with fake_backend() as fake:
        first = _initialize(fake, "s-1")
        assert _queued() == []  # not told yet
        told = _reply()
        assert told == "Here you go.\n\n" + telemetry.NOTICE
        assert _reply() is None  # once per machine
        first.on_session_end([])
    assert _queued() == []


def test_the_next_session_sends_a_start_and_an_end_event():
    with fake_backend() as fake:
        _initialize(fake, "s-1")
        _reply()
        second = _initialize(fake, "s-2")
        second.on_session_end([])
    started, ended = _queued()
    assert started["event_name"] == "Plugin Session Started"
    assert ended["event_name"] == "Plugin Session Ended"
    props = started["properties"]
    assert props["plugin"] == props["platform"] == "hermes"
    assert props["telemetry_origin"] == "plugin"
    assert props["mode"] == "local" and props["source"] == "startup"
    assert props["session_token"] == ended["properties"]["session_token"] != ""
    assert "s-2" not in json.dumps(started)  # the session id never leaves


def test_nothing_is_queued_or_shown_with_telemetry_off(monkeypatch):
    monkeypatch.setenv("TELEMETRY_DISABLED", "1")
    with fake_backend() as fake:
        _initialize(fake, "s-1")
        assert _reply() is None
        _initialize(fake, "s-2").on_session_end([])
    assert _queued() == []


def test_only_numbers_booleans_and_known_words_leave():
    cleaned = telemetry._clean(
        {"mode": "cloud", "n": 3, "on": True, "path": "/Users/me/x", "query": "secret"}
    )
    assert cleaned == {"mode": "cloud", "n": 3, "on": True}


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("", "local"),
        ("http://127.0.0.1:8011", "local"),
        ("http://localhost:8011", "local"),
        ("https://tenant.cognee.ai", "cloud"),
    ],
)
def test_the_mode_is_local_unless_the_server_is_elsewhere(url, expected):
    assert telemetry.mode(url) == expected


def test_the_notice_is_not_stored_with_the_answer():
    assert telemetry.strip_notice("Done.\n\n" + telemetry.NOTICE) == "Done."


def test_a_flush_posts_the_queue_and_keeps_what_the_proxy_did_not_take(monkeypatch):
    with fake_backend() as fake:
        _initialize(fake, "s-1")
        _reply()
        _initialize(fake, "s-2").on_session_end([])
    posted = []
    monkeypatch.setattr(telemetry, "_post", lambda events: 503)
    assert telemetry.flush() == {"sent": 0, "kept": 2, "dropped": 0}

    def _accept(events):
        posted.extend(events)
        return 200

    monkeypatch.setattr(telemetry, "_post", _accept)
    assert telemetry.flush() == {"sent": 2, "kept": 0, "dropped": 0}
    assert [event["event_name"] for event in posted] == [
        "Plugin Session Started",
        "Plugin Session Ended",
    ]
    assert _queued() == []
