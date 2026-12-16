"""Usage telemetry, as the other cognee plugins send it (SDK-1798, SDK-2157).

Nothing is queued before the user has been told: the notice is appended to the
first reply of the session it was queued for, never to a subagent's or another
session's, that session sends nothing, and each later Hermes session sends one
start event and at least one end event that carry no prompt, answer, path or name.
"""

import json
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from _char_helpers import fake_backend  # noqa: E402
from cognee_integration_hermes import config as config_mod  # noqa: E402
from cognee_integration_hermes import (  # noqa: E402
    memory_credit,
    recall_notice,
    telemetry,  # noqa: E402
)
from cognee_integration_hermes import provider as provider_mod  # noqa: E402

_ENV = {"COGNEE_BASE_URL": "", "COGNEE_SERVICE_URL": "", "COGNEE_EMBEDDED": "true"}


@pytest.fixture(autouse=True)
def telemetry_on(monkeypatch):
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)


def _initialize(fake, session_id, **kwargs):
    provider = provider_mod.CogneeMemoryProvider(backend=fake)
    env = dict(_ENV)
    if "dataset" in kwargs:
        env["COGNEE_PLUGIN_DATASET"] = kwargs.pop("dataset")
    with mock.patch.dict("os.environ", env, clear=False):
        provider.initialize(session_id, **kwargs)
    return provider


def _reply(session_id, text="Here you go.", platform="cli"):
    from cognee_integration_hermes import transform_llm_output

    return transform_llm_output(response_text=text, platform=platform, session_id=session_id)


def _queued():
    try:
        lines = telemetry._queue().read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    return [json.loads(line)["event"] for line in lines]


def _events():
    """``(event name, source or None, session token)`` for each queued event."""
    return [
        (e["event_name"], e["properties"].get("source"), e["properties"]["session_token"])
        for e in _queued()
    ]


def _told(fake, session_id="s-1"):
    """A first session that shows the notice, so later sessions send events."""
    _initialize(fake, session_id)
    assert _reply(session_id).endswith(telemetry.NOTICE)


# -- the notice -----------------------------------------------------------------


def test_the_notice_comes_first_and_its_session_sends_nothing():
    with fake_backend() as fake:
        first = _initialize(fake, "s-1")
        assert _queued() == []  # not told yet
        assert _reply("s-1") == "Here you go.\n\n" + telemetry.NOTICE
        assert _reply("s-1") is None  # once per machine
        first.on_session_end([])
        first.shutdown()
    assert _queued() == []


def test_a_subagent_reply_never_takes_the_notice():
    with fake_backend() as fake:
        _initialize(fake, "parent")
        _initialize(fake, "child", agent_context="subagent")
        assert _reply("child") is None  # a subagent's reply goes to the parent model
        assert not telemetry.notice_shown()
        assert _reply("parent").endswith(telemetry.NOTICE)


def test_interleaved_sessions_mark_the_one_that_showed_the_notice():
    with fake_backend() as fake:
        a = _initialize(fake, "A")
        b = _initialize(fake, "B")
        assert _reply("A").endswith(telemetry.NOTICE)
        assert _reply("B") is None  # shown once per machine
        a.on_session_end([])
        b.on_session_end([])
    assert telemetry._notice_session() == "A"
    assert [name for name, _, _ in _events()] == ["Plugin Session Ended"]
    assert _events()[0][2] == telemetry.session_token("B")


def test_a_delegated_result_with_the_notice_is_stored_without_it():
    with fake_backend() as fake:
        provider = _initialize(fake, "s-1")
        provider.on_delegation("look it up", "Found it.\n\n" + telemetry.NOTICE)
        if provider._sync_thread:
            provider._sync_thread.join(timeout=5)
    assert "Found it." in str(fake.calls)
    assert "usage telemetry" not in str(fake.calls)


def test_a_reply_with_the_credit_and_both_notes_is_stored_with_none(monkeypatch):
    monkeypatch.setenv("COGNEE_PLUGIN_CITE_MEMORY", "on")
    answer = "Maya wears EU 39.\n\n> Cognee: Maya's orders, based on dataset work."
    with fake_backend() as fake:
        provider = _initialize(fake, "s-1", dataset="work")
        shown = _reply("s-1", answer, platform="desktop")
        provider.sync_turn("What size?", shown, session_id="s-1")
        if provider._sync_thread:
            provider._sync_thread.join(timeout=5)
    credit = shown.index(" Maya's orders, based on dataset `work`.")
    note = shown.index(recall_notice.notice_text("work"))
    assert credit < note < shown.index(telemetry.NOTICE)
    stored = str(fake.calls)
    assert "Maya wears EU 39." in stored
    for left_out in ("usage telemetry", "recall stays on", "Maya's orders"):
        assert left_out not in stored
    assert memory_credit.has_credit(shown)


def test_nothing_is_sent_when_the_marker_cannot_be_written(monkeypatch):
    with fake_backend() as fake:
        _initialize(fake, "s-1")
        monkeypatch.setattr(telemetry, "_notice_marker", lambda: Path("/nonexistent/dir/marker"))
        assert _reply("s-1") is None
        _initialize(fake, "s-2").on_session_end([])
    assert _queued() == []


# -- the opt-out ----------------------------------------------------------------


def test_nothing_is_queued_or_shown_with_telemetry_off(monkeypatch):
    monkeypatch.setenv("TELEMETRY_DISABLED", "1")
    with fake_backend() as fake:
        _initialize(fake, "s-1")
        assert _reply("s-1") is None
        _initialize(fake, "s-2").on_session_end([])
    assert _queued() == []


def test_a_profile_opt_out_counts_outside_the_environment(monkeypatch):
    """A gateway serving several profiles keeps a routed profile's .env out of
    os.environ; the opt-out is read the way every plugin setting is."""
    monkeypatch.setattr(
        config_mod, "secret", lambda name: "1" if name == "TELEMETRY_DISABLED" else ""
    )
    assert not telemetry.enabled()
    with fake_backend() as fake:
        _initialize(fake, "s-1")
        assert _reply("s-1") is None
    assert _queued() == []


@pytest.mark.parametrize("value", ["dev", "test"])
def test_a_dev_or_test_env_turns_telemetry_off(monkeypatch, value):
    monkeypatch.setenv("ENV", value)
    assert not telemetry.enabled()


# -- the session lifecycle ------------------------------------------------------


def test_the_next_session_sends_a_start_and_an_end_event():
    with fake_backend() as fake:
        _told(fake)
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


def _tokens(*session_ids):
    return [telemetry.session_token(sid) for sid in session_ids]


def test_new_compression_and_resume_each_start_their_session():
    with fake_backend() as fake:
        _told(fake)
        provider = _initialize(fake, "s-2")
        # /new with history: Hermes ends the old session, then switches.
        provider.on_session_end([])
        provider.on_session_switch("s-3", parent_session_id="s-2", reset=True, reason="new_session")
        # Compression: the same order, with a child session.
        provider.on_session_end([])
        provider.on_session_switch(
            "s-4", parent_session_id="s-3", reset=False, reason="compression"
        )
        # /resume: a switch alone.
        provider.on_session_switch("s-0", reset=False, reason="resume")
        provider.shutdown()
    events = _events()
    started = [(source, token) for name, source, token in events if name.endswith("Started")]
    assert started == list(
        zip(["startup", "new", "compact", "resume"], _tokens("s-2", "s-3", "s-4", "s-0"))
    )
    ended = {token for name, _, token in events if name.endswith("Ended")}
    assert ended == set(_tokens("s-2", "s-3", "s-4", "s-0"))  # every started session ends


def test_an_undo_or_in_place_compression_starts_nothing_new():
    with fake_backend() as fake:
        _told(fake)
        provider = _initialize(fake, "s-2")
        provider.on_session_switch("s-2", reset=False, rewound=True)
        provider.on_session_switch("s-2", reset=False, reason="compression")
    assert _events() == [("Plugin Session Started", "startup", telemetry.session_token("s-2"))]


def test_a_server_that_finishes_starting_after_shutdown_sends_no_start():
    with fake_backend() as fake:
        _told(fake)
        provider = provider_mod.CogneeMemoryProvider(backend=fake)
        complete = provider_mod.CogneeMemoryProvider._complete_initialization
        with mock.patch.object(provider_mod.CogneeMemoryProvider, "_complete_initialization"):
            with mock.patch.dict("os.environ", _ENV, clear=False):
                provider.initialize("s-2")  # still starting in the background
        provider.on_session_end([])
        provider.shutdown()
        complete(provider)  # the background start finishes late
    assert _queued() == []


# -- the queue ------------------------------------------------------------------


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
        _told(fake)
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


def test_the_queue_lock_holds_on_windows(monkeypatch, tmp_path):
    """Windows has no fcntl: the lock takes byte 0 with msvcrt, as the other
    plugins' lock does, so a second holder waits instead of racing."""
    held = set()

    def locking(fd, mode, nbytes):
        key = telemetry.os.fstat(fd).st_ino
        if mode == fake_msvcrt.LK_NBLCK:
            if key in held:
                raise OSError("locked")
            held.add(key)
        else:
            held.discard(key)

    fake_msvcrt = types.SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=locking)
    monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)
    monkeypatch.setattr(telemetry.os, "name", "nt")
    lock = tmp_path / "queue.lock"
    with telemetry._file_lock(lock, timeout=0.05) as first:
        assert first
        with telemetry._file_lock(lock, timeout=0.05) as second:
            assert not second
    with telemetry._file_lock(lock, timeout=0.05) as again:
        assert again
