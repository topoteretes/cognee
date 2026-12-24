"""Coding mode on the shared local server (SDK-1336).

Hermes starts the server in coding mode only on an explicit
COGNEE_CODING_MEMORY=true, stamps the pidfile with it, and tells the user once
per session start when it joins a server another plugin started in coding mode.
"""

import io
import json
import logging
import os
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from _char_helpers import FakeBackend  # noqa: E402
from cognee_integration_hermes import provider as provider_mod  # noqa: E402
from cognee_integration_hermes import runtime_env  # noqa: E402
from cognee_integration_hermes import server_bootstrap as sb  # noqa: E402

_CODING_KEYS = ("DISTILLATION_MODE", "AUTO_FEEDBACK", "ACCEPT_LOCAL_FILE_PATH")
_FEEDBACK_CLAUSE = "it doesn't learn from feedback on its answers, and "


@pytest.fixture
def state(tmp_path, monkeypatch):
    """Pidfiles under tmp_path instead of the developer's ~/.cognee-plugin."""
    monkeypatch.setattr(sb, "SHARED_PLUGIN_STATE_DIR", tmp_path)
    monkeypatch.setattr(runtime_env, "RUNTIME_DIR", tmp_path / "hermes" / "runtime")
    for key in _CODING_KEYS:
        monkeypatch.delenv(key, raising=False)
    return tmp_path


def _spawned_env(state, **environ):
    with (
        mock.patch.dict(os.environ, environ, clear=False),
        mock.patch.object(sb, "server_workdir", return_value=str(state / "work")),
        mock.patch.object(sb.subprocess, "Popen") as popen,
    ):
        popen.return_value.pid = 4321
        sb._spawn(8011, "", "", os.devnull, python="/runtime/bin/python")
    return popen.call_args.kwargs["env"]


def _pidfile_record():
    return json.loads(runtime_env._pidfile(8011).read_text())


# --- starting the server ------------------------------------------------------


@pytest.mark.parametrize("value", ["true", "1", "YES", " on ", "True"])
def test_explicit_true_starts_coding_mode(state, value):
    env = _spawned_env(state, COGNEE_CODING_MEMORY=value)
    assert env["DISTILLATION_MODE"] == "coding"
    assert env["AUTO_FEEDBACK"] == "false"
    assert env["ACCEPT_LOCAL_FILE_PATH"] == "true"
    assert _pidfile_record()["coding_memory"] is True


@pytest.mark.parametrize("value", [None, "", "false", "0", "no", "off", "maybe"])
def test_unset_or_other_values_start_a_normal_server(state, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("COGNEE_CODING_MEMORY", raising=False)
        env = _spawned_env(state)
    else:
        env = _spawned_env(state, COGNEE_CODING_MEMORY=value)
    assert "DISTILLATION_MODE" not in env
    assert "ACCEPT_LOCAL_FILE_PATH" not in env
    assert env["AUTO_FEEDBACK"] == "true"  # the default, unchanged
    assert _pidfile_record()["coding_memory"] is False


def test_an_explicit_server_setting_wins(state):
    env = _spawned_env(state, COGNEE_CODING_MEMORY="true", AUTO_FEEDBACK="true")
    assert env["AUTO_FEEDBACK"] == "true"
    assert env["DISTILLATION_MODE"] == "coding"


def test_apply_coding_mode_env_changes_nothing_when_off():
    env = {"COGNEE_CODING_MEMORY": "false"}
    assert sb.apply_coding_mode_env(env) is False
    assert env == {"COGNEE_CODING_MEMORY": "false"}


@pytest.mark.parametrize("value, coding", [("true", True), ("false", False)])
def test_a_spawned_server_is_recorded_where_the_other_plugins_look(state, value, coding):
    """Claude Code, Codex, Cursor and Antigravity read only the shared pidfile."""
    _spawned_env(state, COGNEE_CODING_MEMORY=value)
    record = json.loads((state / "server-8011.pid").read_text())
    assert record["pid"] == 4321
    assert record["port"] == 8011
    assert record["coding_memory"] is coding
    assert _pidfile_record()["pid"] == 4321  # Hermes's own record stays


def test_a_failed_shared_record_never_stops_the_spawn(state, monkeypatch):
    (state / "server-8011.pid").mkdir(parents=True)  # unwritable as a file
    _spawned_env(state, COGNEE_CODING_MEMORY="true")
    assert _pidfile_record()["coding_memory"] is True


def test_the_pidfile_omits_the_stamp_when_not_given(state):
    runtime_env.write_server_pidfile(1, 8011, "/py")
    assert "coding_memory" not in _pidfile_record()


# --- reading the running server's mode ------------------------------------------


def _health(body):
    response = mock.MagicMock()
    response.__enter__.return_value = io.BytesIO(json.dumps(body).encode("utf-8"))
    response.__exit__.return_value = False
    return mock.patch.object(sb.urllib.request, "urlopen", return_value=response)


def _health_down():
    return mock.patch.object(sb.urllib.request, "urlopen", side_effect=OSError("refused"))


def test_mode_from_health(state):
    with _health({"status": "ready", "modes": {"distillation": "coding", "auto_feedback": False}}):
        assert sb.server_coding_mode(8011) == {"coding": True, "auto_feedback": False}
    with _health({"modes": {"distillation": "default", "auto_feedback": True}}):
        assert sb.server_coding_mode(8011) == {"coding": False, "auto_feedback": True}
    with _health({"modes": {"distillation": "coding"}}):
        assert sb.server_coding_mode(8011) == {"coding": True, "auto_feedback": None}


def test_health_is_asked_with_a_short_timeout(state):
    with _health({"modes": {"distillation": "coding"}}) as urlopen:
        sb.server_coding_mode(8011)
    assert urlopen.call_args.args[0] == "http://127.0.0.1:8011/health"
    assert urlopen.call_args.kwargs["timeout"] <= 1.5


def _write_shared_pidfile(state, record):
    (state / "server-8011.pid").write_text(json.dumps(record))


def test_an_older_server_falls_back_to_the_shared_pidfile(state):
    _write_shared_pidfile(state, {"pid": os.getpid(), "port": 8011, "coding_memory": True})
    with _health({"status": "ready"}):
        assert sb.server_coding_mode(8011) == {"coding": True, "auto_feedback": None}
    with _health_down():
        assert sb.server_coding_mode(8011) == {"coding": True, "auto_feedback": None}


def test_falls_back_to_hermes_own_pidfile(state):
    runtime_env.write_server_pidfile(os.getpid(), 8011, "/py", coding_memory=False)
    with _health_down():
        assert sb.server_coding_mode(8011) == {"coding": False, "auto_feedback": None}


def test_unknown_without_modes_or_a_live_stamp(state):
    with _health({"status": "ready"}):
        assert sb.server_coding_mode(8011) is None
    # A record without a stamp, and one whose process is gone, say nothing.
    _write_shared_pidfile(state, {"pid": os.getpid(), "port": 8011})
    with _health_down():
        assert sb.server_coding_mode(8011) is None
    _write_shared_pidfile(state, {"pid": 4242, "port": 8011, "coding_memory": True})
    with (
        _health_down(),
        mock.patch.object(runtime_env, "_alive", return_value=False),
    ):
        assert sb.server_coding_mode(8011) is None


# --- the note -------------------------------------------------------------------


def test_note_for_a_coding_server_hermes_did_not_ask_for(monkeypatch):
    monkeypatch.delenv("COGNEE_CODING_MEMORY", raising=False)
    for feedback in (False, None):
        mode = {"coding": True, "auto_feedback": feedback}
        with mock.patch.object(sb, "server_coding_mode", return_value=mode):
            note = sb.coding_server_note(8011)
        assert note.startswith("Cognee · the shared Cognee server runs in coding mode")
        assert _FEEDBACK_CLAUSE in note
        assert "COGNEE_CODING_MEMORY=false in ~/.cognee/.env" in note


def test_note_leaves_out_feedback_when_the_server_still_learns_from_it(monkeypatch):
    monkeypatch.delenv("COGNEE_CODING_MEMORY", raising=False)
    mode = {"coding": True, "auto_feedback": True}
    with mock.patch.object(sb, "server_coding_mode", return_value=mode):
        note = sb.coding_server_note(8011)
    assert "feedback" not in note
    assert "learns less while it runs: it adds new lessons only when a session ends." in note


@pytest.mark.parametrize(
    "mode",
    [None, {"coding": False, "auto_feedback": True}, {"coding": False, "auto_feedback": None}],
)
def test_no_note_for_a_normal_or_unknown_server(monkeypatch, mode):
    monkeypatch.delenv("COGNEE_CODING_MEMORY", raising=False)
    with mock.patch.object(sb, "server_coding_mode", return_value=mode):
        assert sb.coding_server_note(8011) == ""


def test_no_note_when_hermes_asked_for_coding_mode(monkeypatch):
    monkeypatch.setenv("COGNEE_CODING_MEMORY", "true")
    mode = {"coding": True, "auto_feedback": False}
    with mock.patch.object(sb, "server_coding_mode", return_value=mode) as probe:
        assert sb.coding_server_note(8011) == ""
    probe.assert_not_called()


def test_errors_show_nothing(monkeypatch):
    monkeypatch.delenv("COGNEE_CODING_MEMORY", raising=False)
    with mock.patch.object(sb, "server_coding_mode", side_effect=RuntimeError("boom")):
        assert sb.coding_server_note(8011) == ""


# --- session start --------------------------------------------------------------


def _local_session(monkeypatch, note=None, side_effect=None):
    for key in ("COGNEE_BASE_URL", "COGNEE_SERVICE_URL", "COGNEE_EMBEDDED"):
        monkeypatch.setenv(key, "")
    p = provider_mod.CogneeMemoryProvider(backend=FakeBackend())
    with (
        mock.patch.object(
            provider_mod, "ensure_local_server", return_value="http://127.0.0.1:8011"
        ),
        mock.patch.object(
            provider_mod, "coding_server_note", return_value=note, side_effect=side_effect
        ) as probe,
        mock.patch.object(provider_mod.CogneeMemoryProvider, "_arm_exit_watcher"),
    ):
        p.initialize("sid")
    return probe


def test_session_start_warns_once_on_a_coding_server(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger=provider_mod.logger.name):
        probe = _local_session(monkeypatch, note="Cognee · the shared Cognee server runs in X")
    probe.assert_called_once_with(8011)
    assert [r.getMessage() for r in caplog.records].count(
        "Cognee · the shared Cognee server runs in X"
    ) == 1


def test_session_start_says_nothing_without_a_note(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger=provider_mod.logger.name):
        _local_session(monkeypatch, note="")
    assert not any("Cognee ·" in r.getMessage() for r in caplog.records)


def test_session_start_swallows_errors(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger=provider_mod.logger.name):
        _local_session(monkeypatch, side_effect=RuntimeError("boom"))
    assert not any("boom" in r.getMessage() for r in caplog.records)


def test_remote_mode_never_checks(monkeypatch):
    monkeypatch.setenv("COGNEE_BASE_URL", "https://example.invalid")
    p = provider_mod.CogneeMemoryProvider(backend=FakeBackend())
    with (
        mock.patch.object(provider_mod, "coding_server_note") as probe,
        mock.patch.object(provider_mod.CogneeMemoryProvider, "_arm_exit_watcher"),
    ):
        p.initialize("sid")
    probe.assert_not_called()
