"""Slack's sync options: a preset is resolved once, at save, to a fixed UTC day.

Copied from cognee.tests.unit.modules.integrations.test_slack_options (cognee dev, 2026-11-30).
"""

import sys
import time
from datetime import date, datetime, timedelta, timezone

import pytest
from cognee.modules.integrations.base import SYNC_OPTIONS_KEY, validated_sync_options
from pydantic import ValidationError

from cognee_connector_slack.cognee_host import options as options_module
from cognee_connector_slack.cognee_host.adapter import SlackIntegration
from cognee_connector_slack.cognee_host.options import SlackSyncOptions, history_since

TODAY = date(2026, 11, 30)
REAL_TODAY = options_module._today


@pytest.fixture(autouse=True)
def today(monkeypatch):
    monkeypatch.setattr(options_module, "_today", lambda: TODAY)


def validated(options: dict) -> dict:
    return validated_sync_options(SlackIntegration(), options)


def test_slack_declares_its_options_model():
    assert SlackIntegration.sync_options_model is SlackSyncOptions


@pytest.mark.parametrize(
    ("preset", "day"),
    [(30, "2026-10-31"), (60, "2026-10-01"), (180, "2026-06-03"), (365, "2025-11-30")],
)
def test_a_preset_is_stored_as_the_day_it_names(preset, day):
    assert validated({"history_since": preset}) == {"history_since": day}


def test_all_is_stored_as_no_bound_and_so_is_a_connection_that_never_chose():
    assert validated({"history_since": "all"}) == {}
    assert history_since({SYNC_OPTIONS_KEY: {"history_since": None}}) is None
    assert history_since({}) is None and history_since(None) is None


def test_the_stored_day_sent_back_is_kept_not_recomputed(monkeypatch):
    saved = validated({"history_since": 30})
    monkeypatch.setattr(options_module, "_today", lambda: date(2026, 12, 15))

    assert validated(saved) == saved, "a later save that resends the day moves nothing"
    assert validated({"history_since": 30}) != saved, "the same preset on another day does"


def test_the_saved_bound_is_read_from_the_connection():
    assert history_since({SYNC_OPTIONS_KEY: {"history_since": "2026-10-31"}}) == "2026-10-31"


@pytest.mark.parametrize(
    "value", [45, 0, -30, True, "yesterday", "2026-13-01", 30.5, "30", "All", "", [], {}]
)
def test_a_value_that_is_not_a_preset_or_a_day_is_refused(value):
    with pytest.raises(ValueError, match="history_since"):
        validated({"history_since": value})


@pytest.mark.parametrize("value", ["1761868800", 1761868800.0, "2026-10-31T00:00:00Z", "20261031"])
def test_only_a_day_string_a_preset_or_all_is_taken_not_an_epoch_or_a_datetime(value):
    """One way to write a day: pydantic would also read an epoch as a date."""
    with pytest.raises(ValueError, match=r"UTC day, YYYY-MM-DD"):
        validated({"history_since": value})


def test_the_message_for_a_wrong_preset_lists_the_presets():
    with pytest.raises(ValueError, match="30, 60, 180, 365"):
        validated({"history_since": 45})


def test_a_day_later_than_today_is_refused_at_save_not_at_the_next_sync():
    """The source's own check, so it follows the real clock, not the patched ``_today``."""
    today = datetime.now(timezone.utc).date()
    tomorrow = (today + timedelta(days=1)).isoformat()
    with pytest.raises(ValueError, match="must not be later than today"):
        validated({"history_since": tomorrow})
    assert validated({"history_since": today.isoformat()}) == {"history_since": today.isoformat()}


def test_an_unknown_option_is_refused_with_the_supported_one():
    with pytest.raises(ValueError, match="Supported: history_since"):
        validated({"days": 30})


def test_what_the_owner_gets_back_is_accepted_again():
    """``all`` stores nothing, so GET and PUT return no options, never a null to send back."""
    stored = validated({"history_since": "all"})

    assert stored == {}
    assert validated(stored) == stored
    with pytest.raises(ValueError, match="history_since"):
        validated({"history_since": None})


@pytest.mark.parametrize("day", ["1970-01-01", "1969-12-31", "0001-01-01"])
def test_a_day_that_starts_at_or_before_the_epoch_is_refused_at_save(day):
    """Its ``oldest`` would be zero or negative, a ``ts`` Slack does not document."""
    with pytest.raises(ValueError, match="later than 1970-01-01"):
        validated({"history_since": day})
    assert validated({"history_since": "1970-01-02"}) == {"history_since": "1970-01-02"}


def test_the_model_refuses_a_key_it_does_not_declare():
    with pytest.raises(ValidationError, match="days"):
        SlackSyncOptions.model_validate({"history_since": None, "days": 30})


@pytest.mark.skipif(sys.platform == "win32", reason="time.tzset is POSIX only")
@pytest.mark.parametrize("zone", ["Pacific/Kiritimati", "Etc/GMT+12"])
def test_today_is_the_utc_day_in_any_local_time_zone(zone, monkeypatch):
    """Not patched like the rest: UTC+14 and UTC-12 differ from UTC on the date for half a day each."""
    monkeypatch.setenv("TZ", zone)
    time.tzset()
    try:
        before = datetime.now(timezone.utc).date()
        got = REAL_TODAY()
        after = datetime.now(timezone.utc).date()
    finally:
        monkeypatch.undo()
        time.tzset()
    assert before <= got <= after
