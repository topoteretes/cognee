"""Slack's sync options: a preset is resolved once, at save, to a fixed UTC day.

Copied from cognee.tests.unit.modules.integrations.test_slack_options (cognee dev, 2026-11-30).
"""

from datetime import date

import pytest
from cognee.modules.integrations.base import SYNC_OPTIONS_KEY, validated_sync_options

from cognee_connector_slack.cognee_host import options as options_module
from cognee_connector_slack.cognee_host.adapter import SlackIntegration
from cognee_connector_slack.cognee_host.options import SlackSyncOptions, history_since

TODAY = date(2026, 11, 30)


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
    assert validated({"history_since": "all"}) == {"history_since": None}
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
    with pytest.raises(ValueError, match=r"30, 60, 180, 365, \"all\" or a UTC day"):
        validated({"history_since": value})


def test_the_message_for_a_wrong_preset_lists_the_presets():
    with pytest.raises(ValueError, match="30, 60, 180, 365"):
        validated({"history_since": 45})


def test_a_day_later_than_today_is_refused_at_save_not_at_the_next_sync():
    with pytest.raises(ValueError, match="must not be later than today"):
        validated({"history_since": "2026-12-01"})
    assert validated({"history_since": "2026-11-30"}) == {"history_since": "2026-11-30"}


def test_an_unknown_option_is_refused_with_the_supported_one():
    with pytest.raises(ValueError, match="Supported: history_since"):
        validated({"days": 30})
