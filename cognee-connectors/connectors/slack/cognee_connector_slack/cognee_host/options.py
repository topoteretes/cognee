"""Slack's per-connection sync options: how far back a channel is read.

Copied from cognee.modules.integrations.slack.options (cognee dev, 2026-11-30).
"""

import re
from datetime import date, datetime, timedelta, timezone
from typing import Any

from cognee.modules.integrations.base import SYNC_OPTIONS_KEY
from pydantic import BaseModel, ConfigDict, field_validator

# What the owner can pick besides ``"all"``, in days back from the day of saving.
HISTORY_PRESETS = (30, 60, 180, 365)
HISTORY_SINCE = "history_since"
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
_EPOCH_DAY = date(1970, 1, 1)  # a day starting at second 0 or before is no Slack ``oldest``


class SlackSyncOptions(BaseModel):
    """``history_since`` is the oldest UTC day kept, ``None`` is everything.

    A preset of N is resolved here, once, to the day N days back (kept with the days after
    it), so the bound is a fixed date: a save that sends the stored day back changes
    nothing, while one that sends the same preset again on another day moves the bound.
    """

    model_config = ConfigDict(extra="forbid")

    history_since: date | None = None

    @field_validator(HISTORY_SINCE, mode="before")
    @classmethod
    def _resolve_preset(cls, value: Any) -> Any:
        presets = ", ".join(map(str, HISTORY_PRESETS))
        if value == "all":
            return None
        if isinstance(value, int) and not isinstance(value, bool):
            if value not in HISTORY_PRESETS:
                raise ValueError(f"a preset is one of {presets}")
            return _today() - timedelta(days=value)
        if isinstance(value, str) and _DAY.fullmatch(value):
            return value
        raise ValueError(f'must be one of {presets}, "all" or a UTC day, YYYY-MM-DD')

    @field_validator(HISTORY_SINCE)
    @classmethod
    def _not_in_the_future(cls, value: date | None) -> date | None:
        if value is None:
            return None
        if value > _today():
            raise ValueError("must not be later than today (UTC)")
        if value <= _EPOCH_DAY:
            raise ValueError("must be later than 1970-01-01")
        return value


def _today() -> date:
    return datetime.now(timezone.utc).date()


def history_since(provider_metadata: dict[str, Any] | None) -> str | None:
    """The connection's saved bound as ``YYYY-MM-DD``, ``None`` when it reads everything."""
    return ((provider_metadata or {}).get(SYNC_OPTIONS_KEY) or {}).get(HISTORY_SINCE)
