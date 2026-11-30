"""Slack's per-connection sync options: how far back a channel is read."""

from datetime import date, datetime, timedelta, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from cognee.modules.integrations.base import SYNC_OPTIONS_KEY

# What the owner can pick besides ``"all"``, in days back from the day of saving.
HISTORY_PRESETS = (30, 60, 180, 365)
HISTORY_SINCE = "history_since"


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
        if isinstance(value, str):
            # Lazy, like the sync's: the connectors package imports every connector.
            from cognee.tasks.ingestion.connectors.slack import history_floor

            history_floor(value)  # the source's own definition of a day it can read
            return value
        raise ValueError(f'must be one of {presets}, "all" or a UTC day, YYYY-MM-DD')


def _today() -> date:
    return datetime.now(timezone.utc).date()


def history_since(provider_metadata: dict[str, Any] | None) -> str | None:
    """The connection's saved bound as ``YYYY-MM-DD``, ``None`` when it reads everything."""
    return ((provider_metadata or {}).get(SYNC_OPTIONS_KEY) or {}).get(HISTORY_SINCE)
