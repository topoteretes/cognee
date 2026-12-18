"""``@cognee status``: who the member is to the server, what the app does with this channel,
and the workspace's sync.

Every row comes from data the host already keeps: the member's link, the connection
(installer, selection, command allowlist), the answer's own scope rule (``channel_scope``)
and the sync as last recorded (``SlackHost.sync_facts``). A row that needs Slack and cannot
reach it says "Unknown" and the failure is logged, so Slack being down never hides the
rest; a failing read of the host's own data fails the status. A selected private channel is
only ever counted: the member asking may not be in it.
"""

import logging
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from cognee_connector_slack.app import membership
from cognee_connector_slack.app.host import (
    SlackAccountNotFoundError,
    SlackConnection,
    SlackHost,
    SyncFacts,
)
from cognee_connector_slack.source import SlackSourceError

logger = logging.getLogger(__name__)

UNKNOWN = "Unknown"
FOOTER = "Manage channels in cognee → Integrations. Only you can see this."


async def status_message(
    host: SlackHost,
    connection: SlackConnection,
    owner_user_id: UUID | None,
    *,
    channel: str | None,
    member: str,
) -> dict[str, Any]:
    """The status of ``channel`` (``None`` in a direct message) for the Slack ``member``
    linked as ``owner_user_id`` (``None`` when not linked), as ``{"text", "blocks"}``."""
    installer = connection.installer
    groups = [
        [
            ("You", await _you(host, owner_user_id)),
            ("Connected by", f"<@{installer}>" if installer else UNKNOWN),
        ],
        [
            ("This channel", _this_channel(connection, channel, installer)),
            ("Answers here", await _answers_here(host, connection, channel, member)),
        ],
    ]
    memory = await _memory(host, connection)
    facts = host.sync_facts(connection)
    groups.append(
        [
            ("Memory", memory),
            ("History", _history(facts)),
            ("Last sync", _last_sync(facts)),
            ("Next sync", await _next_sync(host, connection, facts)),
        ]
    )
    blocks: list[dict[str, Any]] = [
        {"type": "section", "text": {"type": "mrkdwn", "text": "*cognee status*"}}
    ]
    for rows in groups:
        blocks += [
            {"type": "divider"},
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*{label}*\n{value}"} for label, value in rows
                ],
            },
        ]
    blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": FOOTER}]})
    text = "\n".join(
        ["cognee status", *(f"{label}: {value}" for rows in groups for label, value in rows)]
    )
    return {"text": text, "blocks": blocks}


async def _you(host: SlackHost, owner_user_id: UUID | None) -> str:
    if owner_user_id is None:
        return "Not linked: send `@cognee link`"
    try:
        return f"Linked as {await host.account_email(owner_user_id)}"
    except SlackAccountNotFoundError:
        logger.error("A Slack member is linked to a deleted cognee user")
        return UNKNOWN


def _this_channel(connection: SlackConnection, channel: str | None, installer: str | None) -> str:
    if channel is None:
        return "This is a direct message"
    if channel in connection.selected_channels():
        synced = "Synced"
    else:
        synced = f"Not synced: ask <@{installer}> to add it" if installer else "Not synced"
    commands = "commands on" if connection.channel_allowed(channel) else "Commands are off here"
    return f"{synced} · {commands}"


async def _answers_here(
    host: SlackHost, connection: SlackConnection, channel: str | None, member: str
) -> str:
    if channel is None:
        return "Your channels and your memory"
    scope = await membership.channel_scope(host, connection, channel, member)
    if not scope.known:
        return UNKNOWN
    if scope.shared:
        return "Read this channel only (shared with another organization)"
    if scope.guest:
        return "Read this channel only (you are a guest here)"
    others = len([scoped for scoped in scope.channels if scoped != channel])
    counted = f"{others} public channel{'' if others == 1 else 's'}"
    if channel not in scope.channels:
        return f"Read {counted}"
    return f"Read <#{channel}>" + (f" and {counted}" if others else "")


async def _memory(host: SlackHost, connection: SlackConnection) -> str:
    selected = connection.selected_channels()
    try:
        public = await membership.public_channels(host, connection)
    except (SlackSourceError, *host.refusals):  # one row says Unknown, the rest still shows
        logger.exception("Could not ask Slack which channels are public for the status")
        return UNKNOWN
    items = await host.workspace_item_count(connection)
    shown = len([channel for channel in selected if channel in public])
    return (
        f"{_count(len(selected), 'channel')} synced"
        f" ({shown} public, {len(selected) - shown} private) · {_count(items, 'conversation')}"
    )


def _history(facts: SyncFacts) -> str:
    return "Everything" if facts.history_since is None else f"From {facts.history_since}"


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" + ("" if number == 1 else "s")


def _last_sync(facts: SyncFacts) -> str:
    last = facts.last_synced_at
    if last is None:
        return "Not yet"
    lines = [f"{_slack_date(last)} · {facts.new_items} new, {facts.failed_items} failed"]
    return "\n".join(lines + facts.degraded_reasons)


async def _next_sync(host: SlackHost, connection: SlackConnection, facts: SyncFacts) -> str:
    if host.sync_running(connection):
        return "Syncing now"
    if await host.sync_paused(connection):
        return "Paused by the owner"
    if not facts.sync_enabled:
        return "Off on this server"
    if not connection.selected_channels():
        return "No channels selected"
    due = facts.next_sync_at
    if due is None or due <= datetime.now(timezone.utc):
        return "Within a minute"
    return _slack_date(due)


def _slack_date(moment: datetime) -> str:
    """A Slack date token, shown in the reader's own time zone, with a UTC fallback."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)  # SQLite stores UTC without a zone
    fallback = moment.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"<!date^{int(moment.timestamp())}^{{date_short_pretty}} at {{time}}|{fallback}>"
