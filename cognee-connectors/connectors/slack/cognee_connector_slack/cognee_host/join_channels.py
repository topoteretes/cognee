"""Join the public channels a save adds, before the selection is stored.

Copied from cognee.modules.integrations.slack.join_channels (cognee dev, 2026-12-01).

Which channel may be joined, the join and the notice's text are the rules of
:mod:`cognee_connector_slack.slack_channels`; this module adds the connection: its
token, its installer, the 422 and the notice's post.
"""

import asyncio
import logging
from typing import Any

import aiohttp
from cognee.modules.integrations.ingestion import RateLimitedError
from cognee.modules.integrations.models.IntegrationCredential import IntegrationCredential
from cognee.modules.integrations.outbound import require_outbound_http

from cognee_connector_slack.cognee_host.persistence import PROVIDER
from cognee_connector_slack.slack_channels import (
    MISSING_SCOPE,
    REFUSALS,
    ChannelCheck,
    SlackCall,
    check_channel,
    join_channel,
    notice_text,
)

logger = logging.getLogger(__name__)


class SlackChannelSelectionError(ValueError):
    """A selected channel the app cannot join; the message names it (the router's 422)."""


async def join_selected_channels(credential: IntegrationCredential, channel_ids: list[str]) -> None:
    """Make the app a member of each channel in ``channel_ids``, the ones a save adds.

    Raises ``SlackChannelSelectionError`` naming every channel that cannot be joined, before
    any join; or the channel whose join Slack refused or failed once earlier ones are joined
    (the app stays in those, and a save sent again finds it a member), naming those too. A
    rate limit is ``RateLimitedError`` (the router answers 429 with Slack's ``Retry-After``).
    Any other failure propagates.
    """
    from cognee_connector_slack.cognee_host.adapter import _picker_client, access_token_for
    from cognee_connector_slack.source import SlackAPIError, SlackRateLimitedError

    if not channel_ids:
        return
    require_outbound_http(PROVIDER)
    client = _picker_client(await access_token_for(credential))

    async def call(method: str, **params: Any) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(client.call, method, **params)
        except SlackRateLimitedError as error:
            raise RateLimitedError(
                f"Slack {method} is rate limited", retry_after=error.retry_after
            ) from None

    known = await _list_channels(call)
    checks = {
        channel_id: await _describe(call, channel_id, known) for channel_id in sorted(channel_ids)
    }
    refused = [f"{check.label} {check.refusal}" for check in checks.values() if check.refusal]
    if refused:
        raise SlackChannelSelectionError("Slack channel " + "; ".join(refused) + ".")
    to_join = {channel_id: check.label for channel_id, check in checks.items() if not check.member}
    if not to_join:
        return
    # Asked only when a notice will name the installer: saving channels the app is in
    # needs no installer.
    installer = (credential.provider_metadata or {}).get("installed_by_slack_user_id")
    if not installer:
        raise SlackChannelSelectionError(
            "Reconnect Slack to identify the user authorizing channel access."
        )
    joined: list[str] = []
    for channel_id, label in to_join.items():
        try:
            if await _join(call, channel_id, to_join):
                joined.append(label)
                await _post_notice(credential, channel_id, installer)
        except SlackAPIError as error:
            if not joined:
                raise
            # The cause stays in the log; the person is told what is already done.
            logger.warning("Slack join of %s failed after joining %s: %s", label, joined, error)
            raise SlackChannelSelectionError(
                f"Slack failed while Cognee was joining {label}. Cognee already joined "
                f"{', '.join(joined)} and said so in the channel; save again to finish."
            ) from error


async def _list_channels(call: SlackCall) -> dict[str, dict[str, Any]]:
    """Every channel the app can see, archived ones too, by id, from one paginated listing.

    The channel objects carry what ``check_channel`` reads, so a save asks Slack once per
    page of 200 (the size its docs recommend) instead of once per channel it adds; only a
    channel the listing lacks (a private one the app is not in, a deleted one) is described
    on its own.
    """
    known: dict[str, dict[str, Any]] = {}
    cursor = ""
    while True:
        params: dict[str, Any] = {
            "types": "public_channel,private_channel",
            "exclude_archived": "false",
            "limit": 200,
        }
        if cursor:
            params["cursor"] = cursor
        answer = await call("conversations.list", **params)
        known.update({channel["id"]: channel for channel in answer.get("channels") or []})
        cursor = (answer.get("response_metadata") or {}).get("next_cursor") or ""
        if not cursor:
            return known


async def _describe(
    call: SlackCall, channel_id: str, known: dict[str, dict[str, Any]]
) -> ChannelCheck:
    """The verdict on the channel; one Slack does not know is refused under its bare id."""
    from cognee_connector_slack.source import SlackAPIError

    if channel_id in known:
        return check_channel(channel_id, known[channel_id])
    try:
        answer = await call("conversations.info", channel=channel_id)
    except SlackAPIError as error:
        if error.code == "channel_not_found":
            return ChannelCheck(channel_id, member=False, refusal=REFUSALS["channel_not_found"])
        raise
    info = answer.get("channel") or {}
    if info.get("id") != channel_id:
        raise SlackAPIError("conversations.info", "invalid_response")
    return check_channel(channel_id, info)


async def _join(call: SlackCall, channel_id: str, to_join: dict[str, str]) -> bool:
    """Join the channel; whether this call joined it, with Slack's refusals named.
    ``to_join`` maps every channel this save joins to its label."""
    from cognee_connector_slack.source import SlackAPIError, SlackMissingScopeError

    label = to_join[channel_id]
    try:
        return await join_channel(call, channel_id)
    except SlackMissingScopeError:
        raise SlackChannelSelectionError(
            MISSING_SCOPE.format(channels=", ".join(to_join.values()))
        ) from None
    except SlackAPIError as error:
        if error.code not in REFUSALS:
            raise
        raise SlackChannelSelectionError(f"Slack channel {label} {REFUSALS[error.code]}.") from None


async def _post_notice(credential: IntegrationCredential, channel_id: str, installer: str) -> None:
    """Tell the channel the app joined it and who selected it.

    A notice Slack refuses or never answers is logged and the save goes on: the join is
    done, the app cannot leave (no ``channels:manage``), and a save sent again finds it a
    member, so refusing would not get the notice posted either. That includes ``ok: false``
    with ``token_revoked`` or ``invalid_auth``: logged as a refusal, the selection is stored,
    and the sync reports the lost token later (``failed_auth``). A connection that went
    inactive or lost its token meanwhile propagates (404 or 502): nothing is stored into it.
    """
    from cognee_connector_slack.app.web_api import post_message
    from cognee_connector_slack.cognee_host.host import HOST, slack_connection
    from cognee_connector_slack.source import SlackAPIError

    try:
        await post_message(
            HOST, slack_connection(credential), channel_id, {"text": notice_text(installer)}
        )
    except SlackAPIError as error:
        logger.warning(
            "Slack join notice not posted for team %s channel %s: Slack refused it (%s)",
            credential.provider_account_id,
            channel_id,
            error.code,
        )
    except (aiohttp.ClientError, asyncio.TimeoutError) as error:
        logger.warning(
            "Slack join notice not posted for team %s channel %s: no answer from Slack (%r)",
            credential.provider_account_id,
            channel_id,
            error,
        )
