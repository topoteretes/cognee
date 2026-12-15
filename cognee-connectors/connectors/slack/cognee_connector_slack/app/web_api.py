"""The Slack Web API calls of the app, with the connection's bot token.

Reads go through the package's own client (:func:`slack_client`); messages are posted
with ``chat.postMessage`` and ``chat.postEphemeral`` (:func:`post_message`,
:func:`post_ephemeral`). Every call first asks the host whether it may reach Slack
(``SlackHost.require_outbound_http``), and none follows a redirect.
"""

import asyncio
import logging
from typing import Any

import aiohttp

# This package's source and client: its errors are the classes the app catches.
from cognee_connector_slack import source as slack_source_module
from cognee_connector_slack.app.host import SlackConnection, SlackHost
from cognee_connector_slack.source import SlackAPIError, SlackSourceError

logger = logging.getLogger(__name__)

_SLACK_API = "https://slack.com/api/"
_TIMEOUT = aiohttp.ClientTimeout(total=10)


def client_session(host: SlackHost, **kwargs: Any) -> aiohttp.ClientSession:
    """An aiohttp session for a Slack call, once the host allows it. ``kwargs`` go to the
    session; ``aiohttp.ClientSession`` is looked up at call time."""
    host.require_outbound_http()
    return aiohttp.ClientSession(**kwargs)


async def slack_client(host: SlackHost, connection: SlackConnection) -> Any:
    """The package's Slack client with the connection's bot token, once the host allows
    calls to Slack."""
    host.require_outbound_http()
    return slack_source_module.build_slack_service(await host.access_token(connection))


async def post_ephemeral(
    host: SlackHost,
    connection: SlackConnection,
    channel: str,
    user: str,
    payload: dict[str, Any],
    thread_ts: str | None = None,
) -> None:
    """Show ``payload`` to ``user`` alone in ``channel``, in the thread ``thread_ts`` when
    given. Logs a reply Slack refused or could not take; any other error raises."""
    try:
        await _post(
            host,
            connection,
            "chat.postEphemeral",
            _message(channel, payload, thread_ts) | {"user": user},
        )
    except (SlackSourceError, aiohttp.ClientError, asyncio.TimeoutError, *host.refusals):
        # Slack refused or could not be reached: an undelivered reply must not crash the
        # detached handler. Any other error is a fault and raises.
        logger.exception("Slack chat.postEphemeral failed for team %s", connection.team_id)


async def post_message(
    host: SlackHost,
    connection: SlackConnection,
    channel: str,
    payload: dict[str, Any],
    thread_ts: str | None = None,
) -> None:
    """Post ``payload`` as a message in ``channel``, in the thread ``thread_ts`` when given,
    visible to everyone in it. Raises when Slack does not take it."""
    await _post(host, connection, "chat.postMessage", _message(channel, payload, thread_ts))


def _message(channel: str, payload: dict[str, Any], thread_ts: str | None) -> dict[str, Any]:
    # The sources are links; unfolded, each became a preview of a whole message under a
    # one-line answer (live, 2026-11-12).
    body = {
        "channel": channel,
        "text": payload["text"],
        "unfurl_links": False,
        "unfurl_media": False,
    }
    if payload.get("blocks"):
        body["blocks"] = payload["blocks"]
    if thread_ts:
        body["thread_ts"] = thread_ts
    return body


async def _post(
    host: SlackHost, connection: SlackConnection, method: str, body: dict[str, Any]
) -> None:
    """Call the Slack Web API ``method`` with the bot token. Raises ``SlackAPIError`` when
    Slack refuses it, answers another status or a body that is not a JSON object."""
    token = await host.access_token(connection)
    async with (
        client_session(host, timeout=_TIMEOUT) as session,
        session.post(
            _SLACK_API + method,
            json=body,
            headers={"Authorization": f"Bearer {token}"},
            # A Location header must not send the bot token elsewhere (SDK-832).
            allow_redirects=False,
        ) as response,
    ):
        if response.status != 200:
            raise SlackAPIError(method, f"HTTP {response.status}")
        try:
            # Any content type, as ``SlackClient`` reads it: a proxy's HTML page is the
            # decode error below, not a ``ContentTypeError`` that looks like the network.
            answer = await response.json(content_type=None)
        except ValueError:
            answer = None
    if not isinstance(answer, dict):
        raise SlackAPIError(method, "invalid_response")
    if not answer.get("ok"):
        raise SlackAPIError(method, answer.get("error", "unknown"))
