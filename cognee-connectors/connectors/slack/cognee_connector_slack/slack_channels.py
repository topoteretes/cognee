"""Whether a Slack app may join a channel, and the join itself, without a credential model.

Copied from cognee.modules.integrations.slack_channels (cognee dev, 2026-12-01).

Kept outside ``cognee_host`` on purpose, like its in-tree twin outside the ``slack``
package: the host modules load cognee's ``IntegrationCredential`` model, and a host with
its own model of the same table (Cloud's control plane) cannot load both. This module
imports nothing from cognee and works on Slack's own answers, so any host can call it with
its own Slack client.

The rule, for a channel a saved selection adds: a channel the app is already in needs
nothing, whoever invited it; otherwise an archived channel, a Slack Connect channel or one
awaiting approval to become one (only a person's ``/invite`` brings the app there), a
private channel and one Slack does not know are refused, and any other channel is joined (``conversations.join``, scope
``channels:join``), then told who selected it (``notice_text``).
"""

from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Any, Protocol

# What a person can do about each refusal, by Slack's own error code for
# ``conversations.info`` and ``conversations.join``.
REFUSALS = {
    "channel_not_found": "was not found: it was deleted, or it is a private channel "
    "Cognee was not invited to",
    "is_archived": "is archived, and Cognee cannot join an archived channel",
    "method_not_supported_for_channel_type": "is private; Cognee joins one only when "
    "someone in it types /invite @Cognee",
    "app_cannot_join_channel": "does not let Cognee join; ask someone in it to type "
    "/invite @Cognee",
    "too_many_members": "has as many members as Slack allows, so Cognee cannot join it",
    "channel_is_limited_access": "is open only to the people of its Salesforce record; ask "
    "someone in it to type /invite @Cognee",
    # These two are about the app's token or the workspace's access rules, not the channel.
    "no_permission": "could not be joined: Slack refused the app (no_permission), which may "
    "not be allowed to join channels in this workspace; ask a workspace admin",
    "access_denied": "could not be joined: Slack refused the app (access_denied), which may "
    "not be allowed to join channels in this workspace; ask a workspace admin",
}
SLACK_CONNECT = (
    "is shared with another organization (Slack Connect); Cognee joins one only when "
    "someone in it types /invite @Cognee"
)
MISSING_SCOPE = (
    "Reconnect Slack to grant Cognee permission to join channels (channels:join), "
    "then save again: Cognee is not in {channels}."
)


class SlackCall(Protocol):
    """One Slack Web API method with the bot token: its decoded answer, or the host's
    error when Slack refuses it."""

    def __call__(self, method: str, **params: Any) -> Awaitable[dict[str, Any]]: ...


@dataclass(frozen=True)
class ChannelCheck:
    """A channel described by ``conversations.info``: how to name it, whether the app is
    in it, and why it cannot be joined (``None``: it can)."""

    label: str
    member: bool
    refusal: str | None


def check_channel(channel_id: str, info: dict[str, Any]) -> ChannelCheck:
    """The verdict on the ``channel`` object ``conversations.info`` answered for
    ``channel_id`` (the caller checks that it describes that channel)."""
    label = f"#{info.get('name') or channel_id} ({channel_id})"
    if info.get("is_member"):
        # Whoever invited the app decided for this channel, Slack Connect or private.
        return ChannelCheck(label, member=True, refusal=None)
    if info.get("is_archived"):
        return ChannelCheck(label, member=False, refusal=REFUSALS["is_archived"])
    if info.get("is_ext_shared") or info.get("is_pending_ext_shared"):
        # Slack lists no join error for either: without this check the app would join. A
        # pending one awaits approval to become Slack Connect, and Slack's conversation
        # object page says to treat it as shared.
        return ChannelCheck(label, member=False, refusal=SLACK_CONNECT)
    if info.get("is_private") or info.get("is_im") or info.get("is_mpim"):
        return ChannelCheck(
            label, member=False, refusal=REFUSALS["method_not_supported_for_channel_type"]
        )
    return ChannelCheck(label, member=False, refusal=None)


async def join_channel(call: SlackCall, channel_id: str) -> bool:
    """Join the channel; whether this call joined it. Slack warns ``already_in_channel``
    on a join made meanwhile, by a second save for instance, which has posted the notice.
    A refusal is the ``call``'s own error; ``REFUSALS`` names what to tell the person."""
    answer = await call("conversations.join", channel=channel_id)
    # ``warning`` holds one code or several joined by commas (docs.slack.dev/apis/web-api);
    # ``response_metadata.warnings`` lists them too. Either one naming it decides.
    warnings = set((answer.get("warning") or "").split(","))
    metadata = answer.get("response_metadata")
    if isinstance(metadata, dict):
        warnings.update(metadata.get("warnings") or [])
    return "already_in_channel" not in warnings


def notice_text(installer: str) -> str:
    """The message the app posts right after it joined a channel ``installer`` (a Slack
    user id) selected. True after the join alone: the save can still be refused by a later
    channel's join, and then nothing is read until a save succeeds."""
    return (
        f"Cognee joined this channel because <@{installer}> selected it in Cognee. It reads "
        "a channel's messages once that selection is saved."
    )
