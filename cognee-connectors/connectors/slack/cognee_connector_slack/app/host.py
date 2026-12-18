"""What the Slack app needs from the server it runs on: :class:`SlackHost`.

The app (``@cognee``, the event and interactive dispatch, the replies, the privacy scope of
an answer) is the same wherever it runs. Where the connection is stored, who a Slack member
is to the server, how memory is searched and kept, and how the channel sync runs are the
server's, so the app reaches them through this one protocol and the values below. A cognee
server implements it in :mod:`cognee_connector_slack.cognee_host.host`.

Nothing here imports a host.
"""

import re
from collections.abc import Coroutine
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol
from uuid import UUID

# A Slack channel id the sync and the selection accept: a public (C) or private (G) one.
CHANNEL_ID = re.compile(r"[CG][A-Z0-9]+")


class SlackAccountNotFoundError(LookupError):
    """The server account a Slack member's memory belongs to no longer exists."""


def selected_channel_ids(selection: Any) -> list[str]:
    """``selection``, the stored channel selection, as sorted unique channel ids.

    ``None`` means nothing is selected. Raises ``ValueError`` for anything but a list of
    channel ids (``C...`` or ``G...``).
    """
    if selection is None:
        return []
    if not isinstance(selection, list) or not all(
        isinstance(channel, str) and CHANNEL_ID.fullmatch(channel) for channel in selection
    ):
        raise ValueError("Slack selection must be a list of channel ids (C... or G...)")
    return sorted(set(selection))


@dataclass(frozen=True)
class SlackConnection:
    """One connected Slack workspace, as the host stores it.

    ``selection`` is the stored channel selection, read through :meth:`selected_channels`
    so a malformed row fails where it is used, not where the connection is loaded.
    ``record`` is the host's own object for the connection, handed back to the host and
    never read by the app.
    """

    team_id: str
    owner_id: UUID
    installer: str | None
    bot_user_id: str | None
    allowed_channel_ids: list[str]
    selection: Any = field(repr=False)
    record: Any = field(repr=False, compare=False)

    def selected_channels(self) -> list[str]:
        """The channels the sync reads into the workspace's memory (``selected_channel_ids``)."""
        return selected_channel_ids(self.selection)

    def channel_allowed(self, channel_id: str) -> bool:
        """Whether the command allowlist lets the app act in ``channel_id``.

        An empty allowlist means unrestricted: channel scoping is opt-in. Every entry point
        that reads or writes memory on a member's request (``@cognee``, "Remember this")
        asks this; a missing channel id fails closed once an allowlist is set.
        """
        return not self.allowed_channel_ids or channel_id in self.allowed_channel_ids


@dataclass(frozen=True)
class MemoryDatasets:
    """The datasets an account reads: the workspace's (every owner's copy of it carries the
    same name) and its own others. Ids are the host's."""

    workspace: list[Any]
    others: list[Any]


@dataclass(frozen=True)
class Answer:
    """One dataset's answer that retrieved something: its text (Markdown) and the payloads
    of the chunks it read, in the order the search ranked them."""

    text: str
    cited: list[dict[str, Any]]


@dataclass(frozen=True)
class AskScope:
    """What an answer may read: ``dataset_ids``, and within them only the messages of
    ``channels``, or all of them when ``channels`` is ``None``. Never an empty list: a scope
    that names no channel is left out, it never means every channel."""

    dataset_ids: list[Any]
    channels: list[str] | None


@dataclass(frozen=True)
class AskResult:
    """The host's answer to one question: ``answers`` (one per dataset it searched, or one
    for all of them when it combines them) and the graph elements a rating of the answer
    moves, those read within channels (the workspace's); ``None`` when none were."""

    answers: list[Answer]
    used_graph_element_ids: dict[str, list[str]] | None


@dataclass(frozen=True)
class SyncFacts:
    """What ``@cognee status`` says about the workspace's sync.

    ``degraded_reasons`` is empty after a sync that completed, and holds one sentence per
    failure kind after a degraded one. ``next_sync_at`` is ``None`` before the first sync.
    Both datetimes are timezone-aware UTC: the status compares them with the current time.
    """

    history_since: str | None
    last_synced_at: datetime | None
    new_items: int
    failed_items: int
    degraded_reasons: list[str]
    sync_enabled: bool
    next_sync_at: datetime | None


class SlackHost(Protocol):
    """The server the Slack app runs on.

    Ids of accounts are the host's; ``account`` objects come from :meth:`find_account` and
    go back to the host unread. Every method raises the host's own errors unless it says
    otherwise.
    """

    #: What :meth:`require_outbound_http` and :meth:`access_token` raise when the app may not
    #: reach Slack now (calls to Slack are off on this server, or the token cannot be used).
    #: The app catches these where a Slack call may fail quietly; anything else raises.
    refusals: tuple[type[BaseException], ...]

    # -- The connection --------------------------------------------------------------------

    async def connection(self, team_id: str) -> SlackConnection | None:
        """The workspace's active connection; ``None`` when it has none (never connected,
        uninstalled, revoked)."""
        ...

    async def access_token(self, connection: SlackConnection) -> str:
        """The bot token, refreshed first when a rotating one is about to expire. Raises one
        of :attr:`refusals` when the token cannot be used."""
        ...

    def stored_bot_token(self, connection: SlackConnection) -> str | None:
        """The bot token as stored, without a refresh; ``None`` when there is none."""
        ...

    def require_outbound_http(self) -> None:
        """Raise one of :attr:`refusals` when the server does not allow calls to Slack."""
        ...

    async def revoke_connection(self, team_id: str, *, uninstalled: bool) -> bool:
        """End the workspace's connection because Slack ended it; whether one was found.

        ``uninstalled`` is true when the app was uninstalled from the workspace, after which
        the host deletes the workspace's data on its own schedule."""
        ...

    # -- Members ---------------------------------------------------------------------------

    async def resolve_member(self, connection: SlackConnection, member: str) -> UUID | None:
        """The active account whose memory the Slack ``member`` uses; ``None`` when the member
        may use none."""
        ...

    async def unlink_member(self, team_id: str, member: str) -> bool:
        """End the member's own link to an account; ``False`` when there was none."""
        ...

    def member_link_url(self) -> str:
        """The page where a member links their Slack account to an account here."""
        ...

    async def account_email(self, user_id: UUID) -> str:
        """The account's email. Raises ``SlackAccountNotFoundError`` when the account no
        longer exists."""
        ...

    # -- Memory ----------------------------------------------------------------------------

    async def find_account(self, user_id: UUID) -> Any:
        """The account whose memory an answer reads. Raises ``SlackAccountNotFoundError``
        when it no longer exists."""
        ...

    async def readable_datasets(self, connection: SlackConnection, account: Any) -> MemoryDatasets:
        """What ``account`` may read, split into the workspace's dataset and the others."""
        ...

    async def ask(self, account: Any, *, question: str, scopes: list[AskScope]) -> AskResult:
        """Answer ``question`` as ``account`` from every scope in ``scopes``, and nothing
        else. The host decides how: a search per scope, or one answer over all of them.
        Raises ``ValueError`` for a scope whose ``channels`` is an empty list."""
        ...

    async def remember_note(
        self,
        owner_user_id: UUID,
        *,
        text: str,
        team_id: str,
        channel_id: str,
        message_ts: str,
        author_id: str | None,
    ) -> None:
        """Keep a note nobody said in Slack, as the item of the message that asked for it."""
        ...

    async def remember_message(
        self,
        owner_user_id: UUID,
        *,
        text: str,
        team_id: str,
        channel_id: str,
        message_ts: str,
        channel_name: str | None,
        author_id: str | None,
    ) -> None:
        """Keep a copy of one Slack message. Raises ``SlackAccountNotFoundError`` when the
        account no longer exists."""
        ...

    async def forget_my_remembered_message(
        self, owner_user_id: UUID, *, team_id: str, channel_id: str, message_ts: str
    ) -> bool:
        """Forget the account's own copy of one message; ``False`` when there was none."""
        ...

    async def forget_remembered_message(
        self, team_id: str, *, channel_id: str, message_ts: str
    ) -> None:
        """Forget every account's copy of a message Slack reports edited or deleted."""
        ...

    # -- Answers ---------------------------------------------------------------------------

    async def record_answer(
        self,
        connection: SlackConnection,
        member: str,
        *,
        question: str,
        answer: str,
        used_graph_element_ids: dict[str, list[str]] | None,
    ) -> str | None:
        """Keep a posted answer for the asker's rating; its id, or ``None`` when answers
        cannot be kept."""
        ...

    async def rate_answer(
        self, connection: SlackConnection, member: str, qa_id: str, score: int
    ) -> bool:
        """Store ``member``'s rating (1..5) of their answer ``qa_id`` and apply it; ``False``
        when ``member`` asked no such answer."""
        ...

    # -- The channel sync ------------------------------------------------------------------

    async def exclude_message(
        self, connection: SlackConnection, *, channel_id: str, message_ts: str, root_ts: str
    ) -> bool:
        """Leave one message of a synced channel out of the workspace's memory for good, and
        sync its thread (``root_ts``) again; ``False`` for a channel that is not synced."""
        ...

    async def mark_thread_changed(self, team_id: str, channel_id: str, root_ts: str) -> None:
        """Have the next sync read a thread again whose root looks unchanged."""
        ...

    def sync_facts(self, connection: SlackConnection) -> SyncFacts:
        """The workspace's sync as last recorded."""
        ...

    def sync_running(self, connection: SlackConnection) -> bool:
        """Whether a sync of the workspace runs now."""
        ...

    async def sync_paused(self, connection: SlackConnection) -> bool:
        """Whether the owner paused the workspace's sync."""
        ...

    async def workspace_item_count(self, connection: SlackConnection) -> int:
        """How many items the workspace's memory holds."""
        ...

    # -- Background work -------------------------------------------------------------------

    def spawn(self, work: Coroutine[Any, Any, None]) -> None:
        """Run ``work`` detached from the request, awaited when the server shuts down."""
        ...


def protocol_members() -> list[str]:
    """The names a :class:`SlackHost` implements: its methods and its attributes."""
    names = set(getattr(SlackHost, "__annotations__", {}))
    names.update(name for name in vars(SlackHost) if not name.startswith("_"))
    return sorted(names)
