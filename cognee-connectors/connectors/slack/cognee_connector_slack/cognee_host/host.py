"""The Slack app on a cognee server: cognee's implementation of
:class:`~cognee_connector_slack.app.host.SlackHost`.

The connection is cognee's ``integration_credentials`` row, a member is linked through the
``slack_member`` provider, memory is cognee's search, ``remember`` and ``forget``, an answer
kept for rating is session Q&A, and the channel sync is :mod:`.sync`. :data:`HOST` is the
one instance; the routers hand it to the app's dispatchers (:func:`handle_slack_event`,
:func:`handle_slack_interactive`).
"""

import asyncio
from collections.abc import Coroutine
from typing import Any
from uuid import UUID

from cognee.api.v1.search.search import search as cognee_search
from cognee.infrastructure.background_tasks import register_background_task
from cognee.infrastructure.databases.exceptions import EntityNotFoundError
from cognee.modules.data.methods import get_authorized_existing_datasets
from cognee.modules.integrations.credentials import (
    REVOKED_BY_OWNER,
    CredentialInactiveError,
    decrypt_token_payload,
    get_credential_by_account,
    revoke_credential_by_account,
)
from cognee.modules.integrations.ingestion import sync_is_running
from cognee.modules.integrations.models.IntegrationCredential import IntegrationCredential
from cognee.modules.integrations.outbound import (
    OutboundHttpDisabledError,
    require_outbound_http,
)
from cognee.modules.search.types import SearchType
from cognee.modules.users.methods import get_user

from cognee_connector_slack.app import events, interactive
from cognee_connector_slack.app.host import (
    AskResult,
    AskScope,
    MemoryDatasets,
    SlackAccountNotFoundError,
    SlackConnection,
    SlackHost,
    SyncFacts,
)
from cognee_connector_slack.cognee_host.adapter import SlackReconnectError, access_token_for
from cognee_connector_slack.cognee_host.handle_cognee_ask import (
    answers_from,
    rate_answer,
    record_answer,
    used_graph_elements,
)
from cognee_connector_slack.cognee_host.handle_slack_link import (
    MEMBER_LINK_PROVIDER,
    member_link_account_id,
    member_link_url,
)
from cognee_connector_slack.cognee_host.options import history_since
from cognee_connector_slack.cognee_host.persistence import (
    PROVIDER,
    get_by_team,
    is_active,
    resolve_owner_user_id,
    revoke_by_team,
)
from cognee_connector_slack.cognee_host.remember_message import (
    forget_my_remembered_message,
    forget_remembered_message,
    remember_message,
    remember_note,
)
from cognee_connector_slack.cognee_host.sync import (
    LAST_SYNC_COUNTS_KEY,
    SELECTION_KEY,
    SYNC_STATUS_DEGRADED,
    dataset_name_for_credential,
    degraded_reasons,
    exclude_message,
    is_paused,
    mark_thread_changed,
    next_sync_at,
    record_uninstall,
    workspace_item_count,
)
from cognee_connector_slack.settings import slack_settings

__all__ = [
    "HOST",
    "CogneeSlackHost",
    "dataset_name_for_credential",
    "handle_slack_event",
    "handle_slack_interactive",
    "slack_connection",
]


def slack_connection(
    credential: IntegrationCredential, team_id: str | None = None
) -> SlackConnection:
    """``credential`` as the app's connection. ``team_id`` is the workspace it was found by,
    when it was looked up by one; otherwise its account id."""
    metadata = credential.provider_metadata or {}
    return SlackConnection(
        team_id=team_id if team_id is not None else str(credential.provider_account_id),
        owner_id=credential.user_id,
        installer=metadata.get("installed_by_slack_user_id"),
        bot_user_id=metadata.get("bot_user_id"),
        allowed_channel_ids=metadata.get("allowed_channel_ids") or [],
        selection=metadata.get(SELECTION_KEY),
        record=credential,
    )


class CogneeSlackHost:
    """:class:`~cognee_connector_slack.app.host.SlackHost` on cognee."""

    refusals = (OutboundHttpDisabledError, CredentialInactiveError, SlackReconnectError)

    async def connection(self, team_id: str) -> SlackConnection | None:
        credential = await get_by_team(team_id)
        if credential is None or not is_active(credential):
            return None
        return slack_connection(credential, team_id)

    async def access_token(self, connection: SlackConnection) -> str:
        return await access_token_for(connection.record)

    def stored_bot_token(self, connection: SlackConnection) -> str | None:
        return decrypt_token_payload(connection.record).get("access_token")

    def require_outbound_http(self) -> None:
        require_outbound_http(PROVIDER)

    async def revoke_connection(self, team_id: str, *, uninstalled: bool) -> bool:
        found = await revoke_by_team(team_id)
        if found and uninstalled:
            # Slack's Developer Policy: the data is deleted 14 days later unless the
            # workspace is connected again by then.
            await record_uninstall(team_id)
        return found

    async def resolve_member(self, connection: SlackConnection, member: str) -> UUID | None:
        return await resolve_owner_user_id(connection.record, connection.team_id, member)

    async def unlink_member(self, team_id: str, member: str) -> bool:
        account = member_link_account_id(team_id, member)
        if not is_active(await get_credential_by_account(MEMBER_LINK_PROVIDER, account)):
            return False
        await revoke_credential_by_account(
            MEMBER_LINK_PROVIDER, account, revoked_by=REVOKED_BY_OWNER
        )
        return True

    def member_link_url(self) -> str:
        return member_link_url()

    async def account_email(self, user_id: UUID) -> str:
        return (await self.find_account(user_id)).email

    async def find_account(self, user_id: UUID) -> Any:
        try:
            return await get_user(user_id)
        except EntityNotFoundError as error:
            raise SlackAccountNotFoundError(str(user_id)) from error

    async def readable_datasets(self, connection: SlackConnection, account: Any) -> MemoryDatasets:
        workspace_name = dataset_name_for_credential(connection.record)
        readable = await get_authorized_existing_datasets(None, "read", account)
        return MemoryDatasets(
            workspace=[dataset.id for dataset in readable if dataset.name == workspace_name],
            others=[dataset.id for dataset in readable if dataset.name != workspace_name],
        )

    async def ask(self, account: Any, *, question: str, scopes: list[AskScope]) -> AskResult:
        if any(scope.channels is not None and not scope.channels for scope in scopes):
            raise ValueError("A Slack channel scope names at least one channel")
        # One search per scope, at once: each answers for its own datasets.
        results = await asyncio.gather(
            *(self._search(account, question, scope) for scope in scopes)
        )
        # A rating weights the workspace dataset alone: the graph elements read within
        # channels, not those of the member's other datasets.
        scoped = [found for scope, found in zip(scopes, results) if scope.channels is not None]
        return AskResult(
            answers=[answer for found in results for answer in answers_from(found)],
            used_graph_element_ids=used_graph_elements(scoped[0]) if scoped else None,
        )

    async def _search(self, account: Any, question: str, scope: AskScope) -> list[Any]:
        channels = scope.channels
        node_name = None if channels is None else [f"slack:channel:{c}" for c in channels]
        return await cognee_search(
            query_text=question,
            # A channel scope is a node set filter, and an entity is one node for every
            # channel that names it: the hybrid entity lane would print a relation extracted
            # from a channel outside the scope. Chunks belong to one channel each. Unscoped,
            # hybrid's vector half still finds a chunk where graph traversal alone comes back
            # empty on a thin graph.
            query_type=SearchType.RAG_COMPLETION if node_name else SearchType.HYBRID_COMPLETION,
            user=account,
            dataset_ids=scope.dataset_ids,
            node_name=node_name,
            # G10: each result carries the chunks it read (``objects_result``), whose
            # payloads name their documents by title and link (SDK-1500); the answer shows
            # them as its sources.
            include_references=True,
            verbose=True,
        )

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
        await remember_note(
            owner_user_id,
            text=text,
            team_id=team_id,
            channel_id=channel_id,
            message_ts=message_ts,
            author_id=author_id,
        )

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
        try:
            await remember_message(
                owner_user_id,
                text=text,
                team_id=team_id,
                channel_id=channel_id,
                message_ts=message_ts,
                channel_name=channel_name,
                author_id=author_id,
            )
        except EntityNotFoundError as error:
            raise SlackAccountNotFoundError(str(owner_user_id)) from error

    async def forget_my_remembered_message(
        self, owner_user_id: UUID, *, team_id: str, channel_id: str, message_ts: str
    ) -> bool:
        return await forget_my_remembered_message(
            owner_user_id, team_id=team_id, channel_id=channel_id, message_ts=message_ts
        )

    async def forget_remembered_message(
        self, team_id: str, *, channel_id: str, message_ts: str
    ) -> None:
        await forget_remembered_message(team_id, channel_id=channel_id, message_ts=message_ts)

    async def record_answer(
        self,
        connection: SlackConnection,
        member: str,
        *,
        question: str,
        answer: str,
        used_graph_element_ids: dict[str, list[str]] | None,
    ) -> str | None:
        return await record_answer(
            connection.record,
            member,
            question=question,
            answer=answer,
            used_graph_element_ids=used_graph_element_ids,
        )

    async def rate_answer(
        self, connection: SlackConnection, member: str, qa_id: str, score: int
    ) -> bool:
        return await rate_answer(connection.record, member, qa_id, score)

    async def exclude_message(
        self, connection: SlackConnection, *, channel_id: str, message_ts: str, root_ts: str
    ) -> bool:
        return await exclude_message(
            connection.record, channel_id=channel_id, message_ts=message_ts, root_ts=root_ts
        )

    async def mark_thread_changed(self, team_id: str, channel_id: str, root_ts: str) -> None:
        await mark_thread_changed(team_id, channel_id, root_ts)

    def sync_facts(self, connection: SlackConnection) -> SyncFacts:
        credential = connection.record
        metadata = credential.provider_metadata or {}
        counts = metadata.get(LAST_SYNC_COUNTS_KEY) or {}
        degraded = credential.sync_status == SYNC_STATUS_DEGRADED
        return SyncFacts(
            history_since=history_since(credential.provider_metadata),
            last_synced_at=credential.last_synced_at,
            new_items=counts.get("emitted", 0),
            failed_items=counts.get("failed", 0),
            degraded_reasons=degraded_reasons(counts) if degraded else [],
            sync_enabled=slack_settings.history_sync_enabled,
            next_sync_at=next_sync_at(credential),
        )

    def sync_running(self, connection: SlackConnection) -> bool:
        return sync_is_running(PROVIDER, str(connection.record.provider_account_id))

    async def sync_paused(self, connection: SlackConnection) -> bool:
        return await is_paused(connection.record)

    async def workspace_item_count(self, connection: SlackConnection) -> int:
        return await workspace_item_count(connection.record)

    def spawn(self, work: Coroutine[Any, Any, None]) -> None:
        # Anchored until it finishes, and waited for when the server shuts down.
        register_background_task(asyncio.create_task(work))


# Annotated so a type checker holds the class to the protocol.
HOST: SlackHost = CogneeSlackHost()


async def handle_slack_event(raw_body: bytes, *, retry_reason: str | None = None) -> dict[str, Any]:
    """The app's Events API dispatch (``events.handle_slack_event``) on this server."""
    return await events.handle_slack_event(HOST, raw_body, retry_reason=retry_reason)


async def handle_slack_interactive(raw_body: bytes) -> dict[str, Any]:
    """The app's interactive dispatch (``interactive.handle_slack_interactive``) here."""
    return await interactive.handle_slack_interactive(HOST, raw_body)
