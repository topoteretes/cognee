"""The ``@cognee`` dispatcher runs on any :class:`SlackHost`: driven through a host made of
plain Python, with no cognee behind it, ``help``, ``status``, ``remember <text>``,
``forget`` in a thread and a question send Slack exactly what the cognee server sent before
the app was split from it.

``slack_app_replies.json`` holds those requests, recorded from the dispatcher as it was
before the split (``cognee_host.handle_cognee_mention``, base a227b3684) for the same
workspace, events and search result, with cognee's seams patched the way this suite
patches them. Slack's Web API is the one fake: the session the app opens records each call.
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from cognee_connector_slack.app import mention, web_api
from cognee_connector_slack.app.host import (
    Answer,
    MemoryDatasets,
    SearchResult,
    SlackConnection,
    SyncFacts,
)

TEAM = "T0TEAM"
OWNER_ID = "11111111-1111-1111-1111-111111111111"
MEMBER = "U0MEMBER"
LAST = datetime(2026, 11, 2, 9, 30, tzinfo=timezone.utc)
RECORDED = json.loads((Path(__file__).parent / "slack_app_replies.json").read_text())


class FakeHost:
    """A SlackHost with one connected workspace and everything it is asked kept in memory."""

    def __init__(self):
        self.calls: list[tuple[str, tuple, dict]] = []

    def _note(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))

    async def connection(self, team_id):
        return SlackConnection(
            team_id=team_id,
            owner_id=OWNER_ID,
            installer="U0INSTALLER",
            bot_user_id="U0BOT",
            allowed_channel_ids=[],
            selection=["C1", "C3"],
            record=None,
        )

    async def access_token(self, connection):
        return "xoxb"

    def stored_bot_token(self, connection):
        return "xoxb"

    def require_outbound_http(self):
        pass

    async def revoke_connection(self, team_id):
        return True

    async def resolve_member(self, connection, member):
        return OWNER_ID

    async def unlink_member(self, team_id, member):
        return True

    def member_link_url(self):
        return "https://server.example/link/start"

    async def account_email(self, user_id):
        return "ana@acme.example"

    async def find_account(self, user_id):
        return SimpleNamespace(id=user_id)

    async def readable_datasets(self, connection, account):
        return MemoryDatasets(workspace=["workspace"], others=[])

    async def search(self, account, *, question, dataset_ids, channels):
        self._note("search", question=question, dataset_ids=dataset_ids, channels=channels)
        cited = {
            "document_id": "d1",
            "document_title": "Q3 report",
            "document_url": "https://example.com/q3",
        }
        return SearchResult(
            answers=[Answer(text="We chose **Neon** for branching.", cited=[cited])], record=None
        )

    def used_graph_elements(self, result):
        return None

    async def remember_note(self, owner_user_id, **kwargs):
        self._note("remember_note", owner_user_id, **kwargs)

    async def remember_message(self, owner_user_id, **kwargs):
        self._note("remember_message", owner_user_id, **kwargs)

    async def forget_my_remembered_message(self, owner_user_id, **kwargs):
        self._note("forget_my_remembered_message", owner_user_id, **kwargs)
        return True

    async def forget_remembered_message(self, team_id, **kwargs):
        self._note("forget_remembered_message", team_id, **kwargs)

    async def record_answer(self, connection, member, **kwargs):
        self._note("record_answer", member, **kwargs)
        return "qa-1"

    async def rate_answer(self, connection, member, qa_id, score):
        return True

    async def exclude_message(self, connection, **kwargs):
        self._note("exclude_message", **kwargs)
        return True

    async def mark_thread_changed(self, team_id, channel_id, root_ts):
        pass

    async def record_uninstall(self, team_id):
        pass

    def sync_facts(self, connection):
        return SyncFacts(
            history_since=None,
            last_synced_at=LAST,
            new_items=12,
            failed_items=0,
            degraded_reasons=[],
            sync_enabled=True,
            next_sync_at=LAST + timedelta(hours=6),
        )

    def sync_running(self, connection):
        return False

    async def sync_paused(self, connection):
        return False

    async def workspace_item_count(self, connection):
        return 40

    def spawn(self, work):
        raise AssertionError("the dispatcher itself starts no background work")


class _SlackReads:
    """``conversations.info``, ``users.info`` and ``users.conversations``: C1 is an
    ordinary channel, the member is no guest, C1 and C3 are public."""

    def call(self, method, **params):
        if method == "conversations.info":
            return {"ok": True, "channel": {"id": params["channel"], "is_member": True}}
        if method == "users.info":
            return {"ok": True, "user": {"id": params["user"]}}
        if method == "users.conversations":
            return {"ok": True, "channels": [{"id": "C1"}, {"id": "C3"}]}
        raise AssertionError(f"unexpected Slack read {method}")


class _SlackWebApi:
    """The session the app opens for a Slack post: records each call, answers ok."""

    status = 200

    def __init__(self):
        self.calls = []

    def __call__(self, host, **kwargs):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def post(self, url, json=None, headers=None, allow_redirects=True):
        self.calls.append(
            {"url": url, "body": json, "headers": headers, "allow_redirects": allow_redirects}
        )
        return self

    async def json(self, *, content_type="application/json"):
        return {"ok": True}


def _mention(text, **extra):
    event = {"type": "app_mention", "user": MEMBER, "channel": "C1", "ts": "1.1"}
    return event | {"text": f"<@U0BOT> {text}".strip(), **extra}


EVENTS = {
    "help": _mention("help"),
    "status": _mention("status"),
    "remember": _mention("remember we chose Neon for v2"),
    "forget": _mention(
        "forget", channel="C9", thread_ts="1700000000.000100", ts="1700000099.000100"
    ),
    "question": _mention("why did we choose Neon?"),
}


@pytest.fixture
def slack(monkeypatch):
    api = _SlackWebApi()
    monkeypatch.setattr(web_api, "client_session", api)
    monkeypatch.setattr(web_api.slack_source_module, "build_slack_service", lambda t: _SlackReads())
    return api


@pytest.mark.asyncio
@pytest.mark.parametrize("command", list(EVENTS))
async def test_a_command_sends_slack_what_the_cognee_server_sent_before_the_split(slack, command):
    await mention.handle_cognee_mention(FakeHost(), TEAM, EVENTS[command])

    assert json.loads(json.dumps(slack.calls)) == RECORDED[command]


@pytest.mark.asyncio
async def test_each_command_reaches_the_host_with_what_it_asked_for(slack):
    """What the server is asked to keep, forget and search: the same values the cognee
    server's functions were called with."""
    host = FakeHost()
    for command in ("remember", "forget", "question"):
        await mention.handle_cognee_mention(host, TEAM, EVENTS[command])

    assert host.calls == [
        (
            "remember_note",
            (OWNER_ID,),
            {
                "text": "we chose Neon for v2",
                "team_id": TEAM,
                "channel_id": "C1",
                "message_ts": "1.1",
                "author_id": MEMBER,
            },
        ),
        (
            "forget_my_remembered_message",
            (OWNER_ID,),
            {"team_id": TEAM, "channel_id": "C9", "message_ts": "1700000000.000100"},
        ),
        (
            "search",
            (),
            {
                "question": "why did we choose Neon?",
                "dataset_ids": ["workspace"],
                "channels": ["C1", "C3"],
            },
        ),
        (
            "record_answer",
            (MEMBER,),
            {
                "question": "why did we choose Neon?",
                "answer": "We chose Neon for branching.",
                "used_graph_element_ids": None,
            },
        ),
    ]


class _OutboundRefused(RuntimeError):
    pass


class _NoOutboundHost(FakeHost):
    def require_outbound_http(self):
        raise _OutboundRefused("outbound HTTP is off on this server")


@pytest.mark.asyncio
async def test_no_slack_read_is_made_while_the_host_refuses_outbound_http(monkeypatch):
    """The host decides whether the app may reach Slack, for reads as for posts: a refusal
    raises before a client is built or a token is asked for."""
    from cognee_connector_slack.app.membership import app_follows_channel

    def build(token):
        raise AssertionError("a Slack client was built")

    monkeypatch.setattr(web_api.slack_source_module, "build_slack_service", build)
    host = _NoOutboundHost()

    with pytest.raises(_OutboundRefused):
        await app_follows_channel(host, await host.connection(TEAM), "C1")


class _TwoDatasetsHost(FakeHost):
    """A member who reads the workspace's dataset and one of their own; each search reports
    the graph elements of the datasets it searched."""

    async def readable_datasets(self, connection, account):
        return MemoryDatasets(workspace=["workspace"], others=["own"])

    async def search(self, account, *, question, dataset_ids, channels):
        result = await super().search(
            account, question=question, dataset_ids=dataset_ids, channels=channels
        )
        return SearchResult(answers=result.answers, record=dataset_ids)

    def used_graph_elements(self, result):
        return {"node_ids": result.record, "edge_ids": []}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "member_channels, recorded",
    [({"C1"}, {"node_ids": ["workspace"], "edge_ids": []}), (set(), None)],
    ids=["workspace searched", "workspace left out"],
)
async def test_a_rating_moves_only_the_workspace_searchs_graph_elements(
    slack, monkeypatch, member_channels, recorded
):
    """A direct message searches the workspace's dataset and the member's own; the rating is
    applied to the workspace's dataset, so only that search's elements are kept with the
    answer, and none when the workspace was not searched."""
    from unittest.mock import AsyncMock

    monkeypatch.setattr(mention, "member_channels", AsyncMock(return_value=member_channels))
    host = _TwoDatasetsHost()
    direct = {"type": "message", "channel_type": "im", "user": MEMBER, "channel": "D1"}

    await mention.handle_cognee_mention(host, TEAM, direct | {"text": "why Neon?", "ts": "2.2"})

    ((_, _, kwargs),) = [call for call in host.calls if call[0] == "record_answer"]
    assert kwargs["used_graph_element_ids"] == recorded
