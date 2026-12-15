"""Slack on the generic integration surface: picker, selection, manual sync, token refresh.

Copied from cognee.tests.unit.modules.integrations.test_slack_integration_routes (cognee dev, 2026-12-01).

The real ``SlackIntegration`` is registered under ``slack`` and the real
``/api/v1/integrations`` router serves it; only the credential store, Slack's channel
listing and the sync itself are stand-ins.
"""

import asyncio
import base64
import importlib
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs
from uuid import uuid4

import aiohttp
import httpx
import pytest
from cognee.api.v1.integrations.routers.get_integrations_router import get_integrations_router
from cognee.modules.integrations import ingestion
from cognee.modules.integrations.registry import supported_integrations, use_integration
from cognee.modules.users.methods import get_authenticated_user
from fake_slack import FakeSlack, rate_limited
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee_connector_slack import source as slack_source_module
from cognee_connector_slack.cognee_host import adapter
from cognee_connector_slack.cognee_host import options as options_module
from cognee_connector_slack.cognee_host.adapter import SlackIntegration, access_token_for


@pytest.fixture(autouse=True)
def no_pause(monkeypatch):
    """No connection is paused unless a test says so (the pause lives in the database)."""
    monkeypatch.setattr(
        "cognee.modules.integrations.ingestion.sync_is_paused", AsyncMock(return_value=False)
    )


USER_ID = uuid4()
TEAM = "T0TEAM"
_router_module = importlib.import_module(
    "cognee.api.v1.integrations.routers.get_integrations_router"
)
INSTALLER = "U0INSTALLER"
CHANNELS = [
    {"id": "C1", "name": "general", "is_private": False, "is_member": True},
    {"id": "C2", "name": "random", "is_private": False, "is_member": False},
    {"id": "G3", "name": "leads", "is_private": True, "is_member": True},
    {"id": "G4", "name": "hr-cases", "is_private": True, "is_member": True},
]


def directory() -> FakeSlack:
    """The members of the private channels: the installer is in G3 only."""
    fake = FakeSlack()
    fake.members = {"G3": ["U0SOMEONE", INSTALLER], "G4": ["U0SOMEONE"]}
    return fake


def make_credential(selection=None, **overrides):
    metadata = {"installed_by_slack_user_id": INSTALLER}
    metadata.update(overrides.pop("metadata", {}))
    if selection is not None:
        metadata["selected_channels"] = selection
    return SimpleNamespace(
        id=uuid4(),
        provider="slack",
        provider_account_id=TEAM,
        user_id=USER_ID,
        workspace_id=None,
        provider_metadata=metadata,
        token_expires_at=overrides.pop("token_expires_at", None),
        **overrides,
    )


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(get_integrations_router(), prefix="/api/v1/integrations")
    app.dependency_overrides[get_authenticated_user] = lambda: SimpleNamespace(id=USER_ID)
    before = dict(supported_integrations)
    supported_integrations.clear()
    use_integration(SlackIntegration())
    yield TestClient(app)
    supported_integrations.clear()
    supported_integrations.update(before)


def connected(credential):
    return patch.object(
        _router_module, "get_active_credential_for_user", AsyncMock(return_value=credential)
    )


def picker(client, credential, fake=None):
    listing = AsyncMock(return_value=CHANNELS)
    with (
        connected(credential),
        patch.object(adapter, "access_token_for", AsyncMock(return_value="xoxb-token")),
        patch.object(adapter, "list_channels", listing),
        patch.object(adapter, "_picker_client", lambda token: fake or directory()),
    ):
        response = client.get("/api/v1/integrations/slack/resources")
    return response, listing


def test_the_picker_lists_every_public_channel_and_marks_the_ones_the_app_is_not_in(client):
    """A public channel nobody invited the app to can be picked: saving it joins it."""
    response, listing = picker(client, make_credential(["G3"]))

    assert response.status_code == 200
    body = response.json()
    assert [(r["id"], r["name"], r["selected"]) for r in body["resources"]] == [
        ("C1", "#general", False),
        ("C2", "#random", False),
        ("G3", "#leads", True),
    ]
    assert [r["attributes"]["is_member"] for r in body["resources"]] == [True, False, True]
    assert body["resources"][2]["attributes"] == {
        "is_member": True,
        "is_private": True,
        "is_archived": False,
        "is_shared": False,
    }
    assert body["selected"] == ["G3"]
    listing.assert_awaited_once_with("xoxb-token", types="public_channel,private_channel")


def test_a_private_channel_the_installer_is_not_in_is_never_named(client):
    """The app may be in private channels the person who connected it cannot see."""
    response, _ = picker(client, make_credential([]))
    assert "G4" not in [r["id"] for r in response.json()["resources"]]
    assert "hr-cases" not in response.text

    no_installer = make_credential([], metadata={"installed_by_slack_user_id": None})
    response, _ = picker(client, no_installer)
    assert [r["id"] for r in response.json()["resources"]] == ["C1", "C2"]


def test_a_selected_archived_channel_stays_in_the_picker_marked(client):
    """Slack's channel list leaves archived channels out; a client saving back the listed
    channels would drop a selected one and retire the data the sync keeps for it."""
    fake = directory()
    fake.add_channel("C5", "old-project", is_member=False)  # membership after archiving: unknown
    fake.channels["C5"]["is_archived"] = True
    response, _ = picker(client, make_credential(["G3", "C5", "C9"]), fake)  # C9 was deleted

    resources = response.json()["resources"]
    assert [(r["id"], r["name"], r["selected"]) for r in resources] == [
        ("C1", "#general", False),
        ("C2", "#random", False),
        ("G3", "#leads", True),
        ("C5", "#old-project", True),
    ]
    assert resources[3]["attributes"] == {
        "is_member": False,
        "is_private": False,
        "is_archived": True,
        "is_shared": False,
    }
    infos = [params["channel"] for method, params in fake.calls if method == "conversations.info"]
    assert infos == ["C5", "C9"], "only the selected channels the list left out are asked"


def test_a_selected_archived_private_channel_the_installer_is_not_in_is_never_named(client):
    fake = directory()
    fake.add_channel("G6", "old-secret", is_private=True)
    fake.channels["G6"]["is_archived"] = True
    fake.members["G6"] = ["U0SOMEONE"]
    response, _ = picker(client, make_credential(["G6"]), fake)

    assert "G6" not in [r["id"] for r in response.json()["resources"]]
    assert "old-secret" not in response.text


def test_a_selected_private_channel_whose_members_cannot_be_read_stays_in_the_picker(client):
    """A rate limit on the member list must not drop a selected channel from the list: a
    client saving back the listed channels would deselect it, and the sync that saving
    starts retires its data. The owner picked it, so its name is no news to them."""
    fake = directory()
    fake.fail("conversations.members", rate_limited("conversations.members"))
    response, _ = picker(client, make_credential(["G3"]), fake)

    assert [(r["id"], r["selected"]) for r in response.json()["resources"]] == [
        ("C1", False),
        ("C2", False),
        ("G3", True),
    ]


def test_a_rate_limited_channel_list_answers_429_with_slacks_retry_after(client):
    """The picker does not wait out Slack's limit inside the request; it says when to retry."""
    from cognee.modules.integrations.ingestion import RateLimitedError

    limited = RateLimitedError("Slack conversations.list is rate limited")
    limited.retry_after = 30
    with (
        connected(make_credential([])),
        patch.object(adapter, "access_token_for", AsyncMock(return_value="xoxb-token")),
        patch.object(adapter, "list_channels", AsyncMock(side_effect=limited)),
    ):
        response = client.get("/api/v1/integrations/slack/resources")

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "30"


def test_the_picker_marks_a_channel_shared_with_another_organization(client):
    listing = AsyncMock(
        return_value=[
            {"id": "C1", "name": "general", "is_private": False, "is_member": True},
            {
                "id": "C7",
                "name": "acme-partners",
                "is_private": False,
                "is_member": True,
                "is_shared": True,
            },
        ]
    )
    with (
        connected(make_credential([])),
        patch.object(adapter, "access_token_for", AsyncMock(return_value="xoxb-token")),
        patch.object(adapter, "list_channels", listing),
        patch.object(adapter, "_picker_client", lambda token: directory()),
    ):
        resources = client.get("/api/v1/integrations/slack/resources").json()["resources"]

    shared = {r["id"]: r["attributes"].get("is_shared") for r in resources}
    assert shared == {"C1": False, "C7": True}


def test_the_picker_ignores_the_command_allowlist(client):
    """The allowlist decides where Cognee's commands work; which channels are synced is
    the picker's alone."""
    response, _ = picker(client, make_credential([], metadata={"allowed_channel_ids": ["G3"]}))
    assert [r["id"] for r in response.json()["resources"]] == ["C1", "C2", "G3"]


def test_a_private_channel_whose_members_cannot_be_read_is_hidden_without_waiting(
    client, monkeypatch, caplog
):
    """A rate limit is not waited out inside the picker's HTTP request, and one unreadable
    channel does not fail the list. Goes through the real client, one request per channel."""
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        channel = parse_qs(request.content.decode())["channel"][0]
        requests.append(channel)
        if channel == "G4":
            return httpx.Response(429, headers={"Retry-After": "1"})
        if channel == "G5":
            return httpx.Response(200, json={"ok": False, "error": "channel_not_found"})
        return httpx.Response(200, json={"ok": True, "members": [INSTALLER]})

    real_client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler))
    )
    listing = AsyncMock(
        return_value=[
            *CHANNELS,
            {"id": "G5", "name": "gone-soon", "is_private": True, "is_member": True},
        ]
    )
    with (
        connected(make_credential([])),
        patch.object(adapter, "access_token_for", AsyncMock(return_value="xoxb-token")),
        patch.object(adapter, "list_channels", listing),
    ):
        response = client.get("/api/v1/integrations/slack/resources")

    assert response.status_code == 200
    assert [r["id"] for r in response.json()["resources"]] == ["C1", "C2", "G3"]
    assert sorted(requests) == ["G3", "G4", "G5"], "no retry, so no Retry-After sleep"
    assert "hid 2 private channel(s)" in caplog.text
    for secret in ("G4", "G5", "hr-cases", "gone-soon"):
        assert secret not in caplog.text


def test_the_sdk_app_manifest_asks_for_exactly_the_bot_scopes():
    from pathlib import Path

    import yaml

    from cognee_connector_slack.cognee_host import oauth

    manifest = Path(__file__).parents[2] / "manifest.yml"
    scopes = yaml.safe_load(manifest.read_text())["oauth_config"]["scopes"]["bot"]
    assert sorted(scopes) == sorted(oauth._BOT_SCOPES.split(","))
    assert "channels:join" in scopes


def test_an_app_with_message_shortcuts_asks_for_the_commands_scope():
    """Slack shows a shortcut only to an app granted ``commands`` ("your app must have the
    commands permission scope", docs.slack.dev shortcuts); without it "Remember this" and
    "Forget this" never appear (G54)."""
    from cognee_connector_slack.cognee_host import oauth

    assert "commands" in oauth._BOT_SCOPES.split(",")


def test_the_sdk_app_manifest_subscribes_to_every_event_the_app_acts_on():
    """An app built from it must receive @cognee, direct messages, and the edits and
    deletions that forget a remembered copy (G45); there are no slash commands."""
    from pathlib import Path

    import yaml

    package = Path(__file__).parents[2]
    manifest = yaml.safe_load((package / "manifest.yml").read_text())
    assert sorted(manifest["settings"]["event_subscriptions"]["bot_events"]) == [
        "app_home_opened",
        "app_mention",
        "app_uninstalled",
        "message.channels",
        "message.groups",
        "message.im",
        "tokens_revoked",
    ]
    assert "slash_commands" not in manifest["features"]
    assert sorted(shortcut["callback_id"] for shortcut in manifest["features"]["shortcuts"]) == [
        "forget_this",
        "remember_this",
    ]
    assert [path.name for path in package.glob("*.yml")] == ["manifest.yml"], "one manifest"


def test_a_selection_is_stored_and_null_is_refused(client):
    stored = SimpleNamespace(provider_metadata={"selected_channels": ["C1"]})
    written = []

    async def change(provider, account_id, compute):
        # The route computes the patch from what is stored, under the connection's lock.
        written.append((provider, account_id, compute(stored.provider_metadata)))
        return stored

    with (
        connected(make_credential([])),
        patch.object(_router_module, "change_provider_metadata", change),
        patch.object(adapter, "access_token_for", AsyncMock(return_value="xoxb-token")),
        patch.object(adapter, "_picker_client", lambda token: workspace()),
    ):
        refused = client.put("/api/v1/integrations/slack/resources", json={"resourceIds": None})
        saved = client.put(
            "/api/v1/integrations/slack/resources", json={"resourceIds": ["C1", "C1"]}
        )

    assert refused.status_code == 422
    assert saved.status_code == 200
    assert written == [("slack", TEAM, {"selected_channels": ["C1"]})]


def workspace() -> FakeSlack:
    """The channels a save can add: the app is in C1 only."""
    fake = FakeSlack()
    fake.add_channel("C1", "general")
    fake.add_channel("C2", "random", is_member=False)
    fake.add_channel("C3", "design", is_member=False)
    return fake


def save(client, credential, resource_ids, fake, notices=None):
    """PUT a selection through the real router and adapter; Slack and the notice are fakes,
    and the sync a changed selection starts does nothing."""
    written = []

    async def change(provider, account_id, compute):
        written.append(compute(credential.provider_metadata))
        return credential

    notices = notices or AsyncMock()
    with (
        connected(credential),
        patch.object(_router_module, "change_provider_metadata", change),
        patch.object(adapter, "access_token_for", AsyncMock(return_value="xoxb-token")),
        patch.object(adapter, "_picker_client", lambda token: fake),
        patch.object(SlackIntegration, "sync_now", AsyncMock()),
        patch("cognee_connector_slack.app.web_api.post_message", notices),
    ):
        response = client.put(
            "/api/v1/integrations/slack/resources", json={"resourceIds": resource_ids}
        )
    return response, written, notices


def joined(fake) -> list[str]:
    return [params["channel"] for method, params in fake.calls if method == "conversations.join"]


def test_saving_a_public_channel_the_app_is_not_in_joins_it_posts_one_notice_and_stores_it(
    client,
):
    fake = workspace()
    response, written, notices = save(client, make_credential(["C1"]), ["C1", "C2"], fake)

    assert response.status_code == 200
    assert written == [{"selected_channels": ["C1", "C2"]}]
    assert joined(fake) == ["C2"]
    assert fake.channels["C2"]["is_member"] is True
    notices.assert_awaited_once()
    (_, _, channel, payload), _ = notices.call_args
    assert channel == "C2"
    assert f"<@{INSTALLER}>" in payload["text"]


def _archived(fake):
    fake.channels["C2"]["is_archived"] = True


def _slack_connect(fake):
    fake.channels["C2"]["is_ext_shared"] = True


def _private(fake):
    fake.channels["C2"]["is_private"] = True


def _deleted(fake):
    del fake.channels["C2"]


def _join_refused(code):
    from cognee_connector_slack.source import SlackAPIError

    return lambda fake: fake.fail("conversations.join", SlackAPIError("conversations.join", code))


@pytest.mark.parametrize(
    "make_unjoinable, said",
    [
        (_archived, "archived"),
        (_slack_connect, "Slack Connect"),
        (_private, "private"),
        (_deleted, "not found"),
        (_join_refused("app_cannot_join_channel"), "does not let Cognee join"),
        (_join_refused("method_not_supported_for_channel_type"), "private"),
        (_join_refused("is_archived"), "archived"),
        (_join_refused("too_many_members"), "as many members as Slack allows"),
        (_join_refused("channel_is_limited_access"), "Salesforce record"),
        (_join_refused("no_permission"), "Slack refused the app (no_permission)"),
        (_join_refused("access_denied"), "Slack refused the app (access_denied)"),
    ],
)
def test_a_channel_the_app_cannot_join_refuses_the_save_names_it_and_stores_nothing(
    client, make_unjoinable, said
):
    """Nothing is skipped: the owner learns which channel and why, and nothing is stored."""
    fake = workspace()
    make_unjoinable(fake)
    response, written, notices = save(client, make_credential(["C1"]), ["C1", "C2"], fake)

    assert response.status_code == 422
    assert "C2" in response.json()["detail"] and said in response.json()["detail"]
    assert written == []
    notices.assert_not_awaited()


def test_an_install_without_channels_join_is_told_to_reconnect(client):
    from cognee_connector_slack.source import SlackMissingScopeError

    fake = workspace()
    fake.fail("conversations.join", SlackMissingScopeError("conversations.join", "channels:join"))
    response, written, notices = save(client, make_credential([]), ["C2", "C3"], fake)

    assert response.status_code == 422
    assert response.json()["detail"].startswith("Reconnect Slack to grant Cognee permission")
    assert "#random (C2), #design (C3)" in response.json()["detail"], "every channel to join"
    assert written == []
    notices.assert_not_awaited()


def test_every_channel_that_cannot_be_joined_is_named_before_any_join(client):
    """A refused save joins nothing, not even the channels it could have joined."""
    fake = workspace()
    _archived(fake)
    fake.channels["C3"]["is_ext_shared"] = True
    fake.add_channel("C5", "ops", is_member=False)
    response, written, _ = save(client, make_credential([]), ["C2", "C3", "C5"], fake)

    assert response.status_code == 422
    assert "#random (C2)" in response.json()["detail"]
    assert "#design (C3)" in response.json()["detail"]
    assert joined(fake) == []
    assert written == []


def test_a_join_slack_answers_already_in_channel_posts_no_notice(client):
    """A second save that joined the channel meanwhile already announced it."""
    fake = workspace()
    original = fake._conversations_info

    def described_before_the_other_save_joined(channel):
        answer = original(channel)
        fake.channels[channel]["is_member"] = True
        return answer

    fake._conversations_info = described_before_the_other_save_joined
    response, written, notices = save(client, make_credential([]), ["C2"], fake)

    assert response.status_code == 200
    assert joined(fake) == ["C2"]
    assert written == [{"selected_channels": ["C2"]}]
    notices.assert_not_awaited()


def test_saving_channels_the_app_is_already_in_never_calls_join(client):
    """An install connected before channels:join keeps saving the channels it is in."""
    fake = workspace()
    fake.add_channel("C4", "partners")
    fake.channels["C4"]["is_ext_shared"] = True  # invited by someone in it
    response, written, notices = save(client, make_credential([]), ["C1", "C4"], fake)

    assert response.status_code == 200
    assert joined(fake) == []
    assert written == [{"selected_channels": ["C1", "C4"]}]
    notices.assert_not_awaited()


def test_a_channel_still_selected_is_not_joined_again_after_the_app_was_removed(client):
    """Someone removed the app from C2 after it was selected; saving again must not undo
    that. The sync reports the channel instead."""
    fake = workspace()
    response, written, _ = save(client, make_credential(["C2"]), ["C2", "C1"], fake)

    assert response.status_code == 200
    assert fake.methods() == ["conversations.list"]
    assert written == [{"selected_channels": ["C2", "C1"]}]


@pytest.mark.parametrize(
    "failure, logged",
    [
        (lambda: _api_error("chat.postMessage", "restricted_action"), "Slack refused it"),
        (lambda: aiohttp.ClientConnectionError("reset"), "no answer from Slack"),
        (lambda: asyncio.TimeoutError(), "no answer from Slack"),
    ],
)
def test_a_notice_slack_refuses_or_never_answers_is_logged_and_the_save_goes_on(
    client, caplog, failure, logged
):
    """The app is in the channel either way; refusing the save would not post it later."""
    fake = workspace()
    response, written, _ = save(
        client, make_credential([]), ["C2"], fake, notices=AsyncMock(side_effect=failure())
    )

    assert response.status_code == 200
    assert joined(fake) == ["C2"]
    assert written == [{"selected_channels": ["C2"]}]
    assert "join notice not posted" in caplog.text and logged in caplog.text
    assert "C2" in caplog.text


def _api_error(method, code):
    from cognee_connector_slack.source import SlackAPIError

    return SlackAPIError(method, code)


def test_a_connection_that_went_inactive_before_the_notice_stores_nothing(client):
    """The connection was disconnected between the join and the notice: the save answers
    404 like any save into an inactive connection, instead of storing into it."""
    from cognee.modules.integrations.credentials import CredentialInactiveError

    fake = workspace()
    gone = AsyncMock(side_effect=CredentialInactiveError("The connection is no longer active"))
    response, written, _ = save(client, make_credential([]), ["C2"], fake, notices=gone)

    assert response.status_code == 404
    assert joined(fake) == ["C2"]
    assert written == []


def _save_against_a_slack_that_answers(client, monkeypatch, status, body):
    """Save C2 with the real notice post sent over real HTTP to a local server that answers
    every post with ``status`` and ``body``."""
    import http.server
    import threading

    web_api = importlib.import_module("cognee_connector_slack.app.web_api")
    host = importlib.import_module("cognee_connector_slack.cognee_host.host")

    class Answer(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(web_api, "_SLACK_API", f"http://127.0.0.1:{server.server_port}/api/")
    monkeypatch.setattr(host, "access_token_for", AsyncMock(return_value="xoxb-token"))
    fake = workspace()
    try:
        response, written, _ = save(
            client, make_credential([]), ["C2"], fake, notices=web_api.post_message
        )
    finally:
        server.shutdown()
        server.server_close()
    return response, written, fake


def test_a_notice_slack_answers_with_a_page_that_is_not_json_is_logged_and_the_save_goes_on(
    client, caplog, monkeypatch
):
    """A proxy's HTML page with a 200, through the real notice post over real HTTP: before,
    its ``JSONDecodeError`` was a ``ValueError`` the router answered with a 422 after the
    channel was joined, and nothing was stored."""
    response, written, fake = _save_against_a_slack_that_answers(
        client, monkeypatch, 200, b"<html>Bad gateway</html>"
    )

    assert response.status_code == 200
    assert joined(fake) == ["C2"]
    assert written == [{"selected_channels": ["C2"]}]
    assert "Slack refused it (invalid_response)" in caplog.text


@pytest.mark.parametrize("status", [429, 503])
def test_a_notice_slack_answers_with_an_error_status_is_logged_and_the_save_goes_on(
    client, caplog, monkeypatch, status
):
    """A rate limit or an outage on the notice is Slack refusing it, like any other refusal:
    the channel is joined either way, so the selection is stored."""
    response, written, fake = _save_against_a_slack_that_answers(
        client, monkeypatch, status, b"Too Many Requests" if status == 429 else b""
    )

    assert response.status_code == 200
    assert joined(fake) == ["C2"]
    assert written == [{"selected_channels": ["C2"]}]
    assert f"Slack refused it (HTTP {status})" in caplog.text


def test_a_later_refused_join_leaves_the_earlier_channel_joined_with_a_true_notice(client):
    """C2 is joined and told, then Slack refuses C3: nothing is stored, so C2 is not read
    until a save succeeds, and its notice must not say that reading has started."""
    from cognee_connector_slack.slack_channels import notice_text

    fake = workspace()
    fake.fail(
        "conversations.join", _api_error("conversations.join", "app_cannot_join_channel"), after=1
    )
    response, written, notices = save(client, make_credential([]), ["C2", "C3"], fake)

    assert response.status_code == 422
    assert "#design (C3)" in response.json()["detail"]
    assert "C2" not in response.json()["detail"]
    assert written == []
    assert joined(fake) == ["C2", "C3"]
    notices.assert_awaited_once()
    (_, _, channel, payload), _ = notices.call_args
    assert channel == "C2"
    assert payload["text"] == notice_text(INSTALLER)
    for claim in ("From now on", "reads this channel"):
        assert claim not in payload["text"]
    assert "once that selection is saved" in payload["text"]


def test_saving_two_channels_the_app_is_not_in_joins_and_tells_both(client):
    fake = workspace()
    response, written, notices = save(client, make_credential(["C1"]), ["C1", "C3", "C2"], fake)

    assert response.status_code == 200
    assert joined(fake) == ["C2", "C3"]
    assert [call.args[2] for call in notices.await_args_list] == ["C2", "C3"]
    assert written == [{"selected_channels": ["C1", "C3", "C2"]}]


def test_an_answer_about_another_channel_answers_502_and_joins_nothing(client):
    fake = workspace()
    original = fake._conversations_info

    def about_another_channel(channel):
        answer = original(channel)
        answer["channel"]["id"] = "C9"
        return answer

    fake._conversations_info = about_another_channel
    response, written, notices = save(client, make_credential([]), ["C2"], fake)

    assert response.status_code == 502
    assert joined(fake) == []
    assert written == []
    notices.assert_not_awaited()


@pytest.mark.parametrize("method", ["conversations.list", "conversations.info"])
def test_a_slack_outage_while_checking_answers_502_and_joins_nothing(client, method):
    from cognee_connector_slack.source import SlackUnavailableError

    fake = workspace()
    _private(fake)  # Not listed, so the app asks about it on its own.
    fake.fail(method, SlackUnavailableError(method, "http_503"))
    response, written, notices = save(client, make_credential([]), ["C2"], fake)

    assert response.status_code == 502
    assert joined(fake) == []
    assert written == []
    notices.assert_not_awaited()


def test_a_save_describes_every_added_channel_from_the_listing_not_one_call_each(client):
    fake = FakeSlack(page_limit=2)
    ids = [f"C1{number}" for number in range(5)]
    for channel_id in ids:
        fake.add_channel(channel_id, f"open-{channel_id.lower()}", is_member=False)
    response, _written, notices = save(client, make_credential([]), ids, fake)

    assert response.status_code == 200
    assert fake.methods().count("conversations.list") == 3  # Six channels, two to a page.
    assert "conversations.info" not in fake.methods()
    assert sorted(joined(fake)) == ids
    assert notices.await_count == 5


def test_a_channel_the_listing_lacks_is_described_on_its_own(client):
    """Slack does not list a private channel the app is not in; its own answer refuses it."""
    fake = workspace()
    _private(fake)
    response, written, _ = save(client, make_credential([]), ["C2"], fake)

    assert response.status_code == 422 and "private" in response.json()["detail"]
    assert fake.methods() == ["conversations.list", "conversations.info"]
    assert written == []


def _limited(method):
    from cognee_connector_slack.source import SlackRateLimitedError

    return SlackRateLimitedError(method, retry_after=7)


@pytest.mark.parametrize(
    "method", ["conversations.list", "conversations.info", "conversations.join"]
)
def test_a_slack_rate_limit_answers_429_with_slacks_retry_after_and_stores_nothing(client, method):
    fake = workspace()
    if method == "conversations.info":
        _private(fake)  # C2 is not listed, so the app asks about it on its own.
    fake.fail(method, _limited(method))
    response, written, _ = save(client, make_credential([]), ["C2", "C3"], fake)

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "7"
    assert written == []


def test_a_rate_limit_after_some_joins_keeps_them_and_a_save_sent_again_finishes(client):
    fake = workspace()
    fake.fail("conversations.join", _limited("conversations.join"), after=1)
    response, written, _ = save(client, make_credential([]), ["C2", "C3"], fake)

    assert response.status_code == 429 and written == []
    assert fake.channels["C2"]["is_member"] and not fake.channels["C3"]["is_member"]
    fake.heal()
    response, written, notices = save(client, make_credential([]), ["C2", "C3"], fake)
    assert response.status_code == 200
    assert written == [{"selected_channels": ["C2", "C3"]}]
    notices.assert_awaited_once()  # C3's: C2 was told already.


def test_a_slack_failure_after_some_joins_says_which_channels_are_already_joined(client):
    from cognee_connector_slack.source import SlackUnavailableError

    fake = workspace()
    fake.fail(
        "conversations.join", SlackUnavailableError("conversations.join", "http_503"), after=1
    )
    response, written, notices = save(client, make_credential([]), ["C2", "C3"], fake)

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "joining #design (C3)" in detail and "already joined #random (C2)" in detail
    assert written == []
    notices.assert_awaited_once()


def test_a_slack_failure_on_the_first_join_stays_a_502(client):
    from cognee_connector_slack.source import SlackUnavailableError

    fake = workspace()
    fake.fail("conversations.join", SlackUnavailableError("conversations.join", "http_503"))
    response, written, notices = save(client, make_credential([]), ["C2", "C3"], fake)

    assert response.status_code == 502 and "already joined" not in response.text
    assert written == []
    notices.assert_not_awaited()


def test_a_save_repairs_a_stored_selection_that_holds_something_that_is_not_a_channel_id(
    client,
):
    """GET answers 502 for such a row, so the save that overwrites it is the way out."""
    fake = workspace()
    response, written, notices = save(client, make_credential(["not-an-id", "C1"]), ["C1"], fake)

    assert response.status_code == 200
    assert written == [{"selected_channels": ["C1"]}]
    notices.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored, added",
    [
        (["not-an-id", "C1"], ["C2"]),
        ("C1", ["C1", "C2"]),
        ([5, "C1"], ["C2"]),
        (None, ["C1", "C2"]),
    ],
)
async def test_a_stored_selection_is_read_leniently_to_find_the_channels_a_save_adds(stored, added):
    credential = make_credential()
    credential.provider_metadata["selected_channels"] = stored
    with patch(
        "cognee_connector_slack.cognee_host.join_channels.join_selected_channels", AsyncMock()
    ) as join:
        await SlackIntegration().validate_resource_selection(credential, ["C1", "C2"])

    join.assert_awaited_once_with(credential, added)


def test_a_save_with_outbound_http_disabled_answers_503_and_calls_no_slack(client, monkeypatch):
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "false")
    fake = workspace()
    response, written, notices = save(client, make_credential([]), ["C2"], fake)

    assert response.status_code == 503
    assert "ALLOW_HTTP_REQUESTS" in response.json()["detail"]
    assert fake.calls == []
    assert written == []
    notices.assert_not_awaited()


def test_a_connection_without_an_installer_saves_channels_the_app_is_already_in(client):
    """No notice names anybody, so no installer is needed (sync refuses such a connection
    on its own)."""
    fake = workspace()
    no_installer = make_credential([], metadata={"installed_by_slack_user_id": None})
    response, written, notices = save(client, no_installer, ["C1"], fake)

    assert response.status_code == 200
    assert written == [{"selected_channels": ["C1"]}]
    assert fake.methods() == ["conversations.list"]
    notices.assert_not_awaited()


def test_a_connection_without_an_installer_is_told_to_reconnect_before_any_join(client):
    fake = workspace()
    no_installer = make_credential([], metadata={"installed_by_slack_user_id": None})
    response, written, notices = save(client, no_installer, ["C1", "C2"], fake)

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Reconnect Slack to identify the user authorizing channel access."
    )
    assert joined(fake) == []
    assert written == []
    notices.assert_not_awaited()


@pytest.mark.parametrize("bad_id", ["D0DM", "general", "#general", "c1"])
def test_a_selection_that_is_not_channel_ids_is_refused_and_nothing_is_stored(client, bad_id):
    """One id that is not a channel's would stop every later sync before any channel runs,
    so a deselected channel's documents would stay (G51)."""
    update = AsyncMock()
    with (
        connected(make_credential(["C1"])),
        patch.object(_router_module, "change_provider_metadata", update),
    ):
        response = client.put(
            "/api/v1/integrations/slack/resources", json={"resourceIds": ["C1", bad_id]}
        )

    assert response.status_code == 422
    assert bad_id in response.json()["detail"]
    update.assert_not_awaited()


def test_a_manual_sync_runs_the_slack_sync(client):
    credential = make_credential(["C1"])
    sync = AsyncMock()
    with connected(credential), patch.object(adapter, "sync_slack", sync):
        response = client.post("/api/v1/integrations/slack/sync")

    assert response.json() == {"accepted": True}
    sync.assert_awaited_once_with(credential)


@pytest.mark.asyncio
async def test_a_manual_sync_of_an_empty_selection_reads_nothing_from_slack():
    credential = make_credential([])
    retire = AsyncMock()
    record = AsyncMock()
    with (
        patch.object(ingestion, "require_active_credential", AsyncMock(side_effect=lambda c: c)),
        patch.object(ingestion, "retire_resources", retire),
        patch.object(slack_source_module, "build_slack_service") as build_service,
        patch.object(slack_source_module, "slack_source") as source_factory,
        patch("cognee.modules.integrations.credentials.record_sync_result", record),
    ):
        await SlackIntegration().sync_now(credential)

    build_service.assert_not_called()
    source_factory.assert_not_called()
    assert retire.await_args.args[3] == set()
    assert record.await_args.kwargs["status"] == "ok"


def test_a_disconnect_can_delete_the_workspace_dataset():
    credential = make_credential([])
    assert SlackIntegration().dataset_name(credential) == ingestion.dataset_name_for_account(
        "slack", "", TEAM
    )


def test_a_new_connection_selects_nothing_and_asks_for_users_read():
    from cognee_connector_slack.cognee_host import oauth

    installation = SlackIntegration().parse_installation(
        {"team": {"id": TEAM}, "access_token": "xoxb", "authed_user": {"id": "U1"}}
    )
    assert installation.provider_metadata["selected_channels"] == []
    assert "users:read" in oauth._BOT_SCOPES.split(",")
    assert SlackIntegration.resource_selection_allows_all is False


# --- access_token_for ---


@pytest.mark.asyncio
async def test_a_token_without_an_expiry_is_never_refreshed():
    refresh = AsyncMock()
    with (
        patch.object(adapter, "require_active_credential", AsyncMock(side_effect=lambda c: c)),
        patch.object(adapter, "decrypt_token_payload", return_value={"access_token": "tok"}),
        patch.object(SlackIntegration, "refresh", refresh),
    ):
        assert await access_token_for(make_credential()) == "tok"
    refresh.assert_not_awaited()


@pytest.mark.asyncio
async def test_two_callers_that_find_the_token_expiring_refresh_it_once():
    """Slack rotates the refresh token, so a second refresh with the spent one would fail."""
    rotated = {"done": False}

    async def read_back(credential):
        credential.token_expires_at = datetime.now(timezone.utc) + (
            timedelta(hours=12) if rotated["done"] else timedelta(seconds=30)
        )
        return credential

    async def refresh(credential):
        await asyncio.sleep(0.01)
        rotated["done"] = True

    refreshed = AsyncMock(side_effect=refresh)
    with (
        patch.object(adapter, "require_active_credential", AsyncMock(side_effect=read_back)),
        patch.object(adapter, "decrypt_token_payload", return_value={"access_token": "tok"}),
        patch.object(SlackIntegration, "refresh", refreshed),
        patch.object(adapter, "_refresh_locks", {}),
    ):
        first, second = await asyncio.gather(
            access_token_for(make_credential()), access_token_for(make_credential())
        )

    assert first == second == "tok"
    refreshed.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_credential_without_an_access_token_names_the_reconnect():
    with (
        patch.object(adapter, "require_active_credential", AsyncMock(side_effect=lambda c: c)),
        patch.object(adapter, "decrypt_token_payload", return_value={}),
        pytest.raises(RuntimeError, match="reconnect Slack"),
    ):
        await access_token_for(make_credential())


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/v1/slack/history/T0TEAM"),
        ("POST", "/api/v1/slack/history/T0TEAM/import"),
        ("PUT", "/api/v1/slack/history/T0TEAM/sync"),
    ],
)
def test_the_former_history_routes_are_gone(method, path):
    from cognee_connector_slack.cognee_host.routers import get_slack_channels_router

    app = FastAPI()
    app.include_router(get_slack_channels_router(), prefix="/api/v1/slack")
    app.dependency_overrides[get_authenticated_user] = lambda: SimpleNamespace(id=USER_ID)

    assert TestClient(app).request(method, path, json={}).status_code == 404


def test_an_uninstalled_workspace_says_when_its_data_is_deleted():
    """G77: 14 days after the uninstall, unless the workspace is connected again; a token
    revoked without an uninstall deletes nothing."""
    from datetime import datetime, timezone

    from cognee_connector_slack.cognee_host import sync as sync_module

    uninstalled = make_credential([])
    uninstalled.provider_metadata[sync_module.UNINSTALLED_AT_KEY] = "2026-11-07T10:00:00+00:00"
    assert SlackIntegration().data_deleted_after(uninstalled) == datetime(
        2026, 11, 21, 10, tzinfo=timezone.utc
    )
    assert SlackIntegration().data_deleted_after(make_credential([])) is None


# -- Review 2026-11-11 (F3): red until fixed ---------------------------------------------


@pytest.mark.parametrize("integration_name", ["SlackIntegration", "SlackMemberIntegration"])
def test_a_state_signed_with_the_slack_signing_secret_is_refused(monkeypatch, integration_name):
    """F3: the OAuth state was signed with the Slack signing secret, which Slack and every
    collaborator of the Slack app can read. With it anyone can mint a state carrying another
    cognee user's id and their own browser nonce (so the nonce check passes), finish Sign in
    with Slack with their own identity, and have ``@cognee`` answer them from that user's
    memory. A state must be signed with a key only this server holds."""
    from cognee.modules.integrations.crypto import oauth_state_signing_key

    from cognee_connector_slack import settings as slack_settings
    from cognee_connector_slack.cognee_host import adapter, member_link
    from cognee_connectors_core.oauth_state import make_state, validate_state

    monkeypatch.setenv("INTEGRATION_CREDENTIALS_KEY", base64.b64encode(b"k" * 32).decode())
    monkeypatch.setattr(slack_settings.slack_settings, "signing_secret", "known-to-slack")
    integration = {
        "SlackIntegration": adapter.SlackIntegration,
        "SlackMemberIntegration": member_link.SlackMemberIntegration,
    }[integration_name]()
    forged = make_state(str(uuid4()), "attackers-nonce", signing_secret="known-to-slack")

    fields = validate_state(forged, signing_secret=oauth_state_signing_key(), field_count=2)

    assert not isinstance(fields, tuple)
    assert not hasattr(integration, "state_signing_secret")


# --- the history bound (SDK-1782) ---


def stateful(metadata):
    """``change_provider_metadata`` over one dict, the way the store merges a patch."""

    async def change(provider, account_id, compute):
        metadata.update(compute(metadata))
        return SimpleNamespace(provider_account_id=account_id, provider_metadata=metadata)

    return change


def test_the_owner_saves_a_history_bound_and_an_unchanged_save_starts_no_sync(client, monkeypatch):
    monkeypatch.setattr(options_module, "_today", lambda: date(2026, 11, 30))
    sync_now = AsyncMock()
    monkeypatch.setattr(supported_integrations["slack"], "sync_now", sync_now)
    credential = make_credential(["C1"])
    stored = credential.provider_metadata

    def put(options):
        body = {"resourceIds": ["C1"], **({} if options is None else {"options": options})}
        return client.put("/api/v1/integrations/slack/resources", json=body)

    with (
        connected(credential),
        patch.object(_router_module, "change_provider_metadata", stateful(stored)),
    ):
        thirty = put({"history_since": 30})
        sent_back = put({"history_since": "2026-10-31"})
        left_out = put(None)
        everything = put({"history_since": "all"})
        everything_again = put(everything.json()["options"])
        cleared = put({})

    assert thirty.json()["options"] == {"history_since": "2026-10-31"}
    assert sent_back.status_code == left_out.status_code == 200
    assert left_out.json()["options"] == {"history_since": "2026-10-31"}
    assert everything.json()["options"] is None
    assert everything_again.status_code == 200, "what the owner got back is a valid save"
    assert cleared.json()["options"] is None
    assert stored["sync_options"] is None
    assert options_module.history_since(stored) is None, "a cleared bound reads everything"
    # The bound saved and "all" are two changes; the same day sent back, an omitted ``options``
    # and {} after "all" (both no bound) start nothing.
    assert sync_now.call_count == 2


def test_a_history_bound_that_is_not_a_preset_or_a_day_is_refused_and_not_stored(client):
    update = AsyncMock()
    with (
        connected(make_credential(["C1"])),
        patch.object(_router_module, "change_provider_metadata", update),
    ):
        responses = [
            client.put(
                "/api/v1/integrations/slack/resources",
                json={"resourceIds": ["C1"], "options": options},
            )
            for options in (
                {"history_since": "30"},
                {"history_since": 45},
                {"history_since": "1761868800"},
                {"history_since": "2999-01-01"},
                {"days": 30},
            )
        ]

    assert [response.status_code for response in responses] == [422] * 5
    assert "UTC day, YYYY-MM-DD" in responses[0].json()["detail"]
    assert "30, 60, 180, 365" in responses[1].json()["detail"]
    assert "later than today" in responses[3].json()["detail"]
    assert "Supported: history_since" in responses[4].json()["detail"]
    update.assert_not_awaited()


def test_the_picker_returns_the_saved_bound_and_none_for_a_connection_that_never_chose(client):
    chosen = make_credential(["C1"], metadata={"sync_options": {"history_since": "2026-10-31"}})
    never = make_credential(["C1"])

    with_bound, _ = picker(client, chosen)
    without, _ = picker(client, never)

    assert with_bound.json()["options"] == {"history_since": "2026-10-31"}
    assert without.json()["options"] is None


def test_a_reconnect_installation_never_carries_the_bound_so_the_merge_keeps_it():
    """The store merges the installation's keys over the stored ones: a key the installation
    does not carry stays as it was."""
    installation = SlackIntegration().parse_installation(
        {"team": {"id": TEAM}, "access_token": "xoxb", "authed_user": {"id": "U1"}}
    )

    assert "sync_options" not in installation.provider_metadata


@pytest.mark.asyncio
async def test_a_reconnect_by_the_owner_keeps_the_saved_bound_in_the_real_store(credential_db):
    from cognee.modules.integrations import credentials as store
    from cognee.modules.integrations.connect import complete_installation

    class Slack(SlackIntegration):
        async def exchange_code(self, code):
            return {"team": {"id": TEAM}, "access_token": "xoxb", "authed_user": {"id": "U1"}}

    await complete_installation(Slack(), code="first", user_id=USER_ID)
    await store.upsert_credential(
        provider="slack",
        provider_account_id=TEAM,
        user_id=USER_ID,
        token_payload={"access_token": "xoxb"},
        provider_metadata={"sync_options": {"history_since": "2026-10-31"}},
    )

    await complete_installation(Slack(), code="reconnect", user_id=USER_ID)

    row = await store.get_credential_by_account("slack", TEAM)
    assert row.provider_metadata["sync_options"] == {"history_since": "2026-10-31"}
