"""The cognee host: ``register()``, ``routers()``, the FastAPI signature shim and
``CogneeSlackHost``, the cognee implementation of ``SlackHost``."""

import time

import pytest

pytest.importorskip("cognee", reason="the cognee_host adapter needs cognee")

from cognee.modules.integrations import registry as cognee_registry
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from cognee_connector_slack.cognee_host import register, routers
from cognee_connector_slack.cognee_host.adapter import SlackIntegration
from cognee_connector_slack.cognee_host.member_link import SlackMemberIntegration
from cognee_connector_slack.cognee_host.verify_slack_signature import (
    verify_slack_request,
)
from cognee_connector_slack.settings import SlackSettings
from cognee_connectors_core.signatures import SignatureScheme
from cognee_connectors_core.testing import sign_body

_SECRET = "s3cret"


_PROVIDERS = ("slack", "slack_member")


@pytest.fixture
def cognee_integrations():
    integrations = cognee_registry.supported_integrations
    previous = {name: integrations.pop(name) for name in _PROVIDERS if name in integrations}
    yield integrations
    for name in _PROVIDERS:
        integrations.pop(name, None)
    integrations.update(previous)


def test_register_puts_the_slack_app_and_sign_in_with_slack_in_cognees_registry(
    cognee_integrations,
):
    register()

    app = cognee_registry.get_integration("slack")
    member = cognee_registry.get_integration("slack_member")
    assert isinstance(app, SlackIntegration)
    assert isinstance(member, SlackMemberIntegration)
    assert app.provider == "slack"
    assert member.provider == "slack_member"
    assert app.settings_cls is member.settings_cls is SlackSettings


def test_register_twice_replaces_rather_than_duplicates(cognee_integrations):
    register()
    first = cognee_registry.get_integration("slack")
    register()

    assert cognee_registry.get_integration("slack") is not first
    assert sorted(name for name in cognee_integrations if name in _PROVIDERS) == list(_PROVIDERS)


def test_routers_is_the_function_even_after_the_routers_module_was_imported():
    # Importing the submodule rebinds ``cognee_host.routers`` to the module; the
    # package re-exports the function afterwards, so both spellings reach it.
    import importlib

    from cognee_connector_slack import cognee_host

    module = importlib.import_module("cognee_connector_slack.cognee_host.routers")

    assert callable(cognee_host.routers)
    assert cognee_host.routers is module.routers is routers


def _paths(router) -> set[str]:
    """Every route path on ``router``, descending into the routers it included.

    FastAPI keeps a router included with a lifespan nested in ``routes``, so a flat scan
    would miss its paths.
    """
    paths: set[str] = set()
    for route in router.routes:
        nested = getattr(route, "original_router", None)
        if nested is not None:
            paths |= _paths(nested)
        else:
            paths.add(route.path)
    return paths


def test_routers_lists_the_two_slack_routers_with_cognees_prefix_and_tags():
    mounted = routers()

    assert [(prefix, tags) for _, prefix, tags in mounted] == [("/api/v1/slack", ["slack"])] * 2
    paths = set().union(*(_paths(router) for router, _, _ in mounted))
    assert paths == {"/events", "/interactive", "/channels", "/settings"}


def _signed(body: bytes, secret: str = _SECRET, timestamp: int | None = None) -> dict[str, str]:
    stamp = str(timestamp if timestamp is not None else int(time.time()))
    return {
        "X-Slack-Signature": sign_body(SignatureScheme.SLACK_V0, secret, body, timestamp=stamp),
        "X-Slack-Request-Timestamp": stamp,
        "Content-Type": "application/x-www-form-urlencoded",
    }


@pytest.fixture
def hook_client(monkeypatch):
    monkeypatch.setattr("cognee_connector_slack.settings.slack_settings.signing_secret", _SECRET)
    app = FastAPI()

    @app.post("/hook")
    async def hook(raw_body: bytes = Depends(verify_slack_request)):
        return {"body": raw_body.decode()}

    return TestClient(app)


def test_verify_slack_request_hands_the_raw_body_to_the_route(hook_client):
    body = b"payload=%7B%22type%22%3A%22message_action%22%7D&team_id=T123"

    response = hook_client.post("/hook", content=body, headers=_signed(body))

    assert response.status_code == 200
    assert response.json() == {"body": body.decode()}


def test_verify_slack_request_answers_401_invalid_slack_signature(hook_client):
    body = b"payload=%7B%22type%22%3A%22message_action%22%7D&team_id=T123"

    tampered = hook_client.post("/hook", content=body + b"&x=1", headers=_signed(body))
    unsigned = hook_client.post("/hook", content=body)
    stale = hook_client.post(
        "/hook", content=body, headers=_signed(body, timestamp=int(time.time()) - 600)
    )

    for response in (tampered, unsigned, stale):
        assert response.status_code == 401
        assert response.json()["detail"] == "Invalid Slack signature"


@pytest.mark.asyncio
async def test_the_cognee_host_serves_only_an_active_connection(monkeypatch):
    """A revoked or uninstalled workspace has no connection for the app, so no command,
    shortcut or Home tab is answered for it."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from cognee_connector_slack.cognee_host import host

    revoked = SimpleNamespace(status="revoked", user_id="owner", provider_metadata={})
    monkeypatch.setattr(host, "get_by_team", AsyncMock(return_value=revoked))

    assert await host.HOST.connection("T1") is None


@pytest.mark.asyncio
async def test_the_cognee_host_reads_the_connection_from_its_credential(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from cognee_connector_slack.app.host import SlackConnection
    from cognee_connector_slack.cognee_host import host

    credential = SimpleNamespace(
        status="active",
        user_id="owner",
        provider_metadata={
            "installed_by_slack_user_id": "U0INSTALLER",
            "bot_user_id": "U0BOT",
            "allowed_channel_ids": ["C1"],
            "selected_channels": ["C3", "C1", "C3"],
        },
    )
    monkeypatch.setattr(host, "get_by_team", AsyncMock(return_value=credential))

    connection = await host.HOST.connection("T1")

    assert connection == SlackConnection(
        team_id="T1",
        owner_id="owner",
        installer="U0INSTALLER",
        bot_user_id="U0BOT",
        allowed_channel_ids=["C1"],
        selection=["C3", "C1", "C3"],
        record=credential,
    )
    assert connection.record is credential
    assert connection.selected_channels() == ["C1", "C3"]
    assert connection.channel_allowed("C1") and not connection.channel_allowed("C3")


@pytest.mark.asyncio
async def test_a_question_scoped_to_no_channel_is_refused_not_widened(monkeypatch):
    """An empty channel list names nothing to read; it must never mean the whole workspace."""
    from unittest.mock import AsyncMock

    from cognee_connector_slack.app.host import AskScope
    from cognee_connector_slack.cognee_host import host

    search = AsyncMock(return_value=[])
    monkeypatch.setattr(host, "cognee_search", search)

    with pytest.raises(ValueError):
        await host.HOST.ask(object(), question="q", scopes=[AskScope(["d"], channels=[])])
    search.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_cognee_host_searches_each_scope_and_rates_only_the_channel_scoped_one(
    monkeypatch,
):
    """One search per scope, scoped by node set; a rating moves the graph elements of the
    workspace search (within channels), never those of the member's own datasets."""
    from unittest.mock import AsyncMock

    from cognee_connector_slack.app.host import AskScope
    from cognee_connector_slack.cognee_host import host

    search = AsyncMock(side_effect=lambda **kwargs: [kwargs["dataset_ids"]])
    monkeypatch.setattr(host, "cognee_search", search)
    monkeypatch.setattr(host, "answers_from", lambda results: [])
    monkeypatch.setattr(host, "used_graph_elements", lambda results: {"from": results})

    result = await host.HOST.ask(
        object(),
        question="q",
        scopes=[AskScope(["workspace"], channels=["C1"]), AskScope(["own"], channels=None)],
    )

    assert [call.kwargs["node_name"] for call in search.await_args_list] == [
        ["slack:channel:C1"],
        None,
    ]
    assert result.used_graph_element_ids == {"from": [["workspace"]]}

    only_own = await host.HOST.ask(
        object(), question="q", scopes=[AskScope(["own"], channels=None)]
    )
    assert only_own.used_graph_element_ids is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("found", "uninstalled", "recorded"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
async def test_only_an_uninstall_that_ended_a_connection_starts_the_deletion_clock(
    monkeypatch, found, uninstalled, recorded
):
    from unittest.mock import AsyncMock

    from cognee_connector_slack.cognee_host import host

    monkeypatch.setattr(host, "revoke_by_team", AsyncMock(return_value=found))
    record = AsyncMock()
    monkeypatch.setattr(host, "record_uninstall", record)

    assert await host.HOST.revoke_connection("T1", uninstalled=uninstalled) is found
    assert record.await_count == (1 if recorded else 0)


def _synced_credential(sync_status):
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from cognee_connector_slack.cognee_host.sync import LAST_SYNC_COUNTS_KEY

    return SimpleNamespace(
        status="active",
        user_id="owner",
        provider_account_id="T1",
        sync_status=sync_status,
        last_synced_at=datetime(2026, 11, 2, 9, 30, tzinfo=timezone.utc),
        provider_metadata={
            "selected_channels": ["C1"],
            LAST_SYNC_COUNTS_KEY: {"emitted": 3, "failed": 1, "failed_rate_limit": 1},
        },
    )


@pytest.mark.parametrize(("sync_status", "explained"), [("degraded", True), ("ok", False)])
def test_the_sync_facts_explain_only_a_degraded_sync(sync_status, explained):
    from cognee_connector_slack.cognee_host import host

    facts = host.HOST.sync_facts(host.slack_connection(_synced_credential(sync_status)))

    assert (facts.new_items, facts.failed_items) == (3, 1)
    assert bool(facts.degraded_reasons) is explained


@pytest.mark.parametrize("enabled", [True, False])
def test_the_sync_facts_say_whether_this_server_syncs(monkeypatch, enabled):
    from types import SimpleNamespace

    from cognee_connector_slack.cognee_host import host

    monkeypatch.setattr(host, "slack_settings", SimpleNamespace(history_sync_enabled=enabled))

    facts = host.HOST.sync_facts(host.slack_connection(_synced_credential("ok")))

    assert facts.sync_enabled is enabled


def test_the_cognee_host_implements_every_member_of_the_protocol_as_declared():
    """No type checker runs in CI, so this holds ``CogneeSlackHost`` to ``SlackHost``: every
    member exists, a coroutine where the protocol has one, with the same parameters."""
    import inspect

    from cognee_connector_slack.app.host import SlackHost, protocol_members
    from cognee_connector_slack.cognee_host.host import CogneeSlackHost

    for name in protocol_members():
        declared = getattr(SlackHost, name, None)
        implemented = getattr(CogneeSlackHost, name)
        if declared is None:  # an attribute, such as ``refusals``
            continue
        assert inspect.iscoroutinefunction(implemented) == inspect.iscoroutinefunction(declared), (
            name
        )
        assert inspect.signature(implemented) == inspect.signature(declared), name
