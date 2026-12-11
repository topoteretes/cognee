"""The model-free Slack channel rules (``slack_channels``) that a host with its own
``integration_credentials`` model (Cloud's control plane) imports.

The route-level behaviour (refusals, joins, notices) is pinned in
``test_slack_integration_routes.py``; here: what the module may import, and its rules on
Slack's raw answers.
"""

import json
import subprocess
import sys

import pytest

from cognee.modules.integrations.slack_channels import (
    REFUSALS,
    SLACK_CONNECT,
    check_channel,
    join_channel,
    notice_text,
)

_CLOSURE = """
import json, sys
import cognee
before = set(sys.modules)
import cognee.modules.integrations.slack_channels
print(json.dumps(sorted(set(sys.modules) - before)))
"""


def test_importing_the_rules_loads_no_credential_model_and_nothing_of_the_slack_package():
    """Cloud's control plane maps ``integration_credentials`` with its own model; loading
    cognee's as well fails there, and every module of ``cognee.modules.integrations.slack``
    loads it. Measured against ``import cognee``, which a host pays anyway (it already
    loads dlt), so the module must add only itself. Its package is left out of the
    comparison: ``import cognee`` loads it for agent identity today, and whether it does
    is not what this test is about."""
    added = json.loads(
        subprocess.run(
            [sys.executable, "-c", _CLOSURE],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .splitlines()[-1]
    )

    assert [name for name in added if name != "cognee.modules.integrations"] == [
        "cognee.modules.integrations.slack_channels"
    ]


def _info(**flags):
    return {"id": "C2", "name": "random", **flags}


@pytest.mark.parametrize(
    "flags, refusal",
    [
        ({}, None),
        ({"is_archived": True}, REFUSALS["is_archived"]),
        ({"is_ext_shared": True}, SLACK_CONNECT),
        # Awaiting approval to become Slack Connect: Slack says to treat it as shared.
        ({"is_pending_ext_shared": True}, SLACK_CONNECT),
        ({"is_private": True}, REFUSALS["method_not_supported_for_channel_type"]),
        ({"is_mpim": True}, REFUSALS["method_not_supported_for_channel_type"]),
    ],
)
def test_a_channel_the_app_is_not_in_is_joinable_only_when_public_live_and_unshared(flags, refusal):
    check = check_channel("C2", _info(**flags))

    assert check.label == "#random (C2)"
    assert check.member is False
    assert check.refusal == refusal


@pytest.mark.parametrize("flags", [{"is_ext_shared": True}, {"is_private": True}])
def test_a_channel_someone_invited_the_app_to_needs_nothing(flags):
    check = check_channel("C2", _info(is_member=True, **flags))

    assert check.member is True and check.refusal is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer, joined",
    [
        ({}, True),
        ({"warning": "already_in_channel"}, False),
        # Slack joins several warnings with commas in ``warning``, and lists them in
        # ``response_metadata.warnings``.
        ({"warning": "missing_charset,already_in_channel"}, False),
        ({"warning": "missing_charset"}, True),
        ({"response_metadata": {"warnings": ["missing_charset", "already_in_channel"]}}, False),
        # The two fields disagree: either one naming it is enough.
        (
            {
                "warning": "already_in_channel",
                "response_metadata": {"warnings": ["missing_charset"]},
            },
            False,
        ),
        # A ``response_metadata`` that is not an object is ignored, after the join as before.
        ({"response_metadata": "unexpected"}, True),
        ({"warning": "already_in_channel", "response_metadata": ["unexpected"]}, False),
    ],
)
async def test_a_join_says_whether_this_call_joined(answer, joined):
    calls = []

    async def call(method, **params):
        calls.append((method, params))
        return {"ok": True, **answer}

    assert await join_channel(call, "C2") is joined
    assert calls == [("conversations.join", {"channel": "C2"})]


def test_the_notice_names_the_slack_user_who_selected_the_channel():
    assert "<@U0INSTALLER>" in notice_text("U0INSTALLER")
