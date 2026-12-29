"""One rule decides whether telemetry and the LLM call export may leave the process."""

import uuid

import pytest

from cognee.modules.observability import llm_calls
from cognee.shared import telemetry_sender, utils


@pytest.mark.parametrize(
    ("environment", "opted_out"),
    [
        ({}, False),
        ({"ENV": "prod"}, False),
        ({"ENV": "test"}, True),
        ({"ENV": "dev"}, True),
        ({"TELEMETRY_DISABLED": "1"}, True),
        ({"TELEMETRY_DISABLED": "1", "ENV": "prod"}, True),
    ],
)
def test_opt_out_rule_applies_to_telemetry_and_the_export(monkeypatch, environment, opted_out):
    for name in ("TELEMETRY_DISABLED", "ENV"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    sent: list[dict] = []
    monkeypatch.setattr(utils._telemetry_sender, "enqueue", sent.append)

    utils.send_telemetry("cognee.remember", user_id=uuid.uuid4())

    assert telemetry_sender.telemetry_opted_out() is opted_out
    assert bool(sent) is not opted_out
    assert llm_calls.telemetry_opted_out is telemetry_sender.telemetry_opted_out
