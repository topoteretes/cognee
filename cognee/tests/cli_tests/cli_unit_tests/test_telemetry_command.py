import argparse
import base64
from unittest.mock import patch

import pytest

from cognee.cli.commands.telemetry_command import TelemetryCommand
from cognee.cli.exceptions import CliCommandException
from cognee.shared.utils import telemetry_pseudonym


def test_command_properties():
    command = TelemetryCommand()
    assert command.command_string == "telemetry"
    assert "Telemetry" in command.help_string
    assert command.docs_url is not None


def test_configure_parser():
    command = TelemetryCommand()
    parser = argparse.ArgumentParser()

    command.configure_parser(parser)

    args = parser.parse_args(["pseudonym", "secret-value"])
    assert args.telemetry_action == "pseudonym"
    assert args.value == "secret-value"


def test_execute_pseudonym(monkeypatch):
    monkeypatch.setenv("TELEMETRY_PSEUDONYM_KEY", base64.b64encode(b"k" * 32).decode("ascii"))
    command = TelemetryCommand()
    args = argparse.Namespace(telemetry_action="pseudonym", value="secret-value")

    with patch("cognee.cli.commands.telemetry_command.fmt.echo") as mock_echo:
        command.execute(args)

    mock_echo.assert_called_once_with(telemetry_pseudonym("secret-value"))


def test_execute_without_action_raises():
    command = TelemetryCommand()
    args = argparse.Namespace(telemetry_action=None)

    with pytest.raises(CliCommandException) as exc_info:
        command.execute(args)

    assert exc_info.value.error_code == 1


def test_execute_with_invalid_key_raises(monkeypatch):
    monkeypatch.setenv("TELEMETRY_PSEUDONYM_KEY", "not-base64")
    command = TelemetryCommand()
    args = argparse.Namespace(telemetry_action="pseudonym", value="secret-value")

    with pytest.raises(CliCommandException) as exc_info:
        command.execute(args)

    assert exc_info.value.error_code == 1


def test_execute_pseudonym_works_when_telemetry_disabled(monkeypatch):
    monkeypatch.setenv("TELEMETRY_DISABLED", "1")
    monkeypatch.setenv("TELEMETRY_PSEUDONYM_KEY", base64.b64encode(b"k" * 32).decode("ascii"))
    command = TelemetryCommand()
    args = argparse.Namespace(telemetry_action="pseudonym", value="secret-value")

    with patch("cognee.cli.commands.telemetry_command.fmt.echo") as mock_echo:
        command.execute(args)

    mock_echo.assert_called_once_with(telemetry_pseudonym("secret-value"))
