"""CLI and SDK surface of the directory-ingestion ignore options (FR-0003)."""

import argparse
import asyncio
import importlib
import inspect
import sys
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest

from cognee.api.v1.add.add import add
from cognee.cli.api_dispatch import dispatch
from cognee.cli.commands.add_command import AddCommand
from cognee.cli.commands.remember_command import RememberCommand

remember_module = importlib.import_module("cognee.api.v1.remember.remember")


def _run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _parse(command, argv):
    parser = argparse.ArgumentParser()
    command.configure_parser(parser)
    return parser.parse_args(argv)


@pytest.mark.parametrize("command", [AddCommand(), RememberCommand()])
def test_flags_are_parsed(command):
    args = _parse(command, ["docs/", "--exclude", "*.pdf", "--exclude", "drafts/"])
    assert args.exclude == ["*.pdf", "drafts/"]
    assert args.no_default_ignores is False

    args = _parse(command, ["docs/", "--no-default-ignores"])
    assert args.exclude is None
    assert args.no_default_ignores is True


@patch("cognee.cli.user_resolution.resolve_cli_user", new=AsyncMock(return_value=MagicMock()))
@patch("cognee.cli.commands.add_command.asyncio.run", side_effect=_run)
def test_add_command_passes_ignore_options(_mock_run):
    mock_cognee = MagicMock()
    mock_cognee.add = AsyncMock()
    args = _parse(AddCommand(), ["docs/", "--exclude", "*.pdf", "--no-default-ignores"])

    with patch.dict(sys.modules, {"cognee": mock_cognee}):
        AddCommand().execute(args)

    mock_cognee.add.assert_awaited_once_with(
        data="docs/",
        dataset_name=args.dataset_name,
        user=ANY,
        exclude=["*.pdf"],
        use_default_ignores=False,
    )


@patch("cognee.cli.commands.remember_command.asyncio.run", side_effect=_run)
def test_remember_command_passes_ignore_options(_mock_run):
    mock_cognee = MagicMock()
    mock_cognee.remember = AsyncMock(return_value=None)
    args = _parse(RememberCommand(), ["docs/", "--exclude", "*.pdf", "--no-default-ignores"])

    with patch.dict(sys.modules, {"cognee": mock_cognee}):
        RememberCommand().execute(args)

    kwargs = mock_cognee.remember.await_args.kwargs
    assert kwargs["exclude"] == ["*.pdf"]
    assert kwargs["use_default_ignores"] is False


@patch("cognee.cli.commands.remember_command.asyncio.run", side_effect=_run)
def test_remember_command_omits_ignore_options_by_default(_mock_run):
    mock_cognee = MagicMock()
    mock_cognee.remember = AsyncMock(return_value=None)
    args = _parse(RememberCommand(), ["docs/"])

    with patch.dict(sys.modules, {"cognee": mock_cognee}):
        RememberCommand().execute(args)

    kwargs = mock_cognee.remember.await_args.kwargs
    assert "exclude" not in kwargs
    assert "use_default_ignores" not in kwargs


@pytest.mark.parametrize("flags", [["--exclude", "*.pdf"], ["--no-default-ignores"]])
def test_api_url_mode_rejects_ignore_flags(flags):
    args = _parse(RememberCommand(), ["docs/", *flags])
    args.api_url = "http://localhost:8000"
    args.command = "remember"
    args.user_id = None

    with pytest.raises(RuntimeError, match="not supported in --api-url mode"):
        dispatch(args)


def test_add_accepts_ignore_options():
    parameters = inspect.signature(add).parameters
    assert parameters["exclude"].default is None
    assert parameters["use_default_ignores"].default is True


def test_remember_routes_ignore_options_to_add_only():
    assert {"exclude", "use_default_ignores"} <= remember_module._ADD_ONLY
    assert not {"exclude", "use_default_ignores"} & remember_module._COGNIFY_ONLY
    assert {"exclude", "use_default_ignores"} <= set(remember_module.RememberKwargs.__annotations__)
