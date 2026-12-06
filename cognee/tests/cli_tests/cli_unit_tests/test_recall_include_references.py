"""cognee-cli recall exposes --include-references, and prints what it returns.

The SDK and the HTTP API could attach the source references an answer was built
from, but the CLI had no way to ask for them: the flag was not on the parser,
so the command failed with "unrecognized arguments".

The flag is forwarded through both lanes (in-process and --api-url), and the
output the CLI renders is the answer itself: the entries used to be printed as
their Pydantic repr, and the JSON output serialized them as repr strings too,
so neither the answer nor its references were readable.
"""

import argparse
import asyncio
import json
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cognee.cli.api_dispatch import dispatch
from cognee.cli.commands.recall_command import RecallCommand


def _mock_run(coro):
    """Run the coroutine the command hands to asyncio.run."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _namespace(**overrides) -> argparse.Namespace:
    base = {
        "query_text": "Who founded Acme?",
        "query_type": "GRAPH_COMPLETION",
        "datasets": None,
        "top_k": 10,
        "system_prompt": None,
        "session_id": None,
        "output_format": "pretty",
        "include_references": False,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def _graph_entry(text: str):
    """A graph recall entry, the shape the in-process lane returns."""
    from cognee.modules.recall.types.RecallResponse import ResponseGraphEntry

    return ResponseGraphEntry(
        source="graph",
        kind="graph_completion",
        search_type="GRAPH_COMPLETION",
        text=text,
    )


class TestTheFlag:
    def test_the_parser_accepts_the_flag(self):
        parser = argparse.ArgumentParser()
        RecallCommand().configure_parser(parser)

        args = parser.parse_args(["Who founded Acme?", "--include-references"])

        assert args.include_references is True

    def test_the_flag_is_off_by_default(self):
        parser = argparse.ArgumentParser()
        RecallCommand().configure_parser(parser)

        args = parser.parse_args(["Who founded Acme?"])

        assert args.include_references is False

    @patch("cognee.cli.commands.recall_command.asyncio.run", side_effect=_mock_run)
    def test_the_flag_reaches_the_sdk(self, mock_asyncio_run):
        mock_cognee = MagicMock()
        mock_cognee.recall = AsyncMock(return_value=["answer"])

        with patch.dict(sys.modules, {"cognee": mock_cognee}):
            RecallCommand().execute(_namespace(include_references=True))

        assert mock_cognee.recall.await_args.kwargs["include_references"] is True

    @patch("cognee.cli.commands.recall_command.asyncio.run", side_effect=_mock_run)
    def test_the_flag_is_off_when_not_given(self, mock_asyncio_run):
        mock_cognee = MagicMock()
        mock_cognee.recall = AsyncMock(return_value=["answer"])

        with patch.dict(sys.modules, {"cognee": mock_cognee}):
            RecallCommand().execute(_namespace())

        assert mock_cognee.recall.await_args.kwargs["include_references"] is False

    @patch("cognee.cli.commands.recall_command.asyncio.run", side_effect=_mock_run)
    def test_a_caller_without_the_attribute_still_runs(self, mock_asyncio_run):
        """An older caller builds the namespace without the flag; it must not crash."""
        mock_cognee = MagicMock()
        mock_cognee.recall = AsyncMock(return_value=["answer"])

        args = _namespace()
        del args.include_references

        with patch.dict(sys.modules, {"cognee": mock_cognee}):
            RecallCommand().execute(args)

        assert mock_cognee.recall.await_args.kwargs["include_references"] is False


class TestTheApiLane:
    def test_the_client_sends_the_flag(self):
        from cognee.cli.api_client import CogneeApiClient

        client = CogneeApiClient(base_url="http://localhost:8000")
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = []
        with patch.object(client, "_get_client") as mock_get_client:
            mock_get_client.return_value.post.return_value = response

            client.recall(query="q", include_references=True)

        payload = mock_get_client.return_value.post.call_args.kwargs["json"]
        assert payload["include_references"] is True

    def test_the_client_leaves_the_flag_off_by_default(self):
        from cognee.cli.api_client import CogneeApiClient

        client = CogneeApiClient(base_url="http://localhost:8000")
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = []
        with patch.object(client, "_get_client") as mock_get_client:
            mock_get_client.return_value.post.return_value = response

            client.recall(query="q")

        payload = mock_get_client.return_value.post.call_args.kwargs["json"]
        assert payload["include_references"] is False

    @patch("cognee.cli.api_dispatch.CogneeApiClient")
    def test_the_dispatch_forwards_the_flag(self, MockClient):
        mock_instance = MagicMock()
        mock_instance.recall.return_value = []
        MockClient.return_value.__enter__ = MagicMock(return_value=mock_instance)
        MockClient.return_value.__exit__ = MagicMock(return_value=False)

        dispatch(
            argparse.Namespace(
                api_url="http://localhost:8000",
                command="recall",
                user_id=None,
                query_text="Who founded Acme?",
                query_type=None,
                datasets=None,
                top_k=10,
                system_prompt=None,
                session_id=None,
                output_format="pretty",
                include_references=True,
            )
        )

        assert mock_instance.recall.call_args.kwargs["include_references"] is True

    @patch("cognee.cli.api_dispatch.CogneeApiClient")
    def test_the_dispatch_without_the_flag_sends_it_off(self, MockClient):
        mock_instance = MagicMock()
        mock_instance.recall.return_value = []
        MockClient.return_value.__enter__ = MagicMock(return_value=mock_instance)
        MockClient.return_value.__exit__ = MagicMock(return_value=False)

        dispatch(
            argparse.Namespace(
                api_url="http://localhost:8000",
                command="recall",
                user_id=None,
                query_text="Who founded Acme?",
                query_type=None,
                datasets=None,
                top_k=10,
                system_prompt=None,
                session_id=None,
                output_format="pretty",
            )
        )

        assert mock_instance.recall.call_args.kwargs["include_references"] is False


class TestTheOutput:
    @patch("cognee.cli.commands.recall_command.asyncio.run", side_effect=_mock_run)
    def test_the_pretty_output_prints_the_answer(self, mock_asyncio_run, capsys):
        """The answer is what the reader asked for, not the model around it."""
        mock_cognee = MagicMock()
        mock_cognee.recall = AsyncMock(return_value=[_graph_entry("Ada founded Acme.")])

        with patch.dict(sys.modules, {"cognee": mock_cognee}):
            RecallCommand().execute(_namespace())

        out = capsys.readouterr().out
        assert "Ada founded Acme." in out
        assert "ResponseGraphEntry(" not in out

    @patch("cognee.cli.commands.recall_command.asyncio.run", side_effect=_mock_run)
    def test_the_pretty_output_shows_the_evidence(self, mock_asyncio_run, capsys):
        """The references ride along with the answer, so they are visible."""
        answer = (
            "Ada founded Acme.\n\n"
            "Evidence:\n"
            '- chunk 3 of document founders.pdf: "Acme was founded by Ada."'
        )
        mock_cognee = MagicMock()
        mock_cognee.recall = AsyncMock(return_value=[_graph_entry(answer)])

        with patch.dict(sys.modules, {"cognee": mock_cognee}):
            RecallCommand().execute(_namespace(include_references=True))

        out = capsys.readouterr().out
        assert "Evidence:" in out
        assert "chunk 3 of document founders.pdf" in out

    @patch("cognee.cli.commands.recall_command.asyncio.run", side_effect=_mock_run)
    def test_an_answer_without_evidence_still_prints(self, mock_asyncio_run, capsys):
        mock_cognee = MagicMock()
        mock_cognee.recall = AsyncMock(return_value=[_graph_entry("Ada founded Acme.")])

        with patch.dict(sys.modules, {"cognee": mock_cognee}):
            RecallCommand().execute(_namespace(include_references=True))

        out = capsys.readouterr().out
        assert "Ada founded Acme." in out
        assert "Evidence:" not in out

    @patch("cognee.cli.commands.recall_command.asyncio.run", side_effect=_mock_run)
    def test_the_json_output_is_a_list_of_objects(self, mock_asyncio_run, capsys):
        """The entries are serialized as objects, so a script can read them."""
        mock_cognee = MagicMock()
        mock_cognee.recall = AsyncMock(return_value=[_graph_entry("Ada founded Acme.")])

        with patch.dict(sys.modules, {"cognee": mock_cognee}):
            RecallCommand().execute(_namespace(output_format="json"))

        payload = json.loads(capsys.readouterr().out)
        assert isinstance(payload, list)
        assert payload[0]["text"] == "Ada founded Acme."
        assert payload[0]["source"] == "graph"

    @patch("cognee.cli.commands.recall_command.asyncio.run", side_effect=_mock_run)
    def test_the_json_output_keeps_the_evidence(self, mock_asyncio_run, capsys):
        answer = "Ada founded Acme.\n\nEvidence:\n- chunk 3 of document founders.pdf"
        mock_cognee = MagicMock()
        mock_cognee.recall = AsyncMock(return_value=[_graph_entry(answer)])

        with patch.dict(sys.modules, {"cognee": mock_cognee}):
            RecallCommand().execute(_namespace(output_format="json", include_references=True))

        payload = json.loads(capsys.readouterr().out)
        assert "chunk 3 of document founders.pdf" in payload[0]["text"]

    @patch("cognee.cli.commands.recall_command.asyncio.run", side_effect=_mock_run)
    def test_the_simple_output_prints_the_answer(self, mock_asyncio_run, capsys):
        mock_cognee = MagicMock()
        mock_cognee.recall = AsyncMock(return_value=[_graph_entry("Ada founded Acme.")])

        with patch.dict(sys.modules, {"cognee": mock_cognee}):
            RecallCommand().execute(_namespace(output_format="simple"))

        out = capsys.readouterr().out
        assert "1. Ada founded Acme." in out
        assert "ResponseGraphEntry(" not in out


@pytest.mark.parametrize("output_format", ["pretty", "simple", "json"])
def test_a_plain_string_answer_still_prints(output_format, capsys):
    """A lane that answers with text only is left alone."""
    from cognee.cli.recall_output import entry_text, results_as_json

    assert entry_text("plain answer") == "plain answer"
    assert json.loads(results_as_json(["plain answer"])) == [{"text": "plain answer"}]


class TestTheChunkView:
    @patch("cognee.cli.commands.recall_command.asyncio.run", side_effect=_mock_run)
    def test_a_chunk_keeps_its_score(self, mock_asyncio_run, capsys):
        """The chunk view used to carry the score in the repr it printed."""
        from cognee.modules.recall.types.RecallResponse import ResponseGraphEntry

        entry = ResponseGraphEntry(
            source="graph",
            kind="chunk",
            search_type="CHUNKS",
            text="the chunk text",
            score=0.42,
        )
        mock_cognee = MagicMock()
        mock_cognee.recall = AsyncMock(return_value=[entry])

        with patch.dict(sys.modules, {"cognee": mock_cognee}):
            RecallCommand().execute(_namespace(query_type="CHUNKS"))

        out = capsys.readouterr().out
        assert "the chunk text" in out
        assert "0.42" in out

    @patch("cognee.cli.commands.recall_command.asyncio.run", side_effect=_mock_run)
    def test_a_chunk_without_a_score_has_no_suffix(self, mock_asyncio_run, capsys):
        from cognee.modules.recall.types.RecallResponse import ResponseGraphEntry

        entry = ResponseGraphEntry(
            source="graph",
            kind="chunk",
            search_type="CHUNKS",
            text="the chunk text",
        )
        mock_cognee = MagicMock()
        mock_cognee.recall = AsyncMock(return_value=[entry])

        with patch.dict(sys.modules, {"cognee": mock_cognee}):
            RecallCommand().execute(_namespace(query_type="CHUNKS"))

        out = capsys.readouterr().out
        assert "the chunk text" in out
        assert "score:" not in out


class TestEveryEntryType:
    """Every response type the recall API can return renders and serializes."""

    def _entries(self):
        from cognee.modules.recall.types.RecallResponse import (
            ResponseCodeEntry,
            ResponseGraphEntry,
            ResponseMarkerEntry,
            ResponseSkillEntry,
            ResponseToolEntry,
        )

        return [
            ResponseGraphEntry(
                source="graph",
                kind="graph_completion",
                search_type="GRAPH_COMPLETION",
                text="the answer",
            ),
            ResponseCodeEntry(source="code", kind="code", search_type="CODE", text="the code fact"),
            ResponseToolEntry(
                source="tools", tool_name="text_to_sql", question="q", text="the rows", success=True
            ),
            ResponseSkillEntry(source="skills", text="the skill", skill={"id": "x"}, score=0.1),
            ResponseMarkerEntry(
                source="system",
                status="warming_up",
                text="Memory is still warming up.",
                datapoint_count=1,
                threshold=2,
            ),
        ]

    def test_every_entry_type_has_a_text(self):
        from cognee.cli.recall_output import entry_text

        for entry in self._entries():
            assert entry_text(entry)

    def test_every_entry_type_serializes_to_an_object(self):
        from cognee.cli.recall_output import results_as_json

        payload = json.loads(results_as_json(self._entries()))

        assert [entry["source"] for entry in payload] == [
            "graph",
            "code",
            "tools",
            "skills",
            "system",
        ]
        for entry in payload:
            assert isinstance(entry, dict)
            assert entry["text"]
