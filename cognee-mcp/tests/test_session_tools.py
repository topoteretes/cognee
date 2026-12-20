"""The session tools: the memory loop the Cognee Claude Code plugin runs.

create_session -> remember_turn -> add_feedback -> improve(session_ids), plus
list_sessions / get_session / forget(session_id) and list_datasets. The tool
tests drive the server with a fake client; the client tests pin what goes over
HTTP (API mode, and direct mode under cognee.serve()) and what reaches the SDK
(local direct mode).

Two facts of cognee's session model run through them: a session is bound to
one dataset by its first write, and session reads show sessions the caller can
see but does not own (its agents', shared datasets'), which writes never reach.
"""

import asyncio
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID

import httpx
import pytest
from fastmcp import Client
from fastmcp.server.auth import AccessToken

MCP_ROOT = Path(__file__).resolve().parents[1]  # cognee-mcp/
if str(MCP_ROOT) not in sys.path:
    sys.path.insert(0, str(MCP_ROOT))

from src import caller, server  # noqa: E402
from src import cognee_client as client_module  # noqa: E402
from src.cognee_client import CogneeClient, CogneeRequestError  # noqa: E402
from src.server_utils import (  # noqa: E402
    format_dataset_list,
    format_session_detail,
    format_session_list,
)
from src.tool_registry import DEFAULT_TAG  # noqa: E402

DATASET_ID = "00000000-0000-0000-0000-0000000000d1"
OTHER_DATASET_ID = "00000000-0000-0000-0000-0000000000d2"
CALLER_ID = "00000000-0000-0000-0000-0000000000aa"
AGENT_ID = "00000000-0000-0000-0000-0000000000bb"
QA_ID = "11111111-2222-4333-8444-555555555555"


def text_of(result) -> str:
    return result[0].text


def session_record(**overrides) -> dict:
    record = {
        "session_id": "cursor_abc",
        "user_id": CALLER_ID,
        "dataset_id": DATASET_ID,
        "status": "running",
        "effective_status": "running",
        "started_at": "2026-12-14T09:00:00+00:00",
        "last_activity_at": "2026-12-14T09:30:00+00:00",
        "error_count": 0,
        "owned_by_caller": True,
        "qas": [],
        "traces": [],
    }
    record.update(overrides)
    return record


def old_server_record(**overrides) -> dict:
    """A session as a server older than ``owned_by_caller`` sends it."""
    record = session_record(**overrides)
    del record["owned_by_caller"]
    return record


class FakeSessionClient:
    """Records every client call the session tools make."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.turn_result = {
            "status": "session_stored",
            "qa_id": QA_ID,
            "dataset_name": "cursor_memory",
            "dataset_id": DATASET_ID,
        }
        self.feedback_result = {"updated": True, "error": None}
        self.page = {
            "sessions": [session_record()],
            "total": 1,
            "limit": 20,
            "offset": 0,
            "has_more": False,
        }
        # session id -> record; a missing key is a session that does not exist.
        self.sessions: dict[str, dict] = {}
        self.deleted = True
        self.datasets = [
            {"id": DATASET_ID, "name": "cursor_memory"},
            {"id": OTHER_DATASET_ID, "name": "research"},
        ]

    async def remember_turn(self, **kwargs):
        self.calls.append(("remember_turn", kwargs))
        return self.turn_result

    async def add_feedback(self, **kwargs):
        self.calls.append(("add_feedback", kwargs))
        return self.feedback_result

    async def list_sessions(self, **kwargs):
        self.calls.append(("list_sessions", kwargs))
        return self.page

    async def get_session(self, session_id, **kwargs):
        self.calls.append(("get_session", {"session_id": session_id, **kwargs}))
        return self.sessions.get(session_id)

    async def delete_session(self, session_id):
        self.calls.append(("delete_session", {"session_id": session_id}))
        return self.deleted

    async def list_datasets(self, **kwargs):
        self.calls.append(("list_datasets", kwargs))
        return self.datasets

    async def caller_user_id(self):
        return CALLER_ID

    async def improve(self, **kwargs):
        self.calls.append(("improve", kwargs))
        return {"status": "completed", "session_ids": kwargs.get("session_ids"), "stages": []}

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]

    def call(self, name: str) -> dict:
        return next(kwargs for called, kwargs in self.calls if called == name)


@pytest.fixture
def fake(monkeypatch):
    fake_client = FakeSessionClient()
    monkeypatch.setattr(server, "cognee_client", fake_client)
    monkeypatch.setattr(server, "_client_slug", lambda: "cursor")
    return fake_client


@pytest.fixture(autouse=True)
def restore_tool_mode():
    saved = list(server.mcp._transforms)
    yield
    server.mcp._transforms = saved


# --- the advertised surface ------------------------------------------------------


def test_the_per_turn_loop_is_pinned_and_the_rest_is_searchable():
    pinned = set(server.registry.names_with_tag(DEFAULT_TAG))
    assert {"create_session", "remember_turn", "improve"} <= pinned
    assert not {"add_feedback", "list_sessions", "get_session", "create_dataset"} & pinned
    assert set(server.registry.names_with_tag("session")) == {
        "create_session",
        "remember_turn",
        "add_feedback",
        "improve",
        "list_sessions",
        "get_session",
    }


@pytest.mark.asyncio
async def test_the_whole_loop_runs_over_the_protocol_in_default_mode(fake):
    """What an agent sees in tools/list (plus search for the rest) runs the loop."""
    server.apply_tool_mode("default")

    async with Client(server.mcp) as client:
        listed = {tool.name for tool in await client.list_tools()}
        assert {"create_session", "remember_turn", "improve"} <= listed
        assert "add_feedback" not in listed

        created = await client.call_tool("create_session", {})
        session_id = created.content[0].meta["cognee/session"]["session_id"]
        assert session_id.startswith("cursor_")
        assert "search_tools" in created.content[0].text  # how to reach add_feedback

        stored = await client.call_tool(
            "remember_turn",
            {"session_id": session_id, "question": "Which DB?", "answer": "Postgres."},
        )
        qa_id = stored.content[0].meta["cognee/session"]["qa_id"]
        fake.sessions[session_id] = session_record(session_id=session_id)

        found = await client.call_tool("search_tools", {"query": "rate an answer feedback"})
        assert "add_feedback" in found.content[0].text
        await client.call_tool(
            "call_tool",
            {
                "name": "add_feedback",
                "arguments": {"session_id": session_id, "qa_id": qa_id, "score": 5},
            },
        )
        improved = await client.call_tool(
            "improve", {"session_ids": session_id, "run_in_background": True}
        )

    assert [n for n in fake.names() if n not in ("get_session", "list_datasets")] == [
        "remember_turn",
        "add_feedback",
        "improve",
    ]
    assert fake.call("add_feedback") == {
        "session_id": session_id,
        "qa_id": QA_ID,
        "score": 5,
        "comment": None,
        "dataset_id": DATASET_ID,
    }
    assert fake.call("improve")["dataset_id"] == UUID(DATASET_ID)
    assert improved.content[0].text.startswith(f"Improve completed for dataset '{DATASET_ID}'.")


# --- create_session ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_session_mints_a_client_prefixed_id_without_calling_cognee(fake):
    first = await server.create_session()
    second = await server.create_session()

    ids = [r[0].meta["cognee/session"]["session_id"] for r in (first, second)]
    assert all(i.startswith("cursor_") and len(i) == len("cursor_") + 16 for i in ids)
    assert ids[0] != ids[1]
    assert first[0].meta["cognee/session"]["dataset_name"] == "cursor_memory"
    text = text_of(first)
    assert f"session_id='{ids[0]}'" in text
    assert f"improve(session_ids='{ids[0]}', run_in_background=True)" in text
    assert "recall(query) without session_id" in text
    assert fake.calls == []


@pytest.mark.asyncio
async def test_create_session_without_a_client_name(monkeypatch):
    monkeypatch.setattr(server, "_client_slug", lambda: None)
    result = await server.create_session()
    assert result[0].meta["cognee/session"]["session_id"].startswith("mcp_")
    assert result[0].meta["cognee/session"]["dataset_name"] == "main_dataset"


@pytest.mark.asyncio
async def test_create_session_takes_the_name_the_client_sent_at_initialize():
    from mcp.types import Implementation

    server.apply_tool_mode("all")
    async with Client(
        server.mcp, client_info=Implementation(name="Cursor VSCode", version="1.0")
    ) as client:
        result = await client.call_tool("create_session", {})

    meta = result.content[0].meta["cognee/session"]
    assert meta["session_id"].startswith("cursor_vscode_")
    assert meta["dataset_name"] == "cursor_vscode_memory"
    # No search transform in "all" mode, so no hint about search_tools.
    assert "search_tools" not in result.content[0].text


# --- remember_turn -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_remember_turn_starts_a_new_session_in_the_default_dataset(fake):
    result = await server.remember_turn(
        session_id=" cursor_abc ",
        question="Which database do we use?",
        answer="Postgres, through Neon.",
        context="infra notes",
        node_set=["project-x"],
    )

    assert fake.calls == [
        ("get_session", {"session_id": "cursor_abc", "last_n": 0}),
        (
            "remember_turn",
            {
                "session_id": "cursor_abc",
                "question": "Which database do we use?",
                "answer": "Postgres, through Neon.",
                "context": "infra notes",
                "dataset_name": "cursor_memory",
                "dataset_id": None,
                "node_set": ["project-x"],
            },
        ),
    ]
    text = text_of(result)
    assert f"qa_id={QA_ID}" in text
    assert f"add_feedback(session_id='cursor_abc', qa_id='{QA_ID}'" in text
    assert result[0].meta["cognee/session"] == {
        "session_id": "cursor_abc",
        "qa_id": QA_ID,
        "dataset_name": "cursor_memory",
        "dataset_id": DATASET_ID,
    }


@pytest.mark.asyncio
async def test_remember_turn_adds_to_a_bound_session_in_its_own_dataset(fake):
    """A session continued from elsewhere, or bound by a recall, keeps its dataset
    in every mode, because the binding is read before the write."""
    fake.sessions["claude_xyz"] = session_record(
        session_id="claude_xyz", dataset_id=OTHER_DATASET_ID
    )

    result = await server.remember_turn(session_id="claude_xyz", question="q", answer="a")

    write = fake.call("remember_turn")
    assert write["dataset_id"] == OTHER_DATASET_ID
    assert write["dataset_name"] is None
    assert text_of(result).startswith("Stored the turn")


@pytest.mark.asyncio
async def test_remember_turn_uses_shared_uuid_and_refuses_to_move_a_session(fake):
    args = {"session_id": "s", "question": "q", "answer": "a"}
    await server.remember_turn(**args, dataset_id=OTHER_DATASET_ID)
    assert fake.call("remember_turn")["dataset_id"] == OTHER_DATASET_ID
    assert fake.call("remember_turn")["dataset_name"] is None

    fake.calls.clear()
    fake.sessions["s"] = session_record(session_id="s", dataset_id=OTHER_DATASET_ID)
    result = await server.remember_turn(**args, dataset_id=DATASET_ID)
    assert "belongs to dataset" in text_of(result)
    assert "remember_turn" not in fake.names()


@pytest.mark.asyncio
async def test_remember_turn_refuses_a_dataset_the_session_does_not_belong_to(fake):
    fake.sessions["s"] = session_record(session_id="s", dataset_id=OTHER_DATASET_ID)

    text = text_of(
        await server.remember_turn(session_id="s", question="q", answer="a", dataset_id=DATASET_ID)
    )

    assert text.startswith(f"Error: session 's' belongs to dataset {OTHER_DATASET_ID}")
    assert "remember_turn" not in fake.names()

    await server.remember_turn(
        session_id="s", question="q", answer="a", dataset_id=OTHER_DATASET_ID
    )
    assert fake.call("remember_turn")["dataset_id"] == OTHER_DATASET_ID


@pytest.mark.asyncio
async def test_remember_turn_never_forks_another_identitys_session(fake):
    """Writes only reach the caller's own (session, user) row: writing to an agent's
    session would silently start a second session with the same id."""
    fake.sessions["claude_host1"] = session_record(
        session_id="claude_host1", user_id=AGENT_ID, owned_by_caller=False
    )

    text = text_of(await server.remember_turn(session_id="claude_host1", question="q", answer="a"))

    assert text.startswith("Error: Session 'claude_host1' belongs to another user or agent")
    assert "not continued from here" in text and "create_session" in text
    assert fake.names() == ["get_session"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"session_id": "  ", "question": "q", "answer": "a"}, "'session_id' is empty"),
        ({"session_id": "a/b", "question": "q", "answer": "a"}, "cannot contain '/'"),
        ({"session_id": "s", "question": " ", "answer": "a"}, "question"),
        ({"session_id": "s", "question": "q", "answer": ""}, "answer"),
    ],
)
async def test_remember_turn_refuses_an_incomplete_turn(fake, arguments, message):
    text = text_of(await server.remember_turn(**arguments))
    assert text.startswith("Error:") and message in text
    assert fake.calls == []


@pytest.mark.asyncio
async def test_remember_turn_reports_an_errored_write_and_a_failing_server(fake):
    fake.turn_result = {"status": "errored", "qa_id": None, "error": "cache down"}
    text = text_of(await server.remember_turn(session_id="s", question="q", answer="a"))
    assert text == "Error: Remember turn failed: cache down"

    async def refuse(**kwargs):
        raise RuntimeError("Session 's' is bound to dataset 'x', not 'y'")

    fake.remember_turn = refuse
    text = text_of(await server.remember_turn(session_id="s", question="q", answer="a"))
    assert text.startswith("Error: Remember turn failed: Session 's' is bound")


# --- add_feedback ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_add_feedback_rates_an_answer_of_the_callers_session(fake):
    fake.sessions["s"] = session_record(session_id="s")

    result = await server.add_feedback(
        session_id="s", qa_id=f" {QA_ID} ", score=2, comment="missed the point"
    )

    assert fake.call("add_feedback") == {
        "session_id": "s",
        "qa_id": QA_ID,
        "score": 2,
        "comment": "missed the point",
        "dataset_id": DATASET_ID,
    }
    text = text_of(result)
    assert text.startswith(f"Saved feedback 2/5 on answer {QA_ID}")
    assert "Add a comment" not in text

    assert "Add a comment next time" in text_of(
        await server.add_feedback(session_id="s", qa_id=QA_ID, score=5)
    )


@pytest.mark.asyncio
async def test_add_feedback_refuses_unknown_and_foreign_sessions_before_writing(fake):
    text = text_of(await server.add_feedback(session_id="nope", qa_id=QA_ID, score=5))
    assert text == "Error: no session 'nope'; nothing was saved."

    fake.sessions["agent"] = session_record(user_id=AGENT_ID, owned_by_caller=False)
    text = text_of(await server.add_feedback(session_id="agent", qa_id=QA_ID, score=5))
    assert "belongs to another user or agent" in text and "not rated from here" in text

    assert "add_feedback" not in fake.names()


@pytest.mark.asyncio
@pytest.mark.parametrize("score", [0, 6, True, 4.5])
async def test_add_feedback_takes_a_whole_score_from_one_to_five(fake, score):
    text = text_of(await server.add_feedback(session_id="s", qa_id=QA_ID, score=score))
    assert text == "Error: 'score' must be a whole number from 1 to 5."
    assert fake.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("score", [True, 0, 6, "5"])
async def test_add_feedback_schema_refuses_a_boolean_or_out_of_range_score(fake, score):
    """Over the protocol FastMCP validates first: in lax mode `true` would arrive as 1."""
    fake.sessions["s"] = session_record(session_id="s")
    server.apply_tool_mode("all")

    async with Client(server.mcp) as client:
        result = await client.call_tool(
            "add_feedback",
            {"session_id": "s", "qa_id": QA_ID, "score": score},
            raise_on_error=False,
        )

    assert result.is_error
    assert fake.calls == []


@pytest.mark.asyncio
async def test_add_feedback_says_when_there_is_no_such_answer(fake):
    fake.sessions["s"] = session_record(session_id="s")
    fake.feedback_result = {"updated": False, "error": "add_feedback: QA x not found"}
    text = text_of(await server.add_feedback(session_id="s", qa_id=QA_ID, score=5))
    assert text.startswith(f"Error: session 's' has no answer with qa_id '{QA_ID}'")
    assert "nothing was saved" in text


# --- improve over sessions -----------------------------------------------------------


@pytest.mark.asyncio
async def test_improve_runs_in_the_dataset_the_sessions_belong_to(fake):
    fake.sessions["s1"] = session_record(session_id="s1", dataset_id=OTHER_DATASET_ID)
    fake.sessions["s2"] = session_record(session_id="s2", dataset_id=OTHER_DATASET_ID)

    text = text_of(await server.improve(session_ids="s1, s2, never_stored"))

    call = fake.call("improve")
    assert call["dataset_id"] == UUID(OTHER_DATASET_ID)
    assert call["session_ids"] == ["s1", "s2", "never_stored"]
    assert text.startswith(f"Improve completed for dataset '{OTHER_DATASET_ID}'.")


@pytest.mark.asyncio
async def test_improve_uses_the_default_only_for_unbound_sessions_without_an_id(fake):
    await server.improve(session_ids="new_session")
    assert fake.call("improve")["dataset_id"] is None
    assert fake.call("improve")["dataset_name"] == "cursor_memory"

    fake.calls.clear()
    fake.sessions["s1"] = session_record(session_id="s1", dataset_id=OTHER_DATASET_ID)
    await server.improve(session_ids="s1", dataset_id=OTHER_DATASET_ID)
    assert str(fake.call("improve")["dataset_id"]) == OTHER_DATASET_ID
    assert fake.call("improve")["dataset_name"] is None


@pytest.mark.asyncio
async def test_improve_refuses_foreign_or_mixed_sessions(fake):
    fake.sessions["mine"] = session_record(session_id="mine", dataset_id=DATASET_ID)
    fake.sessions["other"] = session_record(session_id="other", dataset_id=OTHER_DATASET_ID)
    fake.sessions["agent"] = session_record(user_id=AGENT_ID, owned_by_caller=False)

    mismatch = text_of(await server.improve(session_ids="mine", dataset_id=OTHER_DATASET_ID))
    assert f"belong to dataset {DATASET_ID}" in mismatch
    mixed = text_of(await server.improve(session_ids="mine,other"))
    assert mixed.startswith("Error: these sessions belong to different datasets")

    foreign = text_of(await server.improve(session_ids="agent"))
    assert "belongs to another user or agent" in foreign and "not improved" in foreign

    assert "improve" not in fake.names()


# --- list_sessions / get_session ---------------------------------------------------


@pytest.mark.asyncio
async def test_list_sessions_forwards_the_filters_and_marks_read_only_sessions(fake):
    fake.page["sessions"].append(
        session_record(session_id="claude_host1", user_id=AGENT_ID, owned_by_caller=False)
    )

    text = text_of(
        await server.list_sessions(time_range="30d", status="running", limit=5, offset=10)
    )

    assert fake.calls[0] == (
        "list_sessions",
        {"time_range": "30d", "status": "running", "limit": 5, "offset": 10},
    )
    lines = text.splitlines()
    mine = next(line for line in lines if line.startswith("- cursor_abc:"))
    agents = next(line for line in lines if line.startswith("- claude_host1:"))
    assert f"dataset 'cursor_memory' ({DATASET_ID})" in mine and "read-only" not in mine
    assert "read-only: another user's or agent's session" in agents


@pytest.mark.asyncio
async def test_list_sessions_shows_ids_when_dataset_names_are_unavailable(fake):
    async def broken(**kwargs):
        raise RuntimeError("datasets endpoint down")

    fake.list_datasets = broken
    text = text_of(await server.list_sessions())
    assert f"dataset {DATASET_ID}" in text


@pytest.mark.asyncio
@pytest.mark.parametrize("limit, offset", [(0, 0), (101, 0), (20, -1)])
async def test_list_sessions_validates_the_page(fake, limit, offset):
    assert text_of(await server.list_sessions(limit=limit, offset=offset)).startswith("Error:")
    assert fake.calls == []


@pytest.mark.asyncio
async def test_get_session_renders_turns_with_their_qa_ids(fake):
    fake.sessions["cursor_abc"] = session_record(
        label="Which database?",
        msg_count=2,
        tool_calls=1,
        qas=[
            {
                "qa_id": QA_ID,
                "question": "Which database?",
                "answer": "Postgres.",
                "time": "2026-12-14T09:10:00+00:00",
                "feedback_score": 5,
                "feedback_text": "spot on",
            }
        ],
        traces=[{"origin_function": "Bash", "status": "error", "error_message": "exit 1"}],
    )

    text = text_of(await server.get_session(session_id="cursor_abc", last_n=5))

    assert fake.calls[0] == ("get_session", {"session_id": "cursor_abc", "last_n": 5})
    assert text.splitlines()[0].startswith(
        "Session 'cursor_abc': running · dataset 'cursor_memory'"
    )
    assert "2 turns, 1 tool calls" in text
    assert f'1. qa_id={QA_ID} · 2026-12-14 09:10 UTC · feedback 5/5 "spot on"' in text
    assert "   Q: Which database?" in text and "   A: Postgres." in text
    assert "- Bash: error error: exit 1" in text
    assert "Read-only" not in text


@pytest.mark.asyncio
async def test_get_session_marks_another_identitys_session_read_only(fake):
    fake.sessions["claude_host1"] = session_record(
        session_id="claude_host1", user_id=AGENT_ID, owned_by_caller=False
    )
    text = text_of(await server.get_session(session_id="claude_host1"))
    assert text.splitlines()[1].startswith("Read-only: this session belongs to another")


@pytest.mark.asyncio
async def test_get_session_says_when_the_session_does_not_exist(fake):
    text = text_of(await server.get_session(session_id="nope"))
    assert text.startswith("No session 'nope'.")


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id, last_n", [("", 10), ("a/b", 10), ("s", 0), ("s", 21)])
async def test_get_session_validates_its_arguments(fake, session_id, last_n):
    assert text_of(await server.get_session(session_id=session_id, last_n=last_n)).startswith(
        "Error:"
    )
    assert fake.calls == []


# --- forget(session_id) / list_datasets ----------------------------------------------


@pytest.mark.asyncio
async def test_forget_deletes_one_of_the_callers_sessions(fake):
    fake.sessions["cursor_abc"] = session_record()
    text = text_of(await server.forget(session_id="cursor_abc"))
    assert fake.names() == ["get_session", "delete_session"]
    assert text.startswith("Session 'cursor_abc' deleted")

    fake.deleted = False
    assert "was not found; nothing was deleted" in text_of(await server.forget(session_id="x"))


@pytest.mark.asyncio
async def test_forget_does_not_claim_to_delete_another_identitys_session(fake):
    fake.sessions["claude_host1"] = session_record(user_id=AGENT_ID, owned_by_caller=False)
    text = text_of(await server.forget(session_id="claude_host1"))
    assert "belongs to another user or agent" in text and "not deleted from here" in text
    assert "delete_session" not in fake.names()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra", [{"dataset_id": DATASET_ID}, {"everything": True}, {"clean_history": True}]
)
async def test_forget_takes_a_session_id_alone(fake, extra):
    text = text_of(await server.forget(session_id="s", **extra))
    assert text.startswith("Error: pass 'session_id' alone")
    assert fake.calls == []


@pytest.mark.asyncio
async def test_list_datasets_lists_names_and_ids(fake):
    fake.datasets = [
        {"id": OTHER_DATASET_ID, "name": "research", "created_at": "2026-12-01T08:00:00+00:00"},
        {"id": DATASET_ID, "name": "cursor_memory"},
    ]
    text = text_of(await server.list_datasets())
    assert text.splitlines()[:3] == [
        "2 datasets you can read:",
        f"- cursor_memory (id {DATASET_ID}), ownership unknown",
        f"- research (id {OTHER_DATASET_ID}), ownership unknown, created 2026-12-01 08:00 UTC",
    ]


@pytest.mark.asyncio
async def test_shared_dataset_is_discoverable_over_mcp_with_an_owned_namesake(monkeypatch):
    """An agent can look up a shared dataset, read it and write to that same UUID."""
    sent = []

    def handler(request):
        if response := me(request):
            return response
        if request.url.path == "/api/v1/datasets/":
            return httpx.Response(
                200,
                json=[
                    {"name": "notes", "id": DATASET_ID, "ownerId": CALLER_ID},
                    {"name": "notes", "id": OTHER_DATASET_ID, "ownerId": AGENT_ID},
                ],
            )
        sent.append(request)
        if request.url.path == "/api/v1/recall":
            return httpx.Response(200, json=[{"text": "shared note"}])
        return httpx.Response(200, json={"status": "completed"})

    backend = api_client(handler)
    monkeypatch.setattr(server, "cognee_client", backend)
    server.apply_tool_mode("default")
    try:
        async with Client(server.mcp) as client:
            assert "list_datasets" in {tool.name for tool in await client.list_tools()}
            listed = await client.call_tool("list_datasets", {})
            text = listed.content[0].text
            assert f"notes (id {DATASET_ID}), owned by you" in text
            assert f"notes (id {OTHER_DATASET_ID}), shared with you" in text
            assert AGENT_ID not in text and CALLER_ID not in text
            assert "dataset_ids with recall" in text and "dataset_id with remember" in text
            await client.call_tool("recall", {"query": "note", "dataset_ids": OTHER_DATASET_ID})
            await client.call_tool("remember", {"data": "note", "dataset_id": OTHER_DATASET_ID})
    finally:
        await backend.close()

    read, write = sent
    assert body(read)["dataset_ids"] == [OTHER_DATASET_ID]
    assert "datasets" not in body(read)
    assert OTHER_DATASET_ID.encode() in write.content and b"datasetName" not in write.content


def test_unknown_caller_does_not_label_other_datasets_as_shared():
    text = format_dataset_list([{"id": DATASET_ID, "name": "notes", "owner_id": AGENT_ID}])
    assert "ownership unknown" in text
    assert "shared with you" not in text


@pytest.mark.asyncio
async def test_sdk_dataset_list_preserves_ownership(monkeypatch):
    datasets = SimpleNamespace(
        list_datasets=AsyncMock(
            return_value=[
                SimpleNamespace(
                    id=UUID(DATASET_ID), name="notes", owner_id=UUID(CALLER_ID), created_at=None
                ),
                SimpleNamespace(
                    id=UUID(OTHER_DATASET_ID),
                    name="notes",
                    owner_id=UUID(AGENT_ID),
                    created_at=None,
                ),
            ]
        )
    )
    backend = local_client(datasets=datasets)
    backend.caller_user_id = AsyncMock(return_value=CALLER_ID)
    monkeypatch.setattr(server, "cognee_client", backend)
    text = text_of(await server.list_datasets())
    assert f"(id {DATASET_ID}), owned by you" in text
    assert f"(id {OTHER_DATASET_ID}), shared with you" in text
    assert "created None" not in text


@pytest.mark.asyncio
async def test_session_tools_report_client_failures(fake):
    async def boom(*args, **kwargs):
        raise RuntimeError("tenant unreachable")

    for name in ("get_session", "list_sessions", "list_datasets"):
        setattr(fake, name, boom)
    results = [
        await server.add_feedback(session_id="s", qa_id=QA_ID, score=3),
        await server.remember_turn(session_id="s", question="q", answer="a"),
        await server.list_sessions(),
        await server.get_session(session_id="s"),
        await server.list_datasets(),
        await server.forget(session_id="s"),
    ]
    for result in results:
        assert text_of(result).startswith("Error:") and "tenant unreachable" in text_of(result)


# --- a session whose owner is unknown, and a dataset that cannot be checked -----------


@pytest.mark.asyncio
async def test_writes_are_refused_when_the_sessions_owner_is_unknown(fake):
    """An older server with no /users/me cannot say whose the session is. A write
    then is refused, not let through: it could fork another identity's session."""
    fake.sessions["s"] = session_record(session_id="s", owned_by_caller=None)

    results = [
        await server.remember_turn(session_id="s", question="q", answer="a"),
        await server.add_feedback(session_id="s", qa_id=QA_ID, score=5),
        await server.forget(session_id="s"),
        await server.improve(session_ids="s"),
    ]

    for result in results:
        text = text_of(result)
        assert text.startswith("Error: Session 's' exists, but the server did not say whose")
    assert set(fake.names()) == {"get_session"}


@pytest.mark.asyncio
async def test_remember_turn_checks_the_bound_uuid_without_a_name_lookup(fake):
    fake.sessions["s"] = session_record(session_id="s", dataset_id=OTHER_DATASET_ID)
    fake.datasets = []
    text = text_of(
        await server.remember_turn(session_id="s", question="q", answer="a", dataset_id=DATASET_ID)
    )
    assert f"belongs to dataset {OTHER_DATASET_ID}" in text
    assert fake.names() == ["get_session"]


@pytest.mark.asyncio
async def test_improve_looks_its_sessions_up_concurrently(fake):
    """Every lookup is in flight before any of them answers."""
    ids = ["s1", "s2", "s3"]
    in_flight = []
    all_started = asyncio.Event()

    async def lookup(session_id, **kwargs):
        in_flight.append(session_id)
        if len(in_flight) == len(ids):
            all_started.set()
        await asyncio.wait_for(all_started.wait(), timeout=5)
        return session_record(session_id=session_id)

    fake.get_session = lookup
    await server.improve(session_ids=",".join(ids))

    assert sorted(in_flight) == ids
    assert fake.call("improve")["dataset_id"] == UUID(DATASET_ID)


# --- formatters ----------------------------------------------------------------------


def test_format_session_list_pages_and_empty_states():
    page = {
        "sessions": [session_record(agent_id="agent-1", error_count=2)],
        "total": 41,
        "offset": 20,
        "has_more": True,
    }
    text = format_session_list(page, {}, "7d")
    assert text.splitlines()[0] == (
        "Sessions 21-21 of 41 active in the last 7 days, latest activity first:"
    )
    assert "agent agent-1 · 2 errors" in text
    assert text.splitlines()[-1] == "More sessions: call list_sessions with offset=21."

    assert format_session_list({"sessions": []}, {}, "24h") == (
        "No sessions active in the last 24 hours. Pass time_range='all' to list older ones."
    )
    assert format_session_list({"sessions": [], "offset": 40}, {}, "all") == (
        "No more sessions active at any time."
    )


def test_format_session_detail_clips_long_text_and_handles_an_unbound_session():
    record = session_record(
        dataset_id=None, qas=[{"qa_id": "q1", "question": "x" * 1000, "answer": "y"}]
    )
    text = format_session_detail(record, {})
    assert "dataset no dataset yet" in text
    question_line = next(line for line in text.splitlines() if line.startswith("   Q: "))
    assert len(question_line) == len("   Q: ") + 400 and question_line.endswith("…")

    assert "No question/answer turns stored yet." in format_session_detail(session_record(), {})


def test_format_dataset_list_when_there_are_none():
    assert format_dataset_list([]).startswith("No datasets yet.")


# --- CogneeClient, API mode ----------------------------------------------------------


def api_client(handler) -> CogneeClient:
    client = CogneeClient.__new__(CogneeClient)
    client.api_url = "http://cognee.local"
    client.api_token = "token"
    client.api_auth_scheme = None
    client.use_api = True
    client.tenant_id = None
    client._entry_node_set_supported = None
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


def body(request: httpx.Request) -> dict:
    return json.loads(request.content.decode())


def me(request: httpx.Request) -> httpx.Response | None:
    if request.url.path == "/api/v1/users/me":
        return httpx.Response(200, json={"id": CALLER_ID, "email": "x@example.com"})
    return None


@pytest.mark.asyncio
async def test_api_remember_turn_posts_a_qa_entry():
    requests = []

    async def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "status": "session_stored",
                "dataset_name": "ds",
                "dataset_id": DATASET_ID,
                "session_ids": ["s"],
                "entry_type": "qa",
                "entry_id": QA_ID,
            },
        )

    client = api_client(handler)
    result = await client.remember_turn(
        session_id="s", question="q", answer="a", context="c", dataset_name="ds"
    )
    await client.remember_turn(session_id="s", question="q", answer="a", dataset_id=DATASET_ID)
    with pytest.raises(ValueError, match="not both"):
        await client.remember_turn(
            session_id="s", question="q", answer="a", dataset_name="ds", dataset_id=DATASET_ID
        )
    await client.close()

    assert requests[0].method == "POST" and requests[0].url.path == "/api/v1/remember/entry"
    assert requests[0].headers["Authorization"] == "Bearer token"
    assert body(requests[0]) == {
        "entry": {"type": "qa", "question": "q", "answer": "a", "context": "c"},
        "dataset_name": "ds",
        "session_id": "s",
    }
    assert body(requests[1])["dataset_id"] == DATASET_ID
    assert "dataset_name" not in body(requests[1])
    assert result == {
        "status": "session_stored",
        "qa_id": QA_ID,
        "dataset_name": "ds",
        "dataset_id": DATASET_ID,
        "session_id": "s",
        "error": None,
    }


@pytest.mark.asyncio
async def test_api_remember_turn_tags_the_session_only_on_a_server_that_keeps_node_sets():
    requests = []
    takes_node_set = {"value": True}

    async def handler(request):
        requests.append(request)
        if request.url.path == "/openapi.json":
            properties = {"node_set": {}} if takes_node_set["value"] else {}
            return httpx.Response(
                200, json={"components": {"schemas": {"QAEntry": {"properties": properties}}}}
            )
        return httpx.Response(200, json={"status": "session_stored", "entry_id": QA_ID})

    client = api_client(handler)
    await client.remember_turn(session_id="s", question="q", answer="a", node_set=["p"])
    assert body(requests[-1])["entry"]["node_set"] == ["p"]

    old = api_client(handler)
    takes_node_set["value"] = False
    with pytest.raises(ValueError, match="node_set"):
        await old.remember_turn(session_id="s", question="q", answer="a", node_set=["p"])
    await client.close()
    await old.close()


@pytest.mark.asyncio
async def test_api_errors_are_http_status_errors_carrying_the_servers_reason():
    """An httpx.HTTPStatusError, as raise_for_status() raises: the hosted server resets
    a user's stale tenant on those."""

    async def handler(request):
        return httpx.Response(409, json={"error": "session_node_set_conflict: start a new session"})

    client = api_client(handler)
    with pytest.raises(httpx.HTTPStatusError) as raised:
        await client.remember_turn(session_id="s", question="q", answer="a")
    await client.close()

    assert isinstance(raised.value, CogneeRequestError)
    assert raised.value.status_code == 409 == raised.value.response.status_code
    assert str(raised.value) == (
        "Storing the session entry failed (HTTP 409): "
        "session_node_set_conflict: start a new session"
    )


@pytest.mark.asyncio
async def test_api_validation_errors_are_rendered_on_one_line():
    async def handler(request):
        return httpx.Response(
            422, json={"detail": [{"loc": ["query", "limit"], "msg": "too large"}]}
        )

    client = api_client(handler)
    with pytest.raises(CogneeRequestError) as raised:
        await client.list_sessions(limit=5)
    await client.close()
    assert '"msg": "too large"' in str(raised.value) and "\n" not in str(raised.value)


@pytest.mark.asyncio
async def test_api_get_session_takes_ownership_from_the_server():
    """A server that says whose the session is needs no /users/me lookup."""
    requests = []

    async def handler(request):
        requests.append(request)
        return httpx.Response(200, json=session_record(user_id=AGENT_ID, owned_by_caller=False))

    client = api_client(handler)
    assert (await client.get_session("s"))["owned_by_caller"] is False
    await client.close()

    assert [r.url.path for r in requests] == ["/api/v1/sessions/s"]


@pytest.mark.asyncio
async def test_api_the_lookup_before_a_write_asks_for_the_record_only():
    """last_n=0 is the write tools' lookup: the server must not read the turns."""
    requests = []

    async def handler(request):
        requests.append(request)
        return httpx.Response(200, json=session_record())

    client = api_client(handler)
    await client.get_session("s", last_n=0)
    await client.get_session("s", last_n=3)
    await client.close()

    assert dict(requests[0].url.params) == {"include_entries": "false"}
    assert dict(requests[1].url.params) == {}


@pytest.mark.asyncio
async def test_api_get_session_marks_ownership_with_one_users_me_lookup_on_an_older_server():
    requests = []
    owner = {"value": CALLER_ID}

    async def handler(request):
        requests.append(request)
        return me(request) or httpx.Response(200, json=old_server_record(user_id=owner["value"]))

    client = api_client(handler)
    assert (await client.get_session("s"))["owned_by_caller"] is True
    owner["value"] = AGENT_ID
    assert (await client.get_session("s"))["owned_by_caller"] is False
    await client.close()

    assert [r.url.path for r in requests].count("/api/v1/users/me") == 1


@pytest.mark.asyncio
async def test_shared_api_client_marks_session_ownership_for_each_caller():
    async def handler(request):
        assert request.url.path == "/api/v1/sessions/s"
        return httpx.Response(200, json=old_server_record(user_id=CALLER_ID))

    client = api_client(handler)
    for user_id in (CALLER_ID, AGENT_ID):
        token = AccessToken(token="key", client_id="cognee-api", subject=user_id, scopes=[])
        reset = caller._caller_token.set(token)
        try:
            record = await client.get_session("s")
            assert record["owned_by_caller"] is (user_id == CALLER_ID)
        finally:
            caller._caller_token.reset(reset)
    await client.close()


@pytest.mark.asyncio
async def test_api_ownership_is_unknown_when_the_caller_cannot_be_told():
    async def handler(request):
        if request.url.path == "/api/v1/users/me":
            return httpx.Response(500, json={"detail": "boom"})
        return httpx.Response(200, json=old_server_record())

    client = api_client(handler)
    assert (await client.get_session("s"))["owned_by_caller"] is None
    await client.close()


@pytest.mark.asyncio
async def test_api_add_feedback_posts_a_feedback_entry_without_a_lookup_of_its_own():
    """The tool has already looked the session up; the client only writes."""
    requests = []
    answer = {"json": {"status": "session_stored", "entry_id": QA_ID}}

    async def handler(request):
        requests.append(request)
        return httpx.Response(200, json=answer["json"])

    client = api_client(handler)
    result = await client.add_feedback(
        session_id="s 1", qa_id=QA_ID, score=1, dataset_id=DATASET_ID
    )
    assert [(r.method, r.url.path) for r in requests] == [("POST", "/api/v1/remember/entry")]
    assert body(requests[0]) == {
        "entry": {"type": "feedback", "qa_id": QA_ID, "feedback_text": "", "feedback_score": 1},
        "session_id": "s 1",
        "dataset_id": DATASET_ID,
    }
    assert result == {"updated": True, "error": None}

    await client.add_feedback(session_id="s", qa_id=QA_ID, score=4, comment="good")
    assert "dataset_id" not in body(requests[-1])
    assert body(requests[-1])["entry"]["feedback_text"] == "good"

    answer["json"] = {"status": "errored", "error": f"add_feedback: QA {QA_ID} not found"}
    result = await client.add_feedback(session_id="s", qa_id=QA_ID, score=5, comment="great")
    await client.close()
    assert result == {"updated": False, "error": f"add_feedback: QA {QA_ID} not found"}


@pytest.mark.asyncio
async def test_api_list_sessions_sends_the_filters_and_marks_ownership():
    requests = []
    page = {
        "sessions": [session_record(), session_record(session_id="agent_s", user_id=AGENT_ID)],
        "total": 2,
        "limit": 5,
        "offset": 0,
        "has_more": False,
    }

    async def handler(request):
        requests.append(request)
        return me(request) or httpx.Response(200, json=json.loads(json.dumps(page)))

    client = api_client(handler)
    result = await client.list_sessions(time_range="24h", status="failed", limit=5)
    await client.list_sessions()
    await client.close()

    listings = [r for r in requests if r.url.path == "/api/v1/sessions"]
    assert dict(listings[0].url.params) == {
        "range": "24h",
        "limit": "5",
        "offset": "0",
        "status": "failed",
    }
    assert [s["owned_by_caller"] for s in result["sessions"]] == [True, False]
    assert "status" not in listings[1].url.params


@pytest.mark.asyncio
async def test_api_get_session_trims_to_last_n_and_maps_a_missing_session_to_none():
    record = session_record(qas=[{"qa_id": str(i)} for i in range(20)], traces=[{"x": 1}] * 3)
    status = {"code": 200}

    async def handler(request):
        if response := me(request):
            return response
        if status["code"] == 404:
            return httpx.Response(404, json={"detail": "session not found"})
        return httpx.Response(200, json=record)

    client = api_client(handler)
    got = await client.get_session("s", last_n=2)
    assert [qa["qa_id"] for qa in got["qas"]] == ["18", "19"]
    assert len(got["traces"]) == 2
    assert (await client.get_session("s", last_n=0))["qas"] == []

    status["code"] = 404
    assert await client.get_session("s") is None
    await client.close()


@pytest.mark.asyncio
async def test_api_a_gateway_404_is_an_error_not_a_missing_session():
    """A tenant that is gone answers 404 from the gateway with an empty body: that
    must raise (so the hosted server can reset the tenant), never read as "none"."""

    async def handler(request):
        return httpx.Response(404, content=b"")

    client = api_client(handler)
    for call in (
        client.get_session("s"),
        client.delete_session("s"),
        client.add_feedback(session_id="s", qa_id=QA_ID, score=5),
    ):
        with pytest.raises(CogneeRequestError) as raised:
            await call
        assert raised.value.status_code == 404
    await client.close()


@pytest.mark.asyncio
async def test_api_session_calls_name_a_server_without_the_sessions_api():
    async def handler(request):
        return httpx.Response(404, json={"detail": "Not Found"})

    client = api_client(handler)
    for call in (
        client.list_sessions(),
        client.get_session("s"),
        client.delete_session("s"),
    ):
        with pytest.raises(CogneeRequestError, match="update it"):
            await call
    await client.close()


@pytest.mark.asyncio
async def test_api_delete_session():
    answers = iter(
        [
            httpx.Response(200, json={"session_id": "s", "deleted": True}),
            httpx.Response(404, json={"detail": "session not found"}),
            httpx.Response(422, json={"detail": "Session memory is disabled (CACHING=false)"}),
        ]
    )
    requests = []

    async def handler(request):
        requests.append(request)
        return next(answers)

    client = api_client(handler)
    assert await client.delete_session("s") is True
    assert await client.delete_session("s") is False
    with pytest.raises(CogneeRequestError, match="CACHING=false"):
        await client.delete_session("s")
    await client.close()
    assert {(r.method, r.url.path) for r in requests} == {("DELETE", "/api/v1/sessions/s")}


@pytest.mark.asyncio
async def test_api_session_calls_use_the_tenant_api_key_headers():
    requests = []

    async def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"sessions": [], "total": 0})

    client = api_client(handler)
    client.api_url = "https://tenant-11111111-1111-4111-8111-111111111111.aws.cognee.ai"
    client.tenant_id = "11111111-1111-4111-8111-111111111111"
    await client.list_sessions()
    await client.close()

    assert requests[0].headers["X-Api-Key"] == "token"
    assert requests[0].headers["X-Tenant-Id"] == "11111111-1111-4111-8111-111111111111"


# --- CogneeClient, direct mode ---------------------------------------------------------


def local_client(**cognee_attributes) -> CogneeClient:
    client = CogneeClient.__new__(CogneeClient)
    client.use_api = False
    client.cognee = SimpleNamespace(**cognee_attributes)
    return client


def serve_state():
    # By module path: the package `cognee.api.v1` exports a `serve` function that
    # shadows the subpackage as an attribute, so `import ....serve.state` fails.
    return importlib.import_module("cognee.api.v1.serve.state")


@pytest.fixture
def no_serve(monkeypatch):
    monkeypatch.setattr(serve_state(), "get_remote_client", lambda: None)


@pytest.fixture(params=["stdio", "signed-in"])
def local_user(monkeypatch, request):
    import cognee.modules.users.methods as users
    import cognee.modules.users.permissions.methods as permissions

    user = SimpleNamespace(id=UUID(CALLER_ID))
    monkeypatch.setattr(
        users, "get_visible_user_ids", AsyncMock(return_value=[user.id, UUID(AGENT_ID)])
    )
    monkeypatch.setattr(
        permissions, "get_permitted_dataset_ids", AsyncMock(return_value=[UUID(DATASET_ID)])
    )
    if request.param == "stdio":
        monkeypatch.setattr(users, "get_default_user", AsyncMock(return_value=user))
        yield user
        return

    async def get_user(user_id):
        assert user_id == user.id
        return user

    monkeypatch.setattr(users, "get_user", get_user)
    monkeypatch.setattr(users, "get_default_user", AsyncMock(side_effect=AssertionError))
    token = AccessToken(token="key", client_id="mcp", subject=CALLER_ID, scopes=[])
    reset = caller._caller_token.set(token)
    try:
        yield user
    finally:
        caller._caller_token.reset(reset)


@pytest.mark.asyncio
async def test_local_remember_turn_remembers_a_qa_entry(no_serve):
    from cognee.memory import QAEntry

    remembered = SimpleNamespace(
        to_dict=lambda: {
            "status": "session_stored",
            "dataset_name": "ds",
            "dataset_id": DATASET_ID,
            "entry_type": "qa",
            "entry_id": QA_ID,
        }
    )
    client = local_client(remember=AsyncMock(return_value=remembered))

    result = await client.remember_turn(
        session_id="s", question="q", answer="a", dataset_name="ds", node_set=["p"]
    )
    await client.remember_turn(session_id="s", question="q", answer="a", dataset_id=DATASET_ID)
    with pytest.raises(ValueError, match="not both"):
        await client.remember_turn(
            session_id="s", question="q", answer="a", dataset_name="ds", dataset_id=DATASET_ID
        )

    first, second = client.cognee.remember.await_args_list
    entry = first.args[0]
    assert isinstance(entry, QAEntry)
    assert (entry.question, entry.answer, entry.context, entry.node_set) == ("q", "a", "", ["p"])
    assert first.kwargs == {"dataset_name": "ds", "session_id": "s"}
    assert second.kwargs["dataset_id"] == UUID(DATASET_ID)
    assert "dataset_name" not in second.kwargs
    assert result["qa_id"] == QA_ID and result["dataset_id"] == DATASET_ID


@pytest.mark.asyncio
async def test_local_add_feedback_and_delete_use_the_session_api(no_serve):
    session_api = SimpleNamespace(
        add_feedback=AsyncMock(side_effect=[True, False]),
        delete_session=AsyncMock(return_value=True),
    )
    client = local_client(session=session_api)

    assert await client.add_feedback(session_id="s", qa_id=QA_ID, score=4) == {
        "updated": True,
        "error": None,
    }
    assert (await client.add_feedback(session_id="s", qa_id="gone", score=4))["updated"] is False
    assert await client.delete_session("s") is True

    assert session_api.add_feedback.await_args_list[0].kwargs == {
        "session_id": "s",
        "qa_id": QA_ID,
        "feedback_text": "",
        "feedback_score": 4,
    }
    session_api.delete_session.assert_awaited_once_with("s")


@pytest.mark.asyncio
async def test_local_list_sessions_applies_the_sessions_api_visibility(
    no_serve, local_user, monkeypatch
):
    from cognee.modules.session_lifecycle import metrics

    rows = [
        SimpleNamespace(to_dict=lambda: {"session_id": "s", "user_id": CALLER_ID}),
        SimpleNamespace(to_dict=lambda: {"session_id": "a", "user_id": AGENT_ID}),
    ]
    listing = AsyncMock(
        return_value=SimpleNamespace(sessions=rows, total=2, limit=5, offset=0, has_more=False)
    )
    monkeypatch.setattr(metrics, "list_session_rows", listing)

    page = await local_client().list_sessions(time_range="all", status="running", limit=5)

    assert [(s["session_id"], s["owned_by_caller"]) for s in page["sessions"]] == [
        ("s", True),
        ("a", False),
    ]
    assert listing.await_args.kwargs == {
        "user_ids": [local_user.id, UUID(AGENT_ID)],
        "permitted_dataset_ids": [UUID(DATASET_ID)],
        "since": None,
        "status_filter": "running",
        "limit": 5,
        "offset": 0,
    }

    await local_client().list_sessions(time_range="24h")
    assert listing.await_args.kwargs["since"] is not None


@pytest.mark.asyncio
async def test_local_session_reads_before_anything_was_stored(no_serve, monkeypatch):
    import cognee.modules.users.methods as users
    from cognee.infrastructure.databases.exceptions import DatabaseNotCreatedError

    monkeypatch.setattr(users, "get_default_user", AsyncMock(side_effect=DatabaseNotCreatedError()))

    page = await local_client().list_sessions()
    assert page["sessions"] == [] and page["total"] == 0
    assert await local_client().get_session("s") is None
    assert await local_client().caller_user_id() is None


class FakeSessionManager:
    def __init__(self):
        self.reads = []

    async def get_session(self, **kwargs):
        self.reads.append(("qas", kwargs))
        return [SimpleNamespace(model_dump=lambda mode: {"qa_id": QA_ID, "question": "q"})]

    async def get_agent_trace_session(self, **kwargs):
        self.reads.append(("traces", kwargs))
        return [{"origin_function": "Bash", "status": "success"}]


@pytest.mark.asyncio
async def test_local_get_session_reads_the_callers_own_session(no_serve, local_user, monkeypatch):
    manager_module = importlib.import_module("cognee.infrastructure.session.get_session_manager")
    from cognee.modules.session_lifecycle import metrics

    own = SimpleNamespace(
        user_id=local_user.id, to_dict=lambda: {"session_id": "s", "user_id": CALLER_ID}
    )
    get_row = AsyncMock(return_value=own)
    monkeypatch.setattr(metrics, "get_session_row", get_row)
    manager = FakeSessionManager()
    monkeypatch.setattr(manager_module, "get_session_manager", lambda: manager)

    record = await local_client().get_session("s", last_n=3)

    assert record["owned_by_caller"] is True
    assert record["qas"] == [{"qa_id": QA_ID, "question": "q"}]
    assert record["traces"] == [{"origin_function": "Bash", "status": "success"}]
    get_row.assert_awaited_once()  # the row lookup itself prefers the caller's own row
    assert manager.reads[0] == (
        "qas",
        {"user_id": CALLER_ID, "session_id": "s", "last_n": 3, "formatted": False},
    )


@pytest.mark.asyncio
async def test_local_get_session_reads_an_agents_session_under_its_owner(
    no_serve, local_user, monkeypatch
):
    manager_module = importlib.import_module("cognee.infrastructure.session.get_session_manager")
    from cognee.modules.session_lifecycle import metrics

    agents = SimpleNamespace(
        user_id=UUID(AGENT_ID), to_dict=lambda: {"session_id": "s", "user_id": AGENT_ID}
    )
    get_row = AsyncMock(return_value=agents)
    monkeypatch.setattr(metrics, "get_session_row", get_row)
    manager = FakeSessionManager()
    monkeypatch.setattr(manager_module, "get_session_manager", lambda: manager)

    record = await local_client().get_session("s", last_n=0)

    assert record["owned_by_caller"] is False
    assert record["qas"] == [] and record["traces"] == []
    assert manager.reads == []  # last_n=0 reads no turns
    assert get_row.await_args.kwargs == {
        "session_id": "s",
        "user_id": local_user.id,
        "user_ids": [local_user.id, UUID(AGENT_ID)],
        "permitted_dataset_ids": [UUID(DATASET_ID)],
    }

    await local_client().get_session("s", last_n=2)
    assert manager.reads[0][1]["user_id"] == AGENT_ID  # the cache is keyed by the owner

    get_row.return_value = None
    assert await local_client().get_session("missing") is None


# --- CogneeClient, direct mode under cognee.serve() -------------------------------------


@pytest.mark.asyncio
async def test_serve_mode_sends_session_calls_to_the_remote_instance(monkeypatch):
    """The SDK has no remote form of the session reads; they must not fall back
    to the local store while every other call goes to the remote instance."""
    remote = SimpleNamespace(service_url="https://tenant.example/", api_key="ck_remote")
    monkeypatch.setattr(serve_state(), "get_remote_client", lambda: remote)
    requests = []

    async def handler(request):
        requests.append(request)
        if response := me(request):
            return response
        if request.method == "DELETE":
            return httpx.Response(200, json={"deleted": True})
        if request.url.path == "/api/v1/sessions":
            return httpx.Response(200, json={"sessions": [], "total": 0})
        if request.method == "GET":
            return httpx.Response(200, json=session_record())
        return httpx.Response(200, json={"status": "session_stored", "entry_id": QA_ID})

    real_async_client = httpx.AsyncClient
    made = []

    def make_client(**kwargs):
        made.append(real_async_client(transport=httpx.MockTransport(handler), **kwargs))
        return made[-1]

    monkeypatch.setattr(client_module.httpx, "AsyncClient", make_client)
    session_api = SimpleNamespace(
        add_feedback=AsyncMock(), delete_session=AsyncMock(), get_session=AsyncMock()
    )
    client = local_client(session=session_api)

    await client.list_sessions()
    assert (await client.get_session("s"))["owned_by_caller"] is True
    assert (await client.add_feedback(session_id="s", qa_id=QA_ID, score=5))["updated"] is True
    assert await client.delete_session("s") is True

    assert {str(r.url.host) for r in requests} == {"tenant.example"}
    assert all(r.headers["X-Api-Key"] == "ck_remote" for r in requests)
    assert [(r.method, r.url.path) for r in requests if r.url.path != "/api/v1/users/me"] == [
        ("GET", "/api/v1/sessions"),
        ("GET", "/api/v1/sessions/s"),
        ("POST", "/api/v1/remember/entry"),
        ("DELETE", "/api/v1/sessions/s"),
    ]
    session_api.add_feedback.assert_not_awaited()
    session_api.delete_session.assert_not_awaited()
    session_api.get_session.assert_not_awaited()

    # One connection for all of them, closed with the client.
    assert len(made) == 1 and not made[0].is_closed
    await client.close()
    assert made[0].is_closed
