import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from cognee.api.v1.exceptions import UpdateTargetNotFoundError
from cognee.infrastructure.session.session_node_set import SESSION_NODE_SET_STATE_ID
from cognee.modules.pipelines.exceptions import AfterRunHookError
from cognee.modules.session_distillation import distill
from cognee.modules.session_distillation import summary as module
from cognee.modules.session_distillation.distill import SessionDistillationScope
from cognee.tests.unit.infrastructure.session.test_agent_context_extraction import (
    FakeSessionManager,
)

pytestmark = pytest.mark.asyncio

SUMMARY = module.SessionSummary(
    goal="Safe delivery",
    outcome="Atomic cursor update implemented",
    decisions=["Use a shared transaction to avoid loss"],
    open_items=["Run crash recovery test"],
)


class SummaryCache(FakeSessionManager):
    """The fake context store plus the QA read the real loader makes."""

    def __init__(self, turns):
        super().__init__()
        self.turns = list(turns)
        self.unreadable = False
        self.since_seen = []

    async def get_session_context_entries(self, user_id, session_id, raise_on_error=False):
        if self.unreadable:
            if raise_on_error:
                raise ConnectionError("cache down")
            return []
        return list(self.store)

    async def get_session(self, *, user_id, session_id, formatted, since, lead_in):
        self.since_seen.append(since)
        return list(self.turns)


def _turn(question):
    return {"question": question, "answer": "done"}


@pytest.fixture
def env(monkeypatch):
    user = SimpleNamespace(id=uuid4())
    dataset = SimpleNamespace(id=uuid4(), name="ds")
    scope = SessionDistillationScope(session_id="s", user=user, dataset=dataset)
    cache = SummaryCache([_turn("Make outbox delivery safe")])
    monkeypatch.setattr(module, "get_session_manager", lambda: cache)
    # The real loader runs: a signature change between it and its caller fails here.
    monkeypatch.setattr(distill, "get_session_manager", lambda: cache)
    monkeypatch.setattr(module, "resolve_distillation_scope", AsyncMock(return_value=scope))
    llm = AsyncMock(return_value=SUMMARY)
    monkeypatch.setattr(module.LLMGateway, "acreate_structured_output", llm)
    data_id = uuid4()
    add = AsyncMock(return_value=SimpleNamespace(data_ids=[data_id]))
    cognify = AsyncMock()
    update = AsyncMock(return_value={"status": "incremental", "after_run_error": None})
    monkeypatch.setattr(importlib.import_module("cognee.api.v1.add"), "add", add)
    monkeypatch.setattr(importlib.import_module("cognee.api.v1.cognify"), "cognify", cognify)
    monkeypatch.setattr(importlib.import_module("cognee.api.v1.update"), "update", update)
    return SimpleNamespace(
        user=user,
        distillation_mode=None,
        dataset=dataset,
        cache=cache,
        llm=llm,
        add=add,
        cognify=cognify,
        update=update,
        data_id=data_id,
    )


async def _publish(env):
    return await module.publish_session_summary(
        "s", env.dataset.id, env.user, distillation_mode=env.distillation_mode
    )


async def test_summary_reads_the_whole_session(env):
    await _publish(env)

    assert env.cache.since_seen == [None]


async def test_retry_after_failed_cognify_updates_the_same_document(env):
    env.cognify.side_effect = RuntimeError("offline")
    with pytest.raises(RuntimeError, match="offline"):
        await _publish(env)
    assert await module.latest_session_summary(env.cache, str(env.user.id), "s") is None

    env.cognify.side_effect = None
    assert await _publish(env)
    assert not await _publish(env)

    # Nothing is staged: the retry summarizes again, then updates the same document.
    assert env.llm.await_count == 2
    env.add.assert_awaited_once()
    assert env.update.await_args.kwargs["data_id"] == env.data_id
    saved = await module.latest_session_summary(env.cache, str(env.user.id), "s")
    assert saved["open_items"] == ["Run crash recovery test"]


async def test_failed_update_keeps_the_previous_summary(env):
    assert await _publish(env)
    env.cache.turns.append(_turn("Add crash recovery test"))
    env.llm.return_value = SUMMARY.model_copy(update={"outcome": "Recovery test added"})
    env.update.return_value = {"status": "failed", "error": {"error_class": "Boom"}}

    with pytest.raises(RuntimeError, match="Boom"):
        await _publish(env)

    saved = await module.latest_session_summary(env.cache, str(env.user.id), "s")
    assert saved["outcome"] == "Atomic cursor update implemented"

    env.update.return_value = {"status": "incremental", "after_run_error": None}
    assert await _publish(env)
    saved = await module.latest_session_summary(env.cache, str(env.user.id), "s")
    assert saved["outcome"] == "Recovery test added"
    assert env.llm.await_count == 3


async def test_recall_shows_the_previous_summary_while_republishing(env):
    assert await _publish(env)
    env.cache.turns.append(_turn("Add crash recovery test"))
    env.llm.return_value = SUMMARY.model_copy(update={"outcome": "Recovery test added"})
    seen_during_update = []

    async def slow_update(**kwargs):
        seen_during_update.append(
            await module.latest_session_summary(env.cache, str(env.user.id), "s")
        )
        return {"status": "incremental", "after_run_error": None}

    env.update.side_effect = slow_update
    assert await _publish(env)

    assert seen_during_update[0]["outcome"] == "Atomic cursor update implemented"
    saved = await module.latest_session_summary(env.cache, str(env.user.id), "s")
    assert saved["outcome"] == "Recovery test added"


async def test_a_new_turn_replaces_the_summary_in_place(env):
    assert await _publish(env)
    env.cache.turns.append(_turn("Add crash recovery test"))
    assert await _publish(env)

    env.add.assert_awaited_once()
    env.update.assert_awaited_once()
    assert env.update.await_args.kwargs["data_id"] == env.data_id
    assert "node_set" not in env.update.await_args.kwargs


async def test_summary_carries_the_pinned_node_set(env):
    env.cache.store.append({"id": SESSION_NODE_SET_STATE_ID, "node_set": ["payments"]})

    await _publish(env)

    node_set = env.add.await_args.kwargs["node_set"]
    assert node_set[0] == module.SUMMARY_NODE_SET
    assert "payments" in node_set


async def test_unreadable_cache_adds_no_second_document(env):
    assert await _publish(env)
    env.cache.turns.append(_turn("Add crash recovery test"))
    env.cache.unreadable = True

    with pytest.raises(ConnectionError):
        await _publish(env)

    env.add.assert_awaited_once()
    env.update.assert_not_awaited()


async def test_after_run_hook_error_is_reported_once(env):
    env.cognify.side_effect = AfterRunHookError([(env.dataset.id, "ds", "compaction failed")])

    with pytest.raises(AfterRunHookError):
        await _publish(env)
    assert not await _publish(env)

    env.cognify.assert_awaited_once()
    assert await module.latest_session_summary(env.cache, str(env.user.id), "s") is not None


async def test_update_after_run_error_is_recorded_then_raised(env):
    assert await _publish(env)
    env.cache.turns.append(_turn("Add crash recovery test"))
    env.update.return_value = {"status": "incremental", "after_run_error": "compaction failed"}

    with pytest.raises(AfterRunHookError):
        await _publish(env)
    assert not await _publish(env)

    env.update.assert_awaited_once()


async def test_deleted_summary_document_is_written_again(env):
    assert await _publish(env)
    env.cache.turns.append(_turn("Add crash recovery test"))
    env.update.side_effect = UpdateTargetNotFoundError(
        data_id=env.data_id, dataset_id=env.dataset.id
    )

    assert await _publish(env)

    assert env.add.await_count == 2


# -- To-do items (coding distillation, SDK-2023) ----------------------------------


async def test_default_mode_stores_the_summary_as_plain_text(env):
    env.distillation_mode = "default"
    await _publish(env)

    assert env.add.await_args.args[0] == [env.add.await_args.args[0][0]]
    assert isinstance(env.add.await_args.args[0][0], str)
    assert env.llm.await_args.kwargs["response_model"] is module.SessionSummary


async def test_coding_mode_stores_the_open_items_with_the_sessions_branch(env, monkeypatch):
    env.distillation_mode = "coding"
    monkeypatch.setattr(module, "summary_rows", AsyncMock(return_value=[]))
    env.cache.turns = [
        {"question": "Start", "answer": "ok", "time": "2026-12-01T09:00:00", "context": ""},
        {
            "question": "Go on",
            "answer": "ok",
            "time": "2026-12-01T10:00:00",
            "context": '{"branch": "feature/outbox"}',
        },
    ]

    await _publish(env)

    item = env.add.await_args.args[0][0]
    assert item.external_metadata == item.system_metadata
    metadata = item.system_metadata
    assert metadata["summary_type"] == module.SUMMARY_TYPE and metadata["session_id"] == "s"
    assert metadata["opened_items"] == [
        {
            "id": module.todo_item_id("s", "Run crash recovery test"),
            "text": "Run crash recovery test",
            "git_branch": "feature/outbox",
        }
    ]
    assert metadata["closed_items"] == []


PROJECT = ["payments"]


def _earlier_summary(session_id, texts, closed=(), project=PROJECT):
    """The summary row of another session of the project, with these open items."""
    return module.summary_metadata(
        session_id,
        module.opened_items(session_id, [], texts, "feature/outbox"),
        list(closed),
        project,
        "2026-12-01T10:00:00+00:00",
    )


def _coding(env, monkeypatch, rows=(), project=PROJECT):
    """Coding distillation, the session pinned to ``project``, and the summary rows
    of the dataset. Returns the list of rows, which a test can extend."""
    env.distillation_mode = "coding"
    if project:
        env.cache.store.append({"id": SESSION_NODE_SET_STATE_ID, "node_set": list(project)})
    stored = [SimpleNamespace(system_metadata=row) for row in rows]

    async def fake_rows(dataset_id):
        return list(stored)

    monkeypatch.setattr(module, "summary_rows", fake_rows)
    return stored


def _published_metadata(env) -> dict:
    """The to-do facts of the summary that was written last."""
    if env.update.await_args is not None:
        return env.update.await_args.kwargs["data"].system_metadata
    return env.add.await_args.args[0][0].system_metadata


async def test_a_later_session_closes_the_items_it_finished_and_the_record_stays(env, monkeypatch):
    earlier = _earlier_summary("earlier", ["Add a retry test", "Update the README"])
    _coding(env, monkeypatch, [earlier])
    env.llm.return_value = module.SessionSummaryWithListedItems(
        **SUMMARY.model_dump(), finished_items=[2, 7]
    )

    await _publish(env)

    call = env.llm.await_args.kwargs
    assert call["response_model"] is module.SessionSummaryWithListedItems
    assert "1. Add a retry test\n2. Update the README" in call["text_input"]
    metadata = _published_metadata(env)
    finished_id = module.todo_item_id("earlier", "Update the README")
    # Number 7 names no item and is ignored.
    assert metadata["closed_items"] == [finished_id]

    still_open = module.open_todo_items([earlier, metadata], "feature/outbox")
    assert [item["text"] for item in still_open] == ["Add a retry test"]
    # The finished item stays on the row of the session that opened it, and the row
    # that closed it names the session and the time.
    assert finished_id in [item["id"] for item in earlier["opened_items"]]
    assert metadata["session_id"] == "s" and metadata["updated_at"]


async def test_what_a_session_closed_stays_closed_when_it_is_published_again(env, monkeypatch):
    earlier = _earlier_summary("earlier", ["Update the README"])
    _coding(env, monkeypatch, [earlier])
    finished_id = module.todo_item_id("earlier", "Update the README")
    env.llm.return_value = module.SessionSummaryWithListedItems(
        **SUMMARY.model_dump(), finished_items=[1]
    )
    await _publish(env)
    assert _published_metadata(env)["closed_items"] == [finished_id]

    # The second excerpt no longer shows the turn that finished the item.
    env.cache.turns.append(_turn("Something else"))
    env.llm.return_value = module.SessionSummaryWithListedItems(
        **SUMMARY.model_dump(exclude={"open_items"})
    )
    await _publish(env)

    metadata = _published_metadata(env)
    assert metadata["closed_items"] == [finished_id]
    # The closed item is not offered again; only the session's own item is listed.
    text_input = env.llm.await_args.kwargs["text_input"]
    assert "Update the README" not in text_input
    assert module.open_todo_items([earlier, metadata]) == [
        {
            **metadata["opened_items"][0],
            "session_id": "s",
            "updated_at": metadata["updated_at"],
        }
    ]


async def test_an_item_keeps_its_id_when_its_summary_is_published_again(env, monkeypatch):
    """Session ``s`` opens an item, session ``later`` closes it, and ``s`` is published
    again. The model names no listed item, as when the new turns do not touch it: the
    item stays open with its id and text (only a finished item is dropped), and the
    closure the later session recorded still matches."""
    stored = _coding(env, monkeypatch)
    await _publish(env)
    first = _published_metadata(env)
    [item] = first["opened_items"]
    assert item["id"] == module.todo_item_id("s", "Run crash recovery test")
    stored.append(
        SimpleNamespace(system_metadata=_earlier_summary("later", [], closed=[item["id"]]))
    )

    env.cache.turns.append(_turn("Check the outbox again"))
    env.llm.return_value = module.SessionSummaryWithListedItems(
        **SUMMARY.model_dump(exclude={"open_items"})
    )
    await _publish(env)

    call = env.llm.await_args.kwargs
    assert module.OWN_ITEMS_HEADING + "\n1. Run crash recovery test" in call["text_input"]
    second = _published_metadata(env)
    assert second["opened_items"] == [item]
    later = stored[0].system_metadata
    assert module.open_todo_items([second, later]) == []
    # The summary text still names the item the session has open.
    assert "Run crash recovery test" in env.update.await_args.kwargs["data"].data


async def test_a_session_never_closes_its_own_items(env, monkeypatch):
    _coding(env, monkeypatch)
    await _publish(env)

    env.cache.turns.append(_turn("Ran the crash recovery test"))
    env.llm.return_value = module.SessionSummaryWithListedItems(
        **SUMMARY.model_dump(exclude={"open_items"}),
        open_items=["Write the release note"],
        finished_items=[1],
    )
    await _publish(env)

    metadata = _published_metadata(env)
    # The item it finished is no longer open, and nothing is recorded as closed.
    assert metadata["closed_items"] == []
    assert [item["text"] for item in metadata["opened_items"]] == ["Write the release note"]


async def test_a_session_that_goes_on_with_an_earlier_item_opens_no_second_one(env, monkeypatch):
    earlier = _earlier_summary("earlier", ["Add a retry test"])
    _coding(env, monkeypatch, [earlier])
    env.llm.return_value = module.SessionSummaryWithListedItems(
        **SUMMARY.model_dump(exclude={"open_items"})
    )

    await _publish(env)

    metadata = _published_metadata(env)
    assert metadata["opened_items"] == [] and metadata["closed_items"] == []
    open_items = module.open_todo_items([earlier, metadata])
    assert [(item["text"], item["session_id"]) for item in open_items] == [
        ("Add a retry test", "earlier")
    ]


async def test_sessions_without_a_project_are_not_shown_each_others_items(env, monkeypatch):
    """Sessions with no pinned node set share the empty project, although they can
    belong to unrelated repositories."""
    unpinned = _earlier_summary("elsewhere", ["Rename the flag"], project=[])
    _coding(env, monkeypatch, [unpinned], project=[])

    await _publish(env)

    call = env.llm.await_args.kwargs
    assert call["response_model"] is module.SessionSummary
    assert "Rename the flag" not in call["text_input"]
    # Its own open items are still stored with its summary.
    metadata = _published_metadata(env)
    assert [item["text"] for item in metadata["opened_items"]] == ["Run crash recovery test"]
    assert metadata["project_node_sets"] == []
