"""Watermark-based incremental session persistence.

Covers the three contract guarantees:
1. Completeness — every session entry is ingested (nothing skipped).
2. Incrementality — already-persisted entries are never re-ingested.
3. Retry safety — a failed cognify leaves the watermark untouched so the
   same window is re-extracted on the next run.
"""

import sys
import uuid
from types import SimpleNamespace

import pytest

import cognee
from cognee.context_global_variables import session_user
from cognee.exceptions import CogneeSystemError
from cognee.infrastructure.databases.cache.models import SessionQAEntry
from cognee.infrastructure.llm.exceptions import LLMPaymentRequiredError
from cognee.infrastructure.session.session_persist_watermark import (
    SessionPersistWindow,
    get_persisted_qa_count,
    save_persisted_qa_count,
)
from cognee.modules.pipelines.models.PipelineRunInfo import PipelineRunErrored
from cognee.tasks.memify.cognify_session import cognify_session
from cognee.tasks.memify.extract_user_sessions import extract_user_sessions

SESSION = "watermark_test_session"


class FakeSessionManager:
    """In-memory stand-in exposing the SessionManager surface the tasks use."""

    is_available = True

    def __init__(self):
        self.qa: dict[tuple[str, str], list[SessionQAEntry]] = {}
        self.context: dict[tuple[str, str], list[dict]] = {}

    def add_entry(self, user_id: str, session_id: str, question: str, answer: str):
        self.qa.setdefault((user_id, session_id), []).append(
            SessionQAEntry(
                time="2026-07-13T00:00:00+00:00",
                question=question,
                context="",
                answer=answer,
                qa_id=str(uuid.uuid4()),
            )
        )

    async def get_session(self, *, user_id, session_id=None, formatted=False, **_):
        return list(self.qa.get((user_id, session_id), []))

    async def get_qa_count(self, *, user_id, session_id):
        return len(self.qa.get((user_id, session_id), []))

    async def get_qa_entries_range(self, *, user_id, session_id, start, end):
        return list(self.qa.get((user_id, session_id), []))[start:end]

    async def get_session_context_entries(self, *, user_id, session_id=None, raise_on_error=False):
        return list(self.context.get((user_id, session_id), []))

    async def update_session_context_entry(self, *, user_id, entry_id, merge, session_id=None):
        for row in self.context.get((user_id, session_id), []):
            if row.get("id") == entry_id:
                row.update(merge)
                return True
        return False

    async def create_session_context_entry(self, *, user_id, entry_dump, session_id=None):
        self.context.setdefault((user_id, session_id), []).append(dict(entry_dump))
        return True


@pytest.fixture
def user():
    fake_user = SimpleNamespace(id=uuid.uuid4())
    token = session_user.set(fake_user)
    yield fake_user
    session_user.reset(token)


@pytest.fixture
def manager(user, monkeypatch):
    # Resolve the real modules via sys.modules: the package re-exports the
    # task functions under the same names, so dotted-path monkeypatching
    # would target the functions instead of the modules.
    extract_module = sys.modules["cognee.tasks.memify.extract_user_sessions"]
    cognify_module = sys.modules["cognee.tasks.memify.cognify_session"]

    fake = FakeSessionManager()
    monkeypatch.setattr(extract_module, "get_session_manager", lambda: fake)
    monkeypatch.setattr(cognify_module, "get_session_manager", lambda: fake)
    return fake


async def _extract_windows(session_ids) -> list[SessionPersistWindow]:
    return [window async for window in extract_user_sessions([{}], session_ids=session_ids)]


@pytest.mark.asyncio
async def test_fresh_session_extracts_all_entries(user, manager):
    user_id = str(user.id)
    manager.add_entry(user_id, SESSION, "q1", "a1")
    manager.add_entry(user_id, SESSION, "q2", "a2")

    windows = await _extract_windows([SESSION])

    assert len(windows) == 1
    assert "q1" in windows[0].text and "a1" in windows[0].text
    assert "q2" in windows[0].text and "a2" in windows[0].text
    assert windows[0].persisted_qa_count == 2
    assert windows[0].session_id == SESSION
    assert windows[0].user_id == user_id


@pytest.mark.asyncio
async def test_watermark_skips_already_persisted_entries(user, manager):
    user_id = str(user.id)
    for index in range(5):
        manager.add_entry(user_id, SESSION, f"q{index}", f"a{index}")
    await save_persisted_qa_count(manager, user_id, SESSION, 3)

    windows = await _extract_windows([SESSION])

    assert len(windows) == 1
    for old_index in range(3):
        assert f"q{old_index}" not in windows[0].text
    assert "q3" in windows[0].text and "q4" in windows[0].text
    assert windows[0].persisted_qa_count == 5


@pytest.mark.asyncio
async def test_fully_persisted_session_yields_nothing(user, manager):
    user_id = str(user.id)
    manager.add_entry(user_id, SESSION, "q1", "a1")
    await save_persisted_qa_count(manager, user_id, SESSION, 1)

    assert await _extract_windows([SESSION]) == []


@pytest.mark.asyncio
async def test_stale_watermark_resets_and_extracts_everything(user, manager):
    """A watermark above the entry count (cleared + rebuilt session) restarts from zero."""
    user_id = str(user.id)
    manager.add_entry(user_id, SESSION, "rebuilt-q", "rebuilt-a")
    await save_persisted_qa_count(manager, user_id, SESSION, 10)

    windows = await _extract_windows([SESSION])

    assert len(windows) == 1
    assert "rebuilt-q" in windows[0].text
    assert windows[0].persisted_qa_count == 1


@pytest.mark.asyncio
async def test_watermark_roundtrip_and_update(user, manager):
    user_id = str(user.id)
    assert await get_persisted_qa_count(manager, user_id, SESSION) == 0
    await save_persisted_qa_count(manager, user_id, SESSION, 4)
    assert await get_persisted_qa_count(manager, user_id, SESSION) == 4
    await save_persisted_qa_count(manager, user_id, SESSION, 7)
    assert await get_persisted_qa_count(manager, user_id, SESSION) == 7
    # One row per session, updated in place — not one row per save.
    assert len(manager.context[(user_id, SESSION)]) == 1


@pytest.mark.asyncio
async def test_cognify_session_advances_watermark_on_success(user, manager, monkeypatch):
    user_id = str(user.id)

    async def fake_add(*args, **kwargs):
        return None

    async def fake_cognify(*args, **kwargs):
        return None

    monkeypatch.setattr(cognee, "add", fake_add)
    monkeypatch.setattr(cognee, "cognify", fake_cognify)

    window = SessionPersistWindow(
        user_id=user_id,
        session_id=SESSION,
        text="Question: q\n\nAnswer: a\n\n",
        persisted_qa_count=3,
    )
    await cognify_session(window, dataset_id=uuid.uuid4(), user=user)

    assert await get_persisted_qa_count(manager, user_id, SESSION) == 3


@pytest.mark.asyncio
async def test_cognify_session_keeps_watermark_on_failure(user, manager, monkeypatch):
    user_id = str(user.id)

    async def fake_add(*args, **kwargs):
        return None

    async def failing_cognify(*args, **kwargs):
        raise RuntimeError("LLM exploded")

    monkeypatch.setattr(cognee, "add", fake_add)
    monkeypatch.setattr(cognee, "cognify", failing_cognify)

    window = SessionPersistWindow(
        user_id=user_id,
        session_id=SESSION,
        text="Question: q\n\nAnswer: a\n\n",
        persisted_qa_count=3,
    )
    with pytest.raises(CogneeSystemError):
        await cognify_session(window, dataset_id=uuid.uuid4(), user=user)

    assert await get_persisted_qa_count(manager, user_id, SESSION) == 0


@pytest.mark.asyncio
async def test_budget_failure_keeps_every_unpersisted_watermark_and_stops(
    user, manager, monkeypatch
):
    """Three sessions have new entries and the LLM budget runs out on the second.

    The first session was persisted before the failure and keeps its advanced
    watermark. The second failed and the third was never attempted: both stay
    put, so once the budget is back the next run bridges exactly those two.
    """
    user_id = str(user.id)
    sessions = ["budget_session_a", "budget_session_b", "budget_session_c"]
    for session_id in sessions:
        manager.add_entry(user_id, session_id, f"question in {session_id}", "answer")
    dataset_id = uuid.uuid4()
    ingested_texts: list[str] = []

    async def fake_add(text, *args, **kwargs):
        ingested_texts.append(text)

    builds = []

    async def cognify_until_the_budget_runs_out(*args, **kwargs):
        builds.append(kwargs)
        if len(builds) < 2:
            return None
        return {
            dataset_id: PipelineRunErrored(
                pipeline_run_id=uuid.uuid4(),
                dataset_id=dataset_id,
                dataset_name="ds",
                error_class="LLMPaymentRequiredError",
                error_message="LLMPaymentRequiredError: LLM provider requires payment or token "
                "budget is exhausted. (Status code: 402)",
            )
        }

    monkeypatch.setattr(cognee, "add", fake_add)
    monkeypatch.setattr(cognee, "cognify", cognify_until_the_budget_runs_out)

    windows = await _extract_windows(sessions)
    assert [window.session_id for window in windows] == sessions
    with pytest.raises(LLMPaymentRequiredError):
        await cognify_session(windows, dataset_id=dataset_id, user=user)

    assert len(builds) == 2  # the third window was never built
    assert len(ingested_texts) == 2
    assert await get_persisted_qa_count(manager, user_id, "budget_session_a") == 1
    assert await get_persisted_qa_count(manager, user_id, "budget_session_b") == 0
    assert await get_persisted_qa_count(manager, user_id, "budget_session_c") == 0

    # The budget is back: the next run re-extracts only what is still pending.
    async def fake_cognify(*args, **kwargs):
        return None

    monkeypatch.setattr(cognee, "cognify", fake_cognify)
    pending = await _extract_windows(sessions)
    assert [window.session_id for window in pending] == ["budget_session_b", "budget_session_c"]
    await cognify_session(pending, dataset_id=dataset_id, user=user)

    for session_id in sessions:
        assert await get_persisted_qa_count(manager, user_id, session_id) == 1
    assert await _extract_windows(sessions) == []


@pytest.mark.asyncio
async def test_multi_run_completeness_without_reingestion(user, manager, monkeypatch):
    """The user-facing guarantee, end to end over three grow->persist cycles:

    every entry lands in exactly one window (all data ingested, nothing
    skipped, nothing ingested twice), and an unchanged session is a no-op.
    """
    user_id = str(user.id)
    ingested_texts: list[str] = []

    async def fake_add(content, *args, **kwargs):
        # A window with a known last entry time is added as a dated DataItem.
        ingested_texts.append(getattr(content, "data", content))

    async def fake_cognify(*args, **kwargs):
        return None

    monkeypatch.setattr(cognee, "add", fake_add)
    monkeypatch.setattr(cognee, "cognify", fake_cognify)

    async def run_improve_cycle():
        for window in await _extract_windows([SESSION]):
            await cognify_session(window, dataset_id=uuid.uuid4(), user=user)

    all_questions = []
    for batch in ([0, 1], [2], [3, 4, 5]):
        for index in batch:
            manager.add_entry(user_id, SESSION, f"unique-question-{index}", f"answer-{index}")
            all_questions.append(f"unique-question-{index}")
        await run_improve_cycle()

    combined = "".join(ingested_texts)
    for question in all_questions:
        assert combined.count(question) == 1, (
            f"{question} ingested {combined.count(question)} times — "
            "must be exactly once (no gaps, no re-ingestion)"
        )

    # Unchanged session: a fourth improve cycle ingests nothing.
    ingested_before = len(ingested_texts)
    await run_improve_cycle()
    assert len(ingested_texts) == ingested_before

    # Retry semantics: a failed cognify re-extracts the same entries next run.
    manager.add_entry(user_id, SESSION, "unique-question-6", "answer-6")

    async def failing_cognify(*args, **kwargs):
        raise RuntimeError("transient failure")

    monkeypatch.setattr(cognee, "cognify", failing_cognify)
    with pytest.raises(CogneeSystemError):
        await run_improve_cycle()

    monkeypatch.setattr(cognee, "cognify", fake_cognify)
    await run_improve_cycle()
    combined = "".join(ingested_texts)
    # The failed attempt added its text before cognify raised, so the entry
    # appears once for the failed try and once for the successful retry —
    # what matters is the successful window covered it and the watermark
    # now marks it done.
    assert "unique-question-6" in combined
    assert await get_persisted_qa_count(manager, user_id, SESSION) == 7


@pytest.mark.asyncio
async def test_noop_improve_does_not_read_qa_payloads(user, manager, monkeypatch):
    from unittest.mock import AsyncMock

    from cognee.tasks.memify.extract_user_sessions import has_new_session_qa

    user_id = str(user.id)
    manager.add_entry(user_id, SESSION, "old", "answer")
    await save_persisted_qa_count(manager, user_id, SESSION, 1)
    monkeypatch.setattr(manager, "get_session", AsyncMock(side_effect=AssertionError("full read")))
    bounded = AsyncMock(side_effect=AssertionError("unchanged session payload read"))
    monkeypatch.setattr(manager, "get_qa_entries_range", bounded)
    assert not await has_new_session_qa(manager, user_id, [SESSION])
    assert await _extract_windows([SESSION]) == []
    bounded.assert_not_called()


@pytest.mark.asyncio
async def test_append_after_count_stays_pending_for_next_pass(user, manager, monkeypatch):
    from unittest.mock import AsyncMock

    user_id = str(user.id)
    manager.add_entry(user_id, SESSION, "persisted", "answer")
    manager.add_entry(user_id, SESSION, "pending", "answer")
    await save_persisted_qa_count(manager, user_id, SESSION, 1)
    read_range = manager.get_qa_entries_range

    async def concurrent_append(**kwargs):
        manager.add_entry(user_id, SESSION, "arrived during read", "answer")
        return await read_range(**kwargs)

    monkeypatch.setattr(manager, "get_session", AsyncMock(side_effect=AssertionError("full read")))
    monkeypatch.setattr(manager, "get_qa_entries_range", concurrent_append)
    windows = await _extract_windows([SESSION])
    assert windows[0].persisted_qa_count == 2
    assert "pending" in windows[0].text
    assert "arrived during read" not in windows[0].text
    await save_persisted_qa_count(manager, user_id, SESSION, 2)
    monkeypatch.setattr(manager, "get_qa_entries_range", read_range)
    windows = await _extract_windows([SESSION])
    assert windows[0].persisted_qa_count == 3
    assert "arrived during read" in windows[0].text


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrent_count", [7, 10, 12])
async def test_concurrent_persistence_never_replays_covered_window(
    user, manager, monkeypatch, concurrent_count
):
    user_id = str(user.id)
    for index in range(10):
        manager.add_entry(user_id, SESSION, f"question-{index}", "answer")
    await save_persisted_qa_count(manager, user_id, SESSION, 5)
    read_range = manager.get_qa_entries_range

    async def concurrent_persist(**kwargs):
        for index in range(10, concurrent_count):
            manager.add_entry(user_id, SESSION, f"question-{index}", "answer")
        await save_persisted_qa_count(manager, user_id, SESSION, concurrent_count)
        return await read_range(**kwargs)

    monkeypatch.setattr(manager, "get_qa_entries_range", concurrent_persist)
    windows = await _extract_windows([SESSION])
    if concurrent_count >= 10:
        assert windows == []
    else:
        assert len(windows) == 1
        assert windows[0].persisted_qa_count == 10
        assert "question-6" not in windows[0].text
        assert "question-7" in windows[0].text
        assert "question-9" in windows[0].text
    assert await get_persisted_qa_count(manager, user_id, SESSION) == concurrent_count


@pytest.mark.asyncio
async def test_persistence_after_initial_count_does_not_look_like_a_session_reset(
    user, manager, monkeypatch
):
    user_id = str(user.id)
    for index in range(10):
        manager.add_entry(user_id, SESSION, f"question-{index}", "answer")
    await save_persisted_qa_count(manager, user_id, SESSION, 5)
    count_qa = manager.get_qa_count

    async def concurrent_persist(**kwargs):
        count = await count_qa(**kwargs)
        for index in range(10, 12):
            manager.add_entry(user_id, SESSION, f"question-{index}", "answer")
        await save_persisted_qa_count(manager, user_id, SESSION, 12)
        return count

    monkeypatch.setattr(manager, "get_qa_count", concurrent_persist)
    assert await _extract_windows([SESSION]) == []
    assert await get_persisted_qa_count(manager, user_id, SESSION) == 12
