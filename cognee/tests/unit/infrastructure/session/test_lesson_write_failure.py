"""A lesson the applier accepted is in the session store, or the run that tried to store
it failed and the same trace window is tried again.

Real ``SessionManager`` over a real ``SqlCacheAdapter`` on SQLite. Faked: the LLM call
and the cache writes that are made to fail.
"""

import importlib
import types
from datetime import datetime, timezone
from uuid import uuid4

import pytest
import pytest_asyncio

from cognee.exceptions import CogneeTransientError
from cognee.infrastructure.background_tasks import wait_for_background_tasks
from cognee.infrastructure.databases.cache.sql.SqlCacheAdapter import SqlCacheAdapter
from cognee.infrastructure.session import agent_context_extraction
from cognee.infrastructure.session.agent_context_extraction import (
    TRACE_EXTRACTION_WATERMARK,
    extract_pending_agent_context,
)
from cognee.infrastructure.session.feedback_models import SessionTurnAnalysis
from cognee.infrastructure.session.session_context_models import (
    AgentContextExtraction,
    CandidateRuleUpdate,
    CandidateToolRuleUpdate,
    ServedContextRating,
    SessionContextEntry,
)
from cognee.infrastructure.session.session_manager import SessionManager
from cognee.infrastructure.session.session_turn import apply_session_turn_analysis
from cognee.modules.improve import GraphCapabilities, ImproveConfig, ImproveRunInputs
from cognee.modules.improve.stages import ExtractAgentContextStage

USER_ID = "6f1c2c9e-4b8a-4a51-9a35-5d0a1f3e7b21"
TRACE_COUNT = 4
LESSON = CandidateToolRuleUpdate(
    content="The outbox worker commits delivery and cursor in one transaction.",
    confidence=0.9,
    reason="Separate commits can lose events after a crash.",
)
SECOND_LESSON = CandidateToolRuleUpdate(
    content="The outbox worker reads the cursor table before it replays events.",
    confidence=0.9,
    reason="Replaying before reading the cursor can resend delivered events.",
)


@pytest_asyncio.fixture
async def cache(tmp_path):
    adapter = SqlCacheAdapter(f"sqlite+aiosqlite:///{tmp_path}/cache.db")
    yield adapter
    await adapter.close()


@pytest.fixture
def manager(cache):
    return SessionManager(cache_engine=cache)


def _reject_lesson_writes(monkeypatch, cache, *, session_id, times=None, content=None):
    """Make the cache refuse lesson rows of one session: the first ``times`` of them, or
    every one; with ``content``, only the rows that carry it. Feedback rows, watermarks
    and other sessions are stored as usual."""
    store = cache.create_session_context_entry
    rejected = []

    async def create(user_id, target_session_id, entry):
        is_lesson = entry.get("kind") == "context" and target_session_id == session_id
        if content is not None:
            is_lesson = is_lesson and entry["content"] == content
        if is_lesson and (times is None or len(rejected) < times):
            rejected.append(entry["id"])
            raise ConnectionError("cache write failed")
        return await store(user_id, target_session_id, entry)

    monkeypatch.setattr(cache, "create_session_context_entry", create)
    return rejected


def _model_proposes(monkeypatch, lessons):
    """Stand in for the extraction LLM call; returns the list of calls made."""
    calls = []

    async def llm(text_input, system_prompt, response_model):
        calls.append(text_input)
        return AgentContextExtraction(lessons=list(lessons))

    monkeypatch.setattr(agent_context_extraction.LLMGateway, "acreate_structured_output", llm)
    return calls


async def _write_successful_traces(monkeypatch, manager, user_id, session_id):
    """Store ``TRACE_COUNT`` successful steps without the extraction a trace write
    starts on its own: these tests call the extraction the way improve() does."""
    monkeypatch.setattr(manager, "is_auto_feedback_enabled", lambda: False)
    for number in range(TRACE_COUNT):
        await manager.add_agent_trace_step(
            user_id=user_id,
            session_id=session_id,
            origin_function="Read",
            status="success",
            generate_feedback_with_llm=False,
            method_return_value={"file": f"outbox/worker_{number}.py"},
        )


async def _stored(cache, user_id, session_id):
    """The session's stored lessons and its trace watermark."""
    rows = await cache.get_session_context_entries(user_id, session_id)
    lessons = [row["content"] for row in rows if row.get("kind") == "context"]
    return lessons, TRACE_EXTRACTION_WATERMARK.count_from_rows(rows)


async def _improve_extraction(manager, session_id):
    return await extract_pending_agent_context(
        session_manager=manager,
        user_id=USER_ID,
        session_id=session_id,
        min_new_traces=1,
        automatic=False,
    )


@pytest.mark.asyncio
async def test_a_rejected_lesson_write_fails_the_window_and_the_next_run_stores_it(
    monkeypatch, cache, manager
):
    """The error names the session and never carries the lesson text."""
    await _write_successful_traces(monkeypatch, manager, USER_ID, "s-1")
    llm_calls = _model_proposes(monkeypatch, [LESSON])
    _reject_lesson_writes(monkeypatch, cache, session_id="s-1", times=1)

    with pytest.raises(CogneeTransientError, match="did not store the write") as failure:
        await _improve_extraction(manager, "s-1")

    assert LESSON.content not in str(failure.value)
    assert await _stored(cache, USER_ID, "s-1") == ([], 0), (
        "the watermark must not pass a window whose lesson was not stored"
    )

    touched = await _improve_extraction(manager, "s-1")

    assert len(touched) == 1
    assert await _stored(cache, USER_ID, "s-1") == ([LESSON.content], TRACE_COUNT)
    assert len(llm_calls) == 2


@pytest.mark.asyncio
async def test_a_rejected_later_lesson_fails_the_window_and_keeps_the_stored_one(
    monkeypatch, cache, manager
):
    await _write_successful_traces(monkeypatch, manager, USER_ID, "s-1")
    _model_proposes(monkeypatch, [LESSON, SECOND_LESSON])
    _reject_lesson_writes(
        monkeypatch, cache, session_id="s-1", times=1, content=SECOND_LESSON.content
    )

    with pytest.raises(CogneeTransientError, match="did not store the write"):
        await _improve_extraction(manager, "s-1")

    assert await _stored(cache, USER_ID, "s-1") == ([LESSON.content], 0)

    await _improve_extraction(manager, "s-1")

    lessons, watermark = await _stored(cache, USER_ID, "s-1")
    assert sorted(lessons) == sorted([LESSON.content, SECOND_LESSON.content])
    assert watermark == TRACE_COUNT


@pytest.mark.asyncio
async def test_the_stage_fails_the_session_whose_lesson_was_rejected_and_keeps_the_other(
    monkeypatch, cache, manager
):
    user = types.SimpleNamespace(id=uuid4())
    user_id = str(user.id)
    dataset = types.SimpleNamespace(id=uuid4(), name="docs", owner_id=user.id)
    inputs = ImproveRunInputs(
        user=user,
        dataset_id=dataset.id,
        dataset=dataset,
        session_ids=("s-rejected", "s-stored"),
        config=ImproveConfig(),
        capabilities=GraphCapabilities.assume_supported(),
    )
    for session_id in inputs.session_ids:
        await _write_successful_traces(monkeypatch, manager, user_id, session_id)
    _model_proposes(monkeypatch, [LESSON])
    _reject_lesson_writes(monkeypatch, cache, session_id="s-rejected")
    monkeypatch.setattr(
        importlib.import_module("cognee.infrastructure.session.get_session_manager"),
        "get_session_manager",
        lambda: manager,
    )

    result = await ExtractAgentContextStage().run(inputs)

    assert result.status == "errored"
    assert result.counts == {"lessons": 1, "sessions_failed": 1}
    assert await _stored(cache, user_id, "s-rejected") == ([], 0)
    assert await _stored(cache, user_id, "s-stored") == ([LESSON.content], TRACE_COUNT)


@pytest.mark.asyncio
async def test_a_trace_write_still_returns_its_id_when_its_failure_lesson_is_rejected(
    monkeypatch, cache, manager
):
    llm_calls = _model_proposes(monkeypatch, [])
    monkeypatch.setattr(manager, "is_auto_feedback_enabled", lambda: True)
    rejected = _reject_lesson_writes(monkeypatch, cache, session_id="s-1")

    trace_id = await manager.add_agent_trace_step(
        user_id=USER_ID,
        session_id="s-1",
        origin_function="Bash",
        status="error",
        error_message="exit code 1",
        generate_feedback_with_llm=False,
    )
    await wait_for_background_tasks()

    assert trace_id
    assert await cache.get_agent_trace_count(USER_ID, "s-1") == 1
    assert len(rejected) == 1
    assert await _stored(cache, USER_ID, "s-1") == ([], 0)
    # No batch pass ran behind the trace write to store the lesson another way.
    assert llm_calls == []


@pytest.mark.asyncio
async def test_a_turn_still_applies_its_ratings_when_its_candidate_is_rejected(
    monkeypatch, cache, manager
):
    """Ratings are applied before candidates: a candidate the cache refuses must not
    take the turn's ratings with it, and the turn must not report it as stored."""
    served = SessionContextEntry(
        id=str(uuid4()),
        section="rules",
        content="Answer in English.",
        normalized_content="answer in english.",
        confidence=0.9,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    await manager.create_session_context_entry(
        user_id=USER_ID, session_id="s-1", entry_dump=served.model_dump()
    )
    analysis = SessionTurnAnalysis(
        served_context_ratings=[ServedContextRating(entry_id=served.id, rating="helpful")],
        candidate_context_updates=[
            CandidateRuleUpdate(content="Cite the file for every claim.", confidence=0.9)
        ],
    )
    rejected = _reject_lesson_writes(monkeypatch, cache, session_id="s-1")

    touched = await apply_session_turn_analysis(
        manager,
        user_id=USER_ID,
        session_id="s-1",
        query="Good, and cite the file for every claim.",
        analysis=analysis,
        previous_qa_id="qa-1",
        served_ids=[served.id],
    )

    assert touched == []
    assert len(rejected) == 1
    rows = await cache.get_session_context_entries(USER_ID, "s-1")
    (rated,) = [row for row in rows if row.get("id") == served.id]
    assert rated["helpful_count"] == 1
    assert [row["content"] for row in rows if row.get("kind") == "context"] == [served.content]


@pytest.mark.asyncio
async def test_a_turn_keeps_the_candidates_the_cache_stores_when_one_is_rejected(
    monkeypatch, cache, manager
):
    """An answered turn is not retried, so one rejected candidate must not cost the others."""
    contents = [
        "Cite the file for every claim.",
        "Quote the exact error text.",
        "Name the commit a claim was checked on.",
    ]
    analysis = SessionTurnAnalysis(
        candidate_context_updates=[
            CandidateRuleUpdate(content=content, confidence=0.9) for content in contents
        ],
    )
    rejected = _reject_lesson_writes(monkeypatch, cache, session_id="s-1", content=contents[1])

    await apply_session_turn_analysis(
        manager,
        user_id=USER_ID,
        session_id="s-1",
        query="Cite the file, quote the error and name the commit.",
        analysis=analysis,
        previous_qa_id="qa-1",
        served_ids=[],
    )

    assert len(rejected) == 1
    lessons, _watermark = await _stored(cache, USER_ID, "s-1")
    assert sorted(lessons) == sorted([contents[0], contents[2]])
