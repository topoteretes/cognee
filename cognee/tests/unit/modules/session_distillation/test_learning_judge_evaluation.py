"""The judge's evaluation against stored lessons, on a small hand-built set."""

import importlib
import re
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
import pytest_asyncio

from cognee.infrastructure.databases.relational.sqlalchemy.SqlAlchemyAdapter import (
    SQLAlchemyAdapter,
)
from cognee.infrastructure.session.agent_context_extraction import TRACE_EXTRACTION_WATERMARK
from cognee.infrastructure.session.session_node_set import SESSION_NODE_SET_STATE_ID
from cognee.infrastructure.session.session_persist_watermark import (
    distill_watermark,
    save_distilled_entry_ids,
)
from cognee.modules.session_distillation import learning_judge
from cognee.modules.session_distillation import learning_judge_evaluation as module
from cognee.modules.session_distillation.learning_judge import LearningValueAnswer

from .test_learning_judge import SessionStore, qa

pytestmark = pytest.mark.asyncio

# session -> (probability the fake model states, lessons stored, distilled)
SESSIONS = {
    "learn-hit": (0.9, 2, True),
    "learn-miss": (0.8, 0, True),
    "skip-hit": (0.2, 0, True),
    "skip-miss": (0.3, 1, True),
    "seen-again": (0.6, 1, False),  # no watermark row, but a later pitfall names it
    "never-distilled": (0.7, 0, False),
}


def lesson_row(session_id, seen=None, created_at=None):
    metadata = {"lesson_type": "pitfall", "session_id": session_id}
    if seen is not None:
        metadata["seen_sessions"] = seen
    return SimpleNamespace(system_metadata=metadata, created_at=created_at)


@pytest.fixture
def env(monkeypatch):
    user = SimpleNamespace(id=uuid4())
    dataset = SimpleNamespace(id=uuid4(), name="agent_sessions")
    store = SessionStore()
    rows = []
    calls = []

    async def llm(text_input, system_prompt, response_model):
        calls.append(text_input)
        probability = float(re.search(r"p=([0-9.]+)", text_input).group(1))
        return LearningValueAnswer(
            worth_learning=probability >= 0.5,
            confidence=probability if probability >= 0.5 else round(1 - probability, 6),
            kinds=["pitfall"] if probability >= 0.5 else [],
            reason=f"Turn 1 says p={probability}.",
        )

    async def resolve(dataset_ref, acting_user):
        return user, dataset

    async def lesson_rows(dataset_id):
        return list(rows)

    monkeypatch.setattr(module, "get_session_manager", lambda: store)
    monkeypatch.setattr(module, "resolve_readable_dataset", resolve)
    monkeypatch.setattr(module, "coding_memory_rows", lesson_rows)
    monkeypatch.setattr(learning_judge.LLMGateway, "acreate_structured_output", llm)
    return SimpleNamespace(user=user, dataset=dataset, store=store, rows=rows, calls=calls)


async def _build(env):
    user_id = str(env.user.id)
    for session_id, (probability, lessons, distilled) in SESSIONS.items():
        env.store.qa[session_id] = [qa(f"{session_id}-1", f"Work p={probability}", "Done.", 5)]
        if distilled:
            await save_distilled_entry_ids(env.store, user_id, session_id, env.dataset.id, ["e"])
        env.rows += [lesson_row(session_id) for _ in range(lessons if distilled else 0)]
    env.rows.append(lesson_row("a-later-session", seen=["seen-again", "a-later-session"]))
    # A document without a lesson type is no lesson, whatever else it carries.
    env.rows.append(SimpleNamespace(system_metadata={"session_id": "skip-hit"}, created_at=None))
    env.store.qa["no-turns"] = []
    await TRACE_EXTRACTION_WATERMARK.write_count(env.store, user_id, "never-distilled", 4)


async def test_metrics_confusion_disagreements_and_exclusions(env):
    await _build(env)

    report = await module.evaluate_learning_judge(env.dataset.id, env.user)

    assert report.sessions_seen == 7
    assert report.sessions_evaluated == 5
    assert report.sessions_with_lessons == 3
    assert report.excluded.model_dump() == {
        "never_distilled": 1,
        "never_distilled_with_traces_extracted": 1,
        "no_turns": 1,
        "other_project": 0,
    }
    assert (report.threshold, report.model) == (0.5, "openai/gpt-6-luna")
    assert report.llm_calls == 5 == len(env.calls)
    assert report.turn_by_turn is None

    at = report.whole_session.at_threshold
    assert (at.true_learn, at.false_learn, at.false_skip, at.true_skip) == (2, 1, 1, 1)
    assert at.precision == pytest.approx(2 / 3)
    assert at.recall == pytest.approx(2 / 3)
    assert at.skip_share == pytest.approx(2 / 5)

    by_threshold = {row.threshold: row for row in report.whole_session.by_threshold}
    assert sorted(by_threshold) == list(module.DEFAULT_THRESHOLDS)
    assert (by_threshold[0.1].recall, by_threshold[0.1].skip_share) == (1.0, 0.0)
    assert by_threshold[0.3].precision == pytest.approx(3 / 4)
    assert by_threshold[0.7].precision == pytest.approx(1 / 2)
    assert by_threshold[0.7].recall == pytest.approx(1 / 3)
    assert by_threshold[0.9].skip_share == pytest.approx(4 / 5)

    assert [
        (item.session_id, item.probability, item.lessons_stored, item.reason)
        for item in report.whole_session.skipped_with_lessons
    ] == [("skip-miss", 0.3, 1, "Turn 1 says p=0.3.")]
    assert [item.session_id for item in report.whole_session.learned_without_lessons] == [
        "learn-miss"
    ]


async def test_calibration_bins_predicted_against_observed(env):
    await _build(env)

    report = await module.evaluate_learning_judge(env.dataset.id, env.user, calibration_bins=2)

    low, high = report.whole_session.calibration
    assert (low.lower, low.upper, low.sessions) == (0.0, 0.5, 2)
    assert low.mean_probability == pytest.approx(0.25)
    assert low.observed_rate == pytest.approx(0.5)
    assert (high.sessions, high.observed_rate) == (3, pytest.approx(2 / 3))
    assert high.mean_probability == pytest.approx((0.9 + 0.8 + 0.6) / 3)

    empty = module.calibration([], 3)
    assert [(bin_.sessions, bin_.mean_probability, bin_.observed_rate) for bin_ in empty] == [
        (0, None, None)
    ] * 3


async def test_precision_and_recall_are_unset_when_undefined():
    none = module.threshold_metrics([], 0.5)
    assert (none.precision, none.recall, none.skip_share) == (None, None, 0.0)


async def test_turn_by_turn_takes_a_sessions_highest_probability(env):
    user_id = str(env.user.id)
    env.store.qa["s"] = [
        qa("s-1", "Chat p=0.1", "Hi.", 1),
        qa("s-2", "Fix p=0.8", "Fixed.", 3),
        qa("s-3", "Thanks p=0.2", "Welcome.", 5),
    ]
    await save_distilled_entry_ids(env.store, user_id, "s", env.dataset.id, ["e"])
    env.rows.append(lesson_row("s"))

    report = await module.evaluate_learning_judge(env.dataset.id, env.user, turn_by_turn=True)

    # The whole session is one call, whose fake probability is the first one it reads.
    assert report.whole_session.sessions[0].probability == 0.1
    assert report.whole_session.skipped_with_lessons[0].session_id == "s"
    (by_turn,) = report.turn_by_turn.sessions
    assert (by_turn.probability, by_turn.reason, by_turn.llm_calls) == (
        0.8,
        "Turn 1 says p=0.8.",
        3,
    )
    assert report.turn_by_turn.at_threshold.true_learn == 1
    assert report.llm_calls == 4


async def test_project_scope_and_session_ids_narrow_the_sessions(env):
    await _build(env)
    env.store.context["learn-hit"].append(
        {"id": SESSION_NODE_SET_STATE_ID, "node_set": ["repo:shop"]}
    )

    shop = await module.evaluate_learning_judge(
        env.dataset.id, env.user, project_node_sets_scope=["repo:shop"]
    )
    assert [row.session_id for row in shop.whole_session.sessions] == ["learn-hit"]
    assert shop.excluded.other_project == 6
    assert shop.project_node_sets == ["repo:shop"]

    unpinned = await module.evaluate_learning_judge(
        env.dataset.id, env.user, project_node_sets_scope=[], session_ids=["learn-hit", "skip-hit"]
    )
    assert [row.session_id for row in unpinned.whole_session.sessions] == ["skip-hit"]
    assert (unpinned.sessions_seen, unpinned.excluded.other_project) == (2, 1)


async def test_the_evaluation_writes_nothing(env):
    await _build(env)
    before = {session: [dict(row) for row in rows] for session, rows in env.store.context.items()}

    await module.evaluate_learning_judge(env.dataset.id, env.user, turn_by_turn=True)

    assert env.store.context == before
    for rows in env.store.context.values():
        assert learning_judge.judge_watermark(env.dataset.id).find_row(rows) is None


async def test_the_report_renders_as_text(env):
    await _build(env)

    text = module.render_evaluation(await module.evaluate_learning_judge(env.dataset.id, env.user))

    assert "sessions: 7 seen, 5 evaluated (3 with stored lessons)" in text
    assert "excluded: 1 never distilled (1 of them with traces extracted), 1 without turns" in text
    assert "     0.50       0.67    0.67        0.40       2       1      1      1" in text
    assert "judge said skip, lessons exist (1):\n  skip-miss  p=0.30  lessons=1  Turn 1" in text
    assert "judge said learn, none stored (1):\n  learn-miss  p=0.80" in text
    assert "  0.60-0.80:    1   0.60   1.00" in text


# -- Recorded judgements -------------------------------------------------------------


@pytest_asyncio.fixture
async def database(monkeypatch, tmp_path):
    """A real SQLite store, so the operation row is written and read as on a server."""
    from cognee.infrastructure.databases import relational

    record_module = importlib.import_module("cognee.modules.operations.record_operation")
    engine = SQLAlchemyAdapter(f"sqlite+aiosqlite:///{tmp_path / 'relational.db'}")
    await engine.create_database()
    monkeypatch.setattr(relational, "get_relational_engine", lambda: engine)
    monkeypatch.setattr(record_module, "get_relational_engine", lambda: engine)
    yield engine
    await engine.engine.dispose()


async def test_a_recorded_judgement_gets_its_outcome_once_the_session_is_distilled(
    env, database, monkeypatch
):
    monkeypatch.setattr(learning_judge, "get_session_manager", lambda: env.store)
    monkeypatch.setattr(learning_judge, "resolve_readable_dataset", module.resolve_readable_dataset)
    env.store.qa["s"] = [qa("s-1", "Fix p=0.8", "Fixed.", 5)]
    env.store.qa["quiet"] = [qa("q-1", "Chat p=0.1", "Hi.", 5)]

    judged = await learning_judge.judge_learning_value("s", env.dataset.id, env.user)
    await learning_judge.judge_learning_value("quiet", env.dataset.id, env.user)
    # Without new turns nothing is judged; that row is not a judgement.
    await learning_judge.judge_learning_value("s", env.dataset.id, env.user)

    recorded = await module.recorded_judgements(env.dataset.id, env.user)
    assert [(item.judgement["session_id"], item.outcome_known) for item in recorded] == [
        ("s", False),
        ("quiet", False),
    ]
    assert recorded[0].judgement == judged.model_dump(mode="json")
    assert recorded[0].lessons_stored_since is None

    # Distillation completes for both sessions and stores one lesson for "s".
    user_id = str(env.user.id)
    later = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
    for session_id in ("s", "quiet"):
        await save_distilled_entry_ids(env.store, user_id, session_id, env.dataset.id, ["e"])
        distill_watermark(env.dataset.id).find_row(env.store.context[session_id])["updated_at"] = (
            later
        )
    env.rows.append(lesson_row("s", created_at=datetime.now(timezone.utc) + timedelta(minutes=4)))
    # From an earlier run, and naive as SQLite returns it.
    env.rows.append(lesson_row("s", created_at=datetime(2026, 1, 1)))  # noqa: DTZ001

    recorded = await module.recorded_judgements(env.dataset.id, env.user)
    assert [
        (item.judgement["decision"], item.outcome_known, item.lessons_stored_since)
        for item in recorded
    ] == [("learn", True, 1), ("skip", True, 0)]

    only = await module.recorded_judgements(env.dataset.id, env.user, session_id="quiet")
    assert [item.judgement["session_id"] for item in only] == ["quiet"]
