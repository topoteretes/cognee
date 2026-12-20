"""Memory stats and memory gaps, aggregated from stored operation records.

Runs the real grouped queries against a temporary SQLite database holding the
``pipeline_runs`` and ``queries`` tables. Who may read which row is
``run_visibility``'s job and has its own tests, so it is stood in for here.
"""

import importlib
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import true

from cognee.infrastructure.databases.relational import Base
from cognee.infrastructure.databases.relational.create_relational_engine import (
    create_relational_engine,
)
from cognee.modules.operations.recall_outcome import MISS_NO_MATCH, RECALL_OUTCOME_KEY
from cognee.modules.pipelines.models.PipelineRun import PipelineRun
from cognee.modules.search.models.Query import Query

memory_stats_mod = importlib.import_module("cognee.modules.operations.memory_stats")
memory_gaps_mod = importlib.import_module("cognee.modules.operations.memory_gaps")

pytestmark = pytest.mark.asyncio

DAY = datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)
SINCE, UNTIL = DAY - timedelta(days=1), DAY + timedelta(days=2)
ME, TEAMMATE = uuid4(), uuid4()
DATASET = uuid4()


@pytest_asyncio.fixture
async def store(tmp_path, monkeypatch):
    """Add operation records and questions; every row is visible to the caller."""
    engine = create_relational_engine(
        db_path=str(tmp_path),
        db_name="memory_stats.db",
        db_host="",
        db_port="",
        db_username="",
        db_password="",
        db_provider="sqlite",
    )
    async with engine.engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all, tables=[PipelineRun.__table__, Query.__table__]
        )

    async def everything_is_visible(user_id, dataset_id=None):
        return true(), set()

    async def only_me(user_id):
        return [ME]

    for module in (memory_stats_mod, memory_gaps_mod):
        monkeypatch.setattr(module, "get_relational_engine", lambda: engine)
        monkeypatch.setattr(module, "visible_runs", everything_is_visible)
    monkeypatch.setattr(memory_gaps_mod, "get_visible_user_ids", only_me)

    async def add(*rows):
        async with engine.get_async_session() as session:
            session.add_all(rows)
            await session.commit()

    yield add

    await engine.engine.dispose()


def operation(name, *, at=DAY, seconds=1.0, outcome="succeeded", user=ME, **columns):
    """One operation record, as ``record_operation`` writes it."""
    return PipelineRun(
        pipeline_run_id=uuid4(),
        operation_name=name,
        user_id=user,
        started_at=at,
        ended_at=at + timedelta(seconds=seconds),
        outcome=outcome,
        **columns,
    )


def recall(question=None, *, hit=None, cause=None, asked_by=ME, **columns):
    """A recall record with its recorded outcome, and the history row of its question."""
    run_info = None
    if hit is not None:
        run_info = {RECALL_OUTCOME_KEY: {"hit": hit, "miss_cause": cause}}
        run_info[RECALL_OUTCOME_KEY].update(columns.pop("outcome_facts", {}))
    row = operation("recall", run_info=run_info, **columns)
    if question is None:
        return [row]
    return [row, Query(text=question, user_id=asked_by, operation_id=row.pipeline_run_id)]


async def test_stats_group_calls_by_day_operation_user_and_dataset(store):
    await store(
        operation("recall", seconds=2.0, tokens_in=10, tokens_out=4),
        operation("recall", seconds=4.0, tokens_in=30, tokens_out=6),
        operation("recall", outcome="failed", error_class="NoDataError"),
        operation("remember", dataset_id=DATASET, embedding_tokens=100),
        operation("recall", user=TEAMMATE),
        operation("recall", at=DAY + timedelta(days=1)),
        operation("improve", outcome="noop"),
    )

    stats = await memory_stats_mod.get_memory_stats(ME, SINCE, UNTIL)

    mine = next(
        s
        for s in stats
        if s["operation"] == "recall" and s["user_id"] == str(ME) and "14" in s["day"]
    )
    assert mine["day"] == "2026-12-14"
    assert (mine["calls"], mine["succeeded"], mine["failed"], mine["noop"]) == (3, 2, 1, 0)
    assert mine["duration_seconds_total"] == pytest.approx(7.0, abs=0.01)
    assert mine["duration_seconds_max"] == pytest.approx(4.0, abs=0.01)
    assert (mine["tokens_in"], mine["tokens_out"], mine["embedding_tokens"]) == (40, 10, None)

    by_key = {(s["day"], s["operation"], s["user_id"], s["dataset_id"]): s for s in stats}
    assert len(by_key) == len(stats) == 5
    assert by_key[("2026-12-14", "remember", str(ME), str(DATASET))]["embedding_tokens"] == 100
    assert by_key[("2026-12-14", "recall", str(TEAMMATE), None)]["calls"] == 1
    assert by_key[("2026-12-15", "recall", str(ME), None)]["calls"] == 1
    noop = by_key[("2026-12-14", "improve", str(ME), None)]
    assert (noop["succeeded"], noop["failed"], noop["noop"]) == (0, 0, 1)


async def test_stats_count_only_top_level_operation_records_inside_the_window(store):
    remember = operation("remember", tokens_in=50)
    await store(
        remember,
        # Launched by the remember: its tokens already chain into the parent row.
        operation("improve", parent_operation_id=remember.pipeline_run_id, tokens_in=50),
        # A pipeline row is not an operation record.
        PipelineRun(pipeline_run_id=uuid4(), pipeline_name="cognify_pipeline", started_at=DAY),
        operation("recall", at=SINCE - timedelta(seconds=1)),
        operation("recall", at=UNTIL),
    )

    stats = await memory_stats_mod.get_memory_stats(ME, SINCE, UNTIL)

    assert [(s["operation"], s["calls"], s["tokens_in"]) for s in stats] == [("remember", 1, 50)]


async def test_gaps_report_hit_rate_causes_and_unmeasured_calls(store):
    await store(
        *recall(hit=True),
        *recall(hit=True, outcome_facts={"widened": True}),
        *recall(hit=False, cause=MISS_NO_MATCH),
        *recall(hit=False, cause=MISS_NO_MATCH),
        *recall(hit=False, cause="build_failed"),
        # Recorded before outcomes were kept.
        *recall(),
        # Raised: a failure, whatever was noted before it did.
        *recall(hit=False, cause=MISS_NO_MATCH, outcome="failed", error_class="NoDataError"),
        operation("search", run_info={RECALL_OUTCOME_KEY: {"hit": True, "miss_cause": None}}),
        operation("remember"),
    )

    gaps = await memory_gaps_mod.get_memory_gaps(ME, SINCE, UNTIL)

    assert gaps["recalls"] == 8
    assert (gaps["hits"], gaps["misses"], gaps["failed"], gaps["unmeasured"]) == (3, 3, 1, 1)
    assert gaps["hit_rate"] == pytest.approx(0.5)
    assert gaps["widened"] == 1
    assert gaps["misses_by_cause"] == {MISS_NO_MATCH: 2, "build_failed": 1}
    assert gaps["failed_by_error"] == {"NoDataError": 1}


async def test_gaps_without_measured_calls_have_no_hit_rate(store):
    await store(*recall())

    gaps = await memory_gaps_mod.get_memory_gaps(ME, SINCE, UNTIL)

    assert gaps["hit_rate"] is None
    assert (gaps["recalls"], gaps["unmeasured"]) == (1, 1)
    assert gaps["questions"] == [] and gaps["failed_runs"] == []


async def test_gaps_list_questions_that_missed_or_were_asked_again(store):
    later = DAY + timedelta(hours=3)
    await store(
        *recall("Who owns billing?", hit=False, cause=MISS_NO_MATCH),
        *recall(
            "  who owns BILLING?  ", hit=False, cause=MISS_NO_MATCH, at=DAY + timedelta(hours=1)
        ),
        *recall("Who owns billing?", hit=True, at=later),
        *recall("What is the retry delay?", hit=False, cause=MISS_NO_MATCH),
        *recall("How do we deploy?", hit=True),
        *recall("How do we deploy?", hit=True, at=later),
        # Asked once and answered: not a gap.
        *recall("Where are the docs?", hit=True),
        # Another user's question text is their search history, not the caller's.
        *recall("Teammate secret question", hit=False, cause=MISS_NO_MATCH, asked_by=TEAMMATE),
    )

    gaps = await memory_gaps_mod.get_memory_gaps(ME, SINCE, UNTIL)

    questions = {q["question"]: q for q in gaps["questions"]}
    assert set(questions) == {"who owns billing?", "what is the retry delay?", "how do we deploy?"}
    assert gaps["questions"][0]["question"] == "who owns billing?"

    billing = questions["who owns billing?"]
    assert (billing["asked"], billing["missed"], billing["answered_since"]) == (3, 2, True)
    assert billing["last_asked_at"].startswith("2026-12-14T12:00")
    assert billing["last_missed_at"].startswith("2026-12-14T10:00")

    retry = questions["what is the retry delay?"]
    assert (retry["asked"], retry["missed"], retry["answered_since"]) == (1, 1, False)

    deploy = questions["how do we deploy?"]
    assert (deploy["asked"], deploy["missed"], deploy["last_missed_at"]) == (2, 0, None)


async def test_a_question_logged_once_per_dataset_is_one_ask(store):
    row = operation(
        "recall", run_info={RECALL_OUTCOME_KEY: {"hit": False, "miss_cause": "no_match"}}
    )
    await store(
        row,
        Query(text="Fan-out?", user_id=ME, operation_id=row.pipeline_run_id, dataset_id=uuid4()),
        Query(text="Fan-out?", user_id=ME, operation_id=row.pipeline_run_id, dataset_id=uuid4()),
    )

    gaps = await memory_gaps_mod.get_memory_gaps(ME, SINCE, UNTIL)

    assert [(q["asked"], q["missed"]) for q in gaps["questions"]] == [(1, 1)]


async def test_gaps_list_other_failed_runs_by_name_and_error(store):
    run_id = uuid4()
    await store(
        operation("remember", outcome="failed", error_class="EmbeddingException"),
        operation("remember", outcome="failed", error_class="EmbeddingException"),
        operation("improve", outcome="failed", error_class="LLMError", parent_operation_id=uuid4()),
        # A pipeline run writes several rows; the terminal one carries the outcome.
        PipelineRun(pipeline_run_id=run_id, pipeline_name="cognify_pipeline", started_at=DAY),
        PipelineRun(
            pipeline_run_id=run_id,
            pipeline_name="cognify_pipeline",
            started_at=DAY,
            ended_at=DAY + timedelta(seconds=5),
            outcome="failed",
            error_class="NoDataError",
        ),
        operation("remember"),
        operation("recall", outcome="failed", error_class="NoDataError"),
        operation("remember", outcome="failed", error_class="X", at=UNTIL),
    )

    gaps = await memory_gaps_mod.get_memory_gaps(ME, SINCE, UNTIL)

    assert [(r["name"], r["error_class"], r["count"]) for r in gaps["failed_runs"]] == [
        ("remember", "EmbeddingException", 2),
        ("cognify_pipeline", "NoDataError", 1),
        ("improve", "LLMError", 1),
    ]
    assert gaps["failed_runs"][1]["last_failed_at"].startswith("2026-12-14T09:00:05")
