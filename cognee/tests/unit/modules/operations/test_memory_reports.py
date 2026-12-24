"""Memory usage, coverage and health, read from stored records.

Runs the real grouped queries against a temporary SQLite database holding the
tables the reports read. Who may read which row is ``run_visibility``'s job and
has its own tests, so it is stood in for here.
"""

import importlib
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from sqlalchemy import true
from sqlalchemy.dialects import postgresql

from cognee.infrastructure.databases.relational import Base
from cognee.infrastructure.databases.relational.create_relational_engine import (
    create_relational_engine,
)
from cognee.modules.data.models import Dataset
from cognee.modules.integrations.models.IntegrationCredential import IntegrationCredential
from cognee.modules.operations.recall_outcome import MISS_NO_MATCH, RECALL_OUTCOME_KEY
from cognee.modules.pipelines.models.PipelineRun import PipelineRun, PipelineRunStatus
from cognee.modules.search.models.Query import Query

memory_usage_mod = importlib.import_module("cognee.modules.operations.memory_usage")
memory_coverage_mod = importlib.import_module("cognee.modules.operations.memory_coverage")
memory_health_mod = importlib.import_module("cognee.modules.operations.memory_health")
memory_status_mod = importlib.import_module("cognee.modules.cognify.memory_status")
sync_progress_mod = importlib.import_module("cognee.modules.integrations.sync_progress")

pytestmark = pytest.mark.asyncio

DAY = datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)
SINCE, UNTIL = DAY - timedelta(days=1), DAY + timedelta(days=2)
ME, TEAMMATE = uuid4(), uuid4()
DATASET, OTHER_DATASET = uuid4(), uuid4()


@pytest_asyncio.fixture
async def store(tmp_path, monkeypatch):
    """Add rows to the tables the reports read; every run is visible to the caller."""
    engine = create_relational_engine(
        db_path=str(tmp_path),
        db_name="memory_usage.db",
        db_host="",
        db_port="",
        db_username="",
        db_password="",
        db_provider="sqlite",
    )
    async with engine.engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all,
            tables=[
                PipelineRun.__table__,
                Query.__table__,
                IntegrationCredential.__table__,
                Dataset.__table__,
            ],
        )

    async def everything_is_visible(user_id, dataset_id=None):
        return true(), {dataset_id} if dataset_id else {DATASET, OTHER_DATASET}

    async def only_me(user_id):
        return [ME]

    for module in (memory_usage_mod, memory_coverage_mod, memory_health_mod):
        monkeypatch.setattr(module, "get_relational_engine", lambda: engine)
        monkeypatch.setattr(module, "visible_runs", everything_is_visible)
    for module in (memory_status_mod, sync_progress_mod):
        monkeypatch.setattr(module, "get_relational_engine", lambda: engine)
    for module in (memory_coverage_mod, memory_health_mod):
        monkeypatch.setattr(module, "get_visible_user_ids", only_me)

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


async def test_usage_groups_calls_by_day_operation_user_and_dataset(store):
    await store(
        operation("recall", seconds=2.0, tokens_in=10, tokens_out=4),
        operation("recall", seconds=4.0, tokens_in=30, tokens_out=6),
        operation("recall", outcome="failed", error_class="NoDataError"),
        operation("remember", dataset_id=DATASET, embedding_tokens=100),
        operation("recall", user=TEAMMATE),
        operation("recall", at=DAY + timedelta(days=1)),
        operation("improve", outcome="noop"),
    )

    usage = await memory_usage_mod.get_memory_usage(ME, SINCE, UNTIL)

    mine = next(
        s
        for s in usage
        if s["operation"] == "recall" and s["user_id"] == str(ME) and "14" in s["day"]
    )
    assert mine["day"] == "2026-12-14"
    assert (mine["calls"], mine["succeeded"], mine["failed"], mine["noop"]) == (3, 2, 1, 0)
    assert mine["duration_seconds_total"] == pytest.approx(7.0, abs=0.01)
    assert mine["duration_seconds_max"] == pytest.approx(4.0, abs=0.01)
    assert (mine["tokens_in"], mine["tokens_out"], mine["embedding_tokens"]) == (40, 10, None)

    by_key = {(s["day"], s["operation"], s["user_id"], s["dataset_id"]): s for s in usage}
    assert len(by_key) == len(usage) == 5
    assert by_key[("2026-12-14", "remember", str(ME), str(DATASET))]["embedding_tokens"] == 100
    assert by_key[("2026-12-14", "recall", str(TEAMMATE), None)]["calls"] == 1
    assert by_key[("2026-12-15", "recall", str(ME), None)]["calls"] == 1
    noop = by_key[("2026-12-14", "improve", str(ME), None)]
    assert (noop["succeeded"], noop["failed"], noop["noop"]) == (0, 0, 1)


async def test_usage_counts_only_top_level_operation_records_inside_the_window(store):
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

    usage = await memory_usage_mod.get_memory_usage(ME, SINCE, UNTIL)

    assert [(s["operation"], s["calls"], s["tokens_in"]) for s in usage] == [("remember", 1, 50)]


def test_on_postgres_the_day_is_read_in_utc_and_the_duration_is_a_float():
    # A timestamptz is read in the session's time zone, and the epoch of an
    # interval is numeric, which the MCP tool's JSON reply cannot carry.
    def on_postgres(expression) -> str:
        return str(expression.compile(dialect=postgresql.dialect()))

    assert "timezone(" in on_postgres(memory_usage_mod.utc_day("postgresql"))
    assert on_postgres(memory_usage_mod.duration_seconds("postgresql")).startswith("CAST(")
    assert on_postgres(memory_usage_mod.duration_seconds("postgresql")).endswith("AS FLOAT)")


async def test_coverage_reports_hit_rate_causes_and_unmeasured_calls(store):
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

    coverage = await memory_coverage_mod.get_memory_coverage(ME, SINCE, UNTIL)

    assert coverage["recalls"] == 8
    assert (coverage["hits"], coverage["misses"], coverage["failed"], coverage["unmeasured"]) == (
        3,
        3,
        1,
        1,
    )
    assert coverage["hit_rate"] == pytest.approx(0.5)
    assert coverage["widened"] == 1
    assert coverage["misses_by_cause"] == {MISS_NO_MATCH: 2, "build_failed": 1}
    assert coverage["failed_by_error"] == {"NoDataError": 1}


async def test_coverage_without_measured_calls_has_no_hit_rate(store):
    await store(*recall())

    coverage = await memory_coverage_mod.get_memory_coverage(ME, SINCE, UNTIL)

    assert coverage["hit_rate"] is None
    assert (coverage["recalls"], coverage["unmeasured"]) == (1, 1)
    assert coverage["questions"] == [] and "failed_runs" not in coverage


async def test_coverage_lists_questions_that_missed_or_were_asked_again(store):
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
        # Asked once and answered: nothing to report.
        *recall("Where are the docs?", hit=True),
        # Another user's question text is their search history, not the caller's.
        *recall("Teammate secret question", hit=False, cause=MISS_NO_MATCH, asked_by=TEAMMATE),
    )

    coverage = await memory_coverage_mod.get_memory_coverage(ME, SINCE, UNTIL)

    questions = {q["question"]: q for q in coverage["questions"]}
    assert set(questions) == {"who owns billing?", "what is the retry delay?", "how do we deploy?"}
    assert coverage["questions"][0]["question"] == "who owns billing?"

    billing = questions["who owns billing?"]
    assert (billing["asked"], billing["missed"], billing["answered_since"]) == (3, 2, True)
    # With the offset, as health reports its times: SQLite returns none.
    assert billing["last_asked_at"] == "2026-12-14T12:00:00+00:00"
    assert billing["last_missed_at"] == "2026-12-14T10:00:00+00:00"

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

    coverage = await memory_coverage_mod.get_memory_coverage(ME, SINCE, UNTIL)

    assert [(q["asked"], q["missed"]) for q in coverage["questions"]] == [(1, 1)]


async def test_health_lists_failed_runs_that_are_not_recalls_by_name_and_error(store):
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

    health = await memory_health_mod.get_memory_health(ME, SINCE, UNTIL)

    assert [(r["name"], r["error_class"], r["count"]) for r in health["failed_runs"]] == [
        ("remember", "EmbeddingException", 2),
        ("cognify_pipeline", "NoDataError", 1),
        ("improve", "LLMError", 1),
    ]
    assert health["failed_runs"][1]["last_failed_at"].startswith("2026-12-14T09:00:05")
    assert health["status"] == "degraded"


def connection(account, *, synced_ago=None, sync_status=None, user=ME, provider="slack", **columns):
    """An integration connection whose last sync finished ``synced_ago`` before now."""
    now = datetime.now(timezone.utc)
    return IntegrationCredential(
        id=uuid4(),
        user_id=user,
        provider=provider,
        provider_account_id=account,
        account_label=account,
        ciphertext=b"-",
        nonce=b"-",
        last_synced_at=now - synced_ago if synced_ago else None,
        sync_status=sync_status,
        **columns,
    )


def sync_run(credential, state, *, reason=None, dataset_id=None, started_ago=timedelta(hours=1)):
    """A sync run as ``SyncProgressReporter`` stores it."""
    run_id = uuid4()
    started = datetime.now(timezone.utc) - started_ago
    ended = started + timedelta(minutes=1)
    return PipelineRun(
        id=run_id,
        pipeline_run_id=run_id,
        user_id=credential.user_id,
        tenant_id=credential.workspace_id,
        operation_name=sync_progress_mod.OPERATION_NAME,
        created_at=started,
        started_at=started,
        ended_at=ended,
        dataset_id=dataset_id,
        run_info={
            "sync_progress": sync_progress_mod.SyncProgress(
                run_id=run_id,
                provider=credential.provider,
                credential_id=credential.id,
                dataset_id=dataset_id,
                state=state,
                phase="finalizing",
                reason=reason,
                started_at=started,
                phase_started_at=started,
                updated_at=ended,
                ended_at=ended,
            ).model_dump(mode="json")
        },
    )


def pipeline_run(dataset_id, name, status, *, at=DAY, **columns):
    return PipelineRun(
        pipeline_run_id=uuid4(),
        pipeline_name=name,
        dataset_id=dataset_id,
        status=status,
        created_at=at,
        **columns,
    )


async def test_health_reports_each_source_with_its_last_sync_and_issues(store):
    healthy = connection("acme", synced_ago=timedelta(hours=2), sync_status="ok")
    never = connection("beta")
    degraded = connection("gamma", synced_ago=timedelta(hours=1), sync_status="degraded")
    failing = connection("omega", synced_ago=timedelta(days=3), sync_status="ok", provider="github")
    await store(
        healthy,
        never,
        degraded,
        failing,
        # Another user's connection, and one the owner disconnected.
        connection("theirs", synced_ago=timedelta(hours=1), user=TEAMMATE),
        connection("gone", status="revoked"),
        sync_run(healthy, "failed", reason="provider_error", started_ago=timedelta(days=1)),
        # Ended before the stamp of 2 hours ago, so the stamp is the last sync.
        sync_run(healthy, "succeeded", dataset_id=DATASET, started_ago=timedelta(hours=3)),
        sync_run(failing, "succeeded", started_ago=timedelta(days=3)),
        sync_run(failing, "failed", reason="rate_limited", dataset_id=OTHER_DATASET),
    )

    health = await memory_health_mod.get_memory_health(ME, SINCE, UNTIL)

    sources = {source["account"]: source for source in health["sources"]}
    # By provider, then account.
    assert list(sources) == ["omega", "acme", "beta", "gamma"]
    assert sources["acme"]["connection_id"] == str(healthy.id)
    assert sources["acme"]["provider"] == "slack"
    assert sources["acme"]["sync_status"] == "ok"
    assert sources["acme"]["seconds_since_sync"] == pytest.approx(7200, abs=60)
    assert datetime.fromisoformat(sources["acme"]["last_synced_at"]) == healthy.last_synced_at
    assert sources["acme"]["latest_sync"]["state"] == "succeeded"
    assert sources["acme"]["latest_sync"]["phase"] == "finalizing"
    assert sources["acme"]["latest_sync"]["dataset_id"] == str(DATASET)
    assert set(sources["acme"]["latest_sync"]) == {
        "state",
        "phase",
        "reason",
        "started_at",
        "ended_at",
        "dataset_id",
    }
    assert sources["acme"]["issues"] == []

    assert sources["beta"]["issues"] == ["never_synced"]
    assert (sources["beta"]["last_synced_at"], sources["beta"]["seconds_since_sync"]) == (
        None,
        None,
    )
    assert sources["beta"]["latest_sync"] is None
    assert sources["gamma"]["issues"] == ["sync_degraded"]
    assert sources["omega"]["issues"] == ["sync_failed:rate_limited"]
    assert sources["omega"]["latest_sync"]["reason"] == "rate_limited"
    assert health["status"] == "degraded"
    assert before_now(health["checked_at"])


def before_now(moment: str) -> bool:
    return datetime.fromisoformat(moment) <= datetime.now(timezone.utc)


@pytest.mark.parametrize("state", ["partial", "blocked", "cancelled"])
async def test_health_names_a_sync_that_ended_unfinished_with_or_without_a_reason(store, state):
    source = connection("acme", synced_ago=timedelta(hours=1))
    await store(source, sync_run(source, state))

    health = await memory_health_mod.get_memory_health(ME, SINCE, UNTIL)

    assert health["sources"][0]["issues"] == [f"sync_{state}"]


async def test_health_calls_a_source_stale_only_when_given_an_age(store):
    await store(
        connection("old", synced_ago=timedelta(days=3)),
        connection("recent", synced_ago=timedelta(hours=1)),
    )

    unbounded = await memory_health_mod.get_memory_health(ME, SINCE, UNTIL)
    bounded = await memory_health_mod.get_memory_health(
        ME, SINCE, UNTIL, stale_after=timedelta(days=1)
    )

    assert [source["issues"] for source in unbounded["sources"]] == [[], []]
    assert unbounded["sources"][0]["seconds_since_sync"] == pytest.approx(3 * 86400, abs=60)
    assert unbounded["status"] == "ok"
    assert {s["account"]: s["issues"] for s in bounded["sources"]} == {
        "old": ["stale"],
        "recent": [],
    }
    assert bounded["status"] == "degraded"


async def test_a_succeeded_sync_run_is_a_last_sync_for_a_connection_with_no_stamp(store):
    """Slack's sync writes its runs and never stamps the connection row."""
    unstamped = connection("slack")
    await store(unstamped, sync_run(unstamped, "succeeded", started_ago=timedelta(hours=2)))

    health = await memory_health_mod.get_memory_health(
        ME, SINCE, UNTIL, stale_after=timedelta(days=1)
    )

    (source,) = health["sources"]
    assert source["issues"] == []
    assert source["seconds_since_sync"] == pytest.approx(2 * 3600 - 60, abs=30)
    assert health["status"] == "ok"


async def test_a_sync_run_that_did_not_succeed_is_not_a_last_sync(store):
    unstamped = connection("slack")
    await store(unstamped, sync_run(unstamped, "failed", reason="provider_error"))

    health = await memory_health_mod.get_memory_health(ME, SINCE, UNTIL)

    (source,) = health["sources"]
    assert source["last_synced_at"] is None
    assert source["issues"] == ["never_synced", "sync_failed:provider_error"]


async def test_health_calls_a_source_that_never_synced_stale_when_given_an_age(store):
    await store(connection("acme"))

    health = await memory_health_mod.get_memory_health(
        ME, SINCE, UNTIL, stale_after=timedelta(days=1)
    )

    assert health["sources"][0]["issues"] == ["never_synced", "stale"]


async def test_health_of_one_dataset_lists_the_sources_that_last_synced_into_it(store):
    here = connection("here", synced_ago=timedelta(hours=1))
    elsewhere = connection("elsewhere", synced_ago=timedelta(hours=1))
    moved = connection("moved", synced_ago=timedelta(hours=1))
    await store(
        here,
        elsewhere,
        moved,
        connection("never"),
        Dataset(id=DATASET, name="docs", owner_id=ME),
        Dataset(id=OTHER_DATASET, name="code", owner_id=ME),
        sync_run(here, "succeeded", dataset_id=DATASET),
        sync_run(elsewhere, "succeeded", dataset_id=OTHER_DATASET),
        sync_run(moved, "succeeded", dataset_id=DATASET, started_ago=timedelta(days=1)),
        sync_run(moved, "succeeded", dataset_id=OTHER_DATASET),
    )

    health = await memory_health_mod.get_memory_health(ME, SINCE, UNTIL, DATASET)

    assert [source["account"] for source in health["sources"]] == ["here"]
    assert [dataset["name"] for dataset in health["datasets"]] == ["docs"]


async def test_health_reports_each_dataset_with_its_memory_state_and_last_build(store):
    built = DAY + timedelta(hours=2)
    await store(
        Dataset(id=DATASET, name="docs", owner_id=ME),
        Dataset(id=OTHER_DATASET, name="code", owner_id=ME),
        # Not readable by the caller.
        Dataset(id=uuid4(), name="private", owner_id=TEAMMATE),
        pipeline_run(DATASET, "cognify_pipeline", PipelineRunStatus.DATASET_PROCESSING_STARTED),
        pipeline_run(
            DATASET, "cognify_pipeline", PipelineRunStatus.DATASET_PROCESSING_COMPLETED, at=built
        ),
        pipeline_run(
            DATASET,
            "add_pipeline",
            PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
            at=built - timedelta(hours=1),
        ),
    )

    health = await memory_health_mod.get_memory_health(ME, SINCE, UNTIL)

    code, docs = health["datasets"]
    assert (code["name"], docs["name"]) == ("code", "docs")
    assert UUID(docs["dataset_id"]) == DATASET
    assert (docs["state"], docs["search_level"]) == ("ready", "graph")
    assert (docs["searchable"], docs["graph_ready"], docs["error_class"]) == (True, True, None)
    assert datetime.fromisoformat(docs["last_built_at"]) == built
    assert (code["state"], code["searchable"], code["last_built_at"]) == ("empty", False, None)
    assert code["message"]
    assert health["status"] == "ok"
    assert (health["sources"], health["failed_runs"]) == ([], [])


async def test_health_is_degraded_by_a_dataset_whose_build_failed(store):
    await store(
        Dataset(id=DATASET, name="docs", owner_id=ME),
        pipeline_run(
            DATASET,
            "cognify_pipeline",
            PipelineRunStatus.DATASET_PROCESSING_ERRORED,
            error_class="LLMError",
            error_message="quota",
        ),
    )

    # The failed build is outside the window of failed runs; the state is read as of now.
    health = await memory_health_mod.get_memory_health(
        ME, UNTIL, UNTIL + timedelta(days=1), DATASET
    )

    (docs,) = health["datasets"]
    assert (docs["state"], docs["error_class"], docs["error_message"]) == (
        "extraction_failed",
        "LLMError",
        "quota",
    )
    assert docs["last_built_at"] is None
    assert health["failed_runs"] == []
    assert health["status"] == "degraded"
