"""Startup recovery: every pipeline's STARTED runs are rolled back (if the pipeline has a
rollback) and closed as ERRORED with the STARTED row's own metadata; nothing else is touched."""

import asyncio
import importlib
import inspect
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
import pytest_asyncio

from cognee.infrastructure.databases.relational import Base
from cognee.infrastructure.databases.relational.create_relational_engine import (
    create_relational_engine,
)
from cognee.modules.cognify import recovery as recovery_module
from cognee.modules.improve.watermarks import (
    IMPROVE_OPERATION_NAME,
    REVIEW_WATERMARK_KEY,
    has_dataset_changed_since_last_improve,
    watermark_stamp,
)
from cognee.modules.pipelines import run_ownership
from cognee.modules.pipelines.exceptions import AbandonedPipelineRunError
from cognee.modules.pipelines.methods import get_unterminated_pipeline_runs
from cognee.modules.pipelines.methods.get_pipeline_run import get_latest_pipeline_run
from cognee.modules.pipelines.models import PipelineRun, PipelineRunStatus
from cognee.modules.pipelines.operations.get_pipeline_status import get_pipeline_status
from cognee.modules.pipelines.operations.log_pipeline_run_error import log_pipeline_run_error

TWO_HOURS_AGO = datetime.now(timezone.utc) - timedelta(hours=2)
ONE_HOUR_AGO = datetime.now(timezone.utc) - timedelta(hours=1)


class _FakeSession:
    def __init__(self, datasets):
        self._datasets = datasets

    async def get(self, _model, dataset_id):
        return self._datasets.get(dataset_id)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False


class _FakeEngine:
    def __init__(self, datasets):
        self._datasets = datasets

    def get_async_session(self):
        return _FakeSession(self._datasets)


@asynccontextmanager
async def _no_op_context(*_args, **_kwargs):
    yield


def _run(pipeline_name, status=PipelineRunStatus.DATASET_PROCESSING_STARTED, **overrides):
    fields = {
        "id": uuid4(),  # the STARTED row's own id, whose sessions recovery copies
        "pipeline_name": pipeline_name,
        "pipeline_id": uuid4(),
        "dataset_id": uuid4(),
        "pipeline_run_id": uuid4(),
        "status": status,
        "created_at": TWO_HOURS_AGO,
        "started_at": TWO_HOURS_AGO,
        "user_id": uuid4(),
        "tenant_id": uuid4(),
        "run_info": {},
        "origin": "api",
        "parent_operation_id": uuid4(),
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _wire(monkeypatch, runs, datasets, *, rollback_fails=False, users=None, newest_rows=None):
    """Patch the module's collaborators and return the ordered list of calls made.

    ``users`` maps a run's ``user_id`` to the model recovery loads for its
    telemetry; any other id is "not found", so the stored id is sent.
    ``newest_rows`` maps a dataset id to the newest row of the pipeline on it;
    a dataset not in it has its candidate run's own row as its newest.
    """
    calls = []
    users = users or {}
    newest_rows = newest_rows or {}

    async def _newest_row(dataset_id, _pipeline_name):
        if dataset_id in newest_rows:
            return newest_rows[dataset_id]
        return next((run for run in runs if run.dataset_id == dataset_id), None)

    async def _get_user(user_id):
        if user_id not in users:
            raise LookupError(f"Could not find user: {user_id}")
        return users[user_id]

    async def _rollback(**kwargs):
        if rollback_fails:
            raise RuntimeError("graph store unavailable")
        calls.append(("rollback", kwargs))

    async def _log_error(**kwargs):
        # A stale kwarg would be swallowed by recovery's broad except and retried on every startup.
        inspect.signature(log_pipeline_run_error).bind(**kwargs)
        calls.append(("error", kwargs))

    async def _latest_runs():
        return runs

    async def _no_sessions(row_ids):
        return {}

    monkeypatch.setattr(recovery_module, "get_relational_engine", lambda: _FakeEngine(datasets))
    monkeypatch.setattr(recovery_module, "get_unterminated_pipeline_runs", _latest_runs)
    monkeypatch.setattr(recovery_module, "get_pipeline_run_by_dataset", _newest_row)
    monkeypatch.setattr(recovery_module, "set_database_global_context_variables", _no_op_context)
    monkeypatch.setattr(recovery_module, "ROLLBACK_HANDLERS", {"cognify_pipeline": _rollback})
    monkeypatch.setattr(recovery_module, "log_pipeline_run_error", _log_error)
    monkeypatch.setattr(recovery_module, "get_run_session_ids", _no_sessions)
    monkeypatch.setattr(recovery_module, "get_user", _get_user)
    monkeypatch.setattr(recovery_module, "STALE_RUN_MIN_AGE_SECONDS", 3600)
    monkeypatch.setattr(recovery_module, "record_interrupted", AsyncMock())

    @contextmanager
    def claim(run):
        yield SimpleNamespace(closed=False)

    async def latest(run_id):
        return next((run for run in runs if run.pipeline_run_id == run_id), None)

    monkeypatch.setattr(recovery_module, "claim_run_ownership", claim)
    monkeypatch.setattr(recovery_module, "get_latest_pipeline_run", latest)
    return calls


def _dataset_for(run):
    return SimpleNamespace(id=run.dataset_id, owner_id=uuid4())


@pytest.mark.asyncio
async def test_cognify_run_is_rolled_back_then_closed_with_its_own_metadata(monkeypatch):
    run = _run("cognify_pipeline")
    dataset = _dataset_for(run)
    calls = _wire(monkeypatch, [run], {run.dataset_id: dataset})

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    # Rollback first, then the ERRORED row; never the other way round.
    assert [name for name, _ in calls] == ["rollback", "error"]
    rollback = calls[0][1]
    assert rollback["pipeline_run_id"] == run.pipeline_run_id
    assert rollback["dataset"] == dataset
    assert rollback["pipeline_name"] == "cognify_pipeline"

    error = calls[1][1]
    assert isinstance(error["e"], AbandonedPipelineRunError)
    assert error["pipeline_run_id"] == run.pipeline_run_id
    assert error["pipeline_id"] == run.pipeline_id
    assert error["pipeline_name"] == "cognify_pipeline"
    assert error["dataset_id"] == run.dataset_id
    # Everything the STARTED row knew about the run is carried onto the ERRORED row.
    assert error["user_id"] == run.user_id
    assert error["tenant_id"] == run.tenant_id
    assert "user" not in error
    assert error["started_at"] == run.started_at
    assert error["origin"] == "api"
    assert error["parent_operation_id"] == run.parent_operation_id
    # The run is its dataset's newest: its closing row is dated now.
    assert error["created_at"] is None


@pytest.mark.asyncio
async def test_pipeline_without_rollback_is_only_closed(monkeypatch):
    run = _run("add_pipeline")
    calls = _wire(monkeypatch, [run], {run.dataset_id: _dataset_for(run)})

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    assert [name for name, _ in calls] == ["error"]
    error = calls[0][1]
    assert error["pipeline_name"] == "add_pipeline"
    assert isinstance(error["e"], AbandonedPipelineRunError)


@pytest.mark.asyncio
async def test_every_pipeline_with_a_stale_started_run_is_closed(monkeypatch):
    runs = [_run("cognify_pipeline"), _run("add_pipeline"), _run("memify_pipeline")]
    calls = _wire(monkeypatch, runs, {r.dataset_id: _dataset_for(r) for r in runs})

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    closed = sorted(kw["pipeline_name"] for name, kw in calls if name == "error")
    assert closed == ["add_pipeline", "cognify_pipeline", "memify_pipeline"]
    assert sum(1 for name, _ in calls if name == "rollback") == 1


@pytest.mark.asyncio
async def test_sessions_are_read_once_per_pass_and_each_closed_run_gets_its_own(monkeypatch):
    """One pipeline_run_sessions lookup for every candidate, not one per closed run."""
    runs = [_run("memify_pipeline"), _run("add_pipeline"), _run("cognify_pipeline")]
    calls = _wire(monkeypatch, runs, {r.dataset_id: _dataset_for(r) for r in runs})
    lookups = []
    sessions = {runs[0].id: ["chat_1", "chat_2"], runs[1].id: ["chat_1"]}

    async def _sessions(row_ids):
        lookups.append(sorted(row_ids, key=str))
        return sessions

    monkeypatch.setattr(recovery_module, "get_run_session_ids", _sessions)

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    assert lookups == [sorted((r.id for r in runs), key=str)]
    by_name = {kw["pipeline_name"]: kw["session_ids"] for name, kw in calls if name == "error"}
    assert by_name == {
        "memify_pipeline": ("chat_1", "chat_2"),
        "add_pipeline": ("chat_1",),
        "cognify_pipeline": (),
    }


@pytest.mark.asyncio
async def test_only_what_the_query_returns_is_touched(monkeypatch):
    """Selection lives in get_unterminated_pipeline_runs (newest row per run is STARTED);
    recovery closes exactly what it is handed and nothing else."""
    open_run = _run("cognify_pipeline")
    calls = _wire(monkeypatch, [open_run], {open_run.dataset_id: _dataset_for(open_run)})

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    assert [name for name, _ in calls] == ["rollback", "error"]
    assert calls[1][1]["pipeline_run_id"] == open_run.pipeline_run_id


@pytest.mark.asyncio
async def test_user_less_run_is_closed_without_a_user(monkeypatch):
    run = _run("add_pipeline", user_id=None, tenant_id=None, origin=None, parent_operation_id=None)
    calls = _wire(monkeypatch, [run], {run.dataset_id: _dataset_for(run)})

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    error = calls[0][1]
    assert error["user_id"] is None
    assert error["tenant_id"] is None
    assert error["origin"] is None
    assert error["parent_operation_id"] is None


@pytest.mark.asyncio
async def test_failed_rollback_leaves_run_started(monkeypatch):
    """No ERRORED row over graph data that is still there; the next boot retries."""
    run = _run("cognify_pipeline")
    calls = _wire(monkeypatch, [run], {run.dataset_id: _dataset_for(run)}, rollback_fails=True)

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("rollback_fails", [False, True])
async def test_a_closed_runs_unanswered_shards_are_recorded_interrupted(
    monkeypatch, rollback_fails
):
    """Shards the run handed to workers and never heard back from would stay
    pending for good. Only after the rollback: when that fails the run is still
    open, and the next pass comes back to it."""
    run = _run("cognify_pipeline")
    _wire(monkeypatch, [run], {run.dataset_id: _dataset_for(run)}, rollback_fails=rollback_fails)

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    recorded = recovery_module.record_interrupted
    if rollback_fails:
        recorded.assert_not_awaited()
    else:
        recorded.assert_awaited_once_with(run.pipeline_run_id)


@pytest.mark.asyncio
async def test_missing_dataset_is_skipped(monkeypatch):
    run = _run("cognify_pipeline")
    calls = _wire(monkeypatch, [run], {})

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    assert calls == []


@pytest.mark.asyncio
async def test_recent_run_is_treated_as_live(monkeypatch):
    """A STARTED row younger than the floor may belong to a sibling process mid-deploy."""
    run = _run("cognify_pipeline", created_at=datetime.now(timezone.utc) - timedelta(minutes=5))
    calls = _wire(monkeypatch, [run], {run.dataset_id: _dataset_for(run)})

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    assert calls == []


@pytest.mark.asyncio
async def test_one_failure_does_not_stop_the_others(monkeypatch):
    failing = _run("cognify_pipeline")
    healthy = _run("add_pipeline")
    datasets = {
        failing.dataset_id: _dataset_for(failing),
        healthy.dataset_id: _dataset_for(healthy),
    }
    calls = _wire(monkeypatch, [failing, healthy], datasets, rollback_fails=True)

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    assert [kw["pipeline_name"] for name, kw in calls if name == "error"] == ["add_pipeline"]


def _capture_telemetry(monkeypatch):
    """Record every telemetry event recovery emits; settings are stubbed so the
    test needs no provider configuration."""
    import cognee.modules.pipelines.operations.run_tasks_with_telemetry as telemetry_module

    events = []
    monkeypatch.setattr(
        recovery_module,
        "send_telemetry",
        lambda name, user=None, additional_properties=None, **kwargs: events.append(
            (name, user, additional_properties, kwargs)
        ),
    )
    monkeypatch.setattr(
        telemetry_module, "get_current_settings", lambda: {"llm": {"provider": "openai"}}
    )
    return events


@pytest.mark.asyncio
async def test_closing_an_abandoned_run_emits_the_terminal_event_its_process_never_sent(
    monkeypatch,
):
    run = _run("cognify_pipeline")
    events = _capture_telemetry(monkeypatch)
    _wire(monkeypatch, [run], {run.dataset_id: _dataset_for(run)})

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    ((name, user_id, properties, kwargs),) = events
    assert name == "Pipeline Run Errored"
    # Joins to the Started event the dead process sent, in the shape it sent it:
    # pipeline_name is the pipeline id there too.
    assert properties["pipeline_run_id"] == str(run.pipeline_run_id)
    assert properties["pipeline_name"] == str(run.pipeline_id)
    assert properties["exception_type"] == "AbandonedPipelineRunError"
    assert properties["recovered_at_startup"] is True
    assert properties["tenant_id"] == str(run.tenant_id)
    # The dead run's version and provider stack are not known here; its Started
    # event carries them. Nothing of the recovering process is claimed for it.
    assert properties["cognee_version"] == "unknown"
    assert "llm" not in properties and "embedding" not in properties
    assert user_id == run.user_id
    assert kwargs["tenant_id"] == run.tenant_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "has_user,has_tenant", [(True, True), (True, False), (False, True), (False, False)]
)
async def test_recovery_emits_stored_identity_through_the_real_payload_builder(
    monkeypatch, has_user, has_tenant
):
    from cognee.shared import utils

    run = _run(
        "add_pipeline",
        user_id=uuid4() if has_user else None,
        tenant_id=uuid4() if has_tenant else None,
    )
    calls = _wire(monkeypatch, [run], {run.dataset_id: _dataset_for(run)})
    monkeypatch.setenv("ENV", "local")
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.setattr(utils, "get_anonymous_id", lambda: "test-anonymous")
    monkeypatch.setattr(utils, "get_persistent_id", lambda: "test-persistent")
    monkeypatch.setattr(utils, "_get_api_key_tracking_id", lambda: "")
    enqueue = Mock()
    monkeypatch.setattr(utils._telemetry_sender, "enqueue", enqueue)

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    enqueue.assert_called_once()
    payload = enqueue.call_args.args[0]
    assert payload["event_name"] == "Pipeline Run Errored"
    for properties in (payload["properties"], payload["user_properties"]):
        assert properties["user_id"] == str(run.user_id)
        assert properties["tenant_id"] == (
            str(run.tenant_id) if has_tenant else "Single User Tenant"
        )
    assert calls[0][1]["user_id"] == run.user_id
    assert calls[0][1]["tenant_id"] == run.tenant_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failing_component", ["pipeline_run_telemetry_properties", "send_telemetry"]
)
async def test_telemetry_failure_warns_without_interrupting_recovery(
    monkeypatch, failing_component
):
    runs = [_run("add_pipeline"), _run("add_pipeline")]
    calls = _wire(monkeypatch, runs, {run.dataset_id: _dataset_for(run) for run in runs})
    monkeypatch.setattr(
        recovery_module, failing_component, Mock(side_effect=RuntimeError("diagnostic failed"))
    )
    log = Mock()
    monkeypatch.setattr(recovery_module, "logger", log)

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    assert [kwargs["pipeline_run_id"] for name, kwargs in calls if name == "error"] == [
        run.pipeline_run_id for run in runs
    ]
    assert log.warning.call_count == 2
    for call, run in zip(log.warning.call_args_list, runs):
        assert call.args == ("Failed to emit telemetry for recovered run %s", run.pipeline_run_id)
        assert call.kwargs["exc_info"] is True
    log.exception.assert_not_called()


@pytest.mark.asyncio
async def test_a_run_left_started_after_a_failed_rollback_emits_nothing(monkeypatch):
    run = _run("cognify_pipeline")
    events = _capture_telemetry(monkeypatch)
    _wire(monkeypatch, [run], {run.dataset_id: _dataset_for(run)}, rollback_fails=True)

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    assert events == []


@pytest.mark.asyncio
async def test_terminal_run_is_rechecked_after_claim(monkeypatch):
    run = _run("cognify_pipeline")
    calls = _wire(monkeypatch, [run], {run.dataset_id: _dataset_for(run)})

    async def completed(run_id):
        return _run("cognify_pipeline", status=PipelineRunStatus.DATASET_PROCESSING_COMPLETED)

    monkeypatch.setattr(recovery_module, "get_latest_pipeline_run", completed)
    await recovery_module.recover_stale_pipeline_runs_on_startup()
    assert calls == []


@pytest.mark.asyncio
async def test_unverifiable_ownership_is_never_rolled_back(monkeypatch):
    from cognee.modules.pipelines.run_ownership import claim_run_ownership

    run = _run("cognify_pipeline")
    calls = _wire(monkeypatch, [run], {run.dataset_id: _dataset_for(run)})
    monkeypatch.setattr(recovery_module, "claim_run_ownership", claim_run_ownership)
    await recovery_module.recover_stale_pipeline_runs_on_startup()
    assert calls == []


@pytest.mark.asyncio
async def test_recovery_service_revisits_young_runs_and_stops_on_exit(monkeypatch):
    run = _run("add_pipeline", created_at=datetime.now(timezone.utc))
    calls = _wire(monkeypatch, [run], {run.dataset_id: _dataset_for(run)})
    monkeypatch.setattr(recovery_module, "RECOVERY_POLL_SECONDS", 0.01)
    recovered = asyncio.Event()

    async def record(**kwargs):
        calls.append(("error", kwargs))
        run.status = PipelineRunStatus.DATASET_PROCESSING_ERRORED
        recovered.set()

    monkeypatch.setattr(recovery_module, "log_pipeline_run_error", record)
    async with recovery_module.pipeline_recovery_service():
        assert calls == []
        run.created_at = TWO_HOURS_AGO
        await asyncio.wait_for(recovered.wait(), timeout=1)
    assert len(calls) == 1
    await asyncio.sleep(0.03)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_recovering_an_agents_run_attributes_the_agent(monkeypatch):
    """The stored id alone cannot be recognised as an agent; the loaded model can."""
    from cognee.shared import utils

    run = _run("add_pipeline")
    parent_id = uuid4()
    agent = SimpleNamespace(
        id=run.user_id,
        tenant_id=run.tenant_id,
        parent_user_id=parent_id,
        email=f"codex+{parent_id}@cognee.agent",
    )
    _wire(monkeypatch, [run], {run.dataset_id: _dataset_for(run)}, users={run.user_id: agent})
    monkeypatch.setenv("ENV", "local")
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.setattr(utils, "get_anonymous_id", lambda: "test-anonymous")
    monkeypatch.setattr(utils, "get_persistent_id", lambda: "test-persistent")
    monkeypatch.setattr(utils, "_get_api_key_tracking_id", lambda: "")
    enqueue = Mock()
    monkeypatch.setattr(utils._telemetry_sender, "enqueue", enqueue)

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    properties = enqueue.call_args.args[0]["properties"]
    assert properties["user_id"] == str(run.user_id)
    assert properties["is_agent"] is True
    assert properties["agent_owner_id"] == str(parent_id)
    assert properties["agent_plugin"] == "codex"
    assert properties["tenant_id"] == str(run.tenant_id)


@pytest.mark.asyncio
async def test_a_run_a_later_run_has_followed_is_rolled_back_and_closed_beneath_it(monkeypatch):
    run = _run("cognify_pipeline")
    later = _run("cognify_pipeline", dataset_id=run.dataset_id, created_at=ONE_HOUR_AGO)
    calls = _wire(
        monkeypatch,
        [run],
        {run.dataset_id: _dataset_for(run)},
        newest_rows={run.dataset_id: later},
    )

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    assert [name for name, _ in calls] == ["rollback", "error"]
    assert calls[1][1]["created_at"] == TWO_HOURS_AGO + timedelta(microseconds=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("apart", [timedelta(0), timedelta(microseconds=1)])
async def test_a_run_with_no_room_beneath_the_later_run_stays_started(monkeypatch, apart):
    """One microsecond apart is no room either: the closing row would carry the
    later run's own time, and which of the two is then the newest is not defined."""
    run = _run("cognify_pipeline")
    later = _run("cognify_pipeline", dataset_id=run.dataset_id, created_at=run.created_at + apart)
    calls = _wire(
        monkeypatch,
        [run],
        {run.dataset_id: _dataset_for(run)},
        newest_rows={run.dataset_id: later},
    )
    ownerships = []

    @contextmanager
    def claim(_run):
        ownerships.append(SimpleNamespace(closed=False))
        yield ownerships[-1]

    monkeypatch.setattr(recovery_module, "claim_run_ownership", claim)

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    # No ERRORED row and the ownership marker kept: the next pass sees the run again.
    assert [name for name, _ in calls] == ["rollback"]
    assert [ownership.closed for ownership in ownerships] == [False]


@pytest.mark.asyncio
async def test_two_microseconds_beneath_the_later_run_is_room_enough(monkeypatch):
    run = _run("cognify_pipeline")
    later = _run(
        "cognify_pipeline",
        dataset_id=run.dataset_id,
        created_at=run.created_at + timedelta(microseconds=2),
    )
    calls = _wire(
        monkeypatch,
        [run],
        {run.dataset_id: _dataset_for(run)},
        newest_rows={run.dataset_id: later},
    )

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    assert [name for name, _ in calls] == ["rollback", "error"]
    assert calls[1][1]["created_at"] == run.created_at + timedelta(microseconds=1)


@pytest.mark.asyncio
async def test_a_run_with_no_room_keeps_its_marker_and_is_seen_by_the_next_pass(
    monkeypatch, tmp_path
):
    """The same with the real ownership claim: the marker a dead writer left is
    still there after the pass, so the next one claims the run again."""
    monkeypatch.setattr(
        run_ownership,
        "get_base_config",
        lambda: SimpleNamespace(system_root_directory=str(tmp_path)),
    )
    with run_ownership.pipeline_run_ownership() as writer:
        pass  # The writer is gone and its marker is left, as after a crash.
    run = _run("cognify_pipeline", run_info={"recovery_lock": writer.token})
    later = _run("cognify_pipeline", dataset_id=run.dataset_id, created_at=run.created_at)
    calls = _wire(
        monkeypatch,
        [run],
        {run.dataset_id: _dataset_for(run)},
        newest_rows={run.dataset_id: later},
    )
    monkeypatch.setattr(recovery_module, "claim_run_ownership", run_ownership.claim_run_ownership)

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    assert [name for name, _ in calls] == ["rollback"]
    assert run_ownership._lock_path(writer.token).is_dir()

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    # Claimed and rolled back again, and still not closed.
    assert [name for name, _ in calls] == ["rollback", "rollback"]
    assert run_ownership._lock_path(writer.token).is_dir()


_ENGINE_USERS = [
    importlib.import_module(name)
    for name in (
        "cognee.modules.pipelines.operations.log_pipeline_run_error",
        "cognee.modules.pipelines.methods.get_pipeline_run_by_dataset",
        "cognee.modules.pipelines.methods.get_pipeline_run",
        # The improve change check imports the engine from here when it is called.
        "cognee.infrastructure.databases.relational",
    )
]


@pytest_asyncio.fixture
async def runs_engine(tmp_path, monkeypatch):
    """A SQLite engine holding only ``pipeline_runs``, read and written by the real functions."""
    engine = create_relational_engine(
        db_path=str(tmp_path),
        db_name="recovery_test.db",
        db_host="",
        db_port="",
        db_username="",
        db_password="",
        db_provider="sqlite",
    )
    async with engine.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all, tables=[PipelineRun.__table__])
    for module in _ENGINE_USERS:
        monkeypatch.setattr(module, "get_relational_engine", lambda: engine)
    yield engine
    await engine.engine.dispose()


async def _store(engine, *rows):
    async with engine.get_async_session() as session:
        session.add_all(
            [
                PipelineRun(
                    pipeline_run_id=run_id,
                    pipeline_name="cognify_pipeline",
                    pipeline_id=uuid4(),
                    status=status,
                    dataset_id=dataset_id,
                    run_info={},
                    created_at=created_at,
                )
                for run_id, dataset_id, status, created_at in rows
            ]
        )
        await session.commit()


@pytest.mark.asyncio
async def test_closing_a_run_a_later_run_has_followed_leaves_the_datasets_status(runs_engine):
    dataset_id, abandoned, later = uuid4(), uuid4(), uuid4()
    started, completed = (
        PipelineRunStatus.DATASET_PROCESSING_STARTED,
        PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
    )
    await _store(
        runs_engine,
        (abandoned, dataset_id, started, TWO_HOURS_AGO),
        (later, dataset_id, started, ONE_HOUR_AGO),
        (later, dataset_id, completed, ONE_HOUR_AGO + timedelta(minutes=10)),
    )

    await recovery_module._close_as_abandoned(
        await get_latest_pipeline_run(abandoned), SimpleNamespace(id=dataset_id), []
    )

    # The abandoned run is closed, and the dataset still reads as the later run left it.
    closed = await get_latest_pipeline_run(abandoned)
    assert closed.status == PipelineRunStatus.DATASET_PROCESSING_ERRORED
    assert closed.error_class == "AbandonedPipelineRunError"
    assert await get_unterminated_pipeline_runs() == []
    assert await get_pipeline_status([dataset_id], "cognify_pipeline") == {
        str(dataset_id): completed
    }


@pytest.mark.asyncio
async def test_closing_the_datasets_newest_run_makes_it_the_datasets_status(runs_engine):
    dataset_id, earlier, abandoned = uuid4(), uuid4(), uuid4()
    started, completed = (
        PipelineRunStatus.DATASET_PROCESSING_STARTED,
        PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
    )
    await _store(
        runs_engine,
        (earlier, dataset_id, started, TWO_HOURS_AGO),
        (earlier, dataset_id, completed, TWO_HOURS_AGO + timedelta(minutes=10)),
        (abandoned, dataset_id, started, ONE_HOUR_AGO),
    )
    before = datetime.now(timezone.utc)

    await recovery_module._close_as_abandoned(
        await get_latest_pipeline_run(abandoned), SimpleNamespace(id=dataset_id), []
    )

    closed = await get_latest_pipeline_run(abandoned)
    assert closed.created_at.replace(tzinfo=timezone.utc) >= before
    assert await get_unterminated_pipeline_runs() == []
    assert await get_pipeline_status([dataset_id], "cognify_pipeline") == {
        str(dataset_id): PipelineRunStatus.DATASET_PROCESSING_ERRORED
    }


@pytest.mark.asyncio
async def test_a_run_with_no_room_beneath_the_later_run_gets_no_closing_row(runs_engine):
    """On a real table: one microsecond apart, nothing is written and the run is
    still listed as unterminated."""
    dataset_id, abandoned, later = uuid4(), uuid4(), uuid4()
    started, completed = (
        PipelineRunStatus.DATASET_PROCESSING_STARTED,
        PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
    )
    await _store(
        runs_engine,
        (abandoned, dataset_id, started, TWO_HOURS_AGO),
        (later, dataset_id, completed, TWO_HOURS_AGO + timedelta(microseconds=1)),
    )

    with pytest.raises(RuntimeError, match="cannot be closed beneath"):
        await recovery_module._close_as_abandoned(
            await get_latest_pipeline_run(abandoned), SimpleNamespace(id=dataset_id), []
        )

    assert (await get_latest_pipeline_run(abandoned)).status == started
    assert [run.pipeline_run_id for run in await get_unterminated_pipeline_runs()] == [abandoned]
    assert await get_pipeline_status([dataset_id], "cognify_pipeline") == {
        str(dataset_id): completed
    }


@pytest.mark.asyncio
async def test_closing_an_abandoned_run_leaves_the_status_of_a_run_that_overlapped_it(
    runs_engine,
):
    """The other run started before the abandoned one and finished after it. Its
    closing row is still the dataset's newest, so the status stays what it left."""
    dataset_id, overlapping, abandoned = uuid4(), uuid4(), uuid4()
    started, completed = (
        PipelineRunStatus.DATASET_PROCESSING_STARTED,
        PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
    )
    await _store(
        runs_engine,
        (overlapping, dataset_id, started, TWO_HOURS_AGO - timedelta(hours=1)),
        (abandoned, dataset_id, started, TWO_HOURS_AGO),
        (overlapping, dataset_id, completed, ONE_HOUR_AGO),
    )

    await recovery_module._close_as_abandoned(
        await get_latest_pipeline_run(abandoned), SimpleNamespace(id=dataset_id), []
    )

    closed = await get_latest_pipeline_run(abandoned)
    assert closed.status == PipelineRunStatus.DATASET_PROCESSING_ERRORED
    assert closed.created_at.replace(tzinfo=timezone.utc) == TWO_HOURS_AGO + timedelta(
        microseconds=1
    )
    assert await get_unterminated_pipeline_runs() == []
    assert await get_pipeline_status([dataset_id], "cognify_pipeline") == {
        str(dataset_id): completed
    }


async def _store_improve_stamp(engine, dataset_id, stage_started_at) -> None:
    """The row a succeeded improve leaves, with one stage's stamp."""
    async with engine.get_async_session() as session:
        session.add(
            PipelineRun(
                pipeline_run_id=uuid4(),
                operation_name=IMPROVE_OPERATION_NAME,
                outcome="succeeded",
                status=None,
                dataset_id=dataset_id,
                run_info=watermark_stamp(REVIEW_WATERMARK_KEY, "done", stage_started_at),
                created_at=stage_started_at,
                ended_at=stage_started_at + timedelta(minutes=1),
            )
        )
        await session.commit()


@pytest.mark.asyncio
async def test_improve_does_not_count_the_closing_row_dated_beneath_a_later_run(runs_engine):
    """The improve change check counts run rows dated after its stamp. The row
    closing a run that a later run has followed is dated before it, so closing
    that run does not make improve run its stage again."""
    dataset_id, abandoned, later = uuid4(), uuid4(), uuid4()
    started, completed = (
        PipelineRunStatus.DATASET_PROCESSING_STARTED,
        PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
    )
    await _store(
        runs_engine,
        (abandoned, dataset_id, started, TWO_HOURS_AGO),
        (later, dataset_id, started, ONE_HOUR_AGO),
        (later, dataset_id, completed, ONE_HOUR_AGO + timedelta(minutes=10)),
    )
    await _store_improve_stamp(runs_engine, dataset_id, ONE_HOUR_AGO + timedelta(minutes=30))
    assert not await has_dataset_changed_since_last_improve(dataset_id, REVIEW_WATERMARK_KEY)

    await recovery_module._close_as_abandoned(
        await get_latest_pipeline_run(abandoned), SimpleNamespace(id=dataset_id), []
    )

    assert not await has_dataset_changed_since_last_improve(dataset_id, REVIEW_WATERMARK_KEY)


@pytest.mark.asyncio
async def test_improve_counts_the_closing_row_of_the_datasets_newest_run(runs_engine):
    """That row is dated now, after the stamp, as before."""
    dataset_id, abandoned = uuid4(), uuid4()
    await _store(
        runs_engine,
        (abandoned, dataset_id, PipelineRunStatus.DATASET_PROCESSING_STARTED, TWO_HOURS_AGO),
    )
    await _store_improve_stamp(runs_engine, dataset_id, ONE_HOUR_AGO)
    assert not await has_dataset_changed_since_last_improve(dataset_id, REVIEW_WATERMARK_KEY)

    await recovery_module._close_as_abandoned(
        await get_latest_pipeline_run(abandoned), SimpleNamespace(id=dataset_id), []
    )

    assert await has_dataset_changed_since_last_improve(dataset_id, REVIEW_WATERMARK_KEY)


@pytest.mark.asyncio
async def test_unanswered_shards_are_recorded_before_the_run_is_closed(monkeypatch):
    run = _run("cognify_pipeline")
    calls = _wire(monkeypatch, [run], {run.dataset_id: _dataset_for(run)})

    async def record(pipeline_run_id):
        calls.append(("shards", pipeline_run_id))

    monkeypatch.setattr(recovery_module, "record_interrupted", record)

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    assert [name for name, _ in calls] == ["rollback", "shards", "error"]


@pytest.mark.asyncio
async def test_a_run_whose_shards_cannot_be_recorded_stays_open(monkeypatch):
    """A closed run is not looked at again, so closing it first would leave its
    shards pending for good. Left open, the next pass comes back to all of it."""
    run = _run("cognify_pipeline")
    calls = _wire(monkeypatch, [run], {run.dataset_id: _dataset_for(run)})
    monkeypatch.setattr(
        recovery_module,
        "record_interrupted",
        AsyncMock(side_effect=RuntimeError("the database is not answering")),
    )
    ownerships = []

    @contextmanager
    def claim(_run):
        ownerships.append(SimpleNamespace(closed=False))
        yield ownerships[-1]

    monkeypatch.setattr(recovery_module, "claim_run_ownership", claim)

    await recovery_module.recover_stale_pipeline_runs_on_startup()

    # No ERRORED row, and the ownership marker is kept for the next pass.
    assert [name for name, _ in calls] == ["rollback"]
    assert [ownership.closed for ownership in ownerships] == [False]


@pytest.mark.asyncio
async def test_readiness_state():
    """Test the readiness state tracking."""
    from cognee.api.health.readiness_state import (
        ReadinessStatus,
        get_readiness_state,
        reset_readiness_state,
    )

    # Reset to get a fresh state
    reset_readiness_state()
    state = get_readiness_state()

    # Initially recovering
    status = await state.get_status()
    assert status == ReadinessStatus.RECOVERING

    # Mark as ready
    await state.mark_ready()
    status = await state.get_status()
    assert status == ReadinessStatus.READY
    assert await state.is_ready()

    # Reset and mark as failed
    reset_readiness_state()
    state = get_readiness_state()
    await state.mark_failed("Test error")
    status = await state.get_status()
    assert status == ReadinessStatus.FAILED
    assert not await state.is_ready()
    error = await state.get_error()
    assert "Test error" in error


@pytest.mark.asyncio
async def test_recovery_service_does_not_block_startup_and_reports_readiness(monkeypatch):
    """The first recovery pass runs behind the lifespan: the service yields while a
    rollback is still in progress (readiness "recovering"), then reports "ready"."""
    from cognee.api.health.readiness_state import (
        ReadinessStatus,
        get_readiness_state,
        reset_readiness_state,
    )

    reset_readiness_state()
    release = asyncio.Event()

    async def slow_recovery():
        await release.wait()
        return True

    monkeypatch.setattr(recovery_module, "recover_stale_pipeline_runs_on_startup", slow_recovery)
    state = get_readiness_state()
    try:
        async with recovery_module.pipeline_recovery_service():
            assert await state.get_status() == ReadinessStatus.RECOVERING
            release.set()
            for _ in range(100):
                if await state.is_ready():
                    break
                await asyncio.sleep(0.01)
            assert await state.get_status() == ReadinessStatus.READY
    finally:
        reset_readiness_state()


@pytest.mark.asyncio
async def test_failed_rollback_is_not_reported_ready_and_a_later_pass_can_recover(monkeypatch):
    from cognee.api.health.readiness_state import ReadinessState

    state = ReadinessState()
    monkeypatch.setattr(recovery_module, "get_readiness_state", lambda: state)
    run = _run("cognify_pipeline")
    _wire(monkeypatch, [run], {run.dataset_id: _dataset_for(run)}, rollback_fails=True)

    await recovery_module._recover_and_update_readiness()
    assert not await state.is_ready()
    assert await state.get_error() == "Pipeline recovery failed; see server logs."

    _wire(monkeypatch, [run], {run.dataset_id: _dataset_for(run)})
    await recovery_module._recover_and_update_readiness()
    assert await state.is_ready()


@pytest.mark.asyncio
async def test_candidate_loading_failure_is_not_reported_ready(monkeypatch):
    from cognee.api.health.readiness_state import ReadinessState

    state = ReadinessState()
    monkeypatch.setattr(recovery_module, "get_readiness_state", lambda: state)
    monkeypatch.setattr(
        recovery_module,
        "get_unterminated_pipeline_runs",
        AsyncMock(side_effect=RuntimeError("private connection details")),
    )
    await recovery_module._recover_and_update_readiness()
    assert not await state.is_ready()
    assert "private" not in await state.get_error()


@pytest.mark.asyncio
async def test_health_remains_live_while_recovery_is_blocked(monkeypatch):
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from cognee.api.health.readiness_state import ReadinessState
    from cognee.api.v1.health import HealthStatus, health_checker
    from cognee.api.v1.health.routers.get_health_router import get_health_router

    router_module = importlib.import_module("cognee.api.v1.health.routers.get_health_router")
    state = ReadinessState()
    release = asyncio.Event()
    entered = asyncio.Event()

    async def blocked_recovery():
        entered.set()
        await release.wait()
        return True

    monkeypatch.setattr(recovery_module, "get_readiness_state", lambda: state)
    monkeypatch.setattr(router_module, "get_readiness_state", lambda: state)
    monkeypatch.setattr(recovery_module, "recover_stale_pipeline_runs_on_startup", blocked_recovery)
    monkeypatch.setattr(
        health_checker,
        "get_health_status",
        AsyncMock(side_effect=AssertionError("Liveness must not wait on recovery's database")),
    )
    app = FastAPI()
    app.include_router(get_health_router(), prefix="/health")
    async with recovery_module.pipeline_recovery_service():
        await asyncio.wait_for(entered.wait(), timeout=1)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            health = await asyncio.wait_for(client.get("/health"), timeout=1)
            assert health.status_code == 200
            assert health.json()["health"] == HealthStatus.DEGRADED
            assert health.json()["readiness"] == "recovering"
            health_checker.get_health_status.assert_not_awaited()
            assert (await client.get("/health/ready")).status_code == 503
            assert not release.is_set()
