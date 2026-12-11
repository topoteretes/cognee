"""Orchestration tests for improve(): order, gates, lock, fatal/errored, background.

All stages are fakes; nothing below the orchestrator runs.
"""

import asyncio
import importlib
from uuid import uuid4

import pytest

from cognee.infrastructure.locks.dataset_lock import get_dataset_lock
from cognee.modules.improve import (
    REASON_ABORTED_BY_FATAL_STAGE,
    REASON_DISABLED_BY_CONFIG,
    REASON_NO_SESSION_IDS,
    ImproveResult,
)
from cognee.modules.improve.result import STAGE_RESULTS_RUN_INFO_KEY, StageResult
from cognee.modules.observability import COGNEE_IMPROVE_STAGES
from cognee.modules.pipelines.exceptions import AfterRunHookError
from cognee.modules.pipelines.models.PipelineRunInfo import (
    PipelineRunAlreadyCompleted,
    PipelineRunCompleted,
    PipelineRunErrored,
)

from .conftest import FakeStage

session_lock = importlib.import_module("cognee.infrastructure.locks.session_lock")


async def _claim_is_free(keys) -> bool:
    """Whether the improve claim on ``keys`` can be taken right now."""
    try:
        await asyncio.wait_for(session_lock.acquire_improve_lock_many(keys), 0.1)
    except asyncio.TimeoutError:
        return False
    await session_lock.release_improve_lock_many(keys)
    return True


async def _settle():
    for _ in range(10):
        await asyncio.sleep(0)


async def _dataset_lock(harness):
    return await get_dataset_lock(harness.dataset.id)


async def _dataset_lock_is_free(harness) -> bool:
    return not (await _dataset_lock(harness)).locked()


async def _waits_while_held(harness, *, sessions=(), dataset=False, **improve_kwargs):
    """Run improve while ``sessions`` are claimed and/or the dataset lock is held
    (as another run would hold them): it must wait, then finish."""
    # Acquired on the lock itself, not via dataset_lock(): that would mark the
    # dataset held in this context, and the improve task would inherit the mark.
    lock = await _dataset_lock(harness) if dataset else None
    if lock is not None:
        await lock.acquire()
    await session_lock.acquire_improve_lock_many(sessions)
    task = asyncio.create_task(harness.improve(**improve_kwargs))
    await _settle()
    try:
        assert not task.done()
    finally:
        await session_lock.release_improve_lock_many(sessions)
        if lock is not None:
            lock.release()
    return await asyncio.wait_for(task, 1)


def _memify_shim():
    # The package re-exports the memify() function under the submodule's name.
    return importlib.import_module("cognee.api.v1.memify.memify")


def _run_info(cls, dataset_id, **extra):
    return cls(pipeline_run_id=uuid4(), dataset_id=dataset_id, dataset_name="docs", **extra)


@pytest.mark.asyncio
async def test_stages_run_in_registry_order_and_result_lists_each(harness):
    calls = []
    stages = harness.use_stages(
        [FakeStage(f"s{i}", calls=calls) for i in range(1, 5)],
    )

    result = await harness.improve()

    assert isinstance(result, ImproveResult)
    assert calls == ["s1", "s2", "s3", "s4"]
    assert [s.stage for s in result.stages] == [stage.name for stage in stages]
    assert all(s.status == "completed" for s in result.stages)
    assert result.status == "completed"
    assert result.finished is True
    assert result.dataset_id == harness.dataset.id
    assert result.dataset_name == "docs"
    # Every stage saw the same frozen inputs, carrying the resolved id, never the name.
    inputs = stages[0].seen_inputs[0]
    assert inputs.dataset_id == harness.dataset.id
    assert inputs.dataset is harness.dataset
    assert not hasattr(inputs, "run_in_background")
    assert harness.resolve_calls == ["docs"]  # resolved exactly once


@pytest.mark.asyncio
async def test_gate_reasons(harness):
    calls = []
    harness.set_config(stages_disabled=["disabled_one"])
    stages = harness.use_stages(
        [
            FakeStage("needs_sessions", needs_sessions=True, calls=calls),
            FakeStage("disabled_one", calls=calls),
            FakeStage("own_gate", gate_reason="opt_in_disabled", calls=calls),
            FakeStage("runs", calls=calls),
        ]
    )

    result = await harness.improve()  # no session_ids

    by_name = {s.stage: s for s in result.stages}
    assert by_name["needs_sessions"].status == "skipped"
    assert by_name["needs_sessions"].reason == REASON_NO_SESSION_IDS
    assert by_name["disabled_one"].status == "skipped"
    assert by_name["disabled_one"].reason == REASON_DISABLED_BY_CONFIG
    assert by_name["own_gate"].status == "skipped"
    assert by_name["own_gate"].reason == "opt_in_disabled"
    assert by_name["runs"].status == "completed"
    assert calls == ["runs"]
    # Run-level gates short-circuit before the stage's own gate is consulted.
    assert stages[0].gate_calls == 0
    assert stages[1].gate_calls == 0
    assert stages[2].gate_calls == 1


@pytest.mark.asyncio
async def test_unknown_disabled_stage_name_fails_loudly(harness):
    harness.use_stages([FakeStage("real_stage")])
    harness.set_config(stages_disabled=["real_stag"])  # one typo

    with pytest.raises(ValueError, match="real_stag"):
        await harness.improve()


@pytest.mark.asyncio
async def test_fatal_stage_cannot_be_disabled_by_config(harness):
    calls = []
    harness.use_stages([FakeStage("fatal_one", fatal=True, calls=calls)])
    harness.set_config(stages_disabled=["fatal_one"])

    with pytest.raises(ValueError, match="fatal"):
        await harness.improve()

    assert calls == []


@pytest.mark.asyncio
async def test_session_stage_runs_when_session_ids_given(harness):
    calls = []
    harness.use_stages([FakeStage("needs_sessions", needs_sessions=True, calls=calls)])

    result = await harness.improve(session_ids=["chat_1", "chat_2"])

    assert calls == ["needs_sessions"]
    assert result.session_ids == ["chat_1", "chat_2"]
    assert result.stages[0].status == "completed"


@pytest.mark.asyncio
async def test_explicit_improve_is_never_gated_by_the_auto_improve_admission(harness):
    """The host's admission check decides about the improves remember() starts
    on its own. A caller who asks for an improve gets one."""
    from cognee.modules.improve import (
        clear_auto_improve_admission,
        register_auto_improve_admission,
    )

    asked = []

    async def out_of_credit(**context):
        asked.append(context)
        return "insufficient_credits"

    calls = []
    harness.use_stages([FakeStage("a", calls=calls), FakeStage("b", calls=calls)])
    register_auto_improve_admission(out_of_credit)
    try:
        result = await harness.improve(session_ids=["chat_1"])
    finally:
        clear_auto_improve_admission()

    assert asked == []
    assert calls == ["a", "b"]
    assert result.status == "completed"


@pytest.mark.asyncio
async def test_a_held_claim_makes_improve_wait_then_run_every_stage(harness):
    calls = []
    harness.use_stages([FakeStage("a", calls=calls), FakeStage("b", calls=calls)])

    result = await _waits_while_held(harness, dataset=True)

    assert result.status == "completed"
    assert calls == ["a", "b"]
    assert harness.span.attributes[COGNEE_IMPROVE_STAGES] == "a=completed,b=completed"


@pytest.mark.asyncio
async def test_lock_is_keyed_to_session_ids_and_the_dataset(harness):
    calls = []
    harness.use_stages([FakeStage("a", calls=calls)])
    # Another run holding one of our sessions makes us wait. Session keys carry
    # the user id: session state is scoped per (user, session) everywhere.
    session_key = f"session:{harness.user.id}:chat_2"
    await _waits_while_held(harness, sessions=[session_key], session_ids=["chat_1", "chat_2"])

    # A DIFFERENT user's session of the same name never makes us wait.
    other_users_key = f"session:{uuid4()}:chat_1"
    await session_lock.acquire_improve_lock_many([other_users_key])
    try:
        await asyncio.wait_for(harness.improve(session_ids=["chat_1"]), 1)
    finally:
        await session_lock.release_improve_lock_many([other_users_key])

    # Anything holding the dataset's lock (another improve, a cognify) makes a
    # session-keyed run wait too: they must never write concurrently.
    await _waits_while_held(harness, dataset=True, session_ids=["chat_1", "chat_2"])

    assert calls == ["a", "a", "a"]
    # And every claim — sessions and dataset — is released afterwards.
    assert await _claim_is_free(
        [f"session:{harness.user.id}:chat_1", f"session:{harness.user.id}:chat_2"]
    )
    assert await _dataset_lock_is_free(harness)


@pytest.mark.asyncio
async def test_fatal_stage_stops_run_and_raises_with_partial_result(harness):
    calls = []
    boom = RuntimeError("persist failed")
    harness.use_stages(
        [
            FakeStage("first", calls=calls),
            FakeStage("fatal_one", fatal=True, run=lambda _i: boom, calls=calls),
            FakeStage("after_fatal", calls=calls),
            FakeStage("last", calls=calls),
        ]
    )

    with pytest.raises(RuntimeError) as excinfo:
        await harness.improve()

    assert calls == ["first", "fatal_one"]
    partial = excinfo.value.improve_result
    assert isinstance(partial, ImproveResult)
    assert [(s.stage, s.status) for s in partial.stages] == [
        ("first", "completed"),
        ("fatal_one", "errored"),
        ("after_fatal", "skipped"),
        ("last", "skipped"),
    ]
    assert partial.stages[1].error == "RuntimeError: persist failed"
    assert partial.stages[2].reason == REASON_ABORTED_BY_FATAL_STAGE
    assert partial.status == "errored"
    # The lock was released on the way out.
    assert await _dataset_lock_is_free(harness)
    assert harness.span.attributes[COGNEE_IMPROVE_STAGES] == (
        "first=completed,fatal_one=errored,after_fatal=skipped,last=skipped"
    )


@pytest.mark.asyncio
async def test_fatal_stage_reporting_errored_run_info_also_stops_run(harness):
    calls = []
    errored = _run_info(
        PipelineRunErrored, harness.dataset.id, error_class="X", error_message="lost"
    )
    harness.use_stages(
        [
            FakeStage(
                "fatal_one",
                fatal=True,
                run=lambda _i: StageResult.from_pipeline_run("fatal_one", {"d": errored}),
                calls=calls,
            ),
            FakeStage("after", calls=calls),
        ]
    )

    with pytest.raises(Exception) as excinfo:
        await harness.improve()

    partial = excinfo.value.improve_result
    assert calls == ["fatal_one"]
    assert partial.stages[0].status == "errored"
    assert partial.stages[0].error == "lost"
    assert partial.stages[1].reason == REASON_ABORTED_BY_FATAL_STAGE


@pytest.mark.asyncio
async def test_a_failed_step_after_the_fatal_stages_cognify_does_not_stop_the_run(harness):
    """The fatal stage's data is stored, so it is recorded as errored and the rest runs."""
    calls = []
    failure = AfterRunHookError([(uuid4(), "ds", "RuntimeError: compaction")])
    harness.use_stages(
        [
            FakeStage("fatal_one", fatal=True, run=lambda _i: failure, calls=calls),
            FakeStage("after", calls=calls),
        ]
    )

    result = await harness.improve()

    assert calls == ["fatal_one", "after"]
    assert result.stages[0].status == "errored"
    assert result.stages[0].exception is failure
    assert result.stages[1].status == "completed"
    assert result.status == "errored"


@pytest.mark.asyncio
async def test_errored_non_fatal_stage_records_and_continues(harness):
    calls = []
    harness.use_stages(
        [
            FakeStage("flaky", run=lambda _i: ValueError("nope"), calls=calls),
            FakeStage("next", calls=calls),
        ]
    )

    result = await harness.improve()

    assert calls == ["flaky", "next"]
    assert result.stages[0].status == "errored"
    assert result.stages[0].error == "ValueError: nope"
    assert result.stages[1].status == "completed"
    assert result.status == "errored"


@pytest.mark.asyncio
async def test_stage_status_is_derived_from_pipeline_run_info(harness):
    ds = harness.dataset.id
    completed = _run_info(PipelineRunCompleted, ds)
    already = _run_info(PipelineRunAlreadyCompleted, ds)
    errored = _run_info(PipelineRunErrored, ds, error_message="bad")
    harness.use_stages(
        [
            FakeStage("a", run=lambda _i: StageResult.from_pipeline_run("a", {ds: completed})),
            FakeStage("b", run=lambda _i: StageResult.from_pipeline_run("b", {ds: already})),
            FakeStage("c", run=lambda _i: StageResult.from_pipeline_run("c", errored)),
        ]
    )

    result = await harness.improve()

    assert [s.status for s in result.stages] == ["completed", "already_completed", "errored"]
    assert result.stages[0].run is completed
    assert result.stages[2].error == "bad"
    assert result.stages[0].duration_ms >= 0


@pytest.mark.asyncio
async def test_background_mode_runs_all_stages_under_one_lock(harness):
    calls = []
    release = asyncio.Event()

    async def slow_stage(_inputs):
        await release.wait()
        return StageResult.completed("slow", items=1)

    harness.use_stages(
        [
            FakeStage("slow", run=slow_stage, calls=calls),
            FakeStage("after_slow", calls=calls),
        ]
    )

    result = await harness.improve(run_in_background=True)

    assert result.status == "running"
    assert result.background is True
    assert result.stages == []
    assert harness.span.attributes[COGNEE_IMPROVE_STAGES] == "background"
    # The whole run, not one stage, is what holds the claim.
    await asyncio.sleep(0)
    assert not await _dataset_lock_is_free(harness)
    assert calls == ["slow"]
    assert "after_slow" not in calls

    release.set()
    finished = await result.wait()

    assert finished is result
    assert result.status == "completed"
    assert calls == ["slow", "after_slow"]
    assert [s.stage for s in result.stages] == ["slow", "after_slow"]
    assert await _dataset_lock_is_free(harness)
    # No stage was told about background mode.
    assert not hasattr(harness.improve_mod.DEFAULT_STAGES[0].seen_inputs[0], "run_in_background")


@pytest.mark.asyncio
async def test_background_fatal_error_is_recorded_not_raised(harness):
    harness.use_stages(
        [
            FakeStage("fatal_one", fatal=True, run=lambda _i: RuntimeError("boom")),
            FakeStage(
                "after",
            ),
        ]
    )

    result = await harness.improve(run_in_background=True)
    await result.wait()

    assert result.status == "errored"
    assert result.error == "RuntimeError: boom"
    assert [s.status for s in result.stages] == ["errored", "skipped"]
    assert await _dataset_lock_is_free(harness)


@pytest.mark.asyncio
async def test_clean_foreground_run_leaves_the_operation_close_to_the_recorder(harness):
    harness.use_stages([FakeStage("a")])

    await harness.improve()

    operation = harness.operations[-1]
    assert operation.close_deferred is False
    assert operation.outcome is None  # record_operation writes "succeeded" on clean exit
    assert harness.finish_calls == []


@pytest.mark.asyncio
async def test_errored_non_fatal_run_marks_the_operation_failed(harness):
    from cognee.modules.pipelines.models import OperationOutcome

    harness.use_stages(
        [
            FakeStage("flaky", run=lambda _i: ValueError("nope")),
            FakeStage("next"),
        ]
    )

    result = await harness.improve()

    assert result.status == "errored"
    # The stage-8 watermark trusts the operation row, so a run with an errored
    # stage must not be recorded as a succeeded improve.
    assert harness.operations[-1].outcome == OperationOutcome.FAILED


@pytest.mark.asyncio
async def test_all_skipped_run_records_a_noop_operation_row(harness):
    """Nothing ran (e.g. sessionless with triplet_embedding off): not a watermark.

    Otherwise enabling triplet_embedding later finds "no writes since the last
    succeeded improve" and never enriches the data ingested before the flip.
    """
    from cognee.modules.pipelines.models import OperationOutcome

    harness.use_stages(
        [FakeStage("a", gate_reason="nope"), FakeStage("b", gate_reason="nope")],
    )

    result = await harness.improve()

    assert result.status == "skipped"
    assert harness.operations[-1].outcome == OperationOutcome.NOOP


@pytest.mark.asyncio
async def test_background_run_defers_the_operation_close_until_the_run_ends(harness):
    release = asyncio.Event()

    async def slow_stage(_inputs):
        await release.wait()
        return StageResult.completed("slow")

    harness.use_stages([FakeStage("slow", run=slow_stage)])

    result = await harness.improve(run_in_background=True)

    operation = harness.operations[-1]
    assert operation.close_deferred is True
    await asyncio.sleep(0)
    assert harness.finish_calls == []  # no row at launch: the run has not ended

    release.set()
    await result.wait()

    assert [call["context"] for call in harness.finish_calls] == [operation]
    assert harness.finish_calls[0]["error"] is None
    # The stage the run's own operation id was handed to (via inputs) matches.
    stage = harness.improve_mod.DEFAULT_STAGES[0]
    assert stage.seen_inputs[0].improve_operation_id == operation.operation_id


@pytest.mark.asyncio
async def test_background_fatal_closes_the_operation_with_the_error(harness):
    harness.use_stages(
        [FakeStage("fatal_one", fatal=True, run=lambda _i: RuntimeError("boom"))],
    )

    result = await harness.improve(run_in_background=True)
    await result.wait()

    assert len(harness.finish_calls) == 1
    assert isinstance(harness.finish_calls[0]["error"], RuntimeError)


@pytest.mark.asyncio
async def test_cancelled_background_run_still_closes_the_operation(harness):
    """CancelledError is not an Exception: it must propagate, yet the deferred
    row write still has to happen or the run leaves no trace in pipeline_runs."""
    running = asyncio.Event()

    async def blocked_stage(_inputs):
        running.set()
        await asyncio.Event().wait()  # blocks until cancelled

    harness.use_stages([FakeStage("slow", run=blocked_stage)])

    result = await harness.improve(run_in_background=True)
    await running.wait()
    result._task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await result._task

    assert [call["context"] for call in harness.finish_calls] == [harness.operations[-1]]
    assert isinstance(harness.finish_calls[0]["error"], asyncio.CancelledError)
    # execute_stages' own finally still released the lock during cancellation.
    assert await _dataset_lock_is_free(harness)


@pytest.mark.asyncio
async def test_telemetry_puts_session_ids_under_the_sanitized_key(harness):
    """send_telemetry hashes session ids centrally (TELEMETRY_SANITIZED_PROPERTIES);
    the call site's job is to put them ONLY under a key that rule covers."""
    from cognee.shared.utils import TELEMETRY_SANITIZED_PROPERTIES, _sanitize_nested_properties

    harness.use_stages([FakeStage("a")])

    await harness.improve(session_ids=["very-secret-session"])

    props = harness.telemetry[0]["properties"]
    assert props["session_count"] == 1
    assert props["session_ids"] == "very-secret-session"
    assert "session_ids" in TELEMETRY_SANITIZED_PROPERTIES
    sanitized = _sanitize_nested_properties(props, TELEMETRY_SANITIZED_PROPERTIES)
    assert "very-secret-session" not in " ".join(str(value) for value in sanitized.values())


@pytest.mark.asyncio
async def test_remote_client_passthrough_forwards_every_option(harness, monkeypatch):
    from unittest.mock import AsyncMock

    client = type("Client", (), {})()
    client.improve = AsyncMock(return_value={"legacy": "run"})
    monkeypatch.setattr(harness.improve_mod, "get_remote_client", lambda: client)

    result = await harness.improve_mod.improve(
        "docs",
        session_ids=["s1"],
        build_global_context_index=True,
        build_truth_subspace=True,
        review_conflicts=True,
        run_in_background=True,
    )

    client.improve.assert_awaited_once()
    args, kwargs = client.improve.await_args
    assert args == ("docs",)
    assert kwargs["session_ids"] == ["s1"]
    assert kwargs["build_global_context_index"] is True
    assert kwargs["build_truth_subspace"] is True
    assert kwargs["review_conflicts"] is True
    assert kwargs["run_in_background"] is True
    assert isinstance(result, ImproveResult)
    assert result.stages == []
    assert harness.resolve_calls == []


@pytest.mark.asyncio
async def test_remote_result_stamps_the_span(harness, monkeypatch):
    """The remote path exits through report() like every local path, so the
    span carries the server's stage summary instead of staying unset."""
    from unittest.mock import AsyncMock

    payload = ImproveResult(
        stages=[StageResult.completed("a"), StageResult.skipped("b", "opt_in_disabled")],
    ).model_dump(mode="json")
    client = type("Client", (), {})()
    client.improve = AsyncMock(return_value=payload)
    monkeypatch.setattr(harness.improve_mod, "get_remote_client", lambda: client)

    result = await harness.improve_mod.improve("docs")

    assert result.stage("a").status == "completed"
    assert harness.span.attributes[COGNEE_IMPROVE_STAGES] == "a=completed,b=skipped"


@pytest.mark.asyncio
async def test_feedback_alpha_kwarg_overrides_config(harness):
    stage = FakeStage("a")
    harness.use_stages([stage])
    harness.set_config(feedback_alpha=0.3)

    await harness.improve()
    assert stage.seen_inputs[0].feedback_alpha == 0.3

    await harness.improve(feedback_alpha=0.7)
    assert stage.seen_inputs[1].feedback_alpha == 0.7


@pytest.mark.asyncio
async def test_deprecated_custom_tasks_run_last_and_fill_memify_run(harness, monkeypatch):
    """Deprecated for one release (SDK-1115): custom tasks still run, after the
    stages, scoped by node_name / data, and their raw return is memify_run."""
    from unittest.mock import AsyncMock

    from cognee.modules.pipelines.tasks.task import Task

    async def extract(data):
        return data

    calls = []
    harness.use_stages([FakeStage("a", calls=calls)])
    raw = {harness.dataset.id: _run_info(PipelineRunCompleted, harness.dataset.id)}
    run_legacy = AsyncMock(return_value=raw)
    monkeypatch.setattr(_memify_shim(), "run_legacy_memify", run_legacy)
    task = Task(extract)

    with pytest.warns(FutureWarning, match="run_custom_pipeline"):
        result = await harness.improve(
            extraction_tasks=[task], enrichment_tasks=[], node_name=["n"], data="x"
        )

    assert calls == ["a"]
    assert [s.stage for s in result.stages] == ["a", "custom_tasks"]
    assert result.stage("custom_tasks").status == "completed"
    with pytest.warns(FutureWarning, match="memify_run"):
        assert result.memify_run == raw
    kwargs = run_legacy.await_args.kwargs
    assert kwargs["extraction_tasks"] == [task]
    assert "enrichment_tasks" not in kwargs  # an empty list counts as not given
    assert kwargs["node_name"] == ["n"]
    assert kwargs["data"] == "x"
    assert kwargs["dataset"] == harness.dataset.id
    assert kwargs["user"] is harness.user


@pytest.mark.asyncio
async def test_custom_tasks_memify_run_is_serialized_for_rest_clients(harness, monkeypatch):
    """The deprecated memify_run stays in the JSON body (and so in the REST
    response) for the deprecation release, and a remote result keeps it."""
    from unittest.mock import AsyncMock

    harness.use_stages([FakeStage("a")])
    monkeypatch.setattr(_memify_shim(), "run_legacy_memify", AsyncMock(return_value={"raw": "run"}))

    with pytest.warns(FutureWarning):
        result = await harness.improve(extraction_tasks=["extract_subgraph"])

    body = result.model_dump(mode="json")
    assert body["memify_run"] == {"raw": "run"}
    assert "legacy_memify_run" not in body
    remote = ImproveResult.from_remote_payload(body, [])
    with pytest.warns(FutureWarning, match="memify_run"):
        assert remote.memify_run == {"raw": "run"}


@pytest.mark.asyncio
async def test_a_queued_run_waits_then_runs_its_custom_tasks_once(harness, monkeypatch):
    """Custom tasks have no watermark; a run queued behind another runs them
    once, after its stages, instead of dropping them."""
    from unittest.mock import AsyncMock

    harness.use_stages([FakeStage("a")])
    run_legacy = AsyncMock(return_value={"raw": "run"})
    monkeypatch.setattr(_memify_shim(), "run_legacy_memify", run_legacy)

    with pytest.warns(FutureWarning):
        result = await _waits_while_held(
            harness, dataset=True, extraction_tasks=["extract_subgraph"]
        )

    assert [(s.stage, s.status) for s in result.stages] == [
        ("a", "completed"),
        ("custom_tasks", "completed"),
    ]
    run_legacy.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_failing_custom_task_is_recorded_not_raised(harness, monkeypatch):
    from unittest.mock import AsyncMock

    harness.use_stages([FakeStage("a")])
    monkeypatch.setattr(
        _memify_shim(), "run_legacy_memify", AsyncMock(side_effect=RuntimeError("boom"))
    )

    with pytest.warns(FutureWarning):
        result = await harness.improve(extraction_tasks=["extract_subgraph"])

    assert result.stage("custom_tasks").status == "errored"
    assert result.stage("a").status == "completed"


@pytest.mark.asyncio
async def test_unknown_custom_task_name_fails_before_any_stage(harness):
    from cognee.exceptions import CogneeValidationError

    stage = FakeStage("a")
    harness.use_stages([stage])

    with pytest.warns(FutureWarning), pytest.raises(CogneeValidationError):
        await harness.improve(enrichment_tasks=["get_triplet_datapoints"])
    assert stage.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [None, []])
async def test_empty_custom_task_options_count_as_absent(harness, recwarn, empty):
    """None and [] mean "no custom tasks", silently — the same rule as REST null."""
    harness.use_stages([FakeStage("a")])

    result = await harness.improve(extraction_tasks=empty, enrichment_tasks=empty)

    assert [s.stage for s in result.stages] == ["a"]
    assert not [w for w in recwarn if issubclass(w.category, FutureWarning)]


@pytest.mark.asyncio
async def test_deprecated_options_warn_and_are_not_forwarded(harness, monkeypatch):
    """Without custom tasks, node_name and the old memify passthrough only scoped
    the removed triplet-enrichment stage; they warn and never reach a stage or
    the server."""
    from unittest.mock import AsyncMock

    stage = FakeStage("a")
    harness.use_stages([stage])
    with pytest.warns(FutureWarning, match="node_name, data, node_type"):
        result = await harness.improve(node_name=["n"], data="x", node_type=object)
    assert result.status == "completed"
    assert not hasattr(stage.seen_inputs[0], "node_name")

    client = type("Client", (), {})()
    client.improve = AsyncMock(return_value={})
    monkeypatch.setattr(harness.improve_mod, "get_remote_client", lambda: client)
    with pytest.warns(FutureWarning, match="vector_db_config, graph_db_config"):
        await harness.improve_mod.improve(
            "docs", node_name=["n"], vector_db_config={}, graph_db_config={}
        )
    forwarded = client.improve.await_args.kwargs
    assert not {"node_name", "vector_db_config", "graph_db_config"} & set(forwarded)


@pytest.mark.asyncio
async def test_a_queued_run_probes_the_graph_engine_only_once_it_holds_the_claim(harness):
    """The capability probe leases the graph engine (and a dataset-queue slot);
    a run waiting for its claim must not hold that while it waits."""
    harness.use_stages([FakeStage("a")])
    resolve_mock = harness.improve_mod.resolve_graph_capabilities  # AsyncMock in conftest
    resolve_mock.reset_mock()
    lock = await _dataset_lock(harness)
    await lock.acquire()
    task = asyncio.create_task(harness.improve())
    await _settle()
    resolve_mock.assert_not_awaited()

    lock.release()
    await asyncio.wait_for(task, 1)
    resolve_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancellation_during_the_probe_releases_the_lock(harness):
    """The probe runs after the claim but before execute_stages' finally
    exists; a task cancelled there (client disconnect, wait_for timeout) must
    not strand the keys, or every later improve on the dataset waits forever."""
    harness.use_stages([FakeStage("a")])
    probe_mock = harness.improve_mod.resolve_graph_capabilities  # AsyncMock in conftest
    probing = asyncio.Event()

    async def blocked_probe(_dataset_id, _owner_id):
        probing.set()
        await asyncio.Event().wait()  # blocks until cancelled

    harness.monkeypatch.setattr(harness.improve_mod, "resolve_graph_capabilities", blocked_probe)

    task = asyncio.create_task(harness.improve())
    await probing.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    harness.monkeypatch.setattr(harness.improve_mod, "resolve_graph_capabilities", probe_mock)
    retry = await asyncio.wait_for(harness.improve(), 1)
    assert retry.status == "completed"


@pytest.mark.asyncio
async def test_background_probe_failure_finishes_the_result_as_errored(harness):
    """The probe runs inside the detached task, before execute_stages' finally
    exists. Its failure must still finish the result the caller already holds,
    or ``status`` says "running" forever with nothing to explain it."""
    harness.use_stages([FakeStage("a")])

    async def failing_probe(_dataset_id, _owner_id):
        raise RuntimeError("engine unavailable")

    harness.monkeypatch.setattr(harness.improve_mod, "resolve_graph_capabilities", failing_probe)

    result = await harness.improve(run_in_background=True)
    await result.wait()

    assert result._task.done()
    assert result.finished
    assert result.status == "errored"
    assert "RuntimeError: engine unavailable" in result.error
    assert result.stages == []
    assert isinstance(harness.finish_calls[0]["error"], RuntimeError)
    assert await _dataset_lock_is_free(harness)


@pytest.mark.asyncio
async def test_background_run_cancelled_while_queued_finishes_the_result(harness):
    """A background run waits for the dataset lock inside its task. Cancelled
    there, it never reaches execute_stages, so the result must be finished by
    the wait itself — and the holder must be untouched."""
    gate = asyncio.Event()
    calls = []

    async def slow_stage(_inputs):
        await gate.wait()
        return StageResult.completed("slow", items=1)

    harness.use_stages([FakeStage("slow", run=slow_stage, calls=calls)])
    holder = await harness.improve(session_ids=["chat_1"], run_in_background=True)
    await asyncio.sleep(0)
    queued = await harness.improve(session_ids=["chat_2"], run_in_background=True)
    for _ in range(5):
        await asyncio.sleep(0)
    assert queued.status == "running"

    queued._task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued._task

    assert queued.finished
    assert queued.status == "errored"
    assert "CancelledError" in queued.error
    assert queued.stages == []
    assert len(harness.finish_calls) == 1
    assert isinstance(harness.finish_calls[0]["error"], asyncio.CancelledError)

    gate.set()
    await holder.wait()
    assert holder.status == "completed"
    assert calls == ["slow"]
    assert await _dataset_lock_is_free(harness)


@pytest.mark.asyncio
async def test_background_cancelled_before_start_finishes_and_closes_once(harness, recwarn):
    import gc

    from cognee.infrastructure.background_tasks import wait_for_background_tasks

    calls = []
    harness.use_stages([FakeStage("a", calls=calls)])
    result = await harness.improve(session_ids=["chat"], run_in_background=True)
    result._task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await result._task

    assert result.finished
    assert result.status == "errored"
    assert "CancelledError" in result.error
    assert result.stages == []
    assert calls == []
    harness.improve_mod.resolve_graph_capabilities.assert_not_awaited()
    assert await wait_for_background_tasks(timeout=1)
    assert len(harness.finish_calls) == 1
    assert isinstance(harness.finish_calls[0]["error"], asyncio.CancelledError)
    gc.collect()
    assert not any("was never awaited" in str(warning.message) for warning in recwarn)
    assert await _dataset_lock_is_free(harness)
    retry = await harness.improve(session_ids=["chat"])
    assert retry.status == "completed"


@pytest.mark.parametrize("detail", ["", "message " * 2000], ids=["empty", "oversized"])
def test_pre_stage_error_preserves_type_and_bounds_message(harness, detail):
    from cognee.modules.operations.scrub_error import ERROR_MESSAGE_MAX_LENGTH

    message = harness.improve_mod._pre_stage_error_text(asyncio.CancelledError(detail))
    assert "CancelledError" in message
    assert len(message) <= ERROR_MESSAGE_MAX_LENGTH


@pytest.mark.asyncio
async def test_background_probe_error_redacts_sensitive_details(harness):
    secret = "sk-dummycredential123456789"
    email = "person@example.com"
    path = "/Users/private-user/docs"

    async def failing_probe(*_args):
        raise RuntimeError(f"{secret} {email} {path}")

    harness.use_stages([FakeStage("a")])
    harness.monkeypatch.setattr(harness.improve_mod, "resolve_graph_capabilities", failing_probe)
    result = await harness.improve(run_in_background=True)
    await result.wait()

    assert result.status == "errored"
    assert "RuntimeError" in result.error
    serialized = result.model_dump_json()
    assert secret not in serialized
    assert email not in serialized
    assert "private-user" not in serialized
    assert len(harness.finish_calls) == 1


@pytest.mark.asyncio
async def test_background_cancelled_during_probe_finishes_and_releases_claims(harness):
    entered = asyncio.Event()
    original_probe = harness.improve_mod.resolve_graph_capabilities

    async def blocked_probe(*_args):
        entered.set()
        await asyncio.Event().wait()

    harness.use_stages([FakeStage("a")])
    harness.monkeypatch.setattr(harness.improve_mod, "resolve_graph_capabilities", blocked_probe)
    result = await harness.improve(session_ids=["chat"], run_in_background=True)
    await asyncio.wait_for(entered.wait(), 1)
    result._task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await result._task

    assert result.finished and result.status == "errored"
    assert "CancelledError" in result.error
    assert result.stages == []
    assert len(harness.finish_calls) == 1
    assert isinstance(harness.finish_calls[0]["error"], asyncio.CancelledError)
    assert await _dataset_lock_is_free(harness)
    harness.monkeypatch.setattr(harness.improve_mod, "resolve_graph_capabilities", original_probe)
    retry = await asyncio.wait_for(harness.improve(session_ids=["chat"]), 1)
    assert retry.status == "completed"


@pytest.mark.asyncio
async def test_cancelled_session_claim_wait_releases_only_its_partial_claim(harness):
    from cognee.infrastructure.locks.session_lock import (
        acquire_improve_lock_many,
        improve_lock_keys,
        release_improve_lock_many,
    )

    holder_keys = improve_lock_keys(["z"], harness.user.id)
    free_keys = improve_lock_keys(["a"], harness.user.id)
    await acquire_improve_lock_many(holder_keys)
    entered = asyncio.Event()
    acquire = harness.improve_mod.acquire_improve_lock_many

    async def observed_acquire(keys):
        entered.set()
        await acquire(keys)

    harness.monkeypatch.setattr(harness.improve_mod, "acquire_improve_lock_many", observed_acquire)
    harness.use_stages([FakeStage("a")])
    result = await harness.improve(session_ids=["a", "z"], run_in_background=True)
    try:
        await asyncio.wait_for(entered.wait(), 1)
        result._task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await result._task
        assert result.finished and result.status == "errored"
        assert len(harness.finish_calls) == 1
        assert isinstance(harness.finish_calls[0]["error"], asyncio.CancelledError)
        harness.improve_mod.resolve_graph_capabilities.assert_not_awaited()
        assert await _dataset_lock_is_free(harness)
        await asyncio.wait_for(acquire_improve_lock_many(free_keys), 1)
        await release_improve_lock_many(free_keys)
        # The cancelled waiter must not release the holder's claim.
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(acquire_improve_lock_many(holder_keys), 0.01)
    finally:
        await release_improve_lock_many(holder_keys)
    retry = await asyncio.wait_for(harness.improve(session_ids=["a", "z"]), 1)
    assert retry.status == "completed"


def _stamps(operation) -> dict:
    """The stage stamps on the operation row: its run_info less the stage results."""
    return {
        key: value
        for key, value in (operation.run_info or {}).items()
        if key != STAGE_RESULTS_RUN_INFO_KEY
    }


def _stamped_stage(name: str, stamp: dict) -> FakeStage:
    def run(_inputs):
        result = StageResult.completed(name)
        result._run_info_stamp = stamp
        return result

    return FakeStage(name, run=run)


@pytest.mark.asyncio
async def test_stage_stamps_are_merged_onto_the_operation_row(harness):
    """The generic channel behind the stage-8 watermark: which runs stamp is
    the stage's decision (tested with the stage); the loop only merges what a
    stage asked for onto the row the run owns."""
    harness.use_stages(
        [
            _stamped_stage("s1", {"s1": {"status": "completed"}}),
            FakeStage("s2"),
            _stamped_stage("s3", {"s3": {"status": "already_completed"}}),
        ]
    )

    await harness.improve()

    assert _stamps(harness.operations[-1]) == {
        "s1": {"status": "completed"},
        "s3": {"status": "already_completed"},
    }


@pytest.mark.asyncio
async def test_stamp_merge_is_append_style(harness):
    """A later stamp never drops an earlier stage's entry; reusing a key is
    last-writer-wins (and logged by merge_run_info as a namespace clash)."""
    harness.use_stages(
        [
            _stamped_stage("s1", {"shared": {"by": "s1"}, "s1": {"ok": True}}),
            _stamped_stage("s2", {"shared": {"by": "s2"}}),
        ]
    )

    await harness.improve()

    assert _stamps(harness.operations[-1]) == {
        "s1": {"ok": True},
        "shared": {"by": "s2"},
    }


@pytest.mark.asyncio
async def test_stages_without_a_stamp_leave_the_row_unstamped(harness):
    """No stage stamped, so the row must carry no stamp: a leftover one
    would stand in as the enrichment watermark for work that never ran."""
    harness.use_stages([FakeStage("s1"), FakeStage("s2")])

    await harness.improve()

    assert _stamps(harness.operations[-1]) == {}


def _returned_stages(result: ImproveResult) -> list[dict]:
    """The stages as ``improve()`` returned them, serialized as the API does,
    less ``run`` (never stored on the row)."""
    stages = result.model_dump(mode="json")["stages"]
    return [{key: value for key, value in stage.items() if key != "run"} for stage in stages]


@pytest.mark.asyncio
async def test_operation_row_stores_the_stage_results_the_run_returned(harness):
    """Completed, skipped and errored stages land on the row as returned, next
    to a stage's stamp."""
    harness.use_stages(
        [
            _stamped_stage("stamped", {"stamped": {"status": "completed"}}),
            FakeStage("counted"),
            FakeStage("gated", gate_reason="opt_in_disabled"),
            FakeStage("flaky", run=lambda _i: ValueError("nope")),
        ]
    )

    result = await harness.improve()

    stored = harness.operations[-1].run_info[STAGE_RESULTS_RUN_INFO_KEY]
    assert stored == _returned_stages(result)
    assert [(s["stage"], s["status"], s["reason"], s["error"], s["counts"]) for s in stored] == [
        ("stamped", "completed", None, None, {}),
        ("counted", "completed", None, None, {"items": 1}),
        ("gated", "skipped", "opt_in_disabled", None, {}),
        ("flaky", "errored", None, "ValueError: nope", {}),
    ]
    assert _stamps(harness.operations[-1]) == {"stamped": {"status": "completed"}}


@pytest.mark.asyncio
async def test_stored_stage_results_leave_out_the_pipeline_run_and_scrub_the_error(harness):
    """A stage's pipeline run can hold the content it processed, and an error
    can echo user data; neither belongs in pipeline_runs."""
    run = _run_info(PipelineRunCompleted, harness.dataset.id, payload="the document text")
    harness.use_stages(
        [
            FakeStage("piped", run=lambda _i: StageResult.from_pipeline_run("piped", run)),
            FakeStage("flaky", run=lambda _i: ValueError("no row for someone@example.com")),
        ]
    )

    result = await harness.improve()

    assert result.stages[0].run is run
    stored = harness.operations[-1].run_info[STAGE_RESULTS_RUN_INFO_KEY]
    assert set(stored[0]) == {"stage", "status", "reason", "error", "counts", "duration_ms"}
    assert stored[1]["error"] == "ValueError: no row for [email]"


@pytest.mark.asyncio
async def test_fatal_stage_stores_the_partial_stage_results(harness):
    harness.use_stages(
        [
            FakeStage("fatal", fatal=True, run=lambda _i: RuntimeError("lost")),
            FakeStage("never"),
        ]
    )

    with pytest.raises(RuntimeError) as raised:
        await harness.improve()

    stored = harness.operations[-1].run_info[STAGE_RESULTS_RUN_INFO_KEY]
    assert stored == _returned_stages(raised.value.improve_result)
    assert [(s["stage"], s["status"], s["reason"]) for s in stored] == [
        ("fatal", "errored", None),
        ("never", "skipped", REASON_ABORTED_BY_FATAL_STAGE),
    ]


@pytest.mark.asyncio
async def test_background_run_stores_its_stage_results_when_it_finishes(harness):
    release = asyncio.Event()

    async def slow_stage(_inputs):
        await release.wait()
        return StageResult.completed("slow", items=2)

    harness.use_stages([FakeStage("slow", run=slow_stage), FakeStage("gated", gate_reason="off")])

    result = await harness.improve(run_in_background=True)
    await asyncio.sleep(0)

    operation = harness.operations[-1]
    assert not operation.run_info  # still running: nothing to store yet
    assert harness.finish_calls == []

    release.set()
    await result.wait()

    # Stored before the deferred row is written from this same context.
    assert harness.finish_calls[-1]["context"] is operation
    assert operation.run_info[STAGE_RESULTS_RUN_INFO_KEY] == _returned_stages(result)
    assert [s["status"] for s in operation.run_info[STAGE_RESULTS_RUN_INFO_KEY]] == [
        "completed",
        "skipped",
    ]


@pytest.mark.asyncio
async def test_failing_to_store_the_stage_results_does_not_fail_the_improve(harness, monkeypatch):
    def broken(self):
        raise RuntimeError("cannot serialize")

    monkeypatch.setattr(ImproveResult, "stages_for_operation_row", broken)
    harness.use_stages([_stamped_stage("s1", {"s1": {"status": "completed"}}), FakeStage("s2")])

    result = await harness.improve()

    assert result.status == "completed"
    assert [stage.status for stage in result.stages] == ["completed", "completed"]
    assert harness.operations[-1].run_info == {"s1": {"status": "completed"}}
    assert await _claim_is_free(session_lock.improve_lock_keys([], harness.user.id))


@pytest.mark.asyncio
async def test_background_run_carries_the_stamp_on_the_deferred_row(harness):
    """The deferred row is written by _run_detached from the same context the
    stages stamped; losing the stamp there would unmoor the watermark."""
    harness.use_stages([_stamped_stage("s1", {"s1": {"status": "completed"}})])

    result = await harness.improve(run_in_background=True)
    await result.wait()

    assert _stamps(harness.operations[-1]) == {"s1": {"status": "completed"}}
    assert harness.finish_calls[-1]["context"] is harness.operations[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize("disabled", [False, True])
async def test_review_conflicts_env_applies_without_sdk_flag(harness, monkeypatch, disabled):
    from unittest.mock import AsyncMock

    from cognee.modules.improve.stages import ReviewConflictsStage

    monkeypatch.setenv("IMPROVE_REVIEW_CONFLICTS", "true")
    monkeypatch.setenv("IMPROVE_STAGES_DISABLED", "review_conflicts" if disabled else "")
    harness.set_config()
    stage = ReviewConflictsStage()
    run = AsyncMock(return_value=StageResult.completed(stage.name))
    monkeypatch.setattr(stage, "run", run)
    harness.use_stages([stage])
    result = await harness.improve()
    if disabled:
        assert result.stage(stage.name).reason == "disabled_by_config"
        run.assert_not_awaited()
    else:
        assert result.stage(stage.name).status == "completed"
        assert run.await_args.args[0].review_conflicts is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("env", "argument", "expected"),
    [("true", None, True), ("false", None, False), ("true", False, False), ("false", True, True)],
)
async def test_review_conflicts_argument_overrides_env(
    harness, monkeypatch, env, argument, expected
):
    """An explicit argument wins in both directions; None follows IMPROVE_REVIEW_CONFLICTS."""
    from unittest.mock import AsyncMock

    from cognee.modules.improve.stages import ReviewConflictsStage

    monkeypatch.setenv("IMPROVE_REVIEW_CONFLICTS", env)
    harness.set_config()
    stage = ReviewConflictsStage()
    run = AsyncMock(return_value=StageResult.completed(stage.name))
    monkeypatch.setattr(stage, "run", run)
    harness.use_stages([stage])
    result = await harness.improve(review_conflicts=argument)
    if expected:
        assert run.await_args.args[0].review_conflicts is True
    else:
        assert result.stage(stage.name).reason == "turned_off"
        run.assert_not_awaited()
