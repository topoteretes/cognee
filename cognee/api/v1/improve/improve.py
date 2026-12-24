"""``improve()``: the public entry point and orchestrator of the self-improvement loop.

``execute_stages``, defined first inside ``improve()``, is what a run does: one
gated stage after another, in registry order. The body below it decides when
and whether — forward to a remote server, resolve the request, wait for the
improve lock, then run in the foreground or detach as one background task.

Two contracts shape everything here. First, the row contract: stages may
stamp durable facts onto the ``record_operation`` row
(``StageResult.run_info_stamp``), each only once its own work is done, and the
row's outcome describes the run honestly — a run with an errored stage records
``failed`` and keeps the stamps of the stages that completed, a run in which
nothing executed records ``noop``, and a background run defers the row close
to the detached task. Second, the run
fails open: every stage failure is recorded and the next stage still runs —
except the one ``fatal`` stage, ``persist_session_qa``, where losing session
Q&A would be data loss: it stops the run and raises, carrying the partial
``ImproveResult`` on the exception (decision D2). A failed step after its
completed cognify (``AfterRunHookError``) lost nothing, so it does not stop
the run.

One failure is not stage-local: an exhausted LLM budget. Every later stage
would fail on it the same way, so the run stops at the first stage that hits
it and the remaining stages are ``skipped: budget_exhausted``.
"""

import asyncio
import warnings
from collections.abc import Callable, Coroutine, Iterator, Sequence
from contextlib import contextmanager
from typing import Any
from uuid import UUID

from typing_extensions import TypedDict, Unpack

from cognee.api.v1.serve.state import get_remote_client
from cognee.infrastructure.background_tasks import register_background_task
from cognee.infrastructure.locks.dataset_lock import dataset_lock
from cognee.infrastructure.locks.session_lock import (
    acquire_improve_lock_many,
    improve_lock_keys,
    release_improve_lock_many,
)
from cognee.modules.improve import (
    DEFAULT_STAGES,
    REASON_ABORTED_BY_FATAL_STAGE,
    REASON_BUDGET_EXHAUSTED,
    BaseStage,
    GraphCapabilities,
    ImproveResult,
    ImproveRunInputs,
    StageResult,
    execute_stage,
    get_improve_config,
    resolve_graph_capabilities,
    stage_names,
    validate_stages_disabled,
)
from cognee.modules.improve.config import (
    GlobalContextIndexConfig,
    ReviewConflictsConfig,
    validate_global_context_index_config,
    validate_review_conflicts_config,
)
from cognee.modules.improve.result import LEGACY_CUSTOM_TASKS_STAGE_NAME
from cognee.modules.improve.stages import LegacyCustomTasksStage
from cognee.modules.migrations.startup import run_migrations_and_block
from cognee.modules.observability import (
    COGNEE_DATASET_NAME,
    COGNEE_IMPROVE_STAGES,
    COGNEE_SESSION_ID,
    new_span,
)
from cognee.modules.operations import finish_operation, record_operation, scrub_error_message
from cognee.modules.pipelines.exceptions import AfterRunHookError
from cognee.modules.pipelines.layers.resolve_authorized_user_datasets import (
    resolve_authorized_user_datasets,
)
from cognee.modules.session_lifecycle.usage_tracking import track_session_usage
from cognee.modules.users.methods import get_default_user
from cognee.shared.distillation import DistillationMode, validate_distillation_mode
from cognee.shared.logging_utils import get_logger
from cognee.shared.session_id import normalize_session_id
from cognee.shared.utils import send_telemetry

logger = get_logger("improve")


# Options of the removed triplet-enrichment stage (SDK-1115), deprecated for
# one release. Custom tasks still run, as the custom_tasks stage; the scoping
# options apply to them. Without custom tasks the scoping options only scoped
# the removed stage and are ignored. Replacement: run_custom_pipeline().
LEGACY_TASK_OPTIONS = ("extraction_tasks", "enrichment_tasks")
LEGACY_SCOPE_OPTIONS = ("data", "node_type", "vector_db_config", "graph_db_config")


class ImproveKwargs(TypedDict, total=False):
    """Power-user overrides for improve(). Most users never need these.

    ``user`` runs the call as that user instead of the default user; it must be
    allowed to write the dataset. ``feedback_alpha`` overrides
    ``IMPROVE_FEEDBACK_ALPHA``, the learning rate of the ``feedback_weights``
    stage, for this call. ``review_conflicts_config`` sets, for this call, how much
    conflict review reads and runs at once (``ReviewConflictsConfig``:
    ``evidence_rows_per_batch``, ``concurrent_batches``); a key left out takes its
    ``IMPROVE_REVIEW_*`` setting.
    """

    user: object
    # How much one step of the global context index build reads and writes, for
    # this call (GlobalContextIndexConfig: documents_per_page, rows_per_write). A
    # key left out takes its IMPROVE_INDEX_* setting; the index stored is the same.
    global_context_index_config: GlobalContextIndexConfig
    feedback_alpha: float
    review_conflicts_config: ReviewConflictsConfig
    # Deprecated, see LEGACY_TASK_OPTIONS / LEGACY_SCOPE_OPTIONS.
    extraction_tasks: list
    enrichment_tasks: list
    data: Any
    node_type: type
    vector_db_config: dict
    graph_db_config: dict


def _split_legacy_options(node_name: list[str] | None, kwargs: dict) -> tuple[dict, dict | None]:
    """Split the deprecated memify options off improve()'s overrides, warning once.

    Returns ``(overrides, legacy_memify)``. ``legacy_memify`` is ``None`` unless
    custom tasks were given; then it holds them and the options scoping them,
    for the deprecated ``custom_tasks`` stage. ``None`` and an empty task list
    count as not given, as they did before.
    """
    legacy = {key: kwargs[key] for key in LEGACY_SCOPE_OPTIONS if kwargs.get(key) is not None}
    if node_name is not None:
        legacy = {"node_name": node_name, **legacy}
    overrides = {
        key: value
        for key, value in kwargs.items()
        if key not in (*LEGACY_TASK_OPTIONS, *LEGACY_SCOPE_OPTIONS)
    }

    if any(kwargs.get(key) for key in LEGACY_TASK_OPTIONS):
        warnings.warn(
            "improve(extraction_tasks=..., enrichment_tasks=...) is deprecated and will be "
            "removed in the next release. Run custom tasks with cognee.run_custom_pipeline().",
            FutureWarning,
            stacklevel=3,
        )
        for key in LEGACY_TASK_OPTIONS:
            if kwargs.get(key):
                legacy[key] = kwargs[key]
        return overrides, legacy

    if legacy:
        warnings.warn(
            f"improve() ignores {', '.join(legacy)}: without custom tasks these options only "
            "scoped the removed triplet-enrichment stage, and they will be removed in the "
            "next release.",
            FutureWarning,
            stacklevel=3,
        )
    return overrides, None


async def improve(
    dataset: str | UUID = "main_dataset",
    *,
    run_in_background: bool = False,
    node_name: list[str] | None = None,
    session_ids: list[str] | None = None,
    build_global_context_index: bool | None = None,
    build_truth_subspace: bool = False,
    review_conflicts: bool | None = None,
    distillation_mode: DistillationMode | None = None,
    checkout: str | None = None,
    **kwargs: Unpack[ImproveKwargs],
) -> ImproveResult:
    """Run the self-improvement loop over a dataset and report what each stage did.

    This is how short-lived session memory and usage signals become durable,
    searchable knowledge. Given ``session_ids``, it cognifies the sessions' Q&A
    and agent traces into the dataset's graph, distills them into lessons and,
    with ``PERSONALIZATION_ENABLED``, user preferences, and moves
    ``feedback_weight`` on the graph elements that rated answers used, which
    ``recall()`` / ``search()`` use for ranking when their
    ``feedback_influence`` is above 0 (the default is 0). Without sessions it still reviews changed
    dated facts for conflicts (with an LLM) and refreshes the global context
    index that dataset routing reads. ``remember()`` calls it automatically by
    default (``self_improvement=True``); ``IMPROVE_AUTO_ENABLED=false`` turns that
    off, and the host's admission check or the session debounce can skip a
    call. Call it directly to bridge sessions on your own schedule or to refresh
    a dataset after other writes. The caller
    supplies only the dataset and, optionally, session ids: dataset
    resolution and write authorization, locking against concurrent writes in
    this process, watermarks that keep already-bridged content from being bridged again,
    and per-stage gating are handled here.

    The stages are ``cognee.modules.improve.DEFAULT_STAGES``, in order:
    ``feedback_weights``, ``persist_session_qa``, ``persist_agent_traces``,
    ``extract_agent_context``, ``distill_sessions``, ``update_user_preferences``,
    ``build_truth_subspace``, ``judge_stored_lessons``, ``review_conflicts``,
    ``global_context_index``.
    Each stage first *gates* — declines work it cannot do under the current
    settings, with zero LLM calls — and only then runs. That registry is the
    authoritative description of what runs.

    The first eight stages are session-fed and are skipped with
    ``no_session_ids`` when no ``session_ids`` were given. Stages named in
    ``IMPROVE_STAGES_DISABLED`` are skipped with ``disabled_by_config``. The
    stages that draft text with an LLM (``extract_agent_context``,
    ``distill_sessions``, ``judge_stored_lessons``, ``review_conflicts``) are skipped with
    ``no_llm_configured`` when no usable LLM is configured, so a keyless
    install still bridges sessions and traces into the graph. A run holds the
    dataset's lock from start to finish, like a pipeline run: improves,
    cognify, add and forget on one dataset queue one after another, and
    improves sharing a session queue too. A failure in
    ``persist_session_qa`` stops the run
    and raises, because silently losing session Q&A would be data loss; every
    other failure is recorded and the remaining stages still run.

    The exception to that last rule is an exhausted LLM budget (a 402 from the
    provider or the gateway in front of it): the stages after the one that hit
    it would fail the same way, so they are ``skipped: budget_exhausted`` and
    the run ends there, without a further pass. ``status`` is ``errored``.

    Args:
        dataset: Dataset name or UUID to process. Resolved once; every stage
            receives the resolved id.
        run_in_background: Run all stages as one background task that waits
            for the dataset lock and holds it for its lifetime. The returned
            result has ``status == "running"``; ``await result.wait()`` blocks
            on it.
        node_name: Deprecated. Scopes the graph passed to the deprecated
            custom tasks (``extraction_tasks`` / ``enrichment_tasks``); ignored
            without them. Removed in the next release.
        session_ids: Session IDs whose feedback and content should be
            bridged into the permanent graph. The Q&A and trace persist
            watermarks are per (user, session), NOT per dataset: content a
            session already bridged elsewhere — for traces, periodic
            ``@agent_memory`` persistence targets the decorator's own
            ``dataset_name`` — is not re-bridged into this call's dataset;
            those stages then report nothing new. (Distillation is
            per-dataset and unaffected.)
        build_global_context_index: Run ``global_context_index``. ``None`` (the
            default) follows ``IMPROVE_GLOBAL_CONTEXT_INDEX`` (default true: the
            index is LLM-free and dataset routing reads it); ``False``
            skips the stage for this call.
        build_truth_subspace: Opt in to ``build_truth_subspace``.
        review_conflicts: Review dated source facts and store their conflicts.
            ``True``/``False`` override ``IMPROVE_REVIEW_CONFLICTS``; ``None``
            (default) follows it (default true). Skipped without an LLM.
        distillation_mode: Choose ``"coding"`` or ``"default"`` for all sessions in this
            run. Omit to follow ``DISTILLATION_MODE`` on the machine running the stages.
            Pass the same mode to ``TraceEntry`` to control extraction at capture time.
        checkout: The folder of the project's checkout on the machine that runs the
            stages. In coding mode, when enola can read it, the
            lessons of this run are held to the quality gate and stored with stamps
            of the code they name, and the project's stored lessons are judged by the
            gate; ``distill_sessions`` then reports the stored and rejected lessons in
            ``StageResult.lessons``. Without it, or when enola cannot read the folder
            (a server reads a caller's path only with ``ACCEPT_LOCAL_FILE_PATH=true``),
            the run is as without the gate.
        **kwargs: Additional options — see ``ImproveKwargs``.

    Returns:
        ``ImproveResult`` with one ``StageResult`` per stage, in order. The
        same type is returned when a configured remote server runs the call.

    Raises:
        When ``persist_session_qa`` fails: its error, or a synthetic one when
        its pipeline reported failure without raising
        (``LLMPaymentRequiredError`` for an exhausted budget), carrying the
        partial ``ImproveResult`` as ``improve_result``. In background mode
        this lands on ``result.error`` instead. A missing or unauthorized
        dataset UUID, and an ``IMPROVE_STAGES_DISABLED`` naming an unknown
        stage or ``persist_session_qa``, raise before any stage runs.

    Example::

        result = await cognee.improve(dataset="docs", session_ids=["chat_1"])
        for stage in result.stages:
            print(stage.stage, stage.status, stage.reason or "")
    """

    async def execute_stages(
        inputs: ImproveRunInputs,
        result: ImproveResult,
        lock_keys: tuple[str, ...],
        operation: Any,
    ) -> None:
        """One ``StageResult`` per registry stage, in order; then free the lock."""
        stages = list(DEFAULT_STAGES)
        if inputs.legacy_memify is not None:
            # Deprecated custom tasks run last, under the same lock and result.
            stages.append(LegacyCustomTasksStage())
        # A single-session run bills its session-fed stages to that session.
        # Dataset-wide stages and multi-session runs stay unattributed.
        usage_session = inputs.session_ids[0] if len(inputs.session_ids) == 1 else None
        try:
            for index, stage in enumerate(stages):
                usage_target = usage_session if stage.needs_sessions else None
                async with track_session_usage(usage_target, inputs.user.id):
                    stage_result = await execute_stage(stage, inputs)
                result.record(stage_result)
                if stage_result.run_info_stamp:
                    # The stage decides when and what it stamps; the row's
                    # merge is append-style, so no stage can drop another's.
                    operation.merge_run_info(stage_result.run_info_stamp)
                remaining_stages = stages[index + 1 :]
                # An exhausted LLM budget is not this stage's problem alone:
                # every later stage would spend one more failing call on it.
                # The stage stays recorded as it ended; the rest is skipped
                # with the reason. Whether the run also raises is still the
                # fatal stage's decision, below.
                # A failed step after a completed run lost nothing: the stage's
                # data is stored, so it stays errored without stopping the run.
                if (
                    stage.fatal
                    and stage_result.status == "errored"
                    and not isinstance(stage_result.exception, AfterRunHookError)
                ):
                    raise _abort_run(
                        result,
                        remaining_stages,
                        stage,
                        stage_result,
                        reason=(
                            REASON_BUDGET_EXHAUSTED
                            if stage_result.budget_exhausted
                            else REASON_ABORTED_BY_FATAL_STAGE
                        ),
                    )
                if stage_result.budget_exhausted:
                    _skip_stages(result, remaining_stages, REASON_BUDGET_EXHAUSTED)
                    logger.warning(
                        "improve: stage '%s' failed because the LLM budget is exhausted; "
                        "run stopped, %d remaining stage(s) skipped",
                        stage.name,
                        len(remaining_stages),
                    )
                    break
        finally:
            result.finished = True
            from cognee.modules.pipelines.models import OperationOutcome

            if result.status == "errored":
                # A non-fatal errored stage exits this block cleanly; the row
                # must still say "failed". The stamps of the stages that
                # completed stay valid (row contract, module docstring).
                operation.set_outcome(OperationOutcome.FAILED)
                failed_stage = next(
                    (stage for stage in result.stages if stage.status == "errored"), None
                )
                if failed_stage is not None:
                    operation.set_error(
                        failed_stage.exception
                        if failed_stage.exception is not None
                        else RuntimeError(
                            f"improve stage '{failed_stage.stage}' failed: "
                            f"{failed_stage.error or 'no error detail returned'}"
                        )
                    )
            elif result.status == "skipped":
                # Nothing ran: record that truthfully, and keep the stamp-less
                # row out of the stage watermark queries.
                operation.set_outcome(OperationOutcome.NOOP)
            await release_improve_lock_many(lock_keys)

    validate_distillation_mode(distillation_mode)
    kwargs, legacy_memify = _split_legacy_options(node_name, kwargs)
    # An unknown key or a value below 1 is refused here, before anything is sent,
    # recorded or written: the dataset is not created and no failed improve is recorded.
    kwargs["global_context_index_config"] = validate_global_context_index_config(
        kwargs.get("global_context_index_config")
    )
    if kwargs.get("review_conflicts_config") is not None:
        kwargs["review_conflicts_config"] = validate_review_conflicts_config(
            kwargs["review_conflicts_config"]
        )
    session_ids = [s for s in map(normalize_session_id, session_ids or []) if s]

    # The remote path forwards the raw values: a server applies its own env.
    resolved_global_context_index = _resolve_global_context_index(build_global_context_index)
    resolved_review_conflicts = _resolve_review_conflicts(review_conflicts)
    _send_improve_telemetry(
        dataset,
        session_ids,
        user=kwargs.get("user", "sdk"),
        run_in_background=run_in_background,
        build_global_context_index=resolved_global_context_index,
        build_truth_subspace=build_truth_subspace,
        review_conflicts=resolved_review_conflicts,
    )

    with _improve_span(dataset, session_ids) as report:
        remote_client = get_remote_client()
        if remote_client is not None:
            if distillation_mode is not None:
                kwargs["distillation_mode"] = distillation_mode
            remote_result = await _improve_remotely(
                remote_client,
                dataset,
                session_ids=session_ids,
                build_global_context_index=build_global_context_index,
                build_truth_subspace=build_truth_subspace,
                review_conflicts=review_conflicts,
                run_in_background=run_in_background,
                checkout=checkout,
                overrides={**kwargs, **(legacy_memify or {})},
            )
            return report(remote_result)

        # Opened across the stage execution, not just the prep: the row must
        # describe the finished run, never the launch (row contract in the
        # module docstring).
        async with record_operation("improve") as operation:
            inputs = await _resolve_inputs(
                operation,
                dataset=dataset,
                session_ids=session_ids,
                run_in_background=run_in_background,
                build_global_context_index=resolved_global_context_index,
                build_truth_subspace=build_truth_subspace,
                review_conflicts=resolved_review_conflicts,
                distillation_mode=distillation_mode,
                checkout=checkout,
                overrides=kwargs,
                legacy_memify=legacy_memify,
            )
            # The whole run holds the dataset's lock, like a pipeline run, so
            # improve, cognify, add, forget... on one dataset queue one after
            # another. Sessions are claimed on top: two improves bridging one
            # session into different datasets queue too. Both are held until
            # the last stage finishes, background included.
            lock_keys = improve_lock_keys(inputs.session_ids, inputs.user.id)
            # Created before the stages run: background mode hands this result
            # to the caller while the detached task is still filling it.
            result = ImproveResult(
                dataset_id=inputs.dataset_id,
                dataset_name=inputs.dataset_name,
                session_ids=inputs.session_id_list,
                background=run_in_background,
                finished=False,
            )

            async def run_claimed() -> None:
                # Lock order: dataset lock, then the session claim, then (in the
                # probe and the stages) a dataset-queue slot. The stages' own
                # pipeline runs re-enter the dataset lock this task holds.
                try:
                    async with dataset_lock(inputs.dataset_id):
                        await acquire_improve_lock_many(lock_keys)
                        # The claim is owned here until execute_stages' finally
                        # takes it over; the probe awaits real engine setup, so a
                        # raise or a cancellation before then must release it.
                        try:
                            # Probed only once both are held: the probe leases the
                            # graph engine, which a queued run must not hold while
                            # it waits.
                            claimed = inputs.with_capabilities(
                                await resolve_graph_capabilities(
                                    inputs.dataset_id, getattr(inputs.dataset, "owner_id", None)
                                )
                            )
                        except BaseException:
                            await release_improve_lock_many(lock_keys)
                            raise
                        # Awaiting the coroutine enters execute_stages synchronously
                        # up to its try, so its finally owns the release from here.
                        await execute_stages(claimed, result, lock_keys, operation)
                except BaseException as exc:
                    # The wait for the locks and the probe run before
                    # execute_stages exists, so its finally cannot mark the
                    # result for them. Without this, a probe failure or a
                    # cancellation while queued leaves ``result`` saying
                    # "running" forever to whoever holds it (background mode
                    # hands it out before this task runs).
                    if not result.finished:
                        result.error = _pre_stage_error_text(exc)
                        result.finished = True
                    raise

            if run_in_background:
                operation.defer_close()
                # ``operation`` is passed twice on purpose: execute_stages'
                # finally sets the outcome from the finished stages, while
                # _run_detached closes the deferred row even on cancellation.
                result.attach_background_task(_start_background_run(run_claimed, result, operation))
                return report(result)

            await run_claimed()
            return report(result)


@contextmanager
def _improve_span(
    dataset: str | UUID, session_ids: list[str]
) -> Iterator[Callable[[ImproveResult], ImproveResult]]:
    """The tracing span around one improve call.

    Yields ``report``: call it with the result on the way out to stamp the
    stage summary onto the span — ``"background"`` for a detached run, whose
    stages land only after the span is gone. A fatal stage raises instead of
    returning; the partial result on the exception stamps how far it got.
    """
    with new_span("cognee.api.improve") as span:
        span.set_attribute(COGNEE_DATASET_NAME, str(dataset))
        if session_ids:
            span.set_attribute(COGNEE_SESSION_ID, ",".join(session_ids))

        def report(result: ImproveResult) -> ImproveResult:
            span.set_attribute(
                COGNEE_IMPROVE_STAGES,
                "background" if result.status == "running" else result.stage_summary(),
            )
            return result

        try:
            yield report
        except Exception as error:
            partial_result = getattr(error, "improve_result", None)
            if partial_result is not None:
                span.set_attribute(COGNEE_IMPROVE_STAGES, partial_result.stage_summary())
            raise


def _resolve_review_conflicts(review_conflicts: bool | None) -> bool:
    """An explicit argument wins; None follows IMPROVE_REVIEW_CONFLICTS."""
    if review_conflicts is None:
        return get_improve_config().review_conflicts
    return review_conflicts


def _resolve_global_context_index(build_global_context_index: bool | None) -> bool:
    """An explicit argument wins; None follows IMPROVE_GLOBAL_CONTEXT_INDEX."""
    if build_global_context_index is None:
        return get_improve_config().global_context_index
    return build_global_context_index


async def _resolve_inputs(
    operation: Any,
    *,
    dataset: str | UUID,
    session_ids: list[str],
    run_in_background: bool,
    build_global_context_index: bool,
    build_truth_subspace: bool,
    review_conflicts: bool,
    checkout: str | None,
    overrides: dict,
    distillation_mode: DistillationMode | None = None,
    legacy_memify: dict | None = None,
) -> ImproveRunInputs:
    """Resolve everything a stage may read into the frozen ``ImproveRunInputs``.

    ``operation`` is the open ``record_operation`` context; each fact is bound
    to it as soon as it is known, so a run that fails to resolve its dataset is
    still recorded as a failed improve. The options arrive one by one on
    purpose: a bundle type would be a third copy of ``improve()``'s signature
    to keep in sync. ``overrides`` is the caller's ``**kwargs``, never mutated.
    """
    user = overrides.get("user")
    if user is None:
        user = await get_default_user()
    operation.set_user(user)
    operation.set_background(run_in_background)
    operation.set_session_ids(session_ids)

    # The run-log writers INSERT the operation-record columns, so the database
    # must be at the current Alembic head before the first write — same gate
    # as cognify().
    await run_migrations_and_block(dataset, user)

    # The same write-level resolver remember/memify use: names resolve or are
    # created for the caller; a missing or unauthorized UUID raises instead of
    # being silently retargeted. Downstream gets the resolved UUID, never a
    # name — names are owner-scoped, so a name collapsed from a *shared*
    # dataset's UUID would re-resolve to the caller's own same-named dataset.
    user, authorized_datasets = await resolve_authorized_user_datasets(dataset, user)
    resolved_dataset = authorized_datasets[0]
    operation.set_dataset(resolved_dataset.id)

    config = get_improve_config()
    if distillation_mode is not None:
        # Keep the cached settings untouched even when background runs overlap.
        config = config.model_copy(
            update={"distillation_mode": "coding" if distillation_mode == "coding" else ""}
        )
    # Fail loudly rather than skip silently in the loop: a typo in
    # IMPROVE_STAGES_DISABLED would disable nothing, and the fatal stage must
    # not be bypassable by config.
    validate_stages_disabled(config.stages_disabled, DEFAULT_STAGES)
    feedback_alpha = overrides.get("feedback_alpha")
    if feedback_alpha is None:
        feedback_alpha = config.feedback_alpha
    if legacy_memify is not None:
        from cognee.api.v1.memify.memify import resolve_memify_tasks

        # Unknown or removed task names fail here, before the lock or any stage.
        for key in LEGACY_TASK_OPTIONS:
            resolve_memify_tasks(legacy_memify.get(key))

    return ImproveRunInputs(
        user=user,
        dataset_id=resolved_dataset.id,
        dataset=resolved_dataset,
        improve_operation_id=operation.operation_id,
        session_ids=tuple(session_ids),
        config=config,
        # Placeholder until the claim is held: the real probe leases the graph
        # engine (and a dataset-queue slot), which a queued run must not hold
        # while it waits. improve() swaps in the probed answer via with_capabilities.
        capabilities=GraphCapabilities.assume_supported(),
        feedback_alpha=feedback_alpha,
        build_global_context_index=build_global_context_index,
        # Validated by improve() before it did anything else.
        global_context_index_config=overrides.get("global_context_index_config", {}),
        build_truth_subspace=build_truth_subspace,
        review_conflicts=review_conflicts,
        review_conflicts_config=config.review_batch_options(
            overrides.get("review_conflicts_config") or {}
        ),
        checkout=checkout,
        legacy_memify=legacy_memify,
    )


def _pre_stage_error_text(exc: BaseException) -> str:
    """``ImproveResult.error`` for a run that ended before its first stage.

    Covers the wait for the dataset lock and the session claim, and the
    graph-capability probe. A ``CancelledError`` carries no message, so the
    exception type is always named.
    """
    detail = scrub_error_message(exc)
    message = "improve run ended before its stages started: " + (
        f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
    )
    return scrub_error_message(message) or type(exc).__name__


def _skip_stages(result: ImproveResult, stages: Sequence[BaseStage], reason: str) -> None:
    """Record every stage in ``stages`` as skipped with ``reason``, in order."""
    for stage in stages:
        result.record(StageResult.skipped(stage.name, reason))


def _abort_run(
    result: ImproveResult,
    remaining_stages: Sequence[BaseStage],
    stage: BaseStage,
    stage_result: StageResult,
    *,
    reason: str = REASON_ABORTED_BY_FATAL_STAGE,
) -> BaseException:
    """Mark the rest of the run aborted and build the exception the loop raises.

    The exception is the stage's own when it raised — its type is what the HTTP
    layer maps onto a status code — and a synthetic one when the wrapped
    pipeline only reported ``PipelineRunErrored`` without raising. The synthetic
    one keeps the type that matters to a caller: a stage that stopped on an
    exhausted LLM budget raises ``LLMPaymentRequiredError`` (402) on both
    paths. Either way it carries the partial ``ImproveResult`` as
    ``improve_result``.

    ``reason`` is what the remaining stages are skipped with: the abort itself,
    or the more specific ``budget_exhausted`` when that is why the stage failed.
    """
    _skip_stages(result, remaining_stages, reason)
    result.error = stage_result.error
    logger.error(
        "improve: fatal stage '%s' failed, run stopped: %s", stage.name, stage_result.error
    )

    # Lazy: cognee.exceptions pulls in fastapi, and this path runs only when a
    # fatal stage has already failed.
    from cognee.exceptions import CogneeSystemError

    error = stage_result.exception
    if error is None:
        if reason == REASON_BUDGET_EXHAUSTED:
            from cognee.infrastructure.llm.exceptions import LLMPaymentRequiredError

            error = LLMPaymentRequiredError(
                f"improve: fatal stage '{stage.name}' stopped on an exhausted LLM budget: "
                f"{stage_result.error}"
            )
        else:
            error = CogneeSystemError(
                message=f"improve: fatal stage '{stage.name}' errored: {stage_result.error}",
                name="ImproveFatalStageError",
                log=False,
            )

    try:
        error.improve_result = result  # type: ignore[attr-defined]
    except (AttributeError, TypeError):
        # Exceptions that reject attribute assignment (__slots__, some C-level
        # types) simply carry no partial result.
        logger.debug("improve: could not attach partial result to %s", type(error).__name__)

    return error


def _start_background_run(
    execute: Callable[[], Coroutine[Any, Any, None]], result: ImproveResult, operation: Any
) -> asyncio.Task:
    """Launch a run and finalize even cancellation before its first task step.

    Such a cancellation never enters the coroutine's ``finally``. The done
    callback finishes the result and registers the deferred row close so
    ``wait_for_background_tasks()`` also drains that write. Create the inner
    coroutine only after the task starts, to avoid an unawaited coroutine.
    """
    started = False

    async def run() -> None:
        nonlocal started
        started = True
        await _run_detached(execute(), operation)

    def finish_unstarted(task: asyncio.Task) -> None:
        if started or not task.cancelled():
            return
        try:
            task.exception()
        except asyncio.CancelledError as error:
            result.error = _pre_stage_error_text(error)
            result.finished = True
            register_background_task(asyncio.create_task(finish_operation(operation, error=error)))

    task = asyncio.create_task(run())
    task.add_done_callback(finish_unstarted)
    return register_background_task(task)


async def _run_detached(execute: Coroutine[Any, Any, None], operation: Any) -> None:
    """Await the claimed run where a failure has nowhere to raise.

    A fatal stage, or a failure before the stages (the lock wait, the
    capability probe), is logged and already on ``result.error`` for whoever
    awaits ``result.wait()``. The deferred row close in ``finally`` is
    unconditional: even a cancelled run records ``failed: CancelledError`` —
    with the close deferred, skipping it would leave the run with no row at all.
    """
    error: BaseException | None = None
    try:
        await execute
    except Exception as caught:
        error = caught
        logger.warning("improve: background run failed: %s", caught, exc_info=True)
    except BaseException as caught:
        error = caught
        raise
    finally:
        await finish_operation(operation, error=error)


async def _improve_remotely(
    remote_client: Any,
    dataset: str | UUID,
    *,
    session_ids: list[str],
    build_global_context_index: bool | None,
    build_truth_subspace: bool,
    review_conflicts: bool | None,
    run_in_background: bool,
    checkout: str | None,
    overrides: dict,
) -> ImproveResult:
    """Forward every option to the configured server, which runs the same
    stages and hands back its ``ImproveResult``.

    ``run_in_background=True`` over serve() is fire-and-forget: the server
    returns the running result and finishes on its own, but no local task is
    attached, so ``result.status`` stays ``"running"`` and ``await
    result.wait()`` returns immediately. There is no polling endpoint yet.
    """
    payload = await remote_client.improve(
        dataset,
        session_ids=session_ids or None,
        build_global_context_index=build_global_context_index,
        build_truth_subspace=build_truth_subspace,
        review_conflicts=review_conflicts,
        run_in_background=run_in_background,
        checkout=checkout,
        **overrides,
    )
    return ImproveResult.from_remote_payload(payload, session_ids)


def _send_improve_telemetry(
    dataset: str | UUID,
    session_ids: list[str],
    *,
    user: Any,
    run_in_background: bool,
    build_global_context_index: bool,
    build_truth_subspace: bool,
    review_conflicts: bool,
) -> None:
    # cognee/__init__.py imports this module, so the version has to be read at
    # call time; its own NOTE explains why __version__ sits at the top there.
    from cognee import __version__ as cognee_version

    send_telemetry(
        "cognee.improve",
        user,
        additional_properties={
            "dataset": str(dataset),
            "session_count": len(session_ids),
            # Session ids are user-chosen strings; send_telemetry hashes this
            # key centrally (TELEMETRY_SANITIZED_PROPERTIES), never sent raw.
            "session_ids": ",".join(session_ids),
            "run_in_background": run_in_background,
            "build_global_context_index": build_global_context_index,
            "build_truth_subspace": build_truth_subspace,
            "review_conflicts": review_conflicts,
            "cognee_version": cognee_version,
        },
    )
