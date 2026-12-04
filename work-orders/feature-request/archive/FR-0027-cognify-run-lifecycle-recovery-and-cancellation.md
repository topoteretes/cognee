---
name: FR-0027-cognify-run-lifecycle-recovery-and-cancellation
primary: cognee/modules/cognify/recovery.py
tests: [cognee/tests/unit/modules/cognify/test_recovery.py, cognee/tests/unit/modules/pipelines/test_run_cancellation.py, cognee/tests/unit/api/test_cognify_cancel.py, cognee/tests/journeys/test_cognify_cancel_journey.py]
skills: cognee-server, cognee-performance
status: Implemented
priority: Medium
assignee: Copilot (AI)
---

# FR-0027: Recover and cancel stuck cognify runs without a restart

**Status:** Implemented. Earlier completion claims are superseded by this evidence ledger.
**Branch:** `feature-request/FR-0027-cognify-run-cancel`

## Problem

[FR-0025](archive/FR-0025-sequential-cognify-processing-low-memory.md) addressed low-memory
processing but left four lifecycle concerns:

1. Startup recovery can take minutes and must not prevent liveness requests.
2. A process can die leaving a run STARTED; the running API must revisit abandoned runs.
3. Operators need to stop a background cognify without restarting the server or losing
   documents whose writes are already durable.
4. Two exception-telemetry tests and one graph-provenance routing test previously failed
   depending on test order. Their results must be verified, not inferred from unrelated tests.

The first implementation did not satisfy these requirements. Its cancel request waited for
the dataset lock held by the run, then changed database status without stopping the writer.
It also used the wrong pipeline name and swallowed authorization errors. Its heartbeat
sweep could mistake a live writer for a dead owner. Those paths have been replaced.

## Approved behavior and boundaries

- Cancellation targets **executing background cognify runs in this API process**.
- `POST /api/v1/cognify/{dataset_id}/cancel` requires dataset write permission and returns
  **202** with `status`, `dataset_id`, and `pipeline_run_id`. Acceptance is not completion.
- The owning task stops its work, runs its existing rollback, and appends an ERRORED row
  with `error_class=CancelledPipelineRunError`. Repeated requests do not cancel rollback again.
- No active run, a queued/foreground run, or a run owned elsewhere returns **409**, not
  a successful no-op. Missing/inaccessible datasets retain existing authorization semantics
  (403, or 404 when the authorization helper returns no dataset).
- Wait for terminal status before retrying. Completed, durably stored items are preserved;
  incremental cognify skips them. Undurable S3 writes still require whole-run rollback.
- Recovery reuses the existing **OS file-lock ownership proof**, not PID/heartbeat guesses.
  Legacy/remote rows without a verifiable local ownership marker are not closed.
- The existing minimum age remains 3600 seconds by default
  (`COGNEE_STALE_RUN_RECOVERY_MIN_AGE_SECONDS`); the existing periodic interval is 300 seconds.
- No new schema, scheduler, cross-process cancel protocol, or partial-document checkpoint.
  Cancelling non-cognify operations is outside scope.
- SDK: `cognee.cancel_cognify(dataset_id, user=None)`, local or connected through `serve()`.
  CLI reuses the existing `--api-url` transport rather than adding another credential mechanism.

## Acceptance criteria and citations

Paths below are repository-relative evidence; checked items have executed tests, not merely code.

- [x] Design choices resolved with the operator: 202 acceptance, eventual ERRORED,
  background-only/process-local cancellation, 409 conflicts, SDK and CLI.
  The decisions above are the durable specification, reflecting operator approval in
  the implementation conversation. No `/grill-me` execution is claimed.
- [x] With recovery in progress, `/health` answers
  within seconds and the team helper's `up` succeeds without retry.
  Background lifespan behavior is tested in
  [`test_recovery_service_does_not_block_startup_and_reports_readiness`](../../cognee/tests/unit/modules/cognify/test_recovery.py).
  `test_health_remains_live_while_recovery_is_blocked` also proves that liveness
  does not invoke database probes during recovery. A controlled 180-second recovery
  served real HTTP: the actual team helper's `wait_for_health` returned in **0.037 s**,
  `/health` returned 200/degraded/recovering, `/health/ready` returned 503, then 200
  after recovery finished. This substituted a delayed recovery coroutine; it did
  not measure rollback of a real abandoned production run. Separately, the final
  Docker deployment's `cognee_team.py up` succeeded without retry, real abandoned
  runs were recovered, and both health endpoints returned 200. The operator explicitly
  accepted these combined checks in place of one real three-minute rollback:
  "Accept combined evidence and mark Implemented." This is an approved evidence
  substitution, not a claim that a real three-minute production rollback was measured.
- [x] Readiness reports recovering, ready, and failure. Failed recovery does not report
  success; later successful recovery clears failure.
  Implementation: [`recovery.py`](../../cognee/modules/cognify/recovery.py),
  [`readiness_state.py`](../../cognee/api/health/readiness_state.py),
  [`get_health_router.py`](../../cognee/api/v1/health/routers/get_health_router.py).
  Tests: `test_readiness_state`,
  `test_recovery_service_does_not_block_startup_and_reports_readiness`,
  `test_failed_rollback_is_not_reported_ready_and_a_later_pass_can_recover`,
  `test_candidate_loading_failure_is_not_reported_ready` in
  [`test_recovery.py`](../../cognee/tests/unit/modules/cognify/test_recovery.py).
- [x] The running recovery service revisits eligible abandoned runs without restart,
  leaves locked/unverifiable owners alone, and rechecks terminal status after claiming ownership.
  Evidence: [`run_ownership.py`](../../cognee/modules/pipelines/run_ownership.py);
  `test_recovery_service_revisits_young_runs_and_stops_on_exit`,
  `test_unverifiable_ownership_is_never_rolled_back`, and
  `test_terminal_run_is_rechecked_after_claim` in
  [`test_recovery.py`](../../cognee/tests/unit/modules/cognify/test_recovery.py).
- [x] Minimum-age guard preserved and tested by `test_recent_run_is_treated_as_live` in
  [`test_recovery.py`](../../cognee/tests/unit/modules/cognify/test_recovery.py).
- [x] Cancel does not acquire the writer's dataset lock, stops the owning task,
  records the cancel reason, releases the lock, and allows another dataset to continue.
  Evidence: [`run_cancellation.py`](../../cognee/modules/pipelines/run_cancellation.py),
  [`pipeline_execution_mode.py`](../../cognee/modules/pipelines/layers/pipeline_execution_mode.py),
  [`run_tasks.py`](../../cognee/modules/pipelines/operations/run_tasks.py), and
  [`test_run_cancellation.py`](../../cognee/tests/unit/modules/pipelines/test_run_cancellation.py).
  Regressions cover repeated requests during rollback, immediate handoff cancellation,
  and server shutdown.
- [x] Write authorization is enforced before cancellation; unauthorized calls return
  403 without requesting cancellation. No active run returns the agreed 409.
  Evidence: [`test_cognify_cancel.py`](../../cognee/tests/unit/api/test_cognify_cancel.py)
  covers the service, HTTP route, local/remote SDK dispatch, and CloudClient request/errors.
  CLI registration and transport tests are in
  [`test_api_dispatch.py`](../../cognee/tests/cli_tests/cli_unit_tests/test_api_dispatch.py)
  and [`test_cli_utils.py`](../../cognee/tests/cli_tests/cli_unit_tests/test_cli_utils.py).
- [x] Real storage cancellation preserves completed documents and retry processes only
  unfinished documents, including cancellation during indexing.
  [`test_cognify_cancel_journey.py`](../../cognee/tests/journeys/test_cognify_cancel_journey.py)
  passes all three real-storage scenarios: extraction with/without early indexing,
  and cancellation while indexing (both runs close with the cancel reason).
- [x] Original order-dependent tests pass in a wider selection, or each has a root cause and
  fix/tracked quarantine. The telemetry tests passed in the full API/graph sibling run
  (2357 collected; unrelated failures remain). That run reproduced the graph test failure:
  the legacy branch called an unmocked `get_graph_engine`, opening a database left by
  earlier tests. The test now supplies its own legacy-capable engine double. All graph
  siblings, both original files, and lifecycle/deployment tests then passed together
  (**413 passed**). No test was quarantined.
  Evidence: [`test_exception_telemetry.py`](../../cognee/tests/unit/api/test_exception_telemetry.py),
  [`test_graph_provenance_delete_routing.py`](../../cognee/tests/unit/modules/graph/test_graph_provenance_delete_routing.py).
- [x] Team guide documents readiness, cancel, monitoring and fresh-terminal resume.
  See [rebuild/restart and processing runbook](../../docs/guides/cognee-team-local-deployment.md),
  the [SDK example](../../examples/guides/cancel_cognify.py), and
  [example index](../../examples/README.md).
- [x] Changed Python files pass Ruff check/format; the route snapshot passes.

## Validation record

- Lifecycle, readiness, rollback, authorization, SDK/CloudClient, CLI, all graph siblings,
  original telemetry tests and team deployment helper: **413 passed**
  (`--timeout=300`, no concurrent pytest processes).
- Real-storage mock-AI cancel/resume journeys plus route snapshot: **4 passed**.
- Full API/graph sibling run before the graph isolation fix: **69 failed, 2285 passed,
  3 skipped**. This is not a clean suite result. Only the reproduced graph isolation
  failure is fixed here; the other failures are not all baseline-classified.
- Pipeline/cognify/CLI/API-cancel broader selection: **614 passed, 1 failed**. The sole failure,
  `TestCognifyMakesOneCall::test_single_call_under_cognify_name_with_resolver`, was previously
  reproduced on pre-FR base `20e3cef58`; it is not fixed by this FR.
- Operator's current/base comparison of portable-resolver, summary-method and find-data tests:
  both **39 failed, 45 passed, 597 warnings**. Matching aggregate counts support a pre-existing
  baseline problem; individual failure equality has not been independently established.
- A 30-second test timeout was too short for the session-wide migration fixture and caused
  setup errors. The isolated 300-second rerun above passed.
- Final `docker build -t cognee-team:dev .`: **passed**. Deployed image:
  `sha256:179e2f4cfde8164efdc2a704c510d57c748e2e5c29da2c093ffe800c22aec822`.
- Final deployment command: **passed**, without retry:

  ```bash
  COGNIFY_PROCESSING_MODE=sequential \
  COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH=16 \
  KUZU_BUFFER_POOL_SIZE=2147483648 COGNEE_UI_TAG=fork \
  uv run --with keyring distributed/deploy/team/cognee_team.py up \
    --env-name team-local --image cognee-team:dev --timeout-seconds 600 \
    --source /Users/johncastano/Documents/GIT-HOME/OPENSRC/cognee
  ```

  The existing source slot and persistent mounts were retained. Runtime settings
  and SHA-256 hashes of registry, background driver, and health router matched
  the tested checkout. `uv run --with keyring distributed/deploy/team/cognee_team.py check`:
  **passed**. API and frontend healthy; `/health/ready` returned 200.
- Live target dataset `01a2cec4-d5f0-55ca-8959-fac5b5eab6cf`:
  - Before cancellation: **437 completed / 5319 pending / 5756 total**.
  - Run `f0064eeb-0586-46ff-bc87-36f8c8537107`: cancellation returned **202 in
    2.499477 s**, naming the correct run. Independent `/health`: **200 in 0.041219 s**.
  - The owner finished rollback approximately 6.6 seconds after accepting cancellation.
    Memory status reported **DATASET_PROCESSING_ERRORED / CancelledPipelineRunError**.
  - After cancellation: **437 completed / 5319 pending / 5756 total**; completed work preserved.
  - Resume without restart or re-ingestion: run
    `12c0c101-57ff-4805-8743-bf8d7ff79aaa` accepted and STARTED, non-stalled.
    Early progress counted 287 already-processed items; the real-storage journey
    separately verifies skipped-item results and only unfinished extraction executes.
  - Dataset left processing in the final image, with sequential mode and 2 GiB graph buffer.
- No claim of a real three-minute production rollback benchmark, worker-kill drill,
  full-unit-suite success, final commit, or push.

## Acceptance decision

The operator accepted the controlled 180-second HTTP/helper measurement plus successful
real Docker recovery, deployment, cancellation, and resume. All criteria above are closed
under that approved evidence standard. A full production-corpus completion and a
worker-kill drill are not claimed. No commit or push was performed during this iteration.
