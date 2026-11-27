---
name: FR-0027-cognify-run-lifecycle-recovery-and-cancellation
primary: cognee/modules/cognify/recovery.py
tests: [TBD - added by the implementation; see Testing Requirements]
skills: cognee-server, cognee-performance
status: draft
priority: Medium
sprint:
assignee:
completed_on:
completion_evidence:
workstream_action_item_ref:
---

# Feature Request: Recover and cancel stuck cognify runs without a restart

**ID:** FR-0027
**Status:** Draft
**Priority:** Medium
**Raised by:** John Castano
**Date:** 2026-11-27
**Target milestone:**
**Sprint:**
**Assignee:**

---

> ## Design not yet approved — run `/grill-me` first
>
> This FR lists gaps and a proposed direction, not an approved design. Before any code change,
> the human runs the `/grill-me` skill against it and records the outcome in "Grill-me outcome".
> An implementation agent that finds that section empty MUST stop and tell the human. Item 4
> (the order-dependent tests) is investigation only and may start without it.

---

## Problem

[FR-0025](FR-0025-sequential-cognify-processing-low-memory.md) fixed the out-of-memory kill and
added a read-time `stalled` hint, but it deliberately left the **run lifecycle** alone. Four gaps
were found during its real 16 GB run (2026-11-24 to 2026-11-25). They share one root: the only
way to end or clean up a cognify run is to restart the API process, and a restart both blocks the
API and discards the work in progress.

1. **Startup recovery blocks `/health`.** `recover_stale_pipeline_runs_on_startup()` is awaited
   inside the API lifespan before "Backend server has started"
   ([client.py:137-139](../../cognee/api/client.py)). It rolls back each abandoned run, so the API
   answers nothing until the rollback finishes: about 18 s once, about 2 minutes on 2026-11-25
   and about 3.5 minutes on 2026-11-24 (rolling back 5230 orphaned `EdgeType` nodes). The team
   helper waits for `/health` for `--timeout-seconds`
   ([cognee_team.py](../../distributed/deploy/team/cognee_team.py)), so `cognee_team.py up`
   reports "container cognee-team is unhealthy" for a stack that comes up fine. The runbook in
   FR-0025 had to tell the operator not to run `up` again.
2. **A live but hung or orphaned run is never recovered.** Recovery runs only at startup and
   skips runs younger than `COGNEE_STALE_RUN_RECOVERY_MIN_AGE_SECONDS` (default 3600). A gunicorn
   worker that is killed and respawned inside a live container leaves its run `STARTED` with
   nothing running (seen on 2026-11-24, run `41b0ede3`). `stalled: true` reports it; nothing
   closes it, and the dataset stays marked as being processed.
3. **No cancel.** Searching the cognify and datasets routers finds no way to stop a running
   pipeline. Stopping one means restarting the container, which rolls back the document in
   progress. On 2026-11-25 that discarded 113 minutes of work on one document.
   `cognee/infrastructure/background_tasks.py` states that nothing is cancelled on timeout.
4. **Order-dependent tests.** Three tests pass alone and fail in a wide unit run:
   `test_exception_telemetry.py` (two) and `test_graph_provenance_delete_routing.py` (one). The
   cause was not found. A wide run that fails for reasons unrelated to the change under test
   trains reviewers to ignore failures.

Cost of not doing this: an operator with a hung run has one remedy (restart), pays minutes of
unavailability for it, loses the in-progress document, and gets a false "unhealthy" from the
helper while recovery runs.

---

## Proposed Solution

Direction only; the grill-me decides the shape.

- **Liveness before recovery (gap 1).** `/health` answers as soon as the process can serve it.
  Recovery moves out of the lifespan critical path (a background task started at boot), and
  readiness-sensitive callers learn when it finishes. Open choice: a separate readiness field on
  `/health` versus a new endpoint. The team helper's wait then succeeds on liveness and can
  report "recovery in progress" instead of "unhealthy".
- **Recover a run whose owner is gone while the API is up (gap 2).** A run needs a way to say who
  is running it, so a periodic sweep can tell "owner alive, just slow" (leave it; `stalled`
  already says so) from "owner gone" (roll back and close as abandoned, exactly as startup
  recovery does today). The owner marker should live in the existing `pipeline_runs.run_info`
  JSON so no migration is needed. The one-hour minimum age stays as the guard against closing a
  run another process is still starting.
- **Cancel a run (gap 3).** An authenticated, authorised call that stops a run's tasks, closes
  the run as cancelled or errored with a clear reason, and applies the same rollback as
  recovery. The grill-me decides whether finished chunks of the in-progress document are kept
  (today the whole document is rolled back; that is also the largest cost in gap 3).
- **Find and fix the test-order cause (gap 4)**, or record a root cause and a quarantine plan if
  it is a test-isolation defect that belongs in another suite.

---

## User Stories

- As a **team-stack operator**, I want **`cognee_team.py up` to report success while recovery
  finishes in the background** so that I do not rerun `up` or assume the stack is broken.
- As a **support operator**, I want **a run whose process died to be closed automatically
  while the API stays up** so that the dataset is not stuck "being processed" until the next
  restart.
- As a **user who started the wrong or a stuck run**, I want **to cancel it without restarting
  the server** so that other users and datasets are not interrupted.
- As a **maintainer**, I want **the wide unit run to be order-independent** so that a failure
  means something.

---

## Acceptance Criteria

- [ ] `/grill-me` outcome is completed before the lifecycle changes (gaps 1-3) begin.
- [ ] With an abandoned run that takes about 3 minutes to roll back, `GET /health` answers
  within seconds of process start, and `cognee_team.py up` exits successfully without a retry.
- [ ] A readiness signal reports "recovery in progress" and then "complete"; a test asserts both
  states.
- [ ] A run left `STARTED` by a worker that no longer exists is rolled back and closed as
  abandoned by a sweep while the API stays up, without a restart. A run whose owner is alive is
  never closed by the sweep, however long it takes.
- [ ] The one-hour minimum age (or its replacement) still protects a run another process has just
  started; a test pins it.
- [ ] A cancel call stops a running cognify, closes the run with a reason that says it was
  cancelled, and rolls back the in-progress document the same way recovery does; completed
  documents keep their `COMPLETED` status.
- [ ] Cancel requires write permission on the dataset; a user without it gets 403 and nothing
  stops. Cancelling a run that is not running answers a clear non-error "nothing to cancel".
- [ ] The cancelled run's dataset can be cognified again straight away, and the retry skips the
  completed items.
- [ ] The three tests either pass in the wide run, or each has a recorded root cause and a fix
  or an explicit, tracked quarantine. `uv run pytest cognee/tests/unit -q` shows no
  order-dependent failure among them.
- [ ] Docs: the team guide's restart and recovery section describes cancel and the readiness
  signal; the FR-0025 runbook note about not rerunning `up` is removed or marked historical.
- [ ] Changed Python files pass `ruff check` and `ruff format`.

---

## Scope

### In scope

- Moving startup recovery off the `/health` critical path, and a readiness signal.
- Owner marking for runs and a periodic sweep that recovers orphaned `STARTED` runs.
- A cancel operation for cognify runs (API and, if the grill-me agrees, SDK and CLI).
- Root-causing the three order-dependent tests.
- Tests and documentation for the above.

### Out of scope

- Throughput, storage and sequential-mode defaults (FR-0026).
- A general job scheduler or queue; this FR only ends and cleans up runs that already exist.
- Cancelling pipelines other than cognify (add, memify, improve), unless the grill-me widens it.
- Keeping partial results of a cancelled document, unless the grill-me chooses it; the default
  is today's rollback.
- New database tables or columns (the owner marker uses `run_info`); a schema change needs its own
  review.

---

## Affected Components

| File or module | Change type | Notes |
| -------------- | ----------- | ----- |
| `cognee/modules/cognify/recovery.py` | Modify | Run as a background task; shared rollback-and-close used by the sweep and cancel |
| `cognee/api/client.py` | Modify | Lifespan no longer awaits recovery; readiness state; health response |
| `cognee/modules/pipelines/operations/run_tasks.py` | Modify | Stamp the owner in the run's `run_info`; keep the run's task handle so it can be cancelled |
| `cognee/modules/pipelines/operations/log_pipeline_run_progress.py` | Modify/verify | Carry the owner and heartbeat with the existing progress snapshot |
| `cognee/infrastructure/background_tasks.py` | Modify/verify | Registry used to find and cancel a run's task and to run the sweep |
| `cognee/api/v1/cognify/routers/get_cognify_router.py` or `cognee/api/v1/datasets/routers/get_datasets_router.py` | Modify | Cancel endpoint, authorisation, response shape |
| `distributed/deploy/team/cognee_team.py` | Modify | Wait on liveness; report "recovery in progress" |
| `docs/guides/cognee-team-local-deployment.md` | Modify | Recovery, readiness and cancel documentation |
| `cognee/tests/unit/modules/cognify/test_recovery.py` | Modify | Background recovery, sweep, owner-alive guard, age guard |
| `cognee/tests/unit/api/test_exception_telemetry.py`, `cognee/tests/unit/modules/graph/test_graph_provenance_delete_routing.py` | Investigate | Order dependence (gap 4) |
| `cognee/tests/journeys/` | Add | Cancel then retry on a real run, with the mock AI |

---

## Architecture Notes

- Data flow: today recovery runs once, synchronously, in the lifespan. The target is the same
  rollback code reached from three places (boot task, periodic sweep, cancel call), so one
  function owns "roll back and close as abandoned or cancelled".
- Owner marker: a worker or process identity plus a heartbeat in `run_info`. Open: how to tell a
  respawned gunicorn worker (new pid, same container) from the original owner; a pid alone is
  not enough, a boot id or per-process random id is.
- A cancelled run must not be mistaken for a failure by the retry logic; its status vocabulary
  reuses `PipelineRunStatus` unless the grill-me adds a state (a new state touches DTOs and the
  UI, and needs its own review).
- Concurrency: the sweep and a cancel can race with a run that is finishing. Closing must be
  conditional on the run still being `STARTED`.
- No new dependency. New environment settings are likely (sweep interval); they join the
  existing `PIPELINE_*` / `COGNEE_STALE_RUN_RECOVERY_*` family and `.env.template`.
- Public API change: a new cancel endpoint and a health or readiness field. Both need the
  route snapshot in `cognee/tests/journeys/api_routes_snapshot.json` updated deliberately.
- An ADR is expected only if the grill-me adds a new run state or a cross-process owner
  protocol.

---

## Security Considerations

- Cancel is a state-changing, user-facing call: it must require write permission on the dataset
  (the existing permission check), must not let one tenant cancel another's run, and must not
  reveal whether a run exists in a dataset the caller cannot read.
- The sweep closes runs on its own authority; it must never close a run whose owner is alive,
  or a legitimate long run would be rolled back and lose hours of work.
- Status, logs and responses must not add host paths, API keys or document text.
- The readiness field is unauthenticated like `/health`; it must say only "ready" or "recovering".
- No new outbound requests and no new file-system access.

---

## Testing Requirements

### Unit tests

- Recovery started as a background task: the lifespan returns before it finishes; readiness
  shows "recovering" then "ready".
- Recovery that raises leaves readiness reporting the failure and never blocks boot.
- Sweep closes a `STARTED` run whose owner marker is not alive; leaves a run whose owner is alive.
- Sweep respects the minimum age; a freshly started run is untouched.
- Closing is conditional: a run that completed between selection and closing is left alone.
- Cancel: authorised caller stops the run and gets the reason recorded; unauthorised gets 403;
  a run that is not running answers "nothing to cancel".
- Cancel rolls back only the in-progress document; completed items keep `COMPLETED`.
- Route snapshot test updated for the new endpoint and health field.

### Integration tests

- (Journey, deterministic mock AI) Start a slow background cognify, cancel it, assert the run is
  closed with the cancel reason and the graph holds only completed documents, then cognify again
  and assert only the unfinished items are processed.
- (Journey) A `STARTED` row with an owner that no longer exists is closed by the sweep without a
  restart.
- Team helper test: `up` succeeds while a simulated slow recovery is still running.

### Manual verification steps

1. Start a sequential cognify on a large dataset, kill the gunicorn worker (not the container),
   and confirm the sweep closes the run within the configured interval and `/datasets/status`
   stops reporting it as processing.
2. Restart the stack with an abandoned run holding thousands of nodes; confirm `/health` answers
   within seconds and `cognee_team.py up` succeeds.
3. Start a cognify, cancel it through the API, confirm status, rollback and an immediate retry.
4. Run the three tests alone, then inside `uv run pytest cognee/tests/unit -q`, and confirm both
   give the same result.

---

## Open Questions

| Question | Best guess / status |
| -------- | ------------------- |
| Separate readiness field on `/health`, or a new endpoint? | [unresolved] - field keeps one URL for the helper |
| How does a run record its owner so a respawned worker is not mistaken for the owner? | [unresolved] - random per-process id plus heartbeat in `run_info` |
| Sweep interval and the age guard for the sweep (reuse the 3600 s minimum?) | [unresolved] - the guard protects fresh starts; a heartbeat may allow a shorter value |
| New run state `cancelled`, or `ERRORED` with a cancel reason? | [unresolved] - reuse avoids DTO and UI changes |
| Keep the finished chunks of a cancelled document? | [unresolved] - default is today's rollback |
| Cancel through SDK and CLI as well as HTTP? | [unresolved] |
| Are the three tests a shared-state leak (logger, telemetry or provenance singletons) or a real ordering bug? | [unresolved] - gap 4 investigation answers it |

---

## Grill-me outcome

**Status: NOT DONE. Gaps 1-3 are blocked until the human completes this section.**

| Field | Value |
| ----- | ----- |
| Grill-me session date | |
| Run by | |
| Option chosen | |
| Additional requirements (binding) | |
| Requirements that replace text above | |
| Open Questions still unresolved | |

---

## Context Handover — Memory Check

Skip: `workstream_action_item_ref` is empty and this work order is not part of a named MVP sprint.

---

## References

- [FR-0025](FR-0025-sequential-cognify-processing-low-memory.md) — where the gaps were found:
  Evidence record, "Closing decision" and Step 17.
- [FR-0026](FR-0026-cognify-storage-throughput-and-llm-offload-experiments.md) — throughput
  work; lists these gaps as "Related gaps" and does not own them.
- `cognee/modules/cognify/recovery.py` — startup recovery and `_close_as_abandoned`.
- `cognee/api/client.py` — lifespan that awaits recovery.
- `distributed/deploy/team/cognee_team.py` — `wait_for_health`.
- `docs/guides/cognee-team-local-deployment.md` — team-stack restart and recovery guidance.
