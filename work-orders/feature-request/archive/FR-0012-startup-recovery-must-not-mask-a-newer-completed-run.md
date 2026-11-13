---
name: FR-0012-startup-recovery-must-not-mask-a-newer-completed-run
primary: cognee/modules/cognify/recovery.py
tests: cognee/tests/integration/tasks/test_cognify_rollback_recovery.py
skills: cognee-server
status: implemented
priority: High
sprint: Q4-Nov-2026
assignee: John Castano
completed_on: 2026-11-13
completion_evidence: "Option B (run-based status ranking) on branch fix/fr-0012-run-based-status: cognee/modules/pipelines/methods/get_pipeline_run_by_dataset.py; cognee/tests/integration/tasks/test_cognify_rollback_recovery.py; cognee/tests/unit/modules/pipelines/test_latest_run_status.py"
workstream_action_item_ref:
---

# Feature Request: Stop startup recovery from masking a newer completed run with an ERRORED status

**ID:** FR-0012
**Status:** Implemented (2026-11-13)
**Priority:**
**Raised by:** John Castano
**Date:** 2026-10-07
**Target milestone:**
**Sprint:** Q4-Nov-2026
**Assignee:** John Castano

---

## Problem

A dataset can report `DATASET_PROCESSING_ERRORED` when its latest cognify run actually completed. Startup recovery closes an abandoned run by writing a new `ERRORED` row stamped with the current time. The dataset status is "the newest row by `created_at`", so that late `ERRORED` row outranks an earlier `COMPLETED` row from a newer run.

Observed on the team stack, 2026-10-07, dataset `HR-Docs` (`fa4601d6-d34e-53c7-91bd-16c166ed5f3b`), read from the container's relational database (read-only):

| `created_at` (UTC) | Run | Status |
|---|---|---|
| 21:27:53 | `2d25695b…` | `STARTED` (the worker later died; this run never got a closing row) |
| 22:22:50 | `08a81ba7…` | `STARTED` |
| 22:28:37 | `08a81ba7…` | `COMPLETED` |
| 22:44:05 | `2d25695b…` | `ERRORED`, `AbandonedPipelineRunError`, `started_at` 21:27:53, written by startup recovery |

- The dataset status read `DATASET_PROCESSING_ERRORED` (the newest row), although the newer run `08a81ba7…` completed and all 51 items of the dataset were marked completed per item.
- A user watching the status saw a failure and began troubleshooting a healthy dataset. Nothing in the status tells the two situations apart.
- Why the old run was abandoned (a killed worker, possibly one of the out-of-memory kills seen that day) was not verified. It is not part of this FR.
- The `ERRORED` row's timestamp (22:44:05) is 68 seconds earlier than the container's recorded start (22:45:13). Not explained; do not rely on it.

The behaviour is deliberate in one respect and a defect in another:

- **Deliberate:** `get_unterminated_pipeline_runs` is keyed by run id so an abandoned run is found "even when a newer run of the same pipeline on the same dataset later completed" (`cognee/modules/pipelines/methods/get_pipeline_run_by_dataset.py:63`), and recovery closes it so the run gate stops reporting the dataset as busy (`recovery.py:61-66`).
- **Defect:** the closing row is stamped "now", so the status query (`_latest_run_per_dataset_query`, `get_pipeline_run_by_dataset.py:11`) reads it as the dataset's latest state. The existing test asserts this ordering (`test_cognify_rollback_recovery.py:560`, `rows[-1].pipeline_run_id == abandoned_run_id`), so it records the behaviour as expected without saying whether the masking was intended.

Cost of not doing this: a false failure signal on a dataset whose data is complete, for as long as no newer run is started. Users re-run a long cognify to clear it.

---

## Proposed Solution

Keep closing abandoned runs. Change what the dataset status reports so a closed-abandoned run cannot hide a newer completed one.

**Implementation chosen: Option B (2026-11-13).** `_latest_run_per_dataset_query` now ranks by the
run's start time (`started_at`, carried onto every terminal row; `created_at` fallback for legacy
rows), then by `created_at` and `id` as tiebreakers. This fixes every caller at once and repairs
already-masked rows without a data migration, because recovery's ERRORED row already carries the
abandoned run's `started_at`.

Candidates considered:

- **Option A — Stamp the closing row at the run's last activity.** Let `log_pipeline_run_error` take an optional `created_at` and have `_close_as_abandoned` pass the abandoned run's last row time. The closing row then sorts before the newer `COMPLETED` row, and the status reads `COMPLETED`. The run gate still sees the abandoned run closed. The activity feed would show the abandonment at the run's own time, not recovery time. [TBD: whether the feed needs the recovery time as well; a separate field may be needed.]
- **Option B — Change the status query.** Rank rows by run, not by row: take each dataset's latest run by its start, then that run's newest row. An `AbandonedPipelineRunError` row from an older run then cannot outrank a newer run. Touches every caller of `_latest_run_per_dataset_query`.
- **Option C — Leave the data, document the behaviour.** Not recommended: the status stays misleading.

Existing masked rows (like the one above) are repaired by Option B without a migration: the query
change alone re-ranks them, since recovery already copied `started_at` onto the ERRORED row.

---

## User Stories

- As a **team-stack operator**, I want **a dataset whose newest run completed to report COMPLETED** so that **I do not troubleshoot or re-run a healthy dataset**.
- As a **maintainer**, I want **startup recovery to keep closing abandoned runs** so that **the run gate never leaves a dataset stuck as "already being processed"**.
- As a **user of the UI and the MCP recall state**, I want **graph counts and recall readiness to follow the real latest completed run** so that **a stale failure does not hide a finished graph**.

---

## Acceptance Criteria

- [x] With an abandoned `STARTED` run followed by a newer run that reaches `COMPLETED`, after `recover_stale_pipeline_runs_on_startup()` the dataset's status (via `get_pipeline_status` and `get_pipeline_run_by_dataset`) is `DATASET_PROCESSING_COMPLETED`.
- [x] The abandoned run is still closed: its run id has an `ERRORED` row with `error_class == "AbandonedPipelineRunError"`, and `get_unterminated_pipeline_runs()` no longer returns it.
- [x] With an abandoned run and no newer run, the dataset status is still `ERRORED` (nothing to mask), and the run gate does not report it as in progress.
- [x] A second startup does not write a second closing row for the same run (existing idempotence preserved).
- [x] `test_startup_recovery_finds_a_run_buried_under_a_newer_completed_run` is updated to assert the new, intended ordering. The old `rows[-1]` assertion is replaced with `get_pipeline_status` checks plus a comment stating the reason.
- [x] The activity feed still shows the run as abandoned: recovery still writes the ERRORED row and the feed's ordering is unchanged.
- [x] Callers of the changed query behave as before for datasets with no abandoned runs (graph counts, live updates, recall state, `get_pipeline_progress`); covered by the existing caller unit suites.
- [x] `ruff check` and `ruff format` are clean on changed files, and the integration tests in `test_cognify_rollback_recovery.py` pass (10 passed).

---

## Scope

### In scope

- The ordering or query rule that decides a dataset's pipeline status when an abandoned run is closed while a newer run exists.
- The tests that encode the current ordering.
- A short note in the team guide on how to read dataset status versus per-item state.

### Out of scope

- Why workers get killed (memory, batching). See FR-0010 and the memory findings.
- Changing the stale-run age threshold (`COGNEE_STALE_RUN_RECOVERY_MIN_AGE_SECONDS`, default 3600) or the rollback of unfinished work.
- Repairing rows on stacks already affected, unless the implementer picks an option that needs it (see Open Questions).

---

## Affected Components

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `cognee/modules/cognify/recovery.py` | Unchanged | `_close_as_abandoned` (`:127`) still writes the closing ERRORED row; it already carries `started_at` |
| `cognee/modules/pipelines/operations/log_pipeline_run_error.py` | Unchanged | No `created_at` parameter needed under Option B |
| `cognee/modules/pipelines/methods/get_pipeline_run_by_dataset.py` | Modified | `_latest_run_per_dataset_query` (`:11`) now ranks by `coalesce(started_at, created_at) desc`, then `created_at`, `id`; `get_unterminated_pipeline_runs` (`:63`) unchanged |
| `cognee/modules/pipelines/operations/get_pipeline_status.py` | Review | `get_pipeline_status`, `get_pipeline_progress` |
| `cognee/modules/data/methods/get_datasets_graph_counts.py` | Review | Uses the latest-run query (`_get_latest_cognify_runs`) |
| `cognee/api/v1/visualize/live_updates.py` | Review | Uses it to find the latest completed run |
| `cognee-mcp/src/cognee_client.py` | Review | `get_recall_state` reads the latest run |
| `cognee/tests/integration/tasks/test_cognify_rollback_recovery.py` | Modified | Regression test asserts run-based ordering; new genuine-failure case |
| `cognee/tests/unit/modules/pipelines/test_latest_run_status.py` | Added | Query ranking: masking, genuine latest failure, in-flight newer run, legacy fallback |
| `docs/guides/cognee-team-local-deployment.md` | Modified | One note on dataset status versus item state |

(Caller list from a graph trace of `_latest_run_per_dataset_query`, 2026-10-07. Whether each caller is actually affected was not tested.)

---

## Architecture Notes

- **Data flow:** only which row counts as "latest" changes (Option B). No schema change, no data migration.
- **No new dependency, config key, or public API.**
- **Compatibility:** the abandonment ERRORED row is still written, so the activity feed and anything ordering by `created_at` are unchanged. Status consumers now follow the run's start, not the row's write time.
- **ADR:** none needed.
- **Performance:** the window function's ORDER BY uses `coalesce(started_at, created_at)`; no extra pass. Negligible at this scale.

---

## Security Considerations

None identified. The change touches run-status ordering only. It accepts no user input, reads no secrets, makes no network calls, and changes no file access. It does affect what operators believe about a dataset's state, so the integration tests must cover both the masked and the genuinely failed cases (a real failure must still read `ERRORED`).

---

## Testing Requirements

### Unit tests

- Status ranking (option B): given rows for two runs on one dataset, the newer run's newest row wins regardless of when an older run's closing row was written.
- `log_pipeline_run_error` with an explicit `created_at` (option A) stores it and leaves the default unchanged when not given.

### Integration tests

- Extend `test_cognify_rollback_recovery.py`: abandoned run, then a newer completed run, then startup recovery. Assert dataset status is `COMPLETED` and the abandoned run is closed.
- Abandoned run only: status stays `ERRORED`.
- Two consecutive startups: one closing row only.
- Genuinely failed newest run (inline `ERRORED`, not abandoned) still reads `ERRORED` even when an older run completed.

### Manual verification steps

1. On a scratch stack, start a cognify, kill the worker, start a second cognify of the same dataset and let it complete.
2. Restart the server and run `cognee-cli --api-url … datasets status <dataset-id>`. Expect `COMPLETED`.
3. Query the pipeline runs (read-only) and confirm the abandoned run has a closing `ERRORED` row.
4. Repeat with no second run. Expect `ERRORED`.

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| Was the masking intended? The test asserts `rows[-1]` is the abandoned run's `ERRORED` row, but no comment says why. | [resolved — implementation] The docstring only promises the run is found and closed; the masking was an artifact of `created_at` ordering. The regression test now asserts the intended `COMPLETED` status. |
| Option A or B? | [resolved — Option B] Fixes all callers at once and repairs existing masked rows without a migration. |
| Do the activity feed or other consumers need the recovery time as well as the run's own time? | [resolved] Feed readers order by `created_at` and still see the ERRORED row at recovery time; Option B leaves them untouched. |
| Do other consumers of the latest-run query (graph counts, live updates, `get_recall_state`) show wrong data today when a dataset is masked? | [resolved — yes, before this change] They all read `_latest_run_per_dataset_query`, so they now follow the newer completed run. Existing caller suites pass. |
| Does an existing stack need a data repair? | [resolved] No; Option B changes only the query. |
| Why does the closing row (22:44:05) precede the container's recorded start (22:45:13)? | [unresolved — not part of this FR] |

---

## Context Handover — Memory Check

Skip: `workstream_action_item_ref` is empty and this work-order is not part of a named MVP sprint.

---

## References

- Evidence, 2026-10-07: read-only query of `/cognee-storage/system/databases/cognee_db` in the `cognee-team` container (`pipeline_runs` rows above; per-item `pipeline_status` for `HR-Docs`: 51 of 51 `DATA_ITEM_PROCESSING_COMPLETED`).
- Code: `cognee/modules/cognify/recovery.py:48-144`, `cognee/modules/pipelines/methods/get_pipeline_run_by_dataset.py:11-37`, `cognee/modules/pipelines/operations/log_pipeline_run_error.py`.
- Tests: `cognee/tests/integration/tasks/test_cognify_rollback_recovery.py` (buried-run and genuine-failure cases); `cognee/tests/unit/modules/pipelines/test_latest_run_status.py`.
- Related: [FR-0010](FR-0010-local-extraction-apple-gpu-mps-option.md) (memory and speed of local extraction, the likely reason workers die).
