---
name: FR-0021-cognee-fork-status-masking-fix
primary: "cognee/modules/pipelines/methods/get_pipeline_run_by_dataset.py"
tests: "cognee/tests/integration/tasks/test_cognify_rollback_recovery.py"
skills:
  - cognee
status: superseded
priority: High
sprint: Q4-2026
destination: "https://github.com/US-CHI-EVDN-MSP/sandbox-cognee"
superseded_by: FR-0012
---

> **Superseded by `FR-0012-startup-recovery-must-not-mask-a-newer-completed-run.md`.**
> This fork-scope duplicate pointed at the wrong repository (`gh-jcastano/cognee@12a91fb3c`)
> and a nonexistent ticket (`TD-0066`). FR-0012 is the canonical work order and was
> implemented via run-based status ranking on 2026-11-13.

# Feature Request: Status-Masking Fix (Cognee Fork)

Fix the recovery behavior that masks a newer completed dataset processing run
with an older abandoned run's error status.

**ID:** FR-0021 (superseded)
**Status:** Superseded by FR-0012 (2026-11-13)
**Destination:** `US-CHI-EVDN-MSP/sandbox-cognee`
**Date identified:** 2026-11 (via ProjectMeta TD-0069 investigation)

---

## Scope (Cognee Fork)

This work order belongs in the external Cognee fork repository. It addresses
fork implementation defects that affect ProjectMeta's MCP integration but are
not ProjectMeta's responsibility to fix.

**ProjectMeta's tracking is under
TD-0069-reconcile-cognee-dataset-context-and-status-diagnostics.**

---

## Problem

When a dataset processing pipeline is abandoned and later recovers, the recovery
code writes an error row with `created_at = now()`. If a newer pipeline run
completes after that, the error row's timestamp is newer, and status queries
rank it first, returning the error status even though processing actually
succeeded.

### Root Cause Implementation

**Confirmed in the sandbox repository before the fix (base `main`, `b0d7b1ab6`):**

- `cognee/modules/cognify/recovery.py:127-144`: Writes an errored row when
  closing an abandoned run, with `created_at = now()`
- `cognee/modules/pipelines/methods/get_pipeline_run_by_dataset.py:11-29`:
  Ranks rows by `created_at` descending, returning the newest row
- `cognee/tests/integration/tasks/test_cognify_rollback_recovery.py:488-565`:
  Current test asserts the abandoned row is last even when a newer completed
  run exists; this test encodes the masking behavior, not a fix

### Example

1. Run A starts at T1, processes data, then abandons
2. Run B starts at T2 > T1, completes successfully
3. Recovery closes Run A, writes error row at T3 > T2
4. Status query returns Run A's error instead of Run B's success

---

## Desired State

- Recovery must not write rows with `created_at` newer than already-completed
  runs for the same dataset
- Status queries must return the correct completion state, not a recovery
  artifact's timestamp
- The test must reflect the corrected behavior: error rows do not mask newer
  successful runs

---

## Affected Files (Fork)

| File | Issue |
| --- | --- |
| `cognee/modules/cognify/recovery.py:127-144` | Error row timestamp handling |
| `cognee/modules/pipelines/methods/get_pipeline_run_by_dataset.py:11-29` | Row ranking by created_at |
| `cognee/tests/integration/tasks/test_cognify_rollback_recovery.py:488-565` | Test encodes masking behavior |

---

## Proposed Solutions (historical)

1. **Option A:** Do not write new `created_at` for recovery rows; preserve the
   abandoned run's original timestamp
2. **Option B:** Mark recovery rows distinctly (e.g., `is_recovery_error=true`)
   so status queries can exclude them from the newest-row selection
3. **Option C:** Use a separate error table for recovery diagnostics; do not
   interleave error rows with pipeline run rows

**Implemented instead (FR-0012, Option B there):** rank each dataset's latest
run by its start (`coalesce(started_at, created_at)`), so a recovery row cannot
outrank a newer run. No schema field and no new table were needed.

---

## Acceptance Criteria

- [x] Status query returns the correct completion state for a dataset with both
  abandoned and completed runs
- [x] Recovery error diagnostics remain available (not discarded)
- [x] Integration test reflects corrected behavior
- [x] No regression in other recovery or status-query scenarios

---

## Impact on ProjectMeta

This defect does not prevent ProjectMeta's MCP integration from working.
However, it means that:

- Historical `HR-Docs` dataset shows `DATASET_PROCESSING_COMPLETED` now, but
  may have shown an error status when this masking was active
- Agents retrieving dataset status via MCP may see stale or incorrect statuses
  if abandoned runs are in the history

The earlier claim that this "need not block ProjectMeta's work" was superseded
by TD-0069, which tracks this fix as a prerequisite. With FR-0012 implemented,
that prerequisite is met.

---

## Related Work

- **ProjectMeta TD-0069:** Reconcile Cognee dataset context and status diagnostics
- **Canonical work order:** `FR-0012-startup-recovery-must-not-mask-a-newer-completed-run.md`
- **Repository:** `US-CHI-EVDN-MSP/sandbox-cognee`
