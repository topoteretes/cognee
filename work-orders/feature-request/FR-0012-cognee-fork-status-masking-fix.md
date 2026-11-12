---
name: FR-0012-cognee-fork-status-masking-fix
primary: "External Cognee fork: https://github.com/gh-jcastano/cognee/blob/12a91fb3c"
tests: "cognee/tests/integration/tasks/test_cognify_rollback_recovery.py:488-565"
skills:
  - cognee
status: draft
priority: High
sprint: Q4-2026
destination: "https://github.com/gh-jcastano/cognee"
---

# Feature Request: Status-Masking Fix (Cognee Fork)

Fix the recovery behavior that masks a newer completed dataset processing run
with an older abandoned run's error status.

**ID:** FR-0012 (Cognee fork scope)
**Status:** Draft
**Destination:** External Cognee fork
**Date identified:** 2026-11 (via ProjectMeta TD-0066 investigation)

---

## Scope (Cognee Fork)

This work order belongs in the external Cognee fork repository. It addresses
fork implementation defects that affect ProjectMeta's MCP integration but are
not ProjectMeta's responsibility to fix.

**ProjectMeta's integration verification is tracked separately under
TD-0066-projectmeta-verify-cognee-cli-mcp-integration.**

---

## Problem

When a dataset processing pipeline is abandoned and later recovers, the recovery
code writes an error row with `created_at = now()`. If a newer pipeline run
completes after that, the error row's timestamp is newer, and status queries
rank it first, returning the error status even though processing actually
succeeded.

### Root Cause Implementation

**Confirmed at fork commit `12a91fb3c`:**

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

## Proposed Solutions

1. **Option A:** Do not write new `created_at` for recovery rows; preserve the
   abandoned run's original timestamp
2. **Option B:** Mark recovery rows distinctly (e.g., `is_recovery_error=true`)
   so status queries can exclude them from the newest-row selection
3. **Option C:** Use a separate error table for recovery diagnostics; do not
   interleave error rows with pipeline run rows

Choose the approach that aligns with the Cognee data model and recovery
semantics.

---

## Acceptance Criteria

- [ ] Status query returns the correct completion state for a dataset with both
  abandoned and completed runs
- [ ] Recovery error diagnostics remain available (not discarded)
- [ ] Integration test reflects corrected behavior
- [ ] No regression in other recovery or status-query scenarios

---

## Impact on ProjectMeta

This defect does not prevent ProjectMeta's MCP integration from working.
However, it means that:

- Historical `HR-Docs` dataset shows `DATASET_PROCESSING_COMPLETED` now, but
  may have shown an error status when this masking was active
- Agents retrieving dataset status via MCP may see stale or incorrect statuses
  if abandoned runs are in the history

ProjectMeta's integration verification (TD-0066) proceeds independently; this
fix is a fork-owner responsibility and need not block ProjectMeta's work.

---

## Related Work

- **ProjectMeta TD-0066:** Integration verification and safe diagnostics
- **External fork source:** `gh-jcastano/cognee@12a91fb3c`
