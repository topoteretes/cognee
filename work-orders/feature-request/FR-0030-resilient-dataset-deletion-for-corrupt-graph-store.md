---
name: FR-0030-resilient-dataset-deletion-for-corrupt-graph-store
primary: cognee/api/v1/datasets/datasets.py
tests: cognee/tests/unit/api/v1/test_datasets_delete_resilient.py, cognee/tests/integration/datasets/test_delete_corrupt_graph_dataset.py
skills: cognee, systematic-debugging, test-driven-development, verification-before-completion
status: draft
priority:
sprint:
assignee:
completed_on:
completion_evidence:
workstream_action_item_ref:
---

# Feature Request: Resilient dataset deletion for corrupt or unreadable graph stores

**ID:** FR-0030
**Status:** Draft
**Priority:** 
**Raised by:** John Castano
**Date:** 2026-12-03
**Target milestone:** 
**Sprint:** 
**Assignee:** 

---

## Problem

Deleting a dataset can fail with HTTP 500 when its graph store cannot be opened. In the team
deployment, deleting `fr0026-sample` (`df2956f2535f5ef6aaf0e42f07425fa0`) through
`DELETE /api/v1/datasets/{dataset_id}` / `cognee-cli ... datasets delete ...` fails because
Ladybug cannot open the dataset graph file: `RuntimeError: Runtime exception: Unable to open
database. The file is not a valid Lbug database file!` from the `cognee_db_workers` Ladybug
subprocess.

The failure leaves the dataset undeletable through normal APIs. The dataset row still exists,
`dataset_database.migration_last_error` already records the same open failure, and the `.lbug` /
`.lance.db` files remain on disk. This is a known leftover from FR-0029 sync/migration context:
`work-orders/feature-request/archive/FR-0029-merge-upstream-releases-into-the-fork.md` notes
`fr0026-sample` had an invalid/unmigrated graph file.

The Cognee UI also masks the failure: `useBrainsData.handleDelete` optimistically removes the
dataset from local state before the DELETE request resolves and only logs errors on rejection.
After refresh, restart, or Docker rebuild, the dataset reappears because backend deletion never
committed. Docker rebuilds do not remove data because the team compose deployment bind-mounts
persistent storage (`~/.cognee/team-local/system`, `data`, `home`, `cache`).

The measurable cost is operational: users cannot remove broken/orphan datasets, UI state lies about
deletion, and recovery requires manual DB/file surgery with risk of inconsistent relational,
vector, graph, routing, search-history, and tombstone state.

---

## Proposed Solution

Make dataset deletion resilient to corrupt/unreadable graph stores, while preserving normal
deletion behavior for healthy datasets.

1. **Detect graph-open corruption/unreadable-store during dataset deletion.** In the dataset
   deletion path, treat Ladybug/Kuzu invalid-database open failures as a recoverable deletion
   condition for the purpose of removing the dataset record and physical stores. The error should
   be logged with dataset id, owner/user id, graph db name/path/provider, and original exception.
2. **Fall back to store/file cleanup when graph traversal is impossible.** If the graph engine
   cannot be opened because the DB file is invalid/corrupt, skip graph node/edge traversal and
   vector/graph content deletion that requires opening that DB. Still perform cleanup that does
   not require opening the corrupt graph: relational dataset-ownership/ledger cleanup where safe,
   dataset search-history purge, session invalidation best-effort as today, dataset database
   handler deletion (`LadybugDatasetDatabaseHandler.delete_dataset` already evicts cached engines
   and removes `.lbug/.lock/.wal` without opening), vector dataset handler deletion, data row/file
   cleanup, dataset row deletion, and dataset tombstone/audit cleanup as currently ordered.
3. **Keep failure mode explicit and narrow.** Only the known unreadable/corrupt graph-open class
   should trigger fallback. Other errors (permission denied on filesystem, relational failures,
   unexpected graph errors) must still fail loudly so deletion can be retried without hiding data
   integrity problems.
4. **Fix UI optimistic delete rollback.** The Datasets UI should not permanently hide a dataset
   when backend deletion fails. Restore the dataset on failure, or only remove it after success;
   show an actionable error. Keep optimistic UX acceptable if rollback is correct and visible.
5. **Document operational recovery.** Add a short runbook note for corrupt-dataset deletion and
   the FR-0029 `fr0026-sample` leftover case; do not recommend ad hoc SQL/file deletion except as a
   last-resort documented procedure.

The implementation should prefer extending existing deletion methods over adding a parallel delete
path.

---

## User Stories

- As a **fork operator**, I want **dataset deletion to succeed even when a Ladybug graph file is
  corrupt or invalid**, so that **I can remove broken leftovers without manual database surgery**.
- As a **UI user**, I want **a failed dataset delete to restore the dataset and show an error**, so
  that **the UI does not lie about persistence across refresh/rebuild**.
- As a **maintainer**, I want **corrupt-store deletion fallback to be narrow and logged**, so that
  **real deletion/integrity failures are not silently masked**.

---

## Acceptance Criteria

- [ ] `DELETE /api/v1/datasets/{dataset_id}` succeeds for a dataset whose Ladybug graph file is
      unreadable with `RuntimeError`/Ladybug "Unable to open database. The file is not a valid
      Lbug database file!" (or equivalent corrupt-open error), removing the dataset row and dataset
      storage artifacts; it does not return 500 for this case.
- [ ] `cognee-cli --api-url ... datasets delete <id>` reports success for the same corrupt-store
      case, because the API no longer fails.
- [ ] `cognee.forget(dataset=...)` / `datasets.empty_dataset()` handles the same corrupt-store case
      through the shared deletion path; no parallel fix is required.
- [ ] Healthy dataset deletion behavior is unchanged: graph/vector/node/edge cleanup, search
      history purge, session invalidation, data/file cleanup, dataset row deletion, and tombstones
      still run as before.
- [ ] The fallback is narrow: unrelated graph/vector/relational errors still raise; tests prove a
      non-corrupt open failure is not swallowed.
- [ ] Corrupt-store fallback logs a warning/error with dataset id, owner/user, graph provider/db
      name/path (as available), and the original exception; no secrets/credentials are logged.
- [ ] Cognee UI dataset deletion restores/remains visible when the backend delete fails and shows a
      user-visible error; successful delete still removes it.
- [ ] Unit tests cover corrupt-open detection and fallback behavior in dataset deletion.
- [ ] Integration/API test covers deleting a dataset with an invalid Ladybug DB file through the
      datasets API/SDK path and verifies dataset removal/persistence after restart/reload context as
      applicable.
- [ ] Docs/runbook note covers corrupt graph-store dataset deletion and explicitly warns against
      ad hoc partial SQL/file cleanup.

---

## Scope

### In scope

- Dataset deletion/empty-dataset/forget-dataset path resilience for corrupt/unreadable Ladybug graph
  stores.
- Narrow error classification for invalid/corrupt graph DB open failures.
- UI delete rollback/error handling for failed dataset deletion.
- Tests for corrupt-store deletion and UI/API failure behavior.
- Documentation/runbook note for the recovery path.

### Out of scope

- General graph database corruption repair/migration tooling.
- Automatic recovery of graph contents from corrupt `.lbug` files.
- LanceDB corruption repair beyond what existing handlers already do.
- Manual cleanup of historical leftovers beyond documenting the safe path; actual data cleanup is an
  operational action.
- Changing team compose mount layout or Docker rebuild behavior.

---

## Affected Components

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `cognee/api/v1/datasets/datasets.py` | Modify | `empty_dataset()` currently aborts when `delete_dataset_nodes_and_edges()` cannot open graph; add narrow corrupt-open fallback and logging while preserving deletion ordering/invariants. |
| `cognee/modules/graph/methods/delete_dataset_nodes_and_edges.py` | Modify | Candidate location for catching graph-engine open/invalid-db errors before traversal; still clean relational ownership rows (`delete_dataset_related_nodes/edges`) when possible. |
| `cognee/infrastructure/databases/graph/get_graph_engine.py` | Modify / Reuse | May expose/centralize corrupt-open detection helper or typed exception classification; avoid broad catches. |
| `cognee/infrastructure/databases/graph/ladybug/LadybugDatasetDatabaseHandler.py` | Reuse / Verify | Already deletes Ladybug files without opening DB; ensure fallback reaches it. |
| `cognee/infrastructure/databases/vector/lancedb/LanceDBDatasetDatabaseHandler.py` | Verify | Confirm vector dataset deletion still runs during fallback. |
| `cognee/modules/data/methods/delete_dataset.py` | Verify | Confirm dataset row/data/file cleanup still executes after fallback. |
| `cognee/api/v1/forget/forget.py` | Verify | `forget(dataset=...)` uses `datasets.empty_dataset`; should inherit fix. |
| `cognee/api/v1/datasets/routers/get_datasets_router.py` | Verify | DELETE endpoint should surface success after fix; no contract change expected. |
| `cognee-frontend/src/app/(app)/datasets/useBrainsData.ts` | Modify | Replace fire-and-forget optimistic delete with rollback-on-failure / success-confirmed removal and visible error. |
| `cognee-frontend/src/modules/datasets/deleteDataset.ts` | Verify / Modify | Ensure non-2xx responses throw/use `fetch.checkResponse()` as appropriate for UI error handling. |
| `cognee/tests/...` (new/updated) | New / Modify | Unit + integration/API regression tests for corrupt graph store deletion and UI behavior where frontend tests exist. |
| `docs/guides/cognee-team-local-deployment.md` or fork ops/runbook doc | Modify | Add corrupt dataset deletion recovery note and warning against partial manual cleanup. |

---

## Architecture Notes

- **Data flow change:** dataset delete currently requires graph engine initialization before
  graph/vector content cleanup. Fallback introduces a conditional branch: if graph open fails with a
  classified corrupt/unreadable DB error, skip graph traversal/content deletion that requires the
  open DB, but continue dataset teardown through handlers and relational cleanup.
- **No new dependency.** Use existing exception/logging patterns.
- **No public API signature change.** HTTP/SDK/CLI contract remains same; previously 500 corrupt-store
  case becomes successful deletion (or a more specific controlled error only if implementation finds
  safety constraints; success is preferred).
- **Ordering/invariants:** preserve current ordering where possible: authorize, dataset lock, search
  history purge before destructive data deletion, session invalidation non-fatal, tombstones after
  rows removed. If graph cannot be opened, `DeletedGraphElements` may be empty/unavailable; document
  that session invalidation by deleted node/edge IDs is best-effort/limited in this recovery case.
- **Error classification:** match specific Ladybug/Kuzu invalid DB open signatures, e.g. RuntimeError
  containing "Unable to open database" / "not a valid Lbug database file" from graph engine
  initialization path; keep allowlist narrow. Consider a helper to avoid duplicating string checks.
- **ADR:** not expected unless fallback policy becomes broader than corrupt-store recovery.

---

## Security Considerations

- **No new user input surface.** Uses existing dataset id authorization path.
- **Authorization unchanged.** `get_authorized_dataset(..., "delete")` / existing permission checks
  must run before fallback cleanup.
- **Avoid sensitive logging.** Log dataset ids, owner ids, db names/providers/paths already managed by
  system; do not log credentials, API keys, or file contents.
- **Fail closed for unknown errors.** Only classified corrupt-open errors take fallback; unknown
  failures still raise to avoid masking integrity/security issues.
- **Filesystem access:** fallback relies on existing dataset database handlers deleting known dataset
  files; no arbitrary path deletion from user input.
- **Audit/tombstones:** keep tombstone and history purge behavior so deleted dataset data is not
  discoverable through stale history/provenance records.

---

## Testing Requirements

### Unit tests

- `test_empty_dataset_corrupt_ladybug_db_falls_back_and_deletes_dataset`: mock/arrange graph engine
  open raising invalid-Lbug RuntimeError; assert dataset delete completes, handlers invoked, dataset
  row removed, warning logged.
- `test_empty_dataset_unknown_graph_open_error_raises`: non-matching RuntimeError propagates; no
  fallback cleanup beyond expected failure semantics.
- `test_delete_dataset_nodes_and_edges_corrupt_open_cleans_relational_ownership_rows` [TBD if
  fallback implemented there]: ensures ownership rows are cleaned even when graph unreadable.
- `test_ui_delete_dataset_restores_on_failure`: frontend test for `useBrainsData.handleDelete` or
  dataset page handler rollback/error state.

### Integration tests

- API/SDK integration: create or fixture a dataset with an invalid `.lbug` file (or simulate via
  adapter open failure in controlled environment), call `datasets.empty_dataset` / DELETE endpoint,
  assert success and dataset absent from list/status.
- Verify `forget(dataset=...)` removes same corrupt dataset.
- Regression: healthy dataset delete still removes graph/vector/data rows and is not affected.

### Manual verification steps

1. Back up `~/.cognee/team-local/{system,data}`.
2. Reproduce corrupt leftover case on a disposable dataset by corrupting its `.lbug` file or using
   the known `fr0026-sample` leftover in a dev stack.
3. Call `DELETE /api/v1/datasets/{dataset_id}` or `cognee-cli ... datasets delete <id>`; expect
   success, not 500.
4. Refresh dataset list/UI and restart/rebuild stack; confirm dataset does not reappear.
5. Confirm dataset DB files (`.lbug`, `.lance.db`, companions) are removed and dataset row absent.
6. In UI, force a delete failure (mock/network) and confirm dataset reappears with visible error.

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| Should corrupt-open fallback live in `empty_dataset()` or `delete_dataset_nodes_and_edges()`? | Prefer `delete_dataset_nodes_and_edges()` to keep graph-deletion concern localized, but `empty_dataset()` may need to orchestrate fallback cleanup/order; decide during implementation. |
| Which exception types/messages should be classified as corrupt/unreadable graph store? | Start narrow: Ladybug/Kuzu invalid DB open RuntimeError signatures observed (`not a valid Lbug database file`, `Unable to open database`) from graph engine initialization; include unit tests for exact matching. |
| When graph is unreadable, can relational ownership rows still be cleaned safely without graph traversal? | Likely yes via `delete_dataset_related_nodes/edges`; confirm no dependency on graph engine. |
| Should UI use optimistic delete with rollback or wait-for-success? | Either acceptable; rollback required. Waiting for success is simpler and avoids flicker. |
| Should `delete_data` / single-data delete get same protection? | [TBD - inspect whether single-data deletion can hit same graph-open failure; if same path, cover or file follow-up.] |

---

## Context Handover — Memory Check

Not applicable: `workstream_action_item_ref` is empty and this FR is not part of a named MVP
workstream.

---

## References

- `work-orders/feature-request/archive/FR-0029-merge-upstream-releases-into-the-fork.md` — records
  `fr0026-sample` as corrupt/unopenable leftover and deployment/sync context.
- `cognee/api/v1/datasets/routers/get_datasets_router.py:461` — DELETE dataset endpoint calls
  `datasets.empty_dataset`.
- `cognee/api/v1/datasets/datasets.py:419` — `empty_dataset()` deletion order and current graph
  cleanup call.
- `cognee/modules/graph/methods/delete_dataset_nodes_and_edges.py:24` — graph engine initialization
  before deletion; relational ownership cleanup at end.
- `cognee/modules/data/methods/delete_dataset.py:14` — dataset storage handler deletion and dataset
  row removal.
- `cognee/infrastructure/databases/graph/ladybug/LadybugDatasetDatabaseHandler.py:58` — deletes
  Ladybug files without opening DB.
- `cognee-frontend/src/app/(app)/datasets/useBrainsData.ts:445` — optimistic delete masks backend
  failures.
- `distributed/deploy/team/docker-compose.yml` — persistent bind mounts explain why rebuilds do not
  remove datasets.
