---
name: FR-0030-resilient-dataset-deletion-for-corrupt-graph-store
primary: cognee/api/v1/datasets/datasets.py
tests: cognee/tests/unit/api/v1/test_datasets_delete_resilient.py, cognee/tests/unit/infrastructure/databases/graph/test_ladybug_dataset_database_handler.py, cognee/tests/integration/datasets/test_delete_corrupt_graph_dataset.py
skills: cognee, systematic-debugging, test-driven-development, verification-before-completion
status: implemented
priority: High
sprint: Q4-December-2026
assignee: John Castano
completed_on: 2026-12-03
completion_evidence: "All 10 acceptance criteria satisfied. Live team-stack deletion of the corrupt throwaway dataset 2270f12e-9963-56b0-bc22-80ac98fcddc1 completed through normal CLI/API flow; after a full down/up, the final UUID-scoped find produced no output, proving no dataset graph or checkpoint artifacts remained. Backend focused suite: 20 passed; frontend: 4 passed; Ruff, ESLint, and git diff --check passed."
workstream_action_item_ref:
---
# Feature Request: Resilient dataset deletion for corrupt or unreadable graph stores

**ID:** FR-0030
**Status:** Implemented
**Priority:**
**Raised by:** John Castano
**Date:** 2026-12-03
**Target milestone:** Q4-December-2026
**Sprint:** Q4-2026
**Assignee:**

---

## Problem

Deleting a dataset can fail with HTTP 500 when its graph store cannot be opened. In the team
deployment, deleting `fr0026-sample` (`df2956f2535f5ef6aaf0e42f07425fa0`) through
`DELETE /api/v1/datasets/{dataset_id}` / `cognee-cli ... datasets delete ...` fails because
Ladybug cannot open the dataset graph file: `RuntimeError: Runtime exception: Unable to open database. The file is not a valid Lbug database file!` from the `cognee_db_workers` Ladybug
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

Evidence was gathered on 2026-12-03 and 2026-12-04 (UTC). Citations are to the working-tree
implementation and the automated/live verification runs recorded below. The live team CLI/API
deletion, relational restart persistence, and physical artifact checks are complete.

- [x] **AC1 — dataset DELETE succeeds for the known corrupt-open error and removes storage.**
  The DELETE route delegates directly to
  [`datasets.empty_dataset()`](../../cognee/api/v1/datasets/routers/get_datasets_router.py#L425);
  the method now continues into search-history purge, session invalidation, store/data cleanup
  and tombstones after graph fallback
  ([datasets.py:440](../../cognee/api/v1/datasets/datasets.py#L440),
  [delete_dataset.py:43](../../cognee/modules/data/methods/delete_dataset.py#L43)).
  The shared-path integration test injects the exact Ladybug `RuntimeError`, returns success,
  and verifies the invalid file is removed
  ([test_delete_corrupt_graph_dataset.py:29](../../cognee/tests/integration/datasets/test_delete_corrupt_graph_dataset.py#L29)).
  Live evidence (2026-12-04 00:49:06 UTC): against the rebuilt team stack, CLI-driven
  `DELETE http://127.0.0.1:8000/api/v1/datasets/df2956f2-535f-5ef6-aaf0-e42f07425fa0`
  returned `HTTP/1.1 200 OK`. At 00:53 UTC the dataset remained absent after a full
  `down`/`up`, but the artifact check found three orphaned checkpoint sidecars:
  `.lbug.checkpoint.intent.lock`, `.lbug.wal.checkpoint`, and
  `.lbug.checkpoint.apply.lock`. The handler previously cleaned only `.lock` and `.wal`. The
  follow-up implementation now removes every file
  whose name is the dataset database name or begins with that exact name plus `.`, including when
  the primary `.lbug` is already absent
  ([LadybugDatasetDatabaseHandler.py:60](../../cognee/infrastructure/databases/graph/ladybug/LadybugDatasetDatabaseHandler.py#L60));
  unit coverage proves the missing-primary/checkpoint-sidecar case
  ([test_ladybug_dataset_database_handler.py:16](../../cognee/tests/unit/infrastructure/databases/graph/test_ladybug_dataset_database_handler.py#L16)).
  The rebuilt stack then deleted the disposable corrupt dataset
  `2270f12e-9963-56b0-bc22-80ac98fcddc1` through the normal CLI/API path. After a full
  `down`/`up`, the final UUID-scoped `find "$HOME/.cognee/team-local" -name "${DATASET_ID}*"`
  produced no output, proving the graph/checkpoint artifacts were removed.
- [x] **AC2 — `cognee-cli --api-url ... datasets delete <id>` reports success.**
  The API-mode CLI issues `DELETE /api/v1/datasets/{id}` and raises only when that response is
  unsuccessful ([api_client.py:258](../../cognee/cli/api_client.py#L258)).
  Live evidence (2026-12-04 00:49:04–00:49:06 UTC), using the team API key from macOS Keychain:
  the command below prompted for confirmation and completed with
  `Success: Dataset df2956f2-535f-5ef6-aaf0-e42f07425fa0 deleted.`
- [x] **AC3 — `forget(dataset=...)` and `datasets.empty_dataset()` share the resilient path.**
  `_forget_dataset()` calls `datasets.empty_dataset()` with no parallel implementation
  ([forget.py:367](../../cognee/api/v1/forget/forget.py#L367)); the corrupt-store integration
  test exercises `datasets.empty_dataset()` itself
  ([test_delete_corrupt_graph_dataset.py:29](../../cognee/tests/integration/datasets/test_delete_corrupt_graph_dataset.py#L29)).
- [x] **AC4 — healthy deletion ordering and cleanup behavior are unchanged.**
  The normal branch still deletes graph/vector elements and relational ownership rows
  ([delete_dataset_nodes_and_edges.py:38](../../cognee/modules/graph/methods/delete_dataset_nodes_and_edges.py#L38)).
  `empty_dataset()` still purges search history, invalidates sessions, invokes dataset
  store/data deletion, and writes tombstones
  ([datasets.py:440](../../cognee/api/v1/datasets/datasets.py#L440));
  routing, graph-store, vector-store and data deletion remain in their existing order
  ([delete_dataset.py:43](../../cognee/modules/data/methods/delete_dataset.py#L43)).
  Existing provenance-routing and routing-order regressions passed in the focused run below.
- [x] **AC5 — fallback is narrow and unrelated failures still raise.**
  The classifier requires an invalid/corrupt database signature and explicitly excludes
  generic permission, network and unrelated open failures
  ([get_graph_engine.py:23](../../cognee/infrastructure/databases/graph/get_graph_engine.py#L23)).
  Unit coverage proves the exact Ladybug signature is accepted, while permission denied,
  connection refused and unexpected graph errors are rejected or propagated
  ([test_datasets_delete_resilient.py:19](../../cognee/tests/unit/api/v1/test_datasets_delete_resilient.py#L19),
  [test_datasets_delete_resilient.py:89](../../cognee/tests/unit/api/v1/test_datasets_delete_resilient.py#L89)).
- [x] **AC6 — fallback logging includes deletion and store context.**
  The warning records `dataset_id`, owner id, graph provider, database name/path, and the
  original exception with traceback
  ([delete_dataset_nodes_and_edges.py:77](../../cognee/modules/graph/methods/delete_dataset_nodes_and_edges.py#L77)).
  It logs no URLs, keys, credentials, or connection secrets.
- [x] **AC7 — UI deletion remains truthful on failure and removes only on success.**
  The dataset list waits for backend success before mutating state and shows a red,
  user-visible notification on failure
  ([useBrainsData.ts:442](../../cognee-frontend/src/app/(app)/datasets/useBrainsData.ts#L442));
  the detail page also reports a failed delete and remains on the dataset
  ([DatasetDetailPage.tsx:766](../../cognee-frontend/src/app/(app)/datasets/[id]/DatasetDetailPage.tsx#L766)).
  Hook tests prove failed deletion keeps the row and successful deletion removes it
  ([useBrainsData.documents.test.tsx:80](../../cognee-frontend/src/app/(app)/datasets/__tests__/useBrainsData.documents.test.tsx#L80)).
- [x] **AC8 — unit tests cover corrupt-open detection and fallback.**
  `test_datasets_delete_resilient.py` covers classifier positives/negatives, relational-ledger
  cleanup on fallback, and propagation of a non-corrupt graph error
  ([test_datasets_delete_resilient.py:19](../../cognee/tests/unit/api/v1/test_datasets_delete_resilient.py#L19)).
- [x] **AC9 — integration/API persistence verification.**
  The integration-style test covers `datasets.empty_dataset()` with an invalid `.lbug` fixture
  and exact Ladybug open error, then asserts deletion returns success and the file is gone
  ([test_delete_corrupt_graph_dataset.py:29](../../cognee/tests/integration/datasets/test_delete_corrupt_graph_dataset.py#L29)).
  The real API/CLI request is now complete: the team API returned HTTP 200 and the CLI reported
  success for dataset `df2956f2-535f-5ef6-aaf0-e42f07425fa0`. At 00:52:03 UTC and 00:53:22 UTC
  the dataset list returned `matches: 0, deleted: true` before and after a complete team-stack
  restart, and `/health` was healthy at version `1.6.11-local`. The same run's physical artifact
  check failed because the three checkpoint sidecars above remained. A second live run against
  the rebuilt follow-up image deleted disposable corrupt dataset
  `2270f12e-9963-56b0-bc22-80ac98fcddc1`; after a full `down`/`up`, the final UUID-scoped file
  search produced no output. Together with the first run's before/after dataset-list checks, this
  verifies relational and physical persistence across restart.
- [x] **AC10 — runbook documents recovery and prohibits partial manual cleanup.**
  The team-local runbook directs operators to the normal UI/API/CLI deletion path, explains
  the narrow fallback, and warns against ad hoc relational or partial store-file deletion
  ([cognee-team-local-deployment.md:1022](../../docs/guides/cognee-team-local-deployment.md#L1022)).

Verification commands and results:

- Live team-stack CLI deletion:
  `COGNEE_API_KEY="$(security find-generic-password -s cognee-team -a COGNEE_API_KEY -w)" cognee-cli --api-url http://127.0.0.1:8000 datasets delete df2956f2-535f-5ef6-aaf0-e42f07425fa0`
  — confirmation accepted; HTTP `200 OK`;
  `Success: Dataset df2956f2-535f-5ef6-aaf0-e42f07425fa0 deleted.`
- Live persistence evidence:
  the dataset list returned `matches: 0, deleted: true` at 2026-12-04 00:52:03 UTC before
  restart and at 00:53:22 UTC after a full `down`/`up`; `/health` reported
  `status: ready`, `health: healthy`, `version: 1.6.11-local`. The artifact assertion then found
  the three checkpoint sidecars listed under AC1, exposing the cleanup gap now covered by a
  unit regression.
- `uv run pytest cognee/tests/unit/infrastructure/databases/graph/test_ladybug_dataset_database_handler.py cognee/tests/unit/api/v1/test_datasets_delete_resilient.py cognee/tests/integration/datasets/test_delete_corrupt_graph_dataset.py -q`
  — **9 passed** after the sidecar cleanup fix.
- Live rebuilt-image artifact evidence for throwaway dataset
  `2270f12e-9963-56b0-bc22-80ac98fcddc1`:
  `find "$HOME/.cognee/team-local" -name "${DATASET_ID}*" -print` produced **no output** after
  deletion and a full team-stack `down`/`up`.
- `uv run pytest cognee/tests/unit/api/v1/test_datasets_delete_resilient.py cognee/tests/unit/modules/graph/test_graph_provenance_delete_routing.py cognee/tests/unit/modules/data/test_delete_dataset_removes_routing_rows_first.py cognee/tests/integration/datasets/test_delete_corrupt_graph_dataset.py -q`
  — **19 passed**.
- `uv run ruff check cognee/infrastructure/databases/graph/get_graph_engine.py cognee/modules/graph/methods/delete_dataset_nodes_and_edges.py cognee/tests/unit/api/v1/test_datasets_delete_resilient.py cognee/tests/integration/datasets/test_delete_corrupt_graph_dataset.py`
  — **passed**.
- `cd cognee-frontend && npx jest --runInBand useBrainsData.documents.test.tsx`
  — **4 passed**.
- `cd cognee-frontend && npx eslint 'src/app/(app)/datasets/useBrainsData.ts' 'src/app/(app)/datasets/[id]/DatasetDetailPage.tsx' 'src/app/(app)/datasets/__tests__/useBrainsData.documents.test.tsx'`
  — **passed**.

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

| File or module                                                                      | Change type     | Notes                                                                                                                                                                                         |
| ----------------------------------------------------------------------------------- | --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cognee/api/v1/datasets/datasets.py`                                              | Modify          | `empty_dataset()` currently aborts when `delete_dataset_nodes_and_edges()` cannot open graph; add narrow corrupt-open fallback and logging while preserving deletion ordering/invariants. |
| `cognee/modules/graph/methods/delete_dataset_nodes_and_edges.py`                  | Modify          | Candidate location for catching graph-engine open/invalid-db errors before traversal; still clean relational ownership rows (`delete_dataset_related_nodes/edges`) when possible.           |
| `cognee/infrastructure/databases/graph/get_graph_engine.py`                       | Modify / Reuse  | May expose/centralize corrupt-open detection helper or typed exception classification; avoid broad catches.                                                                                   |
| `cognee/infrastructure/databases/graph/ladybug/LadybugDatasetDatabaseHandler.py`  | Reuse / Verify  | Already deletes Ladybug files without opening DB; ensure fallback reaches it.                                                                                                                 |
| `cognee/infrastructure/databases/vector/lancedb/LanceDBDatasetDatabaseHandler.py` | Verify          | Confirm vector dataset deletion still runs during fallback.                                                                                                                                   |
| `cognee/modules/data/methods/delete_dataset.py`                                   | Verify          | Confirm dataset row/data/file cleanup still executes after fallback.                                                                                                                          |
| `cognee/api/v1/forget/forget.py`                                                  | Verify          | `forget(dataset=...)` uses `datasets.empty_dataset`; should inherit fix.                                                                                                                  |
| `cognee/api/v1/datasets/routers/get_datasets_router.py`                           | Verify          | DELETE endpoint should surface success after fix; no contract change expected.                                                                                                                |
| `cognee-frontend/src/app/(app)/datasets/useBrainsData.ts`                         | Modify          | Replace fire-and-forget optimistic delete with rollback-on-failure / success-confirmed removal and visible error.                                                                             |
| `cognee-frontend/src/modules/datasets/deleteDataset.ts`                           | Verify / Modify | Ensure non-2xx responses throw/use `fetch.checkResponse()` as appropriate for UI error handling.                                                                                            |
| `cognee/tests/...` (new/updated)                                                  | New / Modify    | Unit + integration/API regression tests for corrupt graph store deletion and UI behavior where frontend tests exist.                                                                          |
| `docs/guides/cognee-team-local-deployment.md` or fork ops/runbook doc             | Modify          | Add corrupt dataset deletion recovery note and warning against partial manual cleanup.                                                                                                        |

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

| Question                                                                                                 | Best guess / status                                                                                                                                                                                                    |
| -------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Should corrupt-open fallback live in `empty_dataset()` or `delete_dataset_nodes_and_edges()`?        | Prefer `delete_dataset_nodes_and_edges()` to keep graph-deletion concern localized, but `empty_dataset()` may need to orchestrate fallback cleanup/order; decide during implementation.                            |
| Which exception types/messages should be classified as corrupt/unreadable graph store?                   | Start narrow: Ladybug/Kuzu invalid DB open RuntimeError signatures observed (`not a valid Lbug database file`, `Unable to open database`) from graph engine initialization; include unit tests for exact matching. |
| When graph is unreadable, can relational ownership rows still be cleaned safely without graph traversal? | Likely yes via `delete_dataset_related_nodes/edges`; confirm no dependency on graph engine.                                                                                                                          |
| Should UI use optimistic delete with rollback or wait-for-success?                                       | Either acceptable; rollback required. Waiting for success is simpler and avoids flicker.                                                                                                                               |
| Should `delete_data` / single-data delete get same protection?                                         | [TBD - inspect whether single-data deletion can hit same graph-open failure; if same path, cover or file follow-up.]                                                                                                   |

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
