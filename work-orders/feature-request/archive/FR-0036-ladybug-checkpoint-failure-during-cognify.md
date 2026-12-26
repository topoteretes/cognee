---
name: FR-0036-ladybug-checkpoint-failure-during-cognify
primary: distributed/deploy/team/cognee_team.py
tests: cognee/tests/unit/deploy/test_cognee_team_checks.py, cognee/tests/unit/deploy/test_team_deployment.py, cognee/tests/integration/datasets/test_delete_corrupt_graph_dataset.py, cognee/tests/integration/infrastructure/graph/test_ladybug_multibatch_checkpoint.py
skills: systematic-debugging
status: Implemented
priority: High
sprint: Q4-2026
assignee: John Castano
completed_on: 2026-12-25
completion_evidence: "All 10 acceptance criteria met. 2026-12-25, team stack on Docker volumes, image sha256:2fb547ccc84b: the full source run completed 239 of 239 documents in both pipelines in 34 min 27 s, pending 0, with no checkpoint, panic, SIGBUS or short-read line and no out-of-memory kill."
workstream_action_item_ref:
---

# Feature Request: Fix the Ladybug checkpoint failure that stops cognify and corrupts the dataset graph

**ID:** FR-0036
**Status:** Implemented
**Priority:** High
**Raised by:** John Castano
**Date:** 2026-12-23
**Target milestone:**
**Sprint:** Q4-December-2026
**Assignee:** John Castano

---

## Problem

On the rebuilt team-local stack, building the graph for multi-chunk documents fails with
`Checkpoint failed after its commit record may have reached storage ... IO exception: Cannot read
from file: <dataset-id>.lbug.shadow ... numBytesRead: 0 numBytesToRead: 4096`. Ladybug then refuses
all writes until restart. All four cognify runs that processed multi-chunk documents on 2026-12-23
failed. A restart did not recover the dataset: the next run on the same store read corrupt data, and
`DELETE /api/v1/datasets/{id}` then returned 500, so the operator had to remove graph and vector
files by hand. A new dataset with a new store failed the same way. The cost of not fixing this: the
team stack cannot build a graph from its prose repositories, FR-0035 manual verification cannot
finish, and each attempt leaves an unusable store behind.

### Root cause

The databases were in a macOS folder that Docker Desktop shares with the container over virtiofs.
A read there can report the end of the file while the file still holds the requested bytes. Ladybug
then cannot finish its checkpoint and stops accepting writes. The fix keeps the databases on Docker
volumes and names every stack ([ADR-0005](../../docs/adr/0005-adr-team-databases-on-docker-volumes.md)).

| Finding | Evidence |
| --- | --- |
| The location decides the result | Same image and document: 4 of 5 fresh datasets failed on the host folder, 0 of 7 on a Docker volume |
| The bytes existed | In the failure examined, the read of 4,096 bytes at position 122,880 returned 0; the shadow file holds 135,432 bytes when read from macOS |
| The stores were not damaged by Ladybug | The 5 stores kept from failed runs opened and read without errors on macOS, from copies. The first store, of the 235-document run, was not kept |
| Buffer pool and maximum size are not the cause | Both values failed on the host folder and passed on the volume |
| The adapter's write pattern alone does not trigger it | About 3,294 checkpoints of a Ladybug-only write test on virtiofs, 0 failures |

**Not known:** what else in the full pipeline is needed to trigger the short read, and whether the
`SIGBUS` has the same cause. A memory-mapped read past what the file system reports would fit it.

### Evidence (team-local stack, 2026-12-23)

Runtime: `cognee-team:dev`, ladybug 0.22.3, Ladybug subprocess mode, `processing_mode=sequential`,
16 chunks per batch, `KUZU_BUFFER_POOL_SIZE=4294967296`, `KUZU_MAX_DB_SIZE=137438953472`, datastore
on a macOS bind mount through Docker Desktop. Timestamps in logs are UTC.

| Case | Result |
| --- | --- |
| 235 prose documents (`git-repository-prose`), run `7c3660cb` | `indexing_pipeline` failed with the checkpoint error. 52 items were indexed first; cognify completed 0/235 |
| Same store after `docker restart`, run `633c2c19` | Failed: `idx: 0 of the DiskArray ... The database file may be corrupted`, plus `ValueError: Unsupported source ref key format` |
| Dataset delete on that store | HTTP 500 (`Unsupported source ref key format` in `get_edge_delete_data`) |
| Dataset recreated with a new store, run `dffdea6c` | `indexing_pipeline` failed with the checkpoint error after about 20 s |
| One Markdown document, 104 KB ([team runbook](../../docs/guides-this-custom-fork/cognee-team-local-deployment.md)), run `7141990e` | `indexing_pipeline` passed; the first extraction batch was stored; the second `add_data_points` failed in `graph_nodes`; rollback then failed because the WAL was in panic state |
| One-chunk text `Version 1.2 shipped`, full cognify | Passed |
| Upload for the next diagnostic dataset, right after run `7141990e` | The API worker was killed with `SIGBUS`; unexplained |

Container state: `OOMKilled=false`, about 1.2 GiB in use of 7.7 GiB when sampled after the failures.

### Synthetic storage-location experiments (team image, 2026-12-24)

The following are operator-reported observations from the synthetic 106,714-byte fixture described
in the acceptance evidence. The temporary named volume covered the owner's **graph and vector**
stores, not just Ladybug; the original bind-mounted owner directory was hidden while mounted.
Relational metadata remained shared.

| Storage | Buffer pool / max DB | Result |
| --- | --- | --- |
| Bind mount | 4 GiB / 128 GiB | 1 fresh dataset failed with shadow short read and WAL panic |
| Bind mount | 1 GiB / 128 GiB | 1 fresh dataset passed, 1 failed |
| Bind mount | 1 GiB / 16 GiB | 2 fresh datasets failed, including a control after switching back |
| Named volume | 1 GiB / 16 GiB | 3 fresh datasets completed both pipelines |
| Named volume | 4 GiB / 16 GiB | 1 fresh dataset completed both pipelines |
| Named volume | 4 GiB / 128 GiB | 3 fresh datasets completed both pipelines; no matching failure signatures in the checked interval |

The temporary volume moved graph and vector storage together. It was an experiment, not the fix.

For named-volume dataset `529270b6-060a-55cd-9efa-060d07c84126`, the operator observed 532 nodes
and 801 edges both before and after a container restart, and one result from a dataset-scoped
`CHUNKS` search after restart. A subsequent **healthy-store** dataset delete returned HTTP 200;
the dataset was no longer visible, its graph and vector files were absent, its relational dataset
row count was zero, and a control dataset row remained. This does not verify corrupt-store deletion.

Synthetic probes against the real `LadybugAdapter` inside the container all **passed**. They used a
1 GiB buffer pool and 16 GiB max size, not the production values, and wrote no vectors:

| Probe | Mode and location |
| --- | --- |
| 20 node batches, one source ref per batch | in-process; container `/tmp` and bind mount |
| 20 node batches, one source ref per batch | subprocess; container `/tmp` and bind mount |
| 20 node and edge batches, one source ref per batch | subprocess; bind mount |
| 5 node and edge batches, 16 chunk-scoped refs per batch | subprocess; bind mount |

### Code observations (none is the cause)

1. Commit `5cf72cf7d` (FR-0031) stopped writing provenance in the same statement as the row.
   `add_nodes` now writes rows, runs `CHECKPOINT`, then calls `attach_node_source_refs` once per
   distinct source ref, and each call checkpoints again
   ([adapter.py](../../cognee/infrastructure/databases/graph/ladybug/adapter.py#L1399-L1415)).
   `add_edges` does the same. With chunk-scoped refs, one 16-chunk batch makes many checkpoints.
2. The corrected comments in
   [add_data_points.py](../../cognee/tasks/storage/add_data_points.py#L252) distinguish Ladybug's
   write-then-attach behavior from backends that write provenance atomically.
3. On open, both the adapter and
   [kuzu_worker.py](../../cognee_db_workers/kuzu_worker.py) delete the `.wal` file when the open
   error mentions `wal`. It is unknown whether this ran after the failed checkpoint.
4. [is_corrupt_graph_store_open_error](../../cognee/infrastructure/databases/graph/get_graph_engine.py#L24)
   recognises specific invalid-file and DiskArray corruption signatures. The delete path restricts
   the fallback to embedded graph operations; end-to-end verification is still outstanding.

### What changed since this last worked

`git-repository-prose` completed 5,756/5,756 on this host on 2026-12-09 (FR-0031). Since commit
`5cf72cf7d`, the upstream v1.6.13 sync (`6b4c8a3fa`) and later work changed the Ladybug adapter and
`add_data_points.py` substantially. The ladybug version did not change.

---

## Proposed Solution

The work had three ordered phases.

**A. Reproduce and isolate.** Done: see [Root cause](#root-cause).

**B. Fix the cause.** The deployment changes, not the adapter:

- `system` and `data` are Docker volumes. `check` fails when a database folder is not on a volume.
- `--env-name` names the Compose project, containers, volumes, keyring service and state folder, so
  clones and git worktrees do not replace each other's stack. A worktree may not start `team`.
- `up` stops when it finds the old host databases. `reset --yes` deletes one stack.

**C. Make a damaged dataset deletable.** A dataset whose graph store is proven corrupt while being
read is removable through the normal delete API, using the existing FR-0030 cleanup. Permission,
lock and generic I/O errors still propagate.

---

## User Stories

- As a **team-local operator**, I want **cognify to finish on multi-chunk prose documents** so that
  **the repository documentation is searchable through the graph**.
- As a **team-local operator**, I want **a damaged dataset to delete through the normal API** so that
  **I never remove database files by hand**.
- As a **maintainer**, I want **a repeatable test for this failure** so that **an upstream sync cannot
  reintroduce it unnoticed**.

---

## Acceptance Criteria

Re-checked on 2026-12-25 against `main` at `e22bd82ac`. Earlier live evidence keeps its date.
The last open criterion, the full source run, was met the same day on `a624fc7f3`.

- [x] A reproducer fails on the unfixed deployment with the `.lbug.shadow` checkpoint error, using only
      synthetic content.
      **Evidence:** 2026-12-24, image `cognee-team:fr0036-baseline`
      (`sha256:14d8987ee5a561abadc7ce7f89d0ab99652af416cc2299b871f5fb1d869a47f0`), a synthetic Markdown
      file of 106,714 bytes, sequential processing, 16 chunks per batch: 4 of 5 fresh datasets failed on
      the host folder. The reproducer is the full pipeline on Docker Desktop for macOS. It cannot run in
      CI, and
      [`test_ladybug_multibatch_checkpoint.py`](../../cognee/tests/integration/infrastructure/graph/test_ladybug_multibatch_checkpoint.py)
      is a regression test of the write pattern that also passes without the fix.
- [x] This FR records the root cause and the result for each variable.
      **Evidence:** [Root cause](#root-cause) and the experiment table above. The code revision was not
      varied: the same image passes and fails depending on the location.
- [x] The reproducer passes on the fixed deployment in three runs, each on a new dataset.
      **Evidence:** 2026-12-24, image built from this branch, stack `fr0036` started from a git worktree, macOS,
      sequential processing, 16 chunks per batch, 4 GiB buffer pool. Three new datasets, each with a
      different synthetic Markdown file of about 105 KB, were ingested at the same time. All three
      reached `DATASET_PROCESSING_COMPLETED` in both pipelines. The container log had no
      `Checkpoint failed`, `panic state`, `SIGBUS` or `numBytesRead: 0` line.
      The fix is the volumes in [`docker-compose.yml`](../../distributed/deploy/team/docker-compose.yml#L98-L99)
      (lines 98-99 and 143).
- [x] The one-document case (the team runbook, 16 chunks per batch, sequential) completes both
      `indexing_pipeline` and `cognify_pipeline`.
      **Evidence:** 2026-12-24, the third of those datasets also held a copy of the runbook (109,081 bytes);
      both pipelines reported 2 of 2 documents completed.
- [x] Every document of the source `/sources/3/OPENSRC/cognee` completes (`pending=0`), with no
      `Checkpoint failed`, `panic state` or `SIGBUS` line in the container log. (Amended: the criterion
      asked for 235 documents, the count on 2026-12-23. The source has grown to 239.)
      **Evidence:** 2026-12-25, `team` stack, image `sha256:2fb547ccc84b` (code of `a624fc7f3`), macOS,
      sequential processing, 16 chunks per batch, 4 GiB buffer pool, `documents_only=true`, `.claude/`
      excluded. Run `3a50fdc1-5dd7-4d65-aca8-063b9be74a06` ended `done` after 34 min 27 s
      (22:37:33 to 23:12:01 UTC). `indexing_pipeline` and `cognify_pipeline` both reported 239 of 239,
      `pending=0`. The log had no such line and no `numBytesRead: 0`; `OOMKilled=false`, no container
      restart. The graph has 14,985 nodes and 44,000 edges. The two secret-scan findings that blocked an
      earlier preview were reviewed by the owner first.
- [x] After a container restart, a completed dataset is still readable and can be deleted with HTTP 200.
      **Evidence:** 2026-12-24, node and edge counts were the same before and after `docker restart`
      (154/1,158, 146/1,146 and 640/2,498), and a `CHUNKS` search on each dataset returned results.
      Deleting the first dataset returned 200 and left no files.
- [x] A dataset delete that hits a read-time corruption error returns 200 and leaves no dataset row and no
      graph or vector files for that dataset. A permission or lock error propagates, and the dataset, its
      graph and its vectors stay. (Amended: the delete route clears the dataset's search history before it
      opens the graph, so a refused delete does remove that history.)
      **Evidence:** [`get_graph_engine.py`](../../cognee/infrastructure/databases/graph/get_graph_engine.py#L24),
      [`unified_store_engine.py`](../../cognee/infrastructure/databases/unified/unified_store_engine.py#L244),
      [`delete_dataset_nodes_and_edges.py`](../../cognee/modules/graph/methods/delete_dataset_nodes_and_edges.py#L69-L80).
      2026-12-24, on the same stack, one graph file had its middle third overwritten with zeros (`Cannot read PIP page
      ... The database file may be corrupted`) and another its first 4,096 bytes (`not a valid Lbug
      database file`). Both deletes returned 200 through the API, used the fallback, and left no dataset
      and no graph or vector files.
      [`test_delete_corrupt_graph_dataset.py`](../../cognee/tests/integration/datasets/test_delete_corrupt_graph_dataset.py#L130-L140)
      damages real Ladybug files, and
      [`test_datasets_delete_resilient.py`](../../cognee/tests/unit/api/v1/test_datasets_delete_resilient.py)
      covers permission, lock, vector, relational and shared-store errors (both pass, 2026-12-25). A truncated
      file is not treated as corrupt, because Ladybug reports it like a temporary read error.
- [x] Two stacks on one computer do not share containers, volumes, keys or settings, and a git worktree
      cannot start the default stack.
      **Evidence:** [`cognee_team.py`](../../distributed/deploy/team/cognee_team.py#L86) (`Stack`, line 86;
      `assert_worktree_uses_its_own_stack`, line 117; `assert_no_host_databases`, line 125);
      [`test_cognee_team_checks.py`](../../cognee/tests/unit/deploy/test_cognee_team_checks.py#L654)
      (lines 654, 715, 729, 768, 781). 2026-12-24, the `fr0036` stack ran next to the existing `cognee-team`
      stack, whose containers, volumes and state folder were unchanged after `reset`; `up` without
      `--env-name` was refused in the worktree. 2026-12-25, two further stacks started from a worktree ran
      beside `cognee-team`, which stayed healthy after each was reset.
- [x] The atomicity comments in `add_data_points.py` match what the Ladybug adapter does.
      **Evidence:** [`add_data_points.py`](../../cognee/tasks/storage/add_data_points.py#L252) (lines 210 and
      252) says rows are written first and refs attached after;
      [`adapter.py`](../../cognee/infrastructure/databases/graph/ladybug/adapter.py#L1409-L1423) does that
      for nodes (lines 1409-1423) and edges (lines 2551-2563).
- [x] Existing Ladybug provenance, delete, rollback and storage tests pass.
      **Evidence:** 2026-12-25, on macOS: graph integration and corrupt-delete tests 126 passed, 85 skipped,
      6 xpassed; database unit tests 1,097 passed, 158 skipped, 3 expected failures; graph, data and storage
      unit tests 393 passed, 4 skipped; deployment and resilient-delete tests 263 passed. The two test files
      that need `neo4j` were left out, because the package is not installed on this computer.

---

## Scope

### In scope

- Reproducer and root-cause isolation for the checkpoint failure.
- The fix in the Ladybug adapter, the storage task, the DB worker or the team deployment, as the
  evidence requires.
- Delete fallback for corruption detected while reading.
- Regression tests and a recovery section in the team runbook.

### Out of scope

- FR-0035 ingestion filtering, secret scanning and legacy audit behaviour.
- Changing the graph database provider.
- Automatic repair or recovery of already damaged stores.
- Explaining the `SIGBUS` if Phase A shows it is unrelated; raise it separately.

---

## Affected Components

| File or module | Change |
|----------------|--------|
| `distributed/deploy/team/docker-compose.yml` | Databases on named volumes; no fixed names; nothing from the checkout |
| `distributed/deploy/team/cognee_team.py` | Stack identity from `--env-name`, `reset`, storage check, worktree and old-database guards. The graph-size check now reads the graph files; it only looked for folders, which Ladybug does not write |
| `scripts/cognee_ingest.py` | `--env-name`; settings and key of the named stack |
| `cognee/infrastructure/databases/graph/get_graph_engine.py` | Classify read-time corruption |
| `cognee/infrastructure/databases/unified/unified_store_engine.py` | Report corruption found by a provenance read |
| `cognee/modules/graph/methods/delete_dataset_nodes_and_edges.py` | Send that report to the FR-0030 cleanup |
| `cognee/tasks/storage/add_data_points.py` | Comments only |
| `docs/adr/0005-adr-team-databases-on-docker-volumes.md` | Decision and evidence |
| `docs/guides-this-custom-fork/cognee-team-local-deployment.md` | Storage, second stack, reset, backup, new computer |

The Ladybug adapter and `cognee_db_workers/kuzu_worker.py` are unchanged.

---

## Architecture Notes

- **Data flow:** both pipelines write through `add_data_points`, so the failure can hit chunk
  indexing as well as entity extraction.
- **Configuration and API:** no HTTP API change. The saved settings moved from
  `distributed/deploy/team/.env` to `~/.cognee/<name>/compose.env`.
- **Dependencies:** none.
- **Provenance:** the row-per-ref layout from
  [ADR-0003](../../docs/adr/0003-ladybug-row-per-ref-provenance.md) is unchanged.
- **Upstream:** upstream's own Compose file already uses named volumes. The delete fallback is a
  candidate to offer upstream.
- **Performance:** the write path is unchanged.

---

## Security Considerations

- Fixtures, instrumentation and logs must hold counts, ids and timings only, never document text or
  secrets.
- The delete fallback stays behind the existing delete permission and removes only that dataset's
  files.
- A too-broad corruption match would delete a healthy graph, so classification must require a
  specific corruption signature.
- No new dependency, outbound request or authentication change.

---

## Testing Requirements

### Unit tests

- Delete fallback: each recognised read-time corruption signature runs the cleanup; permission, lock
  and generic I/O errors propagate and delete nothing.
- Launcher: two names share nothing, no database is on a host folder, nothing is mounted from the
  checkout, `reset` needs `--yes` and deletes only the named stack.

### Integration tests

- Multi-batch writes on a real subprocess-mode Ladybug store with chunk-scoped refs, shared nodes and
  edges, and existing-row updates; reopen the store and compare row and ref counts.
- Existing `test_ladybug_provenance_checkpoint.py` and `test_ladybug_provenance_storage.py` pass.
- A synthetic test that does not fail on the unfixed code does not count as the reproducer. The
  probes listed above did not.

### Manual verification steps

1. Build the image, start a stack (`up`), mint a key, then run `cognee_team.py check` (exit 0).
2. Add the team runbook as a one-document dataset and cognify it with `processing_mode=sequential`
   and `chunks_per_batch=16`; expect HTTP 200.
3. Bind `/sources/3/OPENSRC/cognee` to `git-repository-prose`, Preview, then Apply.
4. Poll `GET /api/v1/datasets/{id}/processing-status?pipeline=cognify_pipeline` until `pending=0`.
5. Run
   `docker logs cognee-team 2>&1 | grep -E 'Checkpoint failed|panic state|SIGBUS'`; expect no lines
   from this run.
6. Restart the container, confirm a search returns results, then delete the diagnostic dataset.

---

## Open Questions

| Question | Status |
|----------|--------|
| What in the full pipeline triggers the short read on virtiofs? | Open. Not needed for the fix; a report to Docker needs a smaller reproducer |
| Is the `SIGBUS` related? | Open. It was seen once, on the host folder |
| Should a delete also continue after `Unsupported source ref key format`? | Open. The first store failed that way. It is not treated as corruption, because a code defect could cause it too, so such a delete still returns 500 |
| Does the full source complete? | Yes, 239 of 239 documents on 2026-12-25; see Acceptance Criteria |

---

## References

- [FR-0035](FR-0035-documents-only-pin-and-secrets-in-documents.md): manual verification where the
  failure was found
- [FR-0031](archive/FR-0031-stable-graph-storage-for-long-running-cognify.md): row-per-ref provenance
  and the last completed full run
- [FR-0030](archive/FR-0030-resilient-dataset-deletion-for-corrupt-graph-store.md): delete fallback
  for corrupt graph stores
- [ADR-0003](../../docs/adr/0003-ladybug-row-per-ref-provenance.md): row-per-ref provenance
- [Team deployment runbook](../../docs/guides-this-custom-fork/cognee-team-local-deployment.md)
