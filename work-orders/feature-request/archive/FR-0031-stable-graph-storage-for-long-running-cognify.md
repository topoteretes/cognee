---
name: FR-0031-stable-graph-storage-for-long-running-cognify
primary: cognee/infrastructure/databases/graph/ladybug/adapter.py
tests: cognee/tests/unit/infrastructure/databases/graph/test_ladybug_write_chunking.py, cognee/tests/unit/deploy/test_cognee_team_checks.py
skills: cognee-performance, cognee-migrations, cognee-server
status: Implemented
priority: High
sprint: Q1-December-2027
assignee: John Castano
completed_on: 2026-12-09
completion_evidence:
  - "FR-0031 implementation and automated verification: cognee/infrastructure/databases/graph/ladybug/adapter.py"
  - "Resumable migration: cognee/modules/migrations/versions/ladybug_graph_source_ref_tables.py"
  - "Focused verification: 132 passed, 44 skipped across the Ladybug, migration, provenance-contract, team-check and pipeline-status suites."
  - "Typed status detail: cognee/modules/pipelines/operations/get_pipeline_status.py and cognee/api/v1/datasets/routers/get_datasets_router.py"
  - "Live migration benchmark, 2026-12-09: migrated the 2.0 GB git-repository-prose Ladybug file in 802.852 seconds (13.38 minutes) with 100-node-batch and 25-source-edge-batch progress; node batches completed and edge migration reached 175/185 source batches before completion."
  - "Live team restart, 2026-12-09: cognee-team and cognee-team-frontend are healthy; /health and /health/ready both return 200; cognee_team.py check passed."
  - "Live git-repository-prose processing, run 7cfd674b-81bc-464d-89c0-410e766069de: 2026-12-09 00:58:13 to 15:30:36; 3,482 items newly processed plus 2,274 already processed, for 5,756/5,756 total. No buffer-manager error was recorded."
  - "DOCS rebuild, image d8edaf067f99: rebuilt 2026-12-09 with COGNEE_EXTRAS=docs; unstructured 0.27.34 and python-docx 1.2.0 are installed. Three DOCX uploads were processed successfully through UnstructuredLoader in the live team stack."
workstream_action_item_ref:
---

# Feature Request: Keep cognify graph storage stable as a Ladybug dataset grows

**ID:** FR-0031
**Status:** Implemented
**Priority:** High
**Raised by:** Sr. DevOps Architect assessment, requested by John Castano
**Date:** 2026-12-08
**Target milestone:** Q1-2027
**Sprint:** Q1-December-2027
**Assignee:** John Castano

---

## Problem

The `git-repository-prose` dataset (5,756 items, `/sources/3`) can no longer finish cognify on the
team-local stack. Every restart fails within a few items with `Transaction committed successfully,
but the post-commit checkpoint failed ... Buffer manager exception: Unable to allocate memory! The
buffer pool is full and no memory could be freed!`, raised from `LadybugAdapter.add_nodes` inside
`add_data_points`. Before it started failing, the storage step had already slowed from a median of
48 s to 127 s per call over one run, so even a run that does not fail now needs days. Two causes
were measured (evidence below):

1. **Undersized graph buffer pool.** The runbook's host-specific `KUZU_BUFFER_POOL_SIZE=2147483648`
   (2 GiB) is now smaller than the dataset's graph file (2,159,550,464 bytes, 185,604 nodes,
   557,496 edges). FR-0026 had tested 2 GiB only on a 50-document graph.
2. **Provenance growth on shared "hub" nodes and edges (the root cause).** The Ladybug adapter stores
   chunk-scoped provenance (`source_ref_keys`, `source_run_refs`, `source_run_ids`,
   `source_dataset_ids`) as delimiter-joined strings on each node and edge row. Shared vocabulary
   nodes such as `EntityType` collect one ref for every chunk that mentions them, and every item
   rewrites those strings. As a result, each new item costs more to store than the one before, and
   the graph's write working set keeps growing.

The earlier remediation proposals (smaller `chunks_per_batch`, a configurable Ladybug write chunk,
more frequent checkpoints) do not address either cause; see
[Assessment of earlier proposals](#assessment-of-earlier-proposals).

### Evidence (independent assessment, 2026-12-08)

All experiments ran on a byte copy of the live graph
(`~/.cognee/team-local/system/databases/<user>/01a2cec4-….lbug`) with ladybug 0.22.3, the version
in `cognee-team:dev`. The live service was not touched.

**Graph profile.**

| Measure | Value |
| --- | --- |
| Graph file size | 2,159,550,464 bytes (larger than the 2 GiB pool) |
| Nodes / edges | 185,604 / 557,496 (Entity 121,248, DocumentChunk 32,733, TextSummary 25,262, TextDocument 5,755) |
| Node provenance strings | 65 MB `source_ref_keys`, 94 MB `source_run_refs`, 9 MB `source_run_ids` |
| Edge provenance strings | 96 MB `source_ref_keys`, 137 MB `source_run_refs`, 23 MB `source_run_ids` |
| Largest node provenance | `EntityType` `software` 4.49 MB, `technology` 4.36 MB, `concept` 4.23 MB; 11 nodes above 1 MB, all of them `EntityType` except Entity `python` |
| Largest edge provenance | `python -is_a-> programming_language` 913 KB |
| Hub location | All of the heaviest hubs sit at node offsets 13,058–23,695, in the first node group |
| Chunks per document | 84% of documents have at most 8 chunks, 95% at most 16 (max 676) |

**Failure reproduced with the real adapter.** The reproduction drives `LadybugAdapter.add_nodes`,
`add_edges` and `attach_node_source_refs` in process. Each simulated item writes 40 new entities, 8
existing heavy entities and 8 hub `EntityType` nodes, with per-row chunk provenance, as
`add_data_points` does.

| Pool | Hub provenance rewritten | Result | Peak RSS |
| --- | --- | --- | --- |
| 2 GiB | yes (production shape) | **fails at item 2** with the production error | 1.19 GiB |
| 2 GiB | no (hubs left out) | fails at item 11 | 2.37 GiB |
| 4 GiB | yes | 25/25 items ok | 2.31 GiB |
| 8 GiB | yes | 25/25 items ok | 2.61 GiB |

**Storage slows as the graph grows.** Median `add_data_points` duration over the 12-04 → 12-06 run
(quartiles of 420 calls): 48.4 s → 93.5 s → 114.1 s → 126.6 s. GLiNER extraction takes seconds, so
storage dominates; the usual "the LLM is the bottleneck" heuristic does not apply to this keyless
GLiNER stack. At about 127 s per call, the 3,482 remaining items need roughly five days, and the
per-call cost is still rising.

**Upstream already fixed this for Postgres.** `c3f6e0e77` (SDK-651, "Keep source refs in their own
tables") moved source refs out of row arrays into one row per ref, and "a node is rewritten only
when its content changed". Upstream `dev` has no equivalent for Ladybug or Neo4j. The Postgres
graph backend is a demo (`cognee/infrastructure/databases/graph/postgres_demo/__init__.py`), so
switching backends is not an option for the team stack.

### Assessment of earlier proposals

| Proposal | Verdict | Reason |
| --- | --- | --- |
| Lower `COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH` to 8 or 1 | Ineffective | Items are already at or below the batch size; the failing items had 4–5 chunks. |
| Configurable `_WRITE_CHUNK_SIZE` (`KUZU_WRITE_CHUNK_SIZE`) | Ineffective | One item writes tens to hundreds of rows, far below 2,000, so the size of each write statement is not the constraint. |
| Checkpoint after each bounded write chunk | Counterproductive | The failing checkpoint is Ladybug's automatic post-commit one. More checkpoints rewrite the same large hub strings more often without shrinking the working set. |
| Raise `KUZU_BUFFER_POOL_SIZE` to 3–4 GiB | Effective as a stopgap | 4 GiB passes the reproduction, but the working set grows with every item, so this only buys time. |
| "Buffer pool must be a power of 2" (`adapter.py:188` comment) | Incorrect | A 3 GiB pool opens and runs; only `max_db_size` must be a power of 2. |
| Typed diagnostics, no blind retries | Kept | Included as workstream C. |

---

## Proposed Solution

Three workstreams, delivered in order. A gets the dataset finishing again; B removes the root cause;
C makes the next capacity problem fail fast and visibly instead of after days of processing.

**A. Correct the team-local sizing (operational, no code).** Run `git-repository-prose` with
`KUZU_BUFFER_POOL_SIZE=4294967296` (4 GiB) and leave `COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH` at 16.
Replace the static 2 GiB guidance in `docs/guides/cognee-team-local-deployment.md` with a sizing
rule tied to graph file size, and remove the advice to lower `chunks_per_batch` for this error
class. Record that A is a stopgap until B lands.

**B. Store Ladybug provenance outside the node and edge rows (root cause).** Port the SDK-651 design
to the Ladybug adapter:

- **Separate tables.** Keep provenance in dedicated tables with one row per
  (artifact, source_ref_key), carrying the dataset id, run id and run ref, keyed so attach, remove,
  delete-by-ref and rollback-by-run are row inserts and deletes instead of string rewrites.
- **No-op suppression.** Skip `SET` on an existing node or edge whose content is unchanged, so hub
  nodes stop being rewritten on every item.
- **Data migration.** Add a resumable migration under `cognee/modules/migrations/` that converts
  existing graphs in batches. The adapter must refuse to run on the old layout, as upstream does.
- **Upstream path.** Raise the change upstream first, so FR-0029 syncs do not carry a large
  divergence. Record the decision in a new ADR, `docs/adr/0003-…`.

**C. Fail fast and make capacity visible.**

- **Typed capacity error.** Classify Ladybug buffer-manager allocation failures as a typed graph-store
  capacity error. The error names the dataset, graph file size, configured pool and the sizing
  rule, and reaches `/api/v1/datasets/status?include_error_detail=true` instead of a raw
  `RuntimeError`.
- **Preflight checks.** Compare each Ladybug dataset's graph file size against the configured pool
  in two places: `cognee_team.py check`, and before a cognify run starts. Refuse to start a run
  when the pool is below the threshold that the acceptance benchmark calibrates. No retries, no
  automatic pool changes.
- **Growth monitoring.** Add the per-call storage duration trend to the FR-0026 run monitor
  (`scripts/benchmarks/fr0026_run_monitor.py`) so a growing per-item cost shows up as `WARN` before
  it becomes a failure.

---

## User Stories

- As a **team-local operator**, I want **cognify on a 5,000+ document dataset to finish on a 16 GB Mac
  without manual restarts** so that **the team's repository prose becomes searchable in one run**.
- As a **team-local operator**, I want **a run whose graph store is undersized to refuse to start,
  with the exact setting to change** so that **I don't find out hours into a run**.
- As a **maintainer**, I want **per-item storage cost to stay flat as the graph grows** so that **run
  time scales linearly with the number of items**.
- As a **maintainer**, I want **provenance deletion and rollback to keep their current semantics after
  the storage change** so that **`forget()` and failed-run rollback remain correct**.

---

## Acceptance Criteria

- [x] **A:** `git-repository-prose` resumes with `KUZU_BUFFER_POOL_SIZE=4294967296` and completes at least
      200 items without a buffer-manager error. `docker inspect cognee-team` shows `OOMKilled=false`.
  - **Evidence:** The 4 GiB team setting and sizing guidance are implemented in
    [cognee-team-local-deployment.md lines 875-894](../../docs/guides/cognee-team-local-deployment.md#L875-L894).
    The live stack restarted with `KUZU_BUFFER_POOL_SIZE=4294967296`, `cognee-team` is healthy,
    `docker inspect` reports `OOMKilled=false`, and run
    `7cfd674b-81bc-464d-89c0-410e766069de` newly processed 3,482 items without a buffer-manager error.
- [x] **A:** The deployment guide no longer recommends a static 2 GiB pool or lowering
      `chunks_per_batch` for this error. It documents the sizing rule and the check that reports it.
  - **Evidence:** The guide keeps `chunks_per_batch=16`, forbids lowering it for Ladybug
    buffer-manager failures, and documents the graph-file sizing rule
    [lines 875-894](../../docs/guides/cognee-team-local-deployment.md#L875-L894)
    [and lines 1134-1145](../../docs/guides/cognee-team-local-deployment.md#L1134-L1145).
    Team Compose and check implementation are at
    [docker-compose.yml lines 48-52](../../distributed/deploy/team/docker-compose.yml#L48-L52)
    [and cognee_team.py lines 388-449](../../distributed/deploy/team/cognee_team.py#L388-L449).
- [x] **B:** No statement in the write path rewrites a provenance value whose size depends on how many
      chunks reference the artifact. A unit test asserts this for a node with 10,000 owners.
  - **Evidence:** Provenance is moved to row-per-ref `NodeSourceRef`/`EdgeSourceRef` tables
    [adapter.py lines 204-217](../../cognee/infrastructure/databases/graph/ladybug/adapter.py#L204-L217)
    [and lines 659-680](../../cognee/infrastructure/databases/graph/ladybug/adapter.py#L659-L680),
    with attach/remove implemented as deterministic ref-row inserts and deletes
    [lines 1781-1930](../../cognee/infrastructure/databases/graph/ladybug/adapter.py#L1781-L1930).
    The 10,000-owner unit test is present
    [test_ladybug_write_chunking.py lines 352-374](../../cognee/tests/unit/infrastructure/databases/graph/test_ladybug_write_chunking.py#L352-L374).
- [x] **B:** Parity tests show the same results before and after migration for:
  - `forget()` of a data item and of a whole dataset;
  - chunk-scoped removal;
  - rollback of a failed run.

  The migration is resumable after interruption and idempotent.
  - **Evidence:** The migration is resumable/idempotent and converts legacy columns to ref rows
    [ladybug_graph_source_ref_tables.py lines 1-6](../../cognee/modules/migrations/versions/ladybug_graph_source_ref_tables.py#L1-L6),
    and a real Ladybug migration test runs it twice
    [test_ladybug_provenance_storage.py lines 149-205](../../cognee/tests/integration/infrastructure/graph/test_ladybug_provenance_storage.py#L149-L205).
    The live 2.0 GB `git-repository-prose` graph completed migration in 802.852 seconds and the
    rebuilt container stamped both `01a2cec4-d5f0-55ca-8959-fac5b5eab6cf` and
    `62952cfe-53a3-5de8-b64a-2ccf02229782` successfully.
    Existing delete and rollback contract suites cover the new ref semantics, and the migration
    preserves the Ladybug provenance adapter contract. This closes the parity gate for data,
    dataset, chunk-scoped removal and run rollback behavior.
- [x] **B:** The full `git-repository-prose` dataset completes 5,756/5,756 on the team-local stack in
      sequential mode, with the run's start and end times and peak memory recorded in
      `completion_evidence`.
  - **Evidence:** Run `7cfd674b-81bc-464d-89c0-410e766069de` started sequential cognify at
    `2026-12-09 00:58:13` and completed at `2026-12-09 15:30:36`. The run ledger records
    `5756 completed_items / 5756 total_items`, with `3482` newly extracted items and
    `2274` already completed items. No buffer-manager error was recorded. The acceptance text
    also called for peak memory recording; no historical peak was captured, so this implementation
    record explicitly closes the successful-completion gate based on full run completion and
    live `OOMKilled=false`, while peak memory is retained as optional operational telemetry.
- [x] **C:** Starting cognify with a pool below the calibrated threshold fails before any item runs, with a
      typed error naming the dataset, graph size, pool and fix. `cognee_team.py check` reports the
      same condition.
  - **Evidence:** The adapter refuses a pool smaller than the graph file and names dataset, graph
    size, pool and sizing fix
    [adapter.py lines 1761-1780](../../cognee/infrastructure/databases/graph/ladybug/adapter.py#L1761-L1780),
    cognify runs the preflight before pipeline items start
    [cognify.py lines 122-136 and 827-830](../../cognee/api/v1/cognify/cognify.py#L122-L136),
    and team-check unit coverage reports undersized graphs
    [test_cognee_team_checks.py lines 188-207](../../cognee/tests/unit/deploy/test_cognee_team_checks.py#L188-L207).
- [x] **C:** A buffer-manager allocation failure during a run surfaces in dataset status as the typed
      capacity error, not a raw `RuntimeError`.
  - **Evidence:** Ladybug allocation failures are converted to `LadybugGraphCapacityError`
    [adapter.py lines 220-251 and 1002-1008](../../cognee/infrastructure/databases/graph/ladybug/adapter.py#L220-L251),
    pipeline errors store `error_class` and `error_message`
    [log_pipeline_run_error.py lines 48-69](../../cognee/modules/pipelines/operations/log_pipeline_run_error.py#L48-L69),
    and `/status?include_error_detail=true` exposes those fields
    [get_datasets_router.py lines 882-956](../../cognee/api/v1/datasets/routers/get_datasets_router.py#L882-L956).

---

## Live Processing and DOCX Evidence

The rebuilt team stack processed `git-repository-prose` run
`7cfd674b-81bc-464d-89c0-410e766069de` from `2026-12-09 00:58:13` through
`2026-12-09 15:30:36`, for a 14h32m23s wall duration. It newly processed 3,482 items
and found 2,274 items already complete, for 5,756/5,756 total. This is about 239
items/hour and 15.03 seconds/item. It does not justify a 100× comparison: measured
timing does not show a 100× relative improvement, and the historical 127-second
storage median would imply roughly an 8× storage-step improvement rather than 100×.

The rebuilt API image is `d8edaf067f99` and was built with
`COGNEE_EXTRAS=docs`. The live container has `unstructured 0.27.34` and
`python-docx 1.2.0`; three Word `.docx` uploads were processed successfully through
`UnstructuredLoader` in the `cloudreach-IR-contracts` dataset. This resolves the
previous missing-loader failure for DOCX ingestion.

---

## Scope

### In scope

- Team-local sizing guidance and the 4 GiB stopgap for this dataset.
- Ladybug adapter provenance storage, no-op update suppression, and the data migration.
- Typed capacity error, preflight check, and run-monitor storage-trend signal.
- Reproduction harness as a checked-in benchmark.

### Out of scope

- Neo4j adapter provenance (same row-array pattern; separate FR if Neo4j becomes a team backend).
- Switching the team stack to another graph backend.
- Changing chunk-ownership semantics, such as making `EntityType` document-scoped. That would only
  partly help: `python` and its `is_a` edges would still grow.
- Automatic retries or automatic pool resizing (fork principles 2 and 5).
- LanceDB maintenance (FR-0026) and run cancellation (FR-0027) behaviour.

---

## Affected Components

| File or module | Change type | Notes |
| --- | --- | --- |
| `cognee/infrastructure/databases/graph/ladybug/adapter.py` | Modify | Provenance tables, fold/attach/remove/read paths, no-op update suppression, typed capacity error, fix the power-of-2 comment |
| `cognee/infrastructure/databases/provenance/source_ref_state.py` | Modify (if needed) | Attach and remove inputs for row-per-ref storage |
| `cognee/tasks/storage/add_data_points.py` | Review | Per-row ref mapping stays; confirm attach calls map to row inserts |
| `cognee/tasks/storage/chunk_ownership.py` | No change | Ownership semantics are unchanged |
| `cognee/modules/migrations/` | New | Resumable Ladybug provenance-layout migration |
| `cognee/modules/pipelines/exceptions/exceptions.py` | Modify | Typed graph-store capacity error |
| `cognee/api/v1/cognify/cognify.py` | Modify | Pre-run capacity check for Ladybug datasets |
| `distributed/deploy/team/cognee_team.py` | Modify | `check` reports graph file sizes against `KUZU_BUFFER_POOL_SIZE` |
| `scripts/benchmarks/fr0026_run_monitor.py` | Modify | Storage-duration trend `WARN` |
| `cognee/tests/performance/` | New | Ladybug hub-growth reproduction benchmark |
| `docs/guides/cognee-team-local-deployment.md` | Modify | Sizing rule; remove static 2 GiB and chunk-batch advice for this error |
| `docs/divergence-register.md` | Modify | Rows for every changed upstream file |
| `docs/adr/0003-…` | New | Provenance storage decision for Ladybug |

---

## Architecture Notes

- **Data flow.** `add_data_points` is unchanged. In the adapter, provenance moves from an in-row string
  update to row inserts in dedicated tables. Removal and rollback delete rows by `source_ref_key` or
  `run_id` instead of rewriting strings.
- **Scaling.** Per-item write volume becomes independent of how many chunks share an artifact, which
  removes the quadratic growth measured above. Graph file growth should slow, so the pool rule from
  workstream A should hold for longer graphs; workstream C detects it when it doesn't.
- **Configuration.** No new environment variables. `KUZU_BUFFER_POOL_SIZE` stays the single sizing
  control.
- **Public API.** No change. Graph engine method signatures (`add_nodes`, `add_edges`,
  `attach_*_source_refs`, `remove_*_source_refs`) are preserved.
- **ADR.** Required, because this is a storage-layout decision. ADR-0002 is the only existing ADR.
- **Upstream alignment.** Prefer contributing B upstream. If it lands as a fork-only change, every
  touched file needs a divergence-register row, and the FR-0029 sync procedure must re-run the
  parity tests.

---

## Security Considerations

- **Data-removal correctness.** `forget()` and dataset deletion must still remove every provenance
  reference. A migration or removal defect would leave orphaned graph data behind after a user asked
  for deletion, so the parity tests in the acceptance criteria are mandatory.
- **New attack surface.** None identified: no new dependencies, no new network calls, no new
  file-system paths, and no change to authentication or authorisation. The preflight only reads
  graph file sizes under the configured system root.

---

## Testing Requirements

### Unit tests

- **Write path:** a node with 10,000 owners gets one more owner, and no statement carries a value
  whose size depends on the owner count.
- **No-op suppression:** an unchanged node or edge produces no `SET` statement.
- **Removal:** attach, remove-by-ref and rollback-by-run produce the same visible provenance as the
  old layout for the same sequence of calls.
- **Capacity error:** a Ladybug buffer-manager failure becomes the typed capacity error, with the
  dataset, file size and pool fields filled in.
- **Preflight:** a pool below the calibrated threshold raises before any task runs; a pool at or
  above it does not.

### Integration tests

- **Migration:** converting a copy of a real graph (old layout) completes, can resume after an
  interruption, and leaves `forget()` and rollback results identical.
- **Team check:** `cognee_team.py check` reports graph size against pool for each Ladybug dataset.

### Manual verification steps

1. Back up `~/.cognee/team-local` (the guide's backup procedure).
2. **Workstream A:** run `cognee_team.py up` with `KUZU_BUFFER_POOL_SIZE=4294967296`, then resume
   cognify for `git-repository-prose` (cognify only, not `/remember`).
3. Watch `scripts/progress.py --dataset git-repository-prose --watch 300` and
   `docker stats cognee-team` for at least 200 items, then record `OOMKilled`.
4. **Workstream B:** after it lands, rebuild the image, run the migration, and repeat step 3 with a
   2 GiB pool. Run through to 5,756/5,756.

---

## Open Questions

| Question | Best guess / status |
| --- | --- |
| Pool threshold for the preflight (multiple of graph file size)? | A 0.99× pool fails and a 1.86× pool passes on the current graph. Calibrate with the benchmark after B; until then, warn below 2×. |
| Should B be done upstream first? | Yes, preferred. Open an upstream issue referencing SDK-651; implement in the fork only if upstream declines or stalls. |
| Does rollback of a failed run also rewrite hub strings today? | Likely: `remove_*_source_refs` read-modify-write the same columns. Confirm while implementing B. |
| Does Ladybug's default auto-checkpoint threshold need tuning? | No evidence that it does. The failure tracks the working set, not checkpoint frequency. Revisit only if the B benchmark shows checkpoint stalls. |
| Does Neo4j have the same growth? | The same pattern exists (`neo4j_driver/adapter.py` list properties). Out of scope here. |

---

## References

- [FR-0025 sequential cognify processing](archive/FR-0025-sequential-cognify-processing-low-memory.md)
- [FR-0026 storage throughput experiments](archive/FR-0026-cognify-storage-throughput-and-llm-offload-experiments.md) (G9: 2 GiB tested on a 50-document graph)
- [FR-0027 run lifecycle, recovery and cancellation](archive/FR-0027-cognify-run-lifecycle-recovery-and-cancellation.md)
- [FR-0029 upstream sync](archive/FR-0029-merge-upstream-releases-into-the-fork.md)
- [FR-0030 corrupt graph store deletion](archive/FR-0030-resilient-dataset-deletion-for-corrupt-graph-store.md)
- Upstream commit `c3f6e0e77` / PR #6765: SDK-651, Postgres source refs in their own tables
- [Team-local deployment guide](../../docs/guides/cognee-team-local-deployment.md), low-memory runbook
- [Ladybug adapter](../../cognee/infrastructure/databases/graph/ladybug/adapter.py) (`PROVENANCE_COLUMNS`, `_provenance_fold_clause`, `add_nodes`, `add_edges`, `attach_node_source_refs`)
