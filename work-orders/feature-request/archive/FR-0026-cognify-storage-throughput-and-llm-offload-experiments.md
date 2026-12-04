
---
name: FR-0026-cognify-storage-throughput-and-llm-offload-experiments
primary: cognee/infrastructure/databases/vector/lancedb/LanceDBAdapter.py
tests: cognee/tests/unit/modules/cognify/test_processing_mode.py, cognee/tests/unit/api/v1/test_cognify_sequential_processing.py, cognee/tests/unit/shared/test_step_timing.py, cognee/tests/unit/infrastructure/databases/vector/test_lancedb_step_timing.py, cognee/tests/unit/infrastructure/databases/vector/test_periodic_compaction.py, cognee/tests/unit/infrastructure/databases/vector/test_lancedb_compaction.py, cognee/tests/unit/modules/pipelines/test_run_tasks_after_hooks.py, cognee/tests/unit/modules/cognify/test_memory_pipelines.py
skills: cognee-performance, cognee-ingestion, cognee-server
status: implemented
priority: High
sprint: Q4-November-2026
assignee: John Castano
completed_on: 2026-12-03
completion_evidence: "Periodic indexing/cognify compaction and configurable LanceDB budgets implemented; 83 focused unit tests and Ruff checks passed; rebuilt cognee-team:fr0026-periodic completed fr0026-clean-sample 50/50 in 14.3 min with 76 maximum and 52 final LanceDB versions, 5.08 GiB peak memory, zero OOMs/restarts and no storage failures. The human selected the reproducible 50-document clean sample as the acceptance boundary."
workstream_action_item_ref:
---
# Feature Request: Measure and fix cognify storage throughput on large datasets

**ID:** FR-0026
**Status:** Implemented (2026-12-03). Store-step work, G5 and G9 merged in PR #16 (`94f44b5b5`, 2026-12-02);
the fork maintenance in that PR was retired by the `v1.6.11` sync (FR-0029). Run J (2026-12-03)
confirmed the graph-side fix at full-corpus scale but found LanceDB version growth during indexing;
the version-growth fix is implemented and accepted on the reproducible 50-document clean sample.
**Priority:** High
**Raised by:** John Castano
**Date:** 2026-11-25
**Target milestone:** Q4-2026
**Sprint:** Q4-November-2026
**Assignee:** John Castano

---

> ## Grill-me confirmed 2026-11-29
>
> The design questions were answered in a `/grill-me` session on 2026-11-27 and recorded in
> "Grill-me outcome" (decisions G1-G13). The human confirmed that section on 2026-11-29, and its
> binding decisions override older text in this FR. The 2026-12-03 acceptance update limits
> verification to the reproducible clean sample. Experiment 3 (LLM offload) moved to
> [FR-0028](FR-0028-cognify-extraction-offload-to-network-llm-host.md). The file name of this FR
> keeps "llm-offload" so existing links stay valid.

---

## Problem

[FR-0025](FR-0025-sequential-cognify-processing-low-memory.md) fixed the out-of-memory kill that
stopped the 6455-document `git-repository-prose` cognify, and its real run proved it: 113 minutes
on the documents that used to kill the worker within 66 seconds, with no kill, no stall and
memory under 8 GiB. The same run showed the dataset still cannot be processed in a practical
time, and the cause is not the extractor.

Measured on 2026-11-25 on a 16 GB Mac (Docker VM 11.67 GiB, GLiNER extractor, sequential mode:
one data item, one chunk at a time):

- The first pending document (`report`, 860 KB) has 981 chunks. In 113 minutes, 604 extraction
  tasks ran. The per-chunk cycle grew from about 7 s at the start to about 19 s at the end; the
  last 5 minutes held only 15-16 chunks, against 33-43 per 5 minutes early on.
- The task-start timestamps in the container log show GLiNER extraction at 2-8 s per chunk and
  the following `add_data_points` step at **10-25 s per chunk**.
- Each of the dataset's LanceDB vector tables (`DocumentChunk_text`, `Entity_name`,
  `EdgeType_relationship_name`, `EntityType_name`, `TextDocument_name`, `TextSummary_text`) held
  about 2,000 data files and 2,000 table versions when counted at 12:50 PST, about 490 chunks
  into the run. The tables also carry versions from the earlier killed runs and their rollbacks,
  so the count is not purely this run's chunks; the stack runs must count from a fresh dataset.
  On disk the databases grew only about 2 MiB per minute.
- `LanceDBAdapter.create_data_points` reads the existing rows and then runs
  `merge_insert("id")` for every call, under one lock (`VECTOR_DB_LOCK`, one `asyncio.Lock` per
  adapter instance, so per dataset when access control is on). The adapter has no `optimize` /
  compaction and creates no scalar index (verified by search of the file). The lookup is
  `query().where("id IN (...)")`; with no index on `id`, both it and the `merge_insert` join
  likely scan the whole table, so each call costs more as the table grows. [Hypothesis from code
  reading; experiment 0 measures it.]
- Memory crept up about 1 GiB per hour after a warm-up (`docker stats`: 6.60 GiB at 11:53 PST to
  7.94 GiB at 13:14). The graph database's default buffer pool is 32 GB
  (`DEFAULT_KUZU_BUFFER_POOL_SIZE = 1 << 35`, `cognee/infrastructure/databases/graph/ladybug/adapter.py`),
  far above this VM. [TBD - not yet shown whether this growth plateaus.]
- Chunking is not the cost: the real chunker split the 860 KB document into its 981 chunks in
  8.7 s.
- Stopping the run (a restart, which is the only way: there is no cancel endpoint) rolled back the
  half-finished document. The 113 minutes of work on it were discarded; only completed documents
  are kept.

At the measured and still-falling rate, a full pass over this 54 MB corpus is days to weeks (an
extrapolation, not a measurement). The cost of not doing this: the 16 GB Mac can ingest the
documents (the add stage is fast) but cannot realistically build the graph for them.

---

## Proposed Solution

Find out, with measurements, what makes the per-chunk store step slow and what a better default
for low-memory hosts is. Then change the smallest thing that fixes it. Experiments, in this order
(the grill-me added experiment 0 and moved experiment 3 out):

0. **Store-step micro-benchmark, no Docker (G2, G13).** A script,
   `scripts/benchmarks/lancedb_store_bench.py`, run with `uv run` and writing only to a temporary
   directory, grows a LanceDB table through `LanceDBAdapter` to at least 30,000 rows in writes of
   1, 8 and 32 rows. For each write it times the `belongs_to_set` lookup, the `merge_insert`, and
   the wait for `VECTOR_DB_LOCK`, separately, and records peak RSS. Variants: plain (today);
   `optimize()` every K writes for several K; the same with version pruning (G7); a BTree index on
   `id` with periodic `optimize()` (G8). Only the levers that pass the decision rules (G12) go to
   the stack runs below.
1. **Chunk batch size on the stack (G5).** Runnable with today's code: set
   `COGNIFY_PROCESSING_MODE=sequential` in the stack's environment and pass `chunks_per_batch=N`
   on the call without `processing_mode`. `resolve_processing_plan` then gives one data item,
   chunk batch N, GLiNER batch 1. (An explicit `processing_mode="sequential"` with N>1 is rejected
   until G5 lands.) FR-0025's sequential mode sets `chunks_per_batch=1`, which makes one tiny
   storage commit per chunk per table. GLiNER's memory is bounded by its own runtime batch
   (`gliner_batch_size`, set to 1 internally by sequential mode), which does not require a chunk
   batch of 1. Compare sequential (1 / 1 / 1) against the chunk batches experiment 0 selected
   (for example 8, 16, 32), the GLiNER batch still 1.
2. **Vector-store maintenance on the stack (G6-G8).** Confirm the maintenance levers experiment 0
   selected (periodic compaction, optionally pruning, optionally the `id` index) against the best
   configuration from experiment 1. The pinned versions (`lancedb` 0.39.0, `pylance` 0.36.0)
   provide `AsyncTable.optimize(cleanup_older_than=...)` and `create_index(..., config=BTree())`;
   `merge_insert` uses an index on its key by default (`use_index=True`). The subprocess proxy
   already forwards `optimize()` (compaction only, 7-day version retention); there is no
   create-index operation across the subprocess boundary yet.
3. **Moved to [FR-0028](FR-0028-cognify-extraction-offload-to-network-llm-host.md) (G1).** It runs
   after this FR's store-step fix, so its numbers are not masked by the store bottleneck.

Buffer pool (G9): the team compose gains a pass-through for `KUZU_BUFFER_POOL_SIZE` (default
34359738368 = upstream's `1 << 35`; never empty, see below), and the final stack confirmation run sets 2 GiB (`1 << 31`) to see whether the
memory creep stops.

Stack runs use a **fixed 50-document sample copied into a new dataset** (G3), not
`git-repository-prose`.

---

## User Stories

- As a **Cognee operator on a 16 GB Mac**, I want **the graph for a few thousand documents to
  finish in hours, not weeks** so that **ingesting a repository set is practical on the machine
  I have**.
- As a **pipeline maintainer**, I want **the cause of the per-chunk slowdown measured, not
  guessed** so that **the fix changes the right thing**.
- (The second-machine story moved to FR-0028.)

---

## Acceptance Criteria

Status key: `[x]` done and evidenced; `[~]` partial; `[ ]` open; `[superseded]` no longer a
requirement; `[n/a]` measured and not adopted. Citations are `path:line` in this checkout plus the
run/commit that proves it. Reconciliation date: 2026-12-03.

- [X] **Experiment 0.** Committed as `scripts/benchmarks/lancedb_store_bench.py`; runs with
  `uv run` without Docker; its results table (per-call lookup / merge / lock-wait time at 1k,
  10k and 30k rows; peak RSS; per variant) is recorded in this FR with the levers G12 selected.
  Landed in PR #16 (`94f44b5b5`, 2026-12-02); results in "Experiment 0 results" below.
- [X] **Sample.** `fr0026-sample` is defined by the G3 rule; the selection script
  (`scripts/benchmarks/fr0026_select_sample.py`), seed `20261127`, ids and paths are recorded in
  this FR, and `scripts/benchmarks/results/fr0026_sample_selection.json` is committed.
  **Amendment:** four `.html`/`.txt` files from `.local-cache` contaminated the sample (one alone
  is 487,684 of 606,428 tokens), so runs H and I used `fr0026-clean-sample` (50 prose files,
  603,296 bytes, size-stratified, seed `20261201`, 416 chunks). That clean-sample selection
  output is committed as
  `scripts/benchmarks/results/fr0026_clean_sample_selection.json`, including all 50 target
  data ids, content hashes, source URIs and the source/target dataset ids.
- [X] **Experiment 1.** Reports, for sequential 1 / 1 / 1 and the clean-sample chunk batch
  selected by experiment 0 (N=16):
  seconds per chunk for the clean sample, store-step seconds per chunk, peak `docker stats`
  memory, and LanceDB version behavior. Runs H/I provide the clean-sample comparison; the
  periodic-compaction Docker iteration completed 50 / 50 with 76 maximum and 52 final versions.
  **Amended 2026-12-03:** the reproducible 50-document `fr0026-clean-sample` is the acceptance
  boundary. Per-table counts and a larger rerun are not required.
  Historical detail: the original experiment wording used the contaminated `report` sample and
  per-table end counts. Those runs remain historical evidence, not open criteria.

- [superseded] **Experiment 2.** Reports the same metrics for the maintenance levers experiment 0
  selected, against the best configuration from experiment 1. Runs A-E report cycle growth,
  store step, memory, fragments and versions, but ran before the chunk-batch comparison (F-I),
  not against it. After the `v1.6.11` sync (FR-0029) the fork's maintenance levers are retired,
  so this criterion is historical evidence only; the current requirements are the completed
  acceptance criteria below.

- [X] **Pass bar (G4), revised acceptance boundary.** The 2026-12-03 human decision replaces the
  981-chunk `report`/corpus-scale rerun with the reproducible 50-document clean sample:
  - 50 / 50 items completed in 14.3 minutes;
  - the store-call window mean ended at 951 ms for N=16;
  - LanceDB versions peaked at 76 and finished at 52 after in-run compaction;
  - peak container memory was 5.08 GiB, with no OOM, restart, writer conflict, database-size error
    or compaction failure.
- [X] **G5 chunk batch.** `resolve_processing_plan` gives the measured N (16) by default, an
  explicit `chunks_per_batch` is accepted with explicit `sequential`, explicit `sequential` with
  `data_per_batch` > 1 is still rejected, `gliner_batch_size` stays 1, and parallel defaults are
  unchanged. Evidence: `cognee/modules/cognify/config.py:34-45`,
  `cognee/modules/cognify/processing_mode.py:88-121`,
  `distributed/deploy/team/docker-compose.yml:47`, `.env.template:940`, guide "Low-memory hosts",
  `test_processing_mode.py:55`, `test_cognify_sequential_processing.py:87`. FR-0025's tests and
  guide text were updated on purpose.

- [superseded] **Periodic compaction (G6, G11).** The fork's
  `LANCEDB_OPTIMIZE_EVERY_N_WRITES` implementation, the `optimize(cleanup_older_than)` wire
  format and `test_lancedb_table_maintenance.py` / `test_lancedb_subprocess_optimize.py` landed
  in PR #16 and were **retired by the `v1.6.11` sync** (FR-0029). The shipped code uses
  upstream's `cognee_db_workers/lancedb_compaction.py`; there is no fork env setting. See
  `docs/divergence-register.md:31,92`. Replaced by the new blocking criteria below, which reuse
  the upstream `compact()` path rather than the retired `optimize()` API.
- [n/a] **`id` index (G8).** Not adopted; experiment 0 measured it below the G12 threshold. No
  create-index operation is required.

- [X] **G9.** The team compose passes `KUZU_BUFFER_POOL_SIZE` through with the upstream default
  (`34359738368`, `distributed/deploy/team/docker-compose.yml:52`); run B tested 2 GiB and showed
  no speed gain and only about 0.7 GiB saved, so the default stays. The guide records this under
  "Low-memory hosts". Minor doc gap: `.env.template:1087` still shows the commented value empty.
- [X] **G10.** Changed upstream files have rows in `docs/divergence-register.md` (FR-0026 rows at
  `:31` and `:92`), and the code has no fork-specific imports. The "self-contained commit"
  wording is **not literally met**: the work landed inside the larger implementation commit
  `232143907` (PR #16), not as a standalone commit.
- [X] **Guide.** The "Low-memory hosts" section states the measured rate, the expected time for a
  dataset of a given size, and when to choose which setting. It states the N=16 result (36%
  faster, about 1 GiB more peak memory) and the 25 h full-corpus estimate. The "compaction keeps
  up" wording was corrected on 2026-12-03: it now scopes the version result to the 50-document
  run and cites run J as the counterexample.
- [X] **Ruff.** Changed Python files pass `ruff check` and `ruff format`. The merged files passed
  CI; the code-closeout files were re-run with both commands (2026-12-03).
- [X] **FR-0025 carried OOM criterion.** The accepted 50-document Docker control completed 50 / 50
  on a 16 GB-style host with zero OOM kills and 5.08 GiB peak container memory. Run J's historical
  child-process signal is retained as evidence for FR-0027, not as an FR-0026 acceptance blocker.

Acceptance criteria added 2026-12-03 after run J and completed on the 50-document control:

- [X] **Indexing participates in compaction.** The indexing run gets a compaction hook (an
  explicit end-of-indexing pass or a shared hook) so the longest phase is not excluded.
  Implemented: `memory_pipelines.py` passes `after_item_completed` to both runs and
  `after_run_completed=PeriodicCompaction.flush` to the indexing run; `run_tasks.py` invokes the
  per-item hook from `_record_item_progress` (including a raising item and an executor's batch
  count). Verified on the accepted 50-document Docker control.
- [X] **Mid-run periodic compaction.** A long run compacts while in flight through a
  pipeline-level periodic hook that calls the existing upstream `compact_vector_store()`; it must
  not reintroduce the retired `LANCEDB_OPTIMIZE_*` API. Target: versions on `DocumentChunk_text`
  and `TextDocument_name` stay bounded during indexing, not just at the end.
  Implemented: `PeriodicCompaction` in `compact_vector_store.py` (item and monotonic-time cadence,
  serialized passes, failures logged and swallowed); no `LANCEDB_OPTIMIZE_*` symbol is used.
- [X] **Configurable, bounded budgets.** The per-pass 4-task / 1,000-version budgets are
  configurable (env-backed) with the current defaults, so one table with thousands of versions
  can drain over successive passes without removing the bounds.
  Implemented: `VectorConfig.lancedb_compaction_{max_tasks_per_run,max_versions_per_run, retention_seconds}` (defaults 4 / 1,000 / 300; 0 = unlimited), read by
  `LanceDBAdapter._compaction_options()`; cadence via `pipeline_compaction_{every_n_items, interval_seconds}` (defaults 50 / 300); wired in `.env.template` and the team compose.
- [X] **Docker verification boundary.** The reproducible 50-document clean sample runs with
  `COGNEE_STEP_TIMING=true` and records bounded versions, no `Too many concurrent writers`, no
  `Maximum database size`, no OOM and 50 / 50 completion. The reproducible clean sample is the
  acceptance boundary for this FR.
- [X] **Monitor gate.** The LanceDB version check is a BROKEN gate rather than a WARN. The separate
  indexing-aware `stalled` behavior remains owned by FR-0027.
- [X] **Docs corrected.** The team guide's vector-store maintenance section and the FR-0029
  benchmark row are scoped to the completed 50-document run and cite run J as the counterexample.
  The guide now also documents the new compaction settings.

### Reconciliation status (2026-12-03)

| Area                                              | State                                                       | Evidence                                                                                                                                                                          |
| ------------------------------------------------- | ----------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Experiment 0, G5, G9, step timing                 | Merged                                                      | PR #16 `94f44b5b5`; `scripts/benchmarks/lancedb_store_bench.py`; `config.py:34-45`; compose `:47,:52,:58`                                                                 |
| Fork periodic maintenance (G6/G11)                | Implemented then retired                                    | `docs/divergence-register.md:31,92`; FR-0029 `v1.6.11` sync                                                                                                                   |
| Graph-side per-row `MERGE` (COG-6773)           | Confirmed fixed at full-corpus scale                        | Run J: `graph_edges` 2.8 s to 0.9 s over 13 h                                                                                                                                   |
| LanceDB version growth during indexing            | **Implemented and accepted**                          | The accepted 50-document Docker control completed 50 / 50: versions rose to 76, compacted down to 36, and finished at 52; no OOM, restart, writer conflict or database-size error |
| Clean-sample selection output                     | **Recorded**                                          | `scripts/benchmarks/results/fr0026_clean_sample_selection.json` records the 50 rows, 603,296 bytes, ids, hashes, source URIs and seed `20261201`                              |
| Guide and FR-0029 "compaction keeps up"           | **Fixed (2026-12-03)**                                | Guide scopes the version result to the 50-document run and cites run J, and documents the new settings; FR-0029 benchmark row already scoped                                      |
| Monitor version gate / indexing-aware `stalled` | **FR-0026 gate complete; FR-0027 follow-up separate** | Version excess is BROKEN in `scripts/benchmarks/fr0026_run_monitor.py`; indexing-aware `stalled` is owned by FR-0027                                                          |
| `forget` leaves `.lbug`/`.lance.db`         | **Open, separate FR**                                 | Run J leftovers; [FR-0030](FR-0030-resilient-dataset-deletion-for-corrupt-graph-store.md)                                                                                          |

Corrections applied to this FR in the reconciliation: the run J duration is 4 h 45 m (not 4 h 54 m);
"`vector_nodes` is about 98% of the store time at hour 16" replaces the growth-share wording (the
step deltas overlap); "the extraction tables rose further" replaces "moved for the first time";
reason 3 is corrected below; the 386-document baseline and the `OOMKilled`/6.89 GiB contradiction
are flagged for confirmation.

### Periodic-compaction iteration validation (2026-12-03)

The unstaged periodic-compaction iteration was built as `cognee-team:fr0026-periodic` and tested in
an isolated `team-local-fr0026` state after the original team's stale `df2956f2-...` `.lbug`
database blocked new-image startup (tracked by FR-0030). The frontend image was reused unchanged.

The original 50-row `fr0026-clean-sample` content is recorded in
`scripts/benchmarks/results/fr0026_clean_sample_selection.json` by content hash. The live source
files had changed since the sample was made, so the Docker run used the preserved raw-content
copies and verified all 50 hashes and the exact 603,296-byte total before cognify.

| Measure                | Result                                                                               |
| ---------------------- | ------------------------------------------------------------------------------------ |
| Verdict                | `DONE`; 50 / 50 items                                                              |
| Wall time monitored    | 14.3 minutes                                                                         |
| Peak container memory  | 5.08 GiB                                                                             |
| LanceDB versions       | 6 initial, 76 maximum, 52 at completion                                              |
| Store-call window mean | 2,633.5 ms first, 951.0 ms last; 3,713.5 ms median                                   |
| Container              | 0 OOM kills, 0 restarts                                                              |
| Storage failures       | No `Too many concurrent writers`, `Maximum database size`, or compaction failure |

This verifies the new hook on the fixed 50-document control, including a visible in-run compaction
drop from 66 to 36 versions. The 50-document clean sample is the accepted FR-0026 boundary.

### Code closeout (2026-12-03)

The three blocking code criteria are implemented on top of the merged `compact_vector_store()`
path, without the retired `LANCEDB_OPTIMIZE_*` API:

- `PeriodicCompaction` (`compact_vector_store.py`) compacts after N completed items and/or an
  elapsed interval (evaluated at item-completion boundaries), serializes concurrent calls, and
  logs-and-swallows a periodic compaction failure so it cannot fail the item or run. Its explicit
  indexing-end flush propagates a failure into `AfterRunHookError`.
- `run_tasks(..., after_item_completed=...)` fires from `_record_item_progress` for every
  completion, including a raising item and a data item executor's batch count;
  `run_pipeline` / `run_pipeline_per_dataset` pass it through.
- `memory_pipelines._dataset_chain` shares one helper across the dataset's indexing and cognify
  runs and flushes it when indexing ends; the `early_chunk_indexing=False` path attaches it to
  the single cognify run. The cognify end hook remains `compact_vector_store` (unchanged).
- `VectorConfig` carries `lancedb_compaction_max_tasks_per_run` = 4,
  `lancedb_compaction_max_versions_per_run` = 1000, `lancedb_compaction_retention_seconds` = 300,
  `pipeline_compaction_every_n_items` = 50, `pipeline_compaction_interval_seconds` = 300;
  `LanceDBAdapter._compaction_options()` reads them, and `.env.template` plus the team compose
  pass them through.

Tests: `test_periodic_compaction.py` (cadence, batch count, disabled, periodic failure isolation,
final-flush propagation, serialization, config), `test_run_tasks_after_hooks.py` (per-item hook,
including a raising item), `test_memory_pipelines.py` (both runs share the helper; indexing gets
its own end flush), `test_fr0026_run_monitor.py` (version threshold at and above the gate), and
the existing `test_lancedb_compaction.py` fixture now drives the config path. The focused tests
and changed-file lint/format checks pass on the final worktree: 83 tests passed in 113.76 s;
`ruff check` and `ruff format --check` passed with no editor diagnostics.

Implementation and the accepted Docker control are complete. No further FR-0026 acceptance work
remains; lifecycle recovery is separate in FR-0027 and corrupt-store cleanup is separate in FR-0030.

---

## Scope

> **Scope update (2026-12-03).** The G6/G11 periodic-maintenance items below were retired by the
> `v1.6.11` sync (FR-0029). The remaining scope is the version-growth fix: a pipeline-level
> periodic hook around upstream `compact_vector_store()`, an indexing-end flush, and configurable
> per-pass budgets. The old rows are kept as history.

### In scope

- Experiment 0 (micro-benchmark) and the stack experiments 1 and 2, with the metrics listed.
- Changes the G12 rules select: sequential mode's chunk batch default and the G5 rule change,
  periodic LanceDB compaction, optional version pruning, and the optional `id` index (including
  the new create-index operation in the LanceDB subprocess protocol).
- The `KUZU_BUFFER_POOL_SIZE` pass-through and its 2 GiB check.
- Documentation of the results in the team guide.

### Out of scope

- Offloading extraction to a second machine (old experiment 3): FR-0028.
- Re-running the 6455-row `git-repository-prose` dataset in full (a follow-on once a better
  configuration exists).
- A cancel endpoint for running pipelines, recovery of a hung (not killed) run, and the
  `/health` delay during startup recovery: FR-0027 (see "Related gaps").
- Replacing GLiNER or LanceDB as defaults.
- Changing the upstream `DEFAULT_KUZU_BUFFER_POOL_SIZE`.
- An upstream PR (G10: the change is shaped so one can be offered later, as a separate decision).
- FR-0025's other binding rules stay as they are: the environment value is only a default, and
  explicit `sequential` with `data_per_batch` > 1 is rejected. Only the `chunks_per_batch` part of
  the conflict rule changes (G5).

---

## Affected Components

> **2026-12-03:** the `LanceDBAdapter` periodic `optimize()` row, the subprocess `optimize`
> operation row and the `LANCEDB_OPTIMIZE_EVERY_N_WRITES` row are retired (FR-0029). The closeout
> touches `run_tasks.py`/`pipeline.py` (periodic hook), `compact_vector_store.py` (cadence
> helper), `memory_pipelines.py` (indexing flush) and `LanceDBAdapter._compaction_options()`
> (budgets); the rest of the table is the pre-sync record.

| File or module                                                                                                                                             | Change type                           | Notes                                                                                                                           |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `scripts/benchmarks/lancedb_store_bench.py`                                                                                                              | Add                                   | Experiment 0 (G2, G13); temp directory only                                                                                     |
| `cognee/modules/cognify/processing_mode.py`                                                                                                              | Modify (if G12 selects a chunk batch) | Sequential's `chunks_per_batch` default N; allow explicit chunk batch with `sequential` (G5); keeps `gliner_batch_size=1` |
| `cognee/infrastructure/databases/vector/lancedb/LanceDBAdapter.py`                                                                                       | Modify (if G12 selects it)            | Per-table write counter and periodic `optimize()` under `VECTOR_DB_LOCK` (G6); index on `id` at creation and lazily (G8)  |
| `cognee/infrastructure/databases/vector/lancedb/subprocess/proxy.py`, `cognee_db_workers/lancedb_protocol.py`, `cognee_db_workers/lancedb_worker.py` | Modify (if G8 or G7 is selected)      | New create-index operation; `optimize()` with `cleanup_older_than` if pruning is selected                                   |
| LanceDB / vector config (`LANCEDB_OPTIMIZE_EVERY_N_WRITES`) and `.env.template`                                                                        | Add (with G6)                         | Default = measured K; 0 = off (G11)                                                                                             |
| `cognee/tasks/storage/add_data_points.py`                                                                                                                | Verify                                | How many storage calls one chunk batch makes per collection                                                                     |
| `cognee/tasks/graph/gliner_demo/tasks.py`                                                                                                                | Verify                                | `chunks_per_batch` and `gliner_batch_size` plumbing                                                                         |
| `distributed/deploy/team/docker-compose.yml`                                                                                                             | Modify                                | `KUZU_BUFFER_POOL_SIZE: ${KUZU_BUFFER_POOL_SIZE:-}` pass-through (G9)                                                         |
| `docs/guides/cognee-team-local-deployment.md`                                                                                                            | Modify                                | Measured rates and guidance in "Low-memory hosts"; G5 rule text                                                                 |
| `cognee/tests/unit/modules/cognify/test_processing_mode.py`, `cognee/tests/unit/api/v1/test_cognify_sequential_processing.py`                          | Modify (only if G5 lands)             | Update the pinned values on purpose                                                                                             |
| LanceDB adapter unit tests                                                                                                                                 | Add (with G6 / G8)                    | Interval, default, disable, failure is non-fatal, lazy index                                                                    |
| `docs/divergence-register.md`                                                                                                                            | Modify                                | Rows for every upstream file changed (G10)                                                                                      |

---

## Architecture Notes

- Data flow today, per chunk in sequential mode: extraction (one chunk) → `add_data_points`
  (graph writes plus embeddings plus one `create_data_points` per vector collection) →
  `record_provenance` where enabled. With `chunks_per_batch=1`, each chunk makes its own set of
  vector commits.
- LanceDB `merge_insert` creates a new table version for each call. The adapter holds
  `VECTOR_DB_LOCK` across read, build and write so tag merges stay correct (comment in the code);
  any change that batches or defers writes must keep that guarantee. Optimize runs under the same
  lock (G6), so it pauses only that dataset's writes.
- Rollback and recovery delete rows (`cognify_rollback_handler` → `delete_from_graph_and_vector`);
  they never restore an older LanceDB version. Pruning old versions therefore cannot break
  recovery. A concurrent reader in another process can still lose the files of the version it is
  reading, hence the safety window in G7.
- Rows written after an index is built stay unindexed (scanned) until `optimize()` folds them in,
  so the index only pays off together with periodic optimize.
- The first FR-0025 run is the only stack measurement so far. Treat every number above as one
  machine, one dataset, one run until experiment 1 repeats it.
- No new dependency is expected.
- A new ADR is not expected unless the outcome is a different default storage strategy.
- Config: `KUZU_BUFFER_POOL_SIZE` (exists, read by `GraphConfig`; not yet passed through by the
  team compose) and `LANCEDB_OPTIMIZE_EVERY_N_WRITES` (new, with G6).

---

## Security Considerations

- The sample dataset must not contain secrets (the repository ingest already passes the gitleaks
  preflight).
- No credentials are written to this FR or to the evidence logs. The metrics logs contain counts,
  timings and names only, never document text. The benchmark uses synthetic rows only.
- Any compaction or index change touches only the dataset's own vector database, under the
  existing per-dataset isolation. It must not bypass dataset authorization.
- Version pruning never uses `delete_unverified=True` (it can corrupt a table another process is
  writing).
- The network-offload security notes moved to FR-0028 with that experiment.

---

## Testing Requirements

### Unit tests

- If G5 lands: `resolve_processing_plan("sequential")` returns chunk batch N with
  `gliner_batch_size=1`; explicit `sequential` plus explicit `chunks_per_batch` is accepted;
  explicit `sequential` plus `data_per_batch` > 1 is still rejected; parallel defaults are
  unchanged.
- If G6 lands: optimize runs after every K writes per table; the default K is pinned;
  `LANCEDB_OPTIMIZE_EVERY_N_WRITES=0` disables it; it never runs while a write holds
  `VECTOR_DB_LOCK`; a raised error is logged and the write still succeeds.
- If G8 lands: a new collection gets the `id` index; an existing collection without one gets it on
  the first write only; a failed build is logged and the write succeeds.

### Integration tests

- A small multi-document dataset ingested with the chosen configuration completes, produces the
  same node and edge counts as the current default within a stated tolerance, and leaves the
  LanceDB tables with far fewer data files than one per chunk.

### Manual verification steps

1. Run experiment 0 (`uv run scripts/benchmarks/lancedb_store_bench.py ...`) and record the table
   and the G12 selection.
2. Create `fr0026-sample` by the G3 rule (a new dataset; never the incident dataset).
3. For each stack configuration, restart the stack on the same image, run cognify with that
   configuration in the background, and log every 5 minutes: `completed`, chunks in the last 5
   minutes (extraction task starts in `docker logs`), `docker stats` memory, `OOMKilled`, SIGKILL
   count. The FR-0025 evidence loop (Step 11 of its runbook) is the template.
4. After each run, count LanceDB data files and versions per table under
   `~/.cognee/team-local/system/databases/<owner>/<dataset>.lance.db/*.lance/{data,_versions}`.
5. Final confirmation run with `KUZU_BUFFER_POOL_SIZE=2147483648` (G9).
6. Record every result in a table in this FR, and the recommendation.

The stack runs need the team stack (container `cognee-team`, port 8000, `~/.cognee/team-local`)
to themselves: no other session restarts it or runs heavy test suites during a timed run.

---

## Open Questions

| Question                                                                                                              | Best guess / status                                                                                                                                                                                        |
| --------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Is the slowdown the per-call lookup / `merge_insert` cost growing with table size, the fragment count, or the lock? | Experiment 0 separates them (G2)                                                                                                                                                                           |
| Does a larger chunk batch with `gliner_batch_size=1` keep memory flat?                                              | Expected yes; experiment 0 (RSS) and experiment 1 (`docker stats`)                                                                                                                                       |
| What chunk batch should sequential mode default to?                                                                   | **Answered:** 16 (G5; run I measured 36% faster than N=1 on the clean sample, about 1 GiB more peak memory).                                                                                         |
| What optimize interval K?                                                                                             | **Superseded:** the fork's `optimize(K)` maintenance was retired by the `v1.6.11` sync; upstream compaction owns fragments and versions. The open issue is when a long indexing run triggers it. |
| Does compaction's peak RSS stay acceptable at corpus scale?                                                           | Experiment 0 shows +200 to 300 MiB; at one row per write it was still rising at 30,000 rows. Stack run (G4 memory bar) decides                                                                             |
| Does the memory creep plateau, and does a 2 GiB `KUZU_BUFFER_POOL_SIZE` change it?                                  | Final stack run (G9)                                                                                                                                                                                       |
| Runtime, model and transport of the second laptop                                                                     | Moved to FR-0028                                                                                                                                                                                           |
| Should an interrupted run keep the finished chunks of the document in progress?                                       | Owned by FR-0027; out of scope here                                                                                                                                                                        |

### Related gaps (found during FR-0025; owned by [FR-0027](FR-0027-cognify-run-lifecycle-recovery-and-cancellation.md), listed so they are not lost)

1. Startup recovery runs before the API answers `/health`. On a large graph it took about 3.5
   minutes (2026-11-24) and about 2 minutes (2026-11-25), so `cognee_team.py up` can report
   "unhealthy" for a stack that comes up fine.
2. Recovery only runs at startup and skips runs younger than one hour (default 3600 s). A worker
   killed and respawned inside a live container leaves its run `STARTED` with nothing running;
   the `stalled` hint reports it but nothing recovers it.
3. There is no way to cancel a running pipeline except a restart, and a restart discards the
   in-progress document's work.
4. Three tests pass alone but fail in a wide run (`test_exception_telemetry.py` x2,
   `test_graph_provenance_delete_routing.py` x1); the cause was not found.

---

## Experiment 0 results (2026-11-27)

`scripts/benchmarks/lancedb_store_bench.py`, local `LanceDBAdapter`, mock 384-wide embedder,
30% of each write overwriting existing ids, one table, macOS Apple Silicon, one run per cell (no
repeats, so differences under about 10% are noise). `call ms` is the median of one window of
writes at the checkpoint (lookup + merge + lock wait); `amortized ms` is the running mean per
write including the time spent in `optimize()`. "Prune" means `optimize(cleanup_older_than=0)`,
the best case for pruning (the production window is about 1 hour, see below). Subprocess mode was
not measured (the benchmark runs the local adapter; the subprocess adds only an IPC hop per call).

**Cause confirmed.** With no maintenance every write adds a table version and a data file, and the
per-call cost grows with them, in both the `belongs_to_set` lookup and the `merge_insert`. At one
row per write the cost grew linearly with the table: 166 ms at 1,000 rows, 480 ms at 3,000 rows
(files 4,312, versions 4,314). Plain at one row per write was not run to 30,000 rows (it projects
to about 4.8 s per call there, about a day for the run); the 3,000-row point stands for it.

Per-call store time at 30,000 rows (`call ms`; amortized in brackets), peak RSS in MiB:

| Variant                                   | write 1                    | write 8     | write 32    | peak RSS (w1 / w8 / w32) |
| ----------------------------------------- | -------------------------- | ----------- | ----------- | ------------------------ |
| plain (today)                             | about 4,800 (extrapolated) | 940 (490)   | 254 (149)   | n/a / 578 / 450          |
| prune every 20 writes                     | 15.0 (18.2)                | 16.6 (20.7) | 18.3 (22.9) | 781 / 743 / 717          |
| prune every 100 writes                    | 20.4 (20.5)                | 22.8 (24.3) | 27.5 (27.7) | 753 / 564 / 656          |
| `id` index + prune every 20             | 12.9 (18.6)                | 17.2 (22.3) | 19.0 (24.8) | 704 / 606 / 685          |
| `id` index + compact every 20, no prune | n/a                        | 22.2 (49.7) | 21.1 (32.8) | n/a / 530 / 553          |

Compaction without pruning, one row per write, 10,000 rows (`call ms`, amortized): 13.9 (19.4) at
1,000 rows, 16.4 (30.5) at 3,000, 27.8 (71.0) at 10,000. Files 15,021, versions 15,738 at the end
(`id` index variant: 27.9 (88.1), 15,735 files). With pruning the same run holds 16 files and 17
versions and stays at 13 to 15 ms.

What the numbers say:

- **Compaction is the fix.** `optimize()` every 20 writes cuts per-call time at 30,000 rows from
  254 to 940 ms (and about 4.8 s at one row per write) down to 15 to 18 ms: a 93% to 99.7% cut,
  far above the 30% bar. The lookup falls to 4 to 6 ms and the merge to 9 to 11 ms.
- **Pruning is needed with it.** Without pruning, the version and file count keeps growing (15,000
  files after 10,000 writes) and the amortized cost of compaction itself rises (19 → 71 ms).
  With pruning it stays flat and the table stays at a few dozen files.
- **K = 20 beats K = 100.** K = 100 is 36% to 50% slower per call at 30,000 rows, so it is not
  within 10% of the best tested K. K = 20 is the largest tested K within 10% of the best. Smaller K
  was not tested; the trend is flat enough (13 vs 15 ms) that it is not worth chasing.
- **The `id` index does not pass.** At one row per write it saves 14% per call and its amortized
  cost is the same or worse at all write sizes; at 8 and 32 rows it is within noise. Below the 30%
  bar, so G8 is **not adopted** (no create-index operation across the subprocess boundary).
- **Write size matters per row, not per chunk.** With compaction, amortized cost per row falls
  from 18 ms (one row per write) to 2.6 ms (8) to 0.7 ms (32). A chunk writes a handful of rows to
  each of about six tables, so the store step with compaction is roughly 0.1 to 0.2 s per chunk,
  far inside the G4 bar of 2 s. G12 adopts a lever only when it is needed: the default chunk batch
  stays 1 and **G5 is not adopted** in this change (an explicit chunk batch under `sequential`
  stays rejected, as FR-0025 left it). Experiment 1 on the stack confirms or overturns this.
- **Pruning window.** The benchmark's zero-second window is the best case; the unpruned run is the
  worst case. Real writes in sequential mode arrive every 2 to 8 s per table, so a 1-hour window
  (G7) holds roughly 450 to 1,800 versions per table, between the two cases and near the cheap end
  (the unpruned run was at 16 to 19 ms per call with 4,700 versions).

**G12 RSS clause not met literally — ACCEPTED by the human (2026-11-29).** Compaction raises peak RSS in the
benchmark process: prune every 20 vs. plain is +29% at 8 rows per write (743 vs 578 MiB) and +59%
at 32 (717 vs 450), against the 10% limit. I adopted it anyway, on this reading, which the human accepted:

- the limit compares against a baseline that is slow because it skips the work, and the baseline
  itself grows with rows (435, 490, 578 MiB at 1k, 10k, 30k rows, 8 per write) while the pruned
  variants level off at 10,000 rows for writes of 8 and 32 (743, 743; 717, 717);
- the absolute rise is 200 to 300 MiB, against the stack-level bar in G4 (memory within 1 GiB of
  its 20-minute level), which is the measurement that decides;
- **unsettled:** at one row per write the pruned variant was still rising between 10,000 and
  30,000 rows (677 → 781 MiB), so a plateau is not shown there. The G4 memory check on the stack
  run decides it, and `LANCEDB_OPTIMIZE_EVERY_N_WRITES=0` turns compaction off.
- **Stack result (runs D and D2, 300 s window):** memory +0.5 to +0.8 GiB and +0.3 to +0.7 GiB over
  the 20-minute level at the end of `report`, inside the G4 bar; at the end of the run +1.4 and
  +1.07 GiB, slightly over it, bounded, no OOM kill. The human accepted the deviation with these
  figures known.

Selected: compaction every K = 20 writes per table with pruning (1-hour window). Not selected:
`id` index (G8), default chunk batch change (G5). The raw numbers are in the session scratch
files; the table above is the record.

### Implementation status (2026-11-27)

> **Historical snapshot, partly superseded (2026-12-03).** The periodic-maintenance items below
> (per-collection write counter, `LANCEDB_OPTIMIZE_*`, the `optimize(cleanup_older_than)` wire
> format and their two test files) landed in PR #16 but were **retired by the `v1.6.11` sync**
> (FR-0029); the shipped code uses upstream's `cognee_db_workers/lancedb_compaction.py`. The
> `COGNEE_STEP_TIMING` work and the G5 chunk-batch result are still current. Keep the paragraphs
> below as the record of what the pre-sync image did.

Done, unit-tested, not committed:

- `LanceDBAdapter`: per-collection write counter; `optimize(cleanup_older_than=...)` every K writes
  in `create_data_points` and `upsert_raw_vectors`, under `VECTOR_DB_LOCK`; failures logged with
  the traceback and never raised (G6, G7, G11). The other write paths (`update_payload`, tag
  removal, deletes) are not counted.
- Settings `LANCEDB_OPTIMIZE_EVERY_N_WRITES` (20; 0 = off) and
  `LANCEDB_OPTIMIZE_CLEANUP_OLDER_THAN_SECONDS` (3600; 0 = LanceDB's 7-day default) in
  `VectorConfig`, `.env.template`, and passed through the team compose.
- The subprocess `optimize` operation carries the retention window; `delete_unverified` is never
  set.
- Tests: `test_lancedb_table_maintenance.py` (default pinned, env, per-table counters, lock held,
  failure, real compaction keeps the fragment count small) and
  `test_lancedb_subprocess_optimize.py`. The 93 vector unit tests pass.
- Team guide and divergence register updated.

Also added, opt-in and off by default: `COGNEE_STEP_TIMING=true` makes each `add_data_points` call
log one `add_data_points timing` line with the milliseconds of each stage (graph nodes/edges, vector
nodes/edges, provenance, edge evidence) and of the LanceDB steps inside it (embed, lock wait,
lookup, merge, optimize). Code: `cognee/shared/step_timing.py`, `add_data_points.py`,
`LanceDBAdapter.create_data_points`; passed through the team compose.

Stack runs A, B and C are done (next sections). Not done: any chunk-batch comparison, held for
the human because both runs missed the G4 pass bar (G12). The `fr0026-sample`
selection script is `scripts/benchmarks/fr0026_select_sample.py`; its output (seed, ids, paths) is
`scripts/benchmarks/results/fr0026_sample_selection.json`.

Observed, out of scope: `create_data_points` on a table that does not exist yet takes
`VECTOR_DB_LOCK` and then calls `create_collection`, which takes it again, so it would deadlock
(`asyncio.Lock` is not reentrant). Cognee creates the index first, so the normal path never hits
it; the new tests create the collection first for that reason. Five other unit tests fail in this
shell (`test_cognify_single_logical_run.py` x2, `test_contradiction_detection_wiring.py` x2: the
extractor resolves to GLiNER with no LLM key here; `test_llm_payment_required.py` x1, which also
fails alone). None touches LanceDB; they were not compared against a clean checkout.

### Stack run A results (2026-11-28): the G4 pass bar is NOT met

Setup: image `cognee-team:dev` built from this checkout (the previous image is tagged
`cognee-team:pre-fr0026`); team stack restarted on it with the three usual source mounts;
`fr0026-sample` (id `df2956f2-535f-5ef6-aaf0-e42f07425fa0`) created by
`scripts/benchmarks/fr0026_select_sample.py` (seed 20261127): `report` (the 860,727-byte
`report.html`, 981 chunks) plus 49 documents, 17 small / 16 medium / 16 large by tercile of
`dataSize`, 400,698 bytes. The first draw named six source files that no longer exist (removed
worktrees), so the script now keeps only files the container can read before it samples.
Configuration: `processing_mode=sequential`, compaction every 20 writes, 1-hour pruning window,
`KUZU_BUFFER_POOL_SIZE` at its default (32 GiB). GLiNER extractor (no LLM key). The run completed:
50 of 50 documents, 1,259 chunks, 81 minutes, no OOM kill, no restarts, no SIGKILL.

Per-chunk times come from the container log (`Coroutine task started/completed` lines for
`add_data_points` and the extraction task; the pipeline is serial, so the pairs are exact).

| Chunks of `report` | Store step (`add_data_points`) | Cycle (extraction start to next) |
| -------------------- | -------------------------------- | -------------------------------- |
| 0-100                | 1.34 s                           | 2.45 s                           |
| 440-540              | 1.75 s                           | 2.99 s                           |
| 881-981 (last 100)   | 2.18 s                           | 3.68 s                           |

| G4 measure                                               | Result                                                                 | Bar           | Verdict                   |
| -------------------------------------------------------- | ---------------------------------------------------------------------- | ------------- | ------------------------- |
| Cycle growth, first 100 to last 100 chunks of `report` | +50% (2.45 s to 3.68 s)                                                | <= 25%        | **fail**            |
| Store step at the end                                    | 2.18 s                                                                 | <= 2 s        | **fail** (narrowly) |
| Container memory vs its 20-minute level                  | 5.28 GiB at 20 min, 7.3 GiB at the end of `report` and after the run | within +1 GiB | **fail**            |

Over the whole sample the store step went from 1.34 s (first 100 chunks) to 3.04 s (last 100),
and the cycle to 7.5 s; the last chunks belong to many small documents, and every document pays a
schema-preparation pass, so those two figures are not a clean growth measure.

What the run shows, and what it does not:

- **The fragment problem is fixed.** After 660 chunks the tables held 1 to 9 fragments each (the
  incident had about 2,000), while `_versions` kept growing to about 1,000 to 1,200 per table.
  Version pruning started on schedule one hour in and brought the counts down (for example
  `DocumentChunk` 1,223 versions at +60 min, 1,031 at +70, 955 at the end). So maintenance does
  what experiment 0 predicted for LanceDB.
- **LanceDB is not where the time goes.** The store step is 1.3 s at chunk zero, when every table
  is tiny, against 13 to 19 ms per write in experiment 0. Per 60 seconds the main API process used
  about 254 to 261 CPU-seconds (GLiNER and fastembed, about four cores); the graph worker used 9
  to 10 and the LanceDB worker 8 to 10.
- **The macOS bind mount is slow for LanceDB.** The same benchmark run inside the container
  (`opt20`, 8 rows per write, 3,000 rows) measured 19 to 24 ms per write on the container's own
  disk and 64 to 78 ms on the bind mount that holds `~/.cognee/team-local` (about 3 to 4 times),
  while the extraction was running. With six tables written per chunk that is a real part of the
  1.3 s, and it is the only per-write cost shown to differ between the setups. It is not shown to
  explain the growth.
- **Memory growth is in the workers, not the API process.** The API process stayed at about
  2.8 GB. The graph (Ladybug) worker grew from 1.2 GB (at +25 min) to 2.0 GB (at +65 min) and the
  LanceDB worker from 1.0 to 1.4 GB. A buffer pool that grows toward its 32 GiB cap is the
  designed behaviour, and is exactly what the 2 GiB run (G9) is meant to test; it has not been run.
- **Disk.** The sample's LanceDB directory was 1,014 MiB for 400 KB of source text, 5,512 data
  files not yet pruned at the end: retained versions cost disk until the one-hour window passes.
- **Not isolated:** what makes the store step grow from 1.34 s to 2.18 s on `report`. Table size,
  version count, graph size, chunk content (later chunks may have more entities) and bind-mount
  I/O are all candidates. No per-step timing exists inside `add_data_points` yet.

Under G12 this stops the session for the human: run A missed the G4 bar. The next steps that
followed run A are reconciled in the section "Next steps (reconciled after run C)" below.

### Stack run B (2026-11-28): the 2 GiB buffer pool does not fix it

Same as run A except `KUZU_BUFFER_POOL_SIZE=2147483648` (confirmed inside the container), the
stack restarted fresh first, and the sample's memory cleared with `forget(dataset=fr0026-sample, memoryOnly=true)` before cognify (50 raw rows kept, tables at 0 rows). One difference favours
run A slightly: the cleared tables still carried run A's version history (about 1,400 versions
each) until compaction pruned it. Completed 22:23 UTC, 101 minutes (run A: 81), 1,259 chunks, no
OOM kill, no restarts.

| Measure (`report`, first 100 vs last 100 chunks) | Run A (32 GiB pool)             | Run B (2 GiB pool)      | Bar               |
| -------------------------------------------------- | ------------------------------- | ----------------------- | ----------------- |
| Store step                                         | 1.34 s to 2.18 s (+63%)         | 1.67 s to 2.58 s (+54%) | <= 2 s at the end |
| Cycle                                              | 2.45 s to 3.68 s (+50%)         | 2.66 s to 4.37 s (+64%) | <= +25%           |
| Container memory, 20 min to end of `report`      | 5.28 to 7.3 GiB (+2.0)          | 5.45 to 6.8 GiB (+1.35) | within +1 GiB     |
| Container memory, end of run                       | 7.3 GiB                         | 6.55 GiB                |                   |
| Graph worker / LanceDB worker size at the end      | about 2.0 / 1.4 GB (at +65 min) | 2.3 / 1.5 GB            |                   |

- **Both runs fail G4 on every measure.** The 2 GiB pool saves about 0.7 GiB of container memory
  and does not stop the slowdown: cycle growth is the same size (and the whole run took 20
  minutes longer). The graph worker is not smaller (2.3 GB), so the pool is not what holds its
  memory.
- **Memory is not unbounded.** In both runs it rose quickly for the first 15 minutes (to about
  5.9 GiB) and then crept up to about 6.5 to 7.5 GiB and stayed there, including through 50
  small documents. The G4 clause ("within 1 GiB of the 20-minute level") fails because of that
  slow climb, not because of a runaway. It does leave the 11.67 GiB limit with about 4 GiB spare.
- **Per-chunk slowdown is the same in both runs**, so the buffer pool is not its cause. Remaining
  candidates are unchanged: table and graph size, chunk content, bind-mount I/O, and version
  count. `report.html` chunks late in the file may simply carry more entities; no per-step timing
  exists yet to say.
- Disk after run B: 853 MiB of LanceDB for the sample (fragments 4 to 20 per table, versions
  2,572 to 3,103 including run A's history) and 112 MiB for the graph.
- **G9 outcome:** 2 GiB is not clean enough to become the team default (no speed gain, slower
  run, memory still climbs). The default stays 32 GiB; the pass-through setting remains.

### Stack run C (2026-11-28/29): per-step timing; the growth is in the stores, not the payload

Same sample and defaults as run A (32 GiB pool, compaction every 20 writes, 1-hour window), fresh
tables (dataset deleted and re-added), `COGNEE_STEP_TIMING=true`. **Stopped by hand at 96 minutes**
(5 of 50 documents done, 1,170 chunks timed) once the question was answered; it was not on track to
finish in a useful time. The host was busy (load average 16 to 21, the Docker VM at about 410% CPU,
Microsoft Defender at about 120%), so absolute times are worse than run A's and only the shape is
used. Mean milliseconds per store call, by chunk window of the whole run:

| Window   | Store total | graph nodes | graph edges | vector nodes | vector edges | LanceDB optimize |
| -------- | ----------- | ----------- | ----------- | ------------ | ------------ | ---------------- |
| 0-100    | 1,760       | 90          | 163         | 905          | 567          | 42               |
| 440-540  | 1,820       | 136         | 320         | 784          | 557          | 131              |
| 881-981  | 3,300       | 287         | 728         | 1,393        | 806          | 646              |
| 981-1081 | 5,320       | 483         | 1,155       | 2,498        | 1,100        | 1,376            |

- **Not the payload.** Nodes and edges per chunk stay flat (about 14 to 18 and 19 to 25), embedding
  stays near 0.9 s, and the LanceDB id lookup and merge only go from about 0.4 to 0.6 s. What
  grows is the work done against the stores.
- **Graph writes slow too (5 to 7 times)**, so the cause is not only LanceDB table state. The
  compaction call is the fastest-growing item (about 30 times); with a 1-hour window each table
  held about 750 versions (an hour of writes), which is what compaction pays for.
- **Cycle** went from 3.2 s to 9.4 s per chunk; the G4 bar fails by a wider margin than in run A.
- Not separated by this run: store growth versus host contention (Defender and the VM share the
  bind mount). Memory stayed bounded (5.4 to 6.1 GiB); no OOM kill or restart.

### Stack run D (2026-11-29): a 300 s retention window meets the G4 bar

As run C (timing on, 32 GiB pool, compaction every 20 writes, fresh tables, sequential) with one
change: `LANCEDB_OPTIMIZE_CLEANUP_OLDER_THAN_SECONDS=300`. Completed: 50 of 50 documents, 1,259
chunks, **76 minutes** (run A 81, B 101), no OOM kill, no restart, no SIGKILL. Same host, same
busy conditions as run C.

| G4 measure                                         | Run D                                                        | Bar           | Verdict                                    |
| -------------------------------------------------- | ------------------------------------------------------------ | ------------- | ------------------------------------------ |
| Cycle, first 100 vs last 100 chunks of `report`  | 2.72 s to 2.54 s (-7%)                                       | <= +25%       | pass                                       |
| Store step at the end of `report`                | 1.49 s (first 100: 1.46 s)                                   | <= 2 s        | pass                                       |
| Container memory vs its 20-minute level (5.52 GiB) | about 6.0 to 6.3 GiB at the end of `report` (+0.5 to +0.8) | within +1 GiB | pass                                       |
| Memory at the end of the run                       | 6.93 GiB (+1.4)                                              |               | above the bar, but after 50 more documents |

Run C against run D, mean milliseconds per store call:

| Window                 | Store (C / D) | graph edges (C / D) | vector nodes (C / D) | optimize (C / D) |
| ---------------------- | ------------- | ------------------- | -------------------- | ---------------- |
| last 100 of `report` | 3,300 / 1,480 | 728 / 416           | 1,393 / 533          | 646 / 73         |
| chunks 981-1081        | 5,320 / 1,566 | 1,155 / 397         | 2,498 / 596          | 1,376 / 107      |

- **Cause established for the main slowdown:** table versions. With a 1-hour window each table held
  about 750 versions; with 300 s about 85 to 130, and the per-write cost stayed flat. Compaction
  alone (runs A to C) removed the fragments but left the version history, which is what grew.
  The graph writes improved as well, so part of their growth was shared host or mount load that
  the smaller write volume eased; the data does not separate that.
- **One unexplained dip.** Between about minute 25 and 40 (chunks 440 to 540) throughput halved
  (store 3.3 s, cycle 5.6 s, every step about 2 to 3 times slower), then recovered by itself and
  stayed flat. The host was busy (load average 15 to 19, Defender active) but no host data was
  recorded at the time, so this is not attributed. Run D2 repeated the run with the host load
  sampled once a minute (next section).
- Whole-run end figures (store 1.78 s, cycle 3.98 s over the last 100 chunks) include many small
  documents that each pay a schema pass, so they are not a growth measure.

### Stack run D2 (2026-11-29): the repeat meets the speed bar; the dip did not recur

Run D's configuration again (300 s window, timing on, fresh tables), with host load and container
CPU sampled once a minute. Completed: 50 of 50 documents, 1,259 chunks, **55 minutes** (run D: 76;
same configuration, so identical runs vary by about 40% on this host), no OOM kill or restart.

| G4 measure                                        | Run D2                                                 | Bar           | Verdict        |
| ------------------------------------------------- | ------------------------------------------------------ | ------------- | -------------- |
| Cycle, first 100 vs last 100 chunks of `report` | 1.95 s to 2.44 s (+25%)                                | <= +25%       | on the line    |
| Store step at the end of `report`               | 1.06 s to 1.44 s                                       | <= 2 s        | pass           |
| Memory vs its 20-minute level (6.01 GiB)          | 6.3 to 6.7 GiB at the end of `report` (+0.3 to +0.7) | within +1 GiB | pass           |
| Memory at the end of the run                      | 7.08 GiB (+1.07)                                       |               | slightly above |

- **The dip did not recur.** Throughput fell steadily from 154 to 128 stores per five minutes over
  the first 35 minutes, with no halving, while the host load average sat at 12 to 16 throughout.
  Run D's dip stays unexplained: one occurrence in two runs, no host data for it.
- **Versions stayed small** (about 80 to 130 per table), as in run D.
- **A smaller residual growth remains and it is on the graph side.** Store step +36% over `report`
  (1.06 s to 1.44 s): graph nodes 54 to 144 ms and graph edges 131 to 428 ms (about 3 times), while
  vector nodes stay flat at about 500 ms and embedding at about 0.5 s. Run D showed the same
  pattern (edges 131 to 416 ms).

### Stack run E (2026-11-29): graph and vector files on Docker volumes

Run D's configuration (300 s window, timing on, sequential, same 50-document sample) with
`/cognee-storage/system` and `/cognee-storage/data` on Docker named volumes (ext4 inside the
Docker VM) instead of the macOS bind mount. A separate throwaway database (fresh volume, new
API key kept out of the keyring), the live stack stopped for the run (its data stayed on the bind
mount, untouched). Completed: 50 of 50 documents, 1,259 chunks, **45 minutes** (D2 55, D 76,
A 81), no OOM kill or restart. Host load average was 15 to 32 during the run, higher than for D2.

| Measure (`report`, first 100 vs last 100 chunks) | Run D2 (bind mount)     | Run E (volume)                   | Bar               |
| -------------------------------------------------- | ----------------------- | -------------------------------- | ----------------- |
| Store step                                         | 1.06 s to 1.44 s (+36%) | 0.85 s to 1.02 s (+20%)          | <= 2 s at the end |
| Cycle                                              | 1.95 s to 2.44 s (+25%) | 1.65 s to 2.03 s (+23%)          | <= +25%           |
| Graph edges (ms per call)                          | 131 to 428 (3.3 times)  | 89 to 253 (2.8 times)            |                   |
| Memory, 20 min to end of `report`                | 6.01 to 6.3-6.7 GiB     | 6.17 to about 6.4-6.5 GiB (+0.3) | within +1 GiB     |
| Memory at the end of the run                       | 7.08 GiB                | 6.43 GiB                         |                   |

- **The volume is faster by a constant factor (about 20 to 40%), not a different shape.** Every
  step is lower in absolute terms, the whole run is 10 minutes shorter than D2, and it meets all
  three G4 measures with some margin.
- **The residual graph-side growth is not caused by the bind mount.** Graph edges still grow about
  2.8 times over `report` on the volume (3.3 times on the bind mount), and vector writes stay flat.
  What grows is the graph store itself (Ladybug), as its size increases; the mount only scales
  the numbers.
- Memory ended 0.65 GiB lower than D2.

### Next steps (reconciled after run E)

1. ~~2 GiB pool (G9).~~ Done, run B: no effect, default stays 32 GiB.
2. ~~Per-step timing.~~ Done, run C.
3. ~~Shorter retention window.~~ Done, runs D and D2; **default now 300 s (human decision,
   2026-11-29)** in config, compose, `.env.template`, the guide and the pinned-default test.
4. ~~Repeat to check the dip.~~ Done, run D2: no recurrence, still unexplained.
5. ~~Docker volume comparison.~~ Done, run E: faster by a constant factor, same growth shape.
   Moving the live team stack's storage to Docker volumes would give about 20 to 40% faster
   cognify but the data would then live inside Docker's VM disk, not in a Mac folder (harder to
   inspect or back up from the host, and `cognee_team.py up` would need to learn it).
   **Decision (human, 2026-11-30): stay on the bind mount for now.** Revisit only if the full-corpus
   run (item 7) is too slow on the bind mount.
6. **Graph-side residual (about 3 times on graph edges over a 1,000-chunk document):** the only
   unexplained growth left. Candidates: Ladybug checkpoint or WAL behaviour, relationship-table
   layout. Worth a Ladybug-side experiment only if a full-corpus run (6,455 documents) still
   regrows; none of the 1,259-chunk runs reproduces the original 10 to 25 s per chunk.
7. **Full-corpus confirmation run** with the shipped defaults (300 s window, bind mount) is the
   last open item of the original goal; it would take many hours (A to E took 45 to 101 minutes
   for 1,259 chunks, and the corpus, 54 MB against the sample's 1.3 MB, is about 40 times larger by bytes).
   **Decision (human, 2026-11-30): run it as the real ingestion on the live stack**, with
   `COGNEE_STEP_TIMING=true` and the 5-minute monitor, not as a separate throwaway run.
   Separate human decision the same day, outside this FR's measurements: the web UI is now part of
   the standard `up` (`--no-ui` opts out), using the fork UI image built from `cognee-frontend`.
8. Still the human's: decide any chunk-batch comparison. (The G12 RSS deviation was accepted and
   the Grill-me outcome confirmed, both 2026-11-29.) **Done 2026-12-01, see runs F and G below.**

### Stack runs F and G (2026-12-01): chunk batch N=16 is faster in the store step but fails

Setup: rebuilt image with the ingest-fan-out fix and the sequential chunk-batch rule
(`COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH`, default 1), 50-document `fr0026-sample` (49 files, 400,698
bytes; the "1.3 MB" figure above was wrong), `memoryOnly` forget before each run, back to back.

|                       | F: N=1                | G: N=16                                                  |
| --------------------- | --------------------- | -------------------------------------------------------- |
| Outcome               | COMPLETED, 65.5 min   | **ERRORED after 14 min** (0 of 50 items completed) |
| Storage calls         | 1,259 (one per chunk) | 36 good calls, about 300 chunks                          |
| Mean store step       | 1.68 s per chunk      | 8.3 s per call, about 1.0 s per chunk                    |
| Store cost per node   | 102 ms                | 65 ms (-36%)                                             |
| Whole cycle per chunk | about 3.1 s           | about 2.6 s (-16%)                                       |
| Memory                | 4.3 to 6.3 GiB        | 6.0 to 6.4 GiB                                           |

- **Failure:** `Buffer manager exception: Maximum database size of 34359738368 bytes has been reached` raised by the Ladybug write inside `add_data_points` (`DEFAULT_KUZU_MAX_DB_SIZE`, 32 GiB).
  The graph file itself is 101 MB, so this is address-space accounting inside Ladybug, not data
  volume. It did not appear in 1,259 chunk-sized writes (F) or in any earlier run. The cause is not
  yet established (per-row cost is lower at N=16, so it is not a quadratic query; a cumulative leak in
  the buffer manager is the working guess). The stack needed a container restart to clear it.
- **Pass bar not met** on both counts: cycle only 16% lower (bar: 30%), and the run ended BROKEN.
  The extraction floor is about 1.5 s per chunk in both runs (GLiNER on CPU plus fastembed), so
  storage batching cannot get the cycle under about 2.5 s.
- ~~Decision: stays 1~~ and ~~120 to 140 hours~~: **both superseded by the correction below.**

### Correction and runs H and I (2026-12-01): the G failure was an upstream Ladybug bug; N=16 adopted

**Run G's cause.** Ladybug 0.19.0 (pinned in `pyproject.toml`) charged every `CHECKPOINT` about
9 MiB of the `max_db_size` budget for the life of the open database (LadybugDB#924). The adapter
checkpoints after every graph write, so about 3,600 checkpoints exhaust 32 GiB:

- Run F made about 2,500 checkpoints on the same open database, and run G finished off the budget.
- N=16 did not cause it. At N=1 a full-corpus run would have failed the same way within about the
  first 1,800 chunks.
- Upstream fixed it in `2b0eac807` (2026-11-12, ladybug 0.22.3 and `max_db_size` 128 GiB).
- The fork, frozen at `b32d8afc5` (2026-10-01), lacked the fix. It is now backported, together
  with the chunker fix `2ab510cf3`. See "Upstream backports" in `docs/divergence-register.md`.

**The sample was contaminated.** Four of the 50 `fr0026-sample` files are `.html`/`.txt` from
`.local-cache`; the current ignore rules exclude them.

- `locust/webui/dist/report.html` alone is 487,684 of the sample's 606,428 tokens and most of its
  1,259 chunks.
- Its minified HTML tokenizes at about 1.8 bytes per token, which is why the earlier bytes-to-chunks
  estimate was about 5 times too high.

**Runs H and I** ran on a clean sample: `fr0026-clean-sample`, 50 prose files (603,296 bytes,
size-stratified, seed 20261201) drawn from the current discovery list, giving 416 chunks. The
image had the two backports, ladybug 0.22.3 and `KUZU_MAX_DB_SIZE` 128 GiB. The runs were back
to back, with a `memoryOnly` forget between them.

|                                        | H: N=1                    | I: N=16                                                      |
| -------------------------------------- | ------------------------- | ------------------------------------------------------------ |
| Cognify wall time (`pipeline_runs`)  | 1,661 s                   | 1,057 s (**-36%**)                                     |
| Steady span, first to last store call  | 1,505 s, 3.6 s per chunk  | 1,023 s, 2.5 s per chunk (-32%)                              |
| Storage calls                          | 416                       | 62                                                           |
| Store cost per written node            | 89 ms                     | 74 ms                                                        |
| Peak container memory                  | 4.14 GiB                  | 5.21 GiB (+1.07 GiB)                                         |
| Ladybug "Maximum database size" errors | 0                         | 0                                                            |
| Output                                 | 416 chunks, 416 summaries | 416 chunks, 416 summaries; graph 3,894 nodes and 8,795 edges |

- **Pass bar met:** the cycle is at least 30% lower, memory is within 1.5 GiB of N=1 and under
  10 GiB, and there was no OOM, restart or BROKEN verdict.
- **Decision:** the default of `COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH` is now **16**. It is set in
  the code, the compose pass-through, `.env.template`, the guide and the help texts. 1 restores
  one write per chunk.
- **Corrected full-corpus estimate:**
  - The corpus is 6,306 prose files, 52.0 MB.
  - At the clean sample's 1,450 bytes per chunk that is about 36,000 chunks, roughly **25 hours at
    N=16** (36 hours at N=1).
  - Two folders hold 68% of the bytes: `ProjectMeta` (17.6 MB) and the third-party
    `OPENSRC/awesome-copilot` (17.6 MB).
- **Per-chunk speed has not degraded since October.** The nine earlier datasets were built with the
  same keyless pipeline (384-dimension fastembed vectors, GLiNER summaries). `cloudreach-IR-contracts`
  did 1,295 chunks in 58 minutes (2.7 s per chunk, parallel mode, 2026-10-07). The corpus is about
  16 times their combined size.

### Full-corpus run (2026-12-01/02): stopped; blocked on upstream COG-6773

The 25-hour estimate above assumed a constant store cost per chunk. It is not constant on this code.

- **Run:** `git-repository-prose` (`01a2cec4-…`, 5,756 documents), N=16, ladybug 0.22.3. Started
  2026-12-01 20:40 UTC, stopped by the requester on 2026-12-02 after 20.7 h, at **383 documents
  completed and 1 failed**.
- **Store time grew with the graph.** From the 887 `add_data_points timing` lines:

  | Hour (UTC)        | Documents | Median store call | `graph_edges` | `lance_lock_wait` |
  | ----------------- | --------- | ----------------- | --------------- | ------------------- |
  | 12-01 21:00-23:00 | 15-32     | 16-20 s           | 3-7 s           | 11-15 s             |
  | 12-02 08:00       | 21        | 83 s              | 60 s            | 13 s                |
  | 12-02 16:00-17:00 | 16        | 195-288 s         | 141-187 s       | 38-66 s             |

  Store work took about 52 of every 60 minutes by the end; GLiNER extraction took the rest.
  Projected remaining time: at least 23 days, and about 236 days if the trend continued.
- **Cause:** the fork's Ladybug `add_edges` runs a per-row relationship `MERGE`, whose cost grows
  with graph size. Upstream fixed it in COG-6773 (`e4cd14967` #4530, `b43c8824b` #6210), first
  released in v1.6.6. This is a third missing upstream fix, after the two backported in Track A.
- **Errors during the run:**

  - 12-01 22:19: one document failed on LanceDB "Too many concurrent writers" and was rolled back.
    Because of it the dataset status reads `DATASET_PROCESSING_ERRORED`, although processing
    continued.
  - 12-01 22:05: opening the UI "Brains" overview crashed a Ladybug worker (SIGBUS on close) and
    reported `fr0026-sample` as an invalid Lbug file. That dataset was never migrated to 0.22.3;
    the requester deleted it. The nine production datasets were unaffected.
- **Decision (requester, 2026-12-02):**

  1. Stop the run.
  2. Merge this branch.
  3. Take the upstream sync ([FR-0029](archive/FR-0029-merge-upstream-releases-into-the-fork.md),
     v1.6.6 or later).
  4. Return here for the full-corpus rerun.
- **For the rerun — answered by run J (2026-12-03), below:**

  - ~~Check whether cognify skips the 383 completed documents, or re-processes them.~~
    **Yes, it skips them.** Run J's indexing pipeline completed at 5,370 of 5,756 and the cognify
    counter opened at 386: 5,370 + 386 = 5,756. The 386 documents the stopped run had already
    extracted were skipped by both phases rather than redone. Incremental resume works. The
    earlier run's last recorded progress was 383 completed + 1 failed; confirm the 386 baseline
    from the run rows (the difference may be in-flight items), but the counters already show that
    the 5,370 indexed documents did not redo the previous work.
  - ~~Confirm that `graph_edges` stays flat across the run.~~ **Yes.** Flat to falling over 13 h
    on a 72k-node graph (2.8 s to 0.9 s median). COG-6773 is effective at full-corpus scale.
  - ~~Watch whether the LanceDB writer conflict recurs on upstream's compaction.~~ **It does not**
    — zero `Too many concurrent writers` in 13 h. But upstream's compaction did not run at all
    during the indexing phase, which is run J's main finding.
  - ~~Keep the Brains overview closed while the run is active.~~ Honoured; no worker crash from
    that path. The deleted `fr0026-sample` still logs open failures from leftover files on disk.

### Full-corpus run J (2026-12-03): COG-6773 confirmed fixed; LanceDB version growth is the new bottleneck

Setup: `git-repository-prose` (`01a2cec4-…`, 5,756 documents), post-sync image
`cognee-team:sync-v1.6.11`, sequential mode, N=16, `COGNEE_STEP_TIMING=true`, bind mount,
ladybug 0.22.3. Direct cognify (no re-add). Started 2026-12-03 03:48 UTC. The monitor returned
`BROKEN` at 08:33 after 4 h 45 m (03:48 to 08:33); the run was left going through indexing
completion and was stopped after about 43 minutes of extraction.

**The sync did its job.** `graph_edges` median ms per `add_data_points` call, by hour, on a graph
growing from 72,454 to over 76,000 nodes:

| Hour (UTC)           | 03   | 04   | 05   | 08   | 11   | 14  | 16  |
| -------------------- | ---- | ---- | ---- | ---- | ---- | --- | --- |
| `graph_edges` (ms) | 2806 | 1899 | 1303 | 1410 | 1354 | 891 | 897 |

Flat to falling over 13 hours. Before the sync the same metric grew from 0.7 s to 141-187 s per
call and projected at least 23 days to finish. Zero `Maximum database size` and zero
`Too many concurrent writers` lines in 13 hours: both earlier failure modes are gone.
**COG-6773 is effective at full-corpus scale and the blocking item of the 2026-12-01/02 run is
closed.**

**What replaced it: the vector store.** Median ms per call, by hour:

| Hour | `lance_lookup` | `lance_merge` | `lance_lock_wait` | `vector_nodes` | `total_ms` |
| ---- | ---------------- | --------------- | ------------------- | ---------------- | ------------ |
| 03   | 80               | 95              | 0                   | 2253             | 4762         |
| 07   | 3712             | 1956            | 2775                | 6354             | 8289         |
| 11   | 7462             | 3292            | 5283                | 11728            | 14084        |
| 16   | 9141             | 5280            | 7206                | 15088            | 15342        |

Throughput fell from 926 documents/hour (04:00) to 220 (16:00), a 4x decay. `graph_nodes` and
`graph_edges` are flat. At hour 16 `vector_nodes` is 15,088 of the 15,342 ms `total_ms`, about
98% of the store time; it dominates the slowdown. The step deltas overlap, so no clean
"percentage of growth" can be computed from these sums.

**Cause: LanceDB versions accumulate one per write and are never pruned.** Measured at 17:08 UTC
with 5,366 documents indexed:

| Table                          | Size   | Versions        | Written by   |
| ------------------------------ | ------ | --------------- | ------------ |
| `DocumentChunk_text`         | 2.0 GB | **5,522** | indexing run |
| `TextDocument_name`          | 1.8 GB | **5,389** | indexing run |
| `EdgeType_relationship_name` | 455 MB | 29              | cognify run  |
| `Entity_name`                | 185 MB | 18              | cognify run  |
| `TextSummary_text`           | 33 MB  | 20              | cognify run  |

Version count tracks documents indexed 1:1. `lance_lookup` and `lance_merge` grow with it, which
is the whole of the slowdown.

**Why compaction never ran.** The container log for the full 13 hours contains **zero**
occurrences of `Vector store compaction`, `Compaction failed for collection` and
`the step after the run failed`. Not a failure: there was no pass to fail. Three compounding
reasons, all in current code:

1. **Compaction only runs at the end of a completed cognify run.**
   `after_run_completed=compact_vector_store` ([cognify.py:986](../../cognee/api/v1/cognify/cognify.py)),
   awaited in [run_tasks.py:671](../../cognee/modules/pipelines/operations/run_tasks.py). That is
   the only caller of `vector_engine.compact()`. Nothing runs per write, per batch, on a timer or
   on close, so a long run never compacts while it is in flight.
2. **The indexing pipeline has no compaction hook at all.** `_run_indexing`
   ([memory_pipelines.py:160-178](../../cognee/modules/cognify/memory_pipelines.py)) builds its
   parameters from the `_SHARED_RUN_PARAMS` whitelist (lines 78-88), which does not include
   `after_run_completed`. Indexing is the longest phase and writes both runaway tables.
3. **A completed cognify pass is budget-limited, not table-limited.** `create_data_points`
   records the write in `_compaction_dirty`
   ([LanceDBAdapter.py:599](../../cognee/infrastructure/databases/vector/lancedb/LanceDBAdapter.py),
   `:815-817`) before `add_data_points`
   ([add_data_points.py:383-387](../../cognee/tasks/storage/add_data_points.py)) filters
   already-indexed chunk ids. The dirty set is per adapter instance, so in the default
   same-process chain the indexing tables are candidates for the next pass. What a pass cannot do
   is drain them: the 4-task / 1,000-version budgets are global
   ([lancedb_compaction.py:55-62](../../cognee_db_workers/lancedb_compaction.py)), and no pass is
   triggered during indexing at all.
   *Correction (2026-12-03): an earlier version of this FR said the two tables were never marked
   dirty; the mark happens before the already-indexed filter, so that was wrong. The open
   problem is the trigger and the budget, not reachability.*

Budgets are hard-coded module constants with **no env settings**
([lancedb_compaction.py:55-62](../../cognee_db_workers/lancedb_compaction.py)): 300 s retention,
and 4 compaction tasks plus 1,000 version deletions **per pass, shared across the whole store**,
handed out by a dirty-set and round-robin cursor that looks at no table's size, rows or version
count. One successful pass would remove at most 1,000 of them, and the indexing phase never
triggers a pass at all.

**Why the FR-0029 benchmark passed.** The register
([divergence-register.md:31](../../docs/divergence-register.md)) retired the fork's
`LANCEDB_OPTIMIZE_EVERY_N_WRITES` / `LANCEDB_OPTIMIZE_CLEANUP_OLDER_THAN_SECONDS` in favour of
upstream's compaction and named the `fr0026-clean-sample` benchmark as the verification. Version
counts for both datasets, measured together on 2026-12-03:

| Table                          | `fr0026-clean-sample` (benchmark) | `git-repository-prose` (run J) |
| ------------------------------ | ----------------------------------- | -------------------------------- |
| `DocumentChunk_text`         | 4                                   | 5,522                            |
| `TextDocument_name`          | 2                                   | 5,389                            |
| `Entity_name`                | 41                                  | 18                               |
| `EdgeType_relationship_name` | 47                                  | 29                               |

The benchmark was a `memoryOnly` forget plus re-cognify of 50 already-indexed documents: about 62
storage calls, extraction tables only, and it **completed**, so it got exactly one end-of-run
compaction pass. That pass is the 186 to 142 version drop recorded at the time. It exercised the
one path that works and never ran the indexing phase at scale. The observation was right; the
conclusion drawn from it ("compaction keeps up") was not, and the deployment guide and the FR-0029
benchmark row need correcting.

**Final measurement, 18:19 UTC, after indexing completed and ~43 min of extraction.** Indexing
stopped writing, so its two tables are frozen at their final counts; the four extraction tables
rose from the counts already recorded at 17:08:

| Table                          | Versions at 17:08 | Versions at 18:19 | Size   |
| ------------------------------ | ----------------- | ----------------- | ------ |
| `DocumentChunk_text`         | 5,522             | 5,522 (frozen)    | 2.0 GB |
| `TextDocument_name`          | 5,389             | 5,389 (frozen)    | 1.8 GB |
| `EdgeType_relationship_name` | 29                | **84**      | 465 MB |
| `Entity_name`                | 18                | **65**      | 190 MB |
| `EntityType_name`            | 18                | **63**      | 1.6 MB |
| `TextSummary_text`           | 20                | **65**      | 36 MB  |

**The extraction phase is worse, not better.** In that window, two extraction-completion events
were observed at 17:36:15 and 17:37:55, 100 seconds apart. If
that interval held for the 5,370 documents left to the extraction phase, completion would take
about six days; this is only a two-observation projection, not a demonstrated full-run rate. The
short sample also added about 45 versions to each extraction table through repeated chunk-batch
writes, where indexing added about one version per document. The decision not to continue
extraction on the uncompacted store was correct, and item 2 below must land before the remaining
extraction is attempted.

**Monitor signals.**

- `BROKEN` at 08:33 on the degraded rule (window mean store step above 10,000 ms for three checks
  in a row) is correct and is the finding above.
- `LanceDB versions N above 400` fired at 08:22, about five hours before the degraded rule, and was
  the only signal that named the cause. It should be a gate, not a WARN.
- **False alarm:** the first monitor invocation reported `BROKEN` at +15.4 min on "API reports the
  pipeline as stalled". Cognify runs the indexing pipeline first, so no `cognify_pipeline` item
  event occurs until indexing finishes and the FR-0025 `stalled` hint (900 s without an event) is
  true for the whole indexing phase, which here is hours. The run was healthy throughout. The UI's
  "386 of 5756 processed" was the persisted `cognify_pipeline` baseline for documents completed
  by the earlier run; it was not 386 newly processed documents during indexing. The first
  extraction events did not begin until indexing finished.

**Secondary observations.**

- `OOMKilled: true` on `cognee-team` with `RestartCount: 0` and 13 h uptime: a child process was
  cgroup-killed (limit 11.67 GiB) while the container survived. Peak observed 6.89 GiB.
  **Unresolved:** the observed peak is below the limit, so record which child was killed, when,
  and where the 6.89 GiB figure comes from (sampling window and source). Do not treat this flag
  as explained.
- The deleted `fr0026-sample` left `df2956f2-….lbug` and `.lance.db` on disk. Something reopens it
  about every five minutes, producing 21 `Unable to open database. The file is not a valid Lbug database file!` errors and a Ladybug subprocess-creation traceback at 16:47. **`forget` does not
  remove the database files.**
- All 5,353 `Pipeline item started` lines carry the same item UUID (`084012b8-…`) although distinct
  documents advance. A logging or telemetry defect, not a reprocessing loop.
- Disk: 31 GiB free; `team-local` 7.2 GiB, of which about 3.8 GiB is version garbage in two tables.

### Reconciliation and follow-ups after run J

1. ~~Full-corpus confirmation run.~~ Done, run J: COG-6773 confirmed at full-corpus scale, both
   earlier failure modes gone. The original goal of this FR's graph-side work is met.
2. ~~**Bound LanceDB version growth.**~~ Implemented. **Decision (2026-12-03):** this work stayed
   in FR-0026 and added a pipeline-level periodic hook that calls the
   existing upstream `compact_vector_store()`, plus an indexing-end flush; make the per-pass
   budgets configurable with the current defaults. Do not reintroduce the retired
   `LANCEDB_OPTIMIZE_*` API. The options considered were:
   a. Give the indexing run a compaction hook (shared `after_run_completed` or an explicit hook
   in `_run_indexing`). End-of-run only, so a 15-hour indexing phase still grows unbounded
   throughout it, but it is the cheap final flush and is part of the chosen design.
   b. Periodic maintenance during the run. The chosen path is a pipeline hook (per item/time)
   calling upstream `compact()`, not the fork's retired every-N-writes counter.
   c. Mark `DocumentChunk_text` and `TextDocument_name` dirty so a cognify pass can reach them.
   **Correction:** this is already the behavior (`LanceDBAdapter.py:599,815-817` marks before
   the already-indexed filter), so no separate change is needed.
   d. Make the per-pass budgets configurable (4 tasks and 1,000 versions are global and cannot
   drain one table of 5,500 in one pass). Chosen.
   The accepted 50-document control passed. The gap is not fork-specific; an upstream report may
   be filed separately.
3. ~~**Correct the documentation that generalised from the benchmark.**~~ Completed: the benchmark row in
   [FR-0029](archive/FR-0029-merge-upstream-releases-into-the-fork.md) is corrected here to scope
   the claim to the completed 50-document run and cite run J. The vector-store maintenance
   section of [cognee-team-local-deployment.md](../../docs/guides/cognee-team-local-deployment.md)
   is updated. If a retired knob
   is reinstated, update the register's "Fork changes retired by the v1.6.11 sync" table and
   row 31.
4. ~~**Re-run the corpus.**~~ Not required. The human's 2026-12-03 acceptance decision limits this
   FR to the reproducible 50-document clean sample; the final image passed that boundary.
5. **Monitor and lifecycle:** the LanceDB version check is complete as a BROKEN gate. The
   separate `stalled` signal follow-up (per-pipeline or indexing-aware) belongs to
   [FR-0027](FR-0027-cognify-run-lifecycle-recovery-and-cancellation.md); record run J's +15.4 min
   false `BROKEN` there as the concrete case. Run J also re-confirms FR-0027 gap 3: with no cancel
   endpoint, stopping a run means restarting the API.
6. **`forget` leaves database files behind.** A separate follow-up filed as
   [FR-0030](FR-0030-resilient-dataset-deletion-for-corrupt-graph-store.md); clean up the
   `df2956f2-…` leftovers.
7. **Constant pipeline-item UUID:** a separate logging/telemetry follow-up.
8. ~~Carried forward from the stopped run: does cognify skip already-completed documents on a
   rerun?~~ **Answered by run J: yes.** Indexing completed 5,370 and cognify opened at 386
   (5,370 + 386 = 5,756); the previously extracted documents were skipped by both phases. This
   also satisfies the open FR-0025 acceptance criterion on incremental reruns; it is ticked there
   with run J as its evidence (2026-12-03).

---

## Grill-me outcome

**Status: CONFIRMED by the human (2026-11-29).** The decisions below were made by the human in
the 2026-11-27 session (each was a choice among options with a recommendation). An implementation
session started only after the human confirmed this section; the measuring work in experiment 0
started before that. Confirmation covers G1 to G13 as written. The G12 RSS deviation was accepted
separately the same day (see "G12 RSS clause" above).

| Field                 | Value                                                                                                                                       |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Grill-me session date | 2026-11-27                                                                                                                                  |
| Run by                | John Castano (questions and recommendations drafted by Claude from a code review of the repository)                                         |
| Option chosen         | Store step only; micro-benchmark first, then stack confirmation; fixed decision rules for which levers land; experiment 3 split to FR-0028. |

### Additional requirements (binding)

- **G1 — Experiment 3 moves to FR-0028.** FR-0026 covers the store step only. FR-0028 runs after
  this FR's store-step fix.
- **G2 — Micro-benchmark first (experiment 0).** A script with no Docker grows a LanceDB table
  through the adapter in writes of 1, 8 and 32 rows and times lookup, `merge_insert` and lock wait
  separately, plain vs. compaction vs. compaction plus pruning vs. BTree index on `id`. Only the
  levers that pass G12 go to Docker stack runs.
- **G3 — Sample.** `report` (981 chunks) plus 49 other documents from `git-repository-prose`
  across size bands (small / medium / large by bytes) with a fixed random seed, copied into the
  new dataset `fr0026-sample`. The selection script, seed and data ids are recorded in this FR.
- **G4 — Pass bar.** On `report`: per-chunk cycle grows ≤25% from the first 100 to the last 100
  chunks; memory stays within 1 GiB of its level at 20 minutes; the store step takes ≤2 s per
  chunk at the end, so the 54 MB corpus projects to under about 48 h (the FR states the
  projection rule).
- **G5 — Sequential mode.** Sequential means one data item at a time and a GLiNER runtime batch
  of 1. `chunks_per_batch` defaults to the measured N and callers may set it explicitly. Explicit
  `sequential` with `data_per_batch` > 1 is still rejected. The FR-0025 tests and the guide's
  "rejected" text are updated on purpose.
- **G6 — Compaction placement.** In `LanceDBAdapter`: count writes per table and run `optimize()`
  under `VECTOR_DB_LOCK` every K writes. Setting `LANCEDB_OPTIMIZE_EVERY_N_WRITES`, 0 = off.
  Failures are logged and never raised.
- **G7 — Version pruning.** Prune only if experiment 0 shows a measurable gain, and then with a
  safety window of about 1 hour. Never `delete_unverified=True`. Otherwise keep the 7-day default.
  **Amended 2026-11-29 (human decision):** the safety window is 300 seconds, not 1 hour. Stack runs
  C, D and D2 showed the 1-hour window leaves about 750 versions per table and the slowdown
  persists; 300 s holds about 100 and meets G4.
- **G8 — Index on `id`.** A new create-index operation in the subprocess protocol. Built at table
  creation, and once on the first write to an existing table that lacks one. A failed build is
  logged and writes continue unindexed. No migration script.
- **G9 — Kuzu buffer pool.** The team compose passes `KUZU_BUFFER_POOL_SIZE` through, defaulting to
  upstream's value `34359738368` (`1 << 35`), so nothing changes unless set. **Correction found
  while implementing (2026-11-27):** the original wording said "empty by default"; an empty value
  fails `GraphConfig` integer parsing and the API would not start, so the pass-through carries
  the explicit default instead. The final stack run tests 2 GiB and records creep and any
  buffer-pool errors; 2 GiB becomes the team default only if that run is clean. The upstream
  default stays as it is.
- **G10 — Upstream.** Fork-only but upstream-ready: a self-contained commit, no fork-specific
  imports, divergence-register rows. No upstream PR in this FR.
- **G11 — Compaction default.** On by default with the measured K, in both parallel and
  sequential mode; a unit test pins the value.
- **G12 — Decision rules after experiment 0.** The session goes on without stopping. A lever
  (chunk batch N, optimize every K, `id` index, pruning) is adopted only if it cuts per-call store
  time at 30k rows by ≥30% and raises peak RSS by no more than 10%. Pick the smallest N and the
  largest K within 10% of the best. Stop for the human only if no lever passes, or the stack run
  misses the G4 pass bar.
- **G13 — Benchmark location.** Committed as `scripts/benchmarks/lancedb_store_bench.py`, run with
  `uv run`, writing to a temporary directory only.

### Requirements that replace text above

- Old experiment 3 and its acceptance criterion, user story and security notes: replaced by G1
  (moved to FR-0028).
- Old out-of-scope line "Changing FR-0025's binding rules": replaced by G5 for the
  `chunks_per_batch` part only.
- Old acceptance criterion's "[TBD - confirm the threshold at grill-me]": replaced by G4.
- Old "[TBD - confirm the available LanceDB API in the pinned version]": resolved from the code
  (see Proposed Solution, experiment 2).

### Open Questions still unresolved

- The values of N and K: set by G12 from the experiment data, not by the human.
- Whether the memory creep plateaus: answered by the G9 run.

---

## Context Handover — Memory Check

Skip: `workstream_action_item_ref` is empty and this work order is not part of a named MVP sprint.

---

## References

- [FR-0025](FR-0025-sequential-cognify-processing-low-memory.md) - sequential mode, the GLiNER
  schema-probe memory cap, the progress heartbeat, and the evidence record this FR starts from
  (Evidence record rows "Throughput degradation in sequential mode" and "15 / 30 / 60 min").
- [FR-0027](FR-0027-cognify-run-lifecycle-recovery-and-cancellation.md) - run lifecycle: recovery,
  readiness and cancel.
- [FR-0028](FR-0028-cognify-extraction-offload-to-network-llm-host.md) - extraction offload to a
  second machine (old experiment 3).
- `cognee/infrastructure/databases/vector/lancedb/LanceDBAdapter.py` - `create_data_points`,
  `merge_insert("id")`, `VECTOR_DB_LOCK`.
- `cognee/infrastructure/databases/vector/lancedb/subprocess/proxy.py` and
  `cognee_db_workers/lancedb_protocol.py` - the subprocess operations (`OP_TABLE_OPTIMIZE` exists;
  no create-index operation).
- `cognee/infrastructure/databases/graph/ladybug/adapter.py` - `DEFAULT_KUZU_BUFFER_POOL_SIZE`.
- `cognee/modules/cognify/rollback.py` - rollback deletes rows; does not use LanceDB versions.
- `docs/guides/cognee-team-local-deployment.md` - "Low-memory hosts: recover a stuck cognify and
  run it sequentially".
- `cognee/modules/cognify/recovery.py` - startup recovery (related gaps 1-3).
