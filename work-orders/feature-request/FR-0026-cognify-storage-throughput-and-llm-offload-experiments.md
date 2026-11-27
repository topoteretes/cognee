---
name: FR-0026-cognify-storage-throughput-and-llm-offload-experiments
primary: cognee/infrastructure/databases/vector/lancedb/LanceDBAdapter.py
tests: [TBD - added by the implementation; see Testing Requirements]
skills: cognee-performance, cognee-ingestion, cognee-server
status: draft
priority: High
sprint:
assignee:
completed_on:
completion_evidence:
workstream_action_item_ref:
---
# Feature Request: Measure and fix cognify storage throughput on large datasets

**ID:** FR-0026
**Status:** Draft
**Priority:** High
**Raised by:** John Castano
**Date:** 2026-11-25
**Target milestone:**
**Sprint:**
**Assignee:**

---

> ## Design not yet approved — run `/grill-me` first
>
> This FR proposes experiments and a likely change, not an approved design. Before any code
> change, the human runs the `/grill-me` skill against it and records the outcome in "Grill-me
> outcome". The experiments in this FR (measuring only, on a copy of the data) do not need that
> approval; changing sequential mode's defaults or any storage behavior does.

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
  so the count is not purely this run's chunks; experiment 1 must count from a fresh dataset.
  On disk the databases grew only about 2 MiB per minute.
- `LanceDBAdapter.create_data_points` reads the existing rows and then runs
  `merge_insert("id")` for every call, under one global lock (`VECTOR_DB_LOCK`). The adapter has
  no `optimize` / compaction and creates no scalar index (verified by search of the file).
  [TBD - not yet measured: whether the merge cost grows with table size, or whether version and
  fragment count alone slows reads.]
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

Find out, with measurements on a small copy of the data, what makes the per-chunk store step slow
and what a better default for low-memory hosts is. Then change the smallest thing that fixes it.
Three experiments, in this order, each reporting the same metrics:

1. **Chunk batch size (same machine).** FR-0025's sequential mode sets `chunks_per_batch=1`,
   which makes one tiny storage commit per chunk per table. GLiNER's memory is bounded by its
   own runtime batch (`gliner_batch_size`, set to 1 internally by sequential mode), which does
   not require a chunk batch of 1. Compare, on the same documents: sequential (1 / 1 / 1) against
   a larger chunk batch with the GLiNER batch still 1 (for example 8, 16, 32). If a larger batch
   restores throughput without raising memory, the likely change is a different chunk batch in
   sequential mode.
2. **Vector-store maintenance.** Measure the effect of LanceDB compaction (`optimize`) after N
   chunks or at the end of a document, and of a scalar index on `id`, on the same documents.
   [TBD - confirm the available LanceDB API in the pinned version.]
3. **Offload extraction to a second machine.** The operator has a second MacBook Pro running a
   local LLM reachable on the network. Run the same documents with `extractor="llm"` pointed at
   it (`LLM_PROVIDER`, `LLM_MODEL`, `LLM_ENDPOINT`), with embeddings still local. Record
   throughput, peak memory on the Mac under test, and a sample of the graph quality against the
   GLiNER result. **Expectation, stated so the result is not oversold:** this removes GLiNER and
   torch (about 1.6 GiB plus inference spikes) from the VM and may improve the graph, but it does
   not speed up the storage step that dominates, and LLM extraction makes about two generation
   calls per chunk, which on a laptop is usually slower than GLiNER's 2-8 s. Record the result
   either way.

Add a fourth, small item only if experiment 1 or 2 points at it: bound the graph database's
buffer pool for the team stack (`KUZU_BUFFER_POOL_SIZE`) and see whether the memory creep stops.

All experiments run on a **fixed 50-document sample copied into a new dataset**, not on
`git-repository-prose`.

---

## User Stories

- As a **Cognee operator on a 16 GB Mac**, I want **the graph for a few thousand documents to
  finish in hours, not weeks** so that **ingesting a repository set is practical on the machine
  I have**.
- As a **pipeline maintainer**, I want **the cause of the per-chunk slowdown measured, not
  guessed** so that **the fix changes the right thing**.
- As an **operator with a second machine**, I want **to know whether offloading extraction to it
  helps** so that **I can decide whether to run a shared extraction host**.

---

## Acceptance Criteria

- [ ] A fixed 50-document sample dataset is defined (selection rule recorded in this FR) and
  every experiment below runs on it, so results are comparable.
- [ ] Experiment 1 reports, for each configuration (sequential 1 / 1 / 1, and at least three
  larger chunk batches with the GLiNER batch at 1): seconds per chunk (first 100 chunks and last
  100 chunks), peak `docker stats` memory, and LanceDB data-file and version counts per table at
  the end.
- [ ] Experiment 2 reports the same metrics with compaction (and separately with a scalar index
  on `id`), against the best configuration from experiment 1.
- [ ] Experiment 3 reports the same metrics with the extractor offloaded to the second machine,
  plus the model and runtime used, the network path (plain HTTP or tunneled), and a sample
  comparison of extracted entities against the GLiNER run on three documents.
- [ ] The per-chunk cycle of the recommended configuration does not grow by more than 25%
  between the first 100 and last 100 chunks of a 981-chunk document (the `report` document from
  the incident is in the sample). [TBD - confirm the threshold at grill-me.]
- [ ] Memory over a 981-chunk document stays within 1 GiB of its level after the first 20
  minutes (the FR-0025 run grew about 1 GiB per hour).
- [ ] A recommendation is recorded: keep, change, or document the default `chunks_per_batch` of
  sequential mode, with the numbers behind it. Any change keeps FR-0025's guarantees (no worker
  kill in schema discovery; GLiNER runtime batch of 1).
- [ ] If a code change is made, unit tests pin the new default and its resolution in
  `cognee/modules/cognify/processing_mode.py`, the existing FR-0025 tests are updated on purpose
  (not silently), and `ruff check` and `ruff format` pass on changed files.
- [ ] The team guide's "Low-memory hosts" section states the measured rate, the expected time for
  a dataset of a given size, and when to choose which setting.

- [ ] Carried over from FR-0025 (its one unchecked criterion): a sequential run on a 16 GB-style
  host completes pending items without OOM. Record peak memory, `OOMKilled`, and completed versus
  pending counts for the fixed 50-document copy dataset, not the full 6455-row dataset.
---

## Scope

### In scope

- The experiments above, on a 50-document copy, with the metrics listed.
- A recommendation and, if the data supports it, a change to sequential mode's chunk batch
  default and/or LanceDB maintenance (compaction or index).
- The `KUZU_BUFFER_POOL_SIZE` check for the memory creep.
- Documentation of the results in the team guide.

### Out of scope

- Re-running the 6455-row `git-repository-prose` dataset in full (a follow-on once a better
  configuration exists).
- A cancel endpoint for running pipelines, recovery of a hung (not killed) run, and the
  `/health` delay during startup recovery. These are tracked below under "Related gaps" and need
  their own FR.
- Replacing GLiNER or LanceDB as defaults.
- Changing FR-0025's binding rules (explicit `sequential` plus a numeric control above 1 is
  rejected; the environment value is a default). If the experiments need those revisited, the
  grill-me for this FR does it explicitly.

---

## Affected Components

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `cognee/modules/cognify/processing_mode.py` | Modify (if experiment 1 supports it) | Sequential mode's `chunks_per_batch` default; keeps `gliner_batch_size=1` |
| `cognee/infrastructure/databases/vector/lancedb/LanceDBAdapter.py` | Modify (if experiment 2 supports it) | `create_data_points` (read then `merge_insert("id")` under `VECTOR_DB_LOCK`); no compaction or scalar index today |
| `cognee/tasks/storage/add_data_points.py` | Verify | How many storage calls one chunk batch makes per collection |
| `cognee/tasks/graph/gliner_demo/tasks.py` | Verify | `chunks_per_batch` and `gliner_batch_size` plumbing |
| `cognee/infrastructure/databases/graph/ladybug/adapter.py` | Verify / Modify | `DEFAULT_KUZU_BUFFER_POOL_SIZE = 1 << 35`; bound for low-memory hosts |
| `distributed/deploy/team/docker-compose.yml` | Modify (optional) | Pass-through for `KUZU_BUFFER_POOL_SIZE` |
| `docs/guides/cognee-team-local-deployment.md` | Modify | Measured rates and guidance in "Low-memory hosts" |
| `cognee/tests/unit/modules/cognify/test_processing_mode.py`, `cognee/tests/unit/api/v1/test_cognify_sequential_processing.py` | Modify (only if the default changes) | Update the pinned values on purpose |
| `docs/divergence-register.md` | Modify | Rows for any upstream file changed |

---

## Architecture Notes

- Data flow today, per chunk in sequential mode: extraction (one chunk) → `add_data_points`
  (graph writes plus embeddings plus one `create_data_points` per vector collection) →
  `record_provenance` where enabled. With `chunks_per_batch=1`, each chunk makes its own set of
  vector commits.
- LanceDB `merge_insert` creates a new table version for each call. The adapter holds one global
  lock across read, build and write so tag merges stay correct (comment in the code); any change
  that batches or defers writes must keep that guarantee.
- The first FR-0025 run is the only measurement so far. Treat every number above as one
  machine, one dataset, one run until experiment 1 repeats it.
- No new dependency is expected. Experiment 3 uses the existing `llm` extractor and an
  `LLM_ENDPOINT`.
- A new ADR is not expected unless the outcome is a different default storage strategy.
- Config: possible new/changed keys are `KUZU_BUFFER_POOL_SIZE` (exists) and a maintenance
  interval if compaction is added [TBD].

---

## Security Considerations

- Experiment 3 sends document text from the Mac under test to a second machine over the
  network. Over plain HTTP it is readable on the LAN. Use a tunnel or restrict the test to
  non-sensitive documents, and decide against the employer's data-handling rules before running
  it. The sample dataset must not contain secrets (the repository ingest already passes the
  gitleaks preflight).
- The team helper's provider check (`cognee_team.py check`) fails when `LLM_API_KEY` is set and
  the provider is not in `COGNEE_APPROVED_LLM_PROVIDERS` (default `anthropic`). Running a local
  provider means setting that variable for the check in the operator's shell; do not weaken the
  default in code.
- No credentials are written to this FR or to the evidence logs. The metrics logs contain counts,
  timings and names only, never document text.
- Any compaction or index change touches only the dataset's own vector database, under the
  existing per-dataset isolation. It must not bypass dataset authorization.

---

## Testing Requirements

### Unit tests

- If the sequential default changes: `resolve_processing_plan("sequential")` returns the new
  chunk batch with `gliner_batch_size=1`; explicit `sequential` plus a numeric control above 1
  is still rejected; parallel defaults are unchanged.
- If compaction or a maintenance interval is added: it runs at the configured interval, never
  while a write is in flight under `VECTOR_DB_LOCK`, and a failure in it never fails the
  pipeline run (log and continue).

### Integration tests

- A small multi-document dataset ingested with the chosen configuration completes, produces the
  same node and edge counts as the current default within a stated tolerance, and leaves the
  LanceDB tables with far fewer data files than one per chunk.

### Manual verification steps

1. Copy 50 documents (including the 860 KB `report` document) into a new dataset named
   `fr0026-sample` (a new dataset; never the incident dataset).
2. For each configuration in experiment 1, restart the stack on the same image, run cognify with
   that configuration in the background, and log every 5 minutes: `completed`, chunks in the last
   5 minutes (extraction task starts in `docker logs`), `docker stats` memory, `OOMKilled`,
   SIGKILL count. The FR-0025 evidence loop (Step 11 of its runbook) is the template.
3. After each run, count LanceDB data files and versions per table under
   `~/.cognee/team-local/system/databases/<owner>/<dataset>.lance.db/*.lance/{data,_versions}`.
4. Repeat for experiments 2 and 3 on the best configuration so far.
5. Record every result in a table in this FR, and the recommendation.

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| Is the slowdown the per-call `merge_insert` cost growing with table size, or the version/fragment count, or the global lock? | [unresolved] - experiment 2 separates them |
| Does a larger chunk batch with `gliner_batch_size=1` keep memory flat? | Expected yes (GLiNER's batch is the memory lever at extraction), [unresolved] |
| What chunk batch should sequential mode default to, if any? | [unresolved] - the data from experiment 1 decides |
| Does the memory creep plateau, and does bounding `KUZU_BUFFER_POOL_SIZE` change it? | [unresolved] |
| Is the second laptop's runtime and model able to return reliable structured (JSON) output? | [unresolved] - model and runtime not yet recorded |
| Which provider/runtime is it (Ollama, LM Studio, MLX), and is traffic encrypted? | [unresolved] |
| Should an interrupted run keep the finished chunks of the document in progress? | [unresolved] - today the whole document is rolled back; out of scope here, tracked below |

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

## Grill-me outcome

**Status: NOT DONE. Changing any default or storage behavior is blocked until this section is
completed by the human.** The measuring experiments do not need it.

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

- [FR-0025](FR-0025-sequential-cognify-processing-low-memory.md) - sequential mode, the GLiNER
  schema-probe memory cap, the progress heartbeat, and the evidence record this FR starts from
  (Evidence record rows "Throughput degradation in sequential mode" and "15 / 30 / 60 min").
- `cognee/infrastructure/databases/vector/lancedb/LanceDBAdapter.py` - `create_data_points`,
  `merge_insert("id")`, `VECTOR_DB_LOCK`.
- `cognee/infrastructure/databases/graph/ladybug/adapter.py` - `DEFAULT_KUZU_BUFFER_POOL_SIZE`.
- `docs/guides/cognee-team-local-deployment.md` - "Low-memory hosts: recover a stuck cognify and
  run it sequentially".
- `cognee/modules/cognify/recovery.py` - startup recovery (related gaps 1-3).
