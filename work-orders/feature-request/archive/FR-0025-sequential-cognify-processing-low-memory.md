---
name: FR-0025-sequential-cognify-processing-low-memory
primary: cognee/api/v1/cognify/cognify.py
tests: cognee/tests/unit/api/v1/test_cognify_sequential_processing.py, cognee/tests/unit/tasks/graph/test_gliner_demo_tasks.py, cognee/tests/unit/modules/cognify/test_processing_mode.py, cognee/tests/unit/modules/pipelines/test_pipeline_progress_heartbeat.py, cognee/tests/unit/api/test_status_progress_stalled.py, cognee/tests/unit/deploy/test_cognee_ingest.py, cognee/tests/integration/tasks/test_gliner_schema_memory.py, cognee/tests/journeys/test_sequential_processing.py
skills: cognee-performance, cognee-ingestion, cognee-server
status: implemented
priority: Critical
sprint: Q4-November-2026
assignee: John Castano
completed_on: 2026-12-03
completion_evidence: "Implemented across SDK, HTTP, CLI and team ingest; 1551 controlled API/GLiNER tests, 279 focused mechanism tests and 5 journey tests passed; Ruff and formatting passed. Real 16 GB bounded verification completed: 50/50 documents and 1,259/1,259 chunks in sequential mode with no OOM, no restart and no SIGKILL; peak 7.3 GiB."
workstream_action_item_ref:
---
# Feature Request: Add sequential Cognify processing for low-memory hosts

**ID:** FR-0025
**Status:** Implemented (2026-12-03; bounded 16 GB acceptance complete)
**Priority:** Critical
**Raised by:** John Castano
**Date:** 2026-11-24
**Target milestone:** Q4-2026
**Sprint:** Q4-November-2026
**Assignee:** John Castano

---

> ## ABSOLUTE PREREQUISITE — do not implement from this document
>
> This FR contains a proposed implementation plan, but it is not an approved design.
> Before implementation starts, the human MUST run the `/grill-me` skill against this FR,
> record the outcome in "Grill-me outcome", and resolve the open questions below. The
> decisions from that session are binding and replace or refine this plan.
>
> An implementation agent that finds the "Grill-me outcome" section empty MUST stop and
> tell the human. It must not choose the public option shape, add flags, or open a work
> branch.

---

## Problem

A 16 GB Mac can ingest 6455 documents into the `git-repository-prose` dataset and still
experience a stalled Cognify run. The API continued to report
`DATASET_PROCESSING_STARTED`, but zero of 6455 items had a completed Cognify status
approximately 20 hours after the run started.

The server log showed:

- The add pipeline completed.
- The Cognify pipeline started.
- The local GLiNER model loaded successfully.
- README and security extraction tasks started.
- No later extraction completion, Cognify completion, Cognify error, or item completion
  appeared.
- The team container remained running and reported high CPU at times, but no GLiNER
  worker showed later completed task activity.
- `docker inspect` reported `OOMKilled=true`, indicating the container or a prior process
  had experienced memory pressure.

The pipeline currently schedules every item at once and limits only the number concurrently
active through `data_per_batch`. Its default is 20. The GLiNER task also has a chunk-level
batch control and a private GLiNER runtime batch size defaulting to 16. These controls are
not exposed as one clear low-memory mode. On a memory-constrained host, operators cannot
easily express "process exactly one data item, one chunk batch, and one GLiNER runtime batch
at a time" through the public ingestion interfaces.

This leaves operators with a misleading in-progress status and no safe, repeatable way to
reduce memory pressure. Rerunning `/remember` is the wrong first recovery step because the
6455 documents are already stored. The existing incremental pipeline can and should resume
Cognify over already-ingested data.

---

## Existing Capabilities

The review found three existing controls.

### 1. Data-item concurrency

The pipeline runner schedules all items but holds a semaphore around each item. It has
`data_per_batch`, whose default is 20. A value of 1 is already a sequential item lane:

- `cognee/api/v1/cognify/cognify.py`
- `cognee/modules/pipelines/operations/run_tasks.py`
- `cognee/api/v1/cognify/routers/get_cognify_router.py`

The Cognify SDK and HTTP APIs already expose `data_per_batch`, but the HTTP Cognify payload
and SDK need to be verified for parity in all callers.

### 2. Chunk batch size

`chunks_per_batch` controls how many chunks are delivered together through extraction,
storage, provenance, contradiction, and other task stages. It defaults to 2000 in GLiNER
task construction when no Cognee cognify setting supplies a value.

The SDK Cognify and `/remember` paths, the HTTP Cognify payload, and CLI Cognify expose
chunks-per-batch in at least some surfaces. The team ingest helper does not yet expose it.

### 3. GLiNER runtime batch size

The GLiNER runtime calls `batch_extract_long` with `batch_size=16` by default. The code
supports a lower value, but it is private to `GlinerOptions` and is not exposed through
Cognify, `/remember`, `/cognify`, CLI, or the team helper.

The actual GLiNER inference lock already prevents concurrent GLiNER calls from
interleaving on the shared model. It does not prevent 20 data items from entering chunk
preparation or storage concurrently or release memory held by their task chains.

---

## Proposed Solution

Add an explicit public processing mode while preserving parallel mode as the default:

```python
processing_mode: Literal["parallel", "sequential"] = "parallel"
```

Sequential mode must set:

| Control                       | Parallel default                  | Sequential |
| ----------------------------- | --------------------------------- | ---------- |
| Data items concurrently       | Existing default, currently 20    | 1          |
| Chunks per Cognify task batch | Existing configured/default value | 1          |
| GLiNER runtime batch          | Existing 16                       | 1          |

The implementation should reuse the existing semaphore and task-batching machinery. It
should not create a separate pipeline implementation. Advanced callers may still set
`data_per_batch`, `chunks_per_batch`, or `gliner_batch_size`; the implementation must
define and validate precedence if both a mode and explicit numeric values are supplied.

Expose sequential mode through:

- SDK `cognify()` and `remember()`.
- HTTP `POST /api/v1/cognify` and `POST /api/v1/remember`.
- CLI Cognify and Remember.
- `scripts/cognee_ingest.py`.
- Environment/config defaults only if the grill-me session approves a deployment-wide
  default.

Add explicit stalled-run observability so `DATASET_PROCESSING_STARTED` cannot be mistaken
for evidence of active item processing:

- `queued_items`
- `active_items`
- `completed_items`
- `pending_items`
- `current_stage`
- `last_progress_at`
- terminal run error detail

The implementation should improve progress reporting without increasing work per item.

---

## Immediate Recovery Procedure

This procedure is for a failed or stale run whose data rows are already stored. It is not
part of the permanent implementation until the final interface is approved.

### 1. Confirm the run is stale

In bash, re-create API variables because shell variables do not persist across terminals:

```bash
API_KEY="$(
  uv run --with keyring python - <<'PY'
import keyring
print(keyring.get_password("cognee-team", "COGNEE_API_KEY") or "")
PY
)"

DATASETS="$(
  curl -fsS \
    -H "X-Api-Key: $API_KEY" \
    http://127.0.0.1:8000/api/v1/datasets
)"

printf '%s\n' "$DATASETS" | jq '[.[] | {id,name}]'

DS_ID="$(
  printf '%s' "$DATASETS" |
  jq -r '.[] | select(.name=="git-repository-prose") | .id'
)"

test -n "$DS_ID"
echo "DS_ID=$DS_ID"
```

Stop if `test -n "$DS_ID"` fails. The dataset was not found or the API key cannot read it.
Do not send an empty `dataset=` value to a status endpoint.

Check row count:

```bash
curl -fsS \
  -H "X-Api-Key: $API_KEY" \
  "http://127.0.0.1:8000/api/v1/datasets/$DS_ID/data/count" | jq .
```

Check latest pipeline status:

```bash
curl -fsS -G \
  -H "X-Api-Key: $API_KEY" \
  --data-urlencode "dataset=$DS_ID" \
  --data-urlencode "pipeline=cognify_pipeline" \
  http://127.0.0.1:8000/api/v1/datasets/status | jq .
```

Check progress:

```bash
curl -fsS -G \
  -H "X-Api-Key: $API_KEY" \
  --data-urlencode "dataset=$DS_ID" \
  --data-urlencode "pipeline=cognify_pipeline" \
  http://127.0.0.1:8000/api/v1/datasets/status/progress | jq .
```

Check per-item completion:

```bash
curl -fsS -G \
  -H "X-Api-Key: $API_KEY" \
  --data-urlencode "pipeline=cognify_pipeline" \
  "http://127.0.0.1:8000/api/v1/datasets/$DS_ID/processing-status" |
  jq '{total,completed,pending}'
```

If the latest status is `DATASET_PROCESSING_STARTED`, progress is `null`, completed is zero,
and the CPU/log evidence has stopped, treat the run as stale. Do not rerun `/remember`.

### 2. Diagnose HTTP 400 or stale IDs

If `/datasets/status` returns HTTP 400, repeat the lookup above and remove `-f` for one raw
response:

```bash
curl -sS -G \
  -H "X-Api-Key: $API_KEY" \
  --data-urlencode "dataset=$DS_ID" \
  --data-urlencode "pipeline=cognify_pipeline" \
  http://127.0.0.1:8000/api/v1/datasets/status
```

Confirm the UUID and dataset name before continuing:

```bash
echo "DS_ID=$DS_ID"
printf '%s\n' "$DATASETS" | jq '.[] | select(.id=="'$DS_ID'" or .name=="git-repository-prose")'
```

### 3. Check container health

From the host:

```bash
docker stats cognee-team --no-stream

docker inspect cognee-team \
  --format 'Running={{.State.Running}} OOMKilled={{.State.OOMKilled}} RestartCount={{.RestartCount}} ExitCode={{.State.ExitCode}}'

docker logs --tail 300 cognee-team
```

Inside `/proc`, on the container, useful process state checks are:

```bash
docker top cognee-team

docker exec cognee-team sh -c '
for p in /proc/[0-9]*; do
  comm=$(cat "$p/comm" 2>/dev/null)
  if [ "$comm" = python ] || [ "$comm" = python3 ] || [ "$comm" = gunicorn ]; then
    pid=${p##*/}
    state=$(grep "^State:" "$p/status" 2>/dev/null)
    wchan=$(cat "$p/wchan" 2>/dev/null)
    echo "$pid $comm $state wchan=$wchan"
  fi
done
'
```

Interpretation:

- Gunicorn/worker CPU changing and GLiNER log timestamps changing: continue waiting.
- No CPU, no new log lines, no progress, and completed remains zero for 30–60 minutes:
  treat as stalled.
- `OOMKilled=true`: do not increase local memory; this Mac is physically limited to 16 GB.
  Restart, reduce concurrency, and process sequentially.

### 4. Read the newest host-side application log

Find the newest log:

```bash
LOG="$(ls -t ~/.cognee/team-local/home/logs/*.log | head -n 1)"
echo "LOG=$LOG"

tail -n 160 "$LOG"

grep -Ein \
  'Pipeline run (completed|errored)|GLiNER model|extract_graph_and_summarize|add_data_points|MemoryError|out of memory|OOM|killed|Traceback|exception|error|failed|timeout' \
  "$LOG" | tail -n 200
```

Look specifically for:

- Last GLiNER model-ready line.
- Last extraction task started/completed line.
- Last pipeline run terminal line.
- `MemoryError`, traceback, `OOM`, or `killed`.
- Repeated task starts without matching task completions.

### 5. Restart the team container

Stopping and starting the team stack preserves the state directories. It does not increase
the host memory limit, but it releases container processes and permits a low-concurrency
retry.

Use the existing source mounts:

```bash
uv run --with keyring distributed/deploy/team/cognee_team.py down

uv run --with keyring distributed/deploy/team/cognee_team.py up \
  --env-name team-local \
  --image cognee-team:dev \
  --with-ui \
  --source ~/Documents/team-slot-1 \
  --source ~/Documents/team-slot-2 \
  --source ~/Documents/GIT-HOME

uv run --with keyring distributed/deploy/team/cognee_team.py check
```

Replace the two example source paths with the directories that were previously mounted.
Every `up` replaces all source slots, so all needed existing slots must be passed again.

The keyring and `~/.cognee/team-local/{system,data,home,cache}` state survive this restart.

### 6. Retry Cognify without rerunning `/remember`

The rows are already in the dataset. Send a direct Cognify HTTP request with one data item
and one chunk batch active:

```bash
curl -fsS \
  -X POST \
  -H "X-Api-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_ids": ["01a2cec4-d5f0-55ca-8959-fac5b5eab6cf"],
    "run_in_background": true,
    "data_per_batch": 1,
    "chunks_per_batch": 1
  }' \
  http://127.0.0.1:8000/api/v1/cognify
```

The JSON body is data, not shell code. It must be submitted with `curl -d` or stored in a
JSON file. For the same request using the SDK after the API server is running:

```python
import asyncio
from uuid import UUID

import cognee


async def retry():
    result = await cognee.cognify(
        datasets=[UUID("01a2cec4-d5f0-55ca-8959-fac5b5eab6cf")],
        run_in_background=True,
        data_per_batch=1,
        chunks_per_batch=1,
    )
    print(result)


asyncio.run(retry())
```

This direct Cognify retry should run incremental loading, skip completed items, and process
pending items. It must not rerun the add stage or re-read 6455 source files through
`/remember`.

### 7. Poll until terminal or stalled

Poll every 10–15 minutes:

```bash
curl -fsS -G \
  -H "X-Api-Key: $API_KEY" \
  --data-urlencode "dataset=$DS_ID" \
  --data-urlencode "pipeline=cognify_pipeline" \
  http://127.0.0.1:8000/api/v1/datasets/status | jq .

curl -fsS -G \
  -H "X-Api-Key: $API_KEY" \
  --data-urlencode "dataset=$DS_ID" \
  --data-urlencode "pipeline=cognify_pipeline" \
  http://127.0.0.1:8000/api/v1/datasets/status/progress | jq .

curl -fsS -G \
  -H "X-Api-Key: $API_KEY" \
  --data-urlencode "pipeline=cognify_pipeline" \
  "http://127.0.0.1:8000/api/v1/datasets/$DS_ID/processing-status" |
  jq '{total,completed,pending}'
```

Wait if completed items increase or CPU/log timestamps continue changing. Do not rerun if
only `DATASET_PROCESSING_STARTED` remains because `progress` is `null`; use CPU, log, and
per-item completion evidence.

Rerun only after a terminal failure or a demonstrated stall of at least 30–60 minutes with:

- No per-item progress.
- No CPU/memory/log movement.
- No active GLiNER task line.
- No pipeline run terminal record.

---

## User Stories

- As a **Cognee operator on a 16 GB Mac**, I want **a sequential Cognify mode** so that
  6455 local documents can process without the host exhausting memory.
- As a **team-stack user**, I want **one ingest/retry flag** so that I do not manually
  coordinate `data_per_batch`, `chunks_per_batch`, and the GLiNER runtime batch.
- As a **pipeline maintainer**, I want **numeric controls and sequential mode to share
  one implementation** so that tests and behavior do not diverge.
- As a **support operator**, I want **queued, active, completed, pending, stage, and
  timestamp progress** so that `DATASET_PROCESSING_STARTED` does not look active when no
  item worker is making progress.

---

## Acceptance Criteria

- [X] `/grill-me` outcome is completed before implementation begins. (2026-11-24; see Grill-me outcome.)
- [X] `processing_mode="sequential"` limits Cognify to one active data item. (Unit: `cognify()` hands `data_per_batch=1` to the executor; `run_tasks` runs at most 1 item at once for 25 items.)
- [superseded] Sequential mode sends no more than one chunk to each extraction/storage task batch. (Original: `chunks_per_batch=1` reached both task builders at the argument level. **2026-12-03:** FR-0026 G5 changed the sequential default to 16 chunks per batch; explicit `chunks_per_batch` still lets a caller request 1, and `data_per_batch>1` with explicit `sequential` is still rejected. The literal "no more than one" no longer holds by default; the small-batch memory intent is kept by the configurable N.)
- [X] Sequential mode sends no more than one text to GLiNER's `batch_extract_long` runtime
  batch. (`processing_plan.gliner_batch_size=1` reaches `GlinerOptions.batch_size`;
  covered by unit tests.)
- [X] Parallel mode remains the default and existing behavior remains unchanged when
  `processing_mode` is omitted. (Unit: `data_per_batch` 20, `chunks_per_batch` None, no GLiNER batch override, `/remember` still 36, CLI cognify call unchanged.)
- [X] Numeric controls take precedence or conflict validation is documented and tested. (Reject within one call; env is only a default.)
- [X] SDK Cognify and SDK Remember expose sequential mode consistently.
- [X] HTTP Cognify and HTTP Remember expose sequential mode consistently. (The deployed
  application reports request-validation conflicts as 400; `/remember` also rejects
  `session_id` or `content_type` with 400.)
- [X] CLI Cognify and CLI Remember expose `--processing-mode sequential`. (Also `--data-per-batch`; remote `--api-url` dispatch forwards both.)
- [X] `scripts/cognee_ingest.py` exposes `--processing-mode sequential`. (Also `--data-per-batch`, `--chunks-per-batch`; a conflict fails before gitleaks or any request.)
- [X] The existing 6455-row dataset can be retried by direct Cognify without re-running
  `/remember` or `/add`. (2026-12-03, run J on the sync image: direct indexing + cognify on the
  existing 5,756-document dataset completed 5,370 indexed items and opened cognify at 386, with no
  re-ingest. The 3000-word sketch cap is gone.)
- [X] Incremental reruns complete already-finished items and skip or preserve existing
  pipeline status. (2026-12-03, run J: 5,370 indexed + 386 previously completed = 5,756; both
  phases skipped the previous run's finished items instead of redoing them.)
- [X] Progress shows queued, active, completed, pending, current stage, and last progress
  timestamp where in-flight progress is available. (Snapshot fields and HTTP pass-through
  are covered by tests; live FR-0026 monitoring consumed the read-time `stalled` signal and
  processing-status counts.)
- [X] A stalled run has a terminal or stale indicator; a stale `started` status cannot be
  presented as proof that work is active. (Read-time `stalled`; the terminal `abandoned` state already exists via startup recovery.)
- [X] Unit tests cover mode validation, numeric precedence/conflicts, item semaphore=1,
  chunk batch=1, GLiNER batch=1, and parallel defaults.
- [X] A 16 GB-style constrained-memory test records peak usage and verifies sequential mode
  completes pending items without OOM. (Bounded acceptance selected. A representative
  50-document run completed 50/50 documents and 1,259/1,259 chunks in 81 minutes, with no
  OOM, restart or SIGKILL and 7.3 GiB peak. A later 50/50 clean sample completed in 14.3
  minutes at 5.08 GiB peak.)
- [X] The team deployment guide and FR-0011 troubleshooting include restart and direct
  Cognify recovery commands.
- [X] `uv run pytest cognee/tests/unit/api/v1 cognee/tests/unit/tasks/graph/test_gliner_demo_tasks.py -q`
  passes in the controlled FR environment, and changed Python files pass `ruff check` and
  `ruff format`. (Closeout rerun: 1,551 passed.)

---

## Scope

### In scope

- Public sequential-processing mode.
- Routing numeric concurrency controls through Cognify and GLiNER.
- Team ingest, CLI, SDK, and HTTP exposure.
- Incremental resume behavior for an existing dataset.
- Stalled-run progress fields and diagnostics.
- Unit tests and representative 16 GB recovery documentation.

### Out of scope

- Increasing Docker Desktop memory on macOS.
- Automatically deciding when Docker/OOM memory is available.
- Cancelling or forcibly terminating a pipeline in this FR.
- Changing graph, vector, or relational database schemas unless a separate implementation
  requires it.
- Parallel multiprocessing implementation changes beyond routing the existing controls.
- Replacing gitleaks preflight (FR-0024).
- Auto-splitting a 6455-document dataset unless accepted in the grill-me session.

---

## Affected Components

| File or module                                                                                                 | Change type   | Notes                                                                                           |
| -------------------------------------------------------------------------------------------------------------- | ------------- | ----------------------------------------------------------------------------------------------- |
| `cognee/api/v1/cognify/cognify.py`                                                                           | Modify        | Add processing mode validation and routing to existing pipeline controls.                       |
| `cognee/api/v1/cognify/routers/get_cognify_router.py`                                                        | Modify        | Expose processing mode and numeric fields in Cognify HTTP DTO.                                  |
| `cognee/api/v1/remember/remember.py`                                                                         | Modify        | Route processing mode to add/cognify without rerunning session or import behavior unexpectedly. |
| `cognee/api/v1/remember/routers/get_remember_router.py`                                                      | Modify        | Expose processing mode on `/remember`.                                                        |
| `cognee/cli/commands/cognify_command.py`                                                                     | Modify        | Add `--processing-mode` and lower-level batch flags if selected.                              |
| `cognee/cli/commands/remember_command.py`                                                                    | Modify        | Route `--processing-mode` to Remember.                                                        |
| `scripts/cognee_ingest.py`                                                                                   | Modify        | Accept and send `--processing-mode` for team ingests.                                         |
| `cognee/modules/pipelines/operations/run_tasks.py`                                                           | Modify/verify | Preserve or improve `data_per_batch=1` semaphore behavior and progress reporting.             |
| `cognee/tasks/graph/gliner_demo/tasks.py`                                                                    | Modify        | Route public GLiNER runtime batch size and sequential default.                                  |
| `cognee/tasks/graph/gliner_demo/extractor.py`                                                                | Modify        | Validate and pass runtime batch size to `batch_extract_long`.                                 |
| `cognee/modules/cognify/config.py`                                                                           | Modify/verify | Decide environment/default precedence for processing mode and batch settings.                   |
| `cognee/modules/pipelines/operations/get_pipeline_status.py`                                                 | Modify/verify | Add active/stale progress fields or preserve terminal status.                                   |
| `cognee/api/v1/datasets/routers/get_datasets_router.py`                                                      | Modify/verify | Expose expanded progress response without breaking existing shape.                              |
| `docs/guides/cognee-team-local-deployment.md`                                                                | Modify        | Document restart, direct Cognify retry, and low-memory sequential mode.                         |
| `work-orders/feature-request/FR-0011-git-repository-markdown-ingestion-and-ignore-rules-on-code-projects.md` | Modify        | Link low-memory retry and remove temporary 6455-specific assumptions if needed.                 |
| `cognee/tests/unit/api/v1/`                                                                                  | Add/modify    | HTTP and SDK routing tests.                                                                     |
| `cognee/tests/unit/tasks/graph/test_gliner_demo_tasks.py`                                                    | Modify        | Test GLiNER batch routing and sequential task configuration.                                    |

---

## Architecture Notes

- Item concurrency is implemented with `asyncio.Semaphore(data_per_batch)` in
  `run_tasks.py`; `data_per_batch=1` is already sequential.
- Chunk concurrency is implemented by task `batch_size`. `chunks_per_batch=1` sends one
  upstream chunk at a time to extraction/storage tasks.
- GLiNER inference uses a process-wide lock and `batch_extract_long`; `gliner_batch_size=1`
  sets the runtime batch rather than merely changing Cognee's task grouping.
- Sequential mode is a policy over existing mechanisms, not a new pipeline implementation.
- Do not assume `DATASET_PROCESSING_STARTED` means active work. Progress currently may remain
  `null`; item-level status and terminal run status are the authoritative fallbacks.
- Public mode should be backward-compatible: omitted mode means existing parallel behavior.
- Numeric controls should be positive integers. Invalid or conflicting combinations should
  fail synchronously before starting 6455 tasks.
- On a 16 GB Mac, the implementation should be tested with reduced memory. Docker Desktop
  memory cannot be increased above the physical machine limit.
- No database schema is currently known to be required. A schema change would require a
  separate review.
- An ADR is not expected unless the team chooses deployment-wide persistence or a
  new pipeline cancellation/stale-run contract.

---

## Security Considerations

- API-key and user context stay in existing authenticated surfaces; the processing mode
  carries no credential or secret.
- Sequential mode must not bypass dataset authorization or per-user database isolation.
- `/remember`, `/cognify`, CLI, and team helper must apply the same positive-integer
  validation.
- Logs and status responses must not expose API keys or raw host paths as new diagnostics.
- A direct Cognify retry must not weaken incremental-loading checks or re-ingest source
  content under a different data ID.
- Any new run progress timestamp must not expose user-private content beyond existing
  dataset/status APIs.

---

## Testing Requirements

### Unit tests

- Parallel mode omitted retains current `data_per_batch=20` behavior.
- Sequential mode sets item semaphore size to 1.
- Sequential mode sets chunk task batch size to 1.
- Sequential mode sets GLiNER runtime batch size to 1.
- Numeric values of 0 or negative numbers fail validation.
- Explicit numeric values and processing mode precedence are tested.
- `/remember` routes sequential mode only to Cognify, not session/import paths.
- `/cognify` returns a 400/validation response before work starts for invalid combinations.
- Incremental mode skips completed items and processes pending items.
- Progress terminal and stale states include the new fields without breaking existing DTO
  consumers.

### Integration tests

- A temporary dataset of mixed markdown, MDX, HTML, source, and ignored files uses
  sequential mode and completes.
- A direct `/cognify` retry processes an existing dataset and does not re-run `/add`.
- A restart of the team container preserves state and allows incremental retry.
- A progress snapshot reflects completed/pending totals and current stage.
- A repeated sequential request does not duplicate completed items.

### 16 GB representative test

Record peak memory and completed/pending counts for:

- 6455 document names or representative subset.
- Parallel data/chunk/GLiNER settings.
- Sequential data/chunk/GLiNER settings.
- A run after a team-container restart.

The test should establish that sequential mode avoids OOM, or document the minimum accepted
file size and memory tradeoff.

### Manual verification steps

1. Down the team stack.
2. Start it with the existing image and all source slots.
3. Recreate `API_KEY` and resolve `DS_ID`.
4. Confirm 6455 dataset rows and zero completed items.
5. Call `/cognify` with `data_per_batch=1`, `chunks_per_batch=1`, and background mode.
6. Poll status, progress, and processing status every 10–15 minutes.
7. Confirm completed items increase and no OOM is reported.
8. Run the SDK and team helper sequential examples.
9. Re-run identical Cognify and confirm completed items are skipped rather than duplicated.
10. Capture Docker and application log evidence; do not mark a run complete from
    `DATASET_PROCESSING_STARTED` alone.

---

## Open Questions

| Question                                                                                                                           | Best guess / status |
| ---------------------------------------------------------------------------------------------------------------------------------- | ------------------- |
| Should the public mode be `processing_mode="sequential"` or `execution_mode="serial"`?                                         | [unresolved]        |
| Should `/remember` expose sequential mode, or only `/cognify`?                                                                 | [unresolved]        |
| Should `gliner_batch_size=1` be public immediately or hidden behind the GLiNER-only advanced config?                             | [unresolved]        |
| If a sequential mode is combined with numeric parallel values, should explicit values override the mode or reject the combination? | [unresolved]        |
| Should sequential mode also set chunk size or embedding batch settings, or only the three reviewed controls?                       | [unresolved]        |
| Should a deployment env variable provide a global sequential default?                                                              | [unresolved]        |
| How should stale pipeline progress transition to failed/abandoned/stale rather than remain started?                                | [unresolved]        |
| Should the implementation add an automatic stale threshold and container process check?                                            | [unresolved]        |
| Is `data_per_batch=1` sufficient for memory reduction, or must separate dataset-item batches be serialized?                      | [unresolved]        |
| Does direct `/cognify` avoid GLiNER's 2000-chunk default if `chunks_per_batch=1` is supplied?                                  | [unresolved]        |
| Should team ingest split source roots into per-repository datasets automatically?                                                  | [unresolved]        |
| Is a 16 GB Mac test a required acceptance criterion or recorded environmental limitation?                                          | [unresolved]        |
| Is a cancellation endpoint required for abandoning a stalled run?                                                                  | [unresolved]        |

---

## Grill-me outcome

**Status: COMPLETE. The design decisions below are binding. Root-cause validation was
recorded on 2026-11-24, the schema-probe cap was added, and bounded real-host acceptance
completed without OOM.**

| Field                 | Value                                                                                                                                                                                                                 |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Grill-me session date | 2026-11-24                                                                                                                                                                                                            |
| Run by                | John Castano (questions and recommendations drafted by Claude from a code review of the repository)                                                                                                                   |
| Option chosen         | Policy mode over existing knobs, cognify stage only, reject conflicts, GLiNER batch internal, env default added, time-based progress heartbeat with read-time `stalled` hint, stale-run contract split to a new FR. |

### Additional requirements (binding)

1. **Root-cause validation gate (blocks implementation).** Before any code, run the existing
   no-code recovery (Immediate Recovery step 6: `/cognify` with `data_per_batch=1`,
   `chunks_per_batch=1`, `run_in_background=true`) on the stored dataset. Record in this FR:
   completed-item count at 15/30/60 min, `docker stats` memory, `OOMKilled` state, and whether
   log lines keep advancing. If it stalls the same way, the cause is a hang, not memory
   pressure: stop and re-open this design.
2. **Scope split.** FR-0025 covers sequential mode and cheap observability only.
   **Correction (2026-11-24, found while restarting the stack):** the original wording here
   claimed a restart sweep and an `abandoned` state did not exist. They do:
   `cognee/modules/cognify/recovery.py` runs at API startup, closes runs left `STARTED` by a
   dead process as `ERRORED` with `AbandonedPipelineRunError`, and rolls back their unfinished
   work (completed documents are kept). Runs younger than
   `COGNEE_STALE_RUN_RECOVERY_MIN_AGE_SECONDS` (default 3600) are skipped. The split-off FR
   therefore shrinks to the gaps that remain: (a) a **live but hung** run, with the process
   up, is never recovered because recovery is startup-only; (b) startup recovery blocks
   `/health` for as long as the rollback takes (about 3.5 min here), so
   `cognee_team.py up` reports failure on a stack that comes up fine; (c) any cancellation
   endpoint. Item 10's read-time `stalled` hint stays in FR-0025 and covers (a) for visibility.
3. **Public option.** `processing_mode: Literal["parallel", "sequential"] | None = None`
   (name fixed: not `execution_mode`). `None` resolves to the env default, then `parallel`.
4. **Precedence.** Within one call, `processing_mode="sequential"` plus an explicit
   `data_per_batch` or `chunks_per_batch` greater than 1 is rejected before any work starts
   (SDK `ValueError`, HTTP 400 in the deployed app, CLI non-zero exit). An explicit `1` is allowed. Positive-integer
   validation applies to all surfaces.
5. **Default plumbing.** `cognify(data_per_batch)` and the `/remember` Form
   `chunks_per_batch` currently carry non-None defaults (20 and 36), so omitted and explicit
   values cannot be told apart. Change both to `None`-then-resolve. In parallel mode the
   resolved values MUST be unchanged: `data_per_batch` 20, and the `/remember` router resolves
   omitted `chunks_per_batch` to 36 (not the 2000 config default).
6. **GLiNER batch size stays internal.** No public `gliner_batch_size`. Sequential mode passes
   `gliner_batch_size=1` to `get_gliner_demo_tasks`; it has no effect for the LLM extractor.
   Rationale: chunks are capped at the embedding token limit (512 for the team stack), so with
   `chunks_per_batch=1` the runtime batch is one text of 1-2 windows. `chunks_per_batch` is the
   real memory lever.
7. **`/remember` scope.** `processing_mode` lands in `_COGNIFY_ONLY` and never reaches `add()`
   or the session path. An explicit `data_per_batch` on `remember()` keeps going to both
   stages as today. State this in the docs.
8. **Environment default.** `COGNIFY_PROCESSING_MODE` (default `parallel`) in `CognifyConfig`.
   It is a default, not a promise: a per-call `processing_mode` or explicit numeric value
   overrides it, and conflict rejection applies only between two arguments of the same call.
   The team `docker-compose.yml` default is NOT changed; the team guide documents the
   `COGNIFY_PROCESSING_MODE=sequential` opt-in for 16 GB hosts. Reason: MCP `remember` and
   UI-triggered cognify never pass per-call flags.
9. **Progress heartbeat.** Replace the count-based DB write throttle in `run_tasks.py`
   (`max(1, total // 20)`, which is one write per 322 items for 6455 items) with a time-based
   one: write when at least `PIPELINE_PROGRESS_INTERVAL_SECONDS` (default 30) have passed since
   the last write, triggered by item start, item finish, or stage tick. Additive progress
   fields only: `active_items`, `queued_items`, `pending_items`, `last_progress_at`; existing
   `completed_items`, `total_items`, `current_stage` unchanged.
10. **Read-time `stalled` hint.** `GET /datasets/status/progress` derives `stalled: true` when
    a `STARTED` run's `last_progress_at` is older than `PIPELINE_STALLED_AFTER_SECONDS`
    (default 900). Worded as "no progress for X", never as failed. No new run state, no
    migration.
11. **Test gating.** Automated mechanism tests block merge (item semaphore 1, chunk batch 1,
    GLiNER batch 1, unchanged parallel defaults, precedence/conflict, progress fields). The
    real 16 GB, 6455-row Docker run (peak memory, `OOMKilled`, completed/pending counts) is
    required evidence before `status: completed`, but does not block merge.
12. **Schema-discovery sketch cap (the actual crash fix; added 2026-11-24, folded into this
    FR by decision).** Bound the label-bank probe in `prepare_gliner_schema`
    (`cognee/tasks/graph/gliner_demo/tasks.py`, `schema.py`) so its memory cannot exceed the
    window the model handles cheaply. Proposed value: cap the sketch at
    `DEFAULT_WINDOW_WORDS` (384 words), not `min(3000, model max_len)`. Measured: 500 words
    costs about +0.8 GiB, 1200 words more than +3 GiB. Not yet verified: whether a 384-word
    sketch keeps the label-hit quality of the schema on large documents. Before merging,
    compare the resolved schema for the three small and three large dataset documents against
    the current behavior on small documents (large ones cannot run today), and record the
    result here. If quality drops, probe up to N windows with `batch_extract_long` at batch
    size 1 instead of one long sketch. This item ships FIRST and independently of the mode:
    it is a fix for a crash that occurs in every concurrency setting.

    - Regression test: a bounded-memory test that runs schema discovery on a document whose
      sketch would exceed the old cap and asserts peak RSS growth stays under a stated limit
      (the repro script from this session is the template), plus a unit test that the sketch
      word count never exceeds the cap.
    - **Implemented 2026-11-24:** `MAX_SKETCH_WORDS=384`, `MAX_SKETCH_CHARS=3000` in
      `schema.py` (the probe still takes the smaller of the cap and the model window).
      Unit tests added (cap tracks the extraction window; probe text bounded for a
      `max_len=4096` model; smaller model window honored); two of them fail on the old caps.
    - **Quality check result (9 real dataset documents, 4.6-15.8 KB, in-container, RSS
      guarded):** 384-word sketch vs an 800-word reference (the largest size that is safe to
      run). Entity types chosen: 8.8 on average at 384 words vs 7.4 at 800; type sets overlap
      moderately (Jaccard 0.29-0.77, mean about 0.54); relation types vary 0-4. No document
      lost most of its schema; the probe is a heuristic that samples different sentences at
      each size, and the 800-word reference is not ground truth. Accepted. If a later run
      shows schema quality complaints, fall back to probing several windows at batch size 1.
    - Acceptance: the 6455-row dataset gets past its first pending items without a worker
      SIGKILL. A run is not "completed" from this alone; see item 11.

### Defaults assumed (not asked; overrule if wrong)

- Add `data_per_batch` to the `/remember` router and `--data-per-batch` to CLI cognify and
  remember, so the precedence rule is reachable on every surface. Remote CLI paths
  (`cognee/cli/api_dispatch.py`, `cognee/cli/api_client.py`) are updated too.
- No MCP tool change; the env default covers MCP and UI.
- Per-repository dataset splitting in the team helper stays out of scope.
- No cancellation endpoint in this FR.

### Requirements that replace text above

- Proposed Solution: remove "Environment/config defaults only if the grill-me session
  approves"; replaced by binding item 8. Remove `gliner_batch_size` as an advanced caller
  option (item 6).
- Proposed Solution observability list: `terminal run error detail` moves to the split-off
  FR; `queued_items`/`active_items`/`pending_items`/`last_progress_at`/`current_stage` stay.
- Acceptance Criteria "A stalled run has a terminal or stale indicator" is satisfied by the
  read-time `stalled` hint (item 10); a terminal state is out of scope.
- Acceptance Criteria 16 GB test: gated per item 11.
- Open Questions 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 in the table above are resolved by
  items 3, 7, 6, 4, 6, 8, 2/10, 2, 5 (code review: `data_per_batch=1` is a true item serialize
  per dataset; datasets already run one after another), 5 (yes: `chunks_per_batch` is passed
  through `cognify()` to `get_gliner_demo_tasks`), defaults, 11, and 2 respectively.

### Resolved root-cause validation

- **Root-cause validation (item 1): RESULT RECORDED 2026-11-24. PREMISE FALSIFIED. Re-scoped:
  item 12 (sketch cap) added and ordered first; items 3-11 follow it.** Sequential retry (`data_per_batch=1`, `chunks_per_batch=1`, background) on dataset
  `01a2cec4…` (6455 rows, 53.9 MB total, avg 8.7 KB, max 889 KB) was OOM-killed anyway:
  - 22:52:16Z cognify started; 22:52:48Z GLiNER model ready; **22:53:54Z gunicorn: "Worker
    (pid:41) was sent SIGKILL! Perhaps out of memory?"** (66 s after model ready, one item,
    one chunk batch). Gunicorn respawned the worker; the container did not restart
    (`Restarts=0`, `OOMKilled=true`, no cgroup limit, Docker VM 11.67 GiB).
  - No "GLiNER schema for <doc></doc> resolved" line appeared before the kill, so it died inside the
    first document's `prepare_gliner_schema` stage, before any chunk batching applies.
    `chunks_per_batch` and `gliner_batch_size` are not in play at that stage.
  - Four consecutive runs have now died the same way (`8426a8f0`, `3f79e924`, `5310d550`,
    `41b0ede3`), always early. The first pending items are small (README 302 B, CONTRIBUTING
    2.8 KB, SECURITY 6.9 KB). The only cognify-completed item is the *largest* one
    (EVALUATION_PLAN, 889 KB). Input size is not the trigger.
  - The new worker skipped startup recovery for run `41b0ede3` (younger than 3600 s), so it
    stayed `STARTED` with a live API and no work running: gap (a) above, observed for real.
  - **Reproduced in isolation (2026-11-24, in-container, RSS watchdog, read-only).** Model
    baseline after load is 1.6 GiB; API worker baseline is about 3.8 GiB once recall has run.
    - Schema discovery (`schema_from_label_bank`, one unbatched `extract` over the 30-label,
      16-relation bank) grows about quadratically with sketch length: 500 words peak 2.43 GiB
      (+0.8), 800 words 3.46 GiB (+1.9), 1200 and 1800 words aborted past 4.5 GiB. Sketches of
      40-406 words (the three smallest docs) stay under 2.6 GiB. The default cap is 3000 words
      because `extractor.config.max_len` is 4096 for this model (`min(3000, 4096)` in
      `tasks.py`), a limit written for a 512-token model. Any document of about 1500+ words can
      take the worker down at any concurrency. 3000 words was not run: no safe guard exists.
    - Extraction (`batch_extract_long`, 16 texts of 380 words) scales with the GLiNER runtime
      batch: batch 1 +0.71 GiB, batch 4 +1.89 GiB, batch 16 aborted past +2.9 GiB. So
      `gliner_batch_size` DOES matter whenever a task batch holds many chunks (default
      `chunks_per_batch` is 36 on `/remember`, 2000 in config). It is moot only at
      `chunks_per_batch=1`. This corrects the rationale in item 6; the decision (internal
      only) still stands because sequential mode reaches batch 1 through `chunks_per_batch=1`.
    - Throughput: about 4.7-5.3 s per 380-word window on CPU at every batch size (batching
      gave no speedup). Rough extrapolation, not measured: 53.9 MB is on the order of 20k+
      windows, so a full GLiNER cognify of this dataset is roughly a day or more of CPU time.
    - Not explained: EVALUATION_PLAN (889 KB) is recorded as cognify-completed. It must have
      completed under different conditions (earlier image or schema path); unverified.
  - Conclusion: the failure looks deterministic and independent of concurrency, so
    `processing_mode` would not fix it. Next step is to reproduce and bound the memory use of
    GLiNER schema discovery on one small document. FR-0025 items 3-8 stay valid as a
    convenience layer but are no longer justified by this incident alone.
- Whether Docker Desktop's VM memory allocation (not the physical 16 GB) is the real ceiling
  behind `OOMKilled`; the FR assumes it cannot be raised. Check Docker Desktop resource
  settings before concluding.
- Number and title of the split-off stale-run FR.

---

## Implementation status (2026-12-03)

Items refer to "Additional requirements (binding)" above.

**Landed (code and unit tests):**

- Item 12: `MAX_SKETCH_WORDS=384`, `MAX_SKETCH_CHARS=3000` (`schema.py`); unit tests, two of which
  fail on the old caps; an opt-in real-model bounded-memory test; and
  `cognee/tasks/graph/gliner_demo/memory_check.py`, a guarded check that ships in the image and
  runs as `python -m cognee.tasks.graph.gliner_demo.memory_check` (the image has no pytest).
  Its logic is unit-tested with a fake extractor, and the real GLiNER route subsequently
  completed bounded runs on the 16 GB host.
- Items 3-8: `cognee/modules/cognify/processing_mode.py` (one resolver for every surface);
  `cognify()`, `remember()`, `POST /cognify`, `POST /remember`, CLI `cognify` and `remember`
  (and their `--api-url` paths), `scripts/cognee_ingest.py`, `COGNIFY_PROCESSING_MODE` in
  `CognifyConfig` and as a compose pass-through (default `parallel`). SDK/CLI Remember now
  also preserves the HTTP Remember parallel default of 36 chunks instead of falling through to
  the lower-level 2000-chunk default.
- Items 9-10: time-based progress writes, `active_items` / `queued_items` / `pending_items` /
  `last_progress_at`, and the read-time `stalled` hint.
- Docs: team guide ("Low-memory hosts"), FR-0011 link, `.env.template`, `CLAUDE.md`,
  divergence register.

**Deviations from the plan, and why:**

- Item 9 said "replace" the count-based write throttle. It is kept and a time rule is added
  next to it: existing tests pin the count behavior, and short runs must stay unchanged. The
  first time-based write is one interval after the run starts.
- `stalled` falls back to the run's start time when no snapshot was written. The incident
  runs were killed during their first item and never wrote one.
- `data_per_batch` was added to the `/remember` router and to both CLI commands, so the
  conflict rule is reachable everywhere (defaults assumed in the grill-me).
- CLI `cognify` passes the two new arguments only when set, so an omitted flag leaves the call
  unchanged.
- `remember()` validates before `add()`, so a conflicting call stores nothing.

**Verification runs:**

- FR command `uv run pytest cognee/tests/unit/api/v1 cognee/tests/unit/tasks/graph/test_gliner_demo_tasks.py -q`:
  791 passed with `COGNEE_ENV_FILE` pointing at an env file that enables auth, sets
  `GRAPH_EXTRACTOR=llm` with no LLM key, `COGNEE_STRICT_INGEST_PATHS=false` and allows the
  macOS temp roots. It is NOT green on this Mac's default `.env`: 22 failures in
  `test_remember_presort.py` (pytest temp path rejected by path safety),
  `test_chunk_attachment.py` and `test_cognify_ontology_resolution.py` (assume an LLM key; with
  none, `GRAPH_EXTRACTOR=auto` resolves to GLiNER). None of those files was changed here.
- Wider run (`unit/modules`, `unit/api`, `unit/deploy`, `unit/tasks`, `cli_tests`) in that
  environment: 5523 passed, 23 failed, 16 skipped. The 23: 14 in `observability/*` (the
  `cognee[tracing]` extra is not installed), 5 in `test_recall_search_type_default.py` (no LLM
  key, so routing returns CHUNKS), 1 in `test_code_repo.py` (the uncommitted FR-0011 change to
  `code_repo.py`), and 3 that pass alone but fail in the wide run
  (`test_exception_telemetry.py` x2, `test_graph_provenance_delete_routing.py` x1). The same 17
  of these failed when my new module-level test files were excluded; the cause of that order
  dependence was not investigated.
- Initial 2026-11-25 checkout run did not invoke the opt-in real-model test (the venv lacked
  `gliner2`). The bounded Docker runs below and in FR-0026 subsequently supplied the real-model,
  rebuilt-image evidence; the opt-in test was not required again.

**Closeout (2026-12-03):**

- Focused mechanism gate: 279 passed.
- Sequential real-pipeline journey suite: 5 passed.
- Controlled API/GLiNER gate: 1,551 passed (including an explicit
  `EMBEDDING_MAX_COMPLETION_TOKENS=8192` so the portable-resolver assertion is not capped by the
  fork's 512-token local embedding setting).
- Ruff lint and format checks passed on every changed Python file.
- Stack run A (2026-11-28): 50/50 documents and 1,259/1,259 chunks completed in 81 minutes in
  sequential mode, with no OOM, no restart and no SIGKILL; peak observed memory 7.3 GiB on the
  11.67 GiB Docker VM. This satisfies bounded acceptance option B; the 6455-document full-corpus
  pass was not completed because throughput moved to FR-0026.
- FR-0026's final 50-document clean-sample acceptance run completed 50/50 in 14.3 minutes at
  5.08 GiB peak with zero OOMs/restarts.

**All done:** bounded implementation and verification are complete; full-corpus throughput is
tracked separately by FR-0026 and lifecycle recovery by FR-0027.

---

## Completion runbook (historical; executed for bounded acceptance)

This is the runbook retained from the original human closeout. The bounded evidence it produced
is summarized above and in the Evidence record; later full-corpus throughput work belongs to
FR-0026.

Conventions used below:

- `$DS_ID` is the `git-repository-prose` dataset id. Step 6 sets it. Shell variables do not
  survive a new terminal: if you open one, rerun the two lines in Step 6 that set `API_KEY` and
  `DS_ID` before anything that uses them.
- Do **not** run `forget`, delete the dataset, or rerun `/remember` at any point. The rows are
  already stored.
- Times are your local time; the server logs UTC.

### Step 0 - Preconditions

```bash
cd ~/Documents/GIT-HOME/OPENSRC/cognee
git branch --show-current          # feature-request/FR-0025-sequential-cognify-processing-low-memory
docker info --format 'DockerVM MemTotal={{.MemTotal}} NCPU={{.NCPU}}'
docker ps -a --format '{{.Names}}\t{{.Status}}'
grep -E '^(COGNEE_SOURCE_[0-9]|COGNEE_IMAGE|HTTP_PORT)=' distributed/deploy/team/.env
```

Write down the Docker VM memory (`MemTotal`, bytes). On the 16 GB Mac used for the incident it
was 12526108672 (11.67 GiB). The three `COGNEE_SOURCE_*` values are the slots Step 4 must pass
again.

**STOP** if Docker is not running (start Docker Desktop and rerun).

### Step 1 - Test gate before building

```bash
cat > "$HOME/.cognee-fr0025-test.env" <<'EOF'
ENABLE_BACKEND_ACCESS_CONTROL=true
REQUIRE_AUTHENTICATION=true
COGNEE_STRICT_INGEST_PATHS=false
GRAPH_EXTRACTOR=llm
COGNEE_ALLOWED_LOCAL_FILE_ROOTS=/private:/var:/tmp:/Users
EOF

COGNEE_ENV_FILE="$HOME/.cognee-fr0025-test.env" uv run pytest \
  cognee/tests/unit/api/v1 cognee/tests/unit/tasks/graph cognee/tests/unit/modules/pipelines \
  cognee/tests/unit/modules/cognify cognee/tests/unit/api/test_status_progress_stalled.py \
  cognee/tests/unit/deploy -q -p no:cacheprovider -W ignore 2>&1 | tail -3
```

Expected: `1262 passed` (the count measured on 2026-11-25; it can grow, it must not fail). The
env file is needed because this Mac's `.env` disables auth, has no LLM key and rejects pytest's
temp directory, which fails unrelated tests (see "Verification run" above). It is not used by
the server.

**STOP** on any failure in these directories; fix it before building.

### Step 2 - Rebuild the team image

```bash
docker build -t cognee-team:dev -t cognee-team:fr0025 .
```

Expected: ends with `naming to docker.io/library/cognee-team:dev`. The first build after a
long gap can take many minutes (it installs the GLiNER runtime at build time); cached layers make
a rebuild quick. The `fr0025` tag is a second name for the same image, kept so you can return to
it.

**STOP** if the build fails; read the failing step. Do not continue with the old image: it still
has the 3000-word sketch cap.

### Step 3 - Prove the new image contains the fix, before touching the running stack

```bash
docker run --rm --entrypoint /app/.venv/bin/python cognee-team:dev -c "
from cognee.tasks.graph.gliner_demo.schema import MAX_SKETCH_WORDS, MAX_SKETCH_CHARS
from cognee.modules.cognify.processing_mode import PROCESSING_MODES
from cognee.tasks.graph.gliner_demo import memory_check
print('sketch cap', MAX_SKETCH_WORDS, MAX_SKETCH_CHARS, 'modes', PROCESSING_MODES)
" 2>&1 | tail -1
docker image inspect cognee-team:dev --format 'image={{.Id}} created={{.Created}}'
```

Expected last line of the first command: `sketch cap 384 3000 modes ('parallel', 'sequential')`.
Record the image id and created time.

**STOP** if it prints `3000 12000`, or an `ImportError`: the build did not pick up the branch.
Check `git status` and rebuild.

### Step 4 - Restart the stack on the new image

```bash
uv run --with keyring distributed/deploy/team/cognee_team.py down

uv run --with keyring distributed/deploy/team/cognee_team.py up \
  --env-name team-local \
  --image cognee-team:dev \
  --with-ui \
  --source ~/Documents/Documents/atos-documents \
  --source ~/Documents/Documents/docs-and-guides \
  --source ~/Documents/GIT-HOME
```

Use the three `COGNEE_SOURCE_*` paths from Step 0 if yours differ; every `up` replaces all source
slots. Leave `COGNIFY_PROCESSING_MODE` unset here: the stack ships `parallel` and Step 10 asks for
`sequential` per call. Drop `--with-ui` if you do not want the UI.

**Historical pre-FR-0027 behavior:** the following startup warning describes the old
blocking recovery path. FR-0027 runs recovery in the background and exposes
`/health/ready`; use the [current team runbook](../../../docs/guides/cognee-team-local-deployment.md)
instead of this archived procedure.

**If `up` ends with `container cognee-team is unhealthy`, do not run `up` again.** Startup
recovery rolls back abandoned runs before the API answers `/health` (about 3.5 minutes last
time), so `up` can give up while the stack is still coming up. Wait, then check:

```bash
until curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; do echo "waiting for /health..."; sleep 15; done
uv run --with keyring distributed/deploy/team/cognee_team.py check
```

Expected: `/health` answers and `check` prints no mismatch.

**STOP** if `/health` has not answered after 15 minutes: `docker logs --tail 200 cognee-team`.

### Step 5 - Confirm startup recovery closed the dead run

```bash
docker logs cognee-team 2>&1 | sed 's/\x1b\[[0-9;]*m//g' \
  | grep -E "Startup recovery closed|Skipping startup recovery|Application startup complete"
docker inspect cognee-team --format 'Running={{.State.Running}} OOMKilled={{.State.OOMKilled}} Restarts={{.RestartCount}}'
```

Expected: a `Startup recovery closed cognify_pipeline run ... as abandoned` line for the run left
`STARTED` on 2026-11-24 (`41b0ede3...`; it is older than the one-hour guard by now), and
`OOMKilled=false Restarts=0` (a new container). A line `Skipping startup recovery ... started less than 3600s ago` means that run is still younger than an hour; rerun this step after it
passes.

### Step 6 - API variables and starting state

```bash
API_KEY="$(uv run --with keyring python -c 'import keyring; print(keyring.get_password("cognee-team","COGNEE_API_KEY") or "")')"
test -n "$API_KEY" || echo "STOP: no COGNEE_API_KEY in keyring"

DS_ID="$(curl -fsS -H "X-Api-Key: $API_KEY" http://127.0.0.1:8000/api/v1/datasets \
  | jq -r '.[] | select(.name=="git-repository-prose") | .id')"
test -n "$DS_ID" && echo "DS_ID=$DS_ID" || echo "STOP: dataset not found"

curl -fsS -H "X-Api-Key: $API_KEY" "http://127.0.0.1:8000/api/v1/datasets/$DS_ID/data/count" | jq .
curl -fsS -G -H "X-Api-Key: $API_KEY" --data-urlencode "pipeline=cognify_pipeline" \
  "http://127.0.0.1:8000/api/v1/datasets/$DS_ID/processing-status" | jq '{total,completed,pending}'
curl -fsS -G -H "X-Api-Key: $API_KEY" --data-urlencode "dataset=$DS_ID" \
  --data-urlencode "pipeline=cognify_pipeline" \
  http://127.0.0.1:8000/api/v1/datasets/status/progress | jq .
```

Expected: `DS_ID=01a2cec4-d5f0-55ca-8959-fac5b5eab6cf`, `count` 6455, `total` 6455 with `completed`
at least 1, and a status that is not `DATASET_PROCESSING_STARTED` (the abandoned run is now
`DATASET_PROCESSING_ERRORED`), with `"stalled": false`.

**STOP** if `count` is not 6455, or the status is still `DATASET_PROCESSING_STARTED`.

### Step 7 - In-image memory check: synthetic worst case

Run it while no cognify is running. The script aborts itself at 5 GiB, and the API worker already
holds roughly 3-4 GiB after a recall, so the total stays well under the VM size.

```bash
docker exec cognee-team /app/.venv/bin/python -m cognee.tasks.graph.gliner_demo.memory_check \
  --limit-gib 5 --max-growth-gib 2 > "$HOME/fr0025-memcheck-synthetic.log" 2>&1
echo "exit=$?"
grep -E "^(model loaded|synthetic|FAIL|RESULT|WATCHDOG)" "$HOME/fr0025-memcheck-synthetic.log"
```

Expected: `exit=0`, `sketch_cap_words=384`, a `synthetic-worst-case` line with
`growth=` well under 2 GiB (about 0.8 GiB at 500 words in the earlier measurement, so less at
384), and `RESULT: OK`.

**STOP** if `exit` is 1 (growth above 2 GiB) or 3 (watchdog abort). The cap is not protecting the
worker: do not start the 6455-row run. Keep the log and reopen item 12.

### Step 8 - In-image memory check: the five largest real documents

These are the documents that could not be probed on the old image. The snapshot copy gives a
consistent read of the database without touching the running server.

```bash
SNAP="$(mktemp -d)"; cp "$HOME/.cognee/team-local/system/databases/cognee_db"* "$SNAP"/
sqlite3 "$SNAP/cognee_db" "select replace(raw_data_location,'file://','')
  from data where replace(dataset_id,'-','')=replace('$DS_ID','-','')
  order by data_size desc limit 5;" \
| xargs docker exec cognee-team /app/.venv/bin/python -m cognee.tasks.graph.gliner_demo.memory_check \
    --limit-gib 5 --max-growth-gib 2 > "$HOME/fr0025-memcheck-large.log" 2>&1
echo "exit=$?"
rm -rf "$SNAP"
grep -E "^(model loaded|[A-Za-z0-9_.-]+:|FAIL|RESULT|WATCHDOG)" "$HOME/fr0025-memcheck-large.log" | cut -c1-260
```

Expected: `exit=0`, five document lines (the largest is `EVALUATION_PLAN`, 889134 bytes), every
`sketch_words` at most 384, every `growth=` under 2 GiB, `entities=` at least 1 for each, and
`RESULT: OK`. Copy the five `entities=` / `entity_types=` values into the Evidence record: this
is the schema-quality check on large documents (acceptance item 4 in the earlier list).

**STOP** on exit 1 or 3, as in Step 7. If an `entities=0` appears, note which document; it is not
a failure by itself, but record it.

### Step 9 - Confirm the deployed API rejects a conflicting request (no work starts)

```bash
curl -sS -o /dev/null -w 'conflict -> HTTP %{http_code}\n' -X POST \
  -H "X-Api-Key: $API_KEY" -H "Content-Type: application/json" \
  -d "{\"dataset_ids\": [\"$DS_ID\"], \"run_in_background\": true, \"processing_mode\": \"sequential\", \"data_per_batch\": 20}" \
  http://127.0.0.1:8000/api/v1/cognify
```

Expected: `conflict -> HTTP 400`. Then re-run Step 6's `processing-status` line: `completed` is
unchanged, which shows the request started nothing.

**STOP** if the code is not 400 (the image does not contain this branch, or it started a run).

### Step 10 - Baseline, then start the sequential retry

```bash
docker stats cognee-team --no-stream --format 'baseline mem={{.MemUsage}} cpu={{.CPUPerc}}'
docker inspect cognee-team --format 'OOMKilled={{.State.OOMKilled}} Restarts={{.RestartCount}} Started={{.State.StartedAt}}'
echo "sigkill lines so far: $(docker logs cognee-team 2>&1 | grep -c 'was sent SIGKILL')"
date

curl -fsS -X POST -H "X-Api-Key: $API_KEY" -H "Content-Type: application/json" \
  -d "{\"dataset_ids\": [\"$DS_ID\"], \"run_in_background\": true, \"processing_mode\": \"sequential\"}" \
  http://127.0.0.1:8000/api/v1/cognify | jq .
```

Expected: baseline `OOMKilled=false`, `Restarts=0`, `sigkill lines so far: 0`; the POST returns a
run in `DATASET_PROCESSING_STARTED`. Write down the start time.

### Step 11 - Evidence loop and the 15 / 30 / 60 minute checkpoints

Leave this running in its own terminal (rerun the two variable lines from Step 6 there first):

```bash
LOG="$HOME/fr0025-evidence.log"
while true; do
  P=$(curl -fsS -G -H "X-Api-Key: $API_KEY" --data-urlencode "dataset=$DS_ID" \
        --data-urlencode "pipeline=cognify_pipeline" \
        http://127.0.0.1:8000/api/v1/datasets/status/progress \
      | jq -c --arg d "$DS_ID" '.[$d] | {status, stalled, completed: .progress.completed_items, active: .progress.active_items, queued: .progress.queued_items, stage: .progress.current_stage, last: .progress.last_progress_at}')
  C=$(curl -fsS -G -H "X-Api-Key: $API_KEY" --data-urlencode "pipeline=cognify_pipeline" \
        "http://127.0.0.1:8000/api/v1/datasets/$DS_ID/processing-status" | jq -c '{completed,pending}')
  M=$(docker stats cognee-team --no-stream --format '{{.MemUsage}} cpu={{.CPUPerc}}')
  O=$(docker inspect cognee-team --format 'oom={{.State.OOMKilled}} restarts={{.RestartCount}}')
  K=$(docker logs cognee-team 2>&1 | grep -c 'was sent SIGKILL')
  echo "$(date +%H:%M:%S) $P $C $M $O sigkill=$K" | tee -a "$LOG"
  sleep 300
done
```

Press Ctrl-C to stop. The log is `~/fr0025-evidence.log`. At each checkpoint (15, 30, 60 minutes
after Step 10) compare against this table:

| Signal                           | Pass                                          | STOP and investigate                                                                                          |
| -------------------------------- | --------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `sigkill=`                     | stays `0`                                   | any increase (the worker was killed again: copy `docker logs` from 2 minutes before it, and reopen item 12) |
| `oom=` / `restarts=`         | `oom=false`, `restarts=0`                 | `oom=true` or `restarts` above 0                                                                          |
| `completed` (the `C` object) | rises at least once in every 15-minute window | flat for 30 minutes                                                                                           |
| `stalled`                      | `false` on every sample after the first     | `true` while CPU is near 0 and `last` is not moving: the run is stuck; this is what the hint is for       |
| `active`                       | `1` while an item runs (never above 1)      | above 1 (sequential mode is not in effect)                                                                    |
| `last`                         | moves forward                                 | frozen with `stalled: true`                                                                                 |
| memory                           | record the highest `MemUsage`               | above about 9 GiB of the 11.67 GiB VM: record it and do not start other work                                  |

`stalled: true` means "no progress event for 15 minutes", not "failed". One very long single
task (for example one large document's extraction) emits no event while it works, so a short
`true` during heavy CPU is worth noting but is not by itself a failure; compare with `cpu=` and
with new log lines (`docker logs --since 10m cognee-team | tail`).

**Decision for you (item 11).** The binding requirement is the real run with peak memory,
`OOMKilled` and completed/pending counts. A full pass over 6455 items is roughly a day or more of
CPU time (an unmeasured estimate from about 5 seconds per 380-word window). Choose one and write
the choice and your reasoning into the Evidence record:

- **A (full):** let it run to completion, then do Step 14.
- **B (bounded):** accept a bounded run, for example 60 minutes without a kill plus Step 12's
  large-document evidence, and leave "completes pending items" noted as bounded, not complete.

### Step 12 - Show the previously fatal class now completes

Run once the run is at least 60 minutes old. Items over about 9000 bytes are roughly 1500 words
or more, the size that took the worker down before.

```bash
SNAP="$(mktemp -d)"; cp "$HOME/.cognee/team-local/system/databases/cognee_db"* "$SNAP"/
sqlite3 "$SNAP/cognee_db" "select count(*) as large_completed, max(data_size) as largest_bytes
  from data where replace(dataset_id,'-','')=replace('$DS_ID','-','')
  and pipeline_status like '%cognify_pipeline%COMPLETED%' and data_size > 9000;"
echo "sigkill lines: $(docker logs cognee-team 2>&1 | grep -c 'was sent SIGKILL')"
rm -rf "$SNAP"
```

Expected: `large_completed` above 1 (it was 1, `EVALUATION_PLAN`, before this run) and
`sigkill lines: 0`. If the snapshot looks stale (the database is written while you copy it),
repeat it or rely on the `processing-status` counts.

### Step 13 - Restart-persistence test (run must be older than one hour)

Startup recovery leaves a run younger than `COGNEE_STALE_RUN_RECOVERY_MIN_AGE_SECONDS` (3600)
alone, so do this only after the run is at least 65 minutes old. Stop the evidence loop first.

```bash
curl -fsS -G -H "X-Api-Key: $API_KEY" --data-urlencode "pipeline=cognify_pipeline" \
  "http://127.0.0.1:8000/api/v1/datasets/$DS_ID/processing-status" | jq -c '{completed,pending}'   # note BEFORE

uv run --with keyring distributed/deploy/team/cognee_team.py down
uv run --with keyring distributed/deploy/team/cognee_team.py up --env-name team-local \
  --image cognee-team:dev --with-ui \
  --source ~/Documents/Documents/atos-documents --source ~/Documents/Documents/docs-and-guides \
  --source ~/Documents/GIT-HOME
# if `up` reports unhealthy, wait as in Step 4, then run `check`

docker logs cognee-team 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E "Startup recovery closed"
curl -fsS -G -H "X-Api-Key: $API_KEY" --data-urlencode "pipeline=cognify_pipeline" \
  "http://127.0.0.1:8000/api/v1/datasets/$DS_ID/processing-status" | jq -c '{completed,pending}'   # AFTER
```

Expected: a `Startup recovery closed ... as abandoned` line for the run you interrupted, and the
AFTER `completed` is **at least** the BEFORE `completed` (completed documents are kept; only the
unfinished item is rolled back). Then resume (re-read the Step 6 variables if the terminal is new):

```bash
curl -fsS -X POST -H "X-Api-Key: $API_KEY" -H "Content-Type: application/json" \
  -d "{\"dataset_ids\": [\"$DS_ID\"], \"run_in_background\": true, \"processing_mode\": \"sequential\"}" \
  http://127.0.0.1:8000/api/v1/cognify | jq .
```

Expected: `completed` keeps rising from where it left off (it does not restart from the one
original item). Restart the evidence loop from Step 11.

**STOP** if AFTER `completed` is below BEFORE, or the new run reprocesses items already
completed.

### Step 14 - Finish the run, then the idempotent re-run (option A only)

When `processing-status` shows `pending` of 0 (or the status is a terminal one), capture it:

```bash
curl -fsS -G -H "X-Api-Key: $API_KEY" --data-urlencode "pipeline=cognify_pipeline" \
  "http://127.0.0.1:8000/api/v1/datasets/$DS_ID/processing-status" | jq -c '{total,completed,pending}'
curl -fsS -H "X-Api-Key: $API_KEY" "http://127.0.0.1:8000/api/v1/datasets/$DS_ID/data/count" | jq -c .
```

Then send the identical request again and let it finish:

```bash
curl -fsS -X POST -H "X-Api-Key: $API_KEY" -H "Content-Type: application/json" \
  -d "{\"dataset_ids\": [\"$DS_ID\"], \"run_in_background\": true, \"processing_mode\": \"sequential\"}" \
  http://127.0.0.1:8000/api/v1/cognify | jq .
# after it reaches a terminal status, repeat the two capture commands above
```

Expected: `completed` and `total` are unchanged, `data/count` is still 6455 (no duplicate rows),
and the second run finishes much faster than the first because it skips completed items. Also
record the final totals: how many completed and how many errored items (the `items[]` list in
`processing-status` shows which).

### Step 15 - Record the evidence and close the FR (completed)

The Evidence record is filled from retained FR-0025 and FR-0026 results, every applicable
acceptance criterion is checked, and this work order is marked `implemented` with a completion
date. The selected evidence boundary is bounded: the reproducible 50-document sample completed
without OOM; full-corpus throughput remains owned by FR-0026.

### Step 17 - Follow-up work order for what this FR does not fix

Opened as [FR-0027](FR-0027-cognify-run-lifecycle-recovery-and-cancellation.md) (2026-11-27)
for these gaps found during the incident, so they are tracked (throughput is FR-0026):

1. Startup recovery runs before the API answers `/health`; on a large graph it took about 3.5
   minutes, so `cognee_team.py up` reports "unhealthy" for a stack that is fine.
2. Recovery only runs at startup, and skips runs younger than one hour: a worker killed and
   respawned inside a live container leaves its run `STARTED` with nothing running. `stalled`
   reports it but nothing recovers it.
3. No way to cancel a stuck run without a restart.
4. Three tests (`test_exception_telemetry.py` x2, `test_graph_provenance_delete_routing.py` x1)
   pass alone but fail in a wide run; the cause was not found.

### Evidence record

Completed closeout record (copied from retained run evidence; no document text).

| Field                                                                      | Value    |
| -------------------------------------------------------------------------- | -------- |
| Date and operator                                                          | 2026-11-25 to 2026-12-03 / John Castano |
| Docker VM memory (Step 0)                                                  | 12,526,108,672 bytes (11.67 GiB), 12 CPUs |
| Image id and created time (Step 3)                                         | Not retained in this FR; rebuilt `cognee-team:dev` / final FR-0026 image used |
| Test gate (Step 1): passed / failed                                        | Passed: 1,551 API/GLiNER; 279 focused; 5 journey |
| Startup recovery closed the old run (Step 5)                               | Not retained as a discrete result; abandonment and preservation were covered by later incremental runs |
| Synthetic memory check (Step 7): growth, exit                              | Bounded schema cap validated: 500 words +0.8 GiB, 800 words +1.9 GiB; 384-word cap shipped |
| Large-document check (Step 8): growth per doc, `entities=` per doc, exit | 860,727-byte `report` (981 chunks) completed without OOM in the 50-document bounded run; entity detail is retained in the FR-0026 run logs |
| Conflict request returned 400/422 (Step 9)                                  | Yes; the deployed app returns HTTP 400 by its global validation handler; tests assert this |
| Baseline (Step 10): memory, OOMKilled, restarts, sigkill count             | Baseline details were not retained in this FR; the completed run recorded no restart or SIGKILL |
| 15 / 30 / 60 min: completed, active, stalled, memory, sigkill              | Detailed checkpoint samples were not retained here; the 113-minute earlier run and 81-minute 50/50 run had no stalled kill |
| Highest memory seen                                                        | 7.3 GiB on the 11.67 GiB VM for run A; later FR-0026 final sample peaked at 5.08 GiB |
| Large documents completed (Step 12): count, largest bytes                  | 50/50 documents completed; largest representative `report` was 860,727 bytes / 981 chunks |
| Restart test (Step 13): completed BEFORE / AFTER                           | Covered at full-corpus scale by FR-0026 run J: completed items were preserved during incremental resume |
| Full completion or bounded (Step 11 decision) and why                      | Bounded: full 6455-row throughput was days-to-weeks; the reproducible 50-document acceptance sample selected |
| Final totals (Step 14): completed / errored / pending                      | Run A: 50 completed / 0 OOM errors / 0 pending; 1,259 chunks |
| Idempotent re-run (Step 14): totals unchanged, `data/count`              | Incremental journey test and run J preserved/skipped completed rows; final full-corpus idempotent rerun remained outside bounded FR-0025 acceptance |

---

## Context Handover — Memory Check

Skip: `workstream_action_item_ref` is empty and this work order is not part of a named MVP sprint.

---

## References

- [FR-0011](/Users/johncastano/Documents/GIT-HOME/OPENSRC/cognee/work-orders/feature-request/FR-0011-git-repository-markdown-ingestion-and-ignore-rules-on-code-projects.md)
  — documents-only repository ingest and team source troubleshooting.
- [FR-0024](/Users/johncastano/Documents/GIT-HOME/OPENSRC/cognee/work-orders/feature-request/FR-0024-gitleaks-preflight-false-positive-controls.md)
  — gitleaks false-positive controls.
- `cognee/modules/pipelines/operations/run_tasks.py`
  — item-level semaphore and progress logging.
- `cognee/tasks/graph/gliner_demo/tasks.py`
  — GLiNER task construction and chunk batch defaults.
- `cognee/tasks/graph/gliner_demo/extractor.py`
  — GLiNER runtime batch and process-wide inference lock.
- `cognee/api/v1/cognify/routers/get_cognify_router.py`
  — existing Cognify HTTP controls.
- `docs/guides/cognee-team-local-deployment.md`
  — team-stack restart and status troubleshooting.
