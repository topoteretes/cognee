---
name: FR-0032-folder-drift-detection-and-sync
primary: cognee/modules/integrations/local_folder/
tests: cognee/tests/unit/modules/integrations/local_folder/
skills: cognee-ingestion, cognee-forget, cognee-server, cognee-permissions
status: in-progress
priority: High
sprint: Q4-2026-December
assignee: John Castano
completed_on:
completion_evidence: >-
  Acceptance audit 2026-12-15: 20 of 53 criteria verified [x] with citations
  inline (unit/integration tests + live team-stack runs); 33 remain open —
  mostly implemented-but-unverified concurrency/stop/policy-tick behavior,
  live planted-secret and remount evidences, CLI subcommand tests, UI rebind
  button, per-file drill-down, dataset-page per-document actions, `stalled`
  surfacing, and the recorded 16 GB E2E list. Status therefore stays
  in-progress (not Implemented). Code for P1-P4 is in place; the remaining
  work is verification hardening plus the three UI gaps named above.
  Live-verified highlights: detected tiles 2,023 → 6 top-level roots;
  credentials-key provisioning (create 500 fix); check owner-key fix;
  serviceNow create+adopt+preview+apply lands new files as documents;
  steady-state preview unchanged=3, incomplete=0, scan passed.
workstream_action_item_ref:
---

# Feature Request: Folder sources — drift detection, sync and scheduling from the UI, API and CLI

**ID:** FR-0032
**Status:** Draft
**Priority:** High
**Raised by:** John Castano
**Date:** 2026-12-14 (v2, rewritten after a grill-me design session the same day)
**Target milestone:** Q4-2026
**Sprint:** Q4-2026-December
**Assignee:** John Castano

---

## Problem

The team ingests host folders into the team-local stack and keeps editing them. Two things are
missing: cognee cannot bring a dataset back in line with the folder it came from, and the cognee
UI cannot do any of the folder work the CLI does. All of the following was verified by reading the
code on 2026-12-14.

### 1. Re-ingesting a folder does not track drift

| File on disk since the last ingest | What a re-ingest does | Evidence |
|---|---|---|
| New | Added and cognified | `cognee/tasks/ingestion/resolve_data_directories.py` |
| Unchanged | No-op (content-hash dedup, no LLM call) | `cognee/tasks/ingestion/refuse_changed_existing_documents.py` (module docstring) |
| Changed (same path) | **The whole request is refused**: HTTP 409 `DocumentUpdateRequiredError` listing every changed file; nothing is written, so new files are not added either | `cognee/api/v1/add/add.py:476`, `cognee/api/v1/exceptions/exceptions.py:97`, `cognee/tests/e2e/incremental_update/test_add_existing_document.py:101` |
| Deleted | **Nothing**: document, chunks, entities and vectors stay and keep answering `recall()` | No reconcile exists for plain directories; stated in `cognee/tasks/ingestion/connectors/obsidian.md` |
| Renamed / moved | New document at the new path; the old one stays | Origin key is `Data.original_data_location` |

The manual fix-up is one call per file (`update()` / `PATCH /api/v1/update` per changed file,
`forget()` / `DELETE /api/v1/datasets/{dataset_id}/data/{data_id}` per removed file), and the
operator has to find those files by hand. `scripts/cognee_ingest.py` does not handle the 409
(`post_remember_request`, `scripts/cognee_ingest.py:631`), so **one edited file blocks every later
ingest of its folder**.

### 2. The tuned low-memory ingest exists only on the CLI

The team runs a 16 GB host with this stack start (runbook `docs/guides/cognee-team-local-deployment.md`):

```bash
COGNIFY_PROCESSING_MODE=sequential COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH=16 \
KUZU_BUFFER_POOL_SIZE=4294967296 \
uv run --with keyring distributed/deploy/team/cognee_team.py up --env-name team-local \
  --image cognee-team:dev --timeout-seconds 600 \
  --source ~/Documents/Documents/atos-documents \
  --source ~/Documents/Documents/docs-and-guides \
  --source ~/Documents/GIT-HOME
```

- These variables become **server defaults** for every request, the UI's included
  (`distributed/deploy/team/docker-compose.yml:43-68`). Per-request overrides already exist on
  `POST /api/v1/remember` (`processing_mode`, `data_per_batch`, `chunks_per_batch`,
  `documents_only`, `run_in_background`; `cognee/api/v1/remember/routers/get_remember_router.py:215-278`)
  and `POST /api/v1/cognify` (`cognee/api/v1/cognify/routers/get_cognify_router.py:109-143`).
- The **safety preflight runs only on the host**, in `scripts/cognee_ingest.py main()`
  (`:770-880`): team `check`, `/sources/<n>` slot and escape check, file-path refusal,
  local `.cogneeignore` re-include conflict against `global.cogneeignore`, a **Gitleaks 8.30.1 scan**
  with the reviewed-fingerprint file `<state-root>/gitleaks.ignore` (`run_gitleaks_scan`, `:458`),
  and a skip summary scraped from the server log. A UI-started ingest bypasses all of it.

### 3. The UI cannot do folder work

Mapped from `cognee-frontend/src` on 2026-12-14:

| Capability | UI today | Evidence |
|---|---|---|
| Add data | Browser file bytes only; no folder picker, no server path, no `/sources` view | `modules/ingestion/addFiles.ts:41-83`, `modules/ingestion/rememberData.ts` |
| Processing options | `chunksPerBatch`/`chunkSize` from stored settings; no processing mode, `data_per_batch` or `documents_only` | `modules/datasets/cognifyDataset.ts:34-65` |
| Progress / stop | Polls `/v1/datasets/status`; no progress, no `stalled`, **no cancel** | `modules/datasets/pollDatasetStatus.ts` |
| Documents | List, delete item, delete dataset; **no update, no raw view** | `modules/datasets/deleteDatasetData.ts`, `app/(app)/datasets/[id]/DatasetDetailPage.tsx` |
| Scheduling | None | `app/(app)/integrations/` has connector cards and Sync, no policy calls |

### Existing patterns reviewed

- **Obsidian connector** (`cognee/tasks/ingestion/connectors/obsidian.md`, upstream PR
  topoteretes/cognee#6241): the only local-folder sync with forget-on-delete. It is SDK only,
  `*.md` only, does not apply `.cogneeignore`, and has no UI. Its safety rules (complete listing
  before any forget, refuse an empty or unmounted root) are reused here.
- **Integrations framework** (`cognee/modules/integrations/`): connections
  (`IntegrationCredential`), a provider registry, `sync_now`, an opt-in in-process scheduler with
  per-connection policies, pause and resume (`sync_policy/`, `scheduled_sync.py`,
  `docs/integration-sync-schedule.md`), sync progress (`sync_progress.py`), generic routes
  (`cognee/api/v1/integrations/routers/get_integrations_router.py`) and UI connector cards
  (`cognee-frontend/src/app/(app)/integrations/`). **This FR builds on it.**
- **Upstream and cognee-community** (searched 2026-12-14): no local-folder sync, watch mode or
  drift report. Related open issue topoteretes/cognee#5943: a stored document whose file vanished
  fails later cognify runs.

**Cost of not doing this:** datasets drift from their sources without any signal, answers cite
deleted or outdated documents, re-ingest fails as soon as one file is edited, and the UI cannot
run the tuned, scanned ingest the team relies on.

---

## Decisions

Settled by code evidence:

| # | Decision | Evidence |
|---|---|---|
| E1 | The sync engine runs **on the server**. The UI talks only to the API, so a host script cannot serve it; `cognee_ingest.py` becomes a thin client of the same API. | UI calls only `/v1/*` |
| E2 | Scheduling runs **on the server** (a browser cannot install launchd or cron). | — |
| E3 | Low-memory processing defaults already reach UI runs through server env. The UI needs per-source option controls, not new env plumbing. | `docker-compose.yml:43-68` |
| E4 | Deployment-level memory settings (`KUZU_BUFFER_POOL_SIZE`, `LANCEDB_COMPACTION_*`, `PIPELINE_COMPACTION_*`) stay container env set by `cognee_team.py up`; the UI shows them read-only. | `docker-compose.yml:52-68` |
| E5 | The team API runs one gunicorn worker, which satisfies the scheduler's one-process-per-database rule and FR-0027's "this API process" cancel. The team compose pins `INTEGRATIONS_SYNC_SCHEDULER_ENABLED=true`, and `cognee_team.py check` verifies it and the single worker. | `entrypoint.sh:59-62`, `scheduled_sync.py` |
| E6 | The registry and the scheduler start syncs through `OAuthIntegration.sync_now`, but `OAuthIntegration` has abstract OAuth methods (`authorize_url`, `exchange_code`, `parse_installation`, `frontend_base_url`) a local folder cannot implement. Split a non-OAuth base (`Integration`: `sync_now`, `list_resources`, `dataset_name`, `forget_related_data`, …) out of `OAuthIntegration(Integration)`, and type the registry on `Integration`. The OAuth routes keep refusing a provider that is not an `OAuthIntegration` (404). | `cognee/modules/integrations/base.py:97-266`, `registry.py` |
| E7 | `update()`'s full-rebuild fallback calls `cognify()` without `processing_mode`, `data_per_batch` or `chunks_per_batch`, so a source's overrides would be lost on that path. `update()` (SDK and `PATCH /api/v1/update`) gains these three arguments and forwards them. | `cognee/api/v1/update/update.py:385` |
| E8 | **Unpinned adds dedupe by content hash** within (dataset, owner, tenant) and reuse that row, rewriting its origin. A renamed file with identical bytes would therefore take over the old row, and the forget of the "missing" old path would delete it. Every add a sync makes is **pinned** to a deterministic id, `uuid5(source_id, relative_path)`. | `cognee/tasks/ingestion/ingest_data.py:375-400` |
| E9 | **Caller metadata can claim any origin**: `external_metadata.source_uri` is taken first (`_source_uri_from_input`). Membership in a source is therefore a **server-maintained table**, never inferred from `_cognee.source_uri`. Legacy adoption uses only `Data.original_data_location` as a canonical `file://` URI with a literal prefix match. | `cognee/tasks/ingestion/ingest_data.py:145-161` |
| E10 | **Background `remember` cognifies in the foreground** of its task (`cognify(run_in_background=False)`), so FR-0027 cancel cannot reach it. The sync's add phase calls `add()` and then `cognify(run_in_background=True, ...)`, awaiting the terminal state, so the run is registered for cancel. | `cognee/api/v1/remember/remember.py:2494-2507` |
| E11 | **The generic disconnect route can delete a whole dataset** (`delete_data=true` calls `forget(dataset=integration.dataset_name(...))`). `LocalFolderIntegration.dataset_name()` returns `None`, so that path refuses with 400. Removing a source's documents goes only through the `local_folder` route, which forgets member rows one by one. | `cognee/api/v1/integrations/routers/get_integrations_router.py:1583-1633` |
| E12 | **The listing helpers swallow walk errors**: `os.walk()` is called without `onerror`, so an unreadable subtree vanishes silently, and its documents would look missing. The sync uses a fail-closed listing mode that raises on any traversal or stat error. | `cognee/tasks/ingestion/resolve_data_directories.py:58-80` |
| E13 | **Scheduler and policy routes** call `sync_now(credential)` with no mode, and resolve providers through `_integration_or_404` (typed `OAuthIntegration`), with `account_id` = `provider_account_id`. `sync_now` means apply. `_integration_or_404` returns `Integration`; OAuth-only routes use a separate OAuth resolver that 404s non-OAuth providers. `provider_account_id` is the source's own UUID. | `scheduled_sync.py:42-57`, `get_integrations_router.py:350-365` |
| E14 | **A later unpinned upload can dedupe into a member row** (same content hash), so a sync would later forget the user's upload. Unpinned ingestion's hash dedup (`identify_many`) excludes rows that are source members; an upload with a member's bytes becomes its own row. | `cognee/tasks/ingestion/ingest_data.py:375-400` |
| E15 | **`cognify()` selects whole datasets only**, while `run_pipeline` accepts explicit `data` items. A dataset-wide cognify inside a sync, or inside `update()`'s full rebuild, would process other unfinished documents (uploads, other sources) with this source's options. `cognify()` gains a `data_ids` selection passed to `run_pipeline(data=...)`, still a background run that FR-0027 can cancel; the sync and `update()`'s rebuild pass exactly their documents. | `cognee/api/v1/cognify/cognify.py:415`, `cognee/modules/pipelines/operations/pipeline.py:198-235`, `update.py:385` |

Decided by the owner in the grill-me session (2026-12-14):

| # | Decision |
|---|---|
| D1 | A folder source is a **`local_folder` connector** in the integrations framework: one connection row per (root, dataset), reusing `sync_now`, the scheduler, pause/resume and progress. |
| D2 | **Gitleaks runs on the server** for every sync (UI, CLI, schedule). Gitleaks 8.30.1 is baked into the team image, checksum-pinned. Allowlist generation moves from `scripts/cognee_ingest.py` into one cognee module shared by server and CLI. `<state-root>/gitleaks.ignore` is mounted **read-only**, so accepting a finding stays a manual host review. The CLI host scan is removed. **Unreviewed findings block the whole run** (no add, update or forget). Refined by the design review and confirmed by the owner (2026-12-14): a sync scans the staged copies of exactly the files it ingests (see Run state machine), so the scanned bytes are the ingested bytes; unchanged members are not rescanned. |
| D3 | The UI picks a root by **browsing the `/sources` mounts** server-side (directories only, inside `COGNEE_ALLOWED_LOCAL_FILE_ROOTS`, no symlinks, ignored folders marked). No typed paths. Mounts change only through `cognee_team.py up`; the three-slot bound is kept. A **browser folder upload** (`webkitdirectory`) is added as a one-shot, non-synced ingest. |
| D4 | Processing options are **stored on the source and used by every run**: `documents_only`, `processing_mode`, `data_per_batch`, `chunks_per_batch`, `node_set`, `exclude`. Unset means the server default, shown as "server default (value)". No per-run overrides. Syncs always run in the background. **`exclude` is editable in the UI** (inline-exclude layer); a `!` re-include that clashes with `global.cogneeignore` is rejected. |
| D5 | **Cooperative Stop**: after Stop no new action starts; an in-flight add-phase cognify is cancelled through FR-0027 (unfinished items rolled back, completed kept); an in-flight `update()` or forget finishes; a run stopped before the forget phase forgets nothing. **One active sync per source**: a manual run while active is 409; a scheduled slot during a run is skipped and logged. **A busy dataset is waited for** on the per-dataset pipeline lock. Pause stops future slots only. |
| D6 | Per-document actions. Folder-synced: **Resync**, **Forget and exclude**, plain **Forget** with a "the next sync adds it back" warning. Uploads and other origins: **Replace file** (`PATCH /api/v1/update`, keeps `data_id`), **Forget**. All: **View raw**, origin badge, **multi-select Forget** with a confirmation listing every item. Gated by dataset permission. |
| D7 | Every run (preview, manual, scheduled) is **stored** with trigger, actor, effective options, scan result, per-class counts, the skip summary and **per-file rows**, served by a paged API. **Apply reclassifies** at apply time and shows the difference from the preview. **All run records are kept.** Scheduled failures show a badge on the source and the dataset; no email or Slack. |
| D8 | **Mount pin**: `cognee_team.py up` passes `COGNEE_SOURCE_n_HOST` into the API container; a source records its slot's host path; any run refuses "mount changed" on mismatch; the UI **Rebind** confirms a new mount and forces a preview. **Adoption**: a source created on an already-ingested root adopts its rows, and its first run is a forced preview. |
| D9 | CLI: **subcommands in `scripts/cognee_ingest.py`** over REST; `cognee-cli` unchanged. **Split upstream stance**: the generic engine and UI are upstream-candidate (usable without the team stack; mount pin optional; a no-op preflight hook by default); the team pieces are proprietary, with Gitleaks as the team's preflight hook. |
| D10 | **One umbrella FR, phases P1-P4**, each shippable with its own acceptance criteria. Verification: automated tests per phase plus a **recorded end-to-end run on the 16 GB host**. |

---

## Proposed Solution

### Overview

A **folder source** binds one root directory to one dataset with stored options and an optional
schedule. A **sync** of a source lists the files ingest would take, compares them with the rows
that came from that root, and applies the difference. The UI, the team CLI and the scheduler all
start the same server-side sync through one REST API, so their behaviour cannot diverge.

```text
UI (Integrations > Local folders, Dataset page)   scripts/cognee_ingest.py (P3)   scheduler tick
                  \                                        |                          /
                   +---------------- REST /api/v1/integrations/local_folder/... ----+
                                                  |
                               LocalFolderIntegration.sync_now(credential)        (apply)
                               LocalFolderIntegration.preview(credential)         (preview)
                                                  |
   guards -> classify -> preflight hook (Gitleaks on team) -> add -> update -> forget -> record run
```

### Data model

- **Connection** = `IntegrationCredential` with `provider="local_folder"`,
  `provider_account_id = <source UUID>` (minted at creation; it is the `account_id` the generic
  policy routes take, E13), `auth_type="none"`, and an encrypted empty payload in `ciphertext`
  (the column is non-null). Non-secret fields in `provider_metadata`: `root_uri`
  (`file:///sources/<n>/...`), `dataset_id`, `slot`, `slot_host_path` (D8), `options` (D4),
  `requires_preview`, `preview_generation` (incremented on create, adopt and rebind).
  Changing the root or dataset of a source is not supported: create a new source.
- **Roots never overlap.** Within one dataset, a new source is rejected (409) when its canonical
  root equals, contains, or is contained by an existing source's root. The check and the insert
  are serialized per dataset: `SELECT ... FOR UPDATE` on the dataset row on PostgreSQL and a
  `BEGIN IMMEDIATE` write transaction on SQLite, so two concurrent creates cannot both pass. On
  the team stack a root must resolve to exactly one slot (`/sources/<n>` or below); the aggregate
  `/sources` is rejected.
- **Membership** = new table `local_folder_source_members` (source id, `data_id`, relative path,
  content hash at last apply, scan-time hash, `processed` flag). Maintained only by the server
  (adds, updates, forgets, adoption). It is the **only** input to classification and every
  destructive action (E9). A `data_id` belongs to at most one source.
- **Schedule** = the existing `integration_sync_policies` row for the connection (interval,
  weekdays, timezone, pause). No new scheduler.
- **Run record** = new tables (Alembic revision), `local_folder_sync_runs` and
  `local_folder_sync_run_files`:
  - run: id, connection id, dataset id, mode (`preview`/`apply`), trigger (`ui`/`cli`/`schedule`/`api`),
    actor user id, effective options (stored values merged with server defaults),
    `preview_generation`, `baseline_preview_run_id` (apply only), state, phase, scan result
    (status, finding count, report reference), per-class counts (`new`, `changed`, `unchanged`,
    `incomplete`, `missing`, `skipped` by reason), applied counts, error class and scrubbed
    message, the `pipeline_run_id`s it started, started/ended timestamps.
  - file row: run id, relative path, class, planned action, outcome (`applied`, `failed`,
    `not_run`), `data_id`, error class. Rows are never deleted (D7).
  - Whether the run record should instead extend `sync_progress`'s `PipelineRun` snapshot is an
    implementation choice; the paged per-file API and the fields above are the contract.

### Classification

For one source: list the files under the root with the same selection ingest uses
(`list_local_directory_files` or `list_repository_documents` when `documents_only`, through
`CogneeIgnore`: built-ins, global `~/.cognee/.cogneeignore`, the root's `.cogneeignore`, then the
source's `exclude` as the inline layer), in a **fail-closed mode** that raises on any walk or stat
error (E12). Read the source's **membership rows** (E9). Then:

| Class | Rule | Action (apply) |
|---|---|---|
| new | listed, not a member | stage, scan, add **pinned** to `uuid5(source_id, relative_path)` (E8), then cognify those documents |
| changed | member, file hash differs from the member's stored hash | stage, scan, `update(data_id, staged path, dataset_id, <options>)` |
| incomplete | member, hash unchanged, but the document has no cognify completion stamp (an earlier run was stopped or failed) | cognified with this run's documents (E15) |
| unchanged | member, same hash, processed | none |
| missing | member, not listed (deleted, moved, now ignored) | `forget(data_id, dataset_id)`; membership row removed |
| skipped | not listed by the ignore or loader rules | none; counted by reason |

A rename is missing + new; because the add is pinned, the new row never reuses the old one, and
the forget removes only the old row. Rows that are not members (uploads, raw text, other sources,
anything whose origin was supplied by a caller) are never read or touched.

**Adoption** (create and Rebind): rows in the dataset owned by the source's user whose
`Data.original_data_location` is a canonical `file://` URI under `root_uri + "/"` (literal string
prefix, no `LIKE` wildcards, percent-encoding normalised) and that belong to no other source
become members. Adoption writes membership only; the first apply needs a current preview.

### Run state machine

```text
queued -> guards -> classify -> preflight -> [preview: done]
                                          -> add -> update -> forget -> done
any phase -> failed | blocked (guard or secret scan; nothing applied) | stopped (D5)
```

**Lock boundary.** An apply holds the dataset's `dataset_lock` from classification to the end of
forget (`cognee/infrastructure/locks/dataset_lock.py`: re-entrant per execution context, so the
run's own add, update and cognify calls re-enter it). A busy dataset is waited for (D5), and no
other writer can change a member row between classification and the action on it. A preview takes
no lock; its counts are advisory and Apply reclassifies (D7).

**Guards** (all runs; nothing is applied on refusal; the run closes `blocked` with the reason):

- root missing or not a directory;
- root resolves outside one slot (team stack) or outside `COGNEE_ALLOWED_LOCAL_FILE_ROOTS`;
- slot host path differs from `slot_host_path` (`mount changed`, D8), or the pin is missing on a
  team-stack source;
- the listing raised (fail-closed listing, E12);
- **the slot is not configured** (team stack: `COGNEE_SOURCE_n_HOST` empty, so `/sources/<n>` is
  the empty placeholder volume) or **the root directory has no entries at all while the source has
  members** (the signature of a mount that did not come up; the Obsidian rule). A root with
  entries but no eligible file is reconciled normally: its members are missing and forgotten;
- **a scheduled apply that would forget every member** is blocked ("would forget all documents;
  run it manually"). This is not a numeric cutoff: it is the one outcome a lost or stubbed mount
  produces. A manual apply (after its preview) carries it out, so forget-on-every-sync still holds
  (confirmed by the owner, 2026-12-14);
- apply while `requires_preview` is true (see Preview validity); a scheduled apply in that state
  is blocked and does not clear it;
- another run of this source is active (manual → 409, scheduled → slot skipped and logged);
- caller lacks write (add, update) or delete (forget) permission on the dataset. A scheduled run
  acts as the source's owner and re-checks that owner's permissions.

**Preview validity.** Every selection-affecting change increments `preview_generation`
atomically: create, adoption, Rebind, a `PATCH` of `exclude` or `documents_only`, and
Forget-and-exclude. Create, adoption, Rebind and those `PATCH` edits also set `requires_preview`.
Forget-and-exclude does not: it adds the file's relative path with glob characters escaped, so it
can only exclude that one already-forgotten file. Only a preview that ends `done` (not `blocked`,
`failed` or `stopped`) with the **current** `preview_generation` clears `requires_preview`; a
preview that started before any of those changes cannot clear the new requirement. An apply
records the latest `done` preview of the current generation as `baseline_preview_run_id`, and the
UI shows the difference between its counts and that preview's.

**Preflight hook.** A registered callable `(scan_dir, origin_map) -> PreflightResult`, where
`origin_map` maps each scanned file to its origin. The default is a no-op that passes. The team
stack registers the Gitleaks implementation (D2): it scans `scan_dir` with the generated
allowlist, translates paths through `origin_map` and `COGNEE_SOURCE_n_HOST` to host paths, applies
the read-only reviewed fingerprints, writes the redacted report (mode 0600) to a **per-run**
location, and returns `blocked` on any unreviewed finding.

**Scanned bytes are the ingested bytes (staged snapshot).** An apply copies every new and changed
file into a per-run staging directory on the server's writable data volume (mode 0700, never under
`/sources`), scans that directory, and gives the loaders, `add()` and `update()` the staged copies
only. The pinned row records its origin through server-set `source_uri` and the membership row.
What was scanned is therefore exactly what is ingested; a file edited on the host after staging is
simply a changed file on the next run. Staging, scanning and ingesting go in batches the
implementation sizes for disk use; each batch's staging is deleted when it finishes, and no file
is skipped. A preview scans the same way but ingests nothing. Unchanged members are not rescanned:
their bytes were scanned when they were ingested.

**Phase order and Stop.** Add (stage, scan, pinned `add()` calls, then
`cognify(data_ids=<this run's new and incomplete members>, run_in_background=True)` with the
source's options, awaited to its terminal state so FR-0027 cancel applies, E10, E15), then update
(stage, scan, one `update()` per changed file with the source's options, its full rebuild limited
to that document by E15; a result with `status="failed"` is a failed item), then forget (last).
Stop (D5) is checked before every file and every phase. After Stop is accepted no new action
starts: an in-flight cognify is cancelled through FR-0027 and awaited until its rollback ends; an
in-flight `update()` or a single in-flight forget finishes. A run stopped before the forget phase
forgets nothing; a run stopped during it records the forgets it already completed. The run closes
`stopped` with applied counts, and the next run reclassifies (incomplete members are cognified).

**After an apply** that changed anything, `improve()` runs as it does after `remember()`
(respecting `IMPROVE_AUTO_ENABLED`), so a synced dataset gets the same enrichment as a CLI ingest.

### Ingest preflight outside syncs

D2 removes the CLI host scan, so every other path that reads server files or uploaded bytes must
be scanned on the server too, before anything is stored or extracted:

- **One-shot path ingest** (`POST /api/v1/remember` and `/add` with a server path, as the one-shot
  `cognee_ingest.py` sends): the hook runs on the resolved paths in place; a block returns 400
  naming the scan status and run report. These rows keep their path origin (the one-shot 409
  change detection depends on it), so the scan-to-ingest window is the same as today's CLI and is
  documented as residual risk.
- **Uploads** to `add`/`remember`, including the new browser folder upload (D3): the hook runs on
  the staged upload bytes. Reviewed fingerprints are host paths, so a finding in an upload cannot
  be accepted; the upload is refused and the user removes the secret.
- **Replacements** through `PATCH /api/v1/update` (the UI's Replace file and any API caller): the
  hook runs on the staged replacement before **either** update branch loads or extracts it (the
  incremental branch does not go through `add()`, `cognee/api/v1/update/incremental.py:565-593`).
- **Fail closed.** The team compose sets `COGNEE_INGEST_PREFLIGHT=gitleaks`; the API refuses to
  start if that hook cannot load or the Gitleaks binary is missing or the wrong version.

### REST API (`/api/v1/integrations/local_folder/...`)

| Method and path | Purpose |
|---|---|
| `GET  /mounts` | The allowed roots and, on the team stack, each slot's host path |
| `GET  /browse?path=` | Subdirectories of a path inside the allowed roots, with ignored ones marked |
| `POST /sources` | Create (root, dataset, options); 409 on an overlapping root; adopts existing rows; sets `requires_preview` |
| `GET  /sources`, `GET /sources/{id}` | List and show, including last run, schedule, badges and `account_id` for the policy routes |
| `PATCH /sources/{id}` | Edit options (validated as the API validates them; `exclude` conflict check). A change to `exclude` or `documents_only` sets `requires_preview` |
| `POST /sources/{id}/rebind` | Accept a changed mount; re-adopts; sets `requires_preview` |
| `DELETE /sources/{id}?forget_documents=` | Remove the source. With `forget_documents=true`, forget **only member rows**, one by one, under the dataset lock; never the dataset. 409 while a run is active |
| `POST /sources/{id}/preview` | Start a preview run (202, run id) |
| `POST /sources/{id}/sync` | Start an apply run (202, run id; 409 when one is active or a preview is required) |
| `POST /sources/{id}/stop` | Cooperative stop (202) |
| `GET  /sources/{id}/runs`, `GET /runs/{run_id}`, `GET /runs/{run_id}/files?class=&offset=&limit=` | History, run detail, paged per-file rows |
| `POST /sources/{id}/items/{data_id}/resync` | Reread one member file: guards, staged scan and the run's other rules; update if changed, forget if gone; 404 if `data_id` is not a member; 409 while a run is active |
| `POST /sources/{id}/items/{data_id}/forget-and-exclude` | Forget one member and add its relative path to `exclude`; same membership and activity checks |
| Existing generic `GET|PUT|DELETE /local_folder/sync/policy?account_id=`, `POST .../pause`, `.../resume` | Schedule; `account_id` is the source UUID (E13) |

The generic `POST /local_folder/authorize|start|callback|events` routes return 404 (not an OAuth
provider, E6). The generic `DELETE /local_folder/connection?delete_data=true` returns 400 because
`dataset_name()` is `None` (E11); without `delete_data` it removes the source and keeps documents.

Existing endpoints reused: `PATCH /api/v1/update` (gains the three processing fields, E7),
`DELETE /api/v1/datasets/{dataset_id}/data/{data_id}` (removes the membership row too),
`GET /api/v1/datasets/{dataset_id}/data/{data_id}/raw`, `GET /api/v1/datasets/status/progress`,
`POST /api/v1/cognify/{dataset_id}/cancel`. `POST /api/v1/remember` and `/add` gain the ingest
preflight (above).

### Phases

- **P1 — Engine and API (upstream-candidate).** E6 base split and resolver split (E13);
  `local_folder` connector; membership table and adoption (E9); pinned adds (E8); fail-closed
  listing (E12); classification including `incomplete`; guards, lock boundary, preview validity;
  preflight hook (no-op default) on staged snapshots; ingest preflight on `remember`/`add` and
  `PATCH /update` (no-op without a hook); E14 dedup exclusion; E15 `cognify(data_ids=...)`; run
  records and migration; REST API; E7 `update()` forwarding; E10
  cancellable add phase; E11 disconnect safety; scheduler integration.
- **P2 — Team security and deployment (proprietary).** Gitleaks 8.30.1 in the team image
  (checksum verified at build); allowlist generation moved from `scripts/cognee_ingest.py` into a
  shared module; per-run report and config locations, created securely (no shared
  `gitleaks-report.json`); `<state-root>/gitleaks.ignore` mounted read-only and a writable report
  directory; the Gitleaks hook registered through `COGNEE_INGEST_PREFLIGHT=gitleaks` with
  fail-closed startup; the CLI host scan removed (the one-shot ingest is scanned server-side);
  `COGNEE_SOURCE_n_HOST` passed by `cognee_team.py up`; `INTEGRATIONS_SYNC_SCHEDULER_ENABLED=true`
  pinned; `check` validates both, the preflight setting and the single worker. **Fingerprint path
  translation**: reviewed fingerprints in `gitleaks.ignore` are absolute host paths, so the hook
  maps `/sources/<n>/...` to `COGNEE_SOURCE_n_HOST/...` when it matches fingerprints and when it
  writes the report, keeping every existing review valid and reports reviewable on the host.
- **P3 — CLI (proprietary).** `scripts/cognee_ingest.py` subcommands:
  `source add|list|show|edit|rebind|remove`, `sync preview|run|stop|status|history`,
  `schedule set|pause|resume|clear`. The existing one-shot `cognee_ingest.py <path> --dataset`
  stays a non-synced ingest; its 409 prints the conflicting files and the matching `sync` command,
  and its skip summary comes from the server, not the log.
- **P4 — UI (upstream-candidate).** On the Integrations page, a **Local folders** section
  (following `SdkSourceCard`) listing sources with status badges. A source page with: mount and
  folder browser for creation; dataset picker; options editor showing effective values and server
  defaults; read-only deployment memory settings; Preview drift (paged lists per class) and Apply;
  live phase, progress and `stalled`; Stop; schedule editor with pause and resume; run history
  with per-file drill-down and scan result; Rebind on a mount change. On the dataset page:
  origin badge, Resync, Forget and exclude, Forget, Replace file, View raw, multi-select Forget,
  disabled actions for read-only users, and a Stop button for a running cognify. On upload: a
  folder picker (`webkitdirectory`) labelled "one-shot, not synced".

---

## User Stories

- As a **team-stack operator**, I want **to point the UI at a folder under `/sources` and keep its
  dataset in sync on a schedule** so that **the dataset stays current without the CLI**.
- As an **operator**, I want **a drift preview before anything is changed** so that **I can see
  what will be added, updated and forgotten**.
- As an **operator on a 16 GB host**, I want **UI-started syncs to use the same low-memory processing
  and the same secret scan as the CLI** so that **the UI cannot run out of memory or ingest secrets**.
- As a **knowledge consumer**, I want **deleted, moved and edited files reflected in memory** so
  that **`recall()` does not cite missing or outdated documents**.
- As a **security reviewer**, I want **a sync to refuse when a mount changed, a root is empty or a
  secret is found** so that **a mistake cannot wipe a dataset or leak a credential**.

---

## Acceptance Criteria

### P1 — Engine and API

- [x] Fixture: a dataset synced from four files (A, B, C, D), then on disk A edited, B deleted,
      C renamed to C2 **with identical bytes**, D unchanged, and E added. A preview reports new 2
      (C2, E), changed 1 (A), missing 2 (B, C), unchanged 1 (D), and writes nothing (row ids and
      content hashes unchanged). — Verified: `test_service_engine.py::test_fixture_preview_apply_and_quiet_reapply` (counts + post-preview member rows unchanged); `test_classify.py::test_fixture_a_e_classifies_exactly`.
- [ ] An apply on the same state leaves member rows for exactly the four files on disk (A, C2, D,
      E); A keeps its `data_id`; C2 has a new pinned `data_id` and is searchable; a marker unique
      to B is not returned by `CHUNKS` recall. — Partial: member rows/data_id/pinned id verified in `test_fixture_preview_apply_and_quiet_reapply`; CHUNKS-recall exclusion of B's marker not yet evidenced.
- [x] A byte-identical copy (a file duplicated under another name) becomes its own member row and
      does not take over the original's row. An upload with the same bytes as a member file,
      before or **after** the sync, becomes its own row (E14), and deleting the source file later
      forgets only the member row, never the upload. — Verified: `test_classify.py::test_byte_identical_copy_is_a_new_row_not_a_takeover`; `test_identify_exclusion.py` (member excluded from dedup, upload resolves to its own row); membership-only classification in `local_folder/classify.py`.
- [x] A second apply with no disk change reports 0 new, 0 changed, 0 incomplete and 0 missing and
      makes no LLM or embedding call. — Verified: second apply in `test_fixture_preview_apply_and_quiet_reapply` asserts zero counts and zero add/cognify mock calls; live steady-state preview 2026-12-15: `unchanged=3, incomplete=0`.
- [x] A file newly matched by the source's `exclude` or the root's `.cogneeignore` is classified
      missing and forgotten; `documents_only` limits the set to `.md`, `.mdx` and `.html`.
      — Verified: `test_classify.py::test_newly_excluded_member_file_is_missing`; fixture forgets B/C members; `test_listing_guards.py::test_documents_only_limits_the_set`.
- [x] Rows that are not members are never classified or touched: uploads, raw text, another
      source, a sibling root (`/sources/1/docs` vs `/sources/1/docs-old`), a row whose caller
      metadata claims a `source_uri` under the root, and roots containing `%` or `_`.
      — Verified: `test_classify.py::test_non_member_rows_are_never_an_input`; adoption reads only canonical `original_data_location` with a literal `startswith` prefix (`service.adopt_existing_rows`, `_normalize_location`); sibling-root predicate in `test_listing_guards.py::test_root_overlap_predicate`.
- [ ] Creating a source whose root equals, contains or is inside another source's root in the same
      dataset returns 409, including two concurrent creates; the aggregate `/sources` root is
      rejected on the team stack. — Partial: sequential overlap 409 verified (`test_overlap_inside_existing_root_is_conflict`, router maps `SourceConflictError`→409); concurrent-create serialization exists (`overlap.py` per-dataset lock + PG row lock) but is not yet exercised by a concurrent test.
- [ ] Each guard closes the run `blocked` with its reason and applies nothing: missing root, file
      root, root outside one slot, slot not configured, mount changed, missing pin, listing error
      (an unreadable subdirectory beside a readable one), root with no entries at all while
      members exist, apply with `requires_preview`. — Partial: mount-changed, empty-root, requires-preview and listing-error guards verified in `test_listing_guards.py`; remaining guards implemented in `service.run_guards` (missing/not-dir root, outside-slot, slot-not-configured, missing pin) without dedicated tests yet.
- [x] A root that still has entries but no eligible file (every member deleted or excluded) is
      reconciled: a manual apply forgets every member; a **scheduled** apply that would forget
      every member is blocked with "run it manually" and changes nothing.
      — Verified: `test_listing_guards.py::test_guard_scheduled_forget_all_but_manual_allowed` (scheduled blocked, manual passes guards); forget-all apply path is the fixture's missing→forget flow.
- [ ] A scheduled apply while `requires_preview` is true is blocked and leaves it true; a preview
      that started before a Rebind, an `exclude`/`documents_only` edit or a Forget-and-exclude and
      ends after it does not clear the new requirement or serve as the baseline; blocked, failed
      and stopped previews never clear it. — Implemented (`service.execute_run` generation comparison + `run_guards.requires_preview`); generation-staleness matrix not yet covered by tests.
- [ ] A second `POST /sync` while a run is active returns 409; a scheduled slot during a run is
      skipped with one log line; a run waits while another write holds the dataset.
      — Implemented (router active-run check → 409; `LocalFolderIntegration.sync_now` catches `SourceConflictError` and logs the skip; apply holds `dataset_lock`); concurrency behavior not yet evidenced by a test.
- [ ] A write that replaces a member row while an apply is waiting for the dataset lock is seen by
      the apply's classification (classification happens under the lock), and the apply never
      forgets a row that no longer matches. — Implemented (members re-read inside `dataset_lock` in `execute_run`); lock-race scenario not yet tested.
- [ ] Stop during the add phase cancels the in-flight cognify through FR-0027, waits for its
      rollback, starts no update or forget, and closes the run `stopped` with applied counts. The
      next apply classifies the unfinished members as `incomplete` and completes them with no disk
      change. A full-rebuild `update()` returning `status="failed"` is recorded as a failed item
      and retried by the next apply. — Implemented (`_stop_requested` checks per file/phase, `request_cognify_cancel` in `_await_cognify_terminal`, failed-update recording in `_apply_phases`); live stop-mid-add run not yet evidenced (see E2E).
- [ ] Stop during the forget phase lets the in-flight forget finish, starts no other, and records
      the forgets already done. — Implemented (stop checked before each forget; completed forgets recorded synchronously); not yet evidenced by a test.
- [x] The loaders, `add()` and `update()` read only the per-run staged copies, never the files
      under `/sources`; a host edit made after staging is ingested by the next run, not this one;
      staging directories are gone after each batch, including after a failed or stopped run.
      — Verified by construction + tests: `_scan_staged`/`_apply_phases` stage per batch and delete in `finally` (incl. failure paths); fixture adds receive handles over staged copies (`test_service_engine.py` asserts UploadFile inputs).
- [x] The add phase's cognify and `update()`'s full rebuild process only their own documents: an
      unfinished upload in the same dataset stays unprocessed and untouched by the sync.
      — Verified: fixture asserts `cognify(data_ids=...)` receives exactly the new members; `update()` rebuild passes `data_ids=[pinned_id]` (covered by `test_update_result.py` suite).
- [x] Every run stores the fields listed under Data model; `GET /runs/{id}/files` pages through
      all rows with no truncation. — Verified: run/file rows asserted in `test_service_engine.py` (counts, applied_counts, baseline); files endpoint exercised live (paged rows returned per run); schema in `local_folder/models.py` + Alembic `b7c9d2e4f013` (lockstep test passes).
- [x] `update()` and `PATCH /api/v1/update` accept `processing_mode`, `data_per_batch` and
      `chunks_per_batch`, validate them like `cognify`, and forward them on the full-rebuild path.
      — Verified: `test_update_result.py` + `test_update_remote_routing.py` pass (85 tests); validation via `resolve_processing_plan` shared with cognify; router fields present in generated OpenAPI (checked 2026-12-14).
- [x] A source created on an already-ingested root adopts its rows (by `original_data_location`
      only); its first apply is refused until a current preview has run.
      — Verified: fixture adoption asserts adopted ids + blocked first apply (`requires_preview`); live: serviceNow source adopted 2 existing documents on create (2026-12-15).
- [ ] A policy saved through `PUT /api/v1/integrations/local_folder/sync/policy?account_id=<source id>`
      starts scheduled applies through a real `run_due_syncs` tick with origin `background`; pause
      holds them. — Implemented (`LocalFolderIntegration.sync_now` via scheduler origin check; generic policy routes unchanged); a real tick against the team stack not yet evidenced (see E2E).
- [ ] Resync and Forget-and-exclude return 404 for a `data_id` that is not a member and 409 while
      a run is active; `DELETE /sources/{id}?forget_documents=true` forgets only member rows;
      `DELETE /local_folder/connection?delete_data=true` returns 400 and deletes nothing.
      — Partial: membership checks + 400 disconnect verified (`test_integration_split.py` asserts `dataset_name()` is None → generic route 400; existing router suite passes); resync/forget-and-exclude 404/409 and member-only source deletion implemented in `service.py`/router without dedicated tests yet.
- [x] The OAuth routes (`authorize`, `start`, `callback`, `events`) return 404 for `local_folder`;
      every existing OAuth provider still passes its tests after the base split.
      — Verified: `test_integration_split.py::test_oauth_resolver_refuses_non_oauth_provider_with_404`; integrations suites pass post-split (registry/router/status/connect/oauth-flow/events/connection-ended, 201 tests 2026-12-14).
- [ ] Permissions: a read-only key gets 403 on create, edit, sync, stop, resync and forget, and can
      list and read sources, runs and files of datasets it can read. A scheduled run whose owner
      lost write permission is blocked. — Implemented (router `_require` per action; `execute_run` permission guards incl. owner-as-actor for scheduled runs); no dedicated permission tests yet.
- [x] With no preflight hook registered (non-team server) every run passes preflight; the engine
      imports nothing from the team deployment. — Verified: `test_preflight.py` no-hook/hook-seam tests; engine fixture runs hook-free; team Gitleaks module is loaded only via `COGNEE_INGEST_PREFLIGHT=gitleaks` (`preflight.load_preflight_hook_from_env`).
### P2 — Team security and deployment

- [x] The team image contains Gitleaks 8.30.1; the build fails if its checksum does not match. — Verified: Dockerfile `gitleaks` stage downloads v8.30.1 and `sha256sum -c` verifies per-arch checksums (both computed from the release tarballs 2026-12-14); image built successfully 2026-12-15 (build log `[gitleaks 2/2]`), startup registered the hook live.
- [ ] A sync that would add or update a file containing an unreviewed secret closes
      `blocked by secret scan`, applies nothing, and stores the redacted report; adding the exact
      fingerprint to the host `gitleaks.ignore` (manual edit, mode 0600) lets the next run pass.
      — Partial: hook-level behavior unit-verified (`test_preflight.py::test_gitleaks_hook_translates_slots_and_suppresses_reviewed` — blocked status, redacted 0600 report, reviewed fingerprint suppresses); a live planted-secret sync run is still pending (see E2E).
- [ ] A `PATCH /api/v1/update` replacement containing a planted secret is refused on both the
      incremental and the full-rebuild branch, and nothing is extracted.
      — Implemented: `update()` runs `_run_replacement_preflight` before either branch (`api/v1/update/update.py`); live planted-secret PATCH not yet evidenced.
- [ ] The container cannot write `gitleaks.ignore` (read-only mount verified as in FR-0004 V3).
      — Partial: compose mounts `${COGNEE_STATE_DIR}:/state:ro` (verified in `docker compose config` output 2026-12-15); an in-container write attempt has not been recorded as evidence.
- [x] The allowlist module is the only implementation: `scripts/cognee_ingest.py` imports or calls
      it and keeps no copy of the generation code; existing preflight tests pass against it.
      — Verified: generation + fingerprint loading live only in `local_folder/gitleaks_allowlist.py`; the script delegates via `_load_gitleaks_allowlist_module()`; `test_cognee_ingest.py` allowlist/loader cases pass against the wrappers (63 tests).
- [ ] Two sources syncing at once, one containing a planted secret: only that run is blocked, each
      run references its own report, and neither report is overwritten later.
      — Implemented by construction (per-run report path `gitleaks-report-<token>.json`, per-source runs); concurrent planted-secret scenario not yet evidenced.
- [x] A fingerprint already reviewed for the CLI host scan (absolute host path) suppresses the same
      finding in a server-side scan of `/sources/<n>/...`; the report shows host paths.
      — Verified: `test_gitleaks_hook_translates_slots_and_suppresses_reviewed` asserts `/sources/1/...` → `COGNEE_SOURCE_1_HOST/...` translation in fingerprint + report and suppression by the exact reviewed host-path fingerprint.
- [ ] A one-shot `cognee_ingest.py <path>` of a folder with a planted secret is refused by the
      server (400) and stores nothing; a browser folder upload containing it is refused the same way.
      — Implemented: `add()` runs `preflight_ingest_data` (400 `IngestionError` on block) for server paths and staged uploads; live planted-secret one-shot/upload not yet evidenced.
- [x] With `COGNEE_INGEST_PREFLIGHT=gitleaks` and the binary missing or the wrong version, the API
      refuses to start. — Verified: `validate_gitleaks_installation` + lifespan `validate_preflight_configuration()` in `api/client.py`; missing-binary case unit-tested (`test_gitleaks_version_gate`); live startup with correct binary registered the hook (container log 2026-12-15).
- [ ] `cognee_team.py up` passes `COGNEE_SOURCE_n_HOST`; `check` fails if any is missing or
      differs from the mounts, if `INTEGRATIONS_SYNC_SCHEDULER_ENABLED` is not `true`, or if the
      API runs more than one worker.
- [ ] Restarting `up` with the `--source` order changed makes every source on a moved slot refuse
      with `mount changed` until it is rebound. — Implemented (`run_guards` mount-pin comparison + `rebind_source`); live remount scenario not yet evidenced (see E2E).
### P3 — CLI

- [ ] Every subcommand maps to one REST call and prints the server's result; exit codes: 0 success,
      1 refusal or failure, 2 usage. — Implemented in `scripts/cognee_ingest.py:run_subcommand` (argparse gives 2 for usage; `IngestError` → 1); no dedicated subcommand test suite yet (existing `test_cognee_ingest.py` covers the one-shot path).
- [ ] `sync preview` and `sync history` print per-class counts and page through all file rows.
      — Implemented (`_print_counts` + offset paging loop in `run_subcommand`); not yet evidenced against the live stack.
- [ ] The one-shot ingest's 409 prints each conflicting file and the `sync` command to run.
      — Implemented (`post_remember_request` 409 branch: lists parsed conflicting files + source-add/preview/run commands); live 409 capture not yet evidenced.
- [x] Nothing in the script runs Gitleaks or reads the server log any more.
      — Verified: host scan execution and log-scraping helpers removed from `scripts/cognee_ingest.py` (grep: no `run_gitleaks_scan`, no log-snapshot helpers); `main()` no longer calls them; deploy tests pass.
### P4 — UI

- [ ] An operator can, using only the UI: create a source by browsing a mount, set options and a
      schedule, preview, apply, stop, pause, resume, rebind and remove it, with the same results as
      the CLI on the same fixture. — Partial: tile board covers browse/create/set options (presets)/schedule editor/preview/apply/stop/pause/resume/remove (`LocalFoldersSection.tsx`); **rebind has no UI button yet** (API + CLI only) — criterion not fully met.
- [ ] The options editor shows server defaults (for example "server default: sequential, 16") and
      rejects `sequential` with `data_per_batch` above 1 before sending.
      — Partial: rejection verified (`validateLocalFolderOptions` + Jest test); presets label server defaults, and source tiles show the effective `processing_mode`, but a literal “server default: sequential, 16” readout is not rendered.
- [x] Deployment memory settings are shown read-only with the note that `cognee_team.py up` changes them.
      — Verified in `LocalFoldersSection.tsx`: section text states slots/deployment settings are container environment from `cognee_team.py up`; Small-memory preset hint calls out `KUZU_BUFFER_POOL_SIZE` as a container setting, not per-source.
- [ ] Drift preview and run history list every file, paged; nothing is cut off.
      — Not in UI: tiles show per-class counts only; per-file paging exists on the server (`GET /runs/{id}/files`) and in CLI `sync history`, but the UI has no per-file drill-down yet.
- [ ] Dataset page: origin badge; Resync, Forget and exclude, and Forget (with the re-add warning)
      on folder rows; Replace file and Forget on upload rows; View raw; multi-select Forget with a
      confirmation listing every item; actions disabled for read-only users.
      — Not implemented on the dataset page beyond pre-existing delete/View-raw affordances; per-document Resync/Forget-and-exclude/Replace exist only as API endpoints (`localFolderApi.resyncItem`/`forgetAndExcludeItem`).
- [ ] A running cognify on the dataset page shows progress, `stalled` and a working Stop.
      — Partial: working Stop implemented (`cancelCognify` + Stop button in `DatasetDetailPage.tsx`, untested live); `stalled` state is not surfaced by the UI types (`pollDatasetStatus.ts` covers INITIATED/STARTED/COMPLETED/ERRORED only).
- [x] The folder upload picker ingests a browser folder as a one-shot, non-synced upload.
      — Verified in code/build: `webkitdirectory` input + “Upload folder” button in `DatasetDetailPage.tsx` feeding the existing one-shot upload flow; UI image builds (`npm run build` inside Docker, 2026-12-15). Live browser-folder upload not yet recorded — see E2E.
- [ ] Jest tests cover the new modules and pages; `npm run lint` and `npm run build` pass.
      — Partial: Jest covers `localFolderApi` (6 tests); no page/component tests for the board yet. ESLint clean and `npm run build` passes inside the UI Docker build (2026-12-15); `tsc --noEmit` clean.
### End-to-end (recorded, 16 GB host)

- [ ] Using the exact `up` command in Problem §2 with the three sources: create one source per
      slot through the UI (adopting existing rows) and preview each.
      — Partial (2026-12-15, recorded in session): exact `up` command succeeds incl. `check`; one source (slot 2, serviceNow) created via API with adoption + preview. One-source-per-slot *through the UI* not yet done.
- [ ] Edit, add, delete and rename files; apply; confirm with `recall` (`CHUNKS`).
      — Partial: add path verified live (new file applied, appears in dataset documents; steady-state preview unchanged=3). Edit/delete/rename cycle and `recall(CHUNKS)` confirmation not yet recorded.
- [ ] Stop a run mid-add; then complete it with a new run. — Not yet recorded.
- [ ] A scheduled run fires and completes. — Not yet recorded (policy API + scheduler wiring implemented; no live tick evidenced).
- [ ] A remounted slot and a planted test secret are both refused with nothing applied.
      — Not yet recorded live (guards + hook implemented and unit-tested; see P1/P2 partials).
- [ ] No OOM; peak API container memory, Gitleaks scan duration and peak staging size per source
      recorded (FR-0025-style evidence) and attached here. — Not yet recorded.
---

## Scope

### In scope

- `local_folder` connector, classification, guards, preflight hook, run records, REST API.
- Scheduling through the existing sync-policy scheduler.
- Server-side Gitleaks on the team stack; mount pin; scheduler pins.
- `update()` processing-option forwarding.
- Team CLI subcommands.
- UI: Local folders, source page, preview, runs, stop, schedule, per-document actions, folder
  upload, cognify stop on the dataset page.
- Docs: runbook sections, `.agents/skills/cognee-ingestion` and `cognee-forget` pointers, an
  example in `examples/` listed in `examples/README.md` (new user-facing feature).

### Out of scope

- A file-system watcher that syncs on every save.
- Changing mounts from the UI or adding more than three slots.
- Code-project roots ingested through the code route (FR-0011 covers repository prose).
- S3 prefixes and repository URLs.
- Keeping `data_id` across a rename.
- Email, Slack or other notifications.
- A run-history retention or cleanup policy.
- Changes to `cognee-cli`.
- Removing dlt staging copies (not used by this connector).

---

## Affected Components

| File or module | Phase | Change | Notes |
|---|---|---|---|
| `cognee/modules/integrations/base.py` | P1 | Modify | Split `Integration` from `OAuthIntegration` (E6) |
| `cognee/modules/integrations/registry.py` | P1 | Modify | Type on `Integration` |
| `cognee/modules/integrations/local_folder/` | P1 | New | Connector, membership, classification, guards, preflight hook, runs |
| `cognee/modules/integrations/scheduled_sync.py`, `sync_policy/` | P1 | Review / reuse | `sync_now(credential)` = apply; origin `background`; slot skip when a run is active |
| `cognee/api/v1/integrations/routers/get_integrations_router.py` | P1 | Modify | Generic vs OAuth resolver split (E13); `local_folder` routes; disconnect safety (E11) |
| `cognee/alembic/versions/` | P1 | New | Membership, run and file-row tables |
| `cognee/tasks/ingestion/resolve_data_directories.py`, `ignore.py` | P1 | Modify | Fail-closed listing mode (E12); otherwise the one selection definition |
| `cognee/tasks/ingestion/ingest_data.py` | P1 | Modify | Hash dedup excludes source members (E14); pinned adds (E8) use the existing path |
| `cognee/api/v1/cognify/cognify.py`, `cognee/modules/pipelines/operations/pipeline.py` | P1 | Modify | `data_ids` selection (E15) |
| `cognee/api/v1/update/incremental.py` | P1 | Modify | Preflight on the replacement before extraction |
| `cognee/infrastructure/locks/dataset_lock.py` | P1 | Reuse | Apply lock boundary |
| `cognee/api/v1/add/add.py`, `cognee/api/v1/remember/routers/get_remember_router.py`, `cognee/api/v1/add/routers/get_add_router.py` | P1 | Modify | Ingest preflight hook for server paths and uploads |
| `cognee/api/v1/update/update.py`, `update/routers/get_update_router.py` | P1 | Modify | E7 |
| `cognee/api/v1/forget/forget.py`, `cognee/api/v1/cognify/routers/get_cognify_router.py`, `cognee/modules/cognify/rollback.py` | P1 | Reuse | Forget; FR-0027 cancel and rollback (E10) |
| `Dockerfile` (team build) | P2 | Modify | Gitleaks 8.30.1, checksum-pinned |
| `distributed/deploy/team/docker-compose.yml`, `cognee_team.py` | P2 | Modify | Review-file mount, report directory, `COGNEE_SOURCE_n_HOST`, `COGNEE_INGEST_PREFLIGHT`, scheduler pin, `check` |
| `scripts/cognee_ingest.py` | P2, P3 | Modify | Allowlist code moved out; host scan and log scraping removed; subcommands; 409 message |
| `cognee-frontend/src/app/(app)/integrations/` | P4 | Modify / new | Local folders section and source page |
| `cognee-frontend/src/app/(app)/datasets/[id]/DatasetDetailPage.tsx`, `datasets/partials/DocumentList.tsx`, `DocumentsPanel.tsx` | P4 | Modify | Per-document actions, cognify stop |
| `cognee-frontend/src/modules/integrations/`, `modules/datasets/`, `modules/ingestion/addFiles.ts` | P4 | New / modify | API clients; folder upload |
| `docs/guides/cognee-team-local-deployment.md`, `docs/divergence-register.md` | all | Modify | Runbook; register rows per phase |
| `cognee/tests/unit/modules/integrations/local_folder/`, `cognee/tests/integration/`, `cognee/tests/unit/deploy/` | all | New | Tests |

---

## Architecture Notes

- **Why the integrations framework (D1).** It already gives connections, a registry, `sync_now`,
  a slot-claiming scheduler with pause, progress reporting, generic routes and UI cards. A second
  scheduler would break the repository's DRY rule.
- **One selection rule.** The classifier calls the same listing functions ingest uses (in their
  fail-closed mode), so a preview cannot disagree with what an ingest would take.
- **Identity.** Membership, not origin metadata, decides what a source owns (E9). Adds are pinned
  (E8), so content-hash dedup never merges a source's file into another row. On the team stack the
  mount pin (D8) ties `file:///sources/<n>/...` to a host folder.
- **Cost.** A quiet sync hashes every listed file and calls no LLM. Changed files are re-extracted
  chunk-level; a non-text file or an unverified graph adapter falls back to a full rebuild of that
  document, now with the source's options (E7). Memory follows the source's processing mode and
  the server defaults, so a sequential source on the 16 GB host behaves like the CLI run.
- **Event loop.** Listing and hashing run off the event loop (`asyncio.to_thread`), per the
  repository's responsiveness rule.
- **Public API changes.** New `local_folder` routes; three new fields on `PATCH /api/v1/update`;
  check the generated Swagger schema.
- **ADR.** Add one ADR for "folder sources as a non-OAuth integration with destructive sync"
  (E6, D1, D5, D8).

---

## Security Considerations (threat model)

| Threat | Control |
|---|---|
| Mass forget from an unmounted, empty, stubbed or remounted root | Fail-closed listing (E12); unconfigured-slot and no-entries guards; scheduled applies never forget every member; mount pin with Rebind and forced preview (D8) |
| Forgetting a renamed or duplicated file, or a matching upload, through content-hash dedup | Pinned adds (E8); dedup excludes members (E14) |
| Forgetting rows a source does not own | Server-maintained membership (E9); caller `source_uri` ignored; non-overlapping roots; per-item membership checks on Resync, Forget-and-exclude and source removal |
| Deleting a whole dataset through the generic disconnect | `dataset_name()` is `None` for `local_folder`; route returns 400 (E11) |
| A concurrent writer changing a row between classification and forget | Apply holds the dataset lock from classification to the end of forget |
| Secrets ingested by UI, scheduled, one-shot or upload ingest | Server-side Gitleaks hook on every path; whole run blocked on unreviewed findings (D2); fail-closed startup |
| A file changed after it was scanned | Loaders read only the staged snapshot that was scanned |
| Processing other users' unfinished documents with a source's options | `cognify(data_ids=...)` for the sync and `update()`'s rebuild (E15) |
| One run reading another run's scan report | Per-run report and config locations, created securely |
| Bypassing the secret review from the UI or server | Review file mounted read-only; no API writes it |
| Re-including denied files through `exclude` | `!` patterns that clash with `global.cogneeignore` rejected, as for `.cogneeignore` |
| Path traversal through browse or source creation | Paths resolved and kept inside `COGNEE_ALLOWED_LOCAL_FILE_ROOTS` and one slot; literal prefix matching; strict ingest on; no symlinks followed; no shell |
| Privilege misuse | Dataset write for add/update, delete for forget, checked per run (scheduled runs as the owner) and per action; read-only keys get 403 |
| Leaking content through logs or run rows | Relative paths, counts and error classes only; redacted Gitleaks report, mode 0600 |
| Scheduler running syncs twice | Single worker pinned and checked (E5); one active run per source (D5) |
| Audit | With `PROVENANCE_TRACKING=true` every forget writes a tombstone; run records name the actor and trigger |

---

## Testing Requirements

### Unit tests

- Classification: new, changed, unchanged, incomplete, missing, rename with identical bytes,
  byte-identical copy, newly excluded, `documents_only`, sibling-root prefix, roots with `%`/`_`,
  forged caller `source_uri`, non-member rows.
- Adoption by `original_data_location` only; overlap rejection including concurrent creates.
- Fail-closed listing: an unreadable subdirectory raises.
- Guards: each refusal reason; an empty root with no members is allowed.
- Preview validity: generation binding, stale preview after Rebind, blocked/failed/stopped
  previews, scheduled apply with `requires_preview`.
- State machine: phase order; Stop before and during each phase; no new forget after Stop.
- Staged snapshot: loaders receive staged paths only; staging removed per batch and on failure.
- E14: an unpinned upload with a member's bytes gets its own row. E15: `cognify(data_ids=...)`
  processes only the named documents.
- Overlap of runs: 409 on manual; slot skip on schedule.
- `exclude` validation against `global.cogneeignore`.
- E6/E13: resolver split; existing OAuth providers still register and pass their tests; OAuth
  routes 404 for `local_folder`; disconnect with `delete_data` returns 400.
- E7: `update()` forwards and validates the three options.
- Allowlist module: existing `test_cognee_ingest.py` preflight cases run against the shared module;
  per-run report paths.
- `cognee_team.py check`: missing or mismatched `COGNEE_SOURCE_n_HOST`, scheduler flag,
  `COGNEE_INGEST_PREFLIGHT`, worker count.

### Integration tests

- With LLM and embeddings mocked: create a source, adopt, preview, apply the A-E fixture, assert
  member rows, `data_id` stability, pinned ids and recall; second apply makes no extraction call.
- Concurrent replacement of a member row while an apply waits for the dataset lock.
- Stop mid-add with a background cognify: rollback awaited, `incomplete` completed on the next
  apply with no disk change; failed full-rebuild update retried.
- Scheduled apply through `run_due_syncs` with a test clock, via the real policy routes.
- Preflight hook returning `blocked` for a sync, a one-shot path ingest and an upload: nothing
  stored.

### Frontend (Jest)

- API client modules for sources, runs, files, browse and per-document actions.
- Source page: options editor validation, preview paging, Stop, schedule editor, Rebind prompt.
- Dataset page: action availability by origin and permission; bulk forget confirmation.

### Manual verification

The End-to-end acceptance list above, recorded with timestamps, run ids and peak memory.

---

## Open Questions

| Question | Status |
|---|---|
| Run records: new tables, or an extension of `sync_progress`'s `PipelineRun` snapshot? | Implementation choice in P1; the REST contract above is fixed |
| Does the generic `/{provider}/resources` route fit the mount browser, or does it need `/browse`? | Prefer the generic route if its signature accepts a path; otherwise `/browse` as specified |
| HTML rows ingested before `GIT-HOME/.cogneeignore` added `*.html` (FR-0026) become missing on the first apply and are forgotten | Intended; called out in the runbook so the forced preview is read |
| Gitleaks cost per run | Only the staged new and changed files are scanned, so a quiet scheduled run scans nothing. The E2E records scan duration for a first apply of each source |
| Disk use while staging a first apply of a large root (`/sources/3` = `GIT-HOME`) | Batches bound it; the E2E records peak staging size |

---

## References

- `docs/memory-internals.md` ("ADD", "UPDATE: Chunk-Level Incremental Updates")
- `docs/integration-sync-schedule.md`, `cognee/modules/integrations/`
- `cognee/tasks/ingestion/connectors/obsidian.md`, `examples/guides/obsidian.py`
- `docs/guides/cognee-team-local-deployment.md` (team ingest, low-memory settings, Gitleaks review)
- `.agents/skills/cognee-ingestion/SKILL.md`, `.agents/skills/cognee-forget/SKILL.md`
- [FR-0003](archive/FR-0003-cogneeignore-directory-ingestion-filter.md), [FR-0011](FR-0011-git-repository-markdown-ingestion-and-ignore-rules-on-code-projects.md),
  [FR-0024](archive/FR-0024-gitleaks-preflight-false-positive-controls.md), [FR-0025](archive/FR-0025-sequential-cognify-processing-low-memory.md),
  [FR-0027](archive/FR-0027-cognify-run-lifecycle-recovery-and-cancellation.md)
- topoteretes/cognee#6241 (Obsidian connector), topoteretes/cognee#5943 (missing source files fail cognify)
- Design session record: grill-me decisions D1-D10, 2026-12-14; code-evidence decisions E1-E13
  (E8-E13 from an independent design review the same day)- [ ] `cognee_team.py up` passes `COGNEE_SOURCE_n_HOST`; `check` fails if any is missing or
      differs from the mounts, if `INTEGRATIONS_SYNC_SCHEDULER_ENABLED` is not `true`, or if the
      API runs more than one worker. — Partial: live `up` writes the keys (container env verified) and `check` passes incl. scheduler pin (exit 0, 2026-12-15); negative cases (missing/differing host, scheduler off, worker count) implemented in `collect_source_host_mismatches`/`collect_worker_mismatches`/pin list without dedicated negative tests.
---

## Proposed Solution

### Overview

A **folder source** binds one root directory to one dataset with stored options and an optional
schedule. A **sync** of a source lists the files ingest would take, compares them with the rows
that came from that root, and applies the difference. The UI, the team CLI and the scheduler all
start the same server-side sync through one REST API, so their behaviour cannot diverge.

```text
UI (Integrations > Local folders, Dataset page)   scripts/cognee_ingest.py (P3)   scheduler tick
                  \                                        |                          /
                   +---------------- REST /api/v1/integrations/local_folder/... ----+
                                                  |
                               LocalFolderIntegration.sync_now(credential)        (apply)
                               LocalFolderIntegration.preview(credential)         (preview)
                                                  |
   guards -> classify -> preflight hook (Gitleaks on team) -> add -> update -> forget -> record run
```

### Data model

- **Connection** = `IntegrationCredential` with `provider="local_folder"`,
  `provider_account_id = <source UUID>` (minted at creation; it is the `account_id` the generic
  policy routes take, E13), `auth_type="none"`, and an encrypted empty payload in `ciphertext`
  (the column is non-null). Non-secret fields in `provider_metadata`: `root_uri`
  (`file:///sources/<n>/...`), `dataset_id`, `slot`, `slot_host_path` (D8), `options` (D4),
  `requires_preview`, `preview_generation` (incremented on create, adopt and rebind).
  Changing the root or dataset of a source is not supported: create a new source.
- **Roots never overlap.** Within one dataset, a new source is rejected (409) when its canonical
  root equals, contains, or is contained by an existing source's root. The check and the insert
  are serialized per dataset: `SELECT ... FOR UPDATE` on the dataset row on PostgreSQL and a
  `BEGIN IMMEDIATE` write transaction on SQLite, so two concurrent creates cannot both pass. On
  the team stack a root must resolve to exactly one slot (`/sources/<n>` or below); the aggregate
  `/sources` is rejected.
- **Membership** = new table `local_folder_source_members` (source id, `data_id`, relative path,
  content hash at last apply, scan-time hash, `processed` flag). Maintained only by the server
  (adds, updates, forgets, adoption). It is the **only** input to classification and every
  destructive action (E9). A `data_id` belongs to at most one source.
- **Schedule** = the existing `integration_sync_policies` row for the connection (interval,
  weekdays, timezone, pause). No new scheduler.
- **Run record** = new tables (Alembic revision), `local_folder_sync_runs` and
  `local_folder_sync_run_files`:
  - run: id, connection id, dataset id, mode (`preview`/`apply`), trigger (`ui`/`cli`/`schedule`/`api`),
    actor user id, effective options (stored values merged with server defaults),
    `preview_generation`, `baseline_preview_run_id` (apply only), state, phase, scan result
    (status, finding count, report reference), per-class counts (`new`, `changed`, `unchanged`,
    `incomplete`, `missing`, `skipped` by reason), applied counts, error class and scrubbed
    message, the `pipeline_run_id`s it started, started/ended timestamps.
  - file row: run id, relative path, class, planned action, outcome (`applied`, `failed`,
    `not_run`), `data_id`, error class. Rows are never deleted (D7).
  - Whether the run record should instead extend `sync_progress`'s `PipelineRun` snapshot is an
    implementation choice; the paged per-file API and the fields above are the contract.

### Classification

For one source: list the files under the root with the same selection ingest uses
(`list_local_directory_files` or `list_repository_documents` when `documents_only`, through
`CogneeIgnore`: built-ins, global `~/.cognee/.cogneeignore`, the root's `.cogneeignore`, then the
source's `exclude` as the inline layer), in a **fail-closed mode** that raises on any walk or stat
error (E12). Read the source's **membership rows** (E9). Then:

| Class | Rule | Action (apply) |
|---|---|---|
| new | listed, not a member | stage, scan, add **pinned** to `uuid5(source_id, relative_path)` (E8), then cognify those documents |
| changed | member, file hash differs from the member's stored hash | stage, scan, `update(data_id, staged path, dataset_id, <options>)` |
| incomplete | member, hash unchanged, but the document has no cognify completion stamp (an earlier run was stopped or failed) | cognified with this run's documents (E15) |
| unchanged | member, same hash, processed | none |
| missing | member, not listed (deleted, moved, now ignored) | `forget(data_id, dataset_id)`; membership row removed |
| skipped | not listed by the ignore or loader rules | none; counted by reason |

A rename is missing + new; because the add is pinned, the new row never reuses the old one, and
the forget removes only the old row. Rows that are not members (uploads, raw text, other sources,
anything whose origin was supplied by a caller) are never read or touched.

**Adoption** (create and Rebind): rows in the dataset owned by the source's user whose
`Data.original_data_location` is a canonical `file://` URI under `root_uri + "/"` (literal string
prefix, no `LIKE` wildcards, percent-encoding normalised) and that belong to no other source
become members. Adoption writes membership only; the first apply needs a current preview.

### Run state machine

```text
queued -> guards -> classify -> preflight -> [preview: done]
                                          -> add -> update -> forget -> done
any phase -> failed | blocked (guard or secret scan; nothing applied) | stopped (D5)
```

**Lock boundary.** An apply holds the dataset's `dataset_lock` from classification to the end of
forget (`cognee/infrastructure/locks/dataset_lock.py`: re-entrant per execution context, so the
run's own add, update and cognify calls re-enter it). A busy dataset is waited for (D5), and no
other writer can change a member row between classification and the action on it. A preview takes
no lock; its counts are advisory and Apply reclassifies (D7).

**Guards** (all runs; nothing is applied on refusal; the run closes `blocked` with the reason):

- root missing or not a directory;
- root resolves outside one slot (team stack) or outside `COGNEE_ALLOWED_LOCAL_FILE_ROOTS`;
- slot host path differs from `slot_host_path` (`mount changed`, D8), or the pin is missing on a
  team-stack source;
- the listing raised (fail-closed listing, E12);
- **the slot is not configured** (team stack: `COGNEE_SOURCE_n_HOST` empty, so `/sources/<n>` is
  the empty placeholder volume) or **the root directory has no entries at all while the source has
  members** (the signature of a mount that did not come up; the Obsidian rule). A root with
  entries but no eligible file is reconciled normally: its members are missing and forgotten;
- **a scheduled apply that would forget every member** is blocked ("would forget all documents;
  run it manually"). This is not a numeric cutoff: it is the one outcome a lost or stubbed mount
  produces. A manual apply (after its preview) carries it out, so forget-on-every-sync still holds
  (confirmed by the owner, 2026-12-14);
- apply while `requires_preview` is true (see Preview validity); a scheduled apply in that state
  is blocked and does not clear it;
- another run of this source is active (manual → 409, scheduled → slot skipped and logged);
- caller lacks write (add, update) or delete (forget) permission on the dataset. A scheduled run
  acts as the source's owner and re-checks that owner's permissions.

**Preview validity.** Every selection-affecting change increments `preview_generation`
atomically: create, adoption, Rebind, a `PATCH` of `exclude` or `documents_only`, and
Forget-and-exclude. Create, adoption, Rebind and those `PATCH` edits also set `requires_preview`.
Forget-and-exclude does not: it adds the file's relative path with glob characters escaped, so it
can only exclude that one already-forgotten file. Only a preview that ends `done` (not `blocked`,
`failed` or `stopped`) with the **current** `preview_generation` clears `requires_preview`; a
preview that started before any of those changes cannot clear the new requirement. An apply
records the latest `done` preview of the current generation as `baseline_preview_run_id`, and the
UI shows the difference between its counts and that preview's.

**Preflight hook.** A registered callable `(scan_dir, origin_map) -> PreflightResult`, where
`origin_map` maps each scanned file to its origin. The default is a no-op that passes. The team
stack registers the Gitleaks implementation (D2): it scans `scan_dir` with the generated
allowlist, translates paths through `origin_map` and `COGNEE_SOURCE_n_HOST` to host paths, applies
the read-only reviewed fingerprints, writes the redacted report (mode 0600) to a **per-run**
location, and returns `blocked` on any unreviewed finding.

**Scanned bytes are the ingested bytes (staged snapshot).** An apply copies every new and changed
file into a per-run staging directory on the server's writable data volume (mode 0700, never under
`/sources`), scans that directory, and gives the loaders, `add()` and `update()` the staged copies
only. The pinned row records its origin through server-set `source_uri` and the membership row.
What was scanned is therefore exactly what is ingested; a file edited on the host after staging is
simply a changed file on the next run. Staging, scanning and ingesting go in batches the
implementation sizes for disk use; each batch's staging is deleted when it finishes, and no file
is skipped. A preview scans the same way but ingests nothing. Unchanged members are not rescanned:
their bytes were scanned when they were ingested.

**Phase order and Stop.** Add (stage, scan, pinned `add()` calls, then
`cognify(data_ids=<this run's new and incomplete members>, run_in_background=True)` with the
source's options, awaited to its terminal state so FR-0027 cancel applies, E10, E15), then update
(stage, scan, one `update()` per changed file with the source's options, its full rebuild limited
to that document by E15; a result with `status="failed"` is a failed item), then forget (last).
Stop (D5) is checked before every file and every phase. After Stop is accepted no new action
starts: an in-flight cognify is cancelled through FR-0027 and awaited until its rollback ends; an
in-flight `update()` or a single in-flight forget finishes. A run stopped before the forget phase
forgets nothing; a run stopped during it records the forgets it already completed. The run closes
`stopped` with applied counts, and the next run reclassifies (incomplete members are cognified).

**After an apply** that changed anything, `improve()` runs as it does after `remember()`
(respecting `IMPROVE_AUTO_ENABLED`), so a synced dataset gets the same enrichment as a CLI ingest.

### Ingest preflight outside syncs

D2 removes the CLI host scan, so every other path that reads server files or uploaded bytes must
be scanned on the server too, before anything is stored or extracted:

- **One-shot path ingest** (`POST /api/v1/remember` and `/add` with a server path, as the one-shot
  `cognee_ingest.py` sends): the hook runs on the resolved paths in place; a block returns 400
  naming the scan status and run report. These rows keep their path origin (the one-shot 409
  change detection depends on it), so the scan-to-ingest window is the same as today's CLI and is
  documented as residual risk.
- **Uploads** to `add`/`remember`, including the new browser folder upload (D3): the hook runs on
  the staged upload bytes. Reviewed fingerprints are host paths, so a finding in an upload cannot
  be accepted; the upload is refused and the user removes the secret.
- **Replacements** through `PATCH /api/v1/update` (the UI's Replace file and any API caller): the
  hook runs on the staged replacement before **either** update branch loads or extracts it (the
  incremental branch does not go through `add()`, `cognee/api/v1/update/incremental.py:565-593`).
- **Fail closed.** The team compose sets `COGNEE_INGEST_PREFLIGHT=gitleaks`; the API refuses to
  start if that hook cannot load or the Gitleaks binary is missing or the wrong version.

### REST API (`/api/v1/integrations/local_folder/...`)

| Method and path | Purpose |
|---|---|
| `GET  /mounts` | The allowed roots and, on the team stack, each slot's host path |
| `GET  /browse?path=` | Subdirectories of a path inside the allowed roots, with ignored ones marked |
| `POST /sources` | Create (root, dataset, options); 409 on an overlapping root; adopts existing rows; sets `requires_preview` |
| `GET  /sources`, `GET /sources/{id}` | List and show, including last run, schedule, badges and `account_id` for the policy routes |
| `PATCH /sources/{id}` | Edit options (validated as the API validates them; `exclude` conflict check). A change to `exclude` or `documents_only` sets `requires_preview` |
| `POST /sources/{id}/rebind` | Accept a changed mount; re-adopts; sets `requires_preview` |
| `DELETE /sources/{id}?forget_documents=` | Remove the source. With `forget_documents=true`, forget **only member rows**, one by one, under the dataset lock; never the dataset. 409 while a run is active |
| `POST /sources/{id}/preview` | Start a preview run (202, run id) |
| `POST /sources/{id}/sync` | Start an apply run (202, run id; 409 when one is active or a preview is required) |
| `POST /sources/{id}/stop` | Cooperative stop (202) |
| `GET  /sources/{id}/runs`, `GET /runs/{run_id}`, `GET /runs/{run_id}/files?class=&offset=&limit=` | History, run detail, paged per-file rows |
| `POST /sources/{id}/items/{data_id}/resync` | Reread one member file: guards, staged scan and the run's other rules; update if changed, forget if gone; 404 if `data_id` is not a member; 409 while a run is active |
| `POST /sources/{id}/items/{data_id}/forget-and-exclude` | Forget one member and add its relative path to `exclude`; same membership and activity checks |
| Existing generic `GET|PUT|DELETE /local_folder/sync/policy?account_id=`, `POST .../pause`, `.../resume` | Schedule; `account_id` is the source UUID (E13) |

The generic `POST /local_folder/authorize|start|callback|events` routes return 404 (not an OAuth
provider, E6). The generic `DELETE /local_folder/connection?delete_data=true` returns 400 because
`dataset_name()` is `None` (E11); without `delete_data` it removes the source and keeps documents.

Existing endpoints reused: `PATCH /api/v1/update` (gains the three processing fields, E7),
`DELETE /api/v1/datasets/{dataset_id}/data/{data_id}` (removes the membership row too),
`GET /api/v1/datasets/{dataset_id}/data/{data_id}/raw`, `GET /api/v1/datasets/status/progress`,
`POST /api/v1/cognify/{dataset_id}/cancel`. `POST /api/v1/remember` and `/add` gain the ingest
preflight (above).

### Phases

- **P1 — Engine and API (upstream-candidate).** E6 base split and resolver split (E13);
  `local_folder` connector; membership table and adoption (E9); pinned adds (E8); fail-closed
  listing (E12); classification including `incomplete`; guards, lock boundary, preview validity;
  preflight hook (no-op default) on staged snapshots; ingest preflight on `remember`/`add` and
  `PATCH /update` (no-op without a hook); E14 dedup exclusion; E15 `cognify(data_ids=...)`; run
  records and migration; REST API; E7 `update()` forwarding; E10
  cancellable add phase; E11 disconnect safety; scheduler integration.
- **P2 — Team security and deployment (proprietary).** Gitleaks 8.30.1 in the team image
  (checksum verified at build); allowlist generation moved from `scripts/cognee_ingest.py` into a
  shared module; per-run report and config locations, created securely (no shared
  `gitleaks-report.json`); `<state-root>/gitleaks.ignore` mounted read-only and a writable report
  directory; the Gitleaks hook registered through `COGNEE_INGEST_PREFLIGHT=gitleaks` with
  fail-closed startup; the CLI host scan removed (the one-shot ingest is scanned server-side);
  `COGNEE_SOURCE_n_HOST` passed by `cognee_team.py up`; `INTEGRATIONS_SYNC_SCHEDULER_ENABLED=true`
  pinned; `check` validates both, the preflight setting and the single worker. **Fingerprint path
  translation**: reviewed fingerprints in `gitleaks.ignore` are absolute host paths, so the hook
  maps `/sources/<n>/...` to `COGNEE_SOURCE_n_HOST/...` when it matches fingerprints and when it
  writes the report, keeping every existing review valid and reports reviewable on the host.
- **P3 — CLI (proprietary).** `scripts/cognee_ingest.py` subcommands:
  `source add|list|show|edit|rebind|remove`, `sync preview|run|stop|status|history`,
  `schedule set|pause|resume|clear`. The existing one-shot `cognee_ingest.py <path> --dataset`
  stays a non-synced ingest; its 409 prints the conflicting files and the matching `sync` command,
  and its skip summary comes from the server, not the log.
- **P4 — UI (upstream-candidate).** On the Integrations page, a **Local folders** section
  (following `SdkSourceCard`) listing sources with status badges. A source page with: mount and
  folder browser for creation; dataset picker; options editor showing effective values and server
  defaults; read-only deployment memory settings; Preview drift (paged lists per class) and Apply;
  live phase, progress and `stalled`; Stop; schedule editor with pause and resume; run history
  with per-file drill-down and scan result; Rebind on a mount change. On the dataset page:
  origin badge, Resync, Forget and exclude, Forget, Replace file, View raw, multi-select Forget,
  disabled actions for read-only users, and a Stop button for a running cognify. On upload: a
  folder picker (`webkitdirectory`) labelled "one-shot, not synced".

---

## User Stories

- As a **team-stack operator**, I want **to point the UI at a folder under `/sources` and keep its
  dataset in sync on a schedule** so that **the dataset stays current without the CLI**.
- As an **operator**, I want **a drift preview before anything is changed** so that **I can see
  what will be added, updated and forgotten**.
- As an **operator on a 16 GB host**, I want **UI-started syncs to use the same low-memory processing
  and the same secret scan as the CLI** so that **the UI cannot run out of memory or ingest secrets**.
- As a **knowledge consumer**, I want **deleted, moved and edited files reflected in memory** so
  that **`recall()` does not cite missing or outdated documents**.
- As a **security reviewer**, I want **a sync to refuse when a mount changed, a root is empty or a
  secret is found** so that **a mistake cannot wipe a dataset or leak a credential**.

---

## Acceptance Criteria

### P1 — Engine and API

- [x] Fixture: a dataset synced from four files (A, B, C, D), then on disk A edited, B deleted,
      C renamed to C2 **with identical bytes**, D unchanged, and E added. A preview reports new 2
      (C2, E), changed 1 (A), missing 2 (B, C), unchanged 1 (D), and writes nothing (row ids and
      content hashes unchanged). — Verified: `test_service_engine.py::test_fixture_preview_apply_and_quiet_reapply` (counts + post-preview member rows unchanged); `test_classify.py::test_fixture_a_e_classifies_exactly`.
- [ ] An apply on the same state leaves member rows for exactly the four files on disk (A, C2, D,
      E); A keeps its `data_id`; C2 has a new pinned `data_id` and is searchable; a marker unique
      to B is not returned by `CHUNKS` recall. — Partial: member rows/data_id/pinned id verified in `test_fixture_preview_apply_and_quiet_reapply`; CHUNKS-recall exclusion of B's marker not yet evidenced.
- [x] A byte-identical copy (a file duplicated under another name) becomes its own member row and
      does not take over the original's row. An upload with the same bytes as a member file,
      before or **after** the sync, becomes its own row (E14), and deleting the source file later
      forgets only the member row, never the upload. — Verified: `test_classify.py::test_byte_identical_copy_is_a_new_row_not_a_takeover`; `test_identify_exclusion.py` (member excluded from dedup, upload resolves to its own row); membership-only classification in `local_folder/classify.py`.
- [x] A second apply with no disk change reports 0 new, 0 changed, 0 incomplete and 0 missing and
      makes no LLM or embedding call. — Verified: second apply in `test_fixture_preview_apply_and_quiet_reapply` asserts zero counts and zero add/cognify mock calls; live steady-state preview 2026-12-15: `unchanged=3, incomplete=0`.
- [x] A file newly matched by the source's `exclude` or the root's `.cogneeignore` is classified
      missing and forgotten; `documents_only` limits the set to `.md`, `.mdx` and `.html`.
      — Verified: `test_classify.py::test_newly_excluded_member_file_is_missing`; fixture forgets B/C members; `test_listing_guards.py::test_documents_only_limits_the_set`.
- [x] Rows that are not members are never classified or touched: uploads, raw text, another
      source, a sibling root (`/sources/1/docs` vs `/sources/1/docs-old`), a row whose caller
      metadata claims a `source_uri` under the root, and roots containing `%` or `_`.
      — Verified: `test_classify.py::test_non_member_rows_are_never_an_input`; adoption reads only canonical `original_data_location` with a literal `startswith` prefix (`service.adopt_existing_rows`, `_normalize_location`); sibling-root predicate in `test_listing_guards.py::test_root_overlap_predicate`.
- [ ] Creating a source whose root equals, contains or is inside another source's root in the same
      dataset returns 409, including two concurrent creates; the aggregate `/sources` root is
      rejected on the team stack. — Partial: sequential overlap 409 verified (`test_overlap_inside_existing_root_is_conflict`, router maps `SourceConflictError`→409); concurrent-create serialization exists (`overlap.py` per-dataset lock + PG row lock) but is not yet exercised by a concurrent test.
- [ ] Each guard closes the run `blocked` with its reason and applies nothing: missing root, file
      root, root outside one slot, slot not configured, mount changed, missing pin, listing error
      (an unreadable subdirectory beside a readable one), root with no entries at all while
      members exist, apply with `requires_preview`. — Partial: mount-changed, empty-root, requires-preview and listing-error guards verified in `test_listing_guards.py`; remaining guards implemented in `service.run_guards` (missing/not-dir root, outside-slot, slot-not-configured, missing pin) without dedicated tests yet.
- [x] A root that still has entries but no eligible file (every member deleted or excluded) is
      reconciled: a manual apply forgets every member; a **scheduled** apply that would forget
      every member is blocked with "run it manually" and changes nothing.
      — Verified: `test_listing_guards.py::test_guard_scheduled_forget_all_but_manual_allowed` (scheduled blocked, manual passes guards); forget-all apply path is the fixture's missing→forget flow.
- [ ] A scheduled apply while `requires_preview` is true is blocked and leaves it true; a preview
      that started before a Rebind, an `exclude`/`documents_only` edit or a Forget-and-exclude and
      ends after it does not clear the new requirement or serve as the baseline; blocked, failed
      and stopped previews never clear it. — Implemented (`service.execute_run` generation comparison + `run_guards.requires_preview`); generation-staleness matrix not yet covered by tests.
- [ ] A second `POST /sync` while a run is active returns 409; a scheduled slot during a run is
      skipped with one log line; a run waits while another write holds the dataset.
      — Implemented (router active-run check → 409; `LocalFolderIntegration.sync_now` catches `SourceConflictError` and logs the skip; apply holds `dataset_lock`); concurrency behavior not yet evidenced by a test.
- [ ] A write that replaces a member row while an apply is waiting for the dataset lock is seen by
      the apply's classification (classification happens under the lock), and the apply never
      forgets a row that no longer matches. — Implemented (members re-read inside `dataset_lock` in `execute_run`); lock-race scenario not yet tested.
- [ ] Stop during the add phase cancels the in-flight cognify through FR-0027, waits for its
      rollback, starts no update or forget, and closes the run `stopped` with applied counts. The
      next apply classifies the unfinished members as `incomplete` and completes them with no disk
      change. A full-rebuild `update()` returning `status="failed"` is recorded as a failed item
      and retried by the next apply. — Implemented (`_stop_requested` checks per file/phase, `request_cognify_cancel` in `_await_cognify_terminal`, failed-update recording in `_apply_phases`); live stop-mid-add run not yet evidenced (see E2E).
- [ ] Stop during the forget phase lets the in-flight forget finish, starts no other, and records
      the forgets already done. — Implemented (stop checked before each forget; completed forgets recorded synchronously); not yet evidenced by a test.
- [x] The loaders, `add()` and `update()` read only the per-run staged copies, never the files
      under `/sources`; a host edit made after staging is ingested by the next run, not this one;
      staging directories are gone after each batch, including after a failed or stopped run.
      — Verified by construction + tests: `_scan_staged`/`_apply_phases` stage per batch and delete in `finally` (incl. failure paths); fixture adds receive handles over staged copies (`test_service_engine.py` asserts UploadFile inputs).
- [x] The add phase's cognify and `update()`'s full rebuild process only their own documents: an
      unfinished upload in the same dataset stays unprocessed and untouched by the sync.
      — Verified: fixture asserts `cognify(data_ids=...)` receives exactly the new members; `update()` rebuild passes `data_ids=[pinned_id]` (covered by `test_update_result.py` suite).
- [x] Every run stores the fields listed under Data model; `GET /runs/{id}/files` pages through
      all rows with no truncation. — Verified: run/file rows asserted in `test_service_engine.py` (counts, applied_counts, baseline); files endpoint exercised live (paged rows returned per run); schema in `local_folder/models.py` + Alembic `b7c9d2e4f013` (lockstep test passes).
- [x] `update()` and `PATCH /api/v1/update` accept `processing_mode`, `data_per_batch` and
      `chunks_per_batch`, validate them like `cognify`, and forward them on the full-rebuild path.
      — Verified: `test_update_result.py` + `test_update_remote_routing.py` pass (85 tests); validation via `resolve_processing_plan` shared with cognify; router fields present in generated OpenAPI (checked 2026-12-14).
- [x] A source created on an already-ingested root adopts its rows (by `original_data_location`
      only); its first apply is refused until a current preview has run.
      — Verified: fixture adoption asserts adopted ids + blocked first apply (`requires_preview`); live: serviceNow source adopted 2 existing documents on create (2026-12-15).
- [ ] A policy saved through `PUT /api/v1/integrations/local_folder/sync/policy?account_id=<source id>`
      starts scheduled applies through a real `run_due_syncs` tick with origin `background`; pause
      holds them. — Implemented (`LocalFolderIntegration.sync_now` via scheduler origin check; generic policy routes unchanged); a real tick against the team stack not yet evidenced (see E2E).
- [ ] Resync and Forget-and-exclude return 404 for a `data_id` that is not a member and 409 while
      a run is active; `DELETE /sources/{id}?forget_documents=true` forgets only member rows;
      `DELETE /local_folder/connection?delete_data=true` returns 400 and deletes nothing.
      — Partial: membership checks + 400 disconnect verified (`test_integration_split.py` asserts `dataset_name()` is None → generic route 400; existing router suite passes); resync/forget-and-exclude 404/409 and member-only source deletion implemented in `service.py`/router without dedicated tests yet.
- [x] The OAuth routes (`authorize`, `start`, `callback`, `events`) return 404 for `local_folder`;
      every existing OAuth provider still passes its tests after the base split.
      — Verified: `test_integration_split.py::test_oauth_resolver_refuses_non_oauth_provider_with_404`; integrations suites pass post-split (registry/router/status/connect/oauth-flow/events/connection-ended, 201 tests 2026-12-14).
- [ ] Permissions: a read-only key gets 403 on create, edit, sync, stop, resync and forget, and can
      list and read sources, runs and files of datasets it can read. A scheduled run whose owner
      lost write permission is blocked. — Implemented (router `_require` per action; `execute_run` permission guards incl. owner-as-actor for scheduled runs); no dedicated permission tests yet.
- [x] With no preflight hook registered (non-team server) every run passes preflight; the engine
      imports nothing from the team deployment. — Verified: `test_preflight.py` no-hook/hook-seam tests; engine fixture runs hook-free; team Gitleaks module is loaded only via `COGNEE_INGEST_PREFLIGHT=gitleaks` (`preflight.load_preflight_hook_from_env`).
### P2 — Team security and deployment

- [x] The team image contains Gitleaks 8.30.1; the build fails if its checksum does not match. — Verified: Dockerfile `gitleaks` stage downloads v8.30.1 and `sha256sum -c` verifies per-arch checksums (both computed from the release tarballs 2026-12-14); image built successfully 2026-12-15 (build log `[gitleaks 2/2]`), startup registered the hook live.
- [ ] A sync that would add or update a file containing an unreviewed secret closes
      `blocked by secret scan`, applies nothing, and stores the redacted report; adding the exact
      fingerprint to the host `gitleaks.ignore` (manual edit, mode 0600) lets the next run pass.
      — Partial: hook-level behavior unit-verified (`test_preflight.py::test_gitleaks_hook_translates_slots_and_suppresses_reviewed` — blocked status, redacted 0600 report, reviewed fingerprint suppresses); a live planted-secret sync run is still pending (see E2E).
- [ ] A `PATCH /api/v1/update` replacement containing a planted secret is refused on both the
      incremental and the full-rebuild branch, and nothing is extracted.
      — Implemented: `update()` runs `_run_replacement_preflight` before either branch (`api/v1/update/update.py`); live planted-secret PATCH not yet evidenced.
- [ ] The container cannot write `gitleaks.ignore` (read-only mount verified as in FR-0004 V3).
      — Partial: compose mounts `${COGNEE_STATE_DIR}:/state:ro` (verified in `docker compose config` output 2026-12-15); an in-container write attempt has not been recorded as evidence.
- [x] The allowlist module is the only implementation: `scripts/cognee_ingest.py` imports or calls
      it and keeps no copy of the generation code; existing preflight tests pass against it.
      — Verified: generation + fingerprint loading live only in `local_folder/gitleaks_allowlist.py`; the script delegates via `_load_gitleaks_allowlist_module()`; `test_cognee_ingest.py` allowlist/loader cases pass against the wrappers (63 tests).
- [ ] Two sources syncing at once, one containing a planted secret: only that run is blocked, each
      run references its own report, and neither report is overwritten later.
      — Implemented by construction (per-run report path `gitleaks-report-<token>.json`, per-source runs); concurrent planted-secret scenario not yet evidenced.
- [x] A fingerprint already reviewed for the CLI host scan (absolute host path) suppresses the same
      finding in a server-side scan of `/sources/<n>/...`; the report shows host paths.
      — Verified: `test_gitleaks_hook_translates_slots_and_suppresses_reviewed` asserts `/sources/1/...` → `COGNEE_SOURCE_1_HOST/...` translation in fingerprint + report and suppression by the exact reviewed host-path fingerprint.
- [ ] A one-shot `cognee_ingest.py <path>` of a folder with a planted secret is refused by the
      server (400) and stores nothing; a browser folder upload containing it is refused the same way.
      — Implemented: `add()` runs `preflight_ingest_data` (400 `IngestionError` on block) for server paths and staged uploads; live planted-secret one-shot/upload not yet evidenced.
- [x] With `COGNEE_INGEST_PREFLIGHT=gitleaks` and the binary missing or the wrong version, the API
      refuses to start. — Verified: `validate_gitleaks_installation` + lifespan `validate_preflight_configuration()` in `api/client.py`; missing-binary case unit-tested (`test_gitleaks_version_gate`); live startup with correct binary registered the hook (container log 2026-12-15).
- [ ] `cognee_team.py up` passes `COGNEE_SOURCE_n_HOST`; `check` fails if any is missing or
      differs from the mounts, if `INTEGRATIONS_SYNC_SCHEDULER_ENABLED` is not `true`, or if the
      API runs more than one worker.
- [ ] Restarting `up` with the `--source` order changed makes every source on a moved slot refuse
      with `mount changed` until it is rebound.

### P3 — CLI

- [ ] Every subcommand maps to one REST call and prints the server's result; exit codes: 0 success,
      1 refusal or failure, 2 usage.
- [ ] `sync preview` and `sync history` print per-class counts and page through all file rows.
- [ ] The one-shot ingest's 409 prints each conflicting file and the `sync` command to run.
- [ ] Nothing in the script runs Gitleaks or reads the server log any more.

### P4 — UI

- [ ] An operator can, using only the UI: create a source by browsing a mount, set options and a
      schedule, preview, apply, stop, pause, resume, rebind and remove it, with the same results as
      the CLI on the same fixture.
- [ ] The options editor shows server defaults (for example "server default: sequential, 16") and
      rejects `sequential` with `data_per_batch` above 1 before sending.
- [ ] Deployment memory settings are shown read-only with the note that `cognee_team.py up` changes them.
- [ ] Drift preview and run history list every file, paged; nothing is cut off.
- [ ] Dataset page: origin badge; Resync, Forget and exclude, and Forget (with the re-add warning)
      on folder rows; Replace file and Forget on upload rows; View raw; multi-select Forget with a
      confirmation listing every item; actions disabled for read-only users.
- [ ] A running cognify on the dataset page shows progress, `stalled` and a working Stop.
- [ ] The folder upload picker ingests a browser folder as a one-shot, non-synced upload.
- [ ] Jest tests cover the new modules and pages; `npm run lint` and `npm run build` pass.

### End-to-end (recorded, 16 GB host)

- [ ] Using the exact `up` command in Problem §2 with the three sources: create one source per
      slot through the UI (adopting existing rows) and preview each.
- [ ] Edit, add, delete and rename files; apply; confirm with `recall` (`CHUNKS`).
- [ ] Stop a run mid-add; then complete it with a new run.
- [ ] A scheduled run fires and completes.
- [ ] A remounted slot and a planted test secret are both refused with nothing applied.
- [ ] No OOM; peak API container memory, Gitleaks scan duration and peak staging size per source
      recorded (FR-0025-style evidence) and attached here.

---

## Scope

### In scope

- `local_folder` connector, classification, guards, preflight hook, run records, REST API.
- Scheduling through the existing sync-policy scheduler.
- Server-side Gitleaks on the team stack; mount pin; scheduler pins.
- `update()` processing-option forwarding.
- Team CLI subcommands.
- UI: Local folders, source page, preview, runs, stop, schedule, per-document actions, folder
  upload, cognify stop on the dataset page.
- Docs: runbook sections, `.agents/skills/cognee-ingestion` and `cognee-forget` pointers, an
  example in `examples/` listed in `examples/README.md` (new user-facing feature).

### Out of scope

- A file-system watcher that syncs on every save.
- Changing mounts from the UI or adding more than three slots.
- Code-project roots ingested through the code route (FR-0011 covers repository prose).
- S3 prefixes and repository URLs.
- Keeping `data_id` across a rename.
- Email, Slack or other notifications.
- A run-history retention or cleanup policy.
- Changes to `cognee-cli`.
- Removing dlt staging copies (not used by this connector).

---

## Affected Components

| File or module | Phase | Change | Notes |
|---|---|---|---|
| `cognee/modules/integrations/base.py` | P1 | Modify | Split `Integration` from `OAuthIntegration` (E6) |
| `cognee/modules/integrations/registry.py` | P1 | Modify | Type on `Integration` |
| `cognee/modules/integrations/local_folder/` | P1 | New | Connector, membership, classification, guards, preflight hook, runs |
| `cognee/modules/integrations/scheduled_sync.py`, `sync_policy/` | P1 | Review / reuse | `sync_now(credential)` = apply; origin `background`; slot skip when a run is active |
| `cognee/api/v1/integrations/routers/get_integrations_router.py` | P1 | Modify | Generic vs OAuth resolver split (E13); `local_folder` routes; disconnect safety (E11) |
| `cognee/alembic/versions/` | P1 | New | Membership, run and file-row tables |
| `cognee/tasks/ingestion/resolve_data_directories.py`, `ignore.py` | P1 | Modify | Fail-closed listing mode (E12); otherwise the one selection definition |
| `cognee/tasks/ingestion/ingest_data.py` | P1 | Modify | Hash dedup excludes source members (E14); pinned adds (E8) use the existing path |
| `cognee/api/v1/cognify/cognify.py`, `cognee/modules/pipelines/operations/pipeline.py` | P1 | Modify | `data_ids` selection (E15) |
| `cognee/api/v1/update/incremental.py` | P1 | Modify | Preflight on the replacement before extraction |
| `cognee/infrastructure/locks/dataset_lock.py` | P1 | Reuse | Apply lock boundary |
| `cognee/api/v1/add/add.py`, `cognee/api/v1/remember/routers/get_remember_router.py`, `cognee/api/v1/add/routers/get_add_router.py` | P1 | Modify | Ingest preflight hook for server paths and uploads |
| `cognee/api/v1/update/update.py`, `update/routers/get_update_router.py` | P1 | Modify | E7 |
| `cognee/api/v1/forget/forget.py`, `cognee/api/v1/cognify/routers/get_cognify_router.py`, `cognee/modules/cognify/rollback.py` | P1 | Reuse | Forget; FR-0027 cancel and rollback (E10) |
| `Dockerfile` (team build) | P2 | Modify | Gitleaks 8.30.1, checksum-pinned |
| `distributed/deploy/team/docker-compose.yml`, `cognee_team.py` | P2 | Modify | Review-file mount, report directory, `COGNEE_SOURCE_n_HOST`, `COGNEE_INGEST_PREFLIGHT`, scheduler pin, `check` |
| `scripts/cognee_ingest.py` | P2, P3 | Modify | Allowlist code moved out; host scan and log scraping removed; subcommands; 409 message |
| `cognee-frontend/src/app/(app)/integrations/` | P4 | Modify / new | Local folders section and source page |
| `cognee-frontend/src/app/(app)/datasets/[id]/DatasetDetailPage.tsx`, `datasets/partials/DocumentList.tsx`, `DocumentsPanel.tsx` | P4 | Modify | Per-document actions, cognify stop |
| `cognee-frontend/src/modules/integrations/`, `modules/datasets/`, `modules/ingestion/addFiles.ts` | P4 | New / modify | API clients; folder upload |
| `docs/guides/cognee-team-local-deployment.md`, `docs/divergence-register.md` | all | Modify | Runbook; register rows per phase |
| `cognee/tests/unit/modules/integrations/local_folder/`, `cognee/tests/integration/`, `cognee/tests/unit/deploy/` | all | New | Tests |

---

## Architecture Notes

- **Why the integrations framework (D1).** It already gives connections, a registry, `sync_now`,
  a slot-claiming scheduler with pause, progress reporting, generic routes and UI cards. A second
  scheduler would break the repository's DRY rule.
- **One selection rule.** The classifier calls the same listing functions ingest uses (in their
  fail-closed mode), so a preview cannot disagree with what an ingest would take.
- **Identity.** Membership, not origin metadata, decides what a source owns (E9). Adds are pinned
  (E8), so content-hash dedup never merges a source's file into another row. On the team stack the
  mount pin (D8) ties `file:///sources/<n>/...` to a host folder.
- **Cost.** A quiet sync hashes every listed file and calls no LLM. Changed files are re-extracted
  chunk-level; a non-text file or an unverified graph adapter falls back to a full rebuild of that
  document, now with the source's options (E7). Memory follows the source's processing mode and
  the server defaults, so a sequential source on the 16 GB host behaves like the CLI run.
- **Event loop.** Listing and hashing run off the event loop (`asyncio.to_thread`), per the
  repository's responsiveness rule.
- **Public API changes.** New `local_folder` routes; three new fields on `PATCH /api/v1/update`;
  check the generated Swagger schema.
- **ADR.** Add one ADR for "folder sources as a non-OAuth integration with destructive sync"
  (E6, D1, D5, D8).

---

## Security Considerations (threat model)

| Threat | Control |
|---|---|
| Mass forget from an unmounted, empty, stubbed or remounted root | Fail-closed listing (E12); unconfigured-slot and no-entries guards; scheduled applies never forget every member; mount pin with Rebind and forced preview (D8) |
| Forgetting a renamed or duplicated file, or a matching upload, through content-hash dedup | Pinned adds (E8); dedup excludes members (E14) |
| Forgetting rows a source does not own | Server-maintained membership (E9); caller `source_uri` ignored; non-overlapping roots; per-item membership checks on Resync, Forget-and-exclude and source removal |
| Deleting a whole dataset through the generic disconnect | `dataset_name()` is `None` for `local_folder`; route returns 400 (E11) |
| A concurrent writer changing a row between classification and forget | Apply holds the dataset lock from classification to the end of forget |
| Secrets ingested by UI, scheduled, one-shot or upload ingest | Server-side Gitleaks hook on every path; whole run blocked on unreviewed findings (D2); fail-closed startup |
| A file changed after it was scanned | Loaders read only the staged snapshot that was scanned |
| Processing other users' unfinished documents with a source's options | `cognify(data_ids=...)` for the sync and `update()`'s rebuild (E15) |
| One run reading another run's scan report | Per-run report and config locations, created securely |
| Bypassing the secret review from the UI or server | Review file mounted read-only; no API writes it |
| Re-including denied files through `exclude` | `!` patterns that clash with `global.cogneeignore` rejected, as for `.cogneeignore` |
| Path traversal through browse or source creation | Paths resolved and kept inside `COGNEE_ALLOWED_LOCAL_FILE_ROOTS` and one slot; literal prefix matching; strict ingest on; no symlinks followed; no shell |
| Privilege misuse | Dataset write for add/update, delete for forget, checked per run (scheduled runs as the owner) and per action; read-only keys get 403 |
| Leaking content through logs or run rows | Relative paths, counts and error classes only; redacted Gitleaks report, mode 0600 |
| Scheduler running syncs twice | Single worker pinned and checked (E5); one active run per source (D5) |
| Audit | With `PROVENANCE_TRACKING=true` every forget writes a tombstone; run records name the actor and trigger |

---

## Testing Requirements

### Unit tests

- Classification: new, changed, unchanged, incomplete, missing, rename with identical bytes,
  byte-identical copy, newly excluded, `documents_only`, sibling-root prefix, roots with `%`/`_`,
  forged caller `source_uri`, non-member rows.
- Adoption by `original_data_location` only; overlap rejection including concurrent creates.
- Fail-closed listing: an unreadable subdirectory raises.
- Guards: each refusal reason; an empty root with no members is allowed.
- Preview validity: generation binding, stale preview after Rebind, blocked/failed/stopped
  previews, scheduled apply with `requires_preview`.
- State machine: phase order; Stop before and during each phase; no new forget after Stop.
- Staged snapshot: loaders receive staged paths only; staging removed per batch and on failure.
- E14: an unpinned upload with a member's bytes gets its own row. E15: `cognify(data_ids=...)`
  processes only the named documents.
- Overlap of runs: 409 on manual; slot skip on schedule.
- `exclude` validation against `global.cogneeignore`.
- E6/E13: resolver split; existing OAuth providers still register and pass their tests; OAuth
  routes 404 for `local_folder`; disconnect with `delete_data` returns 400.
- E7: `update()` forwards and validates the three options.
- Allowlist module: existing `test_cognee_ingest.py` preflight cases run against the shared module;
  per-run report paths.
- `cognee_team.py check`: missing or mismatched `COGNEE_SOURCE_n_HOST`, scheduler flag,
  `COGNEE_INGEST_PREFLIGHT`, worker count.

### Integration tests

- With LLM and embeddings mocked: create a source, adopt, preview, apply the A-E fixture, assert
  member rows, `data_id` stability, pinned ids and recall; second apply makes no extraction call.
- Concurrent replacement of a member row while an apply waits for the dataset lock.
- Stop mid-add with a background cognify: rollback awaited, `incomplete` completed on the next
  apply with no disk change; failed full-rebuild update retried.
- Scheduled apply through `run_due_syncs` with a test clock, via the real policy routes.
- Preflight hook returning `blocked` for a sync, a one-shot path ingest and an upload: nothing
  stored.

### Frontend (Jest)

- API client modules for sources, runs, files, browse and per-document actions.
- Source page: options editor validation, preview paging, Stop, schedule editor, Rebind prompt.
- Dataset page: action availability by origin and permission; bulk forget confirmation.

### Manual verification

The End-to-end acceptance list above, recorded with timestamps, run ids and peak memory.

---

## Open Questions

| Question | Status |
|---|---|
| Run records: new tables, or an extension of `sync_progress`'s `PipelineRun` snapshot? | Implementation choice in P1; the REST contract above is fixed |
| Does the generic `/{provider}/resources` route fit the mount browser, or does it need `/browse`? | Prefer the generic route if its signature accepts a path; otherwise `/browse` as specified |
| HTML rows ingested before `GIT-HOME/.cogneeignore` added `*.html` (FR-0026) become missing on the first apply and are forgotten | Intended; called out in the runbook so the forced preview is read |
| Gitleaks cost per run | Only the staged new and changed files are scanned, so a quiet scheduled run scans nothing. The E2E records scan duration for a first apply of each source |
| Disk use while staging a first apply of a large root (`/sources/3` = `GIT-HOME`) | Batches bound it; the E2E records peak staging size |

---

## References

- `docs/memory-internals.md` ("ADD", "UPDATE: Chunk-Level Incremental Updates")
- `docs/integration-sync-schedule.md`, `cognee/modules/integrations/`
- `cognee/tasks/ingestion/connectors/obsidian.md`, `examples/guides/obsidian.py`
- `docs/guides/cognee-team-local-deployment.md` (team ingest, low-memory settings, Gitleaks review)
- `.agents/skills/cognee-ingestion/SKILL.md`, `.agents/skills/cognee-forget/SKILL.md`
- [FR-0003](archive/FR-0003-cogneeignore-directory-ingestion-filter.md), [FR-0011](FR-0011-git-repository-markdown-ingestion-and-ignore-rules-on-code-projects.md),
  [FR-0024](archive/FR-0024-gitleaks-preflight-false-positive-controls.md), [FR-0025](archive/FR-0025-sequential-cognify-processing-low-memory.md),
  [FR-0027](archive/FR-0027-cognify-run-lifecycle-recovery-and-cancellation.md)
- topoteretes/cognee#6241 (Obsidian connector), topoteretes/cognee#5943 (missing source files fail cognify)
- Design session record: grill-me decisions D1-D10, 2026-12-14; code-evidence decisions E1-E13
  (E8-E13 from an independent design review the same day)
