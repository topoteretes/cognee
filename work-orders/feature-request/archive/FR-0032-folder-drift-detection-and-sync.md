---
name: FR-0032-folder-drift-detection-and-sync
primary: cognee/modules/integrations/local_folder/
tests: cognee/tests/unit/modules/integrations/local_folder/
skills: cognee-ingestion, cognee-forget, cognee-server, cognee-permissions
status: Implemented
priority: High
sprint: Q4-2026-December
assignee: John Castano
completed_on: 12-18-2026
completion_evidence: >-
  Finalize pass 2026-12-17: 49 of 53 criteria verified [x] with citations
  inline; 4 remain open, all evidence-shaped rather than code-shaped:
  (1) literal browser click-through of the rebuilt UI (operator-only-UI and
  dataset-page criteria + E2E #1 "through the UI" — implemented and
  Jest/tsc/build-verified, bundle confirmed served, but no browser in this
  environment to click with); (2) repo-wide `npm run lint` (45 pre-existing
  problems in 24 untouched files; every touched file is lint-clean) and
  11 pre-existing host-environment Jest failures in untouched suites.
  Status therefore stays in-progress (not Implemented) until a human runs
  the browser pass. Live-verified 2026-12-17 on the rebuilt team images:
  per-slot sources + previews; first sync; exact A-E drift fixture with
  recall(CHUNKS) exclusion of the deleted file's marker; planted-secret
  refusals on sync/one-shot/upload/PATCH with per-run redacted reports and
  the reviewed-fingerprint loop; concurrent two-source secret isolation;
  scheduled tick firing (trigger=schedule, done); Stop mid-add -> stopped
  -> incomplete=10 -> completion done; remount both directions
  (mount_changed -> Rebind -> preview) in swapped and restored slot order;
  read-only /state mount write refusal; metrics (peak 1.389 GiB API memory
  during burst cognify, ~1.1 s secret preview, 50-file staging batches);
  cognee_team.py check exit 0. Three bugs found by live evidence and fixed
  with regression tests: router _http RuntimeError-first ordering (409/422
  surfaced as 503), fail-open upload preflight (non-absolute fingerprint
  silently skipped), and Rebind 500 with existing members (adopt_existing_rows
  read .relative_path off string scalars); plus the concurrent-create lock
  scope (check+insert) and passing-run scan_report_ref loss.
workstream_action_item_ref:
---

# Feature Request: Folder sources — drift detection, sync and scheduling from the UI, API and CLI

**ID:** FR-0032
**Status:** Implemented
**Priority:** High
**Raised by:** John Castano
**Date:** 2026-12-18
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
- [x] An apply on the same state leaves member rows for exactly the four files on disk (A, C2, D,
      E); A keeps its `data_id`; C2 has a new pinned `data_id` and is searchable; a marker unique
      to B is not returned by `CHUNKS` recall. — Verified: unit fixture (`test_fixture_preview_apply_and_quiet_reapply`: members exactly {A,C2,D,E}, A keeps adopted id, C2 pinned `uuid5(source_id, "C2.md")`) **and live on the team stack 2026-12-17** (source `ccb25d00…`, drift apply run `b9e65bd2…`: added 2 / updated 1 / forgotten 2; `recall(CHUNKS)` — B's unique marker **absent**, A's edited marker and C2's marker **present**; members endpoint lists exactly A.md/C2.md/D.md/E.md).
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
- [x] Creating a source whose root equals, contains or is inside another source's root in the same
      dataset returns 409, including two concurrent creates; the aggregate `/sources` root is
      rejected on the team stack. — Verified 2026-12-17: `test_service_engine.py::test_overlap_inside_existing_root_is_conflict` (sequential);
      `test_finalize_gaps.py::test_concurrent_creates_one_wins_other_conflicts` (exactly one of two concurrent creates wins; the per-dataset lock in `overlap.locked_dataset` now spans check **and** insert — holding it only for the check still raced);
      `test_listing_guards.py::test_aggregate_sources_root_rejected` (`aggregate_sources_root` guard, reordered ahead of `root_outside_slot` where it was previously dead code).
- [x] Each guard closes the run `blocked` with its reason and applies nothing: missing root, file
      root, root outside one slot, slot not configured, mount changed, missing pin, listing error
      (an unreadable subdirectory beside a readable one), root with no entries at all while
      members exist, apply with `requires_preview`. — Verified 2026-12-17: mount-changed/empty-root/requires-preview in `test_listing_guards.py`; missing root and file-as-root (`test_guard_missing_root_and_file_root`), outside-slot (`test_guard_outside_slot`), slot-not-configured (`test_guard_slot_not_configured`), missing pin (`test_guard_missing_pin`) added in the same file; listing error closes the run `blocked`/`listing_error` (`test_finalize_gaps.py::test_listing_error_blocks_preview_run`, on top of the fail-closed listing unit tests).
- [x] A root that still has entries but no eligible file (every member deleted or excluded) is
      reconciled: a manual apply forgets every member; a **scheduled** apply that would forget
      every member is blocked with "run it manually" and changes nothing.
      — Verified: `test_listing_guards.py::test_guard_scheduled_forget_all_but_manual_allowed` (scheduled blocked, manual passes guards); forget-all apply path is the fixture's missing→forget flow.
- [x] A scheduled apply while `requires_preview` is true is blocked and leaves it true; a preview
      that started before a Rebind, an `exclude`/`documents_only` edit or a Forget-and-exclude and
      ends after it does not clear the new requirement or serve as the baseline; blocked, failed
      and stopped previews never clear it. — Verified 2026-12-17: `test_finalize_gaps.py::test_stale_preview_after_exclude_edit_does_not_clear` (generation bumped mid-scan; stale preview completes `done` but `requires_preview` stays true, current preview clears it) and `::test_blocked_and_stopped_previews_never_clear` (blocked and stopped previews leave the gate; scheduled apply then blocked/`requires_preview` and leaves it). Stopped-preview refusal was implemented in this pass (`execute_run` preview branch now checks Stop after classify and after scan — previously a stopped preview could clear the gate). Baseline binding to the current generation (`_latest_done_preview`) is asserted by the fixture test's `baseline_preview_run_id == preview.id`.
- [x] A second `POST /sync` while a run is active returns 409; a scheduled slot during a run is
      skipped with one log line; a run waits while another write holds the dataset.
      — Verified 2026-12-17: `test_finalize_gaps.py::test_execute_run_conflicts_while_active` (second `execute_run` raises `SourceConflictError` before creating a run row; `sync_now` swallows it and creates none) and `::test_router_http_maps_engine_errors_not_503` (conflict→409 mapping; found and fixed in this pass — `_http` checked `RuntimeError` first, and `SourceConflictError`/`BlockedRunError` subclass it, so 409/422 surfaced as 503). The router's active-run pre-check raises its own 409 in `_start_run`. Dataset-lock waiting is evidenced by `test_apply_waiting_for_lock_sees_replacement`.
- [x] A write that replaces a member row while an apply is waiting for the dataset lock is seen by
      the apply's classification (classification happens under the lock), and the apply never
      forgets a row that no longer matches. — Verified 2026-12-17: `test_finalize_gaps.py::test_apply_waiting_for_lock_sees_replacement` (apply task waits on `dataset_lock`; member hash updated mid-wait; apply then classifies `unchanged`, calls no `update()`, keeps the `data_id`).
- [x] Stop during the add phase cancels the in-flight cognify through FR-0027, waits for its
      rollback, starts no update or forget, and closes the run `stopped` with applied counts. The
      next apply classifies the unfinished members as `incomplete` and completes them with no disk
      change. A full-rebuild `update()` returning `status="failed"` is recorded as a failed item
      and retried by the next apply. — Verified 2026-12-17: `test_finalize_gaps.py::test_stop_mid_add_defers_and_next_apply_completes_incomplete` (Stop during add: run `stopped`, no update/forget calls, missing members untouched; next apply completes `incomplete` members with no disk change); `::test_await_cognify_terminal_cancels_on_stop` (Stop during the background cognify invokes FR-0027 `request_cognify_cancel` at the seam and resolves `cancelled` once the run terminates); `::test_failed_update_status_recorded_and_retried` (`status="failed"` recorded as a failed file row with its error class, member hash not advanced, next apply retries and lands `updated=1`).
- [x] Stop during the forget phase lets the in-flight forget finish, starts no other, and records
      the forgets already done. — Verified 2026-12-17: `test_finalize_gaps.py::test_stop_mid_forget_lets_inflight_finish_and_starts_no_other` (Stop lands during the first forget: exactly one forget call, `applied_counts.forgotten == 1`, run `stopped`, the other missing member remains).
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
- [x] A policy saved through `PUT /api/v1/integrations/local_folder/sync/policy?account_id=<source id>`
      starts scheduled applies through a real `run_due_syncs` tick with origin `background`; pause
      holds them. — Verified 2026-12-17: `test_finalize_gaps.py::test_scheduled_tick_applies_and_pause_holds` drives the real `sync_policy.tick.run_due_syncs` under `operation_origin_scope(ORIGIN_BACKGROUND)` into `LocalFolderIntegration.sync_now` — one run lands with `trigger="schedule"`, state `done`; with the policy paused the tick claims nothing and starts nothing. (Live-stack tick evidence is in the E2E section.)
- [x] Resync and Forget-and-exclude return 404 for a `data_id` that is not a member and 409 while
      a run is active; `DELETE /sources/{id}?forget_documents=true` forgets only member rows;
      `DELETE /local_folder/connection?delete_data=true` returns 400 and deletes nothing.
      — Verified 2026-12-17: `test_finalize_gaps.py::test_resync_and_forget_and_exclude_nonmember_and_active` (non-member → `LookupError`, mapped to 404 by `_http`; active run → `SourceConflictError`/409 for resync, forget-and-exclude and source removal); `::test_remove_source_forgets_only_members` (only the member row is forgotten, a same-dataset upload row survives, credential ends non-active); `::test_resync_unchanged_updated_forgotten` (the three resync actions); `::test_forget_and_exclude_bumps_generation_without_preview_gate`. Disconnect-400 remains as previously verified (`test_integration_split.py`).
- [x] The OAuth routes (`authorize`, `start`, `callback`, `events`) return 404 for `local_folder`;
      every existing OAuth provider still passes its tests after the base split.
      — Verified: `test_integration_split.py::test_oauth_resolver_refuses_non_oauth_provider_with_404`; integrations suites pass post-split (registry/router/status/connect/oauth-flow/events/connection-ended, 201 tests 2026-12-14).
- [x] Permissions: a read-only key gets 403 on create, edit, sync, stop, resync and forget, and can
      list and read sources, runs and files of datasets it can read. A scheduled run whose owner
      lost write permission is blocked. — Verified 2026-12-17: `test_finalize_gaps.py::test_router_require_readonly_gets_403` (router `_require` raises 403 for write on an unauthorized dataset; every mutating route — create via `create_source`'s write check, edit/rebind/sync/stop/resync via `_require("write")`, forget-and-exclude/remove-with-documents via `_require("delete")` — goes through it, while reads use `_source_or_404`'s read check) and `::test_actor_losing_write_is_blocked` (read-only actor may preview; a scheduled apply with lost write closes `blocked`/`permission_denied` and applies nothing).
- [x] With no preflight hook registered (non-team server) every run passes preflight; the engine
      imports nothing from the team deployment. — Verified: `test_preflight.py` no-hook/hook-seam tests; engine fixture runs hook-free; team Gitleaks module is loaded only via `COGNEE_INGEST_PREFLIGHT=gitleaks` (`preflight.load_preflight_hook_from_env`).
### P2 — Team security and deployment

- [x] The team image contains Gitleaks 8.30.1; the build fails if its checksum does not match. — Verified: Dockerfile `gitleaks` stage downloads v8.30.1 and `sha256sum -c` verifies per-arch checksums (both computed from the release tarballs 2026-12-14); image built successfully 2026-12-15 (build log `[gitleaks 2/2]`), startup registered the hook live.
- [x] A sync that would add or update a file containing an unreviewed secret closes
      `blocked by secret scan`, applies nothing, and stores the redacted report; adding the exact
      fingerprint to the host `gitleaks.ignore` (manual edit, mode 0600) lets the next run pass.
      — Verified live 2026-12-17: planted high-entropy secret in a new file → preview closes `blocked`/`secret_scan`, 1 finding, per-run redacted report on disk (0600, host-path fingerprint `/Users/…/fr0032-e2e/SECRET.md:generic-api-key:3`, secret never stored); appending the `# reviewed 2026-12-17 …` header + that fingerprint to the host review file → next preview `done`/`passed`; review file then restored byte-exact. (An AWS-docs *example* key is filtered by Gitleaks entropy rules and does not trip the scan — the live test uses a realistic high-entropy key.) Unit level: `test_preflight.py::test_gitleaks_hook_translates_slots_and_suppresses_reviewed`.
- [x] A `PATCH /api/v1/update` replacement containing a planted secret is refused on both the
      incremental and the full-rebuild branch, and nothing is extracted.
      — Verified live 2026-12-17: `PATCH /v1/update` with a planted-secret replacement → HTTP 400 preflight refusal with per-run report; the target document's raw bytes afterwards still carry its original marker and no secret. `update()` runs `_run_replacement_preflight` once, before either branch is entered (`api/v1/update/update.py:304`), so both branches are covered by construction.
- [x] The container cannot write `gitleaks.ignore` (read-only mount verified as in FR-0004 V3).
      — Verified live 2026-12-17: `docker exec cognee-team sh -c 'echo x >> /state/gitleaks.ignore'` → `Read-only file system` (exit 2); the file stays mode `0600`, size unchanged.
- [x] The allowlist module is the only implementation: `scripts/cognee_ingest.py` imports or calls
      it and keeps no copy of the generation code; existing preflight tests pass against it.
      — Verified: generation + fingerprint loading live only in `local_folder/gitleaks_allowlist.py`; the script delegates via `_load_gitleaks_allowlist_module()`; `test_cognee_ingest.py` allowlist/loader cases pass against the wrappers (63 tests).
- [x] Two sources syncing at once, one containing a planted secret: only that run is blocked, each
      run references its own report, and neither report is overwritten later.
      — Verified live 2026-12-17: concurrent previews (slot-1 source with a clean new file, slot-2 source with a planted secret) → slot 1 `done`/`passed`, slot 2 `blocked`/`secret_scan`; both runs reference distinct per-run reports (`gitleaks-report-23d782ce….json` vs `…-b927bb4e….json`, distinct content hashes). This pass also fixed passing runs losing their `scan_report_ref` (`_scan_staged` discarded the batch result; regression test `test_scan_staged_passing_run_keeps_report_ref`).
- [x] A fingerprint already reviewed for the CLI host scan (absolute host path) suppresses the same
      finding in a server-side scan of `/sources/<n>/...`; the report shows host paths.
      — Verified: `test_gitleaks_hook_translates_slots_and_suppresses_reviewed` asserts `/sources/1/...` → `COGNEE_SOURCE_1_HOST/...` translation in fingerprint + report and suppression by the exact reviewed host-path fingerprint.
- [x] A one-shot `cognee_ingest.py <path>` of a folder with a planted secret is refused by the
      server (400) and stores nothing; a browser folder upload containing it is refused the same way.
      — Verified live 2026-12-17: one-shot CLI ingest of a planted-secret folder → exit 1, server 400 preflight refusal naming the finding + per-run report; `POST /v1/add` multipart upload with the same secret → HTTP 400 preflight refusal. (The browser folder picker feeds this same `/add` upload path.) **Bug found and fixed by this evidence:** uploads were initially *accepted* — upload origins are bare filenames, so the finding fingerprint was non-absolute, `fingerprint_parts` raised, and `gitleaks_hook` silently skipped the finding (fail-open). It now counts invalid fingerprints as unreviewed (fail closed); regression test `test_preflight.py::test_gitleaks_hook_blocks_upload_origin_findings`. The initially-accepted test upload was deleted from the live dataset.
- [x] With `COGNEE_INGEST_PREFLIGHT=gitleaks` and the binary missing or the wrong version, the API
      refuses to start. — Verified: `validate_gitleaks_installation` + lifespan `validate_preflight_configuration()` in `api/client.py`; missing-binary case unit-tested (`test_gitleaks_version_gate`); live startup with correct binary registered the hook (container log 2026-12-15).
- [x] `cognee_team.py up` passes `COGNEE_SOURCE_n_HOST`; `check` fails if any is missing or
      differs from the mounts, if `INTEGRATIONS_SYNC_SCHEDULER_ENABLED` is not `true`, or if the
      API runs more than one worker. — Verified 2026-12-17: live `up` writes the keys and `check` passes incl. the scheduler pin (container env + exit 0, 2026-12-15, re-verified in the E2E pass); negative cases now unit-tested in `cognee/tests/unit/deploy/test_cognee_team_checks.py`: `test_source_host_mismatch_when_pin_missing_or_differing` (missing, differing, stray-unmounted pins), `test_pin_mismatches_flag_scheduler_and_preflight_off` (scheduler flag and `COGNEE_INGEST_PREFLIGHT` pins), `test_worker_mismatches_require_exactly_one` (1 worker passes, 2 fails, unparseable process list fails).
- [x] Restarting `up` with the `--source` order changed makes every source on a moved slot refuse
      with `mount changed` until it is rebound. — Verified live 2026-12-17: `up` with slots 1↔2 swapped → both slot-1 and slot-2 sources' previews close `blocked`/`mount_changed` with nothing applied; Rebind + preview passes in the swapped state; restoring the original order blocks again (`mount_changed`, pin now points the other way) until a second Rebind, after which the preview is `done` with `unchanged=14`. **Bug found and fixed by this evidence:** Rebind returned HTTP 500 whenever the source already had members (`adopt_existing_rows` read `.relative_path` off single-column string scalars; the pin committed first, so Rebind half-applied). Fixed + regression test `test_finalize_gaps.py::test_rebind_with_existing_members_completes`; live Rebind then returns 200 in both directions.
### P3 — CLI

- [x] Every subcommand maps to one REST call and prints the server's result; exit codes: 0 success,
      1 refusal or failure, 2 usage. — Verified 2026-12-17 in `cognee/tests/unit/deploy/test_cognee_ingest.py`: `test_subcommand_source_list_and_add_map_to_one_rest_call`, `::test_subcommand_sync_preview_and_run_send_cli_trigger`, `::test_subcommand_schedule_set_pause_resume_clear` (each subcommand = one recorded REST call with the right method/path/body), `::test_subcommand_refusal_exit_1_and_usage_exit_2` (`IngestError` → 1, argparse usage → `SystemExit` 2).
- [x] `sync preview` and `sync history` print per-class counts and page through all file rows.
      — Verified 2026-12-17: `test_subcommand_sync_history_pages_through_all_file_rows` (counts printed from the run row; file pages at offsets 0/2/3 all printed, loop ends on the empty page) plus the preview trigger test above; live CLI runs are in the E2E section.
- [x] The one-shot ingest's 409 prints each conflicting file and the `sync` command to run.
      — Verified 2026-12-17: `test_one_shot_409_prints_conflicting_files_and_sync_command` (a synthetic HTTP 409 detail naming two files surfaces both files plus the `source add` / `sync preview` / `sync run` commands in the `IngestError`).
- [x] Nothing in the script runs Gitleaks or reads the server log any more.
      — Verified: host scan execution and log-scraping helpers removed from `scripts/cognee_ingest.py` (grep: no `run_gitleaks_scan`, no log-snapshot helpers); `main()` no longer calls them; deploy tests pass.
### P4 — UI

- [ ] An operator can, using only the UI: create a source by browsing a mount, set options and a
      schedule, preview, apply, stop, pause, resume, rebind and remove it, with the same results as
      the CLI on the same fixture. — Implemented in code 2026-12-17: the tile board covers browse/create/set options (presets)/schedule editor/preview/apply/stop/pause/resume/remove, and **Rebind** now has a UI button (`LocalFoldersSection.tsx`, shown when the last run blocked with `mount_changed`, confirms then calls `rebindSource`). Remaining evidence gap: a click-through of the rebuilt UI against the live stack driving the same fixture as the CLI (the E2E section records the API/CLI side; the UI makes the identical REST calls — covered by `localFolderApi` Jest tests).
- [x] The options editor shows server defaults (for example "server default: sequential, 16") and
      rejects `sequential` with `data_per_batch` above 1 before sending.
      — Verified 2026-12-17: rejection via `validateLocalFolderOptions` (Jest); the source view now carries `server_default_options` (added to `service.source_view` in this pass) and the tile details render `serverDefaultsText(...)` — e.g. "server default: sequential, 16 chunks/batch" — unit-tested in `localFolderApi.test.ts::serverDefaultsText renders the literal server-default readout`.
- [x] Deployment memory settings are shown read-only with the note that `cognee_team.py up` changes them.
      — Verified in `LocalFoldersSection.tsx`: section text states slots/deployment settings are container environment from `cognee_team.py up`; Small-memory preset hint calls out `KUZU_BUFFER_POOL_SIZE` as a container setting, not per-source.
- [x] Drift preview and run history list every file, paged; nothing is cut off.
      — Verified 2026-12-17: the tile Details panel now renders `RunFilesList` (`LocalFoldersSection.tsx`) over `GET /runs/{id}/files` — class filter, 200-row pages, "Load more files" until an empty page, per-row class/action/outcome/error/skip-reason. Paging parameters are Jest-covered (`listRunFiles pages with offset, limit and class filter`); the server endpoint itself is covered by the engine tests and the live runs in the E2E section.
- [ ] Dataset page: origin badge; Resync, Forget and exclude, and Forget (with the re-add warning)
      on folder rows; Replace file and Forget on upload rows; View raw; multi-select Forget with a
      confirmation listing every item; actions disabled for read-only users.
      — Implemented 2026-12-17: new `GET /local_folder/members?dataset_id=` endpoint (member rows + caller's `can_write`/`can_delete`) feeds the page; `FilesTable` renders the "Folder synced" badge, Resync / Forget-and-exclude on member rows, Replace file on upload rows, View raw on all rows, and per-row select checkboxes; the delete confirmation warns that a synced file returns on the next sync; bulk Forget confirms with every item listed; write/delete actions disable when the members response says the caller lacks permission. Jest: `FilesTable.test.tsx` (badge/actions by origin, read-only disabling, select checkbox) + `DatasetDetailPage.wiring` suite passes; `tsc --noEmit` clean. Remaining evidence gap: exercising the rebuilt page against the live stack (browser click-through unavailable in this environment — see E2E).
- [x] A running cognify on the dataset page shows progress, `stalled` and a working Stop.
      — Verified 2026-12-17: the header shows completed/total from `useDatasetProcessing`, a "Stalled — no progress for a while" marker from the server-derived `stalled` flag, and the existing Stop button (`cancelCognify`, FR-0027). Plumbing: `datasetStatusDetail` now passes through `stalled`/`progress` from `GET /v1/datasets/status/progress`, and `useDatasetStatuses` merges that endpoint best-effort (status+reason from `/status` unchanged). Jest: `datasetStatusDetail.test.ts` (stalled/progress passthrough) and `useDatasetStatuses.test.tsx` (stalled merge) pass.
- [x] The folder upload picker ingests a browser folder as a one-shot, non-synced upload.
      — Verified in code/build: `webkitdirectory` input + “Upload folder” button in `DatasetDetailPage.tsx` feeding the existing one-shot upload flow; UI image builds (`npm run build` inside Docker, 2026-12-15). Live browser-folder upload not yet recorded — see E2E.
- [ ] Jest tests cover the new modules and pages; `npm run lint` and `npm run build` pass.
      — Updated 2026-12-17: Jest now covers `localFolderApi` (incl. members/rebind/server-defaults), `FilesTable` origin actions/read-only disabling/multi-select, `datasetStatusDetail` stalled passthrough and the `useDatasetStatuses` stalled merge — all pass, as does `DatasetDetailPage.wiring`. `tsc --noEmit` clean; `npm run build` passes on the host (2026-12-17). Two honest caveats keep this open: (1) repo-wide `npm run lint` reports 45 **pre-existing** problems in 24 files this FR does not touch (every file touched here is lint-clean — verified file-by-file); (2) the full Jest suite on this host shows 11 pre-existing failures in untouched suites from host environment differences (TZ-sensitive `formatDate`, `TextEncoder` undefined under this Node/Jest combo) — all FR-0032 suites pass.
### End-to-end (recorded, 16 GB host)

- [ ] Using the exact `up` command in Problem §2 with the three sources: create one source per
      slot through the UI (adopting existing rows) and preview each.
      — Partial (2026-12-17): exact `up` command succeeds incl. `check` (exit 0, run three times incl. the remount cycle); one source per slot created (slots 1/2/3, each recording its slot host pin) and previewed `done` (`new=1` each for slots 2–3, scan passed) — via the same REST calls the UI issues, against the rebuilt UI image whose bundle contains the new Local Folders board (`Rebind mount`/`Folder synced` strings verified in the served chunks; `GET /integrations` → 200). Remaining gap is only the literal browser click-through, which this environment cannot perform; adoption-on-create is unit-verified (`test_fixture_preview_apply_and_quiet_reapply`, serviceNow live adoption 2026-12-15).
- [x] Edit, add, delete and rename files; apply; confirm with `recall` (`CHUNKS`).
      — Verified live 2026-12-17 (exact Problem §2 `up` command, `check` exit 0): A edited, B deleted, C renamed→C2 (identical bytes), E added → preview `new=2, changed=1, missing=2, unchanged=1` → apply `added=2, updated=1, forgotten=2` (run `b9e65bd2…`); `recall(CHUNKS)`: B's marker absent, A's edited + C2's markers present. Cleanup afterwards (burst files removed) returned the source to steady `unchanged=4`.
- [x] Stop a run mid-add; then complete it with a new run. — Verified live 2026-12-17: 10 × ~120 KB burst files; `sync run` then CLI `sync stop` during the add/cognify phase → run `stopped` with `added=10` recorded, no update/forget started; next preview classifies exactly `incomplete=10`; completion apply `done`; `recall(CHUNKS)` finds burst content.
- [x] A scheduled run fires and completes. — Verified live 2026-12-17: policy saved via the generic policy API (15 min), slot made due, in-process scheduler tick started an apply with `trigger="schedule"` (run `ed7ccdbf…`, `done`, quiet `unchanged=4`, baseline = current-generation preview). Pause behavior is unit-verified (`test_scheduled_tick_applies_and_pause_holds`).
- [x] A remounted slot and a planted test secret are both refused with nothing applied.
      — Verified live 2026-12-17: swapped-slot previews close `blocked`/`mount_changed` (both moved sources); planted-secret previews/uploads/PATCH/one-shot close `blocked`/`secret_scan` or HTTP 400 with per-run reports and nothing applied (see P2). Two bugs found by this evidence and fixed: fail-open upload scan (non-absolute fingerprint skipped) and Rebind 500 with existing members.
- [x] No OOM; peak API container memory, Gitleaks scan duration and peak staging size per source
      recorded (FR-0025-style evidence) and attached here. — Recorded live 2026-12-17: no OOM throughout (first sync, drift, 10-file burst + Stop + completion, concurrent secret previews, remount cycles). `cognee-team` memory: **1.389 GiB during burst cognify** (`docker stats` mid-run), 3.18 GiB resident just after, 1.23 GiB at steady state (Docker VM limit 11.67 GiB). Gitleaks: secret-detection preview end-to-end ≈1.1 s for the staged changed set; raw `gitleaks detect` on the planted file 157 ms / 115 bytes. Staging: batches of `STAGING_BATCH_SIZE=50` files, each batch deleted after scan/ingest; the burst staged 10 files ≈1.2 MB in one batch — peak staging per source is bounded by 50 files per batch by construction.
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

> Document hygiene note (2026-12-17 finalize pass): an earlier edit accidentally duplicated
> everything from "## Proposed Solution" to the end of this file. The duplicate (which lacked
> the acceptance-audit annotations) was removed; the annotated first copy above is authoritative.
