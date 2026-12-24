# Divergence Register

This register lists every change this fork carries on top of upstream `topoteretes/cognee`, tags
each work order `proprietary` or `upstream-candidate`, and names the upstream files the fork edits.
Those edited files are where conflicts appear when merging upstream; the merge workflow is in
a local-only guide (`docs/guides-this-custom-fork/cognee-fork-upstream-sync.md`, kept on team
clones and not committed).

## Fork Base

| Item | Value |
| ---- | ----- |
| Upstream base | Merged through release `v1.6.11` (`c78a56ff4`) on 2026-12-02 (FR-0029). The original base was `b32d8afc5` (2026-10-01, "fix(ci): Publish cognee-mcp with a token (SDK-898) (#5310)"). The sync merge commit is recorded in the sync guide's log |
| Fork import commit | `12a91fb3c` "Import cognee (single linear commit)", 2026-10-08 |
| Shared history with upstream | Linked on 2026-12-02 (FR-0018 Part A, run as Phase 0 of FR-0029): `git merge-base origin/main upstream/main` prints `b32d8afc5`. Link commit `6330fef85` (`-s ours`, no file changes); PR #17 merge commit `179f5bde6`; `origin/main` before the link was `94f44b5b5` |
| Size of the fork's changes | 191 files against `v1.6.11` at `1a60beca1` (+28,317 / -431): 122 added, 68 modified, 1 deleted (`git diff --shortstat v1.6.11 origin/main`). Measured 2026-12-02. The base moved from `b32d8afc5` (210 files, 2026-12-02 before the sync; 146 files on 2026-11-14), so later measurements use the newest merged tag |
| First upstream sync | Done 2026-12-02 (FR-0029, PRs #19 and #20, both merge commits): 38 conflicted files resolved, the "Upstream backports" section emptied, the FR-0026 LanceDB maintenance retired. `v1.6.11` is an ancestor of `main`. Upstream's `main` is 15 commits past the tag (MCP and Hermes plugin release chores); they are picked up by the next release tag |
| Remotes | `origin` = `git@github-work:US-CHI-EVDN-MSP/sandbox-cognee.git`; `origin-fork` = `git@github-personal:gh-jcastano/cognee.git`; `upstream` = `https://github.com/topoteretes/cognee.git` (push disabled) |

### Upstream backports

None. The `v1.6.11` sync (2026-12-02) took over both earlier backports (`2b0eac807`, ladybug 0.22.3 and
`max_db_size`; `2ab510cf3`, one embedding-engine resolve per chunking call). Record a backport
here again only while it is waiting for the next sync, and take upstream's side when it arrives.

### Fork changes retired by the `v1.6.11` sync

Upstream shipped its own version, so the fork's was dropped (the files now match upstream):

| Fork change | Replaced by |
| ----------- | ----------- |
| FR-0026 LanceDB maintenance: compact every K writes, `LANCEDB_OPTIMIZE_EVERY_N_WRITES` and `LANCEDB_OPTIMIZE_CLEANUP_OLDER_THAN_SECONDS`, the `optimize(cleanup_older_than)` wire format, and `test_lancedb_table_maintenance.py` / `test_lancedb_subprocess_optimize.py` | Upstream's compaction (`cognee_db_workers/lancedb_compaction.py`: dirty-table tracking, fragment compaction, version pruning). No env settings. Verify the effect with the `fr0026-clean-sample` benchmark (FR-0029 Phase 5) |
| FR-0006 gated server-side default-user login in four UI routes, and `defaultUserPassword.ts` | Upstream removed the server-side login: the routes only forward the browser's credentials. `defaultUserLogin.test.ts` now asserts that no login is attempted |
| `python-magic-bin` dependency | Removed upstream (`7f39ed8ff`); nothing in the fork used it |
| Cognify contradiction-detection settings | Removed upstream; `improve()` reviews conflicts, and `CONTRADICTION_DETECTION` only logs a warning |
| Telemetry `TELEMETRY_SANITIZED_PROPERTIES` / `fp:` fingerprints | Not adopted: the fork keeps FR-0001 HMAC pseudonyms, so tests expect `hmac:`. Upstream's other telemetry helpers (`telemetry_guard`, `telemetry_on_error`, origin, model label) are kept |

### Fork changes retired by the `v1.6.13` sync

Upstream shipped its own version, so the fork's was dropped (the files now match upstream):

| Fork change | Replaced by |
| ----------- | ----------- |
| FR-0025 `cognify(data_ids=[...])` selection (and `_selected_data_rows`) | Upstream's `cognify(data=[Data \| UUID, ...])` (one dataset, re-read under the dataset lock). Fork callers in `update.py` and the local-folder service now pass `data=` |
| FR-0008 `src/app/api/local-signout/route.ts` (cookie forwarding, relative redirect) and its route test | Upstream's `(auth)/local-signout` page: the browser calls the backend logout directly with credentials, only the backend deletes its own cookies, and the page reports failure instead of redirecting as if signed out |
| FR-0002 module-level skips in `test_neptune_analytics_graph.py` / `test_neptune_analytics_hybrid.py` | Upstream removed the Neptune adapters from core (`cffae13de`) and deleted both scenario tests; the files are gone, not just guarded |
| FR-0026 `vector_edges` timing step and the shared indexing budget in `add_data_points` | Upstream dropped edge-text vector indexing (search no longer reads it; `remove_edge_text_vectors` migration). The remaining fork timed steps were reapplied at the new anchors |

Regenerate the file lists below with:

```bash
git diff --name-status upstream/main...origin/main   # fork changes since the merge base
git diff --shortstat b32d8afc5 origin/main           # file count (before the first sync)
```

The three-dot form diffs from the merge base. Until the first sync the merge base is `b32d8afc5`;
after a sync it is the synced release tag, so the lists then show only what the fork still carries
on top of upstream.

## Work Orders

| ID | Title | Status | Tag |
| -- | ----- | ------ | --- |
| FR-0001 | Keyed telemetry pseudonymization | implemented | proprietary |
| FR-0002 | Make bare pytest collect cleanly | implemented | proprietary |
| FR-0003 | `.cogneeignore` directory ingestion filter | implemented | proprietary |
| FR-0033 | Required `.cogneeignore` reconciliation for every folder ingestion (gate, standard template, deny=block) | in progress | proprietary |
| FR-0004 | Team-local service, Compose launcher and runbook | implemented | proprietary |
| FR-0005 | cognee-mcp dataset IDs for read-only keys | implemented | upstream-candidate |
| FR-0006 | Host allow-list and UI default-login removal | implemented | upstream-candidate |
| FR-0007 | Server-side ingest path and ignore enforcement | implemented | gaps 1,3 upstream-candidate; gap 2 proprietary |
| FR-0008 | UI session address and logout handling | in progress (implementation and automated tests complete; 15-minute session check passed; logout-to-401 sequence pending) | upstream-candidate (route fix), proprietary (compose pins and keyring) |
| FR-0009 | Restrict dataset creation for read-only users | draft | upstream-candidate |
| FR-0010 | Local extraction Apple GPU (MPS) option | draft | unresolved |
| FR-0011 | Git repository markdown ingestion and ignore rules | draft | unresolved |
| FR-0012 | Startup recovery must not mask a newer completed run | implemented | upstream-candidate |
| FR-0013 | Duplicate PDF and markdown copies investigation | draft | unresolved |
| FR-0014 | Uncategorized source bucket in UI mind map | draft | unresolved |
| FR-0015 | MCP launcher Windows process handling | draft (Windows child-process code and unit tests landed; Windows QA and no-orphan check pending) | proprietary |
| FR-0016 | cognee-mcp API mode without importing the SDK | implemented (`test_api_mode_import_light.py` passes) | unresolved |
| FR-0017 | Fork-specific agent guidance | draft (partial: `.github/copilot-instructions.md` exists; `docs/fork-agent-guide.md` and its test are missing) | proprietary |
| FR-0018 | Unify fork git history and two-remote sync workflow | Part A in progress: history link merged 2026-12-02 (PR #17), merge-commit-only and `main` protection set; documentation items open. Part B (two-remote mirror) parked. Local file only, not tracked in git | proprietary |
| FR-0019 | Strict-ingest upload and orphan-dataset completeness | implemented (automated tests pass; manual Docker verification passed 2026-11-14) | unresolved |
| FR-0020 | Team deployment image fail-fast and persistence | draft (code and unit tests landed; Docker `compose config` check pending) | proprietary |
| FR-0021 | Cognee fork status-masking fix | superseded by FR-0012 | n/a |
| FR-0022 | Reconcile fork installation docs and deployment contracts | draft (in progress) | proprietary |
| FR-0023 | Team helper `mint-key` subcommand | draft (follow-up from FR-0022; not started) | proprietary |
| FR-0025 | Sequential cognify mode, GLiNER schema-probe memory cap, progress heartbeat and stalled hint | implemented (completed 2026-12-03; 50/50 documents and 1,259/1,259 chunks passed bounded 16 GB verification with no OOM; full-corpus throughput moved to FR-0026) | sketch cap and `processing_mode` upstream-candidate; compose pass-through and team helper flags proprietary |
| FR-0026 | Cognify storage throughput experiments (LanceDB table maintenance) | in progress (benchmark, adapter change, per-step timing and stack runs A to E done; default window set to 300 s) | upstream-candidate (adapter maintenance), proprietary (compose pass-through) |
| FR-0027 | Cognify run lifecycle: background recovery with a readiness signal, cancel of a background cognify run (API, SDK, CLI) | implemented (413 unit and 4 journey/snapshot tests pass; live Docker cancel/resume passed; operator accepted combined controlled 180-second and real deployment evidence) | upstream-candidate |
| FR-0028 | Cognify extraction offload to a network LLM host | draft (to be re-scoped after the first sync against upstream's remote GLiNER worker, SDK-980) | unresolved |
| FR-0029 | Merge upstream releases into the fork, starting with the first sync | draft (Phase 0, the history link, done 2026-12-02; first sync not started) | proprietary |
| FR-0031 | Stable graph storage for long-running cognify | in progress (row-per-ref Ladybug provenance, capacity preflight and 4 GiB stopgap) | upstream-candidate |
| FR-0032 | Folder sources: drift detection, sync and scheduling from the UI, API and CLI (phases P1 engine/API, P2 team security, P3 CLI, P4 UI) | implemented in code (unit/integration suites pass; recorded 16 GB host E2E still pending — see the FR) | split: engine, API and UI upstream-candidate; team Gitleaks, mount pin and CLI proprietary |

Work orders live in `work-orders/feature-request/`.

## Edited Upstream Files (Conflict Hotspots)

These files exist upstream and the fork changes them. A merge from upstream can conflict here.
Resolve by taking upstream's version and reapplying the change described in the FR.

| File | FR | Fork change |
| ---- | -- | ----------- |
| `CLAUDE.md` | FR-0022, FR-0025 | Upstream reduced it to `@AGENTS.md`. The fork keeps a fork notice above the import and a "Fork additions" section with the processing-mode paragraph below it, so this is a fork-owned file with a small conflict surface |
| `docs/memory-internals.md` | FR-0025 | One sentence: the GLiNER schema-probe sketch cap is 3,000 characters / 384 words (upstream's reference text still says 12,000 / 3,000) |
| `.env.template` | FR-0001, FR-0006, FR-0025, FR-0026 | `TELEMETRY_PSEUDONYM_KEY`, deprecated salt note, `ALLOWED_HOSTS`; `COGNIFY_PROCESSING_MODE`, `COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH`, `PIPELINE_*` timing; `COGNEE_STEP_TIMING`. The `LANCEDB_OPTIMIZE_*` entries were retired by the `v1.6.11` sync |
| `.gitignore` | chore | OS metadata files, local scratch dirs (`.tmp/`, `.local-cache/`, `.venv-runtime`) |
| `pyproject.toml` | chore | sdist excludes for local scratch dirs |
| `cognee/shared/utils.py` | FR-0001 | HMAC-SHA256 pseudonyms, `TELEMETRY_CLEARTEXT_KEYS` allow-list, fail-closed send, applied in upstream's order (after the cloud-origin branch). Kept: upstream's telemetry helpers. Differences from upstream: empty strings are pseudonymized, and `TELEMETRY_ORIGIN=cloud` bypasses the pseudonymizer (the fork never sets it). Upstream's new `exception_chain` / `exception_cause` keys are pseudonymized until added to the allow-list |
| `cognee/__init__.py`, `cognee/api/v1/cognify/__init__.py` | FR-0001, FR-0027 | Exports `telemetry_pseudonym`; `cancel_cognify` |
| `cognee/cli/_cognee.py` | FR-0001, FR-0027 | Registers the `telemetry` and `cancel` commands |
| `cognee/cli/config.py` | FR-0001, FR-0025 | `telemetry` command description; `PROCESSING_MODE_CHOICES`, `positive_int` |
| `cognee/api/v1/improve/improve.py` | FR-0001 | Comment only |
| `cognee/api/v1/remember/remember.py` | FR-0001, FR-0003 | `exclude` option; comment |
| `cognee/api/v1/add/add.py` | FR-0003 | `exclude`, `use_default_ignores` and `documents_only` options; the ingest ignore scope also wraps upstream's early codegraph repository resolution |
| `cognee/cli/api_dispatch.py` | FR-0003, FR-0025, FR-0027 | Refuses `--exclude` in `--api-url` mode; forwards `--processing-mode`, `--data-per-batch`; `cancel` dispatcher |
| `cognee/cli/commands/add_command.py` | FR-0003 | `--exclude`, `--no-default-ignores` |
| `cognee/cli/commands/remember_command.py` | FR-0003, FR-0025 | `--exclude`, `--no-default-ignores`; `--processing-mode`, `--data-per-batch` |
| `cognee/cli/commands/cognify_command.py`, `cognee/cli/api_client.py` | FR-0025, FR-0027 | `--processing-mode`, `--data-per-batch`; remote request fields; `cancel_cognify` request |
| `cognee/api/v1/cognify/cognify.py`, `cognee/api/v1/cognify/routers/get_cognify_router.py` | FR-0025 | `processing_mode`; `data_per_batch` resolves from None (default 20); DTO validation (HTTP 400 via the global handler); `plan_gliner_batch_size` threaded into `build_standard_cognify_tasks` (a different name from `gliner_batch_size`, which stays a refused public argument). Its `data_ids` selection was retired at the `v1.6.13` sync in favour of upstream's `data`. The task-resolver path used by other processes keeps the extractor default |
| `cognee/api/v1/cognify/routers/get_cognify_router.py` | FR-0027 | `POST /{dataset_id}/cancel` (202; 403/404/409 through the global `CogneeApiError` handler) |
| `cognee/modules/pipelines/layers/pipeline_execution_mode.py` | FR-0027 | The background executor drives each dataset's run in its own task, registered in `run_cancellation`; a cancelled dataset ends alone and the next datasets run; shutdown still cancels the driven run |
| `cognee/modules/pipelines/operations/run_tasks.py` | FR-0027 | A `CancelledError`/`GeneratorExit` with a requested cancel is recorded as `CancelledPipelineRunError` (a `close_run_with_cause` cause keeps precedence); rollback is upstream's path |
| `cognee/modules/pipelines/exceptions/exceptions.py`, `__init__.py` | FR-0027 | `CancelledPipelineRunError` |
| `cognee/modules/cognify/recovery.py` | FR-0027 | `pipeline_recovery_service` runs the first recovery pass in a background task (upstream awaits it in the lifespan, before `/health` answers) and sets the readiness state |
| `cognee/api/v1/health/routers/get_health_router.py` | FR-0027 | `readiness` (and `readiness_error`) on `/health` and `/health/detailed`; `GET /health/ready` (503 until ready) |
| `cognee/api/v1/remember/routers/get_remember_router.py` | FR-0025 | `processing_mode`, `data_per_batch` form fields; `chunks_per_batch` default 36 resolved in parallel mode only |
| `cognee/api/v1/serve/cloud_client.py` | FR-0025, FR-0027 | Forwards explicit `processing_mode`, `data_per_batch`; `cancel_cognify`; `get_status` forwards `include_error_detail` |
| `cognee/modules/cognify/config.py` | FR-0025, FR-0026 | `COGNIFY_PROCESSING_MODE` setting; `COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH` (default 16) |
| `cognee/modules/pipelines/operations/run_tasks.py`, `run_tasks_data_item.py`, `log_pipeline_run_progress.py`, `get_pipeline_status.py` | FR-0025 | Time-based progress writes, `active_items`/`last_progress_at`, read-time `stalled`. In `run_tasks.py` the item counter lives in an `item_scope` hook on upstream's `DataItemRunner` (one optional field); items run in other processes are not counted |
| `cognee/api/v1/datasets/routers/get_datasets_router.py` | FR-0025 | Optional `stalled` in `/status/progress` (unset fields excluded) |
| `cognee/tasks/graph/gliner_demo/schema.py` | FR-0025 | Schema-probe sketch capped at 384 words / 3,000 characters (was 3,000 words / 12,000 characters) |
| `cognee/infrastructure/databases/vector/lancedb/LanceDBAdapter.py` | FR-0026 | Step timing only: `lance_embed`, `lance_lock_wait`, `lance_lookup`, `lance_merge` in `create_data_points`. The maintenance counter was retired by the `v1.6.11` sync |
| `cognee/infrastructure/databases/graph/ladybug/adapter.py`, `cognee/modules/migrations/versions/ladybug_graph_source_ref_tables.py`, `cognee/modules/migrations/registry.py` | FR-0031 | Row-per-ref Ladybug provenance tables, migration, no-op node/edge updates and typed capacity preflight. The registry entry was chained after upstream's `drop_name_keyed_dlt_staging` head at the `v1.6.13` sync |
| `cognee/alembic/versions/b7c9d2e4f013_add_local_folder_tables.py`, `cognee/alembic/versions/dbb27515e42e_merge_local_folder_and_refresh_token.py` | FR-0032 | Local-folder source membership/sync tables. Its original parent (`3cb1c5e71f26`) is unchanged; at the `v1.6.13` sync a merge revision (`dbb27515e42e`, `down_revision = (b7c9d2e4f013, dc20c253a525)`) joins it with upstream's refresh-token revision so the chain keeps one head — deployed databases stamped at `b7c9d2e4f013` upgrade through `dc20c253a525` instead of silently skipping it |
| `cognee/modules/pipelines/exceptions/exceptions.py`, `cognee/api/v1/cognify/cognify.py` | FR-0031 | Typed Ladybug graph-store capacity error and pre-run pool check |
| `distributed/deploy/team/cognee_team.py`, `docs/guides-this-custom-fork/cognee-team-local-deployment.md`, `docs/adr/0003-ladybug-row-per-ref-provenance.md` | FR-0031 | 4 GiB stopgap, graph-size/deployment check guidance and storage-layout ADR |
| `cognee/shared/step_timing.py`, `cognee/tasks/storage/add_data_points.py` | FR-0026 | Opt-in `COGNEE_STEP_TIMING`: one `add_data_points timing` log line per call with per-stage milliseconds; no-op when off. Upstream now overlaps node-vector and edge writes, so `vector_nodes` and `graph_edges` overlap and their sum can exceed the wall time. The `triplets` step is gone (upstream removed triplet embedding from this task). The `vector_edges` step and indexing budget retired at the `v1.6.13` sync with upstream's edge-text vectors; `lance_embed` timing now wraps upstream's vector shortening |
| `cognee/tasks/ingestion/resolve_data_directories.py` | FR-0003, FR-0026 | `.cogneeignore` filtering in directory walks; ignored directories are pruned, not entered; `documents_only` follows the ingest scope and intercepts detected repositories at the loop top (upstream moved detection there at the `v1.6.13` sync) |
| `cognee/tasks/ingestion/refuse_changed_existing_documents.py` | FR-0003 | Passes ignore options through |
| `cognee/api/client.py` | FR-0006 | Host-header middleware |
| `cognee-frontend/src/middleware.ts` | FR-0006 | Host allow-list check |
| `cognee-frontend/src/app/api/{visualize,schema/inventory,schema/provenance,schema-provenance}/route.ts` | FR-0006 | None now: identical to upstream, which removed the server-side default login. Listed so a future upstream change here is checked against FR-0006 |
| `cognee-frontend/src/app/(auth)/local-login/partials/LocalSignInForm.tsx` | FR-0006 | No prefilled password (upstream still prefills `default_password`) |
| `cognee/infrastructure/files/utils/local_path_safety.py` | FR-0007 | Strict ingest flag, path-shaped classifier, caller-ingest root policy. Managed roots come from upstream's `_storage_root_directories()` through `_canonical_paths()`, so a storage root upstream adds is covered by strict mode too. Upstream's `get_cognee_internal_roots()` (no source inside cognee's own state) is kept |
| `cognee/tasks/ingestion/save_data_item_to_storage.py` | FR-0007 | Refuse disallowed/path-shaped caller ingest in strict mode (no text fallback), 400; `file://` miss is 400 in strict mode (415 otherwise). Runs on top of upstream's `ACCEPT_LOCAL_FILE_PATH` gate. `enforce_upload_filename_policy` is imported inside the upload branch to avoid an import cycle |
| `cognee/tasks/ingestion/resolve_data_directories.py` | FR-0007 | Strict named-file built-in+global deny and refuse path-shaped unresolved/outside entries |
| `cognee/tasks/ingestion/ignore.py` | FR-0007 | Single-path deny helper for direct named files |
| `cognee/tasks/ingestion/refuse_changed_existing_documents.py`, `cognee/api/v1/add/add.py` | FR-0026 | The pre-ingest update check reads only prose files for a documents-only ingest and skips a file that vanished; `add()` passes `documents_only` into the ingest scope |
| `scripts/cognee_ingest.py` | FR-0004, FR-0026 | Gitleaks preflight scans everything except the directories cognee never ingests (config built from the built-in, global and local rules); sequential allows `--chunks-per-batch` |
| `scripts/benchmarks/fr0026_run_monitor.py`, `scripts/benchmarks/fr0026_discovery_preview.py` | FR-0026 | Run monitor (DONE / BROKEN / WARN) and a read-only discovery preview |
| `distributed/deploy/team/docker-compose.yml` | FR-0007, FR-0020, FR-0025, FR-0026, FR-0029, FR-0036 | Pin `COGNEE_STRICT_INGEST_PATHS=true`; pin `ACCEPT_LOCAL_FILE_PATH=true` (upstream 1.6.7 refuses server paths from network callers otherwise, and `scripts/cognee_ingest.py` posts `/sources/...`); required `COGNEE_IMAGE` (no fallback digest); `COGNIFY_PROCESSING_MODE` pass-through, default parallel; `KUZU_BUFFER_POOL_SIZE` pass-through, default upstream's `1 << 35`; UI image default tag `fork` (was upstream `latest`); databases on named volumes, no fixed container name, no `env_file` (ADR-0005) |
| `distributed/deploy/team/cognee_team.py` | FR-0007, FR-0020, FR-0029, FR-0036 | Check pins for strict ingest and `ACCEPT_LOCAL_FILE_PATH=true`; `up --image`, image precedence, persistence in `~/.cognee/<name>/compose.env`, teardown placeholder; web UI on by default (`--no-ui` opts out), fork UI image built from `cognee-frontend` when missing, never pulled (human decision, 2026-11-30); `--env-name` names everything a stack owns, `reset`, storage and graph-size checks, worktree and old-database guards (ADR-0005) |
| `cognee/infrastructure/databases/graph/get_graph_engine.py`, `cognee/infrastructure/databases/unified/unified_store_engine.py`, `cognee/modules/graph/methods/delete_dataset_nodes_and_edges.py` | FR-0036 | Whole-dataset delete also succeeds when a graph read (not only the open) proves the Ladybug file is corrupt |
| `cognee/tasks/ingestion/strict_ingest_preflight.py` | FR-0019 | New: pre-dataset strict preflight (strings, uploads, code repos) and upload filename policy; skips `DataItem.literal_text` items (text, never a path). Strict mode refuses repositories cognee cloned itself, because clones sit under the managed repos root (also true before the sync) |
| `cognee/api/v1/add/add.py`, `cognee/api/v1/remember/remember.py` | FR-0019 | Call the strict preflight before dataset resolution |
| `docs/guides-this-custom-fork/cognee-team-local-deployment.md` | FR-0007, FR-0019 | Document server-enforced strict boundary, upload coverage, MCP boundary |
| `cognee-mcp/src/cognee_client.py` | FR-0005, FR-0016 | Sends `dataset_ids`; light imports; recall sends upstream's fresh-session id when the caller brings none |
| `cognee-mcp/src/server.py` | FR-0016 | Imports through `_deps` in API mode, including `remote_caller_scope` and `validate_retriever_specific_config` (no-ops in API mode) |
| `cognee-mcp/src/tool_registry.py` | FR-0016 | Imports through `_deps` |
| `cognee/tests/conftest.py` | FR-0006 | Adds `testserver` to `ALLOWED_HOSTS` for tests |
| `cognee/tests/README.md` | FR-0002 | Collection notes |
| `cognee/tests/tasks/summarization/summarize_code_test.py` | FR-0002 | Deleted (modify/delete conflict if upstream edits it) |
| `cognee/tests/test_telemetry.py` | FR-0001 | Pseudonym assertions |
| `cognee/tests/unit/shared/test_telemetry_dataset_names.py` | FR-0001 | Pseudonym assertions |
| `cognee/tests/unit/shared/test_telemetry_identity.py` | FR-0001 | Pseudonym assertions |
| `cognee/tests/unit/shared/test_telemetry_tracking.py` | FR-0001 | Pseudonym assertions |
| `cognee/tests/unit/api/v1/improve/test_improve_orchestration.py` | FR-0001 | Session-id pseudonym test |
| `cognee/tests/unit/api/v1/remember/test_remember_improve_result.py` | FR-0001 | Session-id pseudonym test |
| `cognee/tests/cli_tests/cli_unit_tests/test_cli_main.py` | FR-0001 | Expects the `telemetry` command |
| `examples/README.md` | FR-0001 | Lists `telemetry_pseudonym.py` |
| `cognee/tests/integration/tasks/test_cognify_rollback_recovery.py` | FR-0012 | Asserts a recovery ERRORED row (carrying the abandoned run's own `started_at`) does not mask a newer completed run; conflicts with upstream edits (FR-0029 dry run) |
| `cognee/modules/pipelines/methods/get_pipeline_run_by_dataset.py` | FR-0012 | Ranks a dataset's rows by run start (`started_at`, falling back to `created_at`), then `created_at`, so startup recovery cannot mask a newer run |
| `cognee/modules/pipelines/models/PipelineRun.py` | FR-0012 | Comment only: the index note now says run start |
| `cognee/api/v1/add/routers/get_add_router.py` | FR-0026 | `documents_only` form field for repository inputs (landed in the FR-0025 PR #15) |
| `cognee/tasks/code_graph/code_repo.py` | FR-0026 | Longer skipped-items log message (landed in PR #15) |
| `.dockerignore` | FR-0026 | Excludes `.venv-runtime` and `.local-cache` from the build context |
| `.env.example` | FR-0007 | Documents the local-ingest-path enforcement settings (`COGNEE_STRICT_INGEST_PATHS`, `COGNEE_ALLOWED_LOCAL_FILE_ROOTS`) |
| `cognee-frontend/Dockerfile` | FR-0008 | `COPY --chown=nextjs:nodejs` for the `public` directory |
| `cognee/tests/journeys/README.md` | FR-0025 | One row for `test_sequential_processing.py`; conflicts with upstream edits (FR-0029 dry run) |
| `cognee/tests/unit/infrastructure/files/test_local_path_safety.py`, `cognee/tests/unit/tasks/ingestion/test_save_data_item_to_storage.py` | FR-0007 | Strict-ingest cases (two `test_save_data_item_to_storage` tests already fail on `main`; see FR-0029) |
| `cognee/tests/unit/tasks/graph/test_gliner_demo_tasks.py` | FR-0025 | Sketch-cap cases: the cap tracks the extraction window, and the schema-probe text stays within it for long-context and small-window models |
| `cognee/tests/unit/shared/test_step_timing.py`, `cognee/tests/unit/modules/pipelines/test_pipeline_progress_heartbeat.py`, `cognee/tests/unit/shared/test_telemetry_cloud_contract.py`, `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py`, `cognee-mcp/tests/test_recall_references.py`, `cognee-frontend/src/app/api/__tests__/localBackendRoutes.test.ts` | FR-0001, FR-0006, FR-0007, FR-0008, FR-0025, FR-0026 | Expectations adjusted to the fork's behavior after the `v1.6.11` sync (signature lists, `hmac:` pseudonyms, `user=` keyword, dataset stand-in `name`, POST-only recall check; the sign-out route test retired with the route at the `v1.6.13` sync) |
| `cognee/tests/unit/api/test_dataset_processing_status_router.py`, `cognee/tests/unit/api/test_memory_status_router.py`, `cognee/tests/unit/api/test_status_progress_router.py`, `cognee/tests/unit/modules/integrations/test_get_integrations_router.py`, `cognee/tests/unit/modules/integrations/test_integrations_status.py`, `cognee/tests/unit/exceptions/test_cognee_error_contract.py`, `cognee/tests/unit/modules/pipelines/test_run_cancellation.py`, `cognee/tests/unit/deploy/test_mcp_launcher.py`, `test_cognee_team_checks.py`, `test_cognee_ingest.py`, `cognee/tests/unit/modules/integrations/local_folder/test_service_engine.py`, `cognee/tests/unit/api/v1/test_cognify_sequential_processing.py`, `cognee-mcp/tests/test_recall_only_context.py`, `cognee-mcp/tests/test_recall_retriever_config.py` | FR-0005, FR-0016, FR-0025, FR-0027, chore | Expectations and stubs adjusted at the `v1.6.13` sync: production `CogneeApiError` handler in bare-app auth tests, error-class sample arguments, the removed `get_graph_engine` stub, shared keyring-stub attributes, the `data=` kwarg, reserve-run stubs in the sequential-processing fixture, POST-filtered recall payloads |

## Fork-Only Files (No Conflict Risk)

These paths do not exist upstream.

| Path | FR | Purpose |
| ---- | -- | ------- |
| `distributed/deploy/team/` (`docker-compose.yml`, `cognee_team.py`, `global.cogneeignore`, `.gitignore`) | FR-0004, FR-0008, FR-0026 | Team-local stack and lifecycle wrapper; session lifetime pin; global ignore list also skips virtual-environment, package-cache, tool-cache, worktree and Terraform-state paths (the built-ins miss `.local-cache/`, `*-worktrees/` and others) and stable auth secrets |
| `scripts/cognee_ingest.py` | FR-0004 | Guarded ingestion with gitleaks preflight |
| `scripts/cognee-mcp-launch/` | FR-0004, FR-0015 | Keyring-backed stdio MCP launcher; Windows child-process hand-over (unverified on Windows) |
| `FORK-SETUP.md` | FR-0022 | Fork-only setup entry point and status matrix |
| `cognee/tasks/graph/gliner_demo/memory_check.py`, `cognee/modules/cognify/processing_mode.py`, `cognee/modules/pipelines/operations/progress_settings.py` | FR-0025 | New modules: guarded schema-probe memory check shipped in the image, the shared processing-mode resolver, and progress timing settings |
| `docs/guides-this-custom-fork/README.md` | FR-0022 | Fork docs index; labels upstream install docs as upstream-only |
| `scripts/macos_psycopg2_env.sh`, `scripts/pypdf-search.py` | none | Local helper scripts |
| `cognee/api/trusted_hosts.py` | FR-0006 | Host-header allow-list |
| `cognee-frontend/src/modules/config/hostAllowlist.ts` and tests | FR-0006 | UI host allow-list |
| `cognee-frontend/src/app/api/__tests__/defaultUserLogin.test.ts` | FR-0006 | UI tests: no server-side login in any route; Host-header check |
| `cognee/tasks/ingestion/ignore.py` | FR-0003, FR-0026, FR-0033 | `CogneeIgnore` matcher (nested files, FR-0033); `should_prune`, directory-skip summary, `documents_only` in `ingest_ignore_scope`; expanded cross-platform `BUILT_IN_PATTERNS`, `DEFAULT_COGNEEIGNORE_TEXT` template, reconcile probe/install/validate, scoped reconcile choice |
| `cognee/modules/ingestion/exceptions/exceptions.py` | FR-0033 | `CogneeIgnoreRequiredError`: structured 400 block (`code`, `root`, `remediation`) for deny/unwritable/invalid gate refusals |
| `cognee/tasks/ingestion/resolve_data_directories.py` (gate) | FR-0033 | Reconcile gate at every local/S3 folder branch before listing; named-file built-in deny always (global in strict); S3 create-on-approve |
| `cognee/tasks/ingestion/strict_ingest_preflight.py` | FR-0019, FR-0033 | Built-in upload/name denies and folder gate in every mode (pre-dataset); strict adds global deny + root policy |
| `cognee/cli/commands/ignore_command.py`, `cognee/cli/cogneeignore_cli.py` | FR-0033 | `cognee-cli ignore init|check`; shared TTY prompt/editor/flags for remember/add/presort |
| `cognee/tasks/presort/scan_folder.py`, `cognee/tasks/code_graph/code_repo.py` | FR-0033 | Presort reuses `CogneeIgnore`; repo partition honors root `.cogneeignore` read-only and skips `log` documents |
| `cognee/modules/integrations/local_folder/` (options/service/mounts) | FR-0032, FR-0033 | Recorded reconcile decision in source options; create-time gate, deleted-file blocked runs, restore endpoint, browse candidate-root rules, apply-time re-verification |
| `cognee/modules/integrations/ingestion.py` | FR-0033 | Per-provider `ignore_policy` registry (`remote-paths`/`attachments-only`/`records-only`) + `attachment_denied` helper |
| `distributed/deploy/team/global.cogneeignore`, `.cogneeignore` | FR-0033 | Tier B broader deny / Tier C repo-state pattern additions |
| `cognee/cli/commands/telemetry_command.py` | FR-0001 | `cognee-cli telemetry pseudonym` |
| `cognee/modules/pipelines/run_cancellation.py`, `cognee/modules/cognify/cancel.py`, `cognee/api/v1/cognify/cancel.py`, `cognee/cli/commands/cancel_command.py` | FR-0027 | Cancel a background cognify run: the process-local registry of driving tasks, the 409 checks, the SDK `cancel_cognify` and `cognee-cli cancel` (`--api-url` only) |
| `cognee/api/health/` (`readiness_state.py`) | FR-0027 | Startup-recovery readiness state read by the health router |
| `cognee/tests/unit/modules/pipelines/test_run_cancellation.py`, `cognee/tests/unit/api/test_cognify_cancel.py` | FR-0027 | Tests |
| `cognee-mcp/src/_deps.py`, `cognee-mcp/src/_mode.py` | FR-0016 | Light imports in API mode |
| `cognee-mcp/tests/test_cognee_client_dataset_ids.py` | FR-0005 | Tests |
| `cognee-mcp/tests/test_api_mode_import_light.py` | FR-0016 | Tests |
| `cognee/tests/unit/deploy/` | FR-0004, FR-0008, FR-0015, FR-0020 | Team stack, check, ingest and launcher tests |
| `cognee/tests/unit/infrastructure/databases/vector/test_lancedb_step_timing.py` | FR-0026 | The `create_data_points` step-timing test (kept from the retired maintenance test file) |
| `cognee/tests/unit/api/test_trusted_hosts.py` | FR-0006 | Tests |
| `cognee/tests/unit/tasks/ingestion/test_cogneeignore.py`, `test_resolve_data_directories_os_metadata.py` | FR-0003, FR-0033, chore | Tests (FR-0033 gate/template/nested cases added) |
| `cognee/tests/unit/modules/integrations/test_ignore_policy_registry.py` | FR-0033 | Tests: provider policy completeness + attachment deny |
| `cognee/tests/cli_tests/cli_unit_tests/test_cli_ignore_flags.py` | FR-0003 | Tests |
| `cognee/tests/cli_tests/cli_unit_tests/test_telemetry_command.py`, `cognee/tests/unit/shared/test_telemetry_pseudonymization.py` | FR-0001 | Tests |
| `__init__.py` files under `cognee/tests/unit/` and `cognee/tests/integration/` | FR-0002 | Package markers that prevent basename collisions |
| `examples/guides/telemetry_pseudonym.py` | FR-0001 | Example |
| `docs/divergence-register.md` | none | This register |
| `docs/guides-this-custom-fork/cognee-team-local-deployment.md` | FR-0004, FR-0008, FR-0025, FR-0027 | Team runbook |
| `docs/guides-this-custom-fork/cognee-anthropic-enterprise-api-setup.md` | none | Anthropic key setup |
| `docs/guides-this-custom-fork/local-macos-securityreview-setup.md` | none | Optional macOS developer setup (not the team setup) |
| `docs/guides-this-custom-fork/integrations/` | FR-0004 | MCP client setup guides |
| `docs/adr/` | none | Fork ADRs |
| `docs/code-review/cognee-fork-security-review.md` | none | Security review of the import |
| `work-orders/` | all | Work orders, bug report, MCP test report |
| `.cbmignore` | none | Codebase-memory index exclusions |

## Upstream Candidate Notes

- FR-0005: send dataset IDs from `cognee-mcp` so read-only keys resolve shared datasets.
- FR-0006: `ALLOWED_HOSTS` Host-header allow-list (API and UI) and no built-in default-user
  password in the UI. The default list is loopback plus `cognee`, so a deployment reached by
  another host name must set `ALLOWED_HOSTS` or `*`.
- FR-0009: refuse dataset creation for read-only users.
- FR-0027: startup recovery off the lifespan's critical path with a readiness signal, and
  `POST /api/v1/cognify/{dataset_id}/cancel` that cancels the task driving a background run
  instead of taking its dataset lock.
- FR-0008: forward the API's logout `Set-Cookie` to the browser and return a relative
  `/local-login` redirect, so Logout ends the session and keeps the browser on the address it
  used. The 900-second lifetime and keyring-backed auth secrets are team-compose policy, not
  upstream candidates.
- From FR-0004: loopback-only defaults for local Compose publishes, `DEBUG` as an explicit
  toggle, `redisinsight` behind a profile, documented empty `CORS_ALLOWED_ORIGINS` fallback, and
  local auth-scheme defaults for `cognee-mcp` against loopback APIs.

Each candidate accepted upstream removes its rows from the hotspot table at the next sync.
