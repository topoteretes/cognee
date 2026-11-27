# Divergence Register

This register lists every change this fork carries on top of upstream `topoteretes/cognee`, tags
each work order `proprietary` or `upstream-candidate`, and names the upstream files the fork edits.
Those edited files are where conflicts appear when merging upstream; the merge workflow is in
[guides/cognee-fork-upstream-sync.md](guides/cognee-fork-upstream-sync.md).

## Fork Base

| Item | Value |
| ---- | ----- |
| Upstream base | `b32d8afc5` (2026-10-01, "fix(ci): Publish cognee-mcp with a token (SDK-898) (#5310)") |
| Fork import commit | `12a91fb3c` "Import cognee (single linear commit)", 2026-10-08 |
| Shared history with upstream | None until the one-time link in the sync guide is merged (FR-0018, still draft) |
| Remotes | `origin` = `git@github-work:US-CHI-EVDN-MSP/sandbox-cognee.git`; `origin-fork` = `git@github-personal:gh-jcastano/cognee.git`; `upstream` = `https://github.com/topoteretes/cognee.git` (push disabled) |

Regenerate the file lists below with:

```bash
git diff --name-status b32d8afc5 main   # before the one-time link
git diff --name-status upstream/main...main   # after it
```

## Work Orders

| ID | Title | Status | Tag |
| -- | ----- | ------ | --- |
| FR-0001 | Keyed telemetry pseudonymization | implemented | proprietary |
| FR-0002 | Make bare pytest collect cleanly | implemented | proprietary |
| FR-0003 | `.cogneeignore` directory ingestion filter | implemented | proprietary |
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
| FR-0018 | Unify fork git history and two-remote sync workflow | draft (history link not done; sync guide describes the planned workflow) | proprietary |
| FR-0019 | Strict-ingest upload and orphan-dataset completeness | implemented (automated tests pass; manual Docker verification passed 2026-11-14) | unresolved |
| FR-0020 | Team deployment image fail-fast and persistence | draft (code and unit tests landed; Docker `compose config` check pending) | proprietary |
| FR-0021 | Cognee fork status-masking fix | superseded by FR-0012 | n/a |
| FR-0022 | Reconcile fork installation docs and deployment contracts | draft (in progress) | proprietary |
| FR-0023 | Team helper `mint-key` subcommand | draft (follow-up from FR-0022; not started) | proprietary |
| FR-0025 | Sequential cognify mode, GLiNER schema-probe memory cap, progress heartbeat and stalled hint | implemented (completed 2026-11-25 with bounded evidence: crash fix proven over a 113-minute real run; the full 6455-row pass was not completed) | sketch cap and `processing_mode` upstream-candidate; compose pass-through and team helper flags proprietary |
| FR-0026 | Cognify storage throughput and LLM-offload experiments | draft (not started; follow-up from FR-0025's real run) | unresolved |
| FR-0027 | Cognify run lifecycle: background recovery, orphaned-run sweep, cancel | draft (not started; follow-up from FR-0025's real run) | unresolved |

Work orders live in `work-orders/feature-request/`.

## Edited Upstream Files (Conflict Hotspots)

These files exist upstream and the fork changes them. A merge from upstream can conflict here.
Resolve by taking upstream's version and reapplying the change described in the FR.

| File | FR | Fork change |
| ---- | -- | ----------- |
| `CLAUDE.md` | FR-0022 | One-line fork pointer to `FORK-SETUP.md` under the standard header (upstream edits this file often; FR-0017 plans one more line directly after it) |
| `.env.template` | FR-0001, FR-0006, FR-0025 | `TELEMETRY_PSEUDONYM_KEY`, deprecated salt note, `ALLOWED_HOSTS`; `COGNIFY_PROCESSING_MODE`, `PIPELINE_*` timing |
| `.gitignore` | chore | OS metadata files, local scratch dirs (`.tmp/`, `.local-cache/`, `.venv-runtime`) |
| `pyproject.toml` | chore | sdist excludes for local scratch dirs |
| `cognee/shared/utils.py` | FR-0001 | HMAC-SHA256 pseudonyms, `TELEMETRY_CLEARTEXT_KEYS` allow-list, fail-closed send |
| `cognee/__init__.py` | FR-0001 | Exports `telemetry_pseudonym` |
| `cognee/cli/_cognee.py` | FR-0001 | Registers the `telemetry` command |
| `cognee/cli/config.py` | FR-0001, FR-0025 | `telemetry` command description; `PROCESSING_MODE_CHOICES`, `positive_int` |
| `cognee/api/v1/improve/improve.py` | FR-0001 | Comment only |
| `cognee/api/v1/remember/remember.py` | FR-0001, FR-0003 | `exclude` option; comment |
| `cognee/api/v1/add/add.py` | FR-0003 | `exclude` and `use_default_ignores` options |
| `cognee/cli/api_dispatch.py` | FR-0003, FR-0025 | Refuses `--exclude` in `--api-url` mode; forwards `--processing-mode`, `--data-per-batch` |
| `cognee/cli/commands/add_command.py` | FR-0003 | `--exclude`, `--no-default-ignores` |
| `cognee/cli/commands/remember_command.py` | FR-0003, FR-0025 | `--exclude`, `--no-default-ignores`; `--processing-mode`, `--data-per-batch` |
| `cognee/cli/commands/cognify_command.py`, `cognee/cli/api_client.py` | FR-0025 | `--processing-mode`, `--data-per-batch`; remote request fields |
| `cognee/api/v1/cognify/cognify.py`, `cognee/api/v1/cognify/routers/get_cognify_router.py` | FR-0025 | `processing_mode`; `data_per_batch` resolves from None (default 20); DTO validation (HTTP 400 via the global handler) |
| `cognee/api/v1/remember/routers/get_remember_router.py` | FR-0025 | `processing_mode`, `data_per_batch` form fields; `chunks_per_batch` default 36 resolved in parallel mode only |
| `cognee/api/v1/serve/cloud_client.py` | FR-0025 | Forwards explicit `processing_mode`, `data_per_batch` |
| `cognee/modules/cognify/config.py` | FR-0025 | `COGNIFY_PROCESSING_MODE` setting |
| `cognee/modules/pipelines/operations/run_tasks.py`, `run_tasks_data_item.py`, `log_pipeline_run_progress.py`, `get_pipeline_status.py` | FR-0025 | Time-based progress writes, `active_items`/`last_progress_at`, read-time `stalled` |
| `cognee/api/v1/datasets/routers/get_datasets_router.py` | FR-0025 | Optional `stalled` in `/status/progress` (unset fields excluded) |
| `cognee/tasks/graph/gliner_demo/schema.py` | FR-0025 | Schema-probe sketch capped at 384 words / 3,000 characters (was 3,000 words / 12,000 characters) |
| `cognee/tasks/ingestion/resolve_data_directories.py` | FR-0003 | `.cogneeignore` filtering in directory walks |
| `cognee/tasks/ingestion/refuse_changed_existing_documents.py` | FR-0003 | Passes ignore options through |
| `cognee/api/client.py` | FR-0006 | Host-header middleware |
| `cognee-frontend/src/middleware.ts` | FR-0006 | Host allow-list check |
| `cognee-frontend/src/app/api/visualize/route.ts` | FR-0006 | No built-in default password |
| `cognee-frontend/src/app/api/schema/inventory/route.ts` | FR-0006 | No built-in default password |
| `cognee-frontend/src/app/api/schema/provenance/route.ts` | FR-0006 | No built-in default password |
| `cognee-frontend/src/app/api/schema-provenance/route.ts` | FR-0006 | No built-in default password |
| `cognee-frontend/src/app/(auth)/local-login/partials/LocalSignInForm.tsx` | FR-0006 | No prefilled password |
| `cognee-frontend/src/app/api/local-signout/route.ts` | FR-0008 | Forward API cookie deletion; relative `/local-login` redirect |
| `cognee/infrastructure/files/utils/local_path_safety.py` | FR-0007 | Strict ingest flag, path-shaped classifier, caller-ingest root policy (internal allowlist unchanged) |
| `cognee/tasks/ingestion/save_data_item_to_storage.py` | FR-0007 | Refuse disallowed/path-shaped caller ingest in strict mode (no text fallback), 400 |
| `cognee/tasks/ingestion/resolve_data_directories.py` | FR-0007 | Strict named-file built-in+global deny and refuse path-shaped unresolved/outside entries |
| `cognee/tasks/ingestion/ignore.py` | FR-0007 | Single-path deny helper for direct named files |
| `distributed/deploy/team/docker-compose.yml` | FR-0007, FR-0020, FR-0025 | Pin `COGNEE_STRICT_INGEST_PATHS=true`; required `COGNEE_IMAGE` (no fallback digest); `COGNIFY_PROCESSING_MODE` pass-through, default parallel |
| `distributed/deploy/team/cognee_team.py` | FR-0007, FR-0020 | Check pin for strict ingest; `up --image`, image precedence, `.env` persistence, teardown placeholder |
| `cognee/tasks/ingestion/strict_ingest_preflight.py` | FR-0019 | New: pre-dataset strict preflight (strings, uploads, code repos) and upload filename policy |
| `cognee/api/v1/add/add.py`, `cognee/api/v1/remember/remember.py` | FR-0019 | Call the strict preflight before dataset resolution |
| `docs/guides/cognee-team-local-deployment.md` | FR-0007, FR-0019 | Document server-enforced strict boundary, upload coverage, MCP boundary |
| `cognee-mcp/src/cognee_client.py` | FR-0005, FR-0016 | Sends `dataset_ids`; light imports |
| `cognee-mcp/src/server.py` | FR-0016 | Imports through `_deps` in API mode |
| `cognee-mcp/src/tool_registry.py` | FR-0016 | Imports through `_deps` |
| `cognee/tests/conftest.py` | FR-0006 | Adds `testserver` to `ALLOWED_HOSTS` for tests |
| `cognee/tests/README.md` | FR-0002 | Collection notes |
| `cognee/tests/test_neptune_analytics_graph.py` | FR-0002 | Module-level skip without `GRAPH_ID` |
| `cognee/tests/test_neptune_analytics_hybrid.py` | FR-0002 | Module-level skip without `GRAPH_ID` |
| `cognee/tests/tasks/summarization/summarize_code_test.py` | FR-0002 | Deleted (modify/delete conflict if upstream edits it) |
| `cognee/tests/test_telemetry.py` | FR-0001 | Pseudonym assertions |
| `cognee/tests/unit/shared/test_telemetry_dataset_names.py` | FR-0001 | Pseudonym assertions |
| `cognee/tests/unit/shared/test_telemetry_identity.py` | FR-0001 | Pseudonym assertions |
| `cognee/tests/unit/shared/test_telemetry_tracking.py` | FR-0001 | Pseudonym assertions |
| `cognee/tests/unit/api/v1/improve/test_improve_orchestration.py` | FR-0001 | Session-id pseudonym test |
| `cognee/tests/unit/api/v1/remember/test_remember_improve_result.py` | FR-0001 | Session-id pseudonym test |
| `cognee/tests/cli_tests/cli_unit_tests/test_cli_main.py` | FR-0001 | Expects the `telemetry` command |
| `examples/README.md` | FR-0001 | Lists `telemetry_pseudonym.py` |

## Fork-Only Files (No Conflict Risk)

These paths do not exist upstream.

| Path | FR | Purpose |
| ---- | -- | ------- |
| `distributed/deploy/team/` (`docker-compose.yml`, `cognee_team.py`, `global.cogneeignore`, `.gitignore`) | FR-0004, FR-0008 | Team-local stack and lifecycle wrapper; session lifetime pin and stable auth secrets |
| `scripts/cognee_ingest.py` | FR-0004 | Guarded ingestion with gitleaks preflight |
| `scripts/cognee-mcp-launch/` | FR-0004, FR-0015 | Keyring-backed stdio MCP launcher; Windows child-process hand-over (unverified on Windows) |
| `FORK-SETUP.md` | FR-0022 | Fork-only setup entry point and status matrix |
| `cognee/tasks/graph/gliner_demo/memory_check.py`, `cognee/modules/cognify/processing_mode.py`, `cognee/modules/pipelines/operations/progress_settings.py` | FR-0025 | New modules: guarded schema-probe memory check shipped in the image, the shared processing-mode resolver, and progress timing settings |
| `docs/guides/README.md` | FR-0022 | Fork docs index; labels upstream install docs as upstream-only |
| `scripts/macos_psycopg2_env.sh`, `scripts/pypdf-search.py` | none | Local helper scripts |
| `cognee/api/trusted_hosts.py` | FR-0006 | Host-header allow-list |
| `cognee-frontend/src/modules/config/hostAllowlist.ts`, `defaultUserPassword.ts` and tests | FR-0006 | UI host allow-list and password handling |
| `cognee-frontend/src/app/api/__tests__/defaultUserLogin.test.ts` | FR-0006 | UI login tests |
| `cognee-frontend/src/app/api/local-signout/__tests__/route.test.ts` | FR-0008 | Logout cookie and redirect tests |
| `cognee/tasks/ingestion/ignore.py` | FR-0003 | `CogneeIgnore` matcher |
| `cognee/cli/commands/telemetry_command.py` | FR-0001 | `cognee-cli telemetry pseudonym` |
| `cognee-mcp/src/_deps.py`, `cognee-mcp/src/_mode.py` | FR-0016 | Light imports in API mode |
| `cognee-mcp/tests/test_cognee_client_dataset_ids.py` | FR-0005 | Tests |
| `cognee-mcp/tests/test_api_mode_import_light.py` | FR-0016 | Tests |
| `cognee/tests/unit/deploy/` | FR-0004, FR-0008, FR-0015, FR-0020 | Team stack, check, ingest and launcher tests |
| `cognee/tests/unit/api/test_trusted_hosts.py` | FR-0006 | Tests |
| `cognee/tests/unit/tasks/ingestion/test_cogneeignore.py`, `test_resolve_data_directories_os_metadata.py` | FR-0003, chore | Tests |
| `cognee/tests/cli_tests/cli_unit_tests/test_cli_ignore_flags.py` | FR-0003 | Tests |
| `cognee/tests/cli_tests/cli_unit_tests/test_telemetry_command.py`, `cognee/tests/unit/shared/test_telemetry_pseudonymization.py` | FR-0001 | Tests |
| `__init__.py` files under `cognee/tests/unit/` and `cognee/tests/integration/` | FR-0002 | Package markers that prevent basename collisions |
| `examples/guides/telemetry_pseudonym.py` | FR-0001 | Example |
| `docs/divergence-register.md` | none | This register |
| `docs/guides/cognee-team-local-deployment.md` | FR-0004, FR-0008 | Team runbook |
| `docs/guides/cognee-fork-upstream-sync.md` | none | Upstream merge workflow |
| `docs/guides/cognee-anthropic-enterprise-api-setup.md` | none | Anthropic key setup |
| `docs/guides/local-macos-securityreview-setup.md` | none | Optional macOS developer setup (not the team setup) |
| `docs/guides/integrations/` | FR-0004 | MCP client setup guides |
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
- FR-0008: forward the API's logout `Set-Cookie` to the browser and return a relative
  `/local-login` redirect, so Logout ends the session and keeps the browser on the address it
  used. The 900-second lifetime and keyring-backed auth secrets are team-compose policy, not
  upstream candidates.
- From FR-0004: loopback-only defaults for local Compose publishes, `DEBUG` as an explicit
  toggle, `redisinsight` behind a profile, documented empty `CORS_ALLOWED_ORIGINS` fallback, and
  local auth-scheme defaults for `cognee-mcp` against loopback APIs.

Each candidate accepted upstream removes its rows from the hotspot table at the next sync.
