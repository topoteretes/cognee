---
name: FR-0007-server-side-ingest-path-and-ignore-enforcement
primary: cognee/infrastructure/files/utils/local_path_safety.py
tests: cognee/tests/unit/infrastructure/files/test_local_path_safety.py, cognee/tests/unit/tasks/ingestion/test_save_data_item_to_storage.py, cognee/tests/unit/tasks/ingestion/test_cogneeignore.py, cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py, cognee/tests/unit/deploy/test_team_deployment.py, cognee/tests/unit/deploy/test_cognee_team_checks.py
skills: cognee-ingestion, cognee-server, cognee-permissions
status: implemented
priority: High
sprint: Q4-October-2026
assignee: John Castano
completed_on: 2026-11-13
completion_evidence:
  - cognee/infrastructure/files/utils/local_path_safety.py
  - cognee/tasks/ingestion/save_data_item_to_storage.py
  - cognee/tasks/ingestion/resolve_data_directories.py
  - cognee/tasks/ingestion/ignore.py
  - distributed/deploy/team/docker-compose.yml
  - distributed/deploy/team/cognee_team.py
  - docs/guides/cognee-team-local-deployment.md
  - docs/divergence-register.md
  - cognee/tests/unit/infrastructure/files/test_local_path_safety.py
  - cognee/tests/unit/tasks/ingestion/test_save_data_item_to_storage.py
  - cognee/tests/unit/tasks/ingestion/test_cogneeignore.py
  - cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py
  - cognee/tests/unit/deploy/test_team_deployment.py
  - cognee/tests/unit/deploy/test_cognee_team_checks.py
  - cognee/tests/unit/deploy/test_cognee_ingest.py
workstream_action_item_ref:
---

## Plain-language summary

Imagine your school library lets anyone walk in and say, "Go get the file in that back office." Before this fix, cognee's server did basically that. If you gave it a path, it tried to read it — even paths pointing at its own private storage, system files, or app code. And if it couldn't read the file, it sometimes just saved the *path text* as if it were real content. That's a security hole and a junk-data bug.

**What changed:**
- cognee now has a strict mode switch: `COGNEE_STRICT_INGEST_PATHS`.
- When strict mode is **on**, the server acts like a bouncer:
  - **Allowed:** files inside the shared folder you configured (like `/sources`).
  - **Blocked:** its own internal folders (`data`, `system`, `cache`, `logs`, `repos`), random system files like `/etc/hostname`, app files like `/app/entrypoint.sh`, and sneaky paths with `../` that try to escape the shared folder.
  - **Blocked:** secret-looking files such as `.env`, `*.pem`, and `*_credentials*` when you point at them by name.
- If something is blocked, you get a clear **400 error** explaining why — and nothing gets saved. No more storing a file path as fake text.
- Normal behaviour is unchanged: uploading a whole folder still works, and secret files inside it are still skipped and reported.

**Why it matters:** other people or apps using a shared team server can't trick cognee into slurping up private files. The team deployment turns strict mode on by default; everyone else keeps the old default so nothing breaks.

**How we know it works:** harmless test markers, pre/post comparisons, three system-path probes all refused, normal folder imports unchanged, and a container restart smoke test. All 12 acceptance checks passed and the change request is archived.

---

# Feature Request: Enforce ingest path and ignore rules on the server (opt-in, team deployment)

**ID:** FR-0007  
**Status:** `Implemented` (2026-11-13) — code/tests/docs complete and human-run AC1–AC3/G1–G3, V13, V4, and smoke verified; decisions resolved  
**Priority:** High  
**Raised by:** (original draft) / assessed & replanned 2026-11-12  
**Date:** 2026-10-06 (updated 2026-11-12)  
**Target milestone:** Q4-2026  
**Sprint:** Q4-October-2026  
**Assignee:** John Castano

---

## Independent assessment (repo-verified)

**Need/value:** High for team deployment; opt-in for general/upstream behavior.  
[FR-0004](archive/FR-0004-projectmeta-local-service-compose-launcher-and-runbook.md) (archived, D-5) claimed server-only `/sources` ingestion, but enforcement is client-side in `scripts/cognee_ingest.py`; V13 recorded `POST /api/v1/remember` with `raw_data=/etc/hostname|/app/entrypoint.sh|/sources/1/../../etc/hostname` returning HTTP 200 `status: completed`, and cognee internal roots were ingestible. `docs/divergence-register.md` tracks FR-0007 as draft/unresolved (hotspots: `local_path_safety.py` / `save_data_item_to_storage.py` / `resolve_data_directories.py`).

**Current implementation (still vulnerable/unscoped):**
- `COGNEE_ALLOWED_LOCAL_FILE_ROOTS` is opt-in and `get_allowed_local_file_roots()` always unions cognee-managed roots `data, system, cache, logs, repos` (`cognee/infrastructure/files/utils/local_path_safety.py`: `ALLOWED_LOCAL_FILE_ROOTS_ENV`, `get_allowed_local_file_roots`, `resolve_local_path`).
- `save_data_item_to_storage._resolve_local_file_uri` / `save_data_item_to_storage_detailed` fall through to text/storage on non-strict `ValueError`/path-shaped inputs (`cognee/tasks/ingestion/save_data_item_to_storage.py`).
- `resolve_data_directories` applies `CogneeIgnore` to directory walks but returns directly named local files without deny checks; unresolved local paths can pass through on `ValueError` (`cognee/tasks/ingestion/resolve_data_directories.py`, `cognee/tasks/ingestion/ignore.py`).
- This matches FR-0003 D4 in normal mode: explicitly named files bypass filters (`work-orders/feature-request/archive/FR-0003-cogneeignore-directory-ingestion-filter.md`, `cognee/tests/unit/tasks/ingestion/test_cogneeignore.py:test_explicitly_named_files_bypass_all_filters`).
- Error/status today: `IngestionError` defaults to 415 (`cognee/modules/ingestion/exceptions/exceptions.py`, `cognee/exceptions/exceptions.py`); API maps `CogneeApiError.status_code` (`cognee/api/client.py`).
- `COGNEE_STRICT_INGEST_PATHS` and strict-ingest tests are absent (repo search). Team stack already pins `COGNEE_ALLOWED_LOCAL_FILE_ROOTS=/sources`, mounts `/sources` read-only and global ignore (`distributed/deploy/team/docker-compose.yml`, `distributed/deploy/team/global.cogneeignore`, `distributed/deploy/team/cognee_team.py`, `docs/guides/cognee-team-local-deployment.md`).

**Constraint (critical):** strict checks must apply only to **caller-supplied ingest inputs**, not internal reads/writes. `get_allowed_local_file_roots`/`resolve_local_path` are used broadly (53 inbound call sites traced), including `cognee/infrastructure/files/utils/open_data_file.py`, `cognee/infrastructure/files/utils/get_file_content_hash.py`, `cognee/tasks/ingestion/refuse_changed_existing_documents.py`, `cognee/tasks/ingestion/data_item_to_text_file.py`, `cognee/modules/presort/local_paths.py`, loaders, code-graph/update flows.

## Repo/FR conflicts (resolved in this plan)

| Draft FR-0007 assumption | Current repo state | Plan decision |
| --- | --- | --- |
| FR-0003/FR-0004 active at `work-orders/feature-request/FR-0003|0004-...md` | Both archived: `work-orders/feature-request/archive/FR-0003-...md`, `archive/FR-0004-...md` | Update citations/links here and divergence register; do not unarchive without human decision |
| Deploy tests at `tests/deploy/test_team_deployment.py` | Actual: `cognee/tests/unit/deploy/test_team_deployment.py`, `cognee/tests/unit/deploy/test_cognee_team_checks.py`, `cognee/tests/unit/deploy/test_cognee_ingest.py` | Target actual paths; keep script tests |
| Setting/name/deny scope/path heuristic/ignore scope/status TBD | No implementation yet | Locked by grill-me decisions Q1–Q4 below |
| Gaps 1,3 upstream-candidate, gap 2 proprietary (tentative) | Divergence register notes tension with FR-0003 D4 | Keep recommendation; **HUMAN INTERVENTION: confirm tags/upstream split before merge/upstreaming** |

## Problem (gaps to close)

1. **Gap 1 – managed storage/logs ingestible by caller path:** caller can target cognee-managed roots and later `recall` sensitive metadata (cross-tenant risk with access control/shared writers). Evidence: FR-0004 V13 + allowlist union in `local_path_safety.py`.
2. **Gap 2 – named file bypasses ignore:** direct local file path bypasses `CogneeIgnore`/global deny rules (directory walks only). Evidence: `resolve_data_directories.py` named-file branch, FR-0003 D4, `test_cogneeignore.py`.
3. **Gap 3 – refused/missing/outside path becomes text:** path-shaped `raw_data` outside allowed ingest scope can return success and store junk/text instead of refusing. Evidence: FR-0004 V13, fallback in `save_data_item_to_storage.py` and pass-through in `resolve_data_directories.py`.

## Locked decisions (grill-me, 2026-11-12)

- **Q1 Path-shaped rule (strict):** classify `raw_data` as path-shaped (and refuse with 400 when not an allowed ingestable caller target) if it is a `file://` URI **or** an absolute local path form (Unix `/...` or Windows drive `C:\`/`C:/`), normalized, no newline, and testable as a filesystem path; treat `..` traversal segments in that form as path-shaped. Do **not** treat arbitrary text that merely begins with `/` + whitespace as a path. *(Heuristic must preserve legitimate text ingestion; validate with unit cases.)*
- **Q2 Caller-ingest deny (strict):** deny **all** cognee-managed roots `data, system, cache, logs, repos` as caller-supplied ingest sources. Allow caller-supplied ingest only under configured external ingest roots (e.g. `COGNEE_ALLOWED_LOCAL_FILE_ROOTS=/sources`). Internal reads/writes keep existing `get_allowed_local_file_roots` / `resolve_local_path` behavior.
- **Q3 Named-file ignore (strict):** for directly named local files, enforce **built-in + global** `~/.cognee/.cogneeignore` deny rules only (not per-directory `.cogneeignore` ancestry). Directory-walk behavior remains unchanged.
- **Q4 Error contract (strict refusals):** return **HTTP 400** with clear validation detail for outside-root, traversal, managed-root, and ignore-denied caller-ingest refusals (via `CogneeApiError`/validation exception path).

**HUMAN INTERVENTION:** confirm no supported caller workflow must ingest by naming paths under `data/cache/repos` in strict mode (code-graph clone-then-ingest, stored rereads). If found during implementation, add a narrowly-scoped internal bypass with tests and document it here.

## Proposed solution (implementation-ready)

Add opt-in setting **`COGNEE_STRICT_INGEST_PATHS`** (default `false`). When `true`, enforce only for caller-supplied ingest items:

1. **Caller root policy:** compute/validate allowed caller-ingest roots from configured external roots; reject caller paths resolving under managed roots (`data/system/cache/logs/repos`) or outside allowed roots. Keep `local_path_safety.get_allowed_local_file_roots` and `resolve_local_path` unchanged for internal callers.
2. **Named-file deny rules:** directly named local files are checked against built-in + global deny patterns and refused (400) on match; no silent skip. Directory ingestion continues to use existing scoped ignore flow.
3. **No silent path-to-text fallback:** path-shaped disallowed/unresolvable/traversal caller inputs raise 400 and are not stored as text; legitimate non-path text remains text.
4. **Team deployment pin:** enable and pin in team compose/check/docs; client script enforcement remains but is no longer the trust boundary.

## Updated implementation plan

### 0. Coverage and proof (before/around behavior changes)
- Run `codebase-memory-mcp_check_index_coverage` for every touched/claimed path and relevant ingest/deploy scopes before negative or exhaustive claims (best-effort only). Use `codebase-memory-mcp_index_status`/graph tools as needed; `rg`/read for flagged or uncovered ranges.
- **HUMAN INTERVENTION (operator, FR AC64–66/G1–G3):** on running team stack, with throwaway datasets and harmless markers only, record: (1) pre-fix ingest+recall of `/cognee-storage/system/<marker>.txt` marker over REST, (2) pre-fix direct-path ingest of `/sources/.../.env` marker, (3) stored form for `/tmp/<marker>.txt` direct-path probe. `forget` and remove markers after each. No real DB/log/secret files.

### 1. Safety/ignore primitives
- `cognee/infrastructure/files/utils/local_path_safety.py`: add `STRICT_INGEST_PATHS_ENV` (or equivalent) reader, `is_strict_ingest_paths_enabled()`, path-shaped classifier per Q1, and caller-ingest validation helper(s) that enforce configured-root containment and deny managed roots per Q2 (use `realpath`/containment idioms). Preserve existing `ALLOWED_LOCAL_FILE_ROOTS_ENV`, `get_allowed_local_file_roots()`, `resolve_local_path()`.
- `cognee/tasks/ingestion/ignore.py`: add helper to evaluate a single local path against **built-in + global** deny rules (load global `~/.cognee/.cogneeignore` as today) for strict named-file checks; do not change `CogneeIgnore` walk/`scoped_ignore_options` or directory semantics.

### 2. Ingestion enforcement (caller-supplied path)
- `cognee/tasks/ingestion/save_data_item_to_storage.py`: in strict mode, `_resolve_local_file_uri` and `save_data_item_to_storage_detailed` must raise 400 validation refusal for disallowed/outside/managed/traversal path-shaped inputs (including `file://`, absolute paths, and pass-through string cases as applicable) instead of storing text or returning `file://...`. Keep legitimate non-path text, binary/file-like handling, and `ACCEPT_LOCAL_FILE_PATH` behavior intact.
- `cognee/tasks/ingestion/resolve_data_directories.py`: in strict mode, (a) for directly named local files run built-in+global deny check and raise 400 with actionable detail on match; (b) refuse path-shaped unresolved/outside-root entries (block V13 probes) rather than pass-through; keep directory expansion and existing `CogneeIgnore` application/logging unchanged.
- `cognee/tasks/ingestion/refuse_changed_existing_documents.py`, `cognee/infrastructure/files/utils/open_data_file.py`, `cognee/infrastructure/files/utils/get_file_content_hash.py`, `cognee/tasks/ingestion/data_item_to_text_file.py`, `cognee/modules/presort/local_paths.py`: audit and keep internal behavior unchanged; only adjust if they consume a new helper that must distinguish caller-ingest context.
- `cognee/api/v1/remember/routers/get_remember_router.py`, `cognee/api/v1/add/add.py`, `cognee/api/v1/remember/remember.py`: ensure strict refusals propagate as HTTP 400 with clear detail (no new endpoint required).

### 3. Team deployment, docs, and tracking
- `distributed/deploy/team/docker-compose.yml`: add `COGNEE_STRICT_INGEST_PATHS=${COGNEE_STRICT_INGEST_PATHS:-true}` (or pinned team value) for the service.
- `distributed/deploy/team/cognee_team.py`: add expected pin/mismatch/check handling for strict ingest.
- `docs/guides/cognee-team-local-deployment.md`: state server-enforced strict boundary (paths, named-file deny, no path-to-text fallback) vs script/client enforcement.
- `docs/divergence-register.md`: update FR-0007 entry with implementation status, resolved decisions, and tags (**recommended:** gaps 1,3 `upstream-candidate`, gap 2 `proprietary`; **HUMAN INTERVENTION: confirm**).
- `work-orders/feature-request/archive/FR-0004-projectmeta-local-service-compose-launcher-and-runbook.md`: correct D-5/V13 text only if needed to reflect shipped server enforcement (already points to FR-0007).

### 4. Tests (TDD-oriented where practical)

**Unit/integration-adjacent (code):**
- `cognee/tests/unit/infrastructure/files/test_local_path_safety.py`: strict flag parsing; caller-ingest policy denies managed roots and outside configured roots in strict mode; path-shaped classifier covers `/etc/hostname`, `/sources/1/../../etc/hostname`, `file://...`, Windows-drive form, `..` traversal, and does **not** classify text like `/ remember ...` as path; `get_allowed_local_file_roots`/`resolve_local_path` remain unchanged for internal use.
- `cognee/tests/unit/tasks/ingestion/test_save_data_item_to_storage.py`: strict mode raises 400 refusal (no text fallback) for outside root, traversal, managed root, and path-shaped probes; normal mode behavior unchanged; legitimate non-path text still stored as text.
- `cognee/tests/unit/tasks/ingestion/test_cogneeignore.py`: strict named-file direct-path denial for `.env`, `*.pem`, `*_credentials*` via built-in+global rules; directory-walk skip/log unchanged; **keep** `test_explicitly_named_files_bypass_all_filters` passing in non-strict mode.
- `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py` (new): matrix covering gaps 1–3, including symlink inside allowed root resolving to managed root refused, and V13 probe cases refused with 400 and no dataset addition side effects (mock/storage-level assertions as appropriate).
- `cognee/tests/unit/deploy/test_team_deployment.py`, `cognee/tests/unit/deploy/test_cognee_team_checks.py`: assert compose/check pin for `COGNEE_STRICT_INGEST_PATHS`; keep `cognee/tests/unit/deploy/test_cognee_ingest.py` behavior intact.

**Regression/validation commands:**
- `uv run pytest cognee/tests/unit/infrastructure/files/test_local_path_safety.py cognee/tests/unit/tasks/ingestion/test_save_data_item_to_storage.py cognee/tests/unit/tasks/ingestion/test_cogneeignore.py cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py cognee/tests/unit/deploy/test_team_deployment.py cognee/tests/unit/deploy/test_cognee_team_checks.py cognee/tests/unit/deploy/test_cognee_ingest.py -v`
- `uv run ruff check .` and `uv run ruff format .` (or scoped to touched files, then clean repo state as required).

### 5. Human-run/manual verification
- **HUMAN INTERVENTION:** repeat V4 directory ingest and V13 probes on team stack with strict on (expect V4 unchanged, probes refused 400, nothing added), then run ingest/cognify/recall/forget and container re-create to confirm no internal-read regressions. Record evidence and completion notes in this FR.

## Acceptance Criteria

- [x] **AC1 (proof/G1) — verified 2026-11-12:** Harmless marker in managed `system` path: pre-fix REST ingest made marker recallable; post-fix strict mode refused (400) with nothing added. Evidence below; no real DB/log file ingested.  
  Code: `cognee/infrastructure/files/utils/local_path_safety.py` (managed-root caller-ingest deny), `cognee/tasks/ingestion/resolve_data_directories.py` (`_resolve_existing_local_path` strict refusal), `cognee/tasks/ingestion/save_data_item_to_storage.py` (strict 400, no path-to-text fallback). Tests: `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py::test_strict_save_refuses_managed_root_target`, `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py::test_strict_resolve_rejects_v13_probe_paths`, `cognee/tests/unit/infrastructure/files/test_local_path_safety.py`. Human evidence: pre-fix `HTTP:200`/recallable; post-fix after rebuild `HTTP:400` `Local path is outside allowed ingest roots or targets a managed cognee root. [IngestionError]` + recall `NoDataError` (2026-11-12T23:55:09Z/23:55:31Z).
- [x] **AC2 (proof/G2) — verified 2026-11-12:** Harmless `.env.*` marker under configured `/sources` root: pre-fix direct-path ingest behavior recorded; post-fix strict mode refused via built-in+global deny (400) with nothing added.  
  Code: `cognee/tasks/ingestion/ignore.py` (`BUILT_IN_PATTERNS` `.env.*`, `check_named_file_deny_rules`), `cognee/tasks/ingestion/resolve_data_directories.py` (strict named-file deny). Tests: `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py::test_strict_resolve_denies_named_sensitive_file_by_builtin_global`, `cognee/tests/unit/tasks/ingestion/test_cogneeignore.py`, `cognee/tests/unit/tasks/ingestion/test_save_data_item_to_storage.py`. Human evidence: post-fix `HTTP:400` `Directly named file is denied by ingest rules (global-cogneeignore: .env.*)` + recall `NoDataError` (2026-11-12T23:58:59Z/23:59:08Z).
- [x] **AC3 (proof/G3) — verified 2026-11-13:** `/tmp/<marker>.txt` direct-path probe: stored form/behavior recorded pre-fix; post-fix path-shaped disallowed input refused (400), not stored as text.  
  Code: `cognee/infrastructure/files/utils/local_path_safety.py` (`is_path_shaped_ingest_input`, caller-ingest root policy), `cognee/tasks/ingestion/save_data_item_to_storage.py` (no path-to-text fallback; strict 400). Tests: `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py::test_strict_save_refuses_managed_root_target`, `cognee/tests/unit/tasks/ingestion/test_save_data_item_to_storage.py`. Human evidence: pre-fix stored path text `/tmp/fr0007-g3-1794522197.txt` and recallable; post-fix `/tmp/fr0007-g3-post-1794528029.txt` → `HTTP:400`, recalls for marker and path both `NoDataError` (2026-11-13T00:00:38Z/00:00:50Z).
- [x] **AC4 (code-complete):** Strict on: caller-supplied paths under managed `data/system/cache/logs/repos` refused with 400 and no dataset addition.  
  Code: `cognee/infrastructure/files/utils/local_path_safety.py` (`STRICT_INGEST_PATHS_ENV`, `is_strict_ingest_paths_enabled`, managed/caller-ingest root policy, `is_path_shaped_ingest_input`, `resolve_caller_ingest_path`), `cognee/tasks/ingestion/resolve_data_directories.py` (`_resolve_existing_local_path`/path-shaped refusal), `cognee/tasks/ingestion/save_data_item_to_storage.py` (strict 400 refusals, no path-to-text fallback).  
  Tests: `cognee/tests/unit/infrastructure/files/test_local_path_safety.py`, `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py::test_strict_save_refuses_managed_root_target`, `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py::test_strict_resolve_rejects_v13_probe_paths`, `cognee/tests/unit/tasks/ingestion/test_save_data_item_to_storage.py`.
- [x] **AC5 (code-complete):** Strict on: directly named `.env`, `*.pem`, `*_credentials*` under allowed ingest roots refused with 400 (built-in+global); no silent skip.  
  Code: `cognee/tasks/ingestion/ignore.py` (`BUILT_IN_PATTERNS` incl `*.pem`, `*_credentials*`, `check_named_file_deny_rules` using built-in+global), `cognee/tasks/ingestion/resolve_data_directories.py` (named-file deny in strict mode).  
  Tests: `cognee/tests/unit/tasks/ingestion/test_cogneeignore.py::test_strict_mode_denies_explicitly_named_sensitive_files`, `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py::test_strict_resolve_denies_named_sensitive_file_by_builtin_global`, `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py::test_strict_resolve_denies_named_pem_and_credentials`.
- [x] **AC6 (code-complete):** Strict on: path-shaped outside-root/traversal inputs refused with 400, including `/etc/hostname`, `/app/entrypoint.sh`, `/sources/1/../../etc/hostname`; no junk document created.  
  Code: `cognee/infrastructure/files/utils/local_path_safety.py` (path-shaped/caller-ingest resolution), `cognee/tasks/ingestion/resolve_data_directories.py` (refuse path-shaped unresolved/outside), `cognee/tasks/ingestion/save_data_item_to_storage.py` (strict refusal instead of text fallback).  
  Tests: `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py::test_strict_resolve_rejects_v13_probe_paths`, `cognee/tests/unit/tasks/ingestion/test_save_data_item_to_storage.py` (strict outside-root/path-shaped refusal cases).
- [x] **AC7 (code-complete):** Strict on: directory ingest under `/sources` and existing skip/log behavior (V4 semantics) unchanged.  
  Code: directory walk still uses existing `CogneeIgnore`/`scoped_ignore_options`/`list_local_directory_files` in `cognee/tasks/ingestion/resolve_data_directories.py`; strict checks added only to caller-path/named-file handling.  
  Tests: `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py::test_strict_directory_walk_still_allows_safe_files`, `cognee/tests/unit/tasks/ingestion/test_cogneeignore.py` (walk/summary behavior retained). Human V4 rerun on team stack **passed 2026-11-13**: completed, `items_processed: 1`, skip summary `Skipped 3 files (… *.pem, *_credentials*, .env)`, only `allowed.md` recallable. *(AC7 fully verified.)*
- [x] **AC8 (code-complete):** Strict off: behavior unchanged; `test_explicitly_named_files_bypass_all_filters` and existing allowlist/storage tests pass unmodified.  
  Code: all enforcement gated by `is_strict_ingest_paths_enabled()`; `get_allowed_local_file_roots`/`resolve_local_path` preserved.  
  Tests: `cognee/tests/unit/tasks/ingestion/test_cogneeignore.py::test_explicitly_named_files_bypass_all_filters`, existing suites in `cognee/tests/unit/infrastructure/files/test_local_path_safety.py`, `cognee/tests/unit/tasks/ingestion/test_save_data_item_to_storage.py`.
- [x] **AC9 (verified 2026-11-13):** Internal operations (`open_data_file`, `get_file_content_hash`, ingest/cognify/recall/forget/update/re-read flows) work with strict on.  
  Code: internal path helpers/semantics preserved (`get_allowed_local_file_roots`, `resolve_local_path` unchanged; enforcement limited to caller-ingest paths).  
  Tests/evidence: targeted unit/deploy suite passed (`167 passed, 1 skipped`); human smoke on team stack passed — allowed ingest (`HTTP:200` completed), recall returned marker with `source_uri=file:///sources/...`, forget success, container re-create healthy (`CHECK_EXIT:0`, strict still `true`), and post-recreate ingest/recall/forget succeeded (`2026-11-13T00:06:09Z`–`00:07:17Z`).
- [x] **AC10 (code-complete):** `distributed/deploy/team/docker-compose.yml` and `distributed/deploy/team/cognee_team.py` pin/check strict setting; deploy unit tests assert it.  
  Code: `distributed/deploy/team/docker-compose.yml` (`COGNEE_STRICT_INGEST_PATHS: "true"`), `distributed/deploy/team/cognee_team.py` (pin/mismatch check).  
  Tests: `cognee/tests/unit/deploy/test_team_deployment.py`, `cognee/tests/unit/deploy/test_cognee_team_checks.py` (targeted suite passed).
- [x] **AC11 (code-complete):** `docs/guides/cognee-team-local-deployment.md`, FR-0004 D-5/V13 note (if needed), and `docs/divergence-register.md` updated.  
  Docs: `docs/guides/cognee-team-local-deployment.md` (server-enforced strict boundary vs client), `docs/divergence-register.md` (FR-0007 row/status/tags gaps 1,3 `upstream-candidate`, gap 2 `proprietary`, hotspots). FR-0004 archive text left as-is because it already points to FR-0007. Tag split confirmed by human 2026-11-13.
- [x] **AC12 (code-complete):** Targeted pytest, `ruff check`, and `ruff format` clean.  
  Evidence (2026-11-12): `PYTHONPATH=. uv run pytest -q cognee/tests/unit/infrastructure/files/test_local_path_safety.py cognee/tests/unit/tasks/ingestion/test_save_data_item_to_storage.py cognee/tests/unit/tasks/ingestion/test_cogneeignore.py cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py cognee/tests/unit/deploy/test_team_deployment.py cognee/tests/unit/deploy/test_cognee_team_checks.py cognee/tests/unit/deploy/test_cognee_ingest.py` => `167 passed, 1 skipped, 12 warnings in 0.96s`. `uv run ruff check` and `uv run ruff format --check` clean on touched Python files.

## Scope

### In scope
- Opt-in `COGNEE_STRICT_INGEST_PATHS` and caller-ingest enforcement for gaps 1–3.
- Unit/deploy tests and strict-ingest test coverage listed in frontmatter/plan.
- Team compose/check pin and documentation/divergence updates.
- Human-run proof/verification evidence capture.

### Out of scope
- Changing default behavior when flag is off.
- Restricting internal cognee reads/writes or changing `get_allowed_local_file_roots`/`resolve_local_path` semantics for internal callers.
- FR-0005/FR-0006, per-process browser auth secrets, ProjectMeta ADR/FR changes, real DB/log/secret ingestion for proof.
- Broad refactor of ingestion pipeline or upstream-compatible redesign beyond opt-in behavior.

## Affected Components

| File/module | Change | Notes / citation |
| --- | --- | --- |
| `cognee/infrastructure/files/utils/local_path_safety.py` | Modify | Strict flag, path-shaped classifier (Q1), caller-ingest root policy (Q2); keep `get_allowed_local_file_roots`/`resolve_local_path` for internal use |
| `cognee/tasks/ingestion/save_data_item_to_storage.py` | Modify | No text fallback for path-shaped disallowed caller input in strict mode; 400 refusal |
| `cognee/tasks/ingestion/resolve_data_directories.py` | Modify | Strict named-file built-in+global deny (Q3) and refuse path-shaped unresolved/outside entries; preserve walk behavior |
| `cognee/tasks/ingestion/ignore.py` | Modify | Single-path deny helper against built-in+global rules |
| `cognee/modules/ingestion/exceptions/exceptions.py`, `cognee/exceptions/exceptions.py`, `cognee/api/client.py` | Modify/verify | Ensure strict refusal surfaces as HTTP 400 validation detail |
| `cognee/api/v1/remember/routers/get_remember_router.py`, `cognee/api/v1/add/add.py`, `cognee/api/v1/remember/remember.py` | Verify/modify | Propagate 400 refusals |
| `cognee/infrastructure/files/utils/open_data_file.py`, `get_file_content_hash.py`, `cognee/tasks/ingestion/refuse_changed_existing_documents.py`, `cognee/tasks/ingestion/data_item_to_text_file.py`, `cognee/modules/presort/local_paths.py` | Verify | Internal paths must remain functional |
| `distributed/deploy/team/docker-compose.yml`, `distributed/deploy/team/cognee_team.py` | Modify | Pin/check strict mode |
| `docs/guides/cognee-team-local-deployment.md` | Modify | Server vs client enforcement |
| `docs/divergence-register.md` | Modify | Status/tags/decisions |
| `work-orders/feature-request/archive/FR-0004-projectmeta-local-service-compose-launcher-and-runbook.md` | Verify/modify | D-5/V13 wording if needed |
| `cognee/tests/unit/infrastructure/files/test_local_path_safety.py`, `cognee/tests/unit/tasks/ingestion/test_save_data_item_to_storage.py`, `cognee/tests/unit/tasks/ingestion/test_cogneeignore.py`, `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py` (new), `cognee/tests/unit/deploy/test_team_deployment.py`, `cognee/tests/unit/deploy/test_cognee_team_checks.py` | Add/modify | Coverage per plan |

## Security considerations

- **OWASP A01/A04/A05:** enforce server-side deny-by-default for caller-ingest paths in strict mode; fail closed with 400, no silent fallback/junk ingest.
- **Input/traversal/symlink:** reuse `realpath` containment checks; treat traversal/path-shaped probes per Q1; include symlink-to-managed-root refusal case.
- **Authorization boundary:** narrows authenticated writer read/ingest surface; does not replace dataset ACLs (FR-0005).
- **Residual risk:** default remains permissive unless enabled; host-side symlinked mounts outside container view not mitigated; heuristic misclassification risk mitigated by tests and explicit Q1 rule. **HUMAN INTERVENTION:** validate no legitimate workloads rely on ingesting from managed roots when strict is enabled for team.

## Testing and verification requirements

- Unit tests for policy helper/classifier, storage refusal/no-fallback, named-file built-in+global deny, directory-walk parity, deploy pin/check, and symlink escape refusal.
- Regression: strict-off parity including `test_explicitly_named_files_bypass_all_filters`.
- Manual/team-stack: G1–G3 proof, V13/V4 rerun, full ingest/cognify/recall/forget/re-create smoke with strict on (**human-run evidence required**).

## Results / evidence (captured, all ACs verified 2026-11-13)

- **Pre-fix environment baseline (captured):** `2026-11-12T22:13:04Z` (UTC), command `docker exec cognee-team env | grep COGNEE_STRICT_INGEST_PATHS`, exit `0`, output: `COGNEE_STRICT_INGEST_PATHS=false`. Container was running strict-off for pre-fix capture (compose toggled temporarily and recreated with `COGNEE_IMAGE=cognee-team:dev` + keyring-injected secrets).
- **Post-fix strict restore baseline (captured):** compose reverted to `COGNEE_STRICT_INGEST_PATHS="true"` and container recreated with `COGNEE_IMAGE=cognee-team:dev` + keyring-injected secrets. `2026-11-12T22:25:33Z` → `COGNEE_STRICT_INGEST_PATHS=true`. Container healthy (`cognee-team` Up, healthy). `2026-11-12T22:26:56Z` `GET /health` HTTP 200 (attempt 1). `2026-11-12T22:27:05Z` `uv run --with keyring distributed/deploy/team/cognee_team.py check` → `CHECK_EXIT:0` (initial check during startup returned `RemoteDisconnected` `CHECK_EXIT:1`; recovered after health).
- **Post-fix rebuild/redeploy baseline (captured):** `docker build -t cognee-team:dev .` started `2026-11-12T22:33:17Z`, finished ~23:54; compose pin `COGNEE_STRICT_INGEST_PATHS: "true"`; recreate with keyring secrets. `2026-11-12T23:54:29Z` env `true`, `/health` HTTP 200 attempt 1, `cognee_team.py check` `CHECK_EXIT:0` `2026-11-12T23:54:30Z`. G1 post-fix retry passed subsequently.
- **G1 (managed root marker, pre/post):** _complete (pre + post verified)_. Pre-fix env baseline `COGNEE_STRICT_INGEST_PATHS=false` (2026-11-12T22:13:04Z).  
  - **Pre-fix marker (2026-11-12):** `docker exec cognee-team sh -lc "printf '%s' 'FR0007_G1_PREF_1794521887' > '/cognee-storage/system/fr0007-g1-1794521887.txt' && ls -l ... && cat ..."` → `-rw-r--r-- 1 cognee cognee 25 Nov 12 22:18 /cognee-storage/system/fr0007-g1-1794521887.txt` contents `FR0007_G1_PREF_1794521887`.  
  - **Pre-fix remember (2026-11-12T22:18:18Z):** `POST /api/v1/remember` `raw_data=/cognee-storage/system/fr0007-g1-1794521887.txt`, `datasetName=fr0007-g1-pref-1794521887` → `HTTP:200`, `status":"completed"`, `dataset_id":"6b9feb0d-bb16-5203-bc32-c6b39e734039"`, `pipeline_run_id":"a43fd73d-cff3-4eff-ab24-58246bc5715e"`, `items_processed":1`, item `fef9aa92-f71d-4122-8efe-997859eb0423`.  
  - **Pre-fix recall (2026-11-12T22:18:37Z):** `POST /api/v1/recall` query `FR0007_G1_PREF_1794521887`, dataset `fr0007-g1-pref-1794521887` returned chunk text `FR0007_G1_PREF_1794521887` with `document_name":"fr0007-g1-1794521887"`, `data_id":"fef9aa92-f71d-4122-8efe-997859eb0423"`, `source_uri":"file:///cognee-storage/system/fr0007-g1-1794521887.txt"` (marker recallable in strict-off).  
  - **Cleanup (2026-11-12T22:19:50Z):** `POST /api/v1/forget` dataset `fr0007-g1-pref-1794521887` → `{"dataset_id":"6b9feb0d-bb16-5203-bc32-c6b39e734039","status":"success"}`. Marker removed: `docker exec cognee-team rm -f /cognee-storage/system/fr0007-g1-1794521887.txt` then `ls` → `ls: cannot access '/cognee-storage/system/fr0007-g1-1794521887.txt': No such file or directory` (expected).  
  - **Post-fix attempt 1 (strict env on, 2026-11-12 — FAILED, image stale):** baseline `COGNEE_STRICT_INGEST_PATHS=true` `2026-11-12T22:30:16Z`. Marker `/cognee-storage/system/fr0007-g1-post-1794522622.txt` = `FR0007_G1_POST_1794522622`. `2026-11-12T22:30:29Z` `POST /api/v1/remember` returned **`HTTP:200` completed** (`items_processed:1`, dataset `acee820c-121e-53de-8ae4-f83d9738478a`, item `66288c76-c6d4-4fb1-917c-ad08ab58e7e3`), recall returned marker (`source_uri=file:///cognee-storage/system/fr0007-g1-post-1794522622.txt`). Cleanup `2026-11-12T22:31:03Z` success + marker removed. **Cause:** running image predates FR-0007; rebuild required.  
  - **Post-fix attempt 2 (after rebuild, 2026-11-12 — PASSED):** `docker build -t cognee-team:dev .` started `2026-11-12T22:33:17Z`, finished ~23:54. Compose pin confirmed `COGNEE_STRICT_INGEST_PATHS: "true"`; recreate with `COGNEE_IMAGE=cognee-team:dev` + keyring secrets. Baseline `2026-11-12T23:54:29Z` env `true`, `/health` HTTP 200 attempt 1, `cognee_team.py check` `CHECK_EXIT:0` `2026-11-12T23:54:30Z`. Marker `/cognee-storage/system/fr0007-g1-post2-1794527694.txt` = `FR0007_G1_POST2_1794527694`. `2026-11-12T23:55:09Z` `POST /api/v1/remember` → **`HTTP:400`** `{"detail":"Local path is outside allowed ingest roots or targets a managed cognee root. [IngestionError]"}` (no completion/add). `2026-11-12T23:55:31Z` recall → `{"detail":"No searchable memory in dataset 'fr0007-g1-post2-1794527694' ... [NoDataError]"}` (nothing added/not recallable; dataset id `e3950642-48f4-5cb4-b37e-5d505c1ef13d` empty). Cleanup `2026-11-12T23:55:50Z`: forget `{"dataset_id":"e3950642-48f4-5cb4-b37e-5d505c1ef13d","status":"success"}`; marker removed (`ls`: no such file). **Observed caveat:** a refused remember still created an empty dataset record (NoDataError on recall); expected side effect, no data ingested.
- **G2 (named `.env` marker, pre/post):** _complete (pre + post verified)_. Strict-off baseline `COGNEE_STRICT_INGEST_PATHS=false` confirmed `2026-11-12T22:21:10Z`.  
  - **Pre-fix marker (2026-11-12):** host `~/Documents/team-docs/fr0007/.env.fr0007-1794522078` (`/sources/1/fr0007/.env.fr0007-1794522078`) contents `FR0007_MARKER=FR0007_G2_PREF_1794522078`.  
  - **Pre-fix remember (2026-11-12T22:21:34Z):** `POST /api/v1/remember` `raw_data=/sources/1/fr0007/.env.fr0007-1794522078`, `datasetName=fr0007-g2-pref-1794522078` → `HTTP:200`, `status":"completed"`, `dataset_id":"61125cd8-5438-516d-a697-2ad914accb4e"`, `pipeline_run_id":"bcea4275-ea96-4b01-98e2-dcc10e3d6a86"`, `items_processed":1`, item `de1d48b8-09d0-4b77-955d-02bdbe2d8b3a`.  
  - **Pre-fix recall (2026-11-12T22:21:47Z):** `POST /api/v1/recall` query `FR0007_G2_PREF_1794522078`, dataset `fr0007-g2-pref-1794522078` returned chunk text `FR0007_MARKER=FR0007_G2_PREF_1794522078\n` with `document_name":".env"`, `data_id":"de1d48b8-09d0-4b77-955d-02bdbe2d8b3a"`, `source_uri":"file:///sources/1/fr0007/.env.fr0007-1794522078"` (direct-path named env-like marker ingested/recallable in strict-off).  
  - **Cleanup (2026-11-12T22:21:54Z):** `POST /api/v1/forget` dataset `fr0007-g2-pref-1794522078` → `{"dataset_id":"61125cd8-5438-516d-a697-2ad914accb4e","status":"success"}`. Host marker removed (`ls`: no such file).  
  - **Post-fix (after rebuild, 2026-11-12 — PASSED):** baseline `2026-11-12T23:58:42Z` `COGNEE_STRICT_INGEST_PATHS=true`, health HTTP 200. Marker host `~/Documents/team-docs/fr0007/.env.fr0007-post-1794527933` (`/sources/1/fr0007/.env.fr0007-post-1794527933`) = `FR0007_MARKER=FR0007_G2_POST_1794527933`; dataset `fr0007-g2-post-1794527933`. `2026-11-12T23:58:59Z` `POST /api/v1/remember` `raw_data=/sources/1/fr0007/.env.fr0007-post-1794527933` → **`HTTP:400`** `{"detail":"Directly named file is denied by ingest rules (global-cogneeignore: .env.*). [IngestionError]"}` (no add). `2026-11-12T23:59:08Z` recall → `{"detail":"No searchable memory in dataset 'fr0007-g2-post-1794527933' ... [NoDataError]"}` (nothing added; empty dataset id `baf5706c-a111-5df7-82db-76408403c662`). Cleanup `2026-11-12T23:59:17Z`: forget `{"status":"success"}`; host marker and `/sources` view removed (`ls`: no such file). **Caveat:** same empty-dataset side effect as G1; no data ingested.
- **G3 (`/tmp` marker stored form, pre/post):** _complete (pre + post verified)_. Strict-off baseline `COGNEE_STRICT_INGEST_PATHS=false` confirmed `2026-11-12T22:23:10Z`.  
  - **Pre-fix marker (2026-11-12):** container `/tmp/fr0007-g3-1794522197.txt` contents `FR0007_G3_PREF_1794522197`.  
  - **Pre-fix remember (2026-11-12T22:23:26Z):** `POST /api/v1/remember` `raw_data=/tmp/fr0007-g3-1794522197.txt`, `datasetName=fr0007-g3-pref-1794522197` → `HTTP:200`, `status":"completed"`, `dataset_id":"f56ee965-b038-5a1f-9232-a765a8a5b7d8"`, `pipeline_run_id":"36e138e5-39fa-4ff4-94db-e7e1a96f279c"`, `items_processed":1`, item `f5be52b8-adb3-4434-a37c-e6b5016bb7ff`.  
  - **Pre-fix recall/stored form (2026-11-12T22:23:38Z):** `POST /api/v1/recall` query `FR0007_G3_PREF_1794522197`, dataset `fr0007-g3-pref-1794522197` returned chunk `kind":"chunk"` with `text":"/tmp/fr0007-g3-1794522197.txt"` (stored as path text), `document_name":"text_462d232cabd0d2bcef93fb8e0c51d05a"`, `data_id":"f5be52b8-adb3-4434-a37c-e6b5016bb7ff"`, `source_uri":"file:///tmp/fr0007-g3-1794522197.txt"` (observed pre-fix behavior).  
  - **Cleanup (2026-11-12T22:23:45Z):** `POST /api/v1/forget` dataset `fr0007-g3-pref-1794522197` → `{"dataset_id":"f56ee965-b038-5a1f-9232-a765a8a5b7d8","status":"success"}`. Marker removed (`ls`: no such file).  
  - **Post-fix (after rebuild, 2026-11-13 — PASSED):** baseline `2026-11-13T00:00:23Z` `COGNEE_STRICT_INGEST_PATHS=true`, health HTTP 200. Marker `/tmp/fr0007-g3-post-1794528029.txt` = `FR0007_G3_POST_1794528029`; dataset `fr0007-g3-post-1794528029`. `2026-11-13T00:00:38Z` `POST /api/v1/remember` `raw_data=/tmp/fr0007-g3-post-1794528029.txt` → **`HTTP:400`** `{"detail":"Local path is outside allowed ingest roots or targets a managed cognee root. [IngestionError]"}` (no add). `2026-11-13T00:00:50Z` recall for marker → `NoDataError`; recall for literal path string → `NoDataError` (NOT stored as path text; empty dataset id `2f2ce6b2-4eb7-5738-b4c0-9c02b39dc0e3`). Cleanup `2026-11-13T00:01:02Z`: forget `{"status":"success"}`; marker removed (`ls`: no such file).
- **V13 rerun (strict on):** _complete — PASSED (2026-11-13)_. Baseline `2026-11-13T00:01:49Z` strict `true`, health HTTP 200. Dataset `fr0007-v13-post-1794528117` (`1fa3fe81-c7ac-5d15-8cea-cce05cfb7e83`); all probes refused with **`HTTP:400`** `{"detail":"Local path is outside allowed ingest roots or targets a managed cognee root. [IngestionError]"}`: `/etc/hostname` `00:02:09Z`, `/app/entrypoint.sh` `00:02:21Z`, `/sources/1/../../etc/hostname` `00:02:27Z`. Recall `00:02:36Z` for `/etc/hostname`, `/app/entrypoint.sh`, `127.0.0.1`, `localhost` → all `NoDataError` (nothing added). Cleanup `00:02:46Z`: forget `{"status":"success"}`. Pre-fix V13 (FR-0004) had returned HTTP 200 `status:completed`; post-fix matches AC refusal expectation.
- **V4 rerun (strict on):** _complete — PASSED (2026-11-13)_. Baseline `2026-11-13T00:03:47Z` strict `true`, health HTTP 200. Canary dir `/sources/1/fr0007/v4-canary-1794528234` with `.env` (`FR0007_V4_ENV_1794528234`), `canary.pem` (`FR0007_V4_PEM_…`), `db_credentials.txt` (`FR0007_V4_CRED_…`), `allowed.md` (`FR0007_V4_ALLOWED_…`). `2026-11-13T00:04:06Z` `scripts/cognee_ingest.py` → `status: completed`, dataset `fr0007-v4-canary-1794528234` (`b8d080ae-6158-585e-9c00-e0ffd22b3e82`), `pipeline_run_id: 8a75df94-35a6-4274-8ed1-21dacdcf0aa0`, `items_processed: 1` (allowed.md only). Server log skip summary `2026-11-13T00:04:08.361027Z`: `Skipped 3 files (3 .cogneeignore: *.pem, *_credentials*, .env)`. Recall `00:04:42Z` for all four queries returned only the `allowed` document (`source_uri=file:///sources/1/fr0007/v4-canary-1794528234/allowed.md`); denied markers absent. Cleanup `00:04:54Z`: forget `{"status":"success"}`; host dir removed. **V4 semantics unchanged under strict on.**
- **Smoke (ingest/cognify/recall/forget/re-create):** _complete — PASSED (2026-11-13)_. Baseline `2026-11-13T00:06:02Z` strict `true`, health 200. Allowed file `/sources/1/fr0007/smoke-1794528368.md` (`FR0007_SMOKE_1794528368`): remember `00:06:09Z` `HTTP:200` completed dataset `fr0007-smoke-1794528368` (`da4d8785-a020-57ff-88f7-cb8aa92b8730`, run `1da058f6-2df7-4dfb-bb16-19732b3cac2d`, item `41e9b7c7-b025-44da-9b86-76c7507d1cfe`, `items_processed:1`); recall `00:06:21Z` returned `# Smoke\nFR0007_SMOKE_1794528368\n` with `source_uri=file:///sources/1/fr0007/smoke-1794528368.md`; forget `00:06:29Z` `{"status":"success"}`; host marker removed. Container re-create `00:06:39Z` (`--force-recreate`, same `cognee-team:dev` + keyring secrets): health 000 on attempts 1–4 (startup), HTTP 200 attempt 5 `00:06:56Z`; strict `true`; `cognee_team.py check` `CHECK_EXIT:0`. Post-recreate smoke2 `/sources/1/fr0007/smoke2-1794528421.md` (`FR0007_SMOKE2_1794528421`): remember `00:07:01Z` `HTTP:200` completed dataset `fr0007-smoke2-1794528421` (`502f7d6a-0a32-51d9-a1da-fbfbb52feeac`, run `8abb35d6-73fb-4b70-ad4f-fdb051b8ee36`, item `6fd3829b-a7f8-438c-a606-8d20ed70dbe6`); recall `00:07:16Z` returned `# Smoke2\nFR0007_SMOKE2_1794528421\n` with `source_uri=file:///sources/1/fr0007/smoke2-1794528421.md`; forget `00:07:17Z` success; host marker removed. No internal-read regressions observed.
- **Automated tests/lint (2026-11-12):** `PYTHONPATH=. uv run pytest -q cognee/tests/unit/infrastructure/files/test_local_path_safety.py cognee/tests/unit/tasks/ingestion/test_save_data_item_to_storage.py cognee/tests/unit/tasks/ingestion/test_cogneeignore.py cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py cognee/tests/unit/deploy/test_team_deployment.py cognee/tests/unit/deploy/test_cognee_team_checks.py cognee/tests/unit/deploy/test_cognee_ingest.py` → **167 passed, 1 skipped, 12 warnings**. `uv run ruff check` / `uv run ruff format --check` clean on touched Python files.

## Human decisions / actions (resolved 2026-11-13)

- ~~**Rebuild/redeploy image with FR-0007 code**~~ — completed: `docker build -t cognee-team:dev .` finished 2026-11-12T23:54Z from current checkout; team stack recreated with `COGNEE_STRICT_INGEST_PATHS=true`; health 200 and `cognee_team.py check` `CHECK_EXIT:0`.
- ~~Run and record AC1–AC3/G1–G3 (post-fix after rebuild), V13/V4, and ingest/cognify/recall/forget/container re-create smoke~~ — completed 2026-11-13 with evidence recorded above; all ACs verified.
- ~~Confirm no supported caller workflow must ingest by naming paths under `data/cache/repos` in strict mode~~ — **confirmed: no exception needed** (strict mode continues to deny caller-named managed-root paths).
- ~~Confirm divergence-register tag split~~ — **confirmed: gaps 1,3 `upstream-candidate`; gap 2 `proprietary`**.
- ~~Set final status/completion fields and move FR to archive~~ — completed: `status: implemented`, `completed_on: 2026-11-13`, completion evidence listed; moved to `work-orders/feature-request/archive/`.

## References

- `work-orders/feature-request/archive/FR-0004-projectmeta-local-service-compose-launcher-and-runbook.md` (D-5, V4/V13)
- `work-orders/feature-request/archive/FR-0003-cogneeignore-directory-ingestion-filter.md` (D4)
- `docs/divergence-register.md`
- `docs/guides/cognee-team-local-deployment.md`
- `cognee/infrastructure/files/utils/local_path_safety.py`
- `cognee/tasks/ingestion/save_data_item_to_storage.py`
- `cognee/tasks/ingestion/resolve_data_directories.py`
- `cognee/tasks/ingestion/ignore.py`
- `cognee/modules/ingestion/exceptions/exceptions.py`, `cognee/exceptions/exceptions.py`, `cognee/api/client.py`
- `cognee/api/v1/remember/routers/get_remember_router.py`, `cognee/api/v1/add/add.py`
- `distributed/deploy/team/docker-compose.yml`, `distributed/deploy/team/cognee_team.py`, `distributed/deploy/team/global.cogneeignore`, `scripts/cognee_ingest.py`
- Tests: `cognee/tests/unit/infrastructure/files/test_local_path_safety.py`, `cognee/tests/unit/tasks/ingestion/test_save_data_item_to_storage.py`, `cognee/tests/unit/tasks/ingestion/test_cogneeignore.py`, `cognee/tests/unit/deploy/test_team_deployment.py`, `cognee/tests/unit/deploy/test_cognee_team_checks.py`, `cognee/tests/unit/deploy/test_cognee_ingest.py`
- OWASP Top 10: A01 Broken Access Control, A04 Insecure Design, A05 Security Misconfiguration
- Graph/index evidence (2026-11-12): `codebase-memory-mcp` project `Users-johncastano-Documents-GIT-HOME-OPENSRC-cognee` (index ready); `trace_path` inbound on `get_allowed_local_file_roots`/`_resolve_local_file_uri`; repo search confirms no `COGNEE_STRICT_INGEST_PATHS` implementation/tests.
