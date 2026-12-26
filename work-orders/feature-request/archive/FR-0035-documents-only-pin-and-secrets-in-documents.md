---
name: FR-0035-documents-only-pin-and-secrets-in-documents
primary: cognee/tasks/ingestion/resolve_data_directories.py
tests: cognee/tests/unit/modules/integrations/local_folder/test_listing_guards.py
skills: cognee-ingestion
status: Implemented
priority: High
sprint: Sprint-2026-Dec
assignee: John Castano
completed_on: 2026-12-25
completion_evidence: "All 12 acceptance criteria met. 2026-12-25, team stack, image sha256:2fb547ccc84b: the first preview of a new dataset listed 239 documents and no code file; after Apply and one edit, the next preview listed only that document as changed."
workstream_action_item_ref:
---

# Feature Request: Enforce documents-only ingestion, `.cogneeignore` compliance, and secret-free document files

**ID:** FR-0035
**Status:** Implemented
**Priority:** High
**Raised by:** John Castano
**Date:** 2026-12-22
**Target milestone:** Q1-2027
**Sprint:** Sprint-2026-Dec
**Assignee:** John Castano

---

## Problem

Cognee is this fork's document knowledge graph; codebase structure belongs to
Codebase Memory. But nothing enforces "documents only" today —
`documents_only` is an opt-in flag defaulting to `False` at every entry point
(local-folder sources, `scripts/cognee_ingest.py`, the `add()` API, the CLI),
and direct file/upload inputs have no type filter at all. Live evidence on the
team stack, dataset `git-repository-prose` (all 5,756 existing members are
md/mdx prose, ingested from `git pull` updates under `/sources/3`): after
fixing fail-closed symlink blockers in the listing, a preview finally
classified drift as **new 47,387 / changed 736 / unchanged 4,847 /
missing 173** — of the "new" files only 1,380 are prose; the other 46,007 are
repo code and config (`.py` 19,911, `.json` 4,150, `.ts/.tsx` 5,406, …)
that a documents-only graph must never ingest. The preview then ended
`blocked` by the secret scan (7 gitleaks findings, all in KiroCrew test `.py`
files that are in scope only because `documents_only` is false), leaving
`requires_preview` set so Apply is refused and the 736 genuinely changed
documents cannot be re-processed. Two further gaps compound this:
`.cogneeignore` secret rules match file *names* only, so a pasted API key
inside a `.md` file is caught solely by the gitleaks preflight hook — which
is opt-in by environment variable and silently passes everything unscanned
when unset; and members ingested before the hook existed are never
re-scanned (previews scan only new+changed staged files). The measurable
cost of not doing this: the flagship prose dataset cannot be updated,
operators cannot tell a blocked preview's cause from the UI, and any
deployment misconfiguration quietly reopens both code ingestion and
unscanned secret ingestion.

---

## Proposed Solution

Add a server-side deployment pin, `COGNEE_DOCUMENTS_ONLY=true`, hard-set in
the team deployment (following the existing `COGNEE_STRICT_INGEST_PATHS` /
`COGNEE_INGEST_PREFLIGHT` pin pattern in `distributed/deploy/team/`). When
the pin is on, Cognee ingestion is restricted to document file types:
directory listings skip non-documents with a reported skip reason, direct
named file/upload/`DataItem` inputs and `update()` replacements with
non-document extensions are refused whole-request (400) before any dataset
is created, extensionless text/bytes remain allowed as documents, and
codegraph repository ingestion is refused (that is Codebase Memory's job).
The pin defines the document *ceiling* — regressing nothing for PDF/DOCX
datasets — while the existing per-source `documents_only` option remains the
stricter prose subset `{md, mdx, html}` for repository sources; new folder
sources default to prose-only under the pin unless explicitly opted out.
The pin also makes the gitleaks preflight hook mandatory at startup
(fail-closed, extending the existing FR-0032 P2 validation), so
secret-bearing document files cannot be ingested unscanned on this
deployment. Existing ingested rows are grandfathered (stored, queryable,
cognifiable; the pin gates only new ingestion and updates), blocked-run
errors surface the exact blocker path and scan findings, and a one-time
read-only audit rescans legacy document originals so historical secret
exposure is dispositioned finding-by-finding by a human. The standard
`.cogneeignore` template is unchanged; site-specific patterns stay
operator-owned in each source root.

---

## User Stories

- As a **Cognee operator**, I want **the team deployment pinned to documents-only ingestion** so that **code/config/binary files in git repos can never enter the document graph or block its previews**.
- As a **dataset owner**, I want **preview/review exports and counts that show exactly which prose files are new/changed/missing before Apply** so that **pulled documentation updates are re-processed deliberately, never blindly**.
- As a **security reviewer**, I want **every ingested document content-scanned for secrets, fail-closed at startup if scanning is not configured** so that **a misconfigured deployment cannot silently store credentials from `.md` files**.
- As a **Cognee operator**, I want **blocked preview runs to name the exact path or finding that blocked them** so that **I can fix the root `.cogneeignore` or disposition the finding without database archaeology**.

---

## Acceptance Criteria

Checked on 2026-12-25 against `main` at `e22bd82ac`. "Live" means a throwaway team stack built
from that code, removed afterwards: rows were first ingested with the pin off, then the stack was
recreated over the same volumes with the pin on. Test counts are from runs on macOS the same day.
All criteria are met as of 2026-12-25.

- [x] With `COGNEE_DOCUMENTS_ONLY=true`, a local-folder preview of a repository root lists only document-extension files as ingestible; non-documents appear as `skipped` with reason `non-document`, and the preview completes `done` (no `listing_error`, no secret-scan block from out-of-scope code files).
      **Evidence:** `cognee/tasks/ingestion/resolve_data_directories.py:37,62-104`, `cognee/modules/integrations/local_folder/service.py:396-470`, and `cognee/tests/unit/modules/integrations/local_folder/test_listing_guards.py:115` (`test_documents_pin_limits_explicit_false_to_document_ceiling`) and `:156` (`test_documents_pin_defaults_source_to_prose_and_reports_skip_reason`). Live: a preview of this repository's checkout listed only document extensions as new. It ended `blocked`, by two secret-scan findings in documents that are in scope, not by a code file.
- [x] With the pin on and `documents_only=true`, the first preview of a new dataset lists only md/mdx/html as new; after Apply and an edit to one document, the next preview lists it as changed; no code or configuration file is in any ingestible class.
      **Evidence:** live on 2026-12-25, new dataset `git-repository-prose` for this repository's checkout, `.claude/` excluded, image `sha256:2fb547ccc84b`. First preview: 239 new (`.md` 236, `.mdx` 1, `.html` 2), 0 findings. After Apply (239 of 239 in both pipelines) and an edit to one document, the next preview listed that document as the only `changed` file, 238 unchanged, 0 new, 0 missing. No code or configuration file was in an ingestible class in either preview; 5,695 files were skipped as `documents-only`. The second Apply updated 1 document, with 0 pending. Amended on 2026-12-25: the criterion asked for about 1,380 new files and a "changed" set from the databases before FR-0036, which are not imported.
- [x] With the pin on, `add()` of a directly named `.py` file, an upload named `*.py`, or a `DataItem` with a `.py` filename is refused with HTTP 400 before any dataset is created; extensionless text/bytes and `.pdf`/`.docx` inputs are still accepted. `http(s)://` inputs are outside this check: Cognee fetches them and stores them as HTML pages, and page addresses often look like file names (`/wiki/Node.js`).
      **Evidence:** `cognee/tasks/ingestion/strict_ingest_preflight.py:106`, and in `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py`: `test_documents_pin_refuses_named_and_uploaded_code` (`:215`), `..._code_by_any_file_url` (`:300`), `..._code_by_path_when_not_strict` (`:576`), `..._code_by_s3_key` (`:585`), `..._add_before_resolving_dataset` (`:740`). Live: a `.py` upload returned 400 and created no dataset.
- [x] With the pin on, `update()` with a non-document replacement filename is refused (400); `cognify()` on already-ingested rows is unaffected.
      **Evidence:** `cognee/api/v1/update/update.py:36-45` and `test_strict_ingest_paths.py:760` (`test_documents_pin_refuses_update_before_touching_the_document`). Live: `PATCH /api/v1/update` with a `.py` replacement returned 400. A `.py` upload ingested with the pin off and never cognified was then cognified with the pin on: the run completed and built its code graph (`CodeRepository`, `CodeModule`). Code rows take the code route (`cognee/modules/cognify/routing.py:37`), which makes no text chunks.
- [x] With the pin on, `treat_as_repository`/codegraph repository ingestion is refused before dataset creation.
      **Evidence:** `cognee/api/v1/add/add.py:431-442`, `cognee/tasks/ingestion/strict_ingest_preflight.py:131-139`, and `test_strict_ingest_paths.py:619` (`test_documents_pin_refuses_codegraph_repositories`) and `:916` (`test_documents_pin_refuses_a_code_graph_only_add`).
- [x] With the pin on and `COGNEE_INGEST_PREFLIGHT` unset or unloadable, server startup fails (refuses to start unscanned); with the pin off, startup and ingest behavior are unchanged from today.
      **Evidence:** `cognee/modules/integrations/local_folder/preflight.py:80-92` and `cognee/tests/unit/modules/integrations/local_folder/test_preflight.py:80` (`test_documents_pin_requires_gitleaks_preflight`). Live: with the variable empty, the API logged `COGNEE_DOCUMENTS_ONLY=true requires COGNEE_INGEST_PREFLIGHT=gitleaks; refusing to start unscanned` and did not become healthy.
- [x] A new local-folder source created under the pin stores `documents_only=true` unless the caller explicitly set `false`; an explicit `false` still limits ingestion to the document ceiling.
      **Evidence:** `cognee/modules/integrations/local_folder/service.py:752` (default) and `cognee/modules/integrations/local_folder/options.py:64-66`; `test_listing_guards.py:115,156`; and through the HTTP routes, `test_finalize_gaps.py:880` (`test_create_route_applies_the_documents_only_default`) and `:892` (`test_edit_route_keeps_documents_only_when_it_is_omitted`). Fixed in commit `5ecee5401`, merged to `main` in pull request #5 and present in the image `cognee-team:dev` built on 2026-12-25 (`options.py` has the same SHA-256 in both). Before the fix, a request that carried `options` without `documents_only` (as `scripts/cognee_ingest.py source add` always does) stored `false`; no code file was ever listed. Sources already stored with `false` keep it.
- [x] A preview blocked by listing names the exact failing path in the run's `error_message`; a preview blocked by secret scan appends the first five `rule file:line` findings to `error_message`.
      **Evidence:** `scan_block_message` and `listing_block_message` (`cognee/modules/integrations/local_folder/service.py:87,98`), and in `cognee/tests/unit/modules/integrations/local_folder/test_finalize_gaps.py`: `:299`, `:322`, `:344`. Live: the blocked preview's error named each finding's rule, file and line.
- [x] Existing non-document rows ingested before the pin remain stored, queryable, and cognifiable (no retroactive deletion or cognify block); flipping a mixed source to `documents_only` still surfaces affected members as preview `missing` for human review before Apply.
      **Evidence:** live: with the pin on, rows from `.py` and `.json` files were still listed, a `CHUNKS` search returned the content of the `.py` row, and cognify ran (see the `update()` criterion). After the source was flipped to `documents_only`, the preview classified `data.json` and `tool.py` as `missing` with a planned forget and `not_run`; all rows remained.
- [x] `scripts/audit_legacy_document_leaks.py` runs read-only against the team DB and source roots, emits a fingerprint-format findings report plus an unscannable-rows list, and modifies no Cognee or source data.
      **Evidence:** the database is opened with `mode=ro` (`scripts/audit_legacy_document_leaks.py:222`); `cognee/tests/unit/deploy/test_audit_legacy_document_leaks.py:137,196,291`. Live, against the database from before FR-0036: 471 files scanned, 4 findings, 0 unscannable, report mode 0600. The findings are two test fixtures in archived work orders, each seen in the original and the stored copy. The database and documents were not modified; SQLite created its `-shm` file and an empty `-wal` file beside the database.
- [x] Team compose sets `COGNEE_DOCUMENTS_ONLY=true` as a hard environment pin (not overridable via `.env`), and the rebuilt team stack passes `cognee_team.py` startup checks.
      **Evidence:** `distributed/deploy/team/docker-compose.yml:18,23` (literal values) and `distributed/deploy/team/cognee_team.py:476` (`check` requires it). `docker compose config` with `COGNEE_DOCUMENTS_ONLY=false` in the environment still rendered `"true"`. The rebuilt `cognee-team` stack reports `true`, and `check` exits 0.
- [x] All new unit tests pass together with the existing local-folder, cogneeignore, and add-path suites, and the pull request's `Architecture (enola)` CI job reports no new architecture violations. Locally, `uv run enola check --base origin/main` grades the branch only from a checkout named `cognee`; in a `git worktree` it exits 3 by design (see `AGENTS.md`, Architecture checks), so the CI report is the evidence.
      **Evidence:** local-folder, ingestion (with cogneeignore) and deployment suites: 1,180 passed, 2 skipped. Add, remember and update tests: 161 passed. The `Architecture (enola)` reports on pull requests #2, #3, #5 and #6 all read `PASS — no structural regression`, `law: 4 rules · no breaches`.

---

## Scope

### In scope

- `COGNEE_DOCUMENTS_ONLY` pin: env helper, `DOCUMENT_EXTENSIONS` ceiling, listing enforcement, direct-add/`update()`/codegraph refusal seams, startup coupling to the gitleaks hook.
- Per-source prose subset semantics under the pin, including new-source default and `cognee_ingest.py` flag default.
- Blocked-run message surfacing (listing path, secret-scan finding details) in `local_folder/service.py`.
- Team deployment pins in `distributed/deploy/team/docker-compose.yml` (and `cognee_team.py` env handling if required) plus runtime-configuration documentation.
- `scripts/audit_legacy_document_leaks.py`: read-only legacy scan in reviewed-fingerprint format, reusable as the quarterly fingerprint-prune audit runner.
- Single remediation cycle for dataset `git-repository-prose`: rebuild team image, flip the source to `documents_only=true`, preview, review exports, disposition findings and the still-existing `missing` files, Apply, verify.
- ADR recording the pin-vs-upstream-default decision.

### Out of scope

- Changing upstream public defaults (`add()` signature, CLI flags) when the pin is off.
- Changes to the standard `.cogneeignore` template (`DEFAULT_COGNEEIGNORE_TEXT`) or built-in patterns; site-specific patterns remain operator-owned per source root.
- Retroactive deletion, quarantine, or cognify-blocking of already-ingested non-document rows.
- Fingerprint format change (content-hash binding) — recorded as accepted residual risk and future hardening; quarterly prune audit instead.
- Wizard/UI toggle for `documents_only` (server default under the pin suffices; backlog item).
- Any change to Codebase Memory or codegraph ingestion itself, beyond refusing it under the pin in Cognee.

---

## Affected Components

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `cognee/tasks/ingestion/resolve_data_directories.py` | Modify | `DOCUMENT_EXTENSIONS` ceiling beside `REPOSITORY_PROSE_EXTENSIONS`; pin helper mirroring `is_strict_ingest_paths_enabled()`; listing filter + `non-document` skip reason |
| `cognee/api/v1/add/add.py` | Modify | Refuse named non-document inputs (and codegraph repo ingest) under pin at the existing pre-dataset `preflight_strict_ingest` seam |
| `cognee/api/v1/update/update.py` | Modify | Refuse non-document replacement filenames under pin |
| `cognee/modules/integrations/local_folder/preflight.py` | Modify | Startup validation: pin on requires a loadable gitleaks hook |
| `cognee/modules/integrations/local_folder/service.py` | Modify | Listing effective filter under pin; `create_source` prose default under pin; blocked-run messages include listing path / scan details |
| `cognee/modules/integrations/local_folder/options.py` | Modify | Distinguish unset vs explicit `documents_only=false` for the pin default |
| `distributed/deploy/team/docker-compose.yml` | Modify | Hard pin `COGNEE_DOCUMENTS_ONLY: "true"` beside existing strict/preflight pins |
| `distributed/deploy/team/cognee_team.py` (team env handling) | Modify if required | Mirror existing strict-ingest env handling; verify no `.env` weakening path |
| `scripts/cognee_ingest.py` | Modify | `--documents-only` / `--no-documents-only` is tri-state; omitted leaves the server default |
| `scripts/audit_legacy_document_leaks.py` | New | Read-only legacy audit; stdlib-only, loads shared `gitleaks_allowlist` by path like `cognee_ingest.py`, reads team sqlite read-only |
| `cognee/tests/unit/modules/integrations/local_folder/test_listing_guards.py` | Modify | Pin × `documents_only` listing matrix, skip reasons, blocked-message assertions |
| `cognee/tests/unit/tasks/ingestion/test_cogneeignore.py` | Modify | Regression suite for listing changes |
| `docs/runtime-configuration.md`, team deployment guide | Modify | Document pin, hook coupling, operator `.cogneeignore` guidance for symlink blockers |
| `docs/adr/` | New | ADR: deployment pin vs upstream default change |

---

## Architecture Notes

- **Data flow:** no new pipeline stages. Enforcement sits at existing seams — directory resolution/listing (skip+report), the pre-dataset strict-ingest preflight in `add()` (refuse whole request), `update()` preflight, and startup validation. `cognify()` is intentionally ungated.
- **New config:** one environment variable, `COGNEE_DOCUMENTS_ONLY`, following the existing `COGNEE_STRICT_INGEST_PATHS` / `COGNEE_INGEST_PREFLIGHT` team-pin pattern. Absent/false = today's upstream behavior exactly.
- **Public API impact:** none when the pin is off. When on, behavior changes are deliberate refusals (400) for named non-document inputs previously accepted, and codegraph repository ingestion. No signature changes.
- **Dependencies:** none new. Gitleaks binary is already pinned (8.30.1) and fail-closed validated by the existing hook.
- **ADR:** yes — deployment-pin vs fork-wide default flip is a significant, hard-to-reverse decision; record in `docs/adr/` during implementation.
- **Performance:** prose/document listings hash far fewer bytes than full-tree listings (current `git-repository-prose` preview: ~24 min wall for full listing+hash vs. prose-only subset); legacy audit is batch/offline by design.

---

## Security Considerations

- **Secrets in document content (primary risk):** filename-based `.cogneeignore` secret patterns cannot see a key pasted into an `.md`. The pin couples to the mandatory gitleaks hook so this deployment cannot ingest unscanned; scan failures, invalid reviewed-fingerprint files, and unreviewed findings all fail closed (existing FR-0032 P2 behavior, preserved).
- **Known gap, binary documents:** gitleaks does not read text inside compressed formats. A token in a `.docx` is not detected by the ingest scan, while the same token in a `.md` is (checked 2026-12-24 with gitleaks on a generated token). The pin therefore guarantees that a scan ran, not that PDF and Office text was readable to it. Closing this needs a scan of the loader's extracted text and is a separate change to the FR-0032 hook. The legacy audit covers it by scanning the stored text copy and lists any other binary file as `unscannable`.
- **Reviewed fingerprints:** bind `host_file:rule:line` only, in a mode-0600 read-only-mounted file, each entry requiring a `# reviewed YYYY-MM-DD reviewer: reason` comment. Accepted residual risk: replacing content at the same line keeps the fingerprint valid; mitigated by git-tracked source diffs and the quarterly prune audit. Upload findings have no host fingerprint and can never be allowlisted (existing behavior).
- **Error surfacing:** blocked-run messages add local source paths and redacted `rule file:line` details. These paths are already exposed to the operator via source views/browse/run-file lists; secret values remain `REDACTED` in reports.
- **Input handling:** extension checks use the caller-supplied filename only to *refuse* non-documents; they add no new file-system access patterns (strict-ingest path screening unchanged). Extensionless inputs are treated as documents, consistent with `remember()` text semantics.
- **No new dependencies, no outbound requests, no auth changes.**

---

## Testing Requirements

### Unit tests

- Listing matrix: pin on/off × `documents_only` on/off — ingestible set and `non-document`/`documents-only` skip reasons; symlinked document files still governed by the FR-0032 fail-closed rules plus ignored-symlink handling.
- `add()` seam: named `.py` file/upload/`DataItem` refused (400, no dataset created) under pin; `.pdf`, `.docx`, extensionless bytes, and literal text accepted; `treat_as_repository` refused under pin.
- `update()`: non-document replacement refused under pin; document replacement accepted.
- Startup validation: pin on + hook unset/unloadable raises; pin on + gitleaks present starts; pin off + hook unset starts (unchanged).
- Source creation: pin on defaults `documents_only=true`; explicit `false` preserved and still ceiling-limited; pin off default unchanged.
- Blocked-run messages: listing block includes the failing path; secret-scan block includes finding details; behavior otherwise unchanged (still blocked).
- `cognee_ingest.py` argparse is tri-state and ignores the caller's shell: no flag sends nothing (server default: prose under the pin; on `edit`, the stored value), `--documents-only` sends `true`, `--no-documents-only` sends `false` (the document ceiling); no `--no-no-documents-only` alias exists.
- Plain one-line text with a period (`Version 1.2 shipped`, `Dr. Smith approved`) is accepted under the pin by `add()`, `remember()` and `update()`; only path-shaped strings and strings that resolve to a file are checked against the ceiling.
- Folder listings (source listing and directory walk) need a real document extension under the pin; extensionless files (`Makefile`, `LICENSE`) are skipped as `non-document`. Direct text/bytes inputs stay accepted when extensionless.

### Integration tests

- Local-folder preview on a temp tree mixing prose, code, and a secret-bearing `.md`: with pin on + `documents_only=true`, preview classifies only prose, blocks on the planted secret with findings in `error_message`, and applies nothing.
- Same tree with the finding added to the reviewed-fingerprints file (valid review header, mode 0600): preview completes `done`.
- Existing suites green: `test_listing_guards.py`, `test_cogneeignore.py`, full `local_folder` unit suite, add-path tests.

### Manual verification steps

1. Rebuild the team image and run `cognee_team.py up`; confirm startup checks pass with both pins set, and that unsetting the gitleaks env (test only) makes startup refuse.
2. Mount the narrowed third slot: keep the existing `--source` values in the same order and add `--source ~/GIT-HOME/ProjectMeta/repos` as the third, before `git-repository-prose` exists. Create the dataset under the pin, then `uv run --with keyring scripts/cognee_ingest.py source add --root /sources/3/OPENSRC/cognee --dataset-id <uuid> --documents-only --exclude ".claude/"`. Run Preview and confirm only md/mdx/html files are ingestible, with zero code/config files in any ingestible class. (On a host that already has `git-repository-prose`, PATCH it to `documents_only=true` instead and review `missing` against the exports.)
3. Review `changed`/`new-prose`/`missing-still-exists` exports; disposition any prose scan findings (reviewed fingerprint or forget-and-exclude); then Apply and confirm applied counts and that changed documents re-cognified.
4. Run `scripts/audit_legacy_document_leaks.py` with the same slot host paths as `up`, for example:
   `uv run python scripts/audit_legacy_document_leaks.py --db ~/.cognee/<env-name>/system/databases/cognee_db --slot 1=<slot-1-host> --slot 2=<slot-2-host> --storage-root ~/.cognee/<env-name> --reviewed ~/.cognee/<env-name>/gitleaks.ignore --report ~/cognee-audit/legacy-report.json`.
   Confirm it is read-only (no DB/source writes), its findings are `host_file:rule:line` fingerprints, both the original and the stored copy of each row were scanned, every row or binary file it could not scan is listed under `unscannable`, and every unreviewed finding gets a recorded disposition. Exit 0 means every finding is reviewed and nothing was unscannable; 1 means work remains; 2 is an input error.
5. Confirm a direct `.py` add against the rebuilt stack is refused with 400 and creates no dataset.
6. Confirm plain dotted text is still accepted under the pin: `remember` or `add` the text `Version 1.2 shipped` and get 200, not 400.

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| Final `DOCUMENT_EXTENSIONS` list vs. docling's full format map (images for OCR, etc.)? | Ceiling as listed in Proposed Solution; media extensions (png/jpg/mp3/mp4) excluded — confirm at implementation against registered document loaders |
| ~~Which rule matched the 24 still-existing `missing` prose files (global vs root `.cogneeignore` secret-name patterns)?~~ | Closed 2026-12-25, not needed: the files belonged to the dataset in the databases from before FR-0036, which are not imported |
| Does `cognee_team.py` env handling need a mirror change for the new pin, or is the compose hard-pin sufficient? | Compose hard-pin likely sufficient (mirrors `COGNEE_STRICT_INGEST_PATHS`); verify during implementation |
| Exact seam for `update()` refusal (preflight vs resolver)? | Best guess: `update.py` preflight, mirroring `add.py`; confirm during implementation |

---

## References

- FR-0011 — git repository markdown ingestion and ignore rules on code projects (prose-ingestion precedent)
- FR-0033 — required `.cogneeignore` reconciliation for folder ingestion (FR-0033 gate, template, restore flow)
- `cognee/modules/integrations/local_folder/service.py` — source lifecycle, listing, drift classification, blocked-run handling
- `cognee/modules/integrations/local_folder/preflight.py` / `gitleaks_preflight.py` / `gitleaks_allowlist.py` — FR-0032 P2 secret-scan hook and reviewed fingerprints
- `cognee/tasks/ingestion/resolve_data_directories.py` — `REPOSITORY_PROSE_EXTENSIONS`, fail-closed listing, direct-file deny rules
- `cognee/tasks/ingestion/ignore.py` — `CogneeIgnore` layers, built-in patterns, standard template
- `distributed/deploy/team/docker-compose.yml` — team pins (`COGNEE_STRICT_INGEST_PATHS`, `COGNEE_INGEST_PREFLIGHT=gitleaks`)
- `scripts/cognee_ingest.py` — fork ingest script, shared gitleaks allowlist loading, `--documents-only` flag
- Preview evidence 2026-12-22 (team stack, dataset `git-repository-prose`): new 47,387 (1,380 prose) / changed 736 / unchanged 4,847 / missing 173; secret-scan block, 7 findings in KiroCrew test `.py` files; per-file exports were generated under `preview-review/` during planning and removed from the repository because they list local paths
