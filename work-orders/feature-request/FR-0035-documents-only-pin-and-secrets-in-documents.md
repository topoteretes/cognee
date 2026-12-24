---
name: FR-0035-documents-only-pin-and-secrets-in-documents
primary: cognee/tasks/ingestion/resolve_data_directories.py
tests: cognee/tests/unit/modules/integrations/local_folder/test_listing_guards.py
skills: cognee-ingestion
status: draft
priority: High
sprint: Sprint-2026-Dec
assignee: John Castano
completed_on:
completion_evidence:
workstream_action_item_ref:
---

# Feature Request: Enforce documents-only ingestion, `.cogneeignore` compliance, and secret-free document files

**ID:** FR-0035
**Status:** Draft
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

- [x] With `COGNEE_DOCUMENTS_ONLY=true`, a local-folder preview of a repository root lists only document-extension files as ingestible; non-documents appear as `skipped` with reason `non-document`, and the preview completes `done` (no `listing_error`, no secret-scan block from out-of-scope code files). Evidence: `cognee/tasks/ingestion/resolve_data_directories.py:37-73,216-224`, `cognee/modules/integrations/local_folder/service.py:383-425`, and `test_documents_pin_limits_explicit_false_to_document_ceiling` / `test_documents_pin_defaults_source_to_prose_and_reports_skip_reason` in `test_listing_guards.py:114-137` (`226 passed` in the local-folder, cogneeignore, and strict-ingest suite).
- [ ] With the pin on and a source's `documents_only=true`, preview counts for `git-repository-prose` show new ≈ 1,380 prose files (md/mdx/html only), changed = hash-differing prose members, and zero `.py/.json/.ts/.tsx` files in any ingestible class.
- [x] With the pin on, `add()` of a directly named `.py` file, an upload named `*.py`, or a `DataItem` with a `.py` filename is refused with HTTP 400 before any dataset is created; extensionless text/bytes and `.pdf`/`.docx` inputs are still accepted. Evidence: `test_documents_pin_refuses_add_before_resolving_dataset`, `test_documents_pin_refuses_code_by_any_file_url`, `test_documents_pin_refuses_code_by_s3_key`, `test_documents_pin_filters_files_found_under_an_s3_folder`, `test_documents_pin_judges_the_s3_object_the_reader_opens`, `test_documents_pin_judges_the_file_a_symlink_points_at` and `test_documents_pin_allows_documents_extensionless_and_literal_text` in `test_strict_ingest_paths.py`. `http(s)://` inputs are outside this check: Cognee fetches them and stores them as HTML pages, and page addresses often look like file names (`/wiki/Node.js`).
- [ ] With the pin on, `update()` with a non-document replacement filename is refused (400); `cognify()` on already-ingested rows is unaffected. Evidence so far: `test_documents_pin_refuses_update_before_touching_the_document` in `test_strict_ingest_paths.py` covers the refusal; `cognify()` on existing non-document rows still needs a check.
- [x] With the pin on, `treat_as_repository`/codegraph repository ingestion is refused before dataset creation. Evidence: `cognee/tasks/ingestion/strict_ingest_preflight.py:129-140`, `cognee/api/v1/add/add.py:434-442`, and `test_documents_pin_refuses_codegraph_repositories` in `test_strict_ingest_paths.py:225-231`.
- [x] With the pin on and `COGNEE_INGEST_PREFLIGHT` unset or unloadable, server startup fails (refuses to start unscanned); with the pin off, startup and ingest behavior are unchanged from today. Evidence: `cognee/modules/integrations/local_folder/preflight.py:80-92` and `test_documents_pin_requires_gitleaks_preflight` in `test_preflight.py:73-83`; existing preflight and local-folder suites pass.
- [x] A new local-folder source created under the pin stores `documents_only=true` unless the caller explicitly set `false`; an explicit `false` still limits ingestion to the document ceiling. Evidence: `cognee/modules/integrations/local_folder/service.py:717-719`, `cognee/modules/integrations/local_folder/options.py:14-15,62-67`, and `test_documents_pin_limits_explicit_false_to_document_ceiling` / `test_documents_pin_defaults_source_to_prose_and_reports_skip_reason` in `test_listing_guards.py:114-137`.
- [x] A preview blocked by listing names the exact failing path in the run's `error_message`; a preview blocked by secret scan appends the first five `rule file:line` findings to `error_message`. Evidence: `listing_block_message` / `scan_block_message` in `cognee/modules/integrations/local_folder/service.py`, used by the listing block, the preview and apply scan blocks, and the single-member update scan block; `test_listing_error_blocks_preview_run`, `test_secret_scan_block_lists_first_five_findings` and `test_block_messages_without_details_and_with_os_filename` in `test_finalize_gaps.py`.
- [ ] Existing non-document rows ingested before the pin remain stored, queryable, and cognifiable (no retroactive deletion or cognify block); flipping a mixed source to `documents_only` still surfaces affected members as preview `missing` for human review before Apply.
- [ ] `scripts/audit_legacy_document_leaks.py` runs read-only against the team DB and source roots, emits a fingerprint-format findings report plus an unscannable-rows list, and modifies no Cognee or source data.
- [ ] Team compose sets `COGNEE_DOCUMENTS_ONLY=true` as a hard environment pin (not overridable via `.env`), and the rebuilt team stack passes `cognee_team.py` startup checks.
- [ ] All new unit tests pass together with the existing local-folder, cogneeignore, and add-path suites, and the pull request's `Architecture (enola)` CI job reports no new architecture violations. Locally, `uv run enola check --base origin/main` grades the branch only from a checkout named `cognee`; in a `git worktree` it exits 3 by design (see `AGENTS.md`, Architecture checks), so the CI report is the evidence.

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
2. Mount the narrowed third slot: keep the existing `--source` values in the same order and add `--source ~/Documents/GIT-HOME/ProjectMeta/repos` as the third, before `git-repository-prose` exists. Create the dataset under the pin, then `uv run --with keyring scripts/cognee_ingest.py source add --root /sources/3/OPENSRC/cognee --dataset-id <uuid> --documents-only --exclude ".claude/"`. Run Preview and confirm only md/mdx/html files are ingestible, with zero code/config files in any ingestible class. (On a host that already has `git-repository-prose`, PATCH it to `documents_only=true` instead and review `missing` against the exports.)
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
| Which rule matched the 24 still-existing `missing` prose files (global vs root `.cogneeignore` secret-name patterns)? | [unresolved] — implementation must identify the matching rule per file before the remediation Apply; files are listed in the preview exports |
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
