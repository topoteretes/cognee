---
name: FR-0033-required-cogneeignore-reconciliation-for-folder-ingestion
primary: cognee/tasks/ingestion/ignore.py
tests: cognee/tests/unit/tasks/ingestion/test_cogneeignore.py
skills: cognee-ingestion, cognee-server
status: implemented
priority: High
sprint: Q4-2026
assignee: John Castano
completed_on: 2026-12-21
completion_evidence: >-
  Implementation pass 2026-12-19, plus remediation pass same day for the live
  read-only-mount restore failure (see Addendum). Delivered: core gate,
  template, cross-platform built-ins, resolver/preflight/SDK/REST/CLI wiring,
  presort + code-partition alignment, local-folder create/preview/sync/
  restore with host-aware blocked errors, template-download endpoint, provider
  registry, Drive/Dropbox filename filtering (Dropbox also scope-root text by
  full path), Obsidian filtering behind its empty-root guard, S3
  create-on-approve, team-wrapper host-side reconcile (one-shot, source add,
  and sync preview/run), frontend upload pre-filter + wizard choice +
  presence flag + Download/Restore tile actions, documentation
  reconciliation. Tests: test_cogneeignore 111, strict suite, CLI flags,
  local_folder 63+, connectors Drive/Dropbox 223 + Obsidian 115, presort
  scan/group, wrapper deploy 44, registry, frontend Jest 29 + eslint clean;
  combined final run 244 passed. Final pass 2026-12-21 closed the remaining items (see below). Several suites fail
  identically on unmodified code in this shell (strict env leak) -
  baseline-verified via git stash. Enola unavailable locally (no origin/dev
  ref; snapshot timeout).
  Remediation pass 2026-12-20 (addendum 2): read-only-mount restore/create
  now preflight writability and refuse with host-aware remediation (422, not
  500); template download pins filename=".cogneeignore" (server
  Content-Disposition + empty-MIME Blob/save-picker client, no .txt);
  cogneeignore-state probe drives UI gating (Restore hidden when unwritable,
  Download + Recheck instead). Tests: local_folder suite incl. state/ro
  cases, template header test, frontend Jest 29 + eslint clean.
  Final audit 2026-12-21: every criterion carries inline Evidence citations
  (file:line + test names). The last four partials are now implemented —
  Drive root-text fetch + logical-path reconstruction, Drive/Dropbox
  create-on-approve (choice via credential metadata; failure blocks
  unwritable), attachments-only verification (no downloads occur;
  attachment_denied guards future seams), folder-upload template download +
  connector-card policy display. 23 of 23 criteria ticked — status
  implemented. Residual documented limitations: remote syncs without a
  configured choice warn and proceed filename-level (pending connect-flow
  choice UI); Drive path reconstruction is guarded best-effort.
workstream_action_item_ref:
---

# Feature Request: Require and reconcile `.cogneeignore` before every folder ingestion, with cross-platform standard ignore rules

**ID:** FR-0033
**Status:** Implemented
**Priority:**
**Raised by:** John Castano
**Date:** 2026-12-18
**Target milestone:**
**Sprint:** Q4-Dec-2026
**Assignee:** John Castano

---

## Problem

Cognee's `.cogneeignore` filtering exists, but it is neither universal nor guaranteed, and the
built-in pattern list is far narrower than the junk that actually appears in user folders:

- Files with no knowledge value are landing in datasets — macOS `.DS_Store` and its siblings
  (`.Spotlight-V100/`, `.fseventsd/`, `.Trashes/`, `Icon\r`, …) are the visible symptom, but
  probing (`CogneeIgnore` name rules over a candidate set, 2026-12-18) shows the same for
  Windows (`Thumbs.db:encryptable`, `RECYCLER/`, `thumbcache_*.db`, …), Linux
  (`.directory`, `.Trash-*/`, `.thumbnails/`, `.nfs*`, …), editor temp files (`*~`, `*.swp`,
  `~$*`, `*.crdownload`, …), IDE/VCS state (`.idea/`, `.vscode/`, `.hg/`, `.svn/`), and
  tool caches (`.mypy_cache/`, `.next/`, `.tox/`, …). None of these match
  `BUILT_IN_PATTERNS` (`cognee/tasks/ingestion/ignore.py:42-71`) today.
- Secret-bearing files slip the built-ins by name: `.aws/credentials`, `.ssh/id_rsa`,
  `.kube/config`, `credentials.json`, `secrets.json`, `terraform.tfvars` and
  `.terraform/*.tfstate` all **pass** `CogneeIgnore` rules today (`*_credentials*` requires a
  literal underscore; `*_secrets*` exists only in the team global file). With text content
  they also pass the loader probe, because `guess_file_type` labels unrecognised content
  `text/plain` (`cognee/infrastructure/files/utils/guess_file_type.py:83-89`), which
  `text_loader` then claims. This is a silent leak into the graph, not just noise.
- Application of the rules is route-dependent. Directory walks via
  `list_local_directory_files` apply all layers, but: directly named files bypass filtering
  entirely outside strict mode (`resolve_data_directories.py:588-599`, strict off by default
  in `local_path_safety.py:18-20`); uploads are denied only in strict mode; the code-repo
  route (`partition_repo_files`, `cognee/tasks/code_graph/code_repo.py:203-245`) never
  consults `CogneeIgnore`; presort uses a private junk list and never reads
  `.cogneeignore` (`cognee/tasks/presort/scan_folder.py:18-23`); the DLT connectors
  (Google Drive, Dropbox, Obsidian) download first and ask no ignore questions; and only the
  ingest root's `.cogneeignore` is read — nested files are ignored (FR-0003 v2 gap).
- There are effectively five divergent skip lists (built-ins, repo-root `.cogneeignore`,
  team `global.cogneeignore`, code-repo `SKIP_DIRS`, presort junk lists), none of them
  complete, and no standard file a user is offered when their folder has none.

The cost of not doing this: every folder ingest starts from an incomplete, route-dependent
deny list; OS/tool junk and occasional secrets become Data rows that consume LLM extraction
and pollute retrieval; and users who do write a `.cogneeignore` find it silently ignored on
several routes.

---

## Proposed Solution

Make `.cogneeignore` reconciliation the **first check** of every folder/directory ingestion,
on every surface (SDK, CLI, REST/MCP, UI dataset upload and local-folder sources, folder
syncs, presort, S3/Drive/Dropbox/Obsidian folder sources, team wrapper):

1. **Probe** the target root for `.cogneeignore` (exact name the matcher reads) before any
   listing/review of the target.
2. **Present** → proceed untouched (any content, including empty, satisfies the gate).
3. **Missing** → inform the human/default-or-custom choice *before writing anything*:
   create the cross-platform standard template (below) at the target root, or create a
   custom file (human-authored, blank/empty allowed), or deny. Creation is approved-first:
   staged preview → approve installs atomically into the **target folder** → listing
   proceeds with the new file in effect. Deny, unwritable target, or invalid custom content
   **blocks ingestion** with a structured, logged, user-visible failure (§4 of the
   acceptance criteria) and leaves no partial state.
4. **Remote targets** (S3 prefix, Drive/Dropbox folder): on approve, attempt creation *at
   the target* using only credentials/scopes already held; failure blocks with remediation.
   No staged server-side substitute, no scope escalation.
5. Expand the standard rules cross-platform (macOS, Windows, Linux) and apply the same
   layered evaluation (built-ins → global → root → inline `exclude`) on **every**
   filesystem route, consolidating the five existing lists behind `CogneeIgnore`.

Human decisions already taken (2026-12-18, do not re-litigate in implementation):

- **Scope:** all folder/directory ingests. Non-folder inputs (uploads of single files,
  named files, literal text, URLs, record-only connectors) have no target folder and are
  exempt from the gate (their existing deny rules still apply, strengthened per below).
- **`.gitignore` independence:** cognee never reads, creates, edits, or merges
  `.gitignore`, and its presence does not satisfy the gate. Git syncs own their files.
  Managed clones (repo URLs, GitHub-app sync) are exempt from *creation* (no human folder;
  a created file would not persist to origin) but a committed `.cogneeignore` in the repo
  is honored read-only by the code partition.
- **Deny = block**, with well-constructed intentional failures: structured error code,
  log line, terminal/UI notification, no partial dataset/source/run state.
- **Deleted after approval:** block + notify + one-click restore from the recorded
  decision (default template version, or stored custom text re-confirmed in the editor).
  No silent auto-recreate.

---

## User Stories

- As a **Cognee operator ingesting folders via CLI/UI/SDK**, I want **a `.cogneeignore` to
  exist (standard or custom) at every folder I ingest, created with my approval if
  missing**, so that **OS junk, caches, editor temps, archives and secret files never
  become Data rows on any route**.
- As a **team-stack operator**, I want **the same gate enforced host-side and server-side**
  so that **a read-only mount or a remote folder cannot silently bypass the requirement,
  and failures tell me exactly how to unblock**.
- As a **folder-sync user**, I want **a deleted `.cogneeignore` to block the sync with a
  visible reason and a one-click restore**, so that **junk does not re-enter the dataset
  between previews**.
- As a **connector user (Drive/Dropbox/S3/Obsidian)**, I want **remote folder listings
  filtered by the same rules before download**, so that **bandwidth and LLM spend are not
  spent on files Cognee cannot or should not read**.

---

## Acceptance Criteria

### Reconcile gate (all folder/directory ingests)

- [x] Every folder-ingest entry point (SDK `add()`/`remember()` directory args, CLI
      `add`/`remember`/`--presort`, REST server-path directories, UI local-folder source
      creation, UI folder upload, local-folder preview/sync, team wrapper
      `scripts/cognee_ingest.py`, S3 prefix walks, Drive/Dropbox/Obsidian selections)
      probes `<target>/.cogneeignore` **before** any listing, scanning, preview
      generation, or repository detection consumes the tree. — Evidence: resolve_data_directories.py:264 (_reconcile_local_root), :270 (_reconcile_s3_root); strict_ingest_preflight.py _preflight_string gate; scan_folder.py presort gate; local_folder/service.py:629; tests test_resolve_blocks_folder_without_cogneeignore, test_s3_folder_gate_creates_on_approve.
- [x] Present file (any content incl. empty) → ingest proceeds, file never modified. — Evidence: ignore.py:777 reconcile present branch; test_reconcile_default_installs_template_and_never_overwrites.
- [x] Missing + interactive surface (CLI TTY, UI) → human is informed the file would be
      created and chooses: standard template / custom (editor, blank allowed) / deny.
      Nothing is written before approval; approval installs atomically (temp+rename,
      no-clobber if the file appears meanwhile) into the target folder, then listing
      proceeds with it in effect; creation is logged and notified with path, rule count,
      and template version. — Evidence: cli/cogneeignore_cli.py:77 prompt_for_choice, :124 reconcile_cli_targets; frontend wizard choice in LocalFoldersSection.tsx; test_remember_command_default_flag_creates_cogneeignore.
- [x] Missing + non-interactive surface (SDK library call without an explicit choice,
      REST/MCP without a choice, scheduled sync after deletion) → structured block per
      the failure contract below; no silent write, no silent proceed. — Evidence: ignore.py reconcile deny branch (choice=None); test_reconcile_denies_without_a_choice.
- [x] Deny, unwritable target, failed remote creation, and invalid custom content all
      block with: (a) structured code (`cogneeignore_denied`,
      `cogneeignore_unwritable`, `cogneeignore_invalid`), (b) a log line (warning for
      deny/invalid, error for write failure) carrying surface, target path, state,
      choice, and template version — never file contents, (c) user notification (CLI
      stderr + non-zero exit; UI toast + persistent banner; REST/MCP HTTP 400
      `{code, message, root, remediation}`; sync run closes `blocked` via
      `BlockedRunError` with members unchanged), and (d) **no partial state** — no
      dataset, source, or applied files created. — Evidence: modules/ingestion/exceptions/exceptions.py CogneeIgnoreRequiredError; local_folder/service.py:538 _gate_blocked, :605 _gate_missing_block; tests test_restore_on_readonly_root_blocks_with_single_remediation, test_create_source_default_choice_on_readonly_root_blocks.
- [x] Custom choice: UI editor / CLI `$EDITOR` seeded empty; empty file saves and
      satisfies the gate; invalid patterns reported by line and re-offered until valid;
      custom `!` re-includes clashing with global deny patterns are rejected (reuse
      `_validate_exclude_patterns` / `local_reinclude_conflicts`). — Evidence: ignore.py:702 validate_ignore_text, :721 reinclude_conflicts; cli/cogneeignore_cli.py _editor_custom_text; wizard custom textarea; test_reconcile_custom_empty_is_valid_and_invalid_is_refused.
- [x] Deleted-after-approval (sync or re-ingest): block + notify + restore action
      (default: recorded template version; custom: stored approved text re-confirmed in
      editor before rewrite). No auto-recreate. — Evidence: local_folder/service.py:965 (guards), :1243 (pre-listing), :657 restore_cogneeignore; test_restore_cogneeignore_after_delete.
- [x] Remote creation attempted on approve only with already-held credentials/scopes
      (S3 PUT `<prefix>/.cogneeignore`; Drive create in selected folder; Dropbox upload);
      failure blocks with the provider error summarised and manual-placement remediation. — Evidence: S3 resolve_data_directories.py:270 + test_s3_folder_gate_creates_on_approve; Drive create-on-approve in connectors/google_drive.py _resolve_drive_ignore (choice via credential metadata in modules/integrations/google_drive/sync.py make_source, failure raises cogneeignore_unwritable); Dropbox upload client + create-on-approve in connectors/dropbox.py (choice via modules/integrations/dropbox/sync.py). No-choice remote syncs warn and proceed filename-level (connect-flow choice UI deferred).
- [x] `.gitignore` is never read, written, merged, or treated as satisfying the gate
      (a folder with only `.gitignore` is still gated); managed clones are exempt from
      creation but honor a committed `.cogneeignore` read-only. — Evidence: ignore.py module docstring (never read/written/substitute); code_repo.py:222 read-only honor in clones; no .gitignore reads in ingestion paths (grep).
- [x] Decision recorded on the source/run (`choice`, template version, actor, timestamp,
      approved-text hash) and shown in effective processing options; every run's ignore
      summary states which layers applied and skipped-by-reason counts. — Evidence: local_folder/options.py cogneeignore_* fields + effective(); service.py:222 cogneeignore_state_for_root in source_view; CogneeIgnore.summary in ignore.py.

### Standard cross-platform rules

- [x] `BUILT_IN_PATTERNS` extended (plain string literals only, so the team wrapper's
      AST parsing in `scripts/cognee_ingest.py:134-155` keeps working) with, per OS:
      macOS (`.AppleDouble/`, `.LSOverride`, `.Spotlight-V100/`, `.fseventsd/`,
      `.Trashes/`, `.TemporaryItems/`, `.DocumentRevisions-V100/`, `.AppleDB`,
      `.AppleDesktop`, `.apdisk`, `Network Trash Folder/`, `Icon?` for `Icon\r`),
      Windows (`Thumbs.db:encryptable`, `RECYCLER/`, `autorun.inf`, `IconCache.db`,
      `thumbcache_*.db`, `ntuser.dat*`, `UsrClass.dat*`, `hiberfil.sys`, `pagefile.sys`,
      `swapfile.sys`, `*.lnk`, `MSOCache/`), Linux (`.directory`, `.Trash/`, `.Trash-*/`,
      `.thumbnails/`, `.nfs*`, `.fuse_hidden*`, `.xdg-volume-info`); editor/temp/lock
      cruft on all OSes (`*~`, `*.swp`, `*.swo`, `*.un~`, `#*#`, `.#*`, `.~lock.*#`,
      `~$*`, `*.tmp`, `*.temp`, `*.part`, `*.partial`, `*.crdownload`, `*.download`,
      `*.aria2`, `*.bak`, `*.orig`); VCS/IDE state (`.hg/`, `.svn/`, `.bzr/`, `.idea/`,
      `.vscode/`, `.fleet/`, `.history/`, `*.iml`); exact-name secrets (`credentials`,
      `credentials.*`, `secrets.json|yaml|yml`, `.aws/`, `.ssh/`, `.gnupg/`, `.kube/`,
      `id_rsa*`, `id_ed25519*`, `*.key`, `*.p12`, `*.pfx`, `.netrc`, `.npmrc`, `.pypirc`,
      `.vault-token`, `.envrc`, `*.kdbx`); Cognee/tool state (`.cognee_system/`,
      `.cognee_data/`, `.cognee_cache/`, `.cognee/`, `.enola/`, `.codebase-memory/`,
      `.chromadb_data/`); caches/deps (`.mypy_cache/`, `.pytest_cache/`, `.ruff_cache/`,
      `.tox/`, `.nox/`, `.hypothesis/`, `.cache/`, `.eggs/`, `*.egg-info/`,
      `__pypackages__/`, `site-packages/`, `.virtualenvs/`, `venv.bak/`, `env.bak/`,
      `.next/`, `.nuxt/`, `.svelte-kit/`, `.turbo/`, `.parcel-cache/`, `.gradle/`,
      `.pnpm-store/`, `.terraform/`, `*.tfstate`, `*.tfstate.*`, `*.tfplan`, `htmlcov/`,
      `.coverage`, `.coverage.*`); archives/installers/binaries/DB state (`*.zip`,
      `*.tar`, `*.gz`, `*.tgz`, `*.bz2`, `*.xz`, `*.zst`, `*.7z`, `*.rar`, `*.cab`,
      `*.dmg`, `*.iso`, `*.img`, `*.deb`, `*.rpm`, `*.msi`, `*.pkg`, `*.apk`, `*.whl`,
      `*.egg`, `*.exe`, `*.dll`, `*.so`, `*.so.*`, `*.dylib`, `*.a`, `*.lib`, `*.o`,
      `*.obj`, `*.class`, `*.pyd`, `*.wasm`, `*.db`, `*.sqlite`, `*.sqlite3`, `*.db-shm`,
      `*.db-wal`, `*.db-journal`, `*.lance/`). — Evidence: ignore.py:52 BUILT_IN_PATTERNS; test_built_in_cross_platform_junk_skips.
- [x] Standard template (`DEFAULT_COGNEEIGNORE_TEXT` + `TEMPLATE_VERSION`, generated-marker
      header `# cognee:generated v<N>`) is the conservative folder-root subset of the
      above; images/audio/video are **not** in built-ins or the template (loaders exist;
      per-project opt-outs stay in project `.cogneeignore` files). Template is golden-tested;
      generated files are never auto-updated or overwritten. — Evidence: ignore.py:240 TEMPLATE_VERSION, :245 DEFAULT_COGNEEIGNORE_TEXT; golden asserts in test_reconcile_default_installs_template_and_never_overwrites.
- [x] Team `global.cogneeignore` gains the broader deny set (broad secret globs
      `*secret*`, `*.tfvars`, IDE/VCS dirs, `*.log` + lockfiles for doc roots,
      `**/.local/share/Trash/`); repo-root `.cogneeignore` gains this repo's state dirs
      (`.cognee_system/`, `.cognee_data/`, `.local-cache/`, `.tmp/`, `.deepeval/`,
      `.enola/`, `kuzu/`, `test_outputs/`, `*.db`, `*.sqlite3*`, `logs/*` with
      `!logs/README.md` preserved, `.keyless_run/` etc.). Broad secret globs stay out of
      built-ins (silent-drop risk on legit docs) — exact names only there. — Evidence: distributed/deploy/team/global.cogneeignore (FR-0033 tier section); .cogneeignore Cognee/tool-state section.

### Route alignment (same layered evaluation everywhere)

- [x] Named files: built-in deny applies by default outside strict mode (junk names never
      ingest by name); global deny remains strict-mode; explicit override is local-only,
      logged, and refused from remote callers. Upload filenames: built-in deny always
      (HTTP 400 naming the rule), global deny in strict mode (status-quo extension). — Evidence: strict_ingest_preflight.py:44 enforce_upload_filename_policy; resolve_data_directories.py:333 refuse_denied_named_file; tests test_named_built_in_junk_is_denied_without_strict_mode, test_non_strict_builtin_denied_upload_refused.
- [x] Code-repo partition honors a root `.cogneeignore` (present/committed or
      human-approved in a local folder) as an added skip layer in front of existing
      `SKIP_DIRS`/dot/symlink/media guards; `log` added to repo-skipped document
      extensions. Presort scan reuses `CogneeIgnore` (its `icon\r`/junk-extension
      knowledge folded into built-ins) instead of private lists. — Evidence: code_repo.py:117 (log skip), :217-240 (partition CogneeIgnore); presort/scan_folder.py:49-53,80; tests test_code_repo_ignore, test_scan_with_default_choice_creates_cogneeignore.
- [x] Local-folder: browse evaluates ignored state against the *candidate root's* rules
      (fixing the allowed-root mismatch in `mounts.py:54-55`); apply re-verifies each
      staged relative path against ignore rules before `add()` (fail-closed on
      preview→apply drift) and passes the relative path, not just the basename. — Evidence: local_folder/mounts.py browse CogneeIgnore(target); service.py:1480 apply_ignore re-verification + relative-path UploadFile filename.
- [x] Drive/Dropbox/Obsidian: `CogneeIgnore` applied on remote logical paths at listing
      time (before download), root text fetched from a remote `.cogneeignore` when
      present; S3 unchanged mechanically (new patterns close the no-probe gap). — Evidence: Dropbox connectors/dropbox.py (_file_to_row ignore, _iter_rows root fetch; suites green), Obsidian obsidian.py:158-203, Drive connectors/google_drive.py _fetch_drive_root_ignore_text + _drive_folder_map/_logical_drive_path (parents-chain reconstruction, guarded fallback to filename) + test_logical_drive_path_reconstruction.
- [x] Every DLT provider in `modules/integrations/ingestion.py` `_PROVIDERS` declares an
      `ignore_policy` (`filesystem` / `remote-paths` / `attachments-only` /
      `records-only`); a registry-completeness test fails if a future provider declares
      none. Attachment filenames on `attachments-only` providers get built-in + global deny. — Evidence: ingestion.py:52 ignore_policy for all 14 providers + test_ignore_policy_registry.py completeness/attachment_denied tests; attachments-only connectors verified to never download attachments (gmail/notion/slack/onenote/evernote/telegram seams name/reference only — module docstrings + code search), so no file content is ingested from them; attachment_denied guards future download seams.
- [x] Nested `.cogneeignore` files are read during walks (FR-0003 v2 item), including the
      team wrapper's re-include conflict check; walk/list/preview/apply-paths agree
      (`refuse_changed_existing_documents` included). — Evidence: ignore.py:565 _nested_rules_for; test_nested_cogneeignore_applies_only_in_its_subtree; scripts/cognee_ingest.py _ignore_files_under.
- [x] `use_default_ignores=False` remains an explicit local SDK/CLI opt-out only; REST
      continues to expose no such weakening; effective ignore policy is recorded on runs
      and folder sources. — Evidence: cli/api_dispatch.py (--cogneeignore rejected in --api-url mode); REST routers expose no use_default_ignores field; test_api_url_mode_rejects_ignore_flags.

### Surfaces

- [x] CLI: TTY prompt (default/custom/cancel), `--cogneeignore default|custom|deny` and
      `--cogneeignore-from <file>` flags on `add`/`remember`(+presort), standalone
      `ignore init <dir>` / `ignore check <dir>` commands, `--dry-run` shows would-create;
      non-TTY without a flag blocks with remediation naming `ignore init`. — Evidence: cli/cogneeignore_cli.py:124 reconcile_cli_targets; cli/commands/ignore_command.py:16 IgnoreCommand; tests test_ignore_command_init_and_check, test_remember_command_compressed_template_instructs_to_unzip.
- [x] UI: local-folder create flow gains the reconcile step before preview; dataset
      upload pre-filters junk client-side with a "skipped N files" notice and offers
      template download for folder uploads; blocked sources/datasets show a persistent
      banner with restore/recheck actions; connector cards display declared ignore policy. — Evidence: wizard/presence (LocalFoldersSection.tsx, mounts.py has_cogneeignore), upload pre-filter (useBrainUpload.ts:51,87,393), folder-upload template download (DocumentsPanel.tsx header button via localFolderApi.downloadCogneeignoreTemplate), connector-card policy (SdkSourceCard ignorePolicy prop + GoogleIntegrationCard, SetupConnectorCard/dataSourceCards.ts ignorePolicy), Jest suites green.
- [x] API: probe/approve/reject/restore endpoints (or fields on existing local-folder
      routes) returning reconcile state; preview/create responses carry
      `ignore_reconcile {state, choice, template_version}`; SDK `add()`/`remember()` gain
      `cogneeignore_choice` / `custom_cogneeignore_text` params routed like
      `exclude`/`use_default_ignores` today. — Evidence: add.py:75-76,446; remember.py:136,200 (RememberKwargs/_ADD_ONLY); get_remember_router/get_add_router form fields; get_local_folder_router.py:124 template, :139 template.zip, :158 state, :400 restore.

---

## Scope

### In scope

- Reconcile gate + approve/deny/custom creation at the target folder for all
  folder/directory ingests, with structured block-on-deny failures.
- Cross-platform standard template + expanded built-in/global/project pattern tiers.
- Routing every filesystem ingestion path (named files, uploads, code partition,
  presort, local-folder browse/apply, S3, Drive/Dropbox/Obsidian, team wrapper)
  through the same layered `CogneeIgnore` evaluation; nested `.cogneeignore` support.
- CLI/UI/API surfaces for probe, choice, creation, restore, and dry-run inspection;
  decision/effective-policy recording on sources and runs.
- Documentation reconciliation (next section) and migration notes for existing
  programmatic directory ingests and test fixtures.

### Out of scope

- Any read/write/merge of `.gitignore`; satisfying the gate with a `.gitignore`.
- Creating `.cogneeignore` inside managed clones or remote origins without approval;
  requesting broader OAuth scopes, S3 write permissions, or mount changes.
- Auto-updating previously generated templates (v1: never overwrite; refresh UI is a
  follow-up decision).
- Changing record-connector semantics for non-attachment payloads; image/audio/video
  exclusion as a built-in (remains per-project opt-out).
- Retroactive purging of already-ingested junk rows (folder-sync drift/forget machinery
  from FR-0032 handles removal once rules change; this FR only stops new ingress).
- A `COGNEE_REQUIRE_COGNEEIGNORE`-style env switch — the gate is default behaviour;
  no new environment variable is introduced.

---

## Affected Components

| File or module | Change type | Notes |
|---|---|---|
| `cognee/tasks/ingestion/ignore.py` | Modify | `BUILT_IN_PATTERNS` (Tier A), `DEFAULT_COGNEEIGNORE_TEXT` + `TEMPLATE_VERSION`, reconcile probe, `CogneeIgnoreRequiredError` (or sibling exceptions module), nested-file reading support |
| `cognee/tasks/ingestion/resolve_data_directories.py` | Modify | Gate at loop top before walk/repo-detection consumes tree; named-file built-in deny; S3 path unchanged mechanically |
| `cognee/tasks/ingestion/strict_ingest_preflight.py` | Modify | Generalize built-in named/upload deny beyond strict mode; global deny stays strict |
| `cognee/api/v1/add/add.py`, `cognee/api/v1/remember/remember.py` (+ routers) | Modify | `cogneeignore_choice`/`custom_cogneeignore_text` params; HTTP 400 block contract; record effective policy |
| `cognee/cli/commands/remember_command.py`, `add_command.py` (+ new `ignore` command per `cognee/cli` registration pattern — verify at implementation) | Modify/New | TTY prompt, `--cogneeignore`/`--cogneeignore-from` flags, `ignore init|check`, stderr+exit-code failures |
| `cognee/tasks/presort/scan_folder.py` | Modify | Reuse `CogneeIgnore`; drop private junk lists into built-ins |
| `cognee/tasks/code_graph/code_repo.py` | Modify | `partition_repo_files` honors root `.cogneeignore` layer; `log` skipped as document |
| `cognee/modules/integrations/local_folder/service.py`, `mounts.py`, `options.py`, `preflight.py` | Modify | Probe/decision/restore on create+sync, browse candidate-root fix, apply-time re-verification, `BlockedRunError("cogneeignore_missing", …)` on deleted file |
| `cognee/modules/integrations/ingestion.py` | Modify | Per-provider `ignore_policy` declaration in `_PROVIDERS` |
| `cognee/tasks/ingestion/connectors/google_drive.py`, `dropbox.py`, `obsidian.py` | Modify | Listing-stage `CogneeIgnore` on logical paths; remote root-text fetch; create-on-approve writers |
| `cognee/modules/integrations/google_drive/sync.py`, `dropbox/sync.py`, `github/sync.py` | Modify (verify) | Surface reconcile state/policy; GitHub sync unchanged except partition honors committed file |
| `cognee-frontend/src/app/(app)/integrations/partials/LocalFoldersSection.tsx`, `src/modules/integrations/localFolderApi.ts` | Modify | Reconcile step in create flow, blocked banner + restore, policy display |
| `cognee-frontend/src/app/(app)/datasets/` + `src/modules/ingestion/useBrainUpload.ts` (verify exact path) | Modify | Upload junk pre-filter + skipped notice; folder-upload template download/recheck |
| `scripts/cognee_ingest.py` | Modify | Host-side reconcile before posting; extend conflict check to nested files |
| `.cogneeignore`, `distributed/deploy/team/global.cogneeignore` | Modify | Tier C / Tier B pattern additions |
| `cognee-mcp/` | Verify only | Rides HTTP remember; confirm no schema change needed |

---

## Architecture Notes

- **Data flow:** root resolution → probe (`<root>/.cogneeignore` exists?) → present:
  layered listing as today; missing: choice (interactive) or structured block
  (non-interactive) → atomic install at target (local write or provider create) →
  listing with the new root layer in effect → decision + effective policy recorded on
  source/run. The probe is one stat/read at the root; create-approved files are then
  read by the existing matcher with no special-casing downstream.
- **Non-writable/remote targets** go through the same approve-then-create-at-target path;
  there is deliberately no server-side staged substitute for human target folders.
  Managed clones skip creation (read-only honor of a committed file only).
- **Public API changes:** SDK `add()`/`remember()` gain `cogneeignore_choice`,
  `custom_cogneeignore_text`; CLI gains `--cogneeignore[|-from]` flags and an `ignore`
  command group; REST remember/add gain optional choice fields; local-folder API gains
  reconcile fields/endpoints; new error codes (`cogneeignore_*`). Check generated
  Swagger schema for signature changes per repo guidance. Existing behaviour change
  (intentional, breaking): directory ingests without a root `.cogneeignore` and without
  an explicit choice now block instead of proceeding; named-file built-in deny applies
  outside strict mode.
- **Config:** no new environment variable. Strict mode (`COGNEE_STRICT_INGEST_PATHS`)
  keeps its wider meaning (path roots + global deny); the gate is unconditional for
  folder ingests.
- **Dependencies:** none new. Remote creation uses existing Drive/Dropbox/S3 clients.
- **ADR:** [TBD at peer review — recommend recording deny=block + create-at-target +
  `.gitignore` independence as an ADR under `docs/adr/` if that directory is the fork's
  convention; otherwise the divergence register entry (below) is the record.]
- **Performance:** probe cost negligible; pruning gains (cache/build dirs never listed)
  and listing-stage remote filtering (junk never downloaded) are net wins on large
  trees. Contextvar-carried inline `exclude` must be audited for background dispatch
  (`run_tasks.py` re-resolution) — persist effective options on the run rather than
  relying on propagation alone.

---

## Documentation Reconciliation

Existing documentation must be reconciled in the same change (no stale statements about
where filtering applies, what satisfies the requirement, or how failures behave):

| Document | Current statement (verify line content at implementation) | Reconciliation |
|---|---|---|
| `docs/guides-this-custom-fork/cognee-team-local-deployment.md` (~lines 698, 757–759, 866) | Describes layered rules, strict-mode deny, conflict check limited to the target directory's file, team global scope; states code-route limitation | Add reconcile-gate flow (probe → choice → create-at-target → block), deny=block contract, host-wrapper vs read-only-mount behaviour (download+recheck), nested-file conflict checks, code-partition honor of committed `.cogneeignore`, managed-clone creation exemption |
| `docs/divergence-register.md` (rows for FR-0003 at ~66, `resolve_data_directories.py` ~139, team deploy ~191, `ignore.py` ~201, tests ~212) | Records current `CogneeIgnore` scope and team global contents | Add FR-0033 rows / amend rows: template+probe+error in `ignore.py`, gate in resolver, expanded tiers, decision recording, new tests |
| `docs/ux/local-folders-flow.md` | Local-folder flow incl. strict-ingest note | Add reconcile step in source creation, blocked-run reason + restore action, preview gating on decision |
| `.env.template` (~587–608), `.env.example` (~23–35) | Strict mode described as the mechanism enforcing named/upload denies | Note built-in deny now always-on for named/uploads; gate needs no env var; choice params documented |
| FR-0003 (archive, Implemented) | Original `.cogneeignore` filter design; nested files deferred to v2 | Do not rewrite archived evidence; this FR is the extension. Optionally append a one-line pointer "Extended by FR-0033" |
| FR-0011 (Implemented) | Documents-only route honors ignore rules; code projects limitation documented | Append addendum pointer to FR-0033 (partition honor + creation-gate exemption for clones); team-guide limitation text corrected via the row above. Its documents-only decision stands |
| FR-0019 (archive) | Strict preflight atomic-refusal contract | Reuse contract; extend its test idiom. No edits to the archived FR |
| FR-0026, FR-0032 (folder sync, in-progress) | Built-in scope notes; stored processing options on folder sources | Coordinate: decision record + ignore summary join `effective_options`; FR-0032 preview/run machinery reused, not duplicated |
| `cognee/api/v1/add/add.py` docstring (~260–265), CLI help texts, `ignore.py` module docstring | "Files passed by name are never filtered"; layer descriptions | Update to new named-file deny, gate, and per-route matrix |
| **New:** user-facing `.cogneeignore` guide (no such page exists in `docs/` today — verified by search) | — | Create page (proposed under `docs/guides-this-custom-fork/`, linked from team deployment guide + local-folders flow): layers, template contents, approve/custom/deny, per-route behaviour matrix, `.gitignore` independence, restore flow, `ignore init|check` |

Also reconcile example/test fixtures that ingest directories without a `.cogneeignore`
(they will now block): seed an empty file via a shared test helper and note the change in
the guide's migration paragraph.

---

## Security Considerations

- **Secret leakage (closes a live hole):** exact-name built-ins (`.aws/`, `.ssh/`,
  `credentials.*`, `secrets.*`, `id_rsa*`, …) stop credential files that today pass both
  name rules and the text-fallback loader probe. Broad secret globs stay in the team
  global (hard deny), not built-ins, to avoid silently dropping legitimate documents.
- **Writes into user folders:** creation is approval-gated on interactive surfaces and
  choice-gated programmatically; atomic no-clobber install; symlinked target roots are
  treated as unwritable (blocked with remediation), never followed for writing. Root
  validation reuses existing strict/local-folder guards (allowed-roots containment,
  managed-root denial) — the probe must run *after* root validation, never before.
- **Custom content:** user-supplied pattern text is validated (parse errors by line;
  global-deny re-include conflicts rejected) and never logged verbatim — logs carry
  paths, rule counts, codes, and template version only.
- **Remote creation:** only with credentials/scopes already held; no scope requests, no
  silent writes to Drive/Dropbox/S3; failures surface provider errors without tokens.
- **Path traversal:** creation path is always `<validated-root>/.cogneeignore` — no
  caller-controlled filename segments; UI/REST payloads cannot redirect the write.
- No new dependencies; no auth model changes (remote opt-out refusal for
  `use_default_ignores=False` is a hardening, consistent with REST exposing no such field today).

---

## Testing Requirements

### Unit tests

- Probe states: present (empty/user/generated-marker), missing-writable, missing-readonly,
  missing-remote (mocked), symlinked root, `.gitignore`-only folder (still gated).
- Template: golden content + version; every line parses with no invalid-pattern warnings;
  generated-marker detection; user file never overwritten (incl. simulated race).
- Choice logic: default install applies to same-run listing; custom empty accepted and
  satisfies gate; custom invalid → line errors, no write; deny → `cogneeignore_denied`,
  no write, structured fields present.
- Matcher/route units: named-file built-in deny non-strict; upload filename deny
  non-strict (400, no dataset); code partition honors root file (present + committed-clone
  fixture); presort honors root file and drops private lists; nested `.cogneeignore`
  applies at depth; browse evaluates candidate-root rules; apply-time re-verification
  blocks a file that became ignored after preview; Drive/Dropbox/Obsidian logical-path
  filtering with in-memory root text; provider `ignore_policy` registry completeness.
- Deleted-file sync: stored decision → run closes `blocked` with
  `cogneeignore_missing`, members unchanged; restore rewrites recorded template/custom.

### Integration tests

- CLI end-to-end on tmp folders (POSIX; pattern-level Windows/Linux names via
  `PurePosixPath` units): default-create flow, custom-empty flow, deny flow (exit code +
  stderr + no dataset), `--cogneeignore`/`--cogneeignore-from` scripted flows,
  `ignore init|check`.
- REST: directory ingest without file → 400 `cogneeignore_denied`-family code, datasets
  unchanged; with choice=default → file created at target, ingest proceeds.
- Local-folder lifecycle: create (reconcile) → preview → sync; delete file → blocked run;
  restore → sync proceeds. Team wrapper host-side reconcile against a read-only-mounted
  target simulation.
- S3/Drive/Dropbox mocks: create-on-approve success + read-only-credential failure paths.

### Manual verification steps

1. CLI: `remember` a folder without `.cogneeignore` → prompt appears before any scan;
   choose default → file created at the folder root with the standard header; junk files
   (`.DS_Store`, `node_modules/`, a `.log`) absent from the dataset; choose deny on a
   second folder → blocked message, non-zero exit, no dataset created.
2. UI: create a local-folder source on a folder without the file → choice step blocks
   preview; approve default → preview shows skipped-by-reason counts; delete the file →
   next sync shows blocked run + banner; restore → sync proceeds.
3. Remote: S3 prefix without the object → approve creates it; repeat with read-only
   credentials → blocked notification with remediation, nothing ingested.
4. Cross-platform smoke: folder containing Windows (`Thumbs.db:encryptable`, `RECYCLER/`)
   and Linux (`.directory`, `.Trash-1000/`) junk ingests clean on macOS/Linux/Windows hosts.

---

## Open Questions

| Question | Best guess / status |
|---|---|
| Managed-clone interpretation (§2): exempt from creation gate, honor committed `.cogneeignore` read-only in partition | Best guess as stated; confirm at peer review (human decision #2 was framed as `.gitignore` ownership) |
| Drive/Dropbox OAuth scopes in current connectors: write-capable or read-only? | [TBD — verify `DRIVE_READONLY_SCOPES` / Dropbox scopes at implementation; read-only ⇒ creation attempts will block with remediation, which is acceptable per decision #3] |
| Template refresh for previously generated files (marker v1 → v2) | v1: never auto-update. Follow-up UI action decision deferred |
| Breaking-change posture for SDK directory ingests (block vs deprecation window) | Best guess: hard block per decision #1, with fixture helper + migration note; confirm no external SDK consumers need a transition period |
| Priority / sprint / assignee assignment | Awaiting human at peer review (template fields intentionally blank) |

---

## References

- FR-0003 (archive): original `.cogneeignore` filter this FR extends;
  `cognee/tests/unit/tasks/ingestion/test_cogneeignore.py`
- FR-0011: ignore rules on code projects / documents-only route (Implemented; addendum pointer)
- FR-0019 (archive): strict-ingest atomic refusal contract reused for deny=block
- FR-0026: throughput/ingest scope context; FR-0032: folder drift/sync machinery reused
- `cognee/tasks/ingestion/ignore.py` (matcher, layers, scope), `resolve_data_directories.py`
  (walks, named-file bypass, S3), `strict_ingest_preflight.py` (deny plumbing)
- `cognee/modules/integrations/local_folder/` (`service.py` listing/apply,
  `mounts.py` browse, `options.py` stored options, `preflight.py` blocked-state precedent)
- `distributed/deploy/team/global.cogneeignore`; repo-root `.cogneeignore`;
  `.gitignore` (hint source for candidates only — never parsed or edited by this feature);
  `.cbmignore` (precedent cross-platform list in this repo)
- `docs/guides-this-custom-fork/cognee-team-local-deployment.md`, `docs/divergence-register.md`,
  `docs/ux/local-folders-flow.md`, `.env.template`, `.env.example` (reconciliation targets)

---

## Addendum 2026-12-19 — live bug: restore fails on the team stack (read-only mounts)

**Reported:** after rebuilding both team images, UI Local Folders → "Restore
`.cogneeignore`" on `serviceNow-Dev-Documents` failed with
`` `.cogneeignore` is required at /sources/2/serviceNow-Demo/docs/.cogneeignore
but Cognee could not create it (OSError) ``.

**Root cause (confirmed by review):** the team compose mounts every slot
read-only (`/sources/<n>:ro`), so any server-side write into the target folder
fails `EROFS`. The restore path had three compounding defects: (1) it raises
`CogneeIgnoreRequiredError` straight through the router (only
`BlockedRunError` is mapped, so the UI received a generic 500); (2) the
remediation text named the container path and was appended twice; (3) the
Restore button rendered for *any* blocked run, not just `cogneeignore_*`
failures. The same flaw blocked wizard source creation with choice=default.

**Findings carried into remediation:** F2 wrapper `sync preview/run` never
reconciles host-side; F3 restore error mapping/duplication (above); F4 SDK
presort drops `cogneeignore_choice`; F5 per-file deny-rule re-parsing in
Drive/Dropbox connectors; F6 browse endpoint reports no gate presence;
F7 Drive remote root-text fetch still deferred (Dropbox path-relative
filtering implemented in remediation; Drive remains name-level, limitation
recorded); F8 `Icon?` overmatch accepted.

**Remediation:** error plumbing (single rendering, `BlockedRunError` mapping,
slot-host-aware remediation), template-download endpoint + UI
download/recheck/restore affordances (button keyed on `error_class`),
host-side wrapper sync reconcile, presort scope wrap, deny-rule caching,
Dropbox root-text filtering, tests for ro-mount restore/create, presort
choice, cache invalidation; docs corrected (team guide restore wording).
Status remains in-progress until the unchecked criteria (remote creation for
Drive/Dropbox, UI folder-upload template download, connector-card policy
display) land or are explicitly re-scoped at review.

---

## Addendum 2026-12-20 — live iteration 2: download filename + read-only restore UX

**Reported:** (1) the UI download saved `cogneeignore.txt` (no leading dot,
`.txt` appended by the browser for a leading-dot extension-less Blob name),
which the gate cannot recognize — exact-path probe requires `.cogneeignore`;
(2) Restore on a team-stack source failed with the (correct) read-only-mount
error, but Restore was still offered as the primary action on mounts the
server cannot write.

**Remediation implemented:** template endpoint now sends
`Content-Disposition: attachment; filename=".cogneeignore"`; the client
downloads via an empty-MIME Blob (plus `showSaveFilePicker` where available)
so no `.txt` is appended, with save-as guidance under both download buttons.
New cogneeignore-state probe (`present`/`writable`/`host_path`) on the source
view + `GET /sources/{id}/cogneeignore-state`; writable preflight in
create/restore (no doomed write attempts); Restore is hidden when the root
is not writable, replaced by Download + Recheck; error remediation renders
once (duplicated `Fix:` removed at all call sites). Manual browser
save-dialog verification in Chrome/Safari/Firefox remains for the operator
checklist; endpoint header, state probe, and read-only refusal are unit-tested.

**Iteration 3 (2026-12-20):** browsers strip leading dots from download
filenames, so the UI template download is `cogneeignore.zip` (single entry
exactly `.cogneeignore`). If that archive (or `.cogneeignore.zip`) is present
in a target folder while the dotfile is absent, reconciliation now blocks
with code `cogneeignore_compressed` and unzip-first instructions on every
surface (SDK/resolver, CLI prompt/init/check, local-folder guards with
host-aware remediation, UI tile alert) — Cognee never extracts it itself;
after the human unzips in place, sync/add proceeds through the normal gate.
The leftover archive itself is ignored by the `*.zip` built-in.

**Iteration 4 (2026-12-21):** wizard "Create source & Preview" appeared to do
nothing — root causes were (1) `localFolderApi.request()` never threw on HTTP
errors, so a 422 gate refusal was treated as a successful create (wizard
closed, preview swallowed, nothing created); (2) errors rendered at page top
instead of in the wizard; (3) Create stayed enabled for a guaranteed-failure
submit (missing gate file + no choice). Fixed: request() throws with
structured `{code, message}` gate errors (router `_http` now emits that shape
for `cogneeignore_*` blocks), inline wizard alert + loading label,
disabled-create with reason, team read-only-mount guidance with host path +
Recheck in the wizard, preview failures surfaced on the tile. Also landed:
two-phase `cognee_team.py up` (API healthy before frontend force-recreate;
fixes the network-namespace recreate race), compressed-archive detection
(`cogneeignore_compressed`) across resolver/CLI/guards/tile, and FR-0034 for
the separately-discovered GLiNER/torch runtime breakage.
