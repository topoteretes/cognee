---
name: FR-0019-strict-ingest-upload-and-orphan-dataset-completeness
primary: cognee/tasks/ingestion/save_data_item_to_storage.py
tests: cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py
skills:
status: draft
priority: High
sprint:
assignee:
completed_on:
completion_evidence:
workstream_action_item_ref:
---

# Feature Request: Close the strict-ingest upload and orphan-dataset gaps

**ID:** FR-0019
**Status:** Draft
**Priority:** High
**Raised by:** John Castano
**Date:** 2026-11-12
**Target milestone:**
**Sprint:**
**Assignee:**

## Plain-language summary

FR-0007 made the server refuse unsafe local file paths, but two holes remain. A client can still
send the contents of a forbidden file (for example `.env`) as an ordinary upload, and a refused
request still creates an empty dataset before it fails. This work-order closes both holes: the
server applies the same named-file deny rules to uploads, and every strict check happens before
the dataset is created.

---

## Problem

FR-0007 added server-side enforcement for caller-supplied local ingest paths:

- `COGNEE_STRICT_INGEST_PATHS=true` confines local paths to configured external roots and denies
  cognee-managed roots.
- Directly named files are checked against built-in and global ignore rules in
  `cognee/tasks/ingestion/resolve_data_directories.py` (`check_named_file_deny_rules`).

Two gaps remain:

1. **Uploads bypass the named-file rules.** The upload branch in
   `cognee/tasks/ingestion/save_data_item_to_storage.py` saves any file-like object without
   checking its filename. The MCP server in API mode reads a local path and uploads its bytes
   (`cognee-mcp/src/cognee_client.py::_path_upload` / `_build_upload`), so a caller can upload
   `.env`, `*.pem`, or `*_credentials*` even when strict mode is enabled. The path-root policy
   cannot apply to uploads (there is no server-side path), but the named-file policy can and
   should.
2. **A refused ingest leaves an empty dataset.** `remember()` creates the dataset at
   `cognee/api/v1/remember/remember.py` before `add()` runs, and `add()` resolves/creates the
   dataset at `cognee/api/v1/add/add.py` before the pipeline validates the items. A refused path
   therefore leaves a new empty dataset. FR-0007 recorded this in G1, G2, G3, and V13.

The result is a strict mode that is incomplete (sensitive uploads still enter storage) and
non-atomic (failed requests create tenant-visible state).

---

## Proposed Solution

1. **Server-side upload filename deny.** In strict mode, evaluate built-in and global
   `.cogneeignore` rules against the upload filename before saving bytes. Reuse
   `check_named_file_deny_rules` from `cognee/tasks/ingestion/ignore.py` and raise a 400
   `IngestionError` with the rule source and pattern. This is the central choke point, so it
   covers HTTP uploads, MCP API-mode uploads, and any custom pipeline that goes through the
   saver.
2. **Preflight before dataset creation.** Extract a pure strict-ingest validator that mirrors the
   saver checks without writing anything. Call it in `remember()` before dataset resolution
   (normal and code paths) and in `add()` before dataset resolution. Reject the whole request
   atomically when any item is disallowed. Do not read upload bytes during preflight.
3. **Keep the MCP client unchanged.** Do not add a client-side deny. The server owns the policy;
   a client-side check would be bypassable and would duplicate the rule set.
4. **Document the boundary.** Strict mode now covers upload filenames as well as local paths.
   MCP API mode uploads bytes; local MCP mode is a trusted local process and remains outside the
   server path policy.

Strict mode stays opt-in and off by default. Non-strict behavior is unchanged.

---

## User Stories

- As a **platform operator**, I want strict mode to deny sensitive uploads so that MCP and HTTP
  clients cannot bypass the named-file rules by sending bytes instead of a path.
- As a **tenant**, I want a refused ingest to leave no dataset so that failed or abusive requests
  do not create visible state or consume quota.
- As a **developer**, I want the preflight and storage checks to share the same rules so that a
  request never passes validation and then fails later for a different reason.

---

## Acceptance Criteria

- [ ] With `COGNEE_STRICT_INGEST_PATHS=true`, uploading a file named `.env`, `.env.local`,
      `id_rsa.pem`, or `aws_credentials.json` through `/api/v1/remember` and `/api/v1/add`
      returns HTTP 400 with an `IngestionError` naming the rule source and pattern.
- [ ] The same denied uploads are accepted when strict mode is false, preserving backward
      compatibility.
- [ ] A safe upload (for example `notes.md`) still ingests successfully in strict mode.
- [ ] An upload filename that looks like traversal (for example `../../.env`) is denied by the
      same rule; it does not escape the check or the storage path.
- [ ] With strict mode on, a refused path-shaped `raw_data` entry (outside allowed roots,
      managed cognee root, missing file, or denied named file) leaves the dataset list and
      dataset count unchanged.
- [ ] A refused upload in strict mode likewise creates no dataset.
- [ ] A mixed request containing at least one disallowed item is rejected atomically before any
      dataset is created.
- [ ] `content_type='code'` preflights local repository paths before dataset creation; remote
      git URLs are not treated as local paths.
- [ ] Session memory (`session_id`) is not subjected to file preflight; path-shaped text in a
      session entry is still stored as text.
- [ ] Non-strict mode keeps its current dataset-creation and ingestion behavior.
- [ ] Unit tests cover upload deny, preflight rejection, safe uploads, traversal-shaped names,
      session bypass, and non-strict compatibility.
- [ ] An integration/HTTP test asserts that a refused request leaves no new dataset.
- [ ] The existing strict-ingest suite and the broader unit suite pass.
- [ ] Documentation states that strict mode covers upload filenames, that MCP API mode relies on
      server-side enforcement, and that local source changes require `uv run` (or a tool
      reinstall) because an installed CLI may lag the checkout.

---

## Scope

### In scope

- Strict upload filename deny in `save_data_item_to_storage_detailed`.
- A shared preflight validator and calls in `remember()` and `add()` before dataset resolution.
- Unit, integration, and HTTP tests for the new behavior.
- Documentation updates for the strict-ingest boundary and local development tooling.
- Reuse of existing ignore rules and path helpers; no new dependency.

### Out of scope

- Applying path-root policy to uploads. Uploads have no server-side path; the client already
  possesses the bytes.
- A client-side MCP deny or a new MCP policy layer.
- Cleanup of legacy empty datasets created before this fix.
- Changing the default value of `COGNEE_STRICT_INGEST_PATHS`.
- Changing the built-in or global ignore pattern set.
- Directory ingestion that resolves to zero ingestible files. That is a separate behavior to
  evaluate (see Open Questions).
- `content_type='skills'` and `content_type='cogx-archive'` materialization paths, unless they
  are found to flow through the saver during implementation.

---

## Affected Components

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `cognee/tasks/ingestion/save_data_item_to_storage.py` | Modify | Add strict named-file deny to the upload branch; expose/support the preflight helper. |
| `cognee/tasks/ingestion/ignore.py` | Reuse | `check_named_file_deny_rules` and the built-in/global rule set. |
| `cognee/infrastructure/files/utils/local_path_safety.py` | Reuse | `is_path_shaped_ingest_input`, `resolve_caller_ingest_path`, strict-mode detection. |
| `cognee/tasks/ingestion/resolve_data_directories.py` | Reuse / verify | Direct-file deny is the reference behavior; keep preflight aligned. |
| `cognee/api/v1/remember/remember.py` | Modify | Preflight before dataset resolution in the normal and code branches; skip session memory. |
| `cognee/api/v1/add/add.py` | Modify | Preflight before `resolve_authorized_user_dataset` creates the dataset. |
| `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py` | Modify | Add upload and preflight unit tests. |
| `cognee/tests/unit/api/v1/test_add_remember_raw_data.py` | Verify / modify | Ensure raw-data and upload behavior remains consistent. |
| `cognee/tests/integration/` | Add | HTTP/integration test for no-orphan-dataset behavior. |
| `docs/guides/cognee-team-local-deployment.md` | Modify | Document upload coverage and MCP boundary. |
| `.env.template` | Modify | Add a commented `COGNEE_STRICT_INGEST_PATHS=false` entry with the root-pairing note. |
| `cognee-mcp/README.md` | Modify | State that API-mode uploads are subject to server strict rules. |
| `CONTRIBUTING.md` | Modify | Note that `uv run` uses the checkout while installed tools may lag. |

---

## Architecture Notes

- **Data flow:** request -> `remember()`/`add()` -> strict preflight -> dataset resolution ->
  pipeline -> `save_data_item_to_storage_detailed`. The preflight runs before the first
  state-changing step and uses the same path/name rules as the saver.
- **No new configuration key.** The behavior is gated by the existing
  `COGNEE_STRICT_INGEST_PATHS`.
- **Public API impact:** no signature change. In strict mode, uploads that were previously
  accepted now return 400 when their filename matches a built-in or global ignore rule. This is
  an intentional behavior change gated by the opt-in flag.
- **No new dependency.**
- **Performance:** preflight adds one `realpath`/`stat` per path-shaped item and one filename
  match per upload. It does not walk directories and does not read upload bytes, so the cost is
  proportional to the number of request items.
- **No ADR needed.** This extends the FR-0007 design rather than introducing a new one.

---

## Security Considerations

- **Closes a strict-mode bypass.** Multipart uploads and MCP API-mode path reads can no longer
  place files that the named-file rules deny.
- **Reduces orphan-state abuse.** A refused request cannot create a dataset, so repeated invalid
  requests cannot inflate tenant state.
- **Path traversal:** path preflight continues to use `realpath` containment. Upload filenames
  are evaluated with the full relative name so a traversal-shaped name still matches the denied
  basename rule; storage must continue to sanitize the final path.
- **Deny scope:** uploads have no directory context, so only built-in and global
  `.cogneeignore` rules apply. Directory-level and inline `exclude` patterns remain applicable
  only to directory walks.
- **No secrets are logged.** Error messages may include the rule source and pattern, not file
  contents or credentials.
- **No new outbound requests or dependencies.**

---

## Testing Requirements

### Unit tests

- Parametrized upload deny: `.env`, `.env.local`, `id_rsa.pem`, `aws_credentials.json`, and
  `../../.env` each raise `IngestionError` with status 400 in strict mode.
- Safe upload: `notes.md` saves successfully in strict mode.
- Non-strict compatibility: a denied name saves successfully when strict mode is off.
- Preflight rejects a path outside configured roots, a managed cognee root, a missing path, and a
  denied directly named file before any dataset call.
- Preflight ignores plain text, newline-containing text, remote HTTP(S) URLs, and git URLs.
- Preflight skips session-memory writes.
- Preflight and the saver agree on the same input (no double standard).

### Integration tests

- Strict HTTP `remember` with a `.env` upload returns 400 and the dataset list/count is
  unchanged.
- Strict HTTP `remember` with a path outside allowed roots returns 400 and the dataset list/count
  is unchanged.
- Strict `content_type='code'` with a disallowed local repository path returns 400 before a
  dataset is created; a remote git URL still follows the existing path.
- Non-strict HTTP `remember` still creates the dataset and ingests the item.

### Manual verification steps

1. Rebuild the local team image: `docker build -t cognee-team:dev .`.
2. Recreate the container with `COGNEE_IMAGE=cognee-team:dev`, the keyring secrets, and
   `COGNEE_STRICT_INGEST_PATHS=true`; confirm `/health` returns 200.
3. Record the dataset list before the probe.
4. Upload a harmless file named `.env` through `/api/v1/remember`; confirm HTTP 400 and that
   the dataset list is unchanged.
5. Upload `notes.md`; confirm HTTP 200 and that it is recallable.
6. Send a path outside allowed roots as `raw_data`; confirm HTTP 400 and no new dataset.
7. Set `COGNEE_STRICT_INGEST_PATHS=false`, recreate, and confirm the `.env` upload is accepted.
8. Delete all probe datasets and files, then restore the strict setting.

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| Should `.env.example` and `.env.template` be allowed as uploads? | Keep denied. Built-in `.env.*` already denies them during directory ingestion; consistency wins. Revisit only if users report a concrete need. |
| Should a directory that resolves to zero ingestible files return 400 and create no dataset? | Currently out of scope. It requires resolving the directory before dataset creation and is a separate behavior change. |
| Should `content_type='skills'` uploads be subject to named-file deny? | Only if the implementation finds they flow through the saver. The skills materialization path is currently separate. |
| Should preflight run for `content_type='cogx-archive'` uploads? | Only if the archive filename is used as an ingest name. Otherwise the import path owns validation. |
| Should legacy empty datasets be cleaned up automatically? | No. Provide a one-off cleanup or document `forget()`; request-path cleanup is not reliable. |

---

## Metadata note (FR-0022, 2026-11-13)

Metadata only; nothing in this FR is implemented and it stays `draft`. The upload filename
denial, preflight validation and orphan-dataset cleanup remain open, and fork docs must not
describe them as covered. Its proposed edit to `cognee-mcp/README.md` conflicts with the fork
policy of not editing upstream documentation in place; reconcile that before implementing.

## References

- `work-orders/feature-request/archive/FR-0007-server-side-ingest-path-and-ignore-enforcement.md`
- `cognee/tasks/ingestion/save_data_item_to_storage.py`
- `cognee/tasks/ingestion/ignore.py`
- `cognee/tasks/ingestion/resolve_data_directories.py`
- `cognee/infrastructure/files/utils/local_path_safety.py`
- `cognee/api/v1/remember/remember.py`
- `cognee/api/v1/add/add.py`
- `cognee-mcp/src/cognee_client.py`
- `docs/guides/cognee-team-local-deployment.md`
