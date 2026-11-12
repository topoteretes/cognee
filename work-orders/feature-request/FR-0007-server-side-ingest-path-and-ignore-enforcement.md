---
name: FR-0007-server-side-ingest-path-and-ignore-enforcement
primary: cognee/infrastructure/files/utils/local_path_safety.py
tests: cognee/tests/unit/infrastructure/files/test_local_path_safety.py, cognee/tests/unit/tasks/ingestion/test_save_data_item_to_storage.py, cognee/tests/unit/tasks/ingestion/test_cogneeignore.py, cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py
skills: cognee-ingestion, cognee-server, cognee-permissions
status: draft
priority: High
sprint: Q4-October-2026
assignee: John Castano
completed_on:
completion_evidence:
workstream_action_item_ref:
---
# Feature Request: Enforce ingest path and ignore rules on the server, opt-in for the team deployment

**ID:** FR-0007
**Status:** Draft
**Priority:** High
**Raised by:** John Castano
**Date:** 2026-10-06
**Target milestone:** Q4-2026
**Sprint:** Q4-October-2026
**Assignee:** John Castano

---

## Problem

The team deployment ([FR-0004](FR-0004-projectmeta-local-service-compose-launcher-and-runbook.md)) says the server only ingests from `/sources` (decision D-5). Verification task V13 on 2026-10-06 showed that is not true. The `/sources` limit is enforced only by `scripts/cognee_ingest.py`, on the client. A key holder who calls `POST /api/v1/remember` directly is not held to it. Three gaps, each with its evidence:

1. **Cognee's own storage can be ingested.** `get_allowed_local_file_roots` always adds `/cognee-storage/data`, `/cognee-storage/system`, `/app/cognee/.cognee_cache`, `/app/.cognee/logs` and `/app/.cognee/repos` to the allowlist (`cognee/infrastructure/files/utils/local_path_safety.py`). An in-container check on the running stack returned a file URI for `/cognee-storage/system/databases/cognee_db` (users and hashed keys), `.../cognee_graph_ladybug` and the live `/app/.cognee/logs/*.log`. A key holder could ingest one and then `recall` it. The files were deliberately not ingested, to keep password hashes out of the graph, so this is shown at the path check and not end to end. With `ENABLE_BACKEND_ACCESS_CONTROL=true`, tenant isolation lives in that database, so any writer could read every tenant's metadata.
2. **A file named directly skips every ignore rule.** In `resolve_data_directories.py` a local path that is a file takes the `elif local_path and local_path.is_file()` branch, which never builds a `CogneeIgnore`. So `raw_data=/sources/1/.env` is likely ingested although `.env` is in `global.cogneeignore` and is skipped in a directory walk (proved by V4). Read in code, not yet run. This is settled upstream behavior: [FR-0003](FR-0003-cogneeignore-directory-ingestion-filter.md) decision D4 and the test `test_explicitly_named_files_bypass_all_filters`.
3. **A refused path silently becomes text.** `raw_data` set to `/etc/hostname`, `/app/entrypoint.sh` and `/sources/1/../../etc/hostname` each returned HTTP 200 `status: completed` and added items to the dataset (V13). `_resolve_local_file_uri` in `save_data_item_to_storage.py` and `_resolve_existing_local_path` in `resolve_data_directories.py` catch the allowlist `ValueError` and fall through to plain-text ingestion. The file is not read (an in-container check returned no file URI for these paths), but the caller is told it worked and the graph gets a junk document holding the path string. Whether the stored text is the path or the file content was not inspected, because the probe dataset was deleted first.

The cost of leaving it: the team deployment's central claim is unmet, and the first second writer or shared key turns gap 1 into a cross-tenant read.

---

## Proposed Solution

Add one opt-in setting, default off, so upstream behavior and FR-0003's tests are unchanged. The name is [TBD: `COGNEE_STRICT_INGEST_PATHS` is the working name; see Open Questions]. When it is `true`, three things change for items a caller supplies. Internal reads are not affected.

- **Internal roots are not ingest sources.** A caller-supplied local path under cognee's `system` and `logs` folders is refused. The deny list for `data`, `cache` and `repos` is [TBD: see Open Questions], because cognee's own flows (cloning a repo and ingesting it by path, re-reading stored data) may depend on them. `open_data_file`, `get_file_content_hash` and the other internal reads keep using the full allowlist.
- **Named files get the deny rules.** A directly named local file is checked against the built-in and global ignore rules (the `global.cogneeignore` mounted at `~/.cognee/.cogneeignore`). If it matches, the request fails with an explicit error and does not silently skip. Directory-level `.cogneeignore` files are not applied to named files [TBD: confirm].
- **No silent text fallback for path-shaped input.** A `raw_data` entry that looks like an absolute path and is outside the allowed roots returns HTTP 400 and is not stored as text. How to tell a path from text that happens to start with `/` is [TBD: see Open Questions].

The team compose file turns the setting on, `cognee_team.py check` pins it, and the guide and FR-0004 are corrected.

The work starts with a short proof phase. Before changing code, show gaps 1 and 2 end to end with harmless marker files, and settle what gap 3 stores. The fix is then judged against tests that fail before the change and pass after.

---

## User Stories

- As a **team member running the shared local service**, I want **the server to refuse to ingest cognee's own databases and logs** so that **a key holder cannot read other users' metadata through `recall`**.
- As a **platform owner**, I want **the global deny patterns to apply to files named directly as well as to directory walks** so that **`.env` and key files cannot be ingested by naming them**.
- As an **engineer calling the REST API**, I want **a refused path to return an error** so that **I do not believe a file was ingested when it was not**.
- As a **cognee maintainer**, I want **the stricter behavior to be opt-in** so that **existing deployments and FR-0003's "named files bypass filters" decision are unchanged**.

---

## Acceptance Criteria

- [ ] Gap 1 is shown end to end with a harmless marker file at `/cognee-storage/system/<marker>.txt`: before the change, ingesting it over REST makes the marker recallable; evidence recorded in this file's results section. No real database file is ingested.
- [ ] Gap 2 is shown end to end with a harmless marker file named `.env` under a configured source root, ingested by direct path before the change.
- [ ] What gap 3 stores (the path string or the file content) is recorded from a marker-file test.
- [ ] With the setting on, a caller-supplied path under `/cognee-storage/system` or `/app/.cognee/logs` is refused with an explicit 4xx and nothing is added to the dataset.
- [ ] With the setting on, a directly named `.env`, `*.pem` and `*_credentials*` file under `/sources` is refused with an explicit 4xx and nothing is added.
- [ ] With the setting on, a path-shaped `raw_data` entry outside the allowed roots returns HTTP 400, and `/etc/hostname`, `/app/entrypoint.sh` and `/sources/1/../../etc/hostname` all fail.
- [ ] With the setting on, a directory under `/sources` still ingests and still skips denied files, and the skip line still appears in the server log (V4 re-run is unchanged).
- [ ] With the setting off, behavior is identical to today. `test_explicitly_named_files_bypass_all_filters` and the existing allowlist tests pass unmodified.
- [ ] Cognee's internal reads still work with the setting on: ingest, `cognify`, `recall`, `forget` and a re-create of the container all succeed on the team stack.
- [ ] `distributed/deploy/team/docker-compose.yml` sets the variable, `cognee_team.py check` fails when it is not `true`, and `test_team_deployment.py` asserts the pin.
- [ ] FR-0004 decision D-5 and V13 are corrected to say what is enforced where, and the divergence register lists this change with a tag.
- [ ] `uv run pytest` on the touched test directories passes, and `ruff check` and `ruff format` are clean.

---

## Scope

### In scope

- The opt-in setting and its three behaviors, in the fork.
- The marker-file proof phase for gaps 1, 2 and 3.
- Unit tests that fail before and pass after, in the files listed in the frontmatter.
- The team compose pin, the `check` pin and its test.
- FR-0004 D-5 correction, the guide section, and the divergence register entry.

### Out of scope

- Changing the default behavior for any deployment that does not set the variable.
- Removing the internal roots from the allowlist for internal reads.
- Per-user dataset access control and read-only keys ([FR-0005](FR-0005-cognee-mcp-dataset-ids-for-read-only-keys.md)).
- Host-header allowlist and the UI default login ([FR-0006](FR-0006-host-allowlist-and-ui-default-login-removal.md)).
- Per-process browser sign-in secrets (`FASTAPI_USERS_*`); to be raised as its own FR.
- Any ProjectMeta change (ADR-0027, FR-0201). The human decides whether they need a pointer.
- Ingesting real database or log files to prove the gap.

---

## Affected Components

| File or module                                                                                                                                         | Change type | Notes                                                                                                                              |
| ------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `cognee/infrastructure/files/utils/local_path_safety.py`                                                                                             | Modify      | Add the strict flag and a helper for the roots a caller may ingest from. Keep `get_allowed_local_file_roots` for internal reads. |
| `cognee/tasks/ingestion/save_data_item_to_storage.py`                                                                                                | Modify      | `_resolve_local_file_uri`: raise instead of falling through to text when strict.                                                 |
| `cognee/tasks/ingestion/resolve_data_directories.py`                                                                                                 | Modify      | `_resolve_existing_local_path` and the named-file branch: apply deny rules and raise when strict.                                |
| `cognee/tasks/ingestion/ignore.py`                                                                                                                   | Modify      | A way to test one path against the built-in and global rules without a directory root.                                             |
| `cognee/api/v1/remember/routers/get_remember_router.py`                                                                                              | Modify      | Confirm the new error maps to 400 and document the setting in the endpoint docs.                                                   |
| `cognee/modules/presort/local_paths.py`                                                                                                              | Verify      | Consumes `get_allowed_local_file_roots`; must keep working.                                                                      |
| `cognee/infrastructure/files/utils/open_data_file.py`, `get_file_content_hash.py`, `cognee/tasks/ingestion/refuse_changed_existing_documents.py` | Verify      | Internal reads and checks; must not be restricted.                                                                                 |
| `distributed/deploy/team/docker-compose.yml`                                                                                                         | Modify      | Set the variable.                                                                                                                  |
| `distributed/deploy/team/cognee_team.py`                                                                                                             | Modify      | `collect_pin_mismatches` pins it.                                                                                                |
| `cognee/tests/unit/deploy/test_team_deployment.py`                                                                                                   | Modify      | Assert the compose pin.                                                                                                            |
| `cognee/tests/unit/infrastructure/files/test_local_path_safety.py`                                                                                   | Modify      | Strict-mode root tests.                                                                                                            |
| `cognee/tests/unit/tasks/ingestion/test_save_data_item_to_storage.py`                                                                                | Modify      | Strict-mode fallback tests.                                                                                                        |
| `cognee/tests/unit/tasks/ingestion/test_cogneeignore.py`                                                                                             | Modify      | Named-file deny tests; leave the existing bypass test unmodified.                                                                  |
| `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py`                                                                                      | New         | End-to-end style tests across the three behaviors.                                                                                 |
| `docs/guides/cognee-team-local-deployment.md`                                                                                                        | Modify      | Say what the server enforces and what the script enforces.                                                                         |
| `docs/divergence-register.md`                                                                                                                        | Modify      | List this FR; tag `upstream-candidate` for gaps 1 and 3 [TBD: confirm].                                                          |
| `work-orders/feature-request/FR-0004-projectmeta-local-service-compose-launcher-and-runbook.md`                                                      | Modify      | Pointer to FR-0007 and the D-5 correction.                                                                                         |

---

## Architecture Notes

- **Data flow.** A caller-supplied item passes through `save_data_item_to_storage` and `resolve_data_directories`. A local file is stored by reference, so later reads (`open_data_file`) must still be allowed to resolve paths under the data root. The strict check therefore applies at ingest entry, to items the caller named, and not to every call of `resolve_local_path`.
- **New configuration key.** One environment variable, default off. Working name `COGNEE_STRICT_INGEST_PATHS`.
- **Existing decisions kept.** FR-0003 D4 ("named files bypass filters") stays the default. The strict setting is an explicit deployment choice that overrides it for the team stack.
- **Public API.** `POST /api/v1/remember` returns 400 where it used to return 200 for a refused path, only when the setting is on.
- **ADR.** No new ADR. This corrects FR-0004 D-5. ADR-0027 may need a pointer; that is a ProjectMeta decision.
- **Upstream.** Gaps 1 and 3 are plausible upstream candidates, because any deployment that sets `COGNEE_ALLOWED_LOCAL_FILE_ROOTS` has them. Gap 2 is a design disagreement with FR-0003 D4 and stays proprietary unless upstream wants it.

---

## Security Considerations

- **Input.** The `raw_data` field is caller-controlled and is the injection and traversal surface. The existing check uses `realpath` before containment, so symlinks and `..` are handled; keep that idiom.
- **Authorization.** The feature narrows what an authenticated writer can read. It does not add or change authentication. Dataset-level access control is unchanged.
- **Secrets.** The deny list exists to keep `.env`, key files and credentials out of the graph. The system database holds hashed API keys and user records.
- **Outbound requests.** None added. `http(s)` handling and its SSRF guard are untouched.
- **File system access.** Narrower for ingest. Internal reads stay broad, so an error in the helper that separates the two could break cognee's own reads or leave the gap open. The tests must cover both directions.
- **Dependencies.** None added.
- **Residual risk.** The strict setting protects only deployments that set it. The default stays permissive. A mount whose host path is a symlink to a sensitive folder is outside the container's view and outside this change.

---

## Testing Requirements

### Unit tests

- `local_path_safety`: with strict on, the ingest-roots helper excludes `system` and `logs`; with strict off, it returns the same roots as today.
- `local_path_safety`: `get_allowed_local_file_roots` is unchanged and still includes the internal roots, so internal reads work.
- `save_data_item_to_storage`: with strict on, `/etc/hostname` and a traversal path raise `IngestionError`; with strict off they still fall through to text.
- `save_data_item_to_storage`: text that starts with `/` but is not a path is still stored as text [depends on the Open Question].
- `resolve_data_directories`: with strict on, a directly named `.env`, `*.pem` and `*_credentials*` file raises; with strict off, `test_explicitly_named_files_bypass_all_filters` still passes unmodified.
- `resolve_data_directories`: a directory walk skips the same files and logs the same skip line in both modes.
- A symlink inside an allowed root that points into `/cognee-storage/system` is refused in strict mode.

### Integration tests

- On the team stack, repeat V4's directory ingest and V13's three probe paths with the setting on. Expect the V4 result unchanged and the three probes refused.
- On the team stack, run ingest, `cognify`, `recall`, `forget` and a container re-create with the setting on. Expect no failure from internal reads.

### Manual verification steps

1. Proof phase, before any code change. In the running container, create `/cognee-storage/system/v7_marker.txt` containing a unique marker string. The human runs the REST call (keyring read) naming that path with a throwaway dataset; then `recall` the marker through the MCP tool. Record whether it comes back.
2. Create a file named `.env` containing a different marker under a configured source folder, and ingest it by direct path the same way. Record the result.
3. Ingest a marker file at `/tmp/<marker>.txt` by direct path. Record whether the dataset holds the path string or the file's content.
4. Delete each throwaway dataset with `forget`, remove the marker files one at a time, and confirm `git status` is clean.
5. After the change, repeat steps 1 to 3 with the setting on. Expect each refused with an explicit error and nothing in the dataset.
6. Repeat V4 and confirm the skip summary prints as before.

---

## Open Questions

| Question                                                                                          | Best guess / status                                                                                                                                                                                                 |
| ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Name of the setting.                                                                              | `COGNEE_STRICT_INGEST_PATHS`. [unresolved]                                                                                                                                                                        |
| Which internal roots to deny at ingest.                                                           | `system` and `logs` for certain. `data`, `cache` and `repos` [unresolved]: cognee's clone-then-ingest flow uses `repos`, and stored data is read back from `data`. Check each caller before deciding. |
| How to tell a path from text that begins with `/`.                                              | Treat a single-line string with no whitespace that starts with `/` or a drive letter as a path. [unresolved]; wrong guesses either block legitimate text or leave the fallback open.                              |
| Should a directory's own `.cogneeignore` apply to a named file in that directory?               | No; global and built-in rules only, to keep the rule simple. [unresolved]                                                                                                                                           |
| Should strict mode refuse every directly named file over REST, as the ingest script already does? | More restrictive than needed; not proposed. [unresolved]                                                                                                                                                            |
| Does the stored text for a refused path hold the path string or the file content?                 | Path string, from reading the code. Unproven until the proof phase.                                                                                                                                                 |
| Does anything else in the fork call ingestion with a path under `system` or `logs`?           | [unresolved] — search call sites before the change.                                                                                                                                                                |
| Upstream tagging for each gap.                                                                    | Gaps 1 and 3 `upstream-candidate`; gap 2 `proprietary`. [unresolved]                                                                                                                                            |

---

## References

- [FR-0004](FR-0004-projectmeta-local-service-compose-launcher-and-runbook.md): decision D-5, verification tasks V4 and V13 and their recorded results.
- [FR-0003](FR-0003-cogneeignore-directory-ingestion-filter.md): decision D4, named files bypass filters.
- [FR-0005](FR-0005-cognee-mcp-dataset-ids-for-read-only-keys.md) and [FR-0006](FR-0006-host-allowlist-and-ui-default-login-removal.md): neighboring hardening.
- `cognee/infrastructure/files/utils/local_path_safety.py`, `cognee/tasks/ingestion/save_data_item_to_storage.py`, `cognee/tasks/ingestion/resolve_data_directories.py`, `cognee/tasks/ingestion/ignore.py`, `cognee/api/v1/remember/routers/get_remember_router.py`.
- `distributed/deploy/team/docker-compose.yml`, `distributed/deploy/team/cognee_team.py`, `distributed/deploy/team/global.cogneeignore`, `scripts/cognee_ingest.py`.
- OWASP Top 10: A01 Access Control, A04 Insecure Design (fail secure), A05 Misconfiguration.
