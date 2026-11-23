---
name: FR-0019-strict-ingest-upload-and-orphan-dataset-completeness
primary: cognee/tasks/ingestion/save_data_item_to_storage.py
tests: cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py, cognee/tests/integration/tasks/test_strict_ingest_no_orphan_dataset.py
skills:
status: implemented
priority: High
sprint:
assignee: John Castano
completed_on: 2026-11-13
completion_evidence: "All 14 acceptance criteria met by automated tests on branch feature/FR-0019-strict-ingest-upload-and-orphan-dataset-completeness: cognee/tasks/ingestion/strict_ingest_preflight.py; cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py (32 pass); cognee/tests/integration/tasks/test_strict_ingest_no_orphan_dataset.py (24 pass). Manual Docker verification (steps 0-8) run 2026-11-14 by John Castano on image cognee-team:dev sha256:2274d97803003ce075e18b9cd6e062a69b53e5e68e2d0105de5cd037440505c3, built 2026-11-14T01:21Z from HEAD 0ef4cedc3 plus the uncommitted FR-0019 working tree: all steps passed; evidence files in ~/fr0019-evidence (see the evidence checklist in the work order)."
workstream_action_item_ref:
---

# Feature Request: Close the strict-ingest upload and orphan-dataset gaps

**ID:** FR-0019
**Status:** Implemented (2026-11-13)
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

Evidence was gathered on 2026-11-13. Test commands are at the end of this section. Each item cites the
code that implements it and the tests that prove it. HTTP-level means a request through the real
`/api/v1/add` and `/api/v1/remember` routers against isolated local stores.

- [x] **AC1 — denied uploads return 400 naming rule source and pattern** (`.env`, `.env.local`,
      `id_rsa.pem`, `aws_credentials.json`, through `/api/v1/remember` and `/api/v1/add`).
      Code: `cognee/tasks/ingestion/strict_ingest_preflight.py:36` (`enforce_upload_filename_policy`), called at
      `cognee/tasks/ingestion/save_data_item_to_storage.py:108`; rule helper `cognee/tasks/ingestion/ignore.py:287`.
      Tests: `cognee/tests/integration/tasks/test_strict_ingest_no_orphan_dataset.py:103` `test_strict_denied_upload_is_400_and_creates_no_dataset` (5 names x 2 endpoints, asserts
      HTTP 400, `denied by ingest rules` in the body, the file content absent from the body);
      `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:133` (saver, 7 names); `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:142` (message names source `built-in` and pattern `*_credentials*`).
- [x] **AC2 — the same uploads are accepted when strict mode is false.**
      Tests: `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:172` `test_non_strict_denied_upload_still_saved` (5 names);
      `cognee/tests/integration/tasks/test_strict_ingest_no_orphan_dataset.py:203` (`/api/v1/add`, HTTP 200, dataset created);
      `cognee/tests/integration/tasks/test_strict_ingest_no_orphan_dataset.py:217` (`/api/v1/remember`, HTTP 200, dataset created; cognify stubbed because the suite has no LLM).
- [x] **AC3 — a safe upload (`notes.md`) still ingests in strict mode.**
      Tests: `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:165` `test_strict_safe_upload_is_saved`; `cognee/tests/integration/tasks/test_strict_ingest_no_orphan_dataset.py:189` (`/api/v1/add`, HTTP 200, dataset created).
- [x] **AC4 — a traversal-shaped upload name (`../../.env`) is denied by the same rule.**
      Code: `cognee/tasks/ingestion/ignore.py:287` drops `.`/`..` segments and treats backslashes as separators, then
      reuses `check_named_file_deny_rules`; the refusal happens before `save_data_to_file_detailed`, so nothing is stored.
      Tests: `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:133` (`../../.env`, `..\..\.env`, `sub/dir/.ENV`); `cognee/tests/integration/tasks/test_strict_ingest_no_orphan_dataset.py:103` (`../../.env` over HTTP, both endpoints).
- [x] **AC5 — a refused path-shaped `raw_data` entry (outside roots, managed cognee root, missing file, denied
      named file) leaves the dataset list unchanged.**
      Code: `cognee/tasks/ingestion/strict_ingest_preflight.py:48` (`_preflight_string`) and `:69`
      (`preflight_strict_ingest`), called at `cognee/api/v1/add/add.py:241` and `cognee/api/v1/remember/remember.py:1413`,
      both before dataset resolution.
      Tests: `cognee/tests/integration/tasks/test_strict_ingest_no_orphan_dataset.py:138` `test_strict_refused_path_is_400_and_creates_no_dataset` (4 classes x 2 endpoints; HTTP 400 and
      dataset names equal before and after); `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:178` (each class, plus a traversal probe);
      `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:296` and `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:309` (`resolve_authorized_user_dataset(s)` is never awaited).
- [x] **AC6 — a refused upload in strict mode creates no dataset.**
      Tests: `cognee/tests/integration/tasks/test_strict_ingest_no_orphan_dataset.py:103` (asserts names equal before and after, and `orphan_probe` absent).
- [x] **AC7 — a mixed request with one disallowed item is rejected atomically before any dataset exists.**
      Tests: `cognee/tests/integration/tasks/test_strict_ingest_no_orphan_dataset.py:155` `test_strict_mixed_request_is_refused_atomically` (safe upload + `.env` upload + safe path: HTTP 400,
      no dataset); `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:222` `test_preflight_is_atomic_one_bad_item_refuses_the_request`.
- [x] **AC8 — `content_type='code'` preflights local repository paths; remote git URLs are not treated as local paths.**
      Code: `cognee/tasks/ingestion/strict_ingest_preflight.py:87` (`preflight_strict_code_repos`), called at
      `cognee/api/v1/remember/remember.py:1411`.
      Tests: `cognee/tests/integration/tasks/test_strict_ingest_no_orphan_dataset.py:175` (`/etc` as repo: HTTP 400, no dataset); `cognee/tests/integration/tasks/test_strict_ingest_no_orphan_dataset.py:237` (remote GitHub URL is not refused by the
      preflight and the existing route runs: dataset created, clone stubbed); `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:278`.
- [x] **AC9 — session memory (`session_id`) is not preflighted; path-shaped text is stored as text.**
      Code: `cognee/api/v1/remember/remember.py:1412` (`elif preflight_content_type is None and session_id is None`).
      Tests: `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:328` `test_remember_session_memory_is_not_preflighted` (strict mode on, `"/etc/hostname"` with a
      `session_id`: `status == "session_stored"` and the session cache received the string unchanged).
- [x] **AC10 — non-strict mode keeps its dataset-creation and ingestion behavior.**
      Code: every new function returns first when `is_strict_ingest_paths_enabled()` is false
      (`strict_ingest_preflight.py:38,76,93`; `resolve_data_directories.py:104`).
      Tests: `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:233` `test_preflight_is_a_noop_outside_strict_mode`; `cognee/tests/integration/tasks/test_strict_ingest_no_orphan_dataset.py:203` and `cognee/tests/integration/tasks/test_strict_ingest_no_orphan_dataset.py:217`.
- [x] **AC11 — unit tests cover upload deny, preflight rejection, safe uploads, traversal-shaped names, session bypass,
      and non-strict compatibility.** Tests: `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:133` (upload deny, traversal), `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:178` (preflight rejection),
      `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:165` and `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:200` (safe), `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:328` (session), `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:172` and `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:233` (non-strict), and `cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:240`
      (preflight and the pipeline agree on every input: the resolver then saver for strings, the saver for uploads).
- [x] **AC12 — an integration/HTTP test asserts a refused request leaves no new dataset.**
      Tests: `cognee/tests/integration/tasks/test_strict_ingest_no_orphan_dataset.py` (24 tests; the dataset-name set is read from the relational DB before and after every refused
      request). With the preflight calls reverted in `add()` and `remember()`, 6 of the then 8 tests failed, so the tests
      detect the bug.
- [x] **AC13 — the existing strict-ingest suite and the broader unit suite pass.**
      Evidence: `cognee/tests/unit` (excluding `unit/eval_framework`, which needs the optional `plotly`) gives
      7924 passed, 62 skipped, 4 xfailed, 14 failed. The 14 failures are all in `cognee/tests/unit/modules/observability/`
      and need the optional `tracing` extra (12 raise `OpenTelemetry packages are required for tracing`); the same 14
      fail with this change stashed. The existing strict-ingest tests (`cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py:29`-`:90`) and
      `cognee/tests/unit/api` plus `cognee/tests/unit/tasks/ingestion` (1293 passed, 0 failed) pass.
      Caveat: run the suite with a clean environment (command below). A developer `.env` containing
      `COGNEE_STRICT_INGEST_PATHS=true` leaks into unrelated tests (cognee and `litellm` both load it), which turned 51
      tests red in this checkout before and after the change.
- [x] **AC14 — documentation states that strict mode covers upload filenames, that MCP API mode relies on server-side
      enforcement, and that local source changes require `uv run` (or a tool reinstall).**
      Evidence: `docs/guides/cognee-team-local-deployment.md:584` (upload coverage), `:595` (MCP API mode relies on the
      server; local mode is outside the path policy), `:600` (`uv run`); `.env.template` (strict-mode note).
      Deviation recorded: the "Affected Components" table also listed `cognee-mcp/README.md` and `CONTRIBUTING.md`.
      Both are upstream documents and the fork does not edit upstream documentation in place (FR-0022), so the same
      statements live in the fork guide instead.

Commands used (from the repository root; the empty env file keeps a developer `.env` out of the run):

```bash
: > /tmp/empty.env
export COGNEE_ENV_FILE=/tmp/empty.env LITELLM_MODE=PRODUCTION LLM_API_KEY=dummy-key
uv run pytest cognee/tests/unit/tasks/ingestion/test_strict_ingest_paths.py -q
uv run pytest cognee/tests/integration/tasks/test_strict_ingest_no_orphan_dataset.py -q   # about 4 minutes
uv run pytest cognee/tests/unit --ignore=cognee/tests/unit/eval_framework -q               # about 8 minutes
```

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

These eight steps prove the change on the real Docker image. They were **run on 2026-11-14 and all
passed** (results in the evidence checklist at the end of this section). They are not acceptance
criteria; the criteria are met by the automated tests, and these steps confirm the behaviour on the
shipped image.

Written for macOS (zsh or bash), run from the repository root. On Windows, use the PowerShell
equivalents from [the team guide](../../docs/guides/cognee-team-local-deployment.md); this procedure
has not been run there (the 2026-11-14 run was on macOS).

**Rules for the evidence.** Every probe file is harmless (`not-a-secret`); never put a real `.env`
anywhere near these commands. Do not run `printenv` without a variable name, and do not paste your API
key. Never call `DELETE /api/v1/datasets` without an id: that endpoint deletes every dataset you own.
Save command output exactly as printed.

**Before you start.** You need Docker running, the team keyring items (see the guide, steps 3 to 5, if
this is a fresh machine), and at least one `--source` folder. Use a throwaway one: `SRC1` below is
mounted read-only at `/sources/1`. Extraction needs either LLM credentials in the shell you run `up`
from, or the keyless GLiNER path (the first run downloads a model of about 750 MB, so step 5 can take
minutes).

#### Step 0. Shell setup (once, in one terminal; reuse that terminal for all steps)

```bash
export EVID=~/fr0019-evidence && mkdir -p "$EVID"
export API=http://127.0.0.1:8000
export SRC1=~/Documents/fr0019-source && mkdir -p "$SRC1"
export PROBE="$(mktemp -d)"

# Authenticated curl: the key goes through a pipe, never your history or process list.
cgw() { uv run --with keyring python -c "import keyring; print('X-Api-Key: ' + keyring.get_password('cognee-team', 'COGNEE_WRITE_API_KEY'))" | curl -sS -H @- "$@"; }
# Sorted dataset names, one JSON line.
dsnames() { cgw "$API/api/v1/datasets" | python3 -c "import sys,json; print(json.dumps(sorted(d['name'] for d in json.load(sys.stdin))))"; }

git rev-parse HEAD | tee "$EVID/0-git-head.txt"
git status --short | tee "$EVID/0-git-status.txt"
```

`COGNEE_WRITE_API_KEY` is the owner key from the guide's first-run bootstrap. If `cgw` prints a keyring
error, finish the guide's step 5 first.

#### Step 1. Rebuild the local team image

```bash
docker build -t cognee-team:dev . 2>&1 | tail -n 5 | tee "$EVID/1-build-tail.txt"
docker image inspect cognee-team:dev --format '{{.Id}} {{.Created}}' | tee "$EVID/1-image-id.txt"
docker run --rm --entrypoint python cognee-team:dev -c \
  "import cognee.tasks.ingestion.strict_ingest_preflight as m; print('preflight module present:', m.__name__)" \
  2>&1 | tail -n 1 | tee "$EVID/1-image-has-change.txt"
```

Pass: the build ends without error and the last file prints `preflight module present:
cognee.tasks.ingestion.strict_ingest_preflight`. If it fails with `ModuleNotFoundError`, the image was
not built from this checkout; stop here.

#### Step 2. Recreate the container in strict mode and confirm health

```bash
# Add LLM_PROVIDER / LLM_MODEL / LLM_API_KEY in front of the command if you have them (see the guide); omit for keyless.
# `up` replaces all three source slots, so also pass every other --source you normally use.
uv run --with keyring distributed/deploy/team/cognee_team.py up \
  --image cognee-team:dev --skip-check --source "$SRC1" 2>&1 | tail -n 8 | tee "$EVID/2-up.txt"
curl -s "$API/health" | tee "$EVID/2-health.txt"; echo
docker exec cognee-team printenv COGNEE_STRICT_INGEST_PATHS COGNEE_ALLOWED_LOCAL_FILE_ROOTS | tee "$EVID/2-strict-env.txt"
docker inspect cognee-team --format 'container image: {{.Config.Image}} {{.Image}}' | tee "$EVID/2-container-image.txt"
uv run --with keyring distributed/deploy/team/cognee_team.py check 2>&1 | tail -n 5 | tee "$EVID/2-check.txt"
```

Pass: `/health` contains `"health":"healthy"`; `2-strict-env.txt` shows `true` then `/sources`;
the image id in `2-container-image.txt` equals the id in `1-image-id.txt`; `check` reports no failure.

#### Step 3. Record the dataset list before any probe

```bash
dsnames | tee "$EVID/3-datasets-before.txt"
```

Pass: one JSON line, for example `[]` or `["main_dataset"]`. This is the baseline for steps 4 and 6.

#### Step 4. Upload a harmless file named `.env` (must be refused, no dataset created)

```bash
printf 'FR0019_PROBE=not-a-secret\n' > "$PROBE/.env"
cgw -w '\nHTTP %{http_code}\n' -X POST "$API/api/v1/remember" \
  -F "datasetName=fr0019_probe_denied" -F "data=@$PROBE/.env;filename=.env" \
  | tee "$EVID/4-remember-env.txt"
dsnames | tee "$EVID/4-datasets-after.txt"
diff "$EVID/3-datasets-before.txt" "$EVID/4-datasets-after.txt" && echo "DATASETS UNCHANGED" | tee "$EVID/4-diff.txt"
```

Pass: `4-remember-env.txt` ends `HTTP 400` and its body contains `Uploaded file is denied by ingest
rules (` followed by the rule that matched and `: .env)`. On the team stack the label is
`global-cogneeignore` (the team `global.cogneeignore` also lists `.env`, and the last matching rule
is the one reported); a stack without that file reports `built-in`; the diff prints `DATASETS UNCHANGED`; `fr0019_probe_denied` is not in the list.

Repeat for the other names and for `/api/v1/add`, each of which must also give `HTTP 400`:

```bash
for name in .env .env.local id_rsa.pem aws_credentials.json ../../.env; do
  printf 'FR0019_PROBE=not-a-secret\n' > "$PROBE/probe.bin"
  for ep in remember add; do
    code=$(cgw -o /dev/null -w '%{http_code}' -X POST "$API/api/v1/$ep" \
      -F "datasetName=fr0019_probe_denied" -F "data=@$PROBE/probe.bin;filename=$name")
    echo "$ep  $name  HTTP $code"
  done
done | tee "$EVID/4-name-matrix.txt"
dsnames | diff "$EVID/3-datasets-before.txt" - && echo "DATASETS UNCHANGED" | tee -a "$EVID/4-name-matrix.txt"
```

Pass: ten lines, all `HTTP 400`, then `DATASETS UNCHANGED`.

#### Step 5. Upload `notes.md` (must succeed and be recallable)

```bash
printf '# FR-0019 probe\nThe zebra codeword is FR19-ZEBRA-7731.\n' > "$PROBE/notes.md"
cgw -w '\nHTTP %{http_code}\n' -X POST "$API/api/v1/remember" \
  -F "datasetName=fr0019_probe_ok" -F "data=@$PROBE/notes.md;filename=notes.md" \
  | tee "$EVID/5-remember-notes.txt"
dsnames | tee "$EVID/5-datasets-after.txt"
cgw -w '\nHTTP %{http_code}\n' -X POST "$API/api/v1/recall" -H 'Content-Type: application/json' \
  -d '{"query":"What is the zebra codeword?","datasets":["fr0019_probe_ok"]}' \
  | tee "$EVID/5-recall.txt"
```

Pass: the remember call ends `HTTP 200` (it can take minutes); `fr0019_probe_ok` is in the list; the
recall ends `HTTP 200` and its body contains `FR19-ZEBRA-7731`. If remember answers `409` with an
extraction or provider error, that is an environment problem (LLM or model download), not an FR-0019
failure: paste the body and tell me, and use `POST /api/v1/add` instead to prove the dataset is created.

#### Step 6. Send a path outside the allowed roots (must be refused, no dataset created)

```bash
dsnames | tee "$EVID/6-datasets-before.txt"
cgw -w '\nHTTP %{http_code}\n' -X POST "$API/api/v1/remember" \
  -F "datasetName=fr0019_probe_path" -F "raw_data=/etc/hostname" | tee "$EVID/6-outside-roots.txt"
dsnames | diff "$EVID/6-datasets-before.txt" - && echo "DATASETS UNCHANGED" | tee "$EVID/6-diff.txt"
```

Pass: `HTTP 400`, body contains `outside allowed ingest roots`, and `DATASETS UNCHANGED`.

Also check the other three refusal classes. The named-file probe needs a harmless file in your source
folder, which you remove in step 8:

```bash
printf 'FR0019_PROBE=not-a-secret\n' > "$SRC1/.env.fr0019probe"
for entry in /cognee-storage/system /sources/1/missing.md /sources/1/.env.fr0019probe; do
  code=$(cgw -o /dev/null -w '%{http_code}' -X POST "$API/api/v1/remember" \
    -F "datasetName=fr0019_probe_path" -F "raw_data=$entry")
  echo "$entry  HTTP $code"
done | tee "$EVID/6-other-classes.txt"
dsnames | diff "$EVID/6-datasets-before.txt" - && echo "DATASETS UNCHANGED" | tee -a "$EVID/6-other-classes.txt"
```

Pass: three lines, each `HTTP 400` (managed root, missing file, denied named file), then `DATASETS UNCHANGED`.

#### Step 7. Prove non-strict mode still accepts the `.env` upload

The team Compose file pins `COGNEE_STRICT_INGEST_PATHS: "true"` and `cognee_team.py check` fails if it
is anything else, so do **not** edit the team stack. Run a separate, disposable container of the same
image on port 8100 with no auth and its own empty storage (`--rm` discards it):

```bash
docker run -d --rm --name cognee-fr0019-nonstrict -p 127.0.0.1:8100:8100 \
  -e HTTP_PORT=8100 -e BIND_ADDRESS=0.0.0.0 -e COGNEE_STRICT_INGEST_PATHS=false \
  -e REQUIRE_AUTHENTICATION=false -e ENABLE_BACKEND_ACCESS_CONTROL=false \
  -e ALLOWED_HOSTS=localhost,127.0.0.1 -e TELEMETRY_DISABLED=1 \
  -e EMBEDDING_PROVIDER=fastembed -e EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 \
  -e FASTEMBED_CACHE_PATH=/app/.cache/fastembed cognee-team:dev | tee "$EVID/7-container-id.txt"
until curl -sf http://127.0.0.1:8100/health >/dev/null; do sleep 3; done; echo healthy | tee "$EVID/7-health.txt"
docker exec cognee-fr0019-nonstrict printenv COGNEE_STRICT_INGEST_PATHS | tee "$EVID/7-strict-env.txt"

printf 'FR0019_PROBE=not-a-secret\n' > "$PROBE/.env"
for ep in add remember; do
  extra=(); [ "$ep" = remember ] && extra=(-F run_in_background=true)
  curl -sS -w '\nHTTP %{http_code}\n' -X POST "http://127.0.0.1:8100/api/v1/$ep" \
    -F "datasetName=fr0019_probe_compat" -F "data=@$PROBE/.env;filename=.env" "${extra[@]}"
done | tee "$EVID/7-env-accepted.txt"
curl -sS http://127.0.0.1:8100/api/v1/datasets | tee "$EVID/7-datasets.txt"; echo
```

Pass: `7-strict-env.txt` shows `false`; both calls end `HTTP 200`; `fr0019_probe_compat` appears in
`7-datasets.txt`. (The same upload was `HTTP 400` against the strict stack in step 4.)

#### Step 8. Clean up and confirm the strict stack is still strict

```bash
docker stop cognee-fr0019-nonstrict | tee "$EVID/8-stop-nonstrict.txt"

# Delete only the probe datasets, one id at a time.
cgw "$API/api/v1/datasets" | python3 -c "import sys,json; [print(d['id'], d['name']) for d in json.load(sys.stdin) if d['name'].startswith('fr0019_probe')]" \
  | tee "$EVID/8-probe-datasets.txt"
while read -r id name; do
  cgw -o /dev/null -w "$name HTTP %{http_code}\n" -X DELETE "$API/api/v1/datasets/$id"
done < "$EVID/8-probe-datasets.txt" | tee "$EVID/8-cleanup.txt"

rm -rf "$PROBE"; rm -f "$SRC1/.env.fr0019probe"
dsnames | tee "$EVID/8-datasets-final.txt"
diff "$EVID/3-datasets-before.txt" "$EVID/8-datasets-final.txt" && echo "BASELINE RESTORED" | tee "$EVID/8-restored.txt"
docker exec cognee-team printenv COGNEE_STRICT_INGEST_PATHS | tee "$EVID/8-strict-env.txt"
uv run --with keyring distributed/deploy/team/cognee_team.py check 2>&1 | tail -n 3 | tee "$EVID/8-check.txt"
docker ps --filter name=cognee-fr0019 --format '{{.Names}}' | tee "$EVID/8-leftover-containers.txt"
```

Pass: each cleanup line is `HTTP 200` or `HTTP 204`; `BASELINE RESTORED`; `8-strict-env.txt` shows
`true`; `check` reports no failure; `8-leftover-containers.txt` is empty. If the final diff shows a
dataset that existed before you started, do not delete it; tell me instead. The probe folders under
`~/fr0019-evidence` are yours to keep or delete.

#### Evidence checklist

Fill this in (or send me the `~/fr0019-evidence` folder contents, which contain no secrets by
construction) and I will record it in `completion_evidence`.

| Step | Evidence file(s) | Expected | Result (pass/fail, UTC time) |
| ---- | ---------------- | -------- | ---------------------------- |
| 0 | `0-git-head.txt`, `0-git-status.txt` | Commit and tree state of the build | **Pass.** HEAD `0ef4cedc3f666b19c9a42f31523fe86ad0cb661d` plus the 13 uncommitted FR-0019 files; recorded 2026-11-14T01:18Z |
| 1 | `1-image-id.txt`, `1-image-has-change.txt` | Image built; preflight module present | **Pass.** `sha256:2274d978...0505c3`, created 2026-11-14T01:21:33Z; `preflight module present: cognee.tasks.ingestion.strict_ingest_preflight`; 2026-11-14T01:24Z |
| 2 | `2-health.txt`, `2-strict-env.txt`, `2-container-image.txt`, `2-check.txt` | Healthy; strict `true`; image id matches step 1 | **Pass.** `{"status":"ready","health":"healthy","version":"1.6.2-local"}`; strict `true`, roots `/sources`; container image id equals step 1; sources 1-3 mounted in the real slot order; `check` printed nothing (it is silent on success and prints `ERROR:` and exits 1 on failure); 2026-11-14T18:07-18:09Z |
| 3 | `3-datasets-before.txt` | Baseline dataset list | **Pass.** Nine pre-existing datasets recorded; 2026-11-14T18:10Z |
| 4 | `4-remember-env.txt`, `4-diff.txt`, `4-name-matrix.txt` | `.env` upload `HTTP 400` with rule named; ten `HTTP 400`; datasets unchanged | **Pass.** `HTTP 400`, `Uploaded file is denied by ingest rules (global-cogneeignore: .env)`; all ten matrix lines `HTTP 400`; `DATASETS UNCHANGED` after both; 2026-11-14T18:11-18:12Z |
| 5 | `5-remember-notes.txt`, `5-recall.txt` | `HTTP 200`; recall contains `FR19-ZEBRA-7731` | **Pass.** remember `HTTP 200`, `status: completed`, 1 item, 45.6 s; `fr0019_probe_ok` listed; recall `HTTP 200` returned the `notes` chunk containing `FR19-ZEBRA-7731`; 2026-11-14T18:14Z |
| 6 | `6-outside-roots.txt`, `6-diff.txt`, `6-other-classes.txt` | Four path refusals `HTTP 400`; datasets unchanged | **Pass.** `/etc/hostname` `HTTP 400` (`outside allowed ingest roots or targets a managed cognee root`); managed root, missing file and denied named file each `HTTP 400`; `DATASETS UNCHANGED` after both; 2026-11-14T18:14-18:15Z |
| 7 | `7-strict-env.txt`, `7-env-accepted.txt` | Strict `false`; `.env` upload `HTTP 200` | **Pass.** Strict `false`; `add` `HTTP 200` (`PipelineRunCompleted`) and `remember` `HTTP 200` (background, `running`); `fr0019_probe_compat` created 2026-11-14T18:17:30Z in the disposable container, which `--rm` discarded on stop |
| 8 | `8-cleanup.txt`, `8-restored.txt`, `8-strict-env.txt`, `8-check.txt` | Probes deleted; baseline restored; strict still `true` | **Pass.** `fr0019_probe_ok HTTP 200` (the only probe dataset left on the team stack); `BASELINE RESTORED`; strict `true`; `check` silent (pass); no leftover containers; 2026-11-14T18:18Z |

**Evidence notes (2026-11-14).**

- The image was built from the uncommitted working tree (HEAD `0ef4cedc3` plus the changes listed in
  `0-git-status.txt`). No Python file under `cognee/` was modified after the build (checked by
  modification time), so the image holds the code that the criteria cite. Re-run steps 1 to 6 once
  the change is committed if a commit-pinned record is needed.
- The `.env` upload was refused by the team `global.cogneeignore` rule, not the built-in one, because
  both match and the later (global) rule is the one reported. Either label proves the deny.
- Step 4 first-upload and step 6 first block were each run twice. The repeats were refused and
  changed nothing.
- Steps 4 and 6 checked the HTTP status for the named-file and managed-root refusals; the message
  text of those two bodies was not captured (the integration tests assert it).
- Timestamps are UTC, derived from the evidence files' modification times (local time was UTC-8).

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

## Implementation note (2026-11-13)

Code landed on branch `feature/FR-0019-strict-ingest-upload-and-orphan-dataset-completeness` (not yet
committed or merged when this note was written). Status is `implemented` because all 14 acceptance criteria
are met; the manual Docker verification below was run on 2026-11-14 and passed.

- Upload deny: `enforce_upload_filename_policy` (new `cognee/tasks/ingestion/strict_ingest_preflight.py`)
  is called from `save_data_item_to_storage_detailed`; the rule helper is
  `check_upload_filename_deny_rules` in `ignore.py`, which wraps `check_named_file_deny_rules`
  after normalizing backslashes and dropping `.`/`..` segments.
- Preflight: `preflight_strict_ingest` and `preflight_strict_code_repos` run in `add()` and in
  `remember()` (before migrations and dataset resolution). `resolve_data_directories.py` exposes
  `refuse_denied_named_file` so the resolver and preflight share one rule.
- The preflight was verified against the pipeline's real order (`resolve_data_directories`, then
  the saver); the saver alone does not deny named local files.
- Behavior change to know about: in strict mode the `content_type='code'` route now also requires a local
  repository path to sit under the configured roots (managed cognee roots denied); before, it only used the
  looser internal allowlist.
- Docs: see AC14 for the deviation on `cognee-mcp/README.md` and `CONTRIBUTING.md`.
- Tests: 26 new unit tests in `test_strict_ingest_paths.py` (32 in the file) and 24 integration tests.

## Metadata note (FR-0022, 2026-11-13)

Written before implementation and superseded by the implementation note above for the code
parts: upload filename denial and preflight validation have landed, the Docker verification has
not been run, and legacy orphan-dataset cleanup stays out of scope. Its proposed edit to `cognee-mcp/README.md` conflicts with the fork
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
