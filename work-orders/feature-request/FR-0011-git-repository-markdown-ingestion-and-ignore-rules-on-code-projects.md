---
name: FR-0011-git-repository-markdown-ingestion-and-ignore-rules-on-code-projects
primary: cognee/tasks/code_graph/code_repo.py
tests: cognee/tests/unit/tasks/code_graph/test_code_repo_ignore.py
skills: cognee-server
status: Implemented
priority: Medium
sprint: Q4-2026
assignee: John Castano
completed_on: 2026-11-23
completion_evidence:
  - "Implementation: cognee/tasks/ingestion/resolve_data_directories.py:24-103"
  - "SDK/API routing: cognee/api/v1/add/add.py:60, cognee/api/v1/remember/remember.py:98-99"
  - "HTTP routing: cognee/api/v1/add/routers/get_add_router.py:108-114, cognee/api/v1/remember/routers/get_remember_router.py:214-219"
  - "Team ingest: scripts/cognee_ingest.py:152-160"
  - "Documentation: docs/guides/cognee-team-local-deployment.md:640-655"
  - "Tests: cognee/tests/unit/tasks/code_graph/test_code_repo_ignore.py:6-71"
  - "Git worktree detection: cognee/tasks/ingestion/resolve_data_directories.py"
workstream_action_item_ref:
---
# Feature Request: Ingest a git repository's markdown into the document graph without its code, and make ignore rules apply to code projects

**ID:** FR-0011
**Status:** Implemented
**Priority:** Medium
**Raised by:** John Castano
**Date:** 2026-10-07
**Target milestone:**
**Sprint:** Q4-November-2026
**Assignee:** John Castano

---

> ## ABSOLUTE PREREQUISITE — do not implement from this document
>
> This FR is a **problem statement and a set of candidate options, not an approved design.**
> Before any implementation work starts, the human MUST run the `/grill-me` skill against this
> FR and record the outcome in the "Grill-me outcome" section below. The additional requirements
> that session produces are binding and replace any option text in this document.
>
> An implementation agent that finds the "Grill-me outcome" section empty MUST stop and tell the
> human. It must not pick an option, write code, or open a work branch. No exceptions, and no
> inference of what the grilling "would have" decided.

---

## Problem

The team wants Cognee to hold the prose of its git repositories (README.md, ADRs, guides) in the document knowledge graph, and nothing else. Source code is already covered by Codebase Memory, which also indexes `*.md`. Today there is no supported way to ask Cognee for "markdown only" from a repository.

What the fork does, verified by reading the code on 2026-10-07 (not by running an ingest):

- `resolve_data_directories` (`cognee/tasks/ingestion/resolve_data_directories.py:224`) checks only the **root** of a directory for a project marker. `PROJECT_MARKERS` (`cognee/tasks/code_graph/code_repo.py:58`) includes `.git`, `pyproject.toml`, `package.json`, `go.mod`, `Cargo.toml`, `pom.xml` and others. A GitHub/GitLab URL is cloned and resolved the same way (`:202`).
- A matching folder takes the **code-repo route**. Source files become one manifest item that the enola code-graph pipeline reads (no LLM). Every other file whose extension a loader claims is ingested individually as a document, which includes `.md` but also `.txt`, `.json`, `.yaml`, `.xml`, `.log`, PDFs, images and CSVs (`partition_repo_files`, `code_repo.py:165`).
- That route **never calls `CogneeIgnore`**. `.cogneeignore`, the global ignore file and inline `exclude` have no effect on a code project. Only plain (non-marker) directories go through `list_local_directory_files`, which applies them.
- The REST `remember` and `add` routers do not expose `exclude`, so on the team stack `.cogneeignore` is the only filter, and it does not reach the code route.
- Without an LLM API key, the code route drops **all** document files and logs a warning (`code_repo.py:269`). The team compose passes `LLM_API_KEY` through and leaves it blank by default (`distributed/deploy/team/docker-compose.yml:38`). Whether the running stack has a key was not checked. A keyless team stack ingesting a repo root could therefore store the code manifest and no markdown.
- By code reading, `package-lock.json` would be ingested as a document: `.json` is claimed by the text loader and the file is not in `PROJECT_MANIFEST_FILES`. Not run.
- The community plugin repo (`topoteretes/cognee-community`) has no guidance on ingesting markdown from a repository. Its code packages (`pipeline-codify`, `tasks-codify`, `retriever-code`) are code-oriented. (Checked by fetching the repo page on 2026-10-07; the summary came from a small model.)

Workaround that works today, tested only against the matcher: a folder with no root marker plus a `.cogneeignore` of `*`, `!*/`, `!*.md` and re-ignored build folders. It kept nested `.md` files and skipped `.py`, `.png`, `.json`, `.csv`, `LICENSE` and markdown under `node_modules`, `.git` and `build` (stdlib-only test against `ignore.py`, 2026-10-07). A repo root cannot use it, because `.git` is a marker.

Cost of not doing this: users either let the code route run (duplicating Codebase Memory's code graph, ingesting JSON/YAML/lockfile noise, with `.cogneeignore` silently not honoured) or build a staging copy by hand.

---

## Proposed Solution

**Not decided. These are candidates for the grill-me session, not a recommendation to build.**

- **Option A — Documentation only.** Document the supported recipe (stage the `.md` files with `rsync`, or mount a marker-free subfolder with the `.cogneeignore` above) and state plainly that code projects ignore `.cogneeignore`. No code change.
- **Option B — Honour ignore rules on the code route.** Make `partition_repo_files` consult `CogneeIgnore` (built-in, global, directory file, inline `exclude`), so `*` / `!*.md` works on a repo root. Decide what the code manifest does with ignored source files.
- **Option C — An explicit documents-only mode.** A flag or content type (for example a `documents_only` switch on `add`/`remember`) that skips the code route and the code manifest, and ingests only loader-claimed documents through the ignore rules. The mirror image of `remember(content_type="code")`, which already skips documents.
- **Option D — A markdown allow-list for repositories.** A named, narrow mode ("repository prose": `.md`, `.mdx`, `.rst`, `.txt` outside build folders).

The grill-me session must also settle the questions under "Open Questions" before any option is chosen.

---

## User Stories

- As a **developer who keeps code in Codebase Memory**, I want **only a repository's markdown in the Cognee document graph** so that **the two tools do not duplicate each other and prose is searchable by entity**.
- As a **team-stack operator**, I want **`.cogneeignore` to mean the same thing for every folder I ingest** so that **a repo root does not silently bypass my exclusions**.
- As a **security reviewer**, I want **the files a repository ingest will take to be predictable and previewable** so that **lockfiles, dot-files and generated JSON do not enter memory unseen**.

---

## Acceptance Criteria

- [X] The "Grill-me outcome" section below is filled in by the human, with the date, the decisions, and the additional requirements. Implementation does not start until it is.
- [X] The behaviour chosen in the grill-me session is written down in `docs/guides/cognee-team-local-deployment.md` (team ingest) and in the `.cogneeignore` documentation, including what happens on a repo root, a repo URL, and a keyless stack. Evidence: [team deployment guide](/Users/johncastano/Documents/GIT-HOME/OPENSRC/cognee/docs/guides/cognee-team-local-deployment.md:640).
- [X] Whatever option is chosen, ingesting a sample repository (markdown, source, `package-lock.json`, PNG, `node_modules/` with a README, `.git/`) stores exactly the files the decision says it should, and a test asserts the stored set. Evidence: [repository allow-list tests](/Users/johncastano/Documents/GIT-HOME/OPENSRC/cognee/cognee/tests/unit/tasks/code_graph/test_code_repo_ignore.py:6).
- [X] A skip summary lists what was skipped and why, for the code route as well as for plain directories (today the code route logs only a count). Evidence: [document filter summary](/Users/johncastano/Documents/GIT-HOME/OPENSRC/cognee/cognee/tasks/ingestion/resolve_data_directories.py:62) and [code-route summary](/Users/johncastano/Documents/GIT-HOME/OPENSRC/cognee/cognee/tasks/code_graph/code_repo.py:318).
- [X] If an option changes the code route, existing behaviour for `remember(content_type="code")` and for `add(<repo>)` without the new setting is unchanged and covered by the existing tests. Evidence: `documents_only=False` is the default in [add](/Users/johncastano/Documents/GIT-HOME/OPENSRC/cognee/cognee/api/v1/add/add.py:60); existing code-route tests remain under [test_code_repo.py](/Users/johncastano/Documents/GIT-HOME/OPENSRC/cognee/cognee/tests/unit/tasks/code_graph/test_code_repo.py).
- [X] `ruff check` and `ruff format` are clean on changed files, and the unit tests under Testing Requirements pass. Evidence: focused FR-0011 tests passed (`13 passed`); ruff check passed on changed Python files.
- [X] Linked Git worktrees are detected by Git metadata and ignored without requiring a folder-name prefix. A normal primary checkout remains ingestible. Evidence: [worktree detection and pruning](/Users/johncastano/Documents/GIT-HOME/OPENSRC/cognee/cognee/tasks/ingestion/resolve_data_directories.py) and [unit tests](/Users/johncastano/Documents/GIT-HOME/OPENSRC/cognee/cognee/tests/unit/tasks/code_graph/test_code_repo_ignore.py).

[TBD — the grill-me session may add, replace or remove criteria. Treat its outcome as authoritative.]

---

## Scope

### In scope

- Deciding and documenting how a git repository's markdown reaches the document graph.
- Making ignore behaviour consistent between plain directories and code projects (if the grill-me session chooses B or C).
- Documentation of the team-stack ingest path for repositories.

### Out of scope

- Changing Codebase Memory.
- Changing the enola code graph or its pinned version.
- GPU, memory and batching topics (see FR-0010).
- The ingest script's PDF/DOCX `gitleaks` gap and the `data_per_batch` exposure. Separate items.
- Cloning private repositories or connector-based GitHub ingestion, unless the grill-me session pulls them in.

---

## Affected Components

| File or module                                                                                             | Change type                | Notes                                                                                                      |
| ---------------------------------------------------------------------------------------------------------- | -------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `cognee/tasks/code_graph/code_repo.py`                                                                   | Modify (options B, C, D)   | `partition_repo_files` (`:165`) and `resolve_code_repository` (`:237`) do not use the ignore rules |
| `cognee/tasks/ingestion/resolve_data_directories.py`                                                     | Modify (options B, C)      | Code-project branch at `:224` and URL branch at `:202`                                                 |
| `cognee/tasks/ingestion/ignore.py`                                                                       | Review                     | `CogneeIgnore` is the matcher to reuse; layers and "no re-include inside an ignored directory" rule      |
| `cognee/api/v1/add/routers/get_add_router.py`, `cognee/api/v1/remember/routers/get_remember_router.py` | Review / Modify (option C) | Neither exposes `exclude` today                                                                          |
| `scripts/cognee_ingest.py`                                                                               | Review                     | Team ingest helper; sends only `raw_data` and `datasetName`                                            |
| `distributed/deploy/team/global.cogneeignore`                                                            | Review                     | Global patterns; the script's re-include conflict check reads it                                           |
| `docs/guides/cognee-team-local-deployment.md`                                                            | Modify                     | "Ingest Data Safely" section                                                                               |
| `cognee/tests/unit/tasks/code_graph/test_code_repo_ignore.py`                                            | New                        | Stored-file-set tests                                                                                      |

---

## Architecture Notes

- **Data flow:** only the file-selection step changes. Loaders, chunking and cognify are untouched.
- **New config:** options C and D add a request parameter or setting. Name and default are decided in the grill-me session.
- **Public API:** options B and C change the behaviour or surface of `add` and `remember`. Option A changes none.
- **Dependency on an LLM key:** the code route's rule "no LLM key means no documents" (`code_repo.py:269`) interacts with every option. The team stack's local GLiNER mode needs a recorded decision on whether documents should still be ingested keyless.
- **ADR impact:** [TBD — decide in grill-me]. ADR-0027 sets the team stack's containment decisions (server-side path and ignore enforcement). A change to which files a repository ingest takes touches that boundary.
- **Idempotency:** re-adding a repository pins one manifest record per repo. Any change must keep re-adds from duplicating documents.

---

## Security Considerations

- Accepts folder paths and ignore patterns from users. Pattern handling stays inside `CogneeIgnore` (anchored to the ingested root); no pattern reaches a shell.
- File-system access: the code route reads files under the repository root and skips symlinks (`code_repo.py:188`). Any change must keep that and must not follow symlinks out of the root.
- Secrets: dot-files and `.env*` are skipped today (`_is_skipped_path`, built-in patterns). Option B or C must not weaken this. A `!*/` style rule must not re-include hidden or build folders (the tested recipe re-ignores them explicitly).
- Outbound requests: repository URLs are cloned with `git`. Existing controls (credential handling, `ALLOW_HTTP_REQUESTS`) stay as they are.
- Data exposure: committed markdown can contain internal details. The team ingest script's `gitleaks` scan skips document formats by default, so secrets in documents are not scanned. Separate gap, noted here because this FR sends more repository prose into memory.

---

## Testing Requirements

### Unit tests

- Build a temp repository with markdown, source, lockfiles, images, `node_modules/`, `.git/` and hidden files. Assert the exact set of files each option stores.
- With `.cogneeignore` present on a repo root: assert it is honoured (options B, C) or that the documented limitation holds (option A).
- With and without an LLM key: assert what happens to documents on the code route.
- Re-add of the same repository: no duplicate documents, one manifest record.
- Ignore patterns that try to escape the root or re-include inside an ignored directory behave as `ignore.py` documents.
- Linked Git worktrees: create a checkout whose `.git` entry is a file pointing to `.git/worktrees/<mutable-name>` and assert it is skipped even when its folder name has no `ProjectMeta-worktrees` prefix. Assert a normal primary checkout with a `.git` directory remains eligible.

### Integration tests

- Ingest the temp repository through `POST /api/v1/remember` on a test server and list the dataset's data items. Compare with the decided set.

### Manual verification steps

1. Stage or select a real repository (for example this fork) and ingest it into a scratch dataset on the host CLI, not the team stack.
2. List the dataset's items and confirm only the expected markdown is present.
3. Repeat through `cognee_ingest.py` on a test team stack and confirm the skip summary.
4. Delete the scratch datasets.

### Test setup and run order

Run the host unit tests before rebuilding or restarting Docker:

```bash
cd /path/to/cognee
uv sync --dev --all-extras
uv run pytest \
  cognee/tests/unit/tasks/code_graph/test_code_repo_ignore.py \
  cognee/tests/unit/deploy/test_cognee_ingest.py -v
```

Then rebuild the team image so the running container contains the FR-0011 implementation:

```bash
docker build -t cognee-team:dev .
```

Docker Compose itself does not need to be reinstalled. Compose will be reused with the new image.
Restart the team stack to replace all source mounts. To test repository prose in source slot 3,
pass the existing slot 1 and slot 2 directories plus the Git repository directory:

```bash
uv run --with keyring distributed/deploy/team/cognee_team.py up \
  --image cognee-team:dev \
  --with-ui \
  --skip-check \
  --source ~/Documents/Documents/atos-documents \
  --source ~/Documents/Documents/docs-and-guides \
  --source ~/Documents/GIT-HOME
```

`--skip-check` is only needed for the first run, before the API key is minted. After the first-run
bootstrap and key are available, omit `--skip-check` and verify the rebuilt stack:

```bash
uv run --with keyring distributed/deploy/team/cognee_team.py check
```

```bash
SOURCE3="$(awk -F= '$1=="COGNEE_SOURCE_3"{print substr($0,index($0,"=")+1)}' distributed/deploy/team/.env)"

echo "Scanning: $SOURCE3"

gitleaks detect \
  --source "$SOURCE3" \
  --no-git \
  --verbose \
  --report-format json \
  --report-path /tmp/fr0011-gitleaks.json
```

Inspect findings:

```bash
jq '.[] | {Rule: .RuleID, File: .File, Line: .StartLine, Description: .Description}' \
  /tmp/fr0011-gitleaks.json
```

The report may contain secret values. Delete it after diagnosis:

```bash
rm /tmp/fr0011-gitleaks.json
```

Finally, ingest `/sources/3` with documents-only mode:

```bash
uv run scripts/cognee_ingest.py /sources/3 \
  --dataset git-repository-prose \
  --documents-only
```

### Troubleshooting a timeout or long-running ingest

Do not rerun immediately after the host helper reports a timeout. A timeout only means the
foreground HTTP client stopped waiting; the server may still be ingesting or cognifying
`/sources/3`. Re-run only after determining whether the run is still active, stalled, completed,
errored, or aborted by container/OOM failure.

If the run was aborted by an out-of-memory kill (the log shows `Worker (pid:N) was sent SIGKILL!
Perhaps out of memory?`, or `/datasets/status/progress` shows `"stalled": true`), do not rerun
`/remember`: the files are already stored. Restart the stack and retry cognify directly with
`processing_mode: "sequential"`. The commands and the cause found for this dataset are in
[FR-0025](archive/FR-0025-sequential-cognify-processing-low-memory.md) and under "Low-memory hosts" in
`docs/guides/cognee-team-local-deployment.md`.

#### 1. Get the dataset ID and item counts

Get the Cognee API key from the team keyring and find the `git-repository-prose` dataset:

```bash
API_KEY="$(
  uv run --with keyring python - <<'PY'
import keyring
print(keyring.get_password("cognee-team", "COGNEE_API_KEY") or "")
PY
)"

DATASETS="$(
  curl -fsS \
    -H "X-Api-Key: $API_KEY" \
    http://127.0.0.1:8000/api/v1/datasets
)"

DS_ID="$(
  printf '%s' "$DATASETS" |
  jq -r '.[] | select(.name=="git-repository-prose") | .id'
)"

echo "DATASET=$DS_ID"

curl -fsS \
  -H "X-Api-Key: $API_KEY" \
  "http://127.0.0.1:8000/api/v1/datasets/$DS_ID/data/count" | jq .
```

Shell variables are session-local. If a new terminal has been opened, or `DS_ID` is missing or
stale, derive both `DATASETS` and `DS_ID` again before using the status endpoints:

```bash
DATASETS="$(
  curl -fsS \
    -H "X-Api-Key: $API_KEY" \
    http://127.0.0.1:8000/api/v1/datasets
)"

printf '%s\n' "$DATASETS" | jq '[.[] | {id,name}]'

DS_ID="$(
  printf '%s' "$DATASETS" |
  jq -r '.[] | select(.name=="git-repository-prose") | .id'
)"

echo "DS_ID=$DS_ID"
test -n "$DS_ID"
```

Stop if `DS_ID` is empty. That means the `git-repository-prose` dataset was not created or the
API key cannot read it. Do not send `dataset=` with an empty value to the status endpoints; some
shell setups may turn this into HTTP 400 or a request for an unintended dataset set.

The `count` should be the number of admitted data items after built-in, global,
directory-file, inline, allow-list, and linked-worktree filtering.

#### 2. Check dataset and per-item processing status

Check the latest pipeline run:

```bash
curl -fsS -G \
  -H "X-Api-Key: $API_KEY" \
  --data-urlencode "dataset=$DS_ID" \
  --data-urlencode "pipeline=cognify_pipeline" \
  http://127.0.0.1:8000/api/v1/datasets/status | jq .
```

If this returns HTTP 400 instead of JSON, do not use `-f` until the raw response is visible:

```bash
curl -sS -G \
  -H "X-Api-Key: $API_KEY" \
  --data-urlencode "dataset=$DS_ID" \
  --data-urlencode "pipeline=cognify_pipeline" \
  http://127.0.0.1:8000/api/v1/datasets/status
```

The response and request are most likely being affected by an empty/stale `DS_ID`, an invalid
UUID, or a dataset the API key cannot read. Re-run the dataset lookup above and verify:

```bash
test -n "$DS_ID"
printf '%s\n' "$DS_ID"
```

Check live progress if the run has started:

```bash
curl -fsS -G \
  -H "X-Api-Key: $API_KEY" \
  --data-urlencode "dataset=$DS_ID" \
  --data-urlencode "pipeline=cognify_pipeline" \
  http://127.0.0.1:8000/api/v1/datasets/status/progress | jq .
```

Check item-level completion:

```bash
curl -fsS -G \
  -H "X-Api-Key: $API_KEY" \
  --data-urlencode "pipeline=cognify_pipeline" \
  "http://127.0.0.1:8000/api/v1/datasets/$DS_ID/processing-status" |
  jq '{total,completed,pending}'
```

Interpretation:

- `DATASET_PROCESSING_STARTED` with `completed` increasing means Cognee is actively processing.
  Continue waiting and poll again instead of rerunning.
- `completed` with no pending items means the run likely finished; use the log and data count for
  final confirmation.
- `DATASET_PROCESSING_ERRORED` or an error detail means the run has terminal failed state. Inspect
  logs before deciding whether to fix the input or retry.
- `DATASET_PROCESSING_STARTED` with `completed=0/pending=N` but no progress snapshot is ambiguous.
  Continue checking CPU, memory, and logs for active work.

`pending` can mean an item is untouched, in progress, or failed; it is not a proof of failure
until the run is terminal or the container/log evidence demonstrates abandonment.

#### 3. Check container health, memory, and OOM status

```bash
docker stats cognee-team --no-stream

docker inspect cognee-team \
  --format 'Running={{.State.Running}} OOMKilled={{.State.OOMKilled}} ExitCode={{.State.ExitCode}}'
```

`OOMKilled=true` means Docker has killed the container or its process for memory pressure. It is
not safe to rerun a large keyless GLiNER load into the same constrained configuration. Increase
Docker Desktop memory or split the repository ingestion into smaller datasets before retrying.

#### 4. Check the newest server log

```bash
LOG="$(ls -t ~/.cognee/team-local/home/logs/*.log | head -n 1)"

echo "$LOG"

tail -n 100 "$LOG"

grep -Ein \
  'pipeline run (completed|errored)|traceback|memoryerror|out of memory|oom|killed|exception|error|timeout|cognify' \
  "$LOG" | tail -n 100
```

Look for:

- `Pipeline run completed`
- `Pipeline run errored`
- `Traceback`
- `MemoryError`
- `killed`, `OOM`, or container restart evidence
- GLiNER model-loading and extraction starts
- File/classification/extraction tasks for the dataset

If a run has reached `Pipeline run completed`, no rerun is needed. Cognee's incremental loading
and content hashes should make a later identical re-ingest a no-op or update existing items.

#### 5. Compare source and admitted document counts

The host source slot is the directory mapped to `COGNEE_SOURCE_3` in
`distributed/deploy/team/.env`:

```bash
SOURCE3="$(
  awk -F= '$1=="COGNEE_SOURCE_3" {
    print substr($0,index($0,"=")+1)
  }' distributed/deploy/team/.env
)"

echo "SOURCE3=$SOURCE3"

find "$SOURCE3" -type f \( -iname '*.md' -o -iname '*.mdx' -o -iname '*.html' \) |
  wc -l
```

The raw count includes nested linked worktrees and files later removed by ignore rules, so it is
not expected to equal the dataset count. Compare it to:

- linked worktrees pruned,
- files removed by built-in/global/directory/inline ignores,
- `.md`, `.mdx`, and `.html` allow-list admission,
- symlinks and unreadable files.

#### 6. Poll, wait, or rerun

Use this decision table:

| Observation                                                                              | Action                                                                           |
| ---------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| Completed count is increasing or CPU/log activity continues                              | Continue waiting; do not rerun                                                   |
| Latest pipeline status is completed and pending is zero                                  | Ingestion is complete; no rerun                                                  |
| Latest status is errored/failed and a root cause is identified                           | Fix or reduce the input, then rerun                                              |
| Container is unhealthy or repeated OOM/killed state                                      | Increase Docker memory or split the dataset; do not immediately rerun            |
| Status remains started for 30–60 minutes with no CPU, memory, progress, or log movement | Treat it as stalled or abandoned; inspect and restart/repair only after evidence |

After the run is terminal or abandoned and the cause is resolved, use background mode for a retry:

```bash
uv run scripts/cognee_ingest.py /sources/3 \
  --dataset git-repository-prose \
  --documents-only \
  --background \
  --timeout 300
```

Background mode prevents the host helper's foreground request timeout from terminating the client
wait while the server continues. It does not prevent server-side OOM, and it does not guarantee
that duplicate work will be created.

This command stores no code-manifest item and does not ingest source code, lockfiles, JSON/YAML,
logs, images, `.git/`, `node_modules/`, or other file types outside the documents-only allow-list.
Built-in ignores, `~/.cognee/.cogneeignore`, the mounted repository's `.cogneeignore`, and
`--exclude`-equivalent API rules still apply. The same request can be made directly when `/sources/3`
is already mounted:

```bash
curl --fail-with-body \
  -H "X-Api-Key: $COGNEE_WRITE_API_KEY" \
  -F "raw_data=/sources/3" \
  -F "datasetName=git-repository-prose" \
  -F "documents_only=true" \
  http://127.0.0.1:8000/api/v1/remember
```

Use a dedicated dataset for repository prose so recall can be scoped to the repository-document
collection. The team ingest helper prints the server skip summary after the call.

---

## Open Questions

The grill-me exercise resolved every row below. No open questions remain.

| Question                                                                                                                                     | Decision                                                                                                                    |
| -------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| Which option (A, B, C, D, or a combination) is wanted?                                                                                       | Option C: an opt-in `documents_only=True` mode for `add()` and `remember()`.                                          |
| Should a repo root ever run the code route on the team stack, or is it documents-only by policy?                                             | Existing behavior remains unchanged; documents-only is opt-in, not the default.                                             |
| Should documents be ingested keyless (local GLiNER, no LLM key) on the code route? Today they are dropped.                                   | Documents-only ingest must work keylessly using the normal keyless document pipeline.                                       |
| Which file types count as "repository prose": `.md` only, or also `.mdx`, `.rst`, `.txt`, `.adoc`? Uppercase extensions (`.MD`)? | `.md`, `.mdx`, and `.html`, matched case-insensitively.                                                               |
| Do `package-lock.json`, `*.json`, `*.yaml` and `*.log` belong in memory?                                                             | No; they are outside the documents-only allow-list.                                                                         |
| Do images in a repo (diagrams, screenshots) belong in memory? They are documents on the code route today and need transcription.             | No; images are outside the documents-only allow-list.                                                                       |
| One dataset per repository, or one for all repository prose? How are updates handled (re-ingest on change)?                                  | Use the caller's normal target dataset. Unchanged files are no-ops and changed files use existing document update behavior. |
| Should markdown be ingested from a URL (clone) or only from a mounted local folder on the team stack?                                        | Both local directories and GitHub/GitLab URLs are supported through existing clone resolution.                              |
| Does the gitleaks gap for documents block this?                                                                                              | No. It remains separate and out of scope.                                                                                   |
| Is an ADR needed?                                                                                                                            | No separate ADR; record the decision in the FR and ingest/deployment docs.                                                  |
| How should Cognee and Codebase Memory link, if at all (shared file path, repo name)?                                                         | No explicit link; this FR uses only existing file/document context.                                                         |

---

## Grill-me outcome

**Status: DONE. Implementation may proceed.**

| Field                                | Value                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| ------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Grill-me session date                | 2026-11-23                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Run by                               | John Castano                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Option chosen                        | Option C — explicit opt-in `documents_only=True` repository ingest mode                                                                                                                                                                                                                                                                                                                                                                    |
| Additional requirements (binding)    | Expose `documents_only` on `add()` and `remember()` and HTTP `/add` and `/remember`; include `.md`, `.mdx`, and `.html` case-insensitive; apply built-in, global, directory, and inline ignore rules; support local folders and GitHub/GitLab URLs; work in keyless mode; emit bounded skip summaries with reason and path samples; preserve normal target-dataset and update semantics; no explicit Codebase Memory linking. |
| Git worktree requirement             | Linked Git worktrees must be detected from Git metadata and ignored as redundant duplicate checkouts. Detection must not depend on a directory-name prefix or mutable folder naming convention. Normal primary checkouts remain eligible.                                                                                                                                                                                                     |
| Requirements that replace text above | Existing `add(<repo>)` and `remember(content_type="code")` behavior stays unchanged when `documents_only` is false. Package-lock, JSON, YAML, logs, and images are excluded by the documents-only allow-list. Reconciliation supersedes the earlier "documents-only by default" answer.                                                                                                                                                 |
| Open Questions still unresolved      | None                                                                                                                                                                                                                                                                                                                                                                                                                                          |

---

## Context Handover — Memory Check

Skip: `workstream_action_item_ref` is empty and this work-order is not part of a named MVP sprint.

---

## References

- Code reading, 2026-10-07: `cognee/tasks/code_graph/code_repo.py` (`PROJECT_MARKERS` `:58`, `partition_repo_files` `:165`, no-LLM-key rule `:269`), `cognee/tasks/ingestion/resolve_data_directories.py` (`:202`, `:224`), `cognee/tasks/ingestion/ignore.py`, `cognee/infrastructure/loaders/core/text_loader.py:24`, `cognee/infrastructure/loaders/core/code_loader.py:21`, `pyproject.toml:114` (`enola-cli==0.4.26`).
- Matcher test, 2026-10-07: stdlib-only run of `ignore.py` against a temp tree with the recipe `*`, `!*/`, `!*.md`, `node_modules/`, `.git/`, `.venv/`, `venv/`, `dist/`, `build/`, `target/`. Not an end-to-end ingest.
- [FR-0003](FR-0003-cogneeignore-directory-ingestion-filter.md): the `.cogneeignore` filter this FR extends.
- [FR-0007](archive/FR-0007-server-side-ingest-path-and-ignore-enforcement.md): server-side path and ignore enforcement on the team stack.
- [FR-0010](FR-0010-local-extraction-apple-gpu-mps-option.md): related ingest-performance FR (out of scope here).
- ADR-0027 (ProjectMeta `docs/adr/0027-adr-cognee-vendor-mcp-exception.md`): containment decisions.
- `topoteretes/cognee-community` (GitHub): no repository-markdown guidance found.

---

## Addendum (2026-12-19, FR-0033)

FR-0033 extends the ignore work documented here: the code-repo partition now
honors a root `.cogneeignore` read-only (committed, or human-approved for a
local folder), `log` files are skipped as documents, and every folder ingest
reconciles a required `.cogneeignore` at its target root before listing.
Managed clones remain creation-exempt. The documents-only behaviour
implemented by this FR is unchanged. See
[FR-0033](FR-0033-required-cogneeignore-reconciliation-for-folder-ingestion.md).
