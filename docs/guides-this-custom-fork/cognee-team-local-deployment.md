
# Team-Local Cognee Deployment Guide

This is the canonical setup guide for the shared local cognee service on clones of this fork. It
is headless first: you build one image, start the API in Docker, mint an API key, and connect MCP
clients. Setting up a new Mac? Follow the short checklist in
[cognee-team-new-laptop-setup.md](cognee-team-new-laptop-setup.md). The web UI starts with the stack by default (demos and administration; see
[Web UI](#optional-web-ui)) and is not needed for setup or verification (`up --no-ui` skips it).

Upstream installation material (the root `README.md`, `docs/minimal-docker-compose.md`,
`docs/docker-colima-setup.md`, `cognee-mcp/README.md`) describes upstream cognee, not this
deployment. Use this guide, and see [README.md](README.md) for the index of fork guides.

## Scope

Use this guide when colleagues run one local cognee API from this repository, with ingestion
restricted to mounted source windows and keyring-backed credentials.

## Status and Limitations

| Area                                                      | State                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| --------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| macOS service, ingest and MCP flow                        | Documented below. Compose and live-stack checks were not run in the work order that rewrote this guide (no Docker available); the unit tests cover the helper.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Windows service                                           | Documented, unverified. No Windows host has run these steps.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Windows MCP launcher                                      | Implemented, unverified. The launcher runs `cognee-mcp` as a child process on Windows; whether the child exits with the client, or leaves an orphan, is not tested.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| First-run API key bootstrap | Run on macOS on 2026-12-25 against a running stack (`up --skip-check`, mint, `check`). Not run on Windows. |
| Web UI                                                    | On by default since 2026-11-30 (human decision); `up --no-ui` skips it. The default-on launcher path is covered by unit tests; a live start of the fork UI image has not been re-run since.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Strict ingest of uploads and orphan datasets (FR-0019)    | Implemented (FR-0019). Upload filename denial and pre-dataset preflight are covered by unit and integration tests. The manual check against a rebuilt Docker image was run on 2026-11-14 and passed; the procedure and evidence are in the work order. Cleanup of datasets left empty by earlier refused requests is out of scope.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| Upstream changes in the deployed image (FR-0018, FR-0029) | **Deployed.** Upstream release `v1.6.11` was merged into `main` on 2026-12-02 (PRs #19 and #20, merge commits; 38 conflicts resolved). The stack runs `cognee-team:sync-v1.6.11` (built from the sync branch, `e614d9bfb486`): the migrations ran, `sync_baseline.py --compare` was `IDENTICAL` to the pre-sync baseline, a `CHUNKS` search on `cloudreach-IR-contracts` returned hits, and the `sync_canary` ingest (10 items, sequential mode) completed. It carries upstream's security fixes and the COG-6773 edge-write fix. The `fr0026-clean-sample` N=16 benchmark passed on 2026-12-03 (about 880 s against the 1,057 s earlier run; see the vector-store maintenance section). Rollback needs the `pre-sync` backup plus image `cognee-team:pre-sync`. See [cognee-fork-upstream-sync.md](cognee-fork-upstream-sync.md). |

## Prerequisites

- Docker Desktop is installed and running.
- `uv` is installed, and Python 3.10 to 3.13 is available for everything you install on the host
  (the helper script, `cognee-mcp`, the launcher). `cognee-mcp` does not support Python 3.14, so
  pass `--python 3.13` when you install it. The API itself runs inside the Docker image, so its
  Python version does not matter to you.
- `gitleaks` is installed and on `PATH` (used by the ingest script).
- This fork is checked out locally and you run commands from its repository root.

## Concepts

### The team image

The team Compose file requires `COGNEE_IMAGE`. It has no default and never pulls an image you did
not name. Build one from this checkout (the same command on macOS and Windows):

```bash
docker build --build-arg COGNEE_EXTRAS=docs -t cognee-team:dev .
```

Rebuild after every upstream sync (see
[cognee-fork-upstream-sync.md](cognee-fork-upstream-sync.md)). Check what you have with
`docker image ls cognee-team`.

The image must be built with `--build-arg COGNEE_EXTRAS=docs` to ingest Word, PowerPoint, Excel
and other office files; see [Document formats and the `docs` extra](#document-formats-and-the-docs-extra).

`cognee_team.py up` resolves the image in this order and stops at the first value found:

1. `--image <tag-or-digest>`
2. the `COGNEE_IMAGE` environment variable
3. the `COGNEE_IMAGE` value saved in `~/.cognee/team/compose.env` by an earlier `up`
4. otherwise it stops with an error that explains how to build and pass an image

`up` resolves the image before it creates state folders, writes settings, or calls Docker, so a
missing image never reaches a registry. The resolved value is saved with the stack's other
settings (never a secret), so later `up` runs reuse it. A value that contains whitespace is
rejected.

`down` and `check` never start or pull the service. If no image resolves, they pass the stand-in
`cognee-team:teardown-placeholder` to Compose so the required-image rule does not block teardown.
`up` never uses the stand-in.

A tag such as `cognee-team:dev` is fine for local development. For anything shared or long-lived,
pin a digest (`--image <name>@sha256:<digest>`) so the image cannot change under you.

### Document formats and the `docs` extra

Without optional extras the image reads only text, code, `.md`, `.csv`, `.json`, `.pdf` (plain
text extraction, no layout or table awareness), images and audio/video. Uploading a `.docx`,
`.pptx` or `.xlsx` then fails with `No loader found for file ... (extension '.docx')`. Build with
the `docs` extra to add them.

Since the upstream sync of 2026-12-10 (SDK-1155), `docs` installs **docling** in its slim profile
(`docling-slim`, no torch). It replaced `unstructured`, so
[ADR-0002](../adr/0002-adr-use-docs-extra-for-document-ingestion.md) still names the old library.
Do **not** add `docling-full`: it pulls in torch and several GB of dependencies.

The `docs` extra is set at image build time with the `COGNEE_EXTRAS` build argument (a
space-separated list of extras; the Dockerfile applies it to both `uv sync` steps). `uv.lock`
already resolves it, so no lockfile change is needed.

| Format | Extensions | With `docs` | Notes |
| --- | --- | --- | --- |
| Word, PowerPoint, Excel | `.docx .pptx .xlsx` | Supported | Sample files, including a two-sheet workbook, converted in a built image on 2026-12-25. |
| OpenDocument, RTF, HTML, email, EPUB | `.odt .ods .odp .rtf .html .htm .eml .msg .epub` | Listed by the loader | Not tested with sample files. |
| Legacy Office | `.doc .ppt .xls` | Not supported by this image | docling converts them through LibreOffice, which the image does not contain. Re-save as `.docx`, `.pptx` or `.xlsx`. |
| Visio | `.vsdx .vsd` | Not supported | No loader exists. Export the diagram to PDF or Markdown (ADR-0002, decisions 2 and 3). |
| Audio/video | `.mp3 .mp4 ...` | Not changed by `docs` | Transcription uses the OpenAI endpoint; see ADR-0002, decision 4. |

Known limits: office files are converted to plain text in the API request path, so a very large
deck or workbook can slow other requests while it converts. The fork UI file pickers list only
`.pdf,.csv,.txt,.md,.json,.docx`; pick "All files" in the dialog to select `.pptx` or `.xlsx`, or
ingest them by path with `scripts/cognee_ingest.py`.

### Keyring items

All credentials live in the OS keyring (macOS Keychain, Windows Credential Manager) under the
service name `cognee-team` (`cognee-<name>` for a stack started with `--env-name <name>`). They
are injected into Compose at runtime and are never written to a file.

| Item                                                                                                                     | Purpose                                                                   | Created by                                                                           |
| ------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `COGNEE_DEFAULT_USER_PASSWORD`                                                                                         | Password of the default (owner) user                                      | `up` generates it if absent, or you seed it                                        |
| `COGNEE_API_KEY_HASH_SALT`                                                                                             | Salt for hashed API keys                                                  | `up` generates it if absent, or you seed it                                        |
| `FASTAPI_USERS_JWT_SECRET`, `FASTAPI_USERS_RESET_PASSWORD_TOKEN_SECRET`, `FASTAPI_USERS_VERIFICATION_TOKEN_SECRET` | Stable session-signing secrets                                            | `up` generates each if absent                                                      |
| `COGNEE_WRITE_API_KEY` | Owner API key. `scripts/cognee_ingest.py` and `cognee_team.py check` read it. | First-run bootstrap |
| `COGNEE_API_KEY` | API key for the MCP launcher. `check` uses it only when `COGNEE_WRITE_API_KEY` is absent. | First-run bootstrap (an owner key at first; replace it with a reader key, see below) |

You cannot seed the two API keys before the service exists: the service stores only hashed keys
and mints them itself, so the first key has to come from the running API (the bootstrap below).

### Source windows

Each `--source` mounts one host directory read-only. The order of the flags sets the slot:

| Flag position       | Container path |
| ------------------- | -------------- |
| first `--source`  | `/sources/1` |
| second `--source` | `/sources/2` |
| third `--source`  | `/sources/3` |

- Every `up` replaces all three slots. A slot you omit becomes empty, so pass every source you
  still need, not only the new one.
- Slot numbers move when you reorder or add flags. Update any ingest commands that use
  `/sources/<n>`.
- Mounting a parent directory exposes all of its children to the container (read-only). Mount the
  narrowest directory that covers what you plan to ingest.
- Data already ingested is stored in Docker volumes (see [Where the Data Lives](#where-the-data-lives)),
  not in the source window, so remounting does not remove it.

### Settings that are not saved

`up` rewrites the saved settings from a fixed key list every time. The image is on that list. These settings
are not, so set them in the shell for each `up`:

| Variable                                         | Purpose                                                                                                                          |
| ------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY` | LLM extraction. Unset means keyless mode.                                                                                        |
| `COGNEE_UI_TAG`                                | UI image tag. Default `fork`, built from `cognee-frontend` by `up` when missing. Any other tag must already exist locally. |
| `COGNIFY_PROCESSING_MODE`, `COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH`, `KUZU_BUFFER_POOL_SIZE` | Approved `up` settings (see below). Set them in the shell for each `up`; they are not saved. |

Every macOS `up` in this guide uses the approved command below: unset the five
per-run compaction overrides so the Compose defaults apply, take `COGNEE_API_KEY`
from the macOS Keychain, run sequential cognify with 16 chunks per batch, pin the
4 GiB Kuzu buffer pool, and pass `--image cognee-team:dev`
and `--timeout-seconds 600` with all three approved sources (the folders shown are one laptop's; use your own). The only additions
ever made are context-specific: `--skip-check` on the first run (before the first
key is minted), `COGNEE_STEP_TIMING=true`, or `LLM_PROVIDER`/`LLM_MODEL`/`LLM_API_KEY`
exported in the same shell. Windows snippets use the PowerShell equivalent of the
same prefix (see the Windows section).

### LLM credentials

With no LLM credentials the stack runs keyless: `cognify` extracts the graph with the local
GLiNER demo model and `recall` returns chunks. To use an LLM, export the provider, model and key
in the same shell and run the approved `up` command (the per-OS sections show the shell form).

Always set `LLM_PROVIDER` with the key. Without it the container holds the key under the default
`openai` provider until `check` rejects it, and `check` runs only after the container starts.
Approved providers come from `COGNEE_APPROVED_LLM_PROVIDERS` (default `anthropic`). Key setup is
in [cognee-anthropic-enterprise-api-setup.md](cognee-anthropic-enterprise-api-setup.md).

### MCP and the local checkout

`cognee-mcp` is an API-mode client of the service. Installing it from this checkout installs the
MCP server code from this branch, but its `cognee` dependency comes from PyPI
(`cognee[postgres-binary,docs,neo4j]>=1.5.0,<2.0.0`), not from this checkout's core. The service
in Docker is what runs this checkout's core. `cognee-mcp` requires Python `>=3.10,<3.14`.

## macOS

Run every command from the repository root in a terminal (zsh or bash).

### 1. Build the images

Two images, both built from this checkout. Only the API image takes a build argument/KUZU_BUFFER_POOL_SIZE=4294967296

(`--build-arg COGNEE_EXTRAS=docs`, required for `.docx`, `.pptx` and `.xlsx`; no `--no-cache`):

```bash
docker build --build-arg COGNEE_EXTRAS=docs -t cognee-team:dev .   # API image (several minutes)
docker build -t cognee/cognee-ui:fork cognee-frontend              # fork web UI image (minutes)
```

The API image bakes in its default Python extras, the GLiNER runtime and the Ladybug extension,
and `COGNEE_EXTRAS=docs` adds the office-document loaders
([Document formats](#document-formats-and-the-docs-extra)). Pass several extras as a quoted,
space-separated list, for example `COGNEE_EXTRAS="docs aws"`. The UI image is the one `up` starts by
default. If you skip the second command, the first `up` builds it for you when no
`cognee/cognee-ui:fork` image exists. Never use upstream `cognee/cognee-ui:latest`. Rebuild both
after every upstream sync, and rebuild the UI whenever `cognee-frontend` changes: `up` only builds
the UI image when none exists, so it never refreshes a stale one on its own.

### 2. Install tooling

```bash
# MCP server (Python 3.13 or older)
uv tool install --python 3.13 ./cognee-mcp

# keyring-backed launcher
uv tool install ./scripts/cognee-mcp-launch
```

### 3. Optionally seed keyring values

`up` generates the password and salt if they are absent, so this step is only for choosing your
own values. Run it yourself and do not commit or paste the output.

```bash
uv run --with keyring python -m keyring set cognee-team COGNEE_DEFAULT_USER_PASSWORD
uv run --with keyring python -m keyring set cognee-team COGNEE_API_KEY_HASH_SALT
```

The service sets the default user's password from this value once, at first start, and never
changes a password the account already has. If you start over with an existing state folder and a
different password, login in step 5 fails with `LOGIN_BAD_CREDENTIALS`.

### 4. Start the service (first run)

```bash
unset \
  PIPELINE_COMPACTION_EVERY_N_ITEMS \
  PIPELINE_COMPACTION_INTERVAL_SECONDS \
  LANCEDB_COMPACTION_MAX_TASKS_PER_RUN \
  LANCEDB_COMPACTION_MAX_VERSIONS_PER_RUN \
  LANCEDB_COMPACTION_RETENTION_SECONDS

COGNEE_API_KEY="$(security find-generic-password -s cognee-team -a COGNEE_API_KEY -w)" \
COGNIFY_PROCESSING_MODE=sequential \
COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH=16 \
KUZU_BUFFER_POOL_SIZE=4294967296 \
uv run --with keyring distributed/deploy/team/cognee_team.py up \
  --image cognee-team:dev \
  --timeout-seconds 600 \
  --skip-check \
  --source ~/Documents/Documents/atos-documents \
  --source ~/Documents/Documents/docs-and-guides \
  --source ~/Documents/GIT-HOME
```

`--skip-check` is the one addition to the approved command on the first run only: `check` needs
an API key, and you mint the first key in the next step (until then the `COGNEE_API_KEY` lookup
above returns empty). What `up` does:

- Resolves the image (see "The team image").
- Creates the stack's state folder `~/.cognee/team/` and saves its non-secret settings in
  `compose.env` there. Nothing is written into the checkout.
- Creates the database volumes `cognee-team_system` and `cognee-team_data` on the first run.
- Starts `distributed/deploy/team/docker-compose.yml`.
- Waits for `/health` (and, without `--skip-check`, runs `check`).

Other `up` options: `--http-port`, `--debug-port`, `--timeout-seconds`, and `--env-name` (see
[Run a second stack from a git worktree](#run-a-second-stack-from-a-git-worktree)).

Every `up` also starts the web UI on `http://127.0.0.1:3000` (use `--no-ui` to skip it).

#### Rebuild and restart an existing stack

After a code change or an upstream sync, rebuild only the image(s) your change
touches and restart accordingly — see
[Restarting and rebuilding: pick your scenario](#restarting-and-rebuilding-pick-your-scenario)
below (backend-only, frontend-only, both, and plain restart after a laptop or
Docker Desktop restart each have their own steps). Your datasets stay in the
stack's Docker volumes. `up` re-creates the containers, so run it when no
ingestion is running. Environment variables set in the shell reach the API
container, for example per-step timing for a long run:

```bash
export COGNEE_STEP_TIMING=true

unset \
  PIPELINE_COMPACTION_EVERY_N_ITEMS \
  PIPELINE_COMPACTION_INTERVAL_SECONDS \
  LANCEDB_COMPACTION_MAX_TASKS_PER_RUN \
  LANCEDB_COMPACTION_MAX_VERSIONS_PER_RUN \
  LANCEDB_COMPACTION_RETENTION_SECONDS

COGNEE_API_KEY="$(security find-generic-password -s cognee-team -a COGNEE_API_KEY -w)" \
COGNIFY_PROCESSING_MODE=sequential \
COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH=16 \
KUZU_BUFFER_POOL_SIZE=4294967296 \
uv run --with keyring distributed/deploy/team/cognee_team.py up \
  --image cognee-team:dev \
  --timeout-seconds 600 \
  --source ~/Documents/Documents/atos-documents \
  --source ~/Documents/Documents/docs-and-guides \
  --source ~/Documents/GIT-HOME
```

Verify afterwards: `curl http://127.0.0.1:8000/health`, `docker ps` (both `cognee-team` and
`cognee-team-frontend` healthy) and `uv run --with keyring distributed/deploy/team/cognee_team.py check`.

For the repeatable low-memory macOS sequence—stop, rebuild the API and UI, restart with
bounded settings, resume an existing dataset, and stop processing safely—use
[&#34;Low-memory hosts: repeatable rebuild, restart and resume&#34;](#low-memory-hosts-repeatable-rebuild-restart-and-resume).

To pass LLM credentials, export them in the same shell and run the approved command:

```bash
export LLM_PROVIDER=anthropic LLM_MODEL=anthropic/claude-haiku-4-5-20251001 LLM_API_KEY=...

unset \
  PIPELINE_COMPACTION_EVERY_N_ITEMS \
  PIPELINE_COMPACTION_INTERVAL_SECONDS \
  LANCEDB_COMPACTION_MAX_TASKS_PER_RUN \
  LANCEDB_COMPACTION_MAX_VERSIONS_PER_RUN \
  LANCEDB_COMPACTION_RETENTION_SECONDS

COGNEE_API_KEY="$(security find-generic-password -s cognee-team -a COGNEE_API_KEY -w)" \
COGNIFY_PROCESSING_MODE=sequential \
COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH=16 \
KUZU_BUFFER_POOL_SIZE=4294967296 \
uv run --with keyring distributed/deploy/team/cognee_team.py up \
  --image cognee-team:dev \
  --timeout-seconds 600 \
  --source ~/Documents/Documents/atos-documents \
  --source ~/Documents/Documents/docs-and-guides \
  --source ~/Documents/GIT-HOME
```

### 5. Mint the first API key

This logs in as the default user, mints one key, and stores it in the keyring. The password is
read from the keyring inside the process, and the key is written to the keyring without being
printed or passed on a command line.

```bash
uv run --with keyring python - <<'PY'
import json
import os
import sys
import urllib.parse
import urllib.request

import keyring

SERVICE = os.environ.get("COGNEE_KEYRING_SERVICE", "cognee-team")
BASE = f"http://127.0.0.1:{os.environ.get('COGNEE_HTTP_PORT', '8000')}"
EMAIL = os.environ.get("DEFAULT_USER_EMAIL", "default_user@example.com")

password = keyring.get_password(SERVICE, "COGNEE_DEFAULT_USER_PASSWORD")
if not password:
    sys.exit("COGNEE_DEFAULT_USER_PASSWORD is not in the keyring. Run 'up' first.")

# Loopback only: ignore any proxy settings in the environment.
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(path, body, headers):
    request = urllib.request.Request(BASE + path, data=body, headers=headers, method="POST")
    with opener.open(request, timeout=30) as response:
        return json.load(response)


login = post(
    "/api/v1/auth/login",
    urllib.parse.urlencode({"username": EMAIL, "password": password}).encode(),
    {"Content-Type": "application/x-www-form-urlencoded"},
)
minted = post(
    "/api/v1/auth/api-keys",
    json.dumps({"name": "team-owner"}).encode(),
    {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + login["access_token"],
    },
)
for item in ("COGNEE_WRITE_API_KEY", "COGNEE_API_KEY"):
    keyring.set_password(SERVICE, item, minted["key"])
print("Stored the owner API key in COGNEE_WRITE_API_KEY and COGNEE_API_KEY.")
PY
```

If you started `up` with `--http-port`, set `COGNEE_HTTP_PORT` to the same number first
(`export COGNEE_HTTP_PORT=9000`). The default user's email is `default_user@example.com` unless the
service was started with `DEFAULT_USER_EMAIL`; the team Compose file does not set it.

The key is an owner key. Keep it for the helper and the ingest script. Before you connect an MCP
client, replace `COGNEE_API_KEY` with a reader key (see "Read-only keys for MCP clients").

### 6. Verify

```bash
uv run --with keyring distributed/deploy/team/cognee_team.py check
curl -s http://127.0.0.1:8000/health
uv run --with keyring python -c "import keyring; print('X-Api-Key: ' + keyring.get_password('cognee-team', 'COGNEE_API_KEY'))" \
  | curl -s -H @- http://127.0.0.1:8000/api/v1/datasets
```

`/health` returns `"health":"healthy"`. The last command sends the key from a pipe, so it never
appears in your shell history or a process list. A fresh service lists no datasets.

Confirm the office loaders are in the running image (it must print `office loaders ok`):

```bash
docker exec cognee-team python -c "import docling, docx, pptx, openpyxl; print('office loaders ok')"
```

If it fails with `ModuleNotFoundError`, the image was built without `COGNEE_EXTRAS=docs`; rebuild (step 1) and run
`up` again. Then upload a `.docx`, a `.pptx` and a multi-sheet `.xlsx` and check that each
finishes processing and returns text in `recall`. This check has not been run on a rebuilt image
yet.

### 7. Connect an MCP client

Follow [Configure MCP Clients](#configure-mcp-clients) and the per-client guides in
[integrations/README.md](integrations/README.md).

### Day-to-day commands

Later `up` runs use the same approved command — the image, env name and timeout are passed
explicitly every time, even though a saved image would also resolve:

```bash
unset \
  PIPELINE_COMPACTION_EVERY_N_ITEMS \
  PIPELINE_COMPACTION_INTERVAL_SECONDS \
  LANCEDB_COMPACTION_MAX_TASKS_PER_RUN \
  LANCEDB_COMPACTION_MAX_VERSIONS_PER_RUN \
  LANCEDB_COMPACTION_RETENTION_SECONDS

COGNEE_API_KEY="$(security find-generic-password -s cognee-team -a COGNEE_API_KEY -w)" \
COGNIFY_PROCESSING_MODE=sequential \
COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH=16 \
KUZU_BUFFER_POOL_SIZE=4294967296 \
uv run --with keyring distributed/deploy/team/cognee_team.py up \
  --image cognee-team:dev \
  --timeout-seconds 600 \
  --source ~/Documents/Documents/atos-documents \
  --source ~/Documents/Documents/docs-and-guides \
  --source ~/Documents/GIT-HOME
```

Check the running stack (prints nothing when everything passes):

```bash
uv run --with keyring distributed/deploy/team/cognee_team.py check
```

Stop it (the data is kept):

```bash
uv run --with keyring distributed/deploy/team/cognee_team.py down
```

### Folder sources: drift sync from the UI, CLI and schedule (FR-0032)

A folder source binds one `/sources/<n>` root to one dataset. Create it in the UI
(**Integrations → Local folders**: browse the mounts, pick a dataset, set processing
options), or from the CLI:

```bash
uv run --with keyring scripts/cognee_ingest.py source add --root /sources/1/docs --dataset-id <uuid>
uv run --with keyring scripts/cognee_ingest.py sync preview <source-id>
uv run --with keyring scripts/cognee_ingest.py sync run <source-id>
uv run --with keyring scripts/cognee_ingest.py schedule set <source-id> --interval-minutes 1440
```

The first apply always needs a preview. A sync stages new/changed files, secret-scans
the staged copies **on the server** (the reviewed fingerprints in
`<state-root>/gitleaks.ignore`, mounted read-only; the CLI host scan is gone), then
applies adds → updates → forgets. Rows already ingested from the same root are adopted.
If a slot is remounted to a different host folder, runs refuse with `mount changed`
until **Rebind** in the UI (or `source rebind`). Scheduled applies never forget every
member — that outcome is manual-only. HTML rows ingested before `*.html` joined the
global ignore become missing on the first apply and are forgotten; read the forced
preview before applying.

### Desktop apps on macOS

Apps started from the Dock or Spotlight (for example Claude Desktop) do not inherit your shell
`PATH`, so a bare `cognee-mcp-launch` is not found. The launcher also finds `cognee-mcp` through
`PATH`. Use the absolute launcher path and set `env.PATH` so it includes `~/.local/bin`. The
exact entry is in
[the Claude Desktop guide](integrations/claudeDesktop/cognee-integration-claudeDesktop.md#step-3-add-the-server-to-the-claude-desktop-config-macos).

## Restarting and rebuilding: pick your scenario

Two images are involved, and they are rebuilt and restarted independently:
the **API image** (`cognee-team:dev`, from the repository root) and the
**fork UI image** (`cognee/cognee-ui:fork`, from `cognee-frontend`). The
compose file recreates the frontend whenever the API container is recreated
(the frontend shares the API's network namespace), so restart them in the
order below. Datasets survive every scenario here. They live in the Docker
volumes `cognee-team_system` and `cognee-team_data`: never remove those, and do not run
`docker volume prune --all` while the stack is down.

| What changed | Rebuild | Restart |
|---|---|---|
| Nothing (daily start, laptop/Docker Desktop restart) | — | `up` only (scenario B) |
| Backend only (`cognee/`, compose, `scripts/` server code) | API image | wrapper `up` (scenario C) |
| Frontend only (`cognee-frontend/`) | UI image | frontend container only (scenario D) |
| Both sides, or an upstream sync | Both images | wrapper `up` (scenario E) |
| Docs, tests, host scripts only | Nothing (host runs from the checkout) | Nothing |

### Scenario A — First-time setup

Follow the per-OS steps above (macOS steps 1–5, or the Windows equivalents):
build both images, install tooling, optionally seed keyring values, first
`up` with `--skip-check`, mint the first API key, then `check`. One gotcha:
`up` builds the UI image **only if none exists** — after the first build, you
own rebuilding it whenever `cognee-frontend` changes (scenario D).

### Scenario B — Normal start/stop (laptop restart, Docker Desktop restart/upgrade)

No code changed, so nothing to rebuild:

1. Start Docker Desktop and wait until its engine answers (`docker ps` works).
2. Both containers use `restart: unless-stopped`, so the stack normally comes
   back on its own — give the API about a minute.
3. Verify: `docker ps` shows `cognee-team` and `cognee-team-frontend` healthy,
   `curl http://127.0.0.1:8000/health` succeeds, then
   `uv run --with keyring distributed/deploy/team/cognee_team.py check`.
4. If anything is missing or stale, bring the stack up explicitly with the
   approved command:

   ```bash
   unset \
     PIPELINE_COMPACTION_EVERY_N_ITEMS \
     PIPELINE_COMPACTION_INTERVAL_SECONDS \
     LANCEDB_COMPACTION_MAX_TASKS_PER_RUN \
     LANCEDB_COMPACTION_MAX_VERSIONS_PER_RUN \
     LANCEDB_COMPACTION_RETENTION_SECONDS

   COGNEE_API_KEY="$(security find-generic-password -s cognee-team -a COGNEE_API_KEY -w)" \
   COGNIFY_PROCESSING_MODE=sequential \
   COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH=16 \
   KUZU_BUFFER_POOL_SIZE=4294967296 \
   uv run --with keyring distributed/deploy/team/cognee_team.py up \
     --image cognee-team:dev \
     --timeout-seconds 600 \
     --source ~/Documents/Documents/atos-documents \
     --source ~/Documents/Documents/docs-and-guides \
     --source ~/Documents/GIT-HOME
   ```

5. Stop cleanly with `cognee_team.py down` when you are finished for the day.

### Scenario C — Backend-only change (feature work in `cognee/`)

1. Make sure no ingestion or folder sync is running.
2. Rebuild only the API image (from the repository root):

   ```bash
   docker build --build-arg COGNEE_EXTRAS=docs -t cognee-team:dev .
   ```

3. Restart with the wrapper using the approved command (the same `--source`
   values as your first run):

   ```bash
   unset \
     PIPELINE_COMPACTION_EVERY_N_ITEMS \
     PIPELINE_COMPACTION_INTERVAL_SECONDS \
     LANCEDB_COMPACTION_MAX_TASKS_PER_RUN \
     LANCEDB_COMPACTION_MAX_VERSIONS_PER_RUN \
     LANCEDB_COMPACTION_RETENTION_SECONDS

   COGNEE_API_KEY="$(security find-generic-password -s cognee-team -a COGNEE_API_KEY -w)" \
   COGNIFY_PROCESSING_MODE=sequential \
   COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH=16 \
   KUZU_BUFFER_POOL_SIZE=4294967296 \
   uv run --with keyring distributed/deploy/team/cognee_team.py up \
     --image cognee-team:dev \
     --timeout-seconds 600 \
     --source ~/Documents/Documents/atos-documents \
     --source ~/Documents/Documents/docs-and-guides \
     --source ~/Documents/GIT-HOME
   ```

4. Verify as in B.3. If the frontend fails to start with *"joining network
   namespace of container: No such container"* (a known recreate race — see
   Troubleshooting), run `docker rm -f cognee-team-frontend` and repeat step 3.

### Scenario D — Frontend-only change (`cognee-frontend/`)

The wrapper's `up` will **not** refresh an existing UI image, so:

1. Rebuild the UI image (the compose command alone does nothing new — it
   reuses whatever `cognee/cognee-ui:fork` already exists):

   ```bash
   docker build -t cognee/cognee-ui:fork cognee-frontend
   ```

2. Run the approved `up` command again (scenario B.4). It always recreates the frontend, and
   leaves the API container alone when its image and settings did not change.

3. Hard-refresh the browser (Cmd+Shift+R) and confirm the new screen/button.

### Scenario E — Both sides changed, or an upstream sync

1. Build both images (either order; they are independent):
   the API command from scenario C.2 and the UI command from scenario D.1.
2. Restart with the wrapper using the approved command (one step recreates
   both containers in the safe order, with the image pin saved):

   ```bash
   unset \
     PIPELINE_COMPACTION_EVERY_N_ITEMS \
     PIPELINE_COMPACTION_INTERVAL_SECONDS \
     LANCEDB_COMPACTION_MAX_TASKS_PER_RUN \
     LANCEDB_COMPACTION_MAX_VERSIONS_PER_RUN \
     LANCEDB_COMPACTION_RETENTION_SECONDS

   COGNEE_API_KEY="$(security find-generic-password -s cognee-team -a COGNEE_API_KEY -w)" \
   COGNIFY_PROCESSING_MODE=sequential \
   COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH=16 \
   KUZU_BUFFER_POOL_SIZE=4294967296 \
   uv run --with keyring distributed/deploy/team/cognee_team.py up \
     --image cognee-team:dev \
     --timeout-seconds 600 \
     --source ~/Documents/Documents/atos-documents \
     --source ~/Documents/Documents/docs-and-guides \
     --source ~/Documents/GIT-HOME
   ```

3. Verify as in B.3, then run your normal smoke check (open the UI, run a
   folder-source preview).

## Windows

> **Documented, unverified.** No Windows host has run the service steps or the MCP launcher in
> this section. Treat every command as untested and record what you see. Open questions for the
> first real run: whether Docker accepts the drive-letter paths that `up` saves for
> the state and source folders, whether the source-overlap guard handles differently spelled
> Windows paths, and whether `cognee-mcp` exits with its client or leaves an orphan.

Run every command from the repository root in PowerShell.

### 1. Build the images

```powershell
docker build --build-arg COGNEE_EXTRAS=docs -t cognee-team:dev .
docker build -t cognee/cognee-ui:fork cognee-frontend
```

`COGNEE_EXTRAS=docs` enables Word, PowerPoint and Excel ingestion; see the macOS step 1 for what
each image is and when to rebuild it.

### 2. Install tooling

```powershell
# MCP server (Python 3.13 or older)
uv tool install --python 3.13 .\cognee-mcp

# keyring-backed launcher
uv tool install .\scripts\cognee-mcp-launch
uv tool update-shell
```

Open a new PowerShell window after `uv tool update-shell` so the tool directory is on `PATH`.

### 3. Optionally seed keyring values

`up` generates the password and salt if they are absent, so this step is only for choosing your
own values. Run it yourself and do not commit or paste the output.

```powershell
uv run --with keyring python -m keyring set cognee-team COGNEE_DEFAULT_USER_PASSWORD
uv run --with keyring python -m keyring set cognee-team COGNEE_API_KEY_HASH_SALT
```

The service sets the default user's password from this value once, at first start, and never
changes a password the account already has. If you start over with an existing state folder and a
different password, login in step 5 fails with `LOGIN_BAD_CREDENTIALS`.

### 4. Start the service (first run)

This is the PowerShell equivalent of the approved macOS command (replace the
`--source` values with your mounts):

```powershell
Remove-Item Env:PIPELINE_COMPACTION_EVERY_N_ITEMS, Env:PIPELINE_COMPACTION_INTERVAL_SECONDS, `
  Env:LANCEDB_COMPACTION_MAX_TASKS_PER_RUN, Env:LANCEDB_COMPACTION_MAX_VERSIONS_PER_RUN, `
  Env:LANCEDB_COMPACTION_RETENTION_SECONDS -ErrorAction SilentlyContinue
$env:COGNEE_API_KEY = uv run --with keyring python -c "import keyring; print(keyring.get_password('cognee-team', 'COGNEE_API_KEY') or '')"
$env:COGNIFY_PROCESSING_MODE = "sequential"
$env:COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH = "16"
$env:KUZU_BUFFER_POOL_SIZE = "4294967296"
uv run --with keyring .\distributed\deploy\team\cognee_team.py up `
  --image cognee-team:dev `
  --timeout-seconds 600 `
  --skip-check `
  --source "$HOME\Documents\team-docs" `
  --source "$HOME\Documents\team-notes"
```

`--skip-check` is needed on the first run only: `check` needs an API key, and you mint the first
key in the next step. `up` resolves the image, saves its settings in `$HOME\.cognee\team\`,
creates the database volumes, starts Compose, and waits for `/health`. The other `up` options are listed in the macOS section.

To pass LLM credentials, set them in the same PowerShell session before `up`:

```powershell
$env:LLM_PROVIDER = "anthropic"
$env:LLM_MODEL = "anthropic/claude-haiku-4-5-20251001"
$env:LLM_API_KEY = Read-Host "LLM API key"
Remove-Item Env:PIPELINE_COMPACTION_EVERY_N_ITEMS, Env:PIPELINE_COMPACTION_INTERVAL_SECONDS, `
  Env:LANCEDB_COMPACTION_MAX_TASKS_PER_RUN, Env:LANCEDB_COMPACTION_MAX_VERSIONS_PER_RUN, `
  Env:LANCEDB_COMPACTION_RETENTION_SECONDS -ErrorAction SilentlyContinue
$env:COGNEE_API_KEY = uv run --with keyring python -c "import keyring; print(keyring.get_password('cognee-team', 'COGNEE_API_KEY') or '')"
$env:COGNIFY_PROCESSING_MODE = "sequential"
$env:COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH = "16"
$env:KUZU_BUFFER_POOL_SIZE = "4294967296"
uv run --with keyring .\distributed\deploy\team\cognee_team.py up `
  --image cognee-team:dev `
  --timeout-seconds 600 `
  --source "$HOME\Documents\team-docs"
```

Remove the variables afterwards (`Remove-Item Env:LLM_API_KEY, Env:LLM_PROVIDER, Env:LLM_MODEL`).

### 5. Mint the first API key

This logs in as the default user, mints one key, and stores it in Windows Credential Manager. The
password is read from the keyring inside the process, and the key is written to the keyring
without being printed or passed on a command line.

```powershell
@'
import json
import os
import sys
import urllib.parse
import urllib.request

import keyring

SERVICE = os.environ.get("COGNEE_KEYRING_SERVICE", "cognee-team")
BASE = f"http://127.0.0.1:{os.environ.get('COGNEE_HTTP_PORT', '8000')}"
EMAIL = os.environ.get("DEFAULT_USER_EMAIL", "default_user@example.com")

password = keyring.get_password(SERVICE, "COGNEE_DEFAULT_USER_PASSWORD")
if not password:
    sys.exit("COGNEE_DEFAULT_USER_PASSWORD is not in the keyring. Run 'up' first.")

# Loopback only: ignore any proxy settings in the environment.
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(path, body, headers):
    request = urllib.request.Request(BASE + path, data=body, headers=headers, method="POST")
    with opener.open(request, timeout=30) as response:
        return json.load(response)


login = post(
    "/api/v1/auth/login",
    urllib.parse.urlencode({"username": EMAIL, "password": password}).encode(),
    {"Content-Type": "application/x-www-form-urlencoded"},
)
minted = post(
    "/api/v1/auth/api-keys",
    json.dumps({"name": "team-owner"}).encode(),
    {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + login["access_token"],
    },
)
for item in ("COGNEE_WRITE_API_KEY", "COGNEE_API_KEY"):
    keyring.set_password(SERVICE, item, minted["key"])
print("Stored the owner API key in COGNEE_WRITE_API_KEY and COGNEE_API_KEY.")
'@ | uv run --with keyring python -
```

If you started `up` with `--http-port`, set `$env:COGNEE_HTTP_PORT = "9000"` (your port) first. The
default user's email is `default_user@example.com` unless the service was started with
`DEFAULT_USER_EMAIL`; the team Compose file does not set it.

The key is an owner key. Keep it for the helper and the ingest script. Before you connect an MCP
client, replace `COGNEE_API_KEY` with a reader key (see "Read-only keys for MCP clients").

### 6. Verify

```powershell
uv run --with keyring .\distributed\deploy\team\cognee_team.py check
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
$key = uv run --with keyring python -c "import keyring; print(keyring.get_password('cognee-team', 'COGNEE_API_KEY'))"
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/v1/datasets -Headers @{ "X-Api-Key" = $key }
Remove-Variable key
```

`/health` returns `"health":"healthy"`. A fresh service lists no datasets. To confirm office
document support, run the `docker exec cognee-team python -c ...` check from the macOS step 6.

### 7. Connect an MCP client

Follow [Configure MCP Clients](#configure-mcp-clients) and the Windows notes in the per-client
guides in [integrations/README.md](integrations/README.md). The launcher is `cognee-mcp-launch`
(installed under `$HOME\.local\bin`). On Windows it starts `cognee-mcp` as a child process with
inherited stdio, waits for it, and returns its exit code; on macOS it replaces itself with
`cognee-mcp`. Claude Desktop and other apps that do not inherit your shell `PATH` need the
absolute launcher path; that entry has not been tested on Windows.

After you close the client, confirm no `cognee-mcp` process was left behind:

```powershell
Get-Process cognee-mcp -ErrorAction SilentlyContinue
```

If one remains, stop it:

```powershell
Get-Process cognee-mcp | Stop-Process
```

Record the result when you run this for the first time. A leftover process keeps its API key in
its environment. The exposure is bounded by the reader-key policy below (a reader key can only
read the datasets it was granted, and the API listens on loopback), but it is not verified to be
absent.

### Day-to-day commands

Later `up` runs use the same approved command (PowerShell form; the image, env
name and timeout are passed explicitly every time):

```powershell
Remove-Item Env:PIPELINE_COMPACTION_EVERY_N_ITEMS, Env:PIPELINE_COMPACTION_INTERVAL_SECONDS, `
  Env:LANCEDB_COMPACTION_MAX_TASKS_PER_RUN, Env:LANCEDB_COMPACTION_MAX_VERSIONS_PER_RUN, `
  Env:LANCEDB_COMPACTION_RETENTION_SECONDS -ErrorAction SilentlyContinue
$env:COGNEE_API_KEY = uv run --with keyring python -c "import keyring; print(keyring.get_password('cognee-team', 'COGNEE_API_KEY') or '')"
$env:COGNIFY_PROCESSING_MODE = "sequential"
$env:COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH = "16"
$env:KUZU_BUFFER_POOL_SIZE = "4294967296"
uv run --with keyring .\distributed\deploy\team\cognee_team.py up `
  --image cognee-team:dev `
  --timeout-seconds 600 `
  --source "$HOME\Documents\team-docs"
uv run --with keyring .\distributed\deploy\team\cognee_team.py check
uv run --with keyring .\distributed\deploy\team\cognee_team.py down
```

For rebuilding after code changes (backend-only, frontend-only, or both) and
for restarts after a laptop or Docker Desktop restart, follow
[Restarting and rebuilding: pick your scenario](#restarting-and-rebuilding-pick-your-scenario)
above; the commands there are macOS-shell form, the PowerShell equivalents
follow the patterns in this section.

## Configure MCP Clients

Step-by-step setup for each client (Claude Code, Copilot CLI, Copilot Chat, Claude Desktop, Kiro
Crew) is in [integrations/README.md](integrations/README.md). This section describes the launcher
they all use.

Launch `cognee-mcp` through the wrapper so it always uses `X-Api-Key` auth and local loopback.

```bash
cognee-mcp-launch
```

The launcher enforces:

- `--transport stdio`
- `--tool-mode all`
- `--api-url http://127.0.0.1:${COGNEE_HTTP_PORT:-8000}` (or `COGNEE_MCP_API_URL` when set)
- `COGNEE_API_AUTH_SCHEME=x-api-key`
- `TELEMETRY_DISABLED=1`
- proxy vars cleared (`HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY`)

Replace any older `cognee` entry that runs `cognee-mcp` directly (for example `uv run ... cognee-mcp` with `SYSTEM_ROOT_DIRECTORY` or `DATA_ROOT_DIRECTORY`). That form runs in direct
mode against a local database, so it bypasses the service, the API key and the tool-mode
setting, and it shows different data from the service.

To confirm a client uses the service, check its MCP log for
`Cognee client initialized in API mode: http://127.0.0.1:8000` and
`MCP tool mode 'all': advertising all 6 tools`.

### Read-only keys for MCP clients

Your MCP client signs in as a second user, `mcp_reader@example.com`, that can search the datasets
you choose and cannot change them. One reader serves every client on the computer, because they all
start through `cognee-mcp-launch`, which reads one Keychain item: `COGNEE_API_KEY`.

Before you start, the stack is running, [step 5](#5-mint-the-first-api-key) is done, and you have
ingested at least one dataset. Access is granted per dataset.

#### 1. Create the reader and store its key

Replace `team_docs` with your dataset name, or several names separated by commas. Then paste the
whole block into a terminal. It works from any folder.

```bash
DATASETS="team_docs" uv run --no-project --with keyring python - <<'PY'
import json
import os
import secrets
import sys
import urllib.error
import urllib.parse
import urllib.request

import keyring

SERVICE = os.environ.get("COGNEE_KEYRING_SERVICE", "cognee-team")
BASE = f"http://127.0.0.1:{os.environ.get('COGNEE_HTTP_PORT', '8000')}"
OWNER = os.environ.get("DEFAULT_USER_EMAIL", "default_user@example.com")
READER = "mcp_reader@example.com"
NAMES = [name.strip() for name in os.environ.get("DATASETS", "").split(",") if name.strip()]

# Loopback only: ignore any proxy settings in the environment.
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call(path, headers=None, payload=None, form=None):
    headers = dict(headers or {})
    body = None
    if payload is not None:
        body = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    if form is not None:
        body = urllib.parse.urlencode(form).encode()
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    request = urllib.request.Request(BASE + path, data=body, headers=headers)
    with opener.open(request, timeout=30) as response:
        return json.load(response)


def sign_in(email, password):
    token = call("/api/v1/auth/login", form={"username": email, "password": password})
    return {"Authorization": "Bearer " + token["access_token"]}


owner_password = keyring.get_password(SERVICE, "COGNEE_DEFAULT_USER_PASSWORD")
if not owner_password:
    sys.exit("COGNEE_DEFAULT_USER_PASSWORD is not in the keyring. Run 'up' first.")
owner = sign_in(OWNER, owner_password)

owned = {dataset["name"]: dataset["id"] for dataset in call("/api/v1/datasets", owner)}
missing = [name for name in NAMES if name not in owned]
if not NAMES or missing:
    sys.exit(
        f"Set DATASETS to existing dataset names. Not found: {missing}. "
        f"You have: {sorted(owned)}"
    )

# The reader's password is generated once and kept in the keyring, so this can be run again.
password = keyring.get_password(SERVICE, "COGNEE_READER_PASSWORD")
if not password:
    password = secrets.token_urlsafe(24)
    keyring.set_password(SERVICE, "COGNEE_READER_PASSWORD", password)
try:
    call("/api/v1/auth/register", payload={"email": READER, "password": password})
except urllib.error.HTTPError as error:
    if b"REGISTER_USER_ALREADY_EXISTS" not in error.read():
        raise
reader = sign_in(READER, password)
reader_id = call("/api/v1/users/me", reader)["id"]

call(
    f"/api/v1/permissions/datasets/{reader_id}?permission_name=read",
    owner,
    payload=[owned[name] for name in NAMES],
)

# Keep a stored key that is already the reader's: a user can hold only 10 keys.
key = keyring.get_password(SERVICE, "COGNEE_API_KEY")
try:
    is_reader_key = bool(key) and call("/api/v1/auth/me", {"X-Api-Key": key})["email"] == READER
except urllib.error.HTTPError as error:
    if error.code != 401:
        raise
    is_reader_key = False
if not is_reader_key:
    key = call("/api/v1/auth/api-keys", reader, payload={"name": "mcp-client"})["key"]
    keyring.set_password(SERVICE, "COGNEE_API_KEY", key)

visible = sorted(dataset["name"] for dataset in call("/api/v1/datasets", {"X-Api-Key": key}))
print(f"COGNEE_API_KEY now holds a read-only key for {READER}.")
print(f"It can read: {', '.join(visible)}")
PY
```

Expected, with your dataset names:

```text
COGNEE_API_KEY now holds a read-only key for mcp_reader@example.com.
It can read: team_docs
```

A wrong name stops the script and lists the datasets you have. The key and the passwords are never
printed. You do not need to copy or type the key anywhere.

#### 2. Install the two client tools

From the root of your clone:

```bash
uv tool install --python 3.13 ./cognee-mcp
uv tool install ./scripts/cognee-mcp-launch
```

#### 3. Register the server with your client

The configuration holds no key, URL or environment variables. For Claude Code:

```bash
claude mcp add --scope user cognee cognee-mcp-launch
claude mcp get cognee
```

The second command should show `Status: ✔ Connected`. Then quit and reopen the client.

For clients configured with a JSON file, the entry is:

```json
{
  "mcpServers": {
    "cognee": { "command": "cognee-mcp-launch", "args": [] }
  }
}
```

File locations and the differences per client (Claude Desktop needs the full path, VS Code uses
other key names) are in [integrations/README.md](integrations/README.md). Where those guides ask
you to paste a key into the Keychain, skip it: step 1 has stored it.

Set these in the client's `env` block only when they apply:

| Variable | When |
| --- | --- |
| `COGNEE_HTTP_PORT` | The stack was started with `--http-port`. |
| `COGNEE_KEYRING_SERVICE` | The stack was started with `--env-name <name>`; the value is `cognee-<name>`. |

Set the same variables in the shell when you run the script in step 1 for such a stack.

#### What the reader can and cannot do

- It can `recall` from the datasets you granted. A `recall` without a dataset searches all of them.
  If two datasets it can read share a name, a `recall` by that name searches both.
- `forget`, and `remember` into one of your datasets by ID, are refused with HTTP 403.
- `remember` with a dataset **name** creates a separate dataset owned by the reader, even when you
  have a dataset with that name. Yours is not touched, and you do not see the reader's. This is an
  accepted risk (FR-0005).

#### When to run step 1 again

- You ingested a new dataset the client should read. List every name you want to add.
- You ran [step 5](#5-mint-the-first-api-key) again. It puts an owner key back in `COGNEE_API_KEY`.
- You ran `reset`, or moved to new volumes.

These steps ran on 2026-12-25 on macOS against a separate test stack, including a `recall`
through `cognee-mcp-launch`. The client registration commands in step 3 were not run.

Running it again adds access; it does not remove any. The owner key stays in
`COGNEE_WRITE_API_KEY`, which `scripts/cognee_ingest.py` and `cognee_team.py check` use, so both
keep working.

## Sessions and Signing Secrets

Session lifetime is pinned to 15 minutes:

- `docker-compose.yml` sets `JWT_LIFETIME_SECONDS: "900"` and `cognee_team.py check` fails if the
  container reports any other value, including a missing or empty one.
- After 900 seconds the API rejects the token. API keys are not sessions and are not affected.
- The issued token is not revoked server-side, so a copied token stays valid until expiry; the
  short lifetime bounds that.

The API signs sessions with three stable secrets: `FASTAPI_USERS_JWT_SECRET`,
`FASTAPI_USERS_RESET_PASSWORD_TOKEN_SECRET` and `FASTAPI_USERS_VERIFICATION_TOKEN_SECRET`.
`up` generates each into the keyring (item name equals the variable name) when absent and passes
it to Compose at runtime. The values are never printed and never written to a file, so sessions
survive a restart. Rotate one with:

```bash
uv run --with keyring python -m keyring set cognee-team FASTAPI_USERS_JWT_SECRET
```

The command is the same in PowerShell.

## Host-header Allow-list

The API (and the optional UI) refuses any request whose `Host` header is not in `ALLOWED_HOSTS`
(HTTP 400, `Invalid host header`). This stops DNS rebinding: a web page you visit cannot make your
browser talk to `127.0.0.1` under another name. The team compose file pins it to
`localhost,127.0.0.1,[::1],cognee`, and `cognee_team.py check` fails if the API container differs.

- Use `127.0.0.1` or `localhost` in URLs. A LAN address or another host name gets 400 until you
  add it to `ALLOWED_HOSTS` in the compose file (and in the `check` pin).

## Where the Data Lives

Each stack keeps its databases in two Docker volumes and its settings in one host folder. For the
default stack, `team`:

| Where | Content |
| --- | --- |
| Volume `cognee-team_system` | Relational, graph and vector databases |
| Volume `cognee-team_data` | Stored copies of the ingested documents |
| `~/.cognee/team/` (`$HOME\.cognee\team\` on Windows) | `compose.env` (settings, no secrets), `home/` (logs), `gitleaks.ignore` |
| `~/.cognee/model-cache/` | Downloaded models, shared by every stack on this computer |
| OS keyring, service `cognee-team` | Passwords, signing secrets and API keys |

The databases must stay on volumes. Docker Desktop shares host folders with containers over
virtiofs, and cognify fails there with `Checkpoint failed` (FR-0036,
[ADR-0005](../adr/0005-adr-team-databases-on-docker-volumes.md)). `check` fails if either folder
is not on a volume.

`cognee-cli` run without `--api-url` uses a separate embedded database (inside the
tool install, or the repository's `.cognee_system` when run from a checkout), so its datasets do
not appear in the service and the service's datasets do not appear there. Pass
`--api-url http://127.0.0.1:8000` and the API key to read the service, and set `COGNEE_ENV_FILE`
to an empty file so a repository `.env` is not loaded.

## Ingest Data Safely

Upstream 1.6.7 added `ACCEPT_LOCAL_FILE_PATH`: unset, the API refuses any server-side path from a
network caller (HTTP 403). `scripts/cognee_ingest.py` posts container paths such as `/sources/3/...`
to `/api/v1/remember`, so the team compose file pins `ACCEPT_LOCAL_FILE_PATH=true`, and
`cognee_team.py` checks it like the other pins. This does not widen access: the roots allowlist
(`COGNEE_ALLOWED_LOCAL_FILE_ROOTS=/sources`) and strict ingest below remain the enforcing controls.
If you set it to `false`, every path ingest fails with 403 and only uploads and text still work.

The team deployment enables `COGNEE_STRICT_INGEST_PATHS=true`, so the API server enforces
caller-ingest boundaries (not just `scripts/cognee_ingest.py`): path-shaped `raw_data`/local
file inputs outside configured external roots are refused with HTTP 400, cognee-managed roots
(`data`, `system`, `cache`, `logs`, `repos`) are denied as caller-supplied ingest sources,
and directly named local files are denied when they match built-in or global
`~/.cognee/.cogneeignore` rules. Directory walks keep normal `.cogneeignore`/skip behavior,
and internal cognee reads are unaffected.

Strict mode also covers uploads (FR-0019). An uploaded file whose filename matches a built-in or
global `~/.cognee/.cogneeignore` rule (for example `.env`, `.env.*`, `*.pem`, `*_credentials*`;
`../../.env` is judged as `.env`) is refused with HTTP 400 naming the rule source and pattern.
Uploads have no server-side path, so the path-root rules do not apply to them, and directory-level
or inline `exclude` patterns apply only to directory walks. Every strict check runs before the
dataset is created, so a refused `/api/v1/add` or `/api/v1/remember` request, including one
refused item in a mixed request, leaves no empty dataset. `content_type='code'` checks local
repository paths the same way; remote git URLs are not local paths. Session memory
(`session_id`) stores text and is not checked. Datasets that earlier refused requests already
left empty are not cleaned up; remove them with `forget()`.

`cognee-mcp` in API mode reads a local file and uploads its bytes, so it relies on this
server-side check (the MCP client has no policy of its own). `cognee-mcp` in local mode is a
trusted local process and stays outside the server path policy. Strict mode is opt-in
(`COGNEE_STRICT_INGEST_PATHS`, off by default) and controls path roots plus the global deny
layer; since FR-0033 the **built-in** denies and the folder gate below apply in every mode.

**Required `.cogneeignore` at every folder root (FR-0033).** Before any folder is listed,
scanned, or previewed, Cognee checks for `<root>/.cogneeignore`. Present (any content,
including empty) proceeds untouched. Missing requires a choice — the standard cross-platform
template created at the target folder, a custom file, or deny — and denial, an unwritable
target, or an invalid custom file blocks the ingest with a structured
`cogneeignore_*` error, a log line, and a user-visible notification, leaving no dataset,
source, or applied files behind. `scripts/cognee_ingest.py` reconciles host-side (the host
folder is writable even though the container mount is read-only) via prompt or
`--cogneeignore default|custom|deny` / `--cogneeignore-from <file>`; a UI-only flow against a
read-only mount blocks until the file is placed on the host (`cognee-cli ignore init <folder>`
creates it). A deleted `.cogneeignore` blocks folder syncs until it is restored: on
read-only mounts the server cannot write, so download the template from the blocked
source tile (or `cognee-cli ignore init <host-folder>`), place it at the host path named
in the error, then re-run Preview. Cognee never reads or edits `.gitignore`; a `.gitignore` alone does not satisfy the gate.
Managed clones are exempt from creation but honor a committed `.cogneeignore` read-only.
See the [`.cogneeignore` guide](cogneeignore.md).

When you change cognee source in a checkout, run it with `uv run` (or reinstall the tool): an
installed `cognee-cli` can lag the checkout and will not show the change.

Always ingest directories through `scripts/cognee_ingest.py`. Run it from the repository root
(the command is the same in PowerShell; the path is the container path, so it uses forward
slashes on every OS).

```bash
uv run --with keyring scripts/cognee_ingest.py /sources/1/project-docs --dataset team_docs
```

Arguments:

| Argument         | Required | Default                                | Purpose                                                             |
| ---------------- | -------- | -------------------------------------- | ------------------------------------------------------------------- |
| `path`         | yes      |                                        | Directory under `/sources/<1\|2\|3>/`, as seen inside the container |
| `--dataset`    | yes      |                                        | Dataset to create or extend                                         |
| `--http-port`  | no       | port saved by `up`                     | API port                                                            |
| `--env-name`   | no       | `team`                                 | Stack to ingest into                                                |
| `--timeout`    | no       | 1800                                   | Seconds to wait for the API                                         |
| `--background` | no       | off                                    | Return once files are stored; cognify continues on the server       |

The script exits 0 on success and 1 on any refusal or failed request.

Preflight behavior:

- Runs `cognee_team.py check`.
- Refuses paths outside `/sources/<1|2|3>/`, and paths that resolve outside the slot's host
  directory.
- Refuses file paths (directories only).
- Runs a Gitleaks 8.30.1 preflight over the current host directory with `--no-git`. The helper
  always uses Gitleaks' default rules plus only the FR-0026 path allowlist for directories Cognee
  never ingests. A target's `.gitleaks.toml` and inline `gitleaks:allow` comments do not control
  this preflight.
- Applies exact reviewed fingerprints from
  `~/.cognee/<env-name>/gitleaks.ignore`; any unreviewed finding blocks ingestion. A
  `.gitleaksignore` at the scan root also blocks the preflight because Gitleaks always loads that
  file and no flag can disable it.
- Writes an always-redacted report to `~/.cognee/<env-name>/gitleaks-report.json` with mode
  `0600`. The previous report is deleted first; a new report exists whenever Gitleaks runs,
  including when the scan fails or findings block the request.
- Rejects `.cogneeignore` re-includes that clash with `global.cogneeignore` deny patterns. The
  target directory's file and nested `.cogneeignore` files are checked (FR-0033).
- Reconciles the required `.cogneeignore` at the target root host-side before posting
  (prompt, `--cogneeignore default`, or `--cogneeignore-from <file>`); refusal exits 1 with
  the remediation.
- `global.cogneeignore` also lists environments and caches the built-in skips do not cover
  (`.local-cache/`, `.venv-runtime/`, `site-packages/`, `.tox/`, `.cache/`, `htmlcov/`,
  `**/build/lib/`, `*-worktrees/`, `.terraform/`, `*.tfstate`, ...). cognee does not read
  `.gitignore`, so a path ignored by git is still ingested unless one of these rules matches it.
  FR-0026 found a 4.3 GB uv package cache (`.local-cache/`) contributing 655 documents, including
  an 860 KB minified JavaScript report that took two hours to process. A pattern with a `/` in the
  middle is anchored to the ingestion root; write `**/build/lib/` to match at any depth. A change
  to this file reaches the container on the next `up`.
- Reads the owner key from the keyring item `COGNEE_WRITE_API_KEY`.

### Review a Gitleaks finding

The state root is `~/.cognee/<env-name>`, `~/.cognee/team` for the default stack. It is
outside every configured source slot:

```bash
STATE_ROOT="$HOME/.cognee/team"
REPORT="$STATE_ROOT/gitleaks-report.json"
IGNORE="$STATE_ROOT/gitleaks.ignore"
```

The helper never reveals the candidate value in terminal output or in the report. Open the
reported file at `StartLine` to inspect the value. A test or fixture path is not proof that a
value is synthetic: confirm that it is a placeholder, mock, or test-only value and is not
usable.

After a blocked ingest, list all findings in the redacted report:

```bash
jq '.[] | {
  rule: .RuleID,
  description: .Description,
  file: .File,
  line: .StartLine,
  fingerprint: .Fingerprint,
  secret: .Secret,
  match: .Match
}' "$REPORT"
```

Exceptions are manual and one exact fingerprint at a time. Do not paste every fingerprint in
bulk. For each reviewed finding, append a review comment followed by one or more exact
fingerprints:

```bash
# Run once when this env has no review file.
umask 077
touch "$IGNORE"
chmod 600 "$IGNORE"
${EDITOR:?set EDITOR} "$IGNORE"
```

Use this format:

```text
# reviewed 2026-12-09 John Castano: synthetic private-key fixture for test XYZ
/Users/johncastano/Documents/GIT-HOME/example/tests/fixture.md:private-key:1
```

The header covers all fingerprints until the next blank line or review comment. The reviewer,
date, reason, and absolute fingerprint are mandatory. Trailing comments on fingerprint lines,
duplicate entries, relative paths, missing review comments, and mode other than `0600` make the
file invalid and block the preflight. The helper never edits this file.

Run the ingest again. The terminal distinguishes:

| Status                                    | Meaning and action                                                                                                    |
| ----------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `gitleaks unavailable`                  | Install Gitleaks 8.30.1 on `PATH`; no report remains.                                                               |
| `invalid suppression file`              | Fix the named line and run `chmod 600 "$IGNORE"`; no report remains.                                                |
| `source-controlled suppression present` | Remove `.gitleaksignore` from the exact scan root, or choose a parent or child directory; no report remains.        |
| `gitleaks scan failed`                  | Diagnose the Gitleaks stderr tail and config or filesystem error. This is not a finding result; the report is `[]`. |
| `gitleaks findings detected`            | Review every listed finding. A same-rule finding elsewhere is still new; remediate it or add one exact review.        |
| `gitleaks preflight: passed`            | No unreviewed findings. The line states how many reviewed fingerprints were suppressed and FR-0026 rules skipped.     |

Any reviewed fingerprint under the scanned directory that no longer appears is printed as a
stale warning. Remove its block. Moving or editing the original finding changes its fingerprint
and fails again as new. A new `--env-name` starts with no review file and therefore has no
exceptions.

Do not create `.gitleaks.toml` allowlists, add `gitleaks:allow` comments, or put a
`.gitleaksignore` in the scan root to bypass the helper. The generated config takes precedence
over every source-controlled config and inline comment. The preflight keeps `--no-git`: it scans
the current files Cognee can ingest, not historical commits.

The call waits for the whole add and cognify run. Options:

- `--timeout <seconds>` (default 1800). On a timeout the script reports it; the server keeps
  working.
- `--background` returns once the files are stored and cognify continues on the server. Check
  progress with the MCP `cognify_status` tool.
- `--documents-only` ingests only repository prose with `.md`, `.mdx`, or `.html` extensions.
  Extensions are matched case-insensitively. Source code, lockfiles, JSON/YAML/log files, images,
  `.git/`, `node_modules/`, and other excluded file types are not emitted.

`--documents-only` is opt-in. Without it, an existing code-project route keeps its current
behavior: it creates the code-repo manifest and also emits loader-claimed document files,
subject to the existing key and loader behavior. `documents_only=True` is available directly on
the SDK `add()`/`remember()` calls and as `documents_only=true` on `POST /api/v1/add` and
`POST /api/v1/remember`.

Repository documents-only ingest accepts local directories and GitHub/GitLab repository URLs.
It applies the built-in skips, the global `~/.cognee/.cogneeignore`, the target directory's
`.cogneeignore` (nested files included), and inline `exclude` patterns in the normal
last-match-wins order, after the FR-0033 reconcile gate at the local target root (cloned
URLs are creation-exempt and honor a committed file read-only). As in a
plain directory walk, ignored directories cannot be re-included below that ignored directory.
The allow-list is then applied after ignore rules. It works with a keyless stack; markdown,
MDX, and HTML are stored through the normal keyless document pipeline. The server logs bounded
skip summaries by ignore source and allow-list exclusion.

Linked Git worktrees are also pruned independently of folder-name conventions. Cognee detects
a linked checkout by its `.git` file pointing into the primary repository's
`.git/worktrees/<name>` directory, so renaming or changing a `*-worktrees` prefix does not
change the result. A normal primary checkout remains eligible; linked worktrees are skipped as
redundant duplicate checkouts.

The server logs the files it skipped. The API response has no skip
list, so look for the skip lines in the log the server writes to `~/.cognee/team/home/logs/`
(`$HOME\.cognee\team\home\logs\` on Windows).

### Verify an ingest

- The `/health` and `/api/v1/datasets` checks in step 6 of your OS section return a healthy
  response and list the dataset.
- From an MCP client, `cognify_status` reports the run and `recall` scoped to the dataset returns
  its content.

A dataset created with a local `cognee-cli remember` lives in a different database and does not
appear here (see "Where the Data Lives").

### Read dataset status versus per-item state

`cognify_status` and `GET /api/v1/datasets/status` report the dataset's latest **run**, ranked by
when that run started (falling back to row creation for older rows). Use them to answer "is the
dataset's most recent processing finished, running, or failed?", not "did every file succeed?".

Per-item `pipeline_status` answers the second question. A dataset can report `COMPLETED` while
individual items show an error, and `ERRORED` is only meaningful for the latest run. Startup
recovery closes abandoned runs as `ERRORED` with their original start time, so an abandoned run
that was followed by a newer completed run no longer masks it (FR-0012). Before re-running a
dataset because it shows `ERRORED`, check the latest run and the per-item state.

### Low-memory hosts: recover a stuck cognify and run it sequentially

Use this when ingest finished (the files are stored) but `GET /api/v1/datasets/status` keeps
reporting `DATASET_PROCESSING_STARTED` and `processing-status` shows few or no completed items.

**Recognize the failure.** A run killed for lack of memory leaves its row `STARTED` and says
nothing more. Look for these:

- `docker logs cognee-team` contains `Worker (pid:N) was sent SIGKILL! Perhaps out of memory?`.
  Gunicorn then boots a new worker and the container itself does not restart, so `RestartCount`
  stays `0`. `docker inspect cognee-team` reports `OOMKilled=true` from then on.
- `GET /api/v1/datasets/status/progress` returns `"stalled": true` once the run has shown no
  progress for `PIPELINE_STALLED_AFTER_SECONDS` (default 900). `stalled` is derived on every
  read and changes no run state; it means "no progress for a while", not "failed". A run that
  never recorded progress is judged from when it started.
- `progress` carries `completed_items`, `total_items`, `current_stage`, and, from this version
  on, `active_items`, `queued_items`, `pending_items` and `last_progress_at` (the time of the
  last item start, item finish or stage tick). The server writes a snapshot at most every
  `PIPELINE_PROGRESS_INTERVAL_SECONDS` (default 30), on top of the existing per-item ticks.

**Fix the cause first.** The measured cause of one such incident was GLiNER schema discovery:
it probed up to 3000 words of a document in one unbatched call, and memory grew roughly with the
square of that length (500 words about +0.8 GiB, 800 words +1.9 GiB, 1200 words over +3 GiB, on
the 1.6 GiB model baseline). Any document of about 1500 words or more could kill the worker at
any concurrency. The probe is now capped at 384 words. This needs a rebuilt image
(`docker build -t cognee-team:dev .`); sequential mode alone would not have helped.

**Retry without re-running `/remember`.** The rows are already stored, and cognify skips items
that finished. Use the following runbook after a code change, an OOM, or an intentionally
stopped low-memory run.

#### Low-memory hosts: repeatable rebuild, restart and resume

Run these commands from the repository root. Replace the dataset and source placeholders, but
pass every source slot on every `up`; `up` replaces the mounted source configuration rather
than merging it with the prior one.

##### 1. Record the current source mounts and processing state

```bash
grep -E '^COGNEE_SOURCE_[0-9]+=' ~/.cognee/team/compose.env
docker ps --format 'table {{.Names}}\t{{.Status}}'
```

If an active run is healthy and making progress, let it finish before rebuilding. To stop it
first, cancel it (step 9) and wait until its status leaves `DATASET_PROCESSING_STARTED`. For an
emergency stop, continue to step 2 instead; completed items are kept, while the unfinished item
is left for abandoned-run recovery.

##### 2. Safely stop the stack

```bash
uv run --with keyring distributed/deploy/team/cognee_team.py down
```

This stops `cognee-team` and `cognee-team-frontend` without deleting their volumes. Do not use `docker kill`: `down` gives Docker and the Python processes
a normal shutdown first.

##### 3. Rebuild the API and fork UI images

The API image contains the Python package, GLiNER runtime and the FR-0025 processing changes.
The frontend is a separate image; rebuild it even if the frontend code has not changed when you
want a fully reproducible rebuild.

```bash
docker build --build-arg COGNEE_EXTRAS=docs -t cognee-team:dev .
docker build -t cognee/cognee-ui:fork cognee-frontend
```

Keep `--build-arg COGNEE_EXTRAS=docs` on every rebuild: an image built without it loses office
document support. `--no-cache` is not required.

##### 4. Bring the stack back online with low-memory settings

Use the approved command. It clears any per-run compaction overrides so this
sequence uses the tested Compose defaults, and passes every source slot:

```bash
unset \
  PIPELINE_COMPACTION_EVERY_N_ITEMS \
  PIPELINE_COMPACTION_INTERVAL_SECONDS \
  LANCEDB_COMPACTION_MAX_TASKS_PER_RUN \
  LANCEDB_COMPACTION_MAX_VERSIONS_PER_RUN \
  LANCEDB_COMPACTION_RETENTION_SECONDS

COGNEE_API_KEY="$(security find-generic-password -s cognee-team -a COGNEE_API_KEY -w)" \
COGNIFY_PROCESSING_MODE=sequential \
COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH=16 \
KUZU_BUFFER_POOL_SIZE=4294967296 \
uv run --with keyring distributed/deploy/team/cognee_team.py up \
  --image cognee-team:dev \
  --timeout-seconds 600 \
  --source ~/Documents/Documents/atos-documents \
  --source ~/Documents/Documents/docs-and-guides \
  --source ~/Documents/GIT-HOME
```

These settings are recommended for a memory-starved 16 GB macOS host:

| Setting                                 | Value          | Effect                                                                                                                                |
| --------------------------------------- | -------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `COGNIFY_PROCESSING_MODE`             | `sequential` | One data item and one GLiNER runtime batch at a time.                                                                                 |
| `COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH` | `16`         | Preferred throughput/memory balance from FR-0026. Do not lower it for Ladybug buffer-manager failures.                                |
| `KUZU_BUFFER_POOL_SIZE`               | `4294967296` | FR-0031 stopgap for `git-repository-prose` on this 16 GB host. The pool must exceed the Ladybug graph file size; 2x is recommended. |
| `COGNEE_API_KEY`                      | Keychain     | Read from the `cognee-team` keyring item, never typed or saved to a file. No `COGNEE_UI_TAG` is set: its default is `fork`, the repository's UI image. |

The five compaction controls cleared above then use these Compose defaults:

- `PIPELINE_COMPACTION_EVERY_N_ITEMS`
- `PIPELINE_COMPACTION_INTERVAL_SECONDS`
- `LANCEDB_COMPACTION_MAX_TASKS_PER_RUN`
- `LANCEDB_COMPACTION_MAX_VERSIONS_PER_RUN`
- `LANCEDB_COMPACTION_RETENTION_SECONDS`

Startup recovery (rolling back runs that a stopped process left unfinished) runs in the
background, so `/health` answers within seconds and `up` succeeds while it is still working. Its
progress is the `readiness` field of `/health`: `recovering`, then `ready` (or `failed`, with
`readiness_error`). While recovering, `/health` answers 200 with `health: degraded` without
probing databases that the rollback may be holding; `/health/detailed` retains the full
dependency checks. `GET /health/ready` answers 503 until it is `ready`. A large rollback can
take several minutes; wait for it before starting work on the affected dataset:

```bash
until curl -fsS http://127.0.0.1:8000/health/ready >/dev/null 2>&1; do
  curl -fsS http://127.0.0.1:8000/health | jq -c '{health, readiness, readiness_error}'
  sleep 15
done

uv run --with keyring distributed/deploy/team/cognee_team.py check
docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}'
```

##### 5. Find the dataset

Every snippet in steps 5 to 9 starts from a fresh terminal: it reads the API key from the macOS
keychain and looks the dataset up by name, so nothing has to be exported beforehand. Set
`COGNEE_DATASET_NAME` to your dataset in each one.

List the datasets you can see:

```bash
COGNEE_API_KEY="$(security find-generic-password -s cognee-team -a COGNEE_API_KEY -w)"

curl -fsS -H "X-Api-Key: $COGNEE_API_KEY" http://127.0.0.1:8000/api/v1/datasets |
  jq -r '.[] | "\(.id)  \(.name)"'
```

An empty result or a 401 means the key is missing or wrong: mint one with "Mint the first API
key" above.

##### 6. Inspect the current run and item state

Before starting another run, check whether a cognify run is already in progress:

```bash
COGNEE_DATASET_NAME="git-repository-prose"
COGNEE_API_KEY="$(security find-generic-password -s cognee-team -a COGNEE_API_KEY -w)"
COGNEE_DATASET_ID="$(
  curl -fsS -H "X-Api-Key: $COGNEE_API_KEY" http://127.0.0.1:8000/api/v1/datasets |
    jq -r --arg name "$COGNEE_DATASET_NAME" '.[] | select(.name == $name) | .id'
)"
echo "dataset: ${COGNEE_DATASET_ID:-NOT FOUND} ($COGNEE_DATASET_NAME)"

curl -fsS -G -H "X-Api-Key: $COGNEE_API_KEY" \
  --data-urlencode "dataset=$COGNEE_DATASET_ID" \
  --data-urlencode "pipeline=cognify_pipeline" \
  http://127.0.0.1:8000/api/v1/datasets/status/progress | jq .

curl -fsS -G -H "X-Api-Key: $COGNEE_API_KEY" \
  --data-urlencode "pipeline=cognify_pipeline" \
  "http://127.0.0.1:8000/api/v1/datasets/$COGNEE_DATASET_ID/processing-status" |
  jq '{total, completed, pending}'
```

Do not start another cognify run while one reports `DATASET_PROCESSING_STARTED` and its progress
still advances: let it finish, or cancel it (step 9). A run left `STARTED` by a process that is
gone is closed by abandoned-run recovery, at startup and then every 5 minutes, once it is older
than `COGNEE_STALE_RUN_RECOVERY_MIN_AGE_SECONDS` (default 3600); do not repeatedly POST cognify
while it waits.

##### 7. Resume processing the stored rows

This is a cognify-only resume. It does not reread the source tree, rerun `/remember`, or rerun
completed items:

```bash
COGNEE_DATASET_NAME="git-repository-prose"
COGNEE_API_KEY="$(security find-generic-password -s cognee-team -a COGNEE_API_KEY -w)"
COGNEE_DATASET_ID="$(
  curl -fsS -H "X-Api-Key: $COGNEE_API_KEY" http://127.0.0.1:8000/api/v1/datasets |
    jq -r --arg name "$COGNEE_DATASET_NAME" '.[] | select(.name == $name) | .id'
)"
echo "dataset: ${COGNEE_DATASET_ID:-NOT FOUND} ($COGNEE_DATASET_NAME)"

curl -fsS -X POST -H "X-Api-Key: $COGNEE_API_KEY" -H "Content-Type: application/json" \
  -d "{\"dataset_ids\":[\"$COGNEE_DATASET_ID\"],\"run_in_background\":true,\"processing_mode\":\"sequential\"}" \
  http://127.0.0.1:8000/api/v1/cognify | jq .
```

The response names the new run (`pipeline_run_id`) with status `PipelineRunStarted`. Keep
`run_in_background` set: only background runs can be cancelled (step 9).

##### 8. Monitor processing

```bash
COGNEE_DATASET_NAME="git-repository-prose"
COGNEE_API_KEY="$(security find-generic-password -s cognee-team -a COGNEE_API_KEY -w)"
COGNEE_DATASET_ID="$(
  curl -fsS -H "X-Api-Key: $COGNEE_API_KEY" http://127.0.0.1:8000/api/v1/datasets |
    jq -r --arg name "$COGNEE_DATASET_NAME" '.[] | select(.name == $name) | .id'
)"
echo "dataset: ${COGNEE_DATASET_ID:-NOT FOUND} ($COGNEE_DATASET_NAME)"

while true; do
  date
  curl -fsS -G -H "X-Api-Key: $COGNEE_API_KEY" \
    --data-urlencode "dataset=$COGNEE_DATASET_ID" \
    --data-urlencode "pipeline=cognify_pipeline" \
    http://127.0.0.1:8000/api/v1/datasets/status/progress | jq -c '.[]'

  curl -fsS -G -H "X-Api-Key: $COGNEE_API_KEY" \
    --data-urlencode "pipeline=cognify_pipeline" \
    "http://127.0.0.1:8000/api/v1/datasets/$COGNEE_DATASET_ID/processing-status" |
    jq -c '{total, completed, pending}'

  docker stats cognee-team --no-stream --format 'memory={{.MemUsage}} cpu={{.CPUPerc}}'
  sleep 300
done
```

Press `Ctrl-C` to stop this monitor only; it does not stop cognify. `"stalled": true` means no
progress for `PIPELINE_STALLED_AFTER_SECONDS` (default 900); check the logs before acting:

```bash
docker logs --since 10m cognee-team --tail 200
```

##### 9. Cancel or stop processing

**Cancel one dataset's run.** This stops the dataset's running background cognify run without
restarting the server; other datasets and requests are not affected:

```bash
COGNEE_DATASET_NAME="git-repository-prose"
COGNEE_API_KEY="$(security find-generic-password -s cognee-team -a COGNEE_API_KEY -w)"
COGNEE_DATASET_ID="$(
  curl -fsS -H "X-Api-Key: $COGNEE_API_KEY" http://127.0.0.1:8000/api/v1/datasets |
    jq -r --arg name "$COGNEE_DATASET_NAME" '.[] | select(.name == $name) | .id'
)"
echo "dataset: ${COGNEE_DATASET_ID:-NOT FOUND} ($COGNEE_DATASET_NAME)"

curl -sS -X POST -H "X-Api-Key: $COGNEE_API_KEY" \
  -w '\nHTTP %{http_code}\n' \
  "http://127.0.0.1:8000/api/v1/cognify/$COGNEE_DATASET_ID/cancel"
```

| Answer                                             | Meaning                                                                                                              |
| -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `202` `{"status":"cancelling", ...}`           | Cancel requested. The run rolls back its unfinished item, keeps the completed ones and closes.                       |
| `409` "no cognify run in progress"               | Nothing to cancel.                                                                                                   |
| `409` "not a background run of this API process" | The run was started without `run_in_background`, or its process is gone; abandoned-run recovery closes the latter. |
| `403`                                            | The key's user cannot write to the dataset.                                                                          |

The answer comes back at once; rolling back a large document can take minutes. Confirm the run
has closed as cancelled (`cognify_status` `DATASET_PROCESSING_ERRORED`, `error_class`
`CancelledPipelineRunError`):

```bash
COGNEE_DATASET_NAME="git-repository-prose"
COGNEE_API_KEY="$(security find-generic-password -s cognee-team -a COGNEE_API_KEY -w)"
COGNEE_DATASET_ID="$(
  curl -fsS -H "X-Api-Key: $COGNEE_API_KEY" http://127.0.0.1:8000/api/v1/datasets |
    jq -r --arg name "$COGNEE_DATASET_NAME" '.[] | select(.name == $name) | .id'
)"

curl -fsS -G -H "X-Api-Key: $COGNEE_API_KEY" \
  --data-urlencode "dataset=$COGNEE_DATASET_ID" \
  http://127.0.0.1:8000/api/v1/datasets/status/memory |
  jq '.[] | {state, cognify_status, error_class}'
```

Resume later with step 7; completed items are skipped. The same cancel is available as
`await cognee.cancel_cognify(dataset_id)` in the SDK and as
`cognee-cli --api-url http://127.0.0.1:8000 --api-key "$COGNEE_API_KEY" cancel --dataset <name>`.

**Stop everything.** To stop the whole stack instead:

```bash
uv run --with keyring distributed/deploy/team/cognee_team.py down
```

Completed documents are kept; the unfinished item is rolled back by abandoned-run recovery once
the run is older than `COGNEE_STALE_RUN_RECOVERY_MIN_AGE_SECONDS`. Bring the stack back with
step 4 and resume with step 7. Never run `forget` or delete the dataset to stop a run.

**What `processing_mode` does.** `sequential` makes the cognify stage process one data item and,
on the GLiNER extractor, one runtime batch at a time. It reuses the existing controls: it sets
`data_per_batch=1`, passes a GLiNER runtime batch of 1 internally, and sets `chunks_per_batch` to
`COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH` (default 16) unless the call gives one. Every storage write
pays a fixed cost, so 16 chunks per batch pay it once instead of 16 times, while memory stays
bounded by the single item and runtime batch (FR-0026: 36% faster than 1 on a 50-document sample,
about 1 GiB more peak memory). Set it to 1 for one write per chunk. `parallel` (the default) changes nothing. On `remember`, it applies to the cognify
stage only; the add stage keeps its own `data_per_batch`.

| Where              | How                                                                                                           |
| ------------------ | ------------------------------------------------------------------------------------------------------------- |
| Team ingest helper | `scripts/cognee_ingest.py <path> --dataset <name> --processing-mode sequential`                             |
| CLI                | `cognee-cli cognify --processing-mode sequential`, `cognee-cli remember ... --processing-mode sequential` |
| HTTP               | `processing_mode` on `POST /api/v1/cognify` (JSON) and `POST /api/v1/remember` (form)                   |
| SDK                | `cognee.cognify(processing_mode="sequential")`, `cognee.remember(..., processing_mode="sequential")`      |
| Whole stack        | The approved `up` command (`COGNIFY_PROCESSING_MODE=sequential` prefix; see low-memory step 4)            |

An explicit `sequential` combined with `data_per_batch` above 1 is rejected before any work starts
(HTTP 400, this API's answer to invalid input); `1` is allowed. `chunks_per_batch` may be raised
with sequential. `COGNIFY_PROCESSING_MODE` is only a default: a per-call mode or numeric value
overrides it and never causes that error. The `remember` HTTP
default of 36 chunks per batch applies in parallel mode only. The mode is rejected for
`session_id` and `content_type` calls, which never reach cognify.

**Vector-store maintenance.** From the `v1.6.11` sync the stack uses upstream's own LanceDB
compaction: it tracks which tables were written, compacts fragments and prunes old table versions.
The fork's earlier `LANCEDB_OPTIMIZE_EVERY_N_WRITES` and `LANCEDB_OPTIMIZE_CLEANUP_OLDER_THAN_SECONDS`
are gone: the compose file no longer passes them and the API does not read them, so remove them from
any shell that runs `up`. FR-0026 adds per-pass limits and an in-run trigger:
`LANCEDB_COMPACTION_MAX_TASKS_PER_RUN` (4) and `LANCEDB_COMPACTION_MAX_VERSIONS_PER_RUN` (1000) are
shared across the store's tables in one pass (0 = unlimited), and
`PIPELINE_COMPACTION_EVERY_N_ITEMS` (50) / `PIPELINE_COMPACTION_INTERVAL_SECONDS` (300) compact while
a pipeline is in flight instead of only at the end of a completed cognify. The interval and item
cadence are checked after item completion, not by interrupting one still-running item (0 disables
that trigger).
`LANCEDB_COMPACTION_RETENTION_SECONDS` (300) is how old a version's successor must be before it is
deleted. The FR-0029 benchmark (`fr0026-clean-sample`, 50 documents, N=16, 2026-12-03) ran on the
sync image: about 880 s from the extraction start to the last store call (log timestamps), against
1,057 s on the pre-sync image (run I) and a 1,268 s limit; graph rebuilt to 3,818 nodes and 8,558
edges (run I: 3,894 and 8,795; the 2% to 3% gap is LLM extraction variance); peak container memory
4.55 GiB (run I: 5.21); no restart or BROKEN verdict; the `graph_edges` step averaged about 1.0 s in
the first third of the store calls and 0.95 s in the last, so it no longer climbs. The LanceDB
version count rose to 186 and fell back to 142 **on this 50-document run**; FR-0026 run J, a
5,756-document indexing pass on the same image, reached 5,522 versions on `DocumentChunk_text` and
5,389 on `TextDocument_name` because compaction ran only after a completed cognify and indexing had
no trigger. The periodic hook above targets that gap; a long full-corpus run has not confirmed it yet.
This benchmark covers a 50-document run only. The Kuzu buffer pool is the remaining fork setting:

| Setting                   | Default              | Meaning                                                                                                            |
| ------------------------- | -------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `KUZU_BUFFER_POOL_SIZE` | 34359738368 (32 GiB) | Graph buffer pool in bytes; an integer, never empty. Size it from the Ladybug graph file, not a static host value. |

FR-0031 sizing rule: set `KUZU_BUFFER_POOL_SIZE` above the current byte size of the
largest Ladybug graph file (`*.lbug`) and prefer at least 2x for future growth. Do not lower `COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH`
to address `Unable to allocate memory`; that changes extraction batching but
not the Ladybug working-set failure. Run `cognee_team.py check` to report graph
size and pool mismatches. The 4 GiB value above is the measured stopgap for the
2.01 GiB `git-repository-prose` graph; FR-0031 row-per-ref provenance is the
root-cause fix.

The memory figures below were measured on the pre-sync image with the old compaction. On the stack
(FR-0026 run A, 50 documents, 1,259 chunks, 81 minutes) container memory rose from 3.4 to about
7.3 GiB, mostly in the graph and LanceDB worker processes, then stayed bounded. A 2 GiB graph
buffer pool (run B) saved only about 0.7 GiB and did not change speed, so the default stays.
`COGNEE_STEP_TIMING=true` logs where each store call spends its time (upstream now overlaps node
vectors with edge writes, so those step times can add up to more than the wall time). Set
`KUZU_BUFFER_POOL_SIZE` in the shell that runs `cognee_team.py up` (the compose file passes it
through, and `up` does not save it). A
smaller value is untested as a team default.

**Memory and time.** Docker Desktop's VM memory, not the Mac's, is the container's ceiling (about
11.7 GiB on a 16 GB Mac in one measurement); the API worker already holds about 3.8 GiB after
`recall` has loaded its engines. GLiNER extraction ran at roughly 5 seconds per 380-word window
on CPU at every batch size, so a large corpus takes many hours; that figure is an estimate from
one measurement, not a promise.

## Backup and Restore

Stop the stack first, so no database is copied while it is being written. These commands copy both
volumes into one archive, using the team image that is already on the computer:

```bash
uv run --with keyring distributed/deploy/team/cognee_team.py down
docker run --rm --user root --entrypoint tar \
  -v cognee-team_system:/backup/system:ro -v cognee-team_data:/backup/data:ro \
  -v "$HOME/.cognee/team":/out cognee-team:dev -czf /out/databases.tgz -C /backup system data
```

Keep `~/.cognee/team/gitleaks.ignore` and the keyring items of the service `cognee-team` with the
archive. Without `COGNEE_API_KEY_HASH_SALT` and `INTEGRATION_CREDENTIALS_KEY` the restored API
keys and integration credentials do not work.

To restore, run `up --skip-check` once so the volumes exist, then `down`, then replace their
content. **This deletes what the volumes hold now:**

```bash
docker run --rm --user root --entrypoint sh \
  -v cognee-team_system:/backup/system -v cognee-team_data:/backup/data \
  -v "$HOME/.cognee/team":/out:ro cognee-team:dev \
  -c 'find /backup/system /backup/data -mindepth 1 -delete && tar -xzf /out/databases.tgz -C /backup'
```

Start the stack again and run `check`.

## Delete a Stack

`reset` stops a stack and permanently deletes its volumes and its two API keys. It needs `--yes`
and touches only the stack you name:

```bash
uv run --with keyring distributed/deploy/team/cognee_team.py reset --yes
```

It keeps `gitleaks.ignore` (your review decisions), the logs, the passwords and signing secrets in
the keyring, and the shared model cache. The next `up` starts empty, so mint a new API key (step 5).

## Run a Second Stack from a Git Worktree

Every stack has a name. The name decides its containers, volumes, keyring service and state
folder, so two stacks on one computer share only the model cache. The default name is `team`. A
checkout that is a git worktree may not start `team`, because a feature branch would then change
the databases you use every day.

From the worktree, build an image under its own tag and pick free ports:

```bash
docker build --build-arg COGNEE_EXTRAS=docs -t cognee-team:fr0040 .
uv run --with keyring distributed/deploy/team/cognee_team.py up \
  --env-name fr0040 --image cognee-team:fr0040 \
  --http-port 8100 --debug-port 5700 --no-ui --skip-check \
  --source ~/Documents/some-test-folder
```

- Use `--no-ui`: the UI port (3000) is fixed, so one stack at a time can have the UI.
- Mint its API key with the step 5 script after
  `export COGNEE_HTTP_PORT=8100 COGNEE_KEYRING_SERVICE=cognee-fr0040`.
- Pass `--env-name fr0040` to `check`, `down`, `reset` and `scripts/cognee_ingest.py` too. For the
  subcommands of the ingest script it follows the group:
  `cognee_ingest.py source --env-name fr0040 list`.
- An MCP client reaches it with the same two variables in its `env`.
- Two stacks need memory for two API processes. On a 16 GB computer stop the one you do not need.

Delete it before you remove the worktree:

```bash
uv run --with keyring distributed/deploy/team/cognee_team.py reset --env-name fr0040 --yes
docker image rm cognee-team:fr0040
rm -r ~/.cognee/fr0040
```

## Set Up on Another Computer

On a new Mac, follow [cognee-team-new-laptop-setup.md](cognee-team-new-laptop-setup.md). A clone
holds no databases, settings or secrets, so a second laptop starts from the first-run steps for its OS. Nothing is shared between computers. Keep the clone and its worktrees out of a
folder that iCloud, OneDrive or Dropbox syncs (on macOS that is often `~/Documents`): the sync
client creates duplicate files such as `config 2.py` inside the repository.

## Replace a Stack from Before FR-0036

Older versions kept the databases in `~/.cognee/team-local/`. They are not imported. `up` stops
while they exist, so nobody starts an empty stack by accident. To switch:

1. Make sure no ingest or folder sync is running.
2. Update the clone and build the image while the old stack still runs:

   ```bash
   git pull --ff-only origin main
   docker build --build-arg COGNEE_EXTRAS=docs -t cognee-team:dev .
   ```

3. Stop the old containers, which belong to the Compose project `team`, and set the old state
   folder aside. This keeps the data; delete the renamed folder later if you do not need it.

   ```bash
   (cd ~ && docker compose -p team down)
   mv ~/.cognee/team-local ~/.cognee/team-local-pre-fr0036
   ```

4. If you reviewed secret-scan findings, carry them over:

   ```bash
   mkdir -p ~/.cognee/team
   cp -p ~/.cognee/team-local-pre-fr0036/gitleaks.ignore ~/.cognee/team/
   ```

5. Run `up --skip-check` with your own source folders, mint a new API key (step 5), run `check`,
   and ingest again. The keyring service is still `cognee-team`, so your password does not change.
   `distributed/deploy/team/.env` in an older checkout is no longer read and can be removed.

## Model Cache

In keyless mode the first `cognify` downloads the GLiNER model (about 750 MB). Every mode
downloads the embedding model (about 64 MB). Allow several minutes. The models are stored in the
folder `~/.cognee/model-cache/`, which every stack mounts at `/app/.cache`, so re-creating a
container or starting another stack does not download them again. Delete the folder to force a
fresh download.

## Approved Clients Policy

Only connect employer-approved AI clients to this local service.

- Keep MCP transport local (`stdio` or `127.0.0.1`).
- Do not expose ports beyond loopback.
- Do not reuse owner keys in unapproved tools.

## Sensitive Data Recommendation

Use a separate dataset per sensitive document set (for example, one dataset per team or data
classification boundary).

## Optional: Web UI

> **On by default.** `up` starts the UI next to the API (human decision, 2026-11-30: the UI helps
> demos and administrative actions). Setup, ingest and MCP do not need it; `up --no-ui` skips it.
> The sign-in and logout material below was kept from the earlier guide and was not re-run.

The UI is a separate container that shares the API container's network. The team Compose file
publishes its loopback port from the API service, so the port is reserved even when the UI is not
running.

### Build and start

`up` uses the fork's UI image `cognee/cognee-ui:fork`. When that image is missing it builds it
from `cognee-frontend` (first run only, a few minutes); it never pulls the unpinned upstream
`cognee/cognee-ui:latest`, which lacks this fork's UI changes (FR-0006, FR-0008). An explicit
`COGNEE_UI_TAG` other than `fork` must already exist locally, or `up` stops with a message.

```bash
unset \
  PIPELINE_COMPACTION_EVERY_N_ITEMS \
  PIPELINE_COMPACTION_INTERVAL_SECONDS \
  LANCEDB_COMPACTION_MAX_TASKS_PER_RUN \
  LANCEDB_COMPACTION_MAX_VERSIONS_PER_RUN \
  LANCEDB_COMPACTION_RETENTION_SECONDS

COGNEE_API_KEY="$(security find-generic-password -s cognee-team -a COGNEE_API_KEY -w)" \
COGNIFY_PROCESSING_MODE=sequential \
COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH=16 \
KUZU_BUFFER_POOL_SIZE=4294967296 \
uv run --with keyring distributed/deploy/team/cognee_team.py up \
  --image cognee-team:dev \
  --timeout-seconds 600 \
  --source ~/Documents/Documents/atos-documents \
  --source ~/Documents/Documents/docs-and-guides \
  --source ~/Documents/GIT-HOME
```

In PowerShell (documented, unverified):

```powershell
Remove-Item Env:PIPELINE_COMPACTION_EVERY_N_ITEMS, Env:PIPELINE_COMPACTION_INTERVAL_SECONDS, `
  Env:LANCEDB_COMPACTION_MAX_TASKS_PER_RUN, Env:LANCEDB_COMPACTION_MAX_VERSIONS_PER_RUN, `
  Env:LANCEDB_COMPACTION_RETENTION_SECONDS -ErrorAction SilentlyContinue
$env:COGNEE_API_KEY = uv run --with keyring python -c "import keyring; print(keyring.get_password('cognee-team', 'COGNEE_API_KEY') or '')"
$env:COGNIFY_PROCESSING_MODE = "sequential"
$env:COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH = "16"
$env:KUZU_BUFFER_POOL_SIZE = "4294967296"
uv run --with keyring .\distributed\deploy\team\cognee_team.py up `
  --image cognee-team:dev `
  --timeout-seconds 600 `
  --source "$HOME\Documents\team-docs"
```

`--with-ui` is still accepted and does nothing. Rebuild the UI image after every upstream sync
that touches `cognee-frontend` (`docker build -t cognee/cognee-ui:fork cognee-frontend`), as for
the API image: `up` only builds it when no `fork` image exists. With the UI running, open
`http://127.0.0.1:3000` and sign in at `http://127.0.0.1:3000/local-login`; the dataset and its
graph appear there after an ingest.

### Sign-in and logout

Use one browser address for the UI: `http://127.0.0.1:<port>` (default `http://127.0.0.1:3000`).
Do not open it as `http://0.0.0.0:3000` or `http://localhost:3000`. `0.0.0.0` is the container's
bind address, not a browser address, and `localhost` is a different site from `127.0.0.1` for the
API's `SameSite=Lax` cookie, so sign-in reports a failure even when the password is correct.

The session lifetime is the 15 minutes described under "Sessions and Signing Secrets"; after 900
seconds the dashboard asks for the password again.

With the fork UI image (`COGNEE_UI_TAG=fork`), Logout ends the session immediately: the UI route
forwards the API's cookie deletion to the browser and redirects to a relative `/local-login`, so
the browser stays on the address it used. With upstream `cognee/cognee-ui:latest`, Logout still
clears the wrong cookie and can land on `http://0.0.0.0:3000/local-login`; retype
`http://127.0.0.1:3000` after Logout and the pinned lifetime ends the session.

The UI has no built-in password. Its server routes sign in as the default user only when
`DEFAULT_USER_PASSWORD` is set, and the sign-in form starts with an empty password. The team file
leaves the variable unset in the UI container, so the UI always uses your own login.

### UI troubleshooting

- UI shows "Cannot connect to local Cognee backend at http://cognee:8000": the page handed your
  browser a Docker-only name. The UI container must share the API container's network and use
  `http://127.0.0.1:<port>`, which is how the team file sets it. Re-run `cognee_team.py up` with
  the UI flag so both containers are re-created. The UI is published on `127.0.0.1:3000` by the
  API service, not by the UI container.
- Logout lands on `http://0.0.0.0:3000/local-login`, or the dashboard opens without a password
  after Logout: the upstream UI image is in use. Build the fork UI and start with
  `COGNEE_UI_TAG=fork` (see "Build and start"). If sign-in fails after opening the UI at
  `0.0.0.0` or `localhost`, reopen it at `http://127.0.0.1:3000`.
- The UI stops loading after `up` re-created the API container: the UI container still holds the
  old container's network. Run `docker restart cognee-team-frontend`.

## Troubleshooting

- `up` stops with "No team image is set": no `--image`, no `COGNEE_IMAGE` variable and no saved
  value. Build the image (`docker build --build-arg COGNEE_EXTRAS=docs -t cognee-team:dev .`) and pass
  `--image cognee-team:dev`. Nothing was pulled or saved.
- Raw `docker compose` stops with "Start the stack with cognee_team.py": the stack's name, image
  and secrets come from `cognee_team.py`. Use it for `up`, `down`, `reset` and `check`, and plain
  `docker logs`, `docker restart` or `docker exec` for a running container.
- `up` stops with "Found databases from an older deployment": see
  [Replace a Stack from Before FR-0036](#replace-a-stack-from-before-fr-0036).
- `up` stops with "This checkout is a git worktree": see
  [Run a Second Stack from a Git Worktree](#run-a-second-stack-from-a-git-worktree).
- Cognify fails with `Checkpoint failed`, `Cannot read from file: ... .lbug.shadow` or
  `numBytesRead: 0`: the databases are on a host folder. Run `check`; it names the folder. Move the
  stack to volumes, delete the dataset and ingest it again.
- `up` fails with `error from registry: denied` or `pull access denied`: the image you named is
  not built locally and is not in a registry you can reach. Check `docker image ls cognee-team`.
- `up` fails starting the frontend with `joining network namespace of container: No such
  container`: the frontend container was created against the previous API
  container, which Compose then replaced. The API is usually healthy; remove
  the stale frontend (`docker rm -f cognee-team-frontend`) and run `up` again
  so it is recreated against the current API container. No rebuild or data
  loss is involved.
- The UI looks unchanged after a frontend rebuild: the image was not actually
  rebuilt (`up` only builds `cognee/cognee-ui:fork` when none exists), or the
  browser cached the app. Rebuild explicitly
  (`docker build -t cognee/cognee-ui:fork cognee-frontend`), recreate the
  frontend (scenario D above), and hard-refresh the browser.
- Local-folder wizard "Create source & preview" appears to do nothing: the
  create was refused (usually the FR-0033 `.cogneeignore` gate: missing at the
  selected folder root, or the mount is read-only in the container). The
  wizard now shows the refusal inline at step 3 — place the file at the named
  host path (Download .cogneeignore zip → unzip there), Recheck, and retry.
  Note the wizard root is the exact folder you browsed into, subfolder
  included.
- Cognify logs `Could not find DebertaV2Model` and entity extraction fails
  while chunk search still works: the baked GLiNER runtime is incompatible
  (torch ≥2.16 removed `torch.jit.script`). Rebuild the API image
  (`docker build --build-arg COGNEE_EXTRAS=docs -t cognee-team:dev .` — the
  build now smoke-tests this import) and re-run Build/cognify on the dataset;
  already-indexed chunks are reused, no re-upload needed. `cognee_team.py
  check` probes the same import.
- `check` fails with missing API key: run the first-run bootstrap for your OS (step 5), which
  stores `COGNEE_WRITE_API_KEY` and `COGNEE_API_KEY`.
- `check` fails with `Settings endpoint returned HTTP 401`: the stored key is not in this
  stack's database (no key minted yet, or a key from earlier volumes). Run step 5 again.
- Login in the bootstrap returns `LOGIN_BAD_CREDENTIALS` (HTTP 400): the keyring password does
  not match the default user's stored password. The service only sets that password once, so
  existing volumes keep the old one. Use the earlier password, or `reset` the stack.
- `gitleaks unavailable`: install gitleaks and rerun ingest.
- `invalid suppression file`, or `source-controlled suppression present`: follow the review
  workflow above. Do not move the report or review file back into the repository.
- `gitleaks findings detected`: read
  `~/.cognee/<env-name>/gitleaks-report.json`. It is redacted, mode `0600`, and is overwritten
  by the next scan.
- Service not healthy: inspect container logs with:

```bash
docker logs --tail=200 cognee-team
```

- A desktop app reports `cognee-mcp is not installed or not on PATH`: set `env.PATH` in the
  client entry as described under "Desktop apps on macOS".
- A client returns data the service does not hold, or `recall` shows `direct mode` in its log:
  it is running its own `cognee-mcp` against a local database. Switch it to `cognee-mcp-launch`.
- `cognee-cli recall` fails with `RecallPreconditionError` (422): it ran against the empty
  embedded database. Add `--api-url`.
- `up` stops with `RemoteDisconnected` while waiting for health (older copies of
  `cognee_team.py`): Docker dropped the connection before the API listened. The container is
  usually fine. Confirm with `docker ps --filter name=cognee-team`, then run `check` by hand.
- Ingest refuses with `Target must be an existing directory`: the path does not exist inside that
  slot. Check which host directory the slot maps to (`COGNEE_SOURCE_<n>` in
  `~/.cognee/team/compose.env`) and remount
  if needed.
- Ingest times out: the server keeps working. Check `cognify_status` or the server log, or rerun
  with `--background` or a larger `--timeout`.
- Cognify stays `DATASET_PROCESSING_STARTED` with no progress, or `/datasets/status/progress`
  shows `"stalled": true`: see "Low-memory hosts: recover a stuck cognify and run it sequentially".
  Do not rerun `/remember`; the rows are already stored.
- `/health` reports `"readiness": "recovering"` right after a restart: startup recovery is
  rolling back an abandoned run in the background. The API already serves requests; wait for
  `GET /health/ready` to answer 200 (a few minutes on a large graph) before working on the
  affected dataset. `"readiness": "failed"` carries the cause in `readiness_error`.
- A cognify run must stop now: cancel it (step 9 of "Low-memory hosts: repeatable rebuild,
  restart and resume") instead of restarting the stack.
- Ingest reports the server closed the connection: the container restarted or ran out of memory.
  Check `docker logs cognee-team` and `docker inspect cognee-team` (`OOMKilled`), then rerun with
  `--background`. Files stored before the drop stay in the dataset.
- A dataset delete reports that a Ladybug/Lbug graph file is invalid or unreadable:
  use the normal UI delete action, `DELETE /api/v1/datasets/{dataset_id}`, or
  `cognee-cli --api-url ... datasets delete <id>`. The deletion fallback recognizes specific
  invalid-file and `DiskArray` corruption signatures from Ladybug/Kuzu graph opens and
  provenance reads, only for a full dataset delete with isolated per-dataset stores. A checkpoint
  shadow-file short read or WAL panic alone does not establish corruption and does not trigger
  the fallback. Permission, lock and unrelated I/O failures propagate, and the dataset stays.
- Do not remove a corrupt dataset by editing relational tables or deleting partial `.lbug`,
  `.lock`, `.wal`, `.lance.db` or routing files by hand. Those actions can leave inconsistent
  ownership, history and routing state. Manual filesystem surgery is a last resort only after
  the normal deletion path has been retried and is documented for recovery.
- Windows: a `cognee-mcp` process remains after the client closes. See step 7 of the Windows
  section for the check and the cleanup command.
