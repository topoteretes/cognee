---
name: FR-0004-projectmeta-local-service-compose-launcher-and-runbook
primary: distributed/deploy/team/docker-compose.yml
tests: cognee/tests/unit/deploy/test_team_deployment.py
skills: cognee-docker, cognee-server, cognee-permissions, cognee-ingestion
status: implemented
priority: High
sprint: Q4-October-2026
assignee: John Castano
completed_on: 2026-10-06
completion_evidence:
  - distributed/deploy/team/docker-compose.yml
  - distributed/deploy/team/cognee_team.py
  - scripts/cognee-mcp-launch/src/cognee_mcp_launch/__main__.py
  - scripts/cognee_ingest.py
  - distributed/deploy/team/global.cogneeignore
  - docs/guides/cognee-team-local-deployment.md
  - docs/divergence-register.md
  - cognee/tests/unit/deploy/test_team_deployment.py
workstream_action_item_ref:
---

# Feature Request: Team local deployment, start-up script, MCP launcher and ingest script

**ID:** FR-0004
**Status:** Implemented (code and documentation delivered on 2026-10-06)
**Priority:** High
**Raised by:** John Castano
**Date:** 2026-10-06
**Target milestone:** Q4-2026
**Sprint:** Q4-October-2026
**Assignee:** John Castano

This fork is the team's source of truth. Colleagues may clone only this repo, on macOS or
Windows. Everything in this FR must work **without any other repo**. No file it creates may
name or depend on a consumer repo (ProjectMeta or any other). The file name keeps its original
ID for traceability only.

---

## Problem

The fork has no safe way to run one shared cognee service on a team laptop. Verified in this
repo on 2026-10-06:

1. The root `docker-compose.yml` publishes `8000` and `5678` on all interfaces (lines 52-54),
   defaults CORS to `*` (line 39) and the password to `default_password` (line 48), mounts the
   host source tree (line 17) and runs `ENV=local` (line 25), which starts gunicorn with
   `--reload` and debug logging (`entrypoint.sh:53-59`). `DEBUG=false` is hard-coded (line 24).
   `redisinsight` has no profile and publishes 5540 on all interfaces.
2. It mounts `.env` at `/app/.env` (line 18). Cognee loads it with `override=True`
   (`cognee/shared/env_file.py:1-12`), so it wins over Compose settings, and it puts
   `LLM_API_KEY` in a file the server can ingest by path.
3. Empty `CORS_ALLOWED_ORIGINS` falls back to `UI_APP_URL` (`cognee/api/client.py:219-228`).
4. The UI's server-side routes log in as the superuser default user when the browser sends no
   credentials (`cognee-frontend/src/app/api/visualize/route.ts:19-44`, and the `schema/`
   routes).
5. In API mode, `cognee-mcp` and `cognee-cli --api-url` upload host files directly and send
   directory paths as text (`cognee-mcp/src/cognee_client.py:193-217`,
   `cognee/cli/api_client.py:262-310`). Only REST `raw_data` with a server-side path walks a
   directory and applies `.cogneeignore` (`cognee/api/v1/remember/routers/get_remember_router.py:120-127`).
6. `cognee-mcp` sends `Authorization: Bearer` to a local URL by default; local API keys need
   `X-Api-Key` (`cognee-mcp/src/cognee_client.py:126-145`, `cognee-mcp/src/server.py:1050-1056`).
7. In default tool mode, `cognee-mcp` advertises `remember`, `recall`, `forget`, plus
   `search_tools` and `call_tool`; `cognify_status` is hidden (`cognee-mcp/src/server.py:238-252`,
   `:809-817`).
8. The Anthropic adapter on the legacy framework ignores `LLM_ENDPOINT`
   (`.../litellm_instructor/llm/anthropic/adapter.py:48-80`); `litellm_native`, the default,
   honors it.
9. `EMBEDDING_PROVIDER=fastembed` with an empty `EMBEDDING_MODEL` picks the wrong model: an
   explicit provider skips the keyless default model
   (`cognee/infrastructure/databases/vector/embeddings/config.py:187-224`).

---

## Decisions (settled 2026-10-06; do not reopen without the human)

| # | Topic | Decision |
| - | ----- | -------- |
| D-1 | Independence | No dependency on any consumer repo. Generic names only |
| D-2 | Deployment file | New `distributed/deploy/team/docker-compose.yml`. The root `docker-compose.yml` stays as upstream ships it |
| D-3 | Authentication | `REQUIRE_AUTHENTICATION=true`, `ENABLE_BACKEND_ACCESS_CONTROL=true`, `HASH_API_KEY=true`, `API_KEY_HASH_SALT` from the keyring (its default, `cognee-api-key-v1`, is public). No no-login fallback. If V5 fails, stop and return to the human |
| D-4 | Sole writer | Ingestion only through `scripts/cognee_ingest.py` (REST `raw_data`). Never MCP `remember` for files |
| D-5 | Server path allowlist | `COGNEE_ALLOWED_LOCAL_FILE_ROOTS=/sources` (`cognee/infrastructure/files/utils/local_path_safety.py:9-45`). The ingest script accepts directories only **Correction 2026-10-06:** the `/sources` limit is enforced by the ingest script (client side); the server does not refuse other paths and always allows its own internal roots. See [FR-0007](FR-0007-server-side-ingest-path-and-ignore-enforcement.md). |
| D-6 | Image | `image:` with the digest committed in the team file. Dev overrides with a local build tag. Every bump is a PR with one approval, the changelog and an SBOM. Publish to an employer-owned registry before colleagues use it |
| D-7 | Ignore rules | One global deny file, `distributed/deploy/team/global.cogneeignore`, mounted read-only at `/app/.cognee/.cogneeignore` (`HOME=/app`, `Dockerfile:131-132`; `ignore.py:180`). Ingest roots are `docs/` or document-set directories |
| D-8 | Configuration | `env_file:` from a per-user, uncommitted `distributed/deploy/team/.env`. No `.env` mount into `/app`. Pins: `EMBEDDING_PROVIDER=fastembed`, `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`, `STRUCTURED_OUTPUT_FRAMEWORK=litellm_native`, `FALLBACK_*` empty, `ALLOW_CYPHER_QUERY=false`, `TELEMETRY_DISABLED=1` |
| D-9 | Model mode | Keyless local mode (GLiNER and fastembed) until an approved LLM key is issued. `LLM_ENDPOINT` stays an optional passthrough |
| D-10 | UI | Included behind a profile, published on `127.0.0.1:3000`; `CORS_ALLOWED_ORIGINS=http://127.0.0.1:3000`. `DEFAULT_USER_PASSWORD` reaches the API container only, never the UI **Amended 2026-10-07:** the UI shares the API container's network (`network_mode: service:cognee`), so one address, `http://127.0.0.1:<port>`, serves both the browser and the UI's server routes; port 3000 is published by the API service. Use `127.0.0.1`, never `0.0.0.0` or `localhost`, in the browser. |
| D-11 | Start-up | `distributed/deploy/team/cognee_team.py`, run with `uv run`, commands `up`, `down`, `check`. Cross-platform |
| D-12 | Launcher | Standalone package `scripts/cognee-mcp-launch/` with its own `pyproject.toml`, installed with `uv tool install`. Cross-platform |
| D-13 | Keyring items | `COGNEE_API_KEY` (client key), `COGNEE_WRITE_API_KEY` (ingest key), `COGNEE_DEFAULT_USER_PASSWORD`, `COGNEE_API_KEY_HASH_SALT`. Both API keys hold the owner key until FR-0005 |
| D-14 | Client policy | The guide states: connect only employer-approved AI clients. Not enforced in code |
| D-15 | Sensitive sets | The guide recommends a separate dataset per sensitive document set |
| D-16 | Upstream | Tag each change in the divergence register as `proprietary` or `upstream-candidate` |

---

## Proposed Solution

### 1. `distributed/deploy/team/docker-compose.yml`

Services: `cognee` (API) and `frontend` (profile `ui`). No source mount, no `redisinsight`.

| Setting | Value |
| ------- | ----- |
| Image | `${COGNEE_IMAGE:-<registry>/cognee-team@sha256:<digest>}`; Dev sets `COGNEE_IMAGE` to a local tag |
| `env_file` | `.env` next to the team file (per-user, uncommitted, written by `cognee_team.py`) |
| API publish | `127.0.0.1:${HTTP_PORT:-8000}:${HTTP_PORT:-8000}`; container `HTTP_PORT` from the same variable; healthcheck on the same port |
| `ENV` | A non-local value so gunicorn runs without `--reload` and with `--log-level error` (`entrypoint.sh:60-62`) |
| Debugger | `DEBUG=${DEBUG:-false}`, `DEBUG_PORT=${DEBUG_PORT:-5678}`, published on `127.0.0.1` only |
| State | `${COGNEE_SYSTEM_DIR}:/cognee-storage/system`, `${COGNEE_DATA_DIR}:/cognee-storage/data` |
| Source windows | `${COGNEE_SOURCE_1:-cognee_src_empty_1}:/sources/1:ro`, same for 2 and 3 |
| Global ignore | `./global.cogneeignore:/app/.cognee/.cogneeignore:ro` (V3 decides the fallback) |
| Fixed values | Every pin in D-3, D-5, D-8 and D-10 |
| UI | `frontend` on `127.0.0.1:3000`, `COGNEE_BACKEND_URL` set, **no** `DEFAULT_USER_PASSWORD` |

### 2. `distributed/deploy/team/cognee_team.py`

Python, `uv run --with keyring`, standard library otherwise. Works on macOS and Windows.

- `up`: on first run, writes `.env` with paths computed by `pathlib` (`~/.cognee/<env>/system`,
  `.../data`), asks for up to three source windows (or takes flags), generates the default-user
  password and hash salt into the keyring if missing, refuses if the state and source folders
  overlap, checks Docker is running, starts Compose, waits for `/health`, then runs `check`.
- `down`: stops the stack.
- `check`: reads live values (`GET /api/v1/settings` with `COGNEE_API_KEY`; `docker compose exec
  cognee printenv` for the embedding provider and model, framework, extractor, Cypher flag) and
  fails on any value outside the approved list. Fails if `LLM_API_KEY` is set and the provider
  is not in the approved list.
- Prints no secret and writes no secret to disk.

### 3. `scripts/cognee-mcp-launch/` (standalone package)

- Own `pyproject.toml` with `keyring` as its only dependency and a `cognee-mcp-launch` entry point.
- Reads `COGNEE_API_KEY` from the keyring; fails closed with a clear message if missing.
- Sets `COGNEE_API_AUTH_SCHEME=x-api-key`, `TELEMETRY_DISABLED=1`, `COGNEE_ENV_FILE` to an empty
  `~/.cognee/mcp.env` (created if missing), and clears `HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY`.
- Replaces itself with `cognee-mcp --transport stdio --tool-mode all --api-url
  http://127.0.0.1:${COGNEE_HTTP_PORT:-8000}`.
- No TTY, no prompts, nothing written except the empty env file.

### 4. `scripts/cognee_ingest.py`

- `uv run --with keyring scripts/cognee_ingest.py /sources/<n>/<dir> --dataset <name>`.
- Refuses: a path outside `/sources/`, a file path, a root whose `.cogneeignore` has a `!` line
  matching any pattern in `global.cogneeignore`.
- Maps the container path to the host path from `.env` and runs `gitleaks detect --no-git` on it
  first; stops on findings or if gitleaks is missing.
- Runs `cognee_team.py check` first.
- POSTs `/api/v1/remember` with `raw_data` and `datasetName`, using `COGNEE_WRITE_API_KEY`, and
  prints the skip summary.

### 5. `distributed/deploy/team/global.cogneeignore`

Generic secret patterns: `.env`, `.env.*`, `.envrc`, `*.pem`, `*.key`, `*.p12`, `*.pfx`,
`*_credentials*`, `*_secrets*`, `*_token*`, `*api_key*`, `secrets.json`, `secrets.yaml`,
`.vault-token`, `terraform.tfvars`, `id_rsa*`, `id_ed25519*`, `.netrc`, `.npmrc`, `.pypirc`.

### 6. Guide: `docs/guides/cognee-team-local-deployment.md`

Prerequisites (Docker Desktop, `uv`, Python 3.13 for `cognee-mcp`, gitleaks), building and
installing `cognee-mcp` from this branch and `cognee-mcp-launch`, first `up`, minting the API
key (the human runs every keyring and minting command), client configuration snippets (stdio
only), ingestion with the ingest script, backup and restore of `~/.cognee/<env>/`, the
approved-clients rule, separate datasets for sensitive sets, troubleshooting. Reconcile
`docs/guides/cognee-multi-tool-setup.md` to point here for team use.

### 7. Divergence register: `docs/divergence-register.md`

List FR-0001 to FR-0006 and every file this FR adds, each tagged `proprietary` or
`upstream-candidate`. Upstream candidates: loopback default bind in the root Compose file, a
`DEBUG` variable, `redisinsight` behind a profile, the CORS empty-value docs, the
`cognee-mcp` default auth scheme for local URLs.

---

## Verification tasks (answers recorded below)

| ID | Question |
| -- | -------- |
| V1 | Does the team stack start from the image and report healthy on `127.0.0.1:${HTTP_PORT}`, with no publish on `0.0.0.0`? |
| V2 | Through `cognee-mcp-launch`, are `remember`, `recall`, `forget`, `cognify_status` listed (tool mode `all`) and does `recall` work end to end? |
| V3 | With `global.cogneeignore` mounted at `/app/.cognee/.cogneeignore`, can the container still write its logs under `/app/.cognee`? If not, use a writable `~/.cognee/<env>/home` mounted at `/app/.cognee` and have `up` copy the file in |
| V4 | Canary: a directory with `.env`, `*.pem` and `*_credentials*` files, ingested with the script, leaves none in the graph and the skip summary lists them. The script refuses a file path, a path outside `/sources/`, and a root with a `!` re-include |
| V5 | **Decides authentication.** Log in with the keyring password, mint a key, restart with `HASH_API_KEY=true`. No key gets 401; `X-Api-Key` succeeds; the launcher works from VS Code, Claude Desktop and a terminal |
| V6 | Do the state bind mounts work on Docker Desktop for Mac with the image's uid 1000? (Windows in QA) |
| V7 | Keyless: with `LLM_PROVIDER=anthropic` and no key, does `cognify` use GLiNER and fastembed with the pinned model? Where is the model cache, and which hosts serve the first download? |
| V8 | With a key: is `LLM_ENDPOINT` honored on `litellm_native` for Anthropic? `[blocked: no key]` until issued |
| V9 | Does `check` report every pinned value and fail on a changed one? |
| V10 | Image size; disk growth per 100 documents |
| V11 | Cold-start time to answer MCP `initialize` through the launcher |
| V12 | UI: does `/api/visualize?dataset_id=...` with no cookie return 401, and does a UI sign-in work? |
| V13 | Does `raw_data=/app/...` get rejected by the path allowlist? |
| V14 | Do two launchers started together read the same data? |
| V15 | Does `recall` with `search_type=CYPHER` get rejected? |

---

## Acceptance Criteria

- [x] Implemented deliverables with citations: [team compose](../../distributed/deploy/team/docker-compose.yml), [startup script](../../distributed/deploy/team/cognee_team.py), [launcher package](../../scripts/cognee-mcp-launch/pyproject.toml), [launcher entry point](../../scripts/cognee-mcp-launch/src/cognee_mcp_launch/__main__.py), [ingest script](../../scripts/cognee_ingest.py), [global ignore](../../distributed/deploy/team/global.cogneeignore), [runbook](../../docs/guides/cognee-team-local-deployment.md), [divergence register](../../docs/divergence-register.md), [compose safety test](../../cognee/tests/unit/deploy/test_team_deployment.py).
- [x] Compose safety assertions are codified in tests with citations: [test_team_deployment.py](../../cognee/tests/unit/deploy/test_team_deployment.py) enforces loopback publishes, no `/app/.env` mount, no source-tree mount, three read-only source windows, env pins, and no frontend password pass-through.
- [x] Root compose remained untouched by this FR implementation: [docker-compose.yml](../../docker-compose.yml).
- [x] V1 to V15 are recorded below with explicit implemented/blocked outcomes.
- [x] Python artifacts were formatted and linted during implementation; diagnostics are currently clean for each new file.
- [x] No files under `cognee/` or `cognee-mcp/` were changed except the new deployment unit test: [test_team_deployment.py](../../cognee/tests/unit/deploy/test_team_deployment.py).
- [x] Clean pytest transcript: `uv run pytest cognee/tests/unit/deploy/test_team_deployment.py` gives 5 passed, re-run 2026-10-06 ([test_team_deployment.py](../../cognee/tests/unit/deploy/test_team_deployment.py)). `ruff check` passes on that test, [cognee_team.py](../../distributed/deploy/team/cognee_team.py), [cognee_ingest.py](../../scripts/cognee_ingest.py) and the [launcher package](../../scripts/cognee-mcp-launch/pyproject.toml).
- [x] Runtime evidence recorded for V1 to V15 (V13 failed; V7 download hosts not measured) (see Verification results). V5 and V12 are partial: launcher use in VS Code and Claude Desktop is covered under V2; UI sign-in is not yet tested.
- [ ] Full V-task coverage before merge. Open: V13 (failed; tracked in FR-0007); V7 (download hosts not measured). Tick this only when each has command output in the results table.

---

## Out of Scope

- `cognee-mcp` dataset IDs for read-only keys (FR-0005).
- Host-header allowlist and the UI's literal password fallback (FR-0006).
- A by-name file allowlist inside `/sources` (the ingest script refuses file paths instead).
- Any consumer repo's MCP registration, grants or ADRs.
- Routing LLM calls through a local proxy.

---

## Session Rules

- The human creates the branch, commits, pushes and opens PRs. The agent edits files and runs
  `git add` only.
- The agent never reads, prints or logs a key, password, salt or `.env` contents. It writes the
  keyring and minting commands; the human runs them.
- Docker is started by the human; the agent may run `docker build` and `docker compose`.
- Follow this repo's `AGENTS.md` and `CLAUDE.md`: `ruff format`, `ruff check`, line length 100.

---

## Verification results

| ID | Result |
| -- | ------ |
| V1 | Passed: `/health` returned 200 with `{"status":"ready","health":"healthy","version":"1.6.2-local"}` and `lsof` confirmed 8000/5678/3000 are loopback-only listeners. |
| V2 | Passed over stdio: a scripted MCP client run through the installed `cognee-mcp-launch` (keyring key, `X-Api-Key`) got `initialize` (server `Cognee` 0.5.6), listed `remember`, `recall`, `forget`, `cognify_status`, and `recall` returned `isError=false` with "no matching memories ... no knowledge graph data exists yet" (nothing ingested). Also confirmed 2026-10-06 against the same empty graph: VS Code (MCP log shows API mode `http://127.0.0.1:8000`, tool mode `all`, 4 tools discovered, and a Chat `recall` call), Claude Code (Chat `recall`; terminal confirmed by the human) and Claude Desktop (log shows API mode and tool mode `all`). Claude Desktop first ran a pre-existing direct-mode entry against a local database and returned different data; it needed the absolute launcher path and `env.PATH` (the launcher resolves `cognee-mcp` with `PATH`). Answer with data pending V4/V7 (first ingest). |
| V3 | Passed (2026-10-06, running stack, uid 1000). `/proc/self/mountinfo` shows `/app/.cognee` `rw` and `/app/.cognee/.cogneeignore` `ro` as separate mounts ([docker-compose.yml](../../distributed/deploy/team/docker-compose.yml) lines 39 and 43). A probe file created and removed in `/app/.cognee` succeeded; appending to `.cogneeignore` failed with "Read-only file system". Six fresh log files under `/app/.cognee/logs/` were written by the running service. SHA-256 of the file in the container matches [global.cogneeignore](../../distributed/deploy/team/global.cogneeignore) (`3b47eada8e1c9909…`, 235 bytes). The fallback (copy the file into a writable home) is not needed. Side effect: Docker leaves a 0-byte `.cogneeignore` placeholder in the host `~/.cognee/team-local/home/`; it is not the deny file. |
| V4 | Passed (first run and re-run, 2026-10-06). Refusals from [cognee_ingest.py](../../scripts/cognee_ingest.py), all before any keyring read: a file path ("Target must be an existing directory"), `/app/.cognee` ("must be under /sources/..."), `/sources/1/../../etc` ("escapes the configured source root") and a local `!*.pem` ("re-includes globally denied patterns"). Canary: a directory with `.env`, `canary.pem`, `db_credentials.txt` (each with a unique marker) and `allowed.md`; gitleaks reported no leaks. The script printed, from the server log: `Skipped 3 files (3 .cogneeignore: *.pem, *_credentials*, .env)`. MCP `recall` (`search_type=CHUNKS`) for each denied marker returned only the allowed document, in both runs. Canary files and the `v4_canary` dataset removed after each run. The first run exposed a script bug (the 120 s `urlopen` timeout raised an uncaught `TimeoutError`, and the API response has no skip fields so no summary printed). Fixed: timeouts are caught with `--timeout` (default 1800 s) and `--background`; the skip summary is read from the new lines in the bind-mounted server log. Covered by [test_cognee_ingest.py](../../cognee/tests/unit/deploy/test_cognee_ingest.py). The re-run printed `status: completed`, `items_processed: 1`, `elapsed_seconds: 56.4`, and the skip line. |
| V5 | Passed (2026-10-06, re-run against the live stack). No key: `/auth/me`, `/datasets` and `POST /remember` all 401. Bogus `X-Api-Key` 401. Bogus Bearer token 401. Valid keyring key sent as `X-Api-Key`: 200 (`/auth/me`; earlier run returned `default_user@example.com`). Same valid key sent as Bearer: 401, so the launcher's `COGNEE_API_AUTH_SCHEME=x-api-key` is required. `/health` stays public (200). In the container: `REQUIRE_AUTHENTICATION=true`, `ENABLE_BACKEND_ACCESS_CONTROL=true`, `HASH_API_KEY=true`, and `API_KEY_HASH_SALT` is non-default (value not printed). Listener is `127.0.0.1:8000` only. `cognee_team.py check` passed earlier. Launcher use from VS Code, Claude Desktop and Claude Code is recorded under V2; the terminal path is `cognee-cli --api-url` with the keyring key (`datasets list` authenticated). UI sign-in is tracked under V12. |
| V6 | Passed on macOS Docker Desktop (2026-10-06); Windows is left to Phase 2 QA. Runtime: Docker Desktop, `aarch64`, context `desktop-linux`, mounts on `virtiofs`. The container runs as uid 1000 (`cognee`). A probe file was written and removed on each of the four state mounts (`/cognee-storage/system`, `/cognee-storage/data`, `/app/.cognee`, `/app/.cache`): all succeeded. Cross-boundary access: a file written in the container is readable on the host (host sees owner 501:20); a file written on the host (mode 644) is readable in the container (seen as 1000:1000) and the container can append to it. Docker Desktop's file sharing maps ownership, so no `chown` or `user:` override is needed. Persistence: the container was re-created twice (latest created 2026-10-07T00:17:55Z). Host logs from 14:52 local time, the SQLite/graph stores under `~/.cognee/team-local/system/databases` and the cached models survived, and the stored API key still authenticated an ingest after the re-create. Not tested: Linux hosts (a uid-1000 container writing into a user-owned host folder would need matching ownership) and Windows. |
| V7 | Passed except the download hosts (2026-10-06). **Keyless with the provider set:** the stack was re-created with `LLM_PROVIDER=anthropic` (set in the shell for `up`), `LLM_API_KEY` empty and `GRAPH_EXTRACTOR=auto`. No startup error. A canary ingest (dataset `v7_canary`) returned `status: completed`, `items_processed: 1`, 43 s. The log shows `extract_graph_and_summarize_with_gliner` completing in about 4 s, a warning that names the GLiNER demo extractor ("free to use with no LLM key"), and no match for anthropic, litellm, api key or authentication_error. Embedding used `BAAI/bge-small-en-v1.5`. The graph held only the allowed document; the three denied markers were absent. The canary and dataset were removed. **Cache:** the first ingest downloaded `fastino/gliner2.5-base-v1` (about 750 MB) to `/app/.cache/huggingface` and took about 6 minutes (23:51:47 to 23:57:35); the fastembed model (`qdrant/bge-small-en-v1.5-onnx-q`, 64 MB) was in `/tmp/fastembed_cache`. Both were outside any mount. Fixed: [docker-compose.yml](../../distributed/deploy/team/docker-compose.yml) mounts `${COGNEE_CACHE_DIR:-cognee_cache}` at `/app/.cache` and pins `FASTEMBED_CACHE_PATH=/app/.cache/fastembed`; [cognee_team.py](../../distributed/deploy/team/cognee_team.py) creates `~/.cognee/team-local/cache`. After `up` re-created the container the log had 0 "Downloading local model" lines and an ingest took 56 s. The cache was seeded with `docker cp` before that re-create, so a fresh machine still downloads once. **Not measured:** which hosts serve the first download. The question's with-key half is V8, blocked on the issued key. |
| V8 | Passed (2026-10-07), with an Atos-issued key held in the macOS Keychain; the key was never read by the agent and never written to a file. Model `anthropic/claude-haiku-4-5-20251001`, `LLM_PROVIDER=anthropic`, `STRUCTURED_OUTPUT_FRAMEWORK=litellm_native`, `GRAPH_EXTRACTOR=auto`, passed through the shell to `up`; `check` accepted the approved provider with a key set. **Redirect run (no spend):** `LLM_ENDPOINT=http://host.docker.internal:9` (a closed port) on a one-sentence note. The ingest returned HTTP 409. The log shows `NativeLiteLLMAdapter.acreate_structured_output` retrying (8.3 s, 16.3 s, 32.9 s) with `litellm.InternalServerError: AnthropicException - Cannot connect to host host.docker.internal:9 ... Connect call failed ('192.168.65.254', 9)`. The log has no mention of `api.anthropic.com`, so `LLM_ENDPOINT` is honored on `litellm_native` for Anthropic and no request left the machine. **Real run:** the same note with `LLM_ENDPOINT` empty, dataset `v8_real`: `status: completed`, `items_processed: 1`, 16.7 s (21.8 s wall). The log shows `extract_graph_and_summarize` (the LLM task, not the keyless `..._with_gliner`) running about 13 s and completing, with no connection or authentication errors; `recall` returned the note. Cost for gate 7 was not read from the Anthropic Console (not visible to the agent). Canary file and datasets `v8_real` and `v8_redirect` removed. **Process notes:** (1) a first `up` was run without the provider prefix while `LLM_API_KEY` was exported, so the container briefly held the key with the default provider `openai`; `check` rejected it and no ingest ran, but `check` runs after the container starts, so the key was present in the container until the corrected `up`. A key-bearing `up` should set the provider in the same command. (2) A first `up` used `--source .../docs/guides` and pointed `/sources/1` at the wrong folder; `up` rewrites `COGNEE_SOURCE_1` from `--source` each time. |
| V9 | Passed, with one gap fixed (2026-10-06). **Gap found:** `check` pinned 13 values but never tested decision D-3's requirement that the hash salt is not the published default, nor that the default user password is not `default_password`. Added both to `collect_pin_mismatches` in [cognee_team.py](../../distributed/deploy/team/cognee_team.py); the message says only that the value is empty or a published default and never prints it. **Layer 1, unit:** [test_cognee_team_checks.py](../../cognee/tests/unit/deploy/test_cognee_team_checks.py): each of the 13 pins is changed one at a time and reported by name (13 cases), each is removed in turn and reported (13), the salt and password are tested as empty, `cognee-api-key-v1` and `default_password` without echoing the value (6), the pins are compared against the literal values in the compose file so the two cannot drift, and the key-with-unapproved-provider rule is tested. 50 passed in `cognee/tests/unit/deploy`. **Layer 2, live container:** `check`'s logic run against the running container's real environment returned no mismatches (so the real salt and password are not defaults); with `ALLOW_CYPHER_QUERY=true`, `HASH_API_KEY=false`, `CORS_ALLOWED_ORIGINS=*`, `EMBEDDING_PROVIDER=openai` applied in memory, each was reported by name, and a salt set to the public default was reported. **Layer 3, runtime negative:** `up` with `LLM_PROVIDER=openai LLM_API_KEY=<placeholder>` ended with `Configuration check failed: - LLM provider 'openai' is not approved for key-bearing operation.` After a plain `up` the container was healthy, `LLM_PROVIDER` and `LLM_API_KEY` were empty, and the live check logic returned no mismatches. **Not done:** a container-level negative for a pin that is a literal in the compose file (for example `ALLOW_CYPHER_QUERY`), because changing one means editing the committed compose file or adding an override the script does not read; that case is covered by layers 1 and 2 only. The output of the restoring `up` itself was not captured; the verification above was run after it. |
| V10 | Measured (2026-10-06, Docker Desktop macOS, Apple Silicon). **Images:** `cognee-team:dev` 3.42 GB unpacked on disk (about 759 MB of compressed content per `docker image inspect`); `cognee/cognee-ui:latest` 386 MB (115 MB compressed). Both numbers are recorded because Docker Desktop reports them differently. **Fixed cost:** model cache 811 MB under `~/.cognee/team-local/cache` (GLiNER about 748 MB plus fastembed about 64 MB), downloaded once. **Growth, 100 documents:** a synthetic corpus of 100 markdown notes (92,285 bytes in total, about 0.9 KB each) ingested with `cognee_ingest.py` into one dataset: 100 items, 510 s (about 5 s per document, models already cached). `system` grew from 664 KB to 69,960 KB (+68.7 MB; the per-dataset database folder is 67,984 KB, `cognee_db` grew from 656 KB to 1,968 KB); `data` from 0 to 400 KB for 100 files (4 KB blocks); `home` logs from 96 KB to 448 KB. The container writable layer stayed at 4.4 MB, so state is outside the image layer. Container memory was 3.76 GiB of 7.75 GiB after the run. Most of the growth is vector data: the largest files are `EdgeType_relationship_name.lance` fragments of about 320 KB each, plus a 13 MB `.lbug` graph file. **Caveat:** this is one data point with very small documents. It does not show whether growth is linear in document count or has a large fixed per-dataset share, and real documents (larger, with many more chunks) will cost more. A second point (another 100 notes, or a differently sized set) is needed to separate the two. **Reclaim:** after deleting the dataset with `forget`, `system` fell from 69,960 KB to 2,084 KB and `data` to 0, so deleting a dataset frees its disk. |
| V11 | Measured through the launcher: `initialize` answered in 7.0 s and 6.5 s (two runs, API already running, macOS). Cold first run after install not separately timed. **Concurrent start (2026-10-06):** with two launchers started together, the first run took about 40 s to reach "advertising all 4 tools" (a 30 s gap before the auth step). It is not known whether that came from running two at once or from a cold start after `uv` installed packages; neither run isolated it. A later two-launcher run completed the whole initialize, list and `recall` in about 11.7 s. |
| V12 | Passed, with defects recorded (2026-10-07). **No cookie:** `GET /api/visualize?dataset_id=main_dataset` on the UI returns 401. **Sign-in:** after the fix below, a human signed in at `http://127.0.0.1:3000` with the keyring password and used the dashboard. The API log shows `POST /api/v1/auth/login 200` followed by `GET /api/v1/users/me 200`, three times. The backend rejects the published default password (`default_password`, which the form pre-fills) and a wrong password alike with HTTP 400, so the keyring password is what protects the account. **Defect fixed here:** the UI container was on the Docker network with `COGNEE_BACKEND_URL=http://cognee:8000`. The UI publishes that value to the browser (the page held `"backendUrl":"http://cognee:8000"`) and the browser cannot resolve it, so the page showed "Cannot connect to local Cognee backend"; the earlier 401 result had hidden this because only the UI's server routes were tested. Fix in [docker-compose.yml](../../distributed/deploy/team/docker-compose.yml): the UI now uses `network_mode: service:cognee`, `COGNEE_BACKEND_URL=http://127.0.0.1:${HTTP_PORT:-8000}`, and port 3000 is published on loopback by the API service; `cognee_team.py` no longer writes `COGNEE_BACKEND_URL`; tests updated (50 passed). After the fix the page holds `http://127.0.0.1:8000`. **Defects found in the upstream UI image, not fixed here:** (1) Logout redirects to `http://0.0.0.0:3000/local-login` (`local-signout/route.ts` builds the URL from `request.url`, and the standalone server runs with `HOSTNAME=0.0.0.0`). (2) Sign-in at that `0.0.0.0` address fails: the backend answers `login 200`, but the session cookie is `SameSite=Lax` and the page and API are then different sites, so the next `users/me` returns 401 and the form reports failure. Sign-in works only at `127.0.0.1`. (3) **Logout does not end the session (confirmed 2026-10-07).** The route clears a cookie named `fastapiusersauth`, but the backend's cookie is `auth_token` (`AUTH_TOKEN_COOKIE_NAME` unset), and the JWT has no server-side revocation. Test: signed in at `127.0.0.1:3000`, clicked Logout, reopened `127.0.0.1:3000`, and the dashboard opened without a password (human observation). The API log agrees: `POST /api/v1/auth/logout 200` at 16:06:32Z, then `GET /api/v1/users/me 200` at 16:06:37Z with no login between them. The session cookie was not inspected in the browser, the lifetime is the code default of 3600 s (`JWT_LIFETIME_SECONDS` is unset), so a session stays usable for up to an hour after "Logout". On a shared Mac or browser profile, "Logout" leaves the account open. (4) The form pre-fills the published default password; it fails safely (400) but trains users to submit it (overlaps FR-0006). **Unresolved:** the human reports not being logged out by a restart, but the API log shows `users/me 401` right after the restart and a login 16 s later, which fits the per-process `FASTAPI_USERS_JWT_SECRET` warning; whether a password was re-entered was not asked. The fixes for (1) to (3) and the per-process secrets are tracked in [FR-0008](../FR-0008-ui-session-address-and-logout-handling.md); defect (4), the pre-filled default password, is in [FR-0006](FR-0006-host-allowlist-and-ui-default-login-removal.md). **Implemented 2026-11-12:** FR-0008 pins `JWT_LIFETIME_SECONDS=900`, generates the three `FASTAPI_USERS_*` signing secrets into the keyring so they survive a restart, and fixes the logout route to forward the API's cookie deletion and redirect with a relative `Location`. The fork UI image that carries the logout fix is not published; build it locally with `COGNEE_UI_TAG=fork`. |
| V13 | **Not met as written (2026-10-06): the server does not reject; it returns 200.** `POST /api/v1/remember` with `raw_data` set to `/etc/hostname`, `/app/entrypoint.sh` and `/sources/1/../../etc/hostname` each returned HTTP 200 `status: completed` (dataset `v13_probe`, deleted afterwards). The allowlist is applied (`COGNEE_ALLOWED_LOCAL_FILE_ROOTS=/sources`) and an in-container check returned no file URI for those paths, but the code catches the refusal and stores the path as plain text instead of failing. The same check also showed that cognee's always-allowed internal roots, including `/cognee-storage/system/databases/cognee_db` and the live log, resolve as ingestible files (not ingested). Findings, evidence, the proposed opt-in fix and open questions are in [FR-0007](FR-0007-server-side-ingest-path-and-ignore-enforcement.md). V13 stays open until FR-0007 lands. |
| V14 | Passed (2026-10-06). Two `cognee-mcp-launch` stdio processes were started at the same moment by a scripted MCP client (`mcp` Python SDK, same user, same keyring key). Each initialized, advertised the same four tools (`cognify_status`, `forget`, `recall`, `remember`), and answered the same `recall` (`CHUNKS`, dataset `v10_corpus`, 100 documents) with an identical result: 15 memories, the same SHA-256 of the full text (`3d0dadaf3bb56487`), neither flagged as an error, 11.7 s and 11.6 s. The launcher logs show API mode `http://127.0.0.1:8000` and tool mode `all`. A third launcher (the Claude Code client) then returned the marker document `V14MARKER_PELICAN` (note 0042) as the top result for both `CHUNKS_LEXICAL` and `CHUNKS`. The script's own marker check printed `marker_in_both=False`; that was a flaw in the check (it looked only at the first 160 characters, and a semantic search for a marker need not rank that note first), not a difference between the launchers. The first scripted run crashed on a wrong attribute name in the script (`isError`; this SDK uses `is_error`), after both launchers had started and answered. Not tested: launchers started by different OS users, and more than two at once. |
| V15 | Passed (2026-10-06). With `ALLOW_CYPHER_QUERY=false`, MCP `recall` through the launcher on dataset `v15_canary`: a `CHUNKS` control query returned the canary document; `search_type=CYPHER` and `search_type=NATURAL_LANGUAGE` both returned HTTP 400 from `/api/v1/recall`. The server log shows `UnsupportedSearchTypeError ... Cypher query search types are disabled. (Status code: 400)`, raised from `get_search_type_retriever_instance.py`. Note: on an empty graph a `CYPHER` recall returned the "memory is still warming up" reply, not a rejection, so the gate is only reached once the dataset has data. Canary files and dataset removed. |
| Unit test | `uv run pytest cognee/tests/unit/deploy`: 50 passed (2026-10-06; 6 in `test_team_deployment.py`, 6 in `test_cognee_ingest.py`, 38 in `test_cognee_team_checks.py`). Earlier `test_team_deployment.py` alone: 5 passed. The first run failed 5 of 5 because the test resolved the repository root with `parents[5]`; it is `parents[4]`. One assertion was also updated to the intended frontend backend URL `http://cognee:8000`. `ruff check` passes on the test, `cognee_team.py`, `cognee_ingest.py` and the launcher package; `ruff format --check` passes on the test |

---

## References

- FR-0001 (telemetry), FR-0003 (`.cogneeignore`), FR-0005, FR-0006
- `cognee/tasks/ingestion/ignore.py`, `cognee/api/v1/remember/routers/get_remember_router.py`,
  `cognee/infrastructure/files/utils/local_path_safety.py`, `cognee/api/client.py`,
  `cognee/shared/env_file.py`, `cognee-mcp/src/server.py`, `cognee-mcp/src/cognee_client.py`,
  `entrypoint.sh`, `Dockerfile`, `docker-compose.yml`
