# Team-Local Cognee Deployment Guide

This guide is the team-safe deployment flow for a shared local cognee service on macOS and
Windows clones of this fork.

## Scope

Use this guide when colleagues run one local cognee API and optional UI from this repository,
with ingestion restricted to mounted source windows and keyring-backed credentials.

## Prerequisites

- Docker Desktop is installed and running.
- Python 3.10+ and `uv` are installed.
- `gitleaks` is installed and on `PATH`.
- This fork is checked out locally.
- The API image is built locally from this checkout (see below).

## Build the Images

The team compose file defaults to a placeholder digest
(`ghcr.io/topoteretes/cognee@sha256:1111…`) that no registry serves, so `up` fails with
`error from registry: denied` unless `COGNEE_IMAGE` names a local build. Build from the repository
root:

```bash
docker build -t cognee-team:dev .
```

The UI image defaults to upstream `cognee/cognee-ui:latest`, which lacks this fork's UI changes
(FR-0006, FR-0008). To run the fork's UI, build it and set `COGNEE_UI_TAG` on `up`:

```bash
docker build -t cognee/cognee-ui:fork cognee-frontend
```

Rebuild both after every upstream sync (see
[cognee-fork-upstream-sync.md](cognee-fork-upstream-sync.md)). Check what you have with
`docker image ls cognee-team`.

## Install Tooling

Install `cognee-mcp` and the local launcher from this checkout:

```bash
# install cognee-mcp from this branch
cd cognee-mcp
uv tool install .

# install the launcher package from this branch
cd ../
uv tool install ./scripts/cognee-mcp-launch
```

## Seed Required Keyring Values

Run these commands as a human operator. Do not commit outputs.

If `python` is not available on your shell (common on macOS), use `python3`.

```bash
python -m keyring set cognee-team COGNEE_DEFAULT_USER_PASSWORD
python -m keyring set cognee-team COGNEE_API_KEY_HASH_SALT
python -m keyring set cognee-team COGNEE_API_KEY
python -m keyring set cognee-team COGNEE_WRITE_API_KEY
```

## Bring the Service Up

Use `cognee_team.py` to generate the local `.env`, validate source windows, and start Compose.

```bash
COGNEE_IMAGE=cognee-team:dev COGNEE_UI_TAG=fork \
uv run --with keyring distributed/deploy/team/cognee_team.py up \
  --with-ui \
  --source ~/Documents/team-docs \
  --source ~/Documents/team-notes
```

What this does:

- Creates state folders under `~/.cognee/team-local/`.
- Writes `distributed/deploy/team/.env` with only non-secret runtime values.
- Starts `distributed/deploy/team/docker-compose.yml`.
- Waits for `/health` and runs `check`.

### Shell-only settings

`up` rewrites `.env` from a fixed key list every time, so these settings are never persisted and
must be set in the shell for each `up`:

| Variable | Purpose |
| -------- | ------- |
| `COGNEE_IMAGE` | Local API image tag, for example `cognee-team:dev`. Required. |
| `COGNEE_UI_TAG` | UI image tag used with `--with-ui`. Defaults to upstream `latest`. |
| `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY` | LLM extraction. Unset means keyless mode. |

Add `export COGNEE_IMAGE=cognee-team:dev` to your shell profile to avoid the registry error.

### Source windows

Each `--source` mounts one host directory read-only. The order of the flags sets the slot:

| Flag position | Container path |
| ------------- | -------------- |
| first `--source` | `/sources/1` |
| second `--source` | `/sources/2` |
| third `--source` | `/sources/3` |

- Every `up` replaces all three slots. A slot you omit becomes empty, so pass every source you
  still need, not only the new one.
- Slot numbers move when you reorder or add flags. Update any ingest commands that use
  `/sources/<n>`.
- Mounting a parent directory exposes all of its children to the container (read-only). Mount the
  narrowest directory that covers what you plan to ingest.
- Data already ingested is stored under `~/.cognee/team-local/`, not in the source window, so
  remounting does not remove it.

### LLM credentials

With no LLM credentials the stack runs keyless: `cognify` extracts the graph with the local
GLiNER demo model and `recall` returns chunks. To use an LLM, pass the provider, model and key in
the same `up` command:

```bash
COGNEE_IMAGE=cognee-team:dev \
LLM_PROVIDER=anthropic LLM_MODEL=anthropic/claude-haiku-4-5-20251001 LLM_API_KEY=<key> \
uv run --with keyring distributed/deploy/team/cognee_team.py up --source ~/Documents/team-docs
```

Always set `LLM_PROVIDER` with the key. Without it the container holds the key under the default
`openai` provider until `check` rejects it, and `check` runs only after the container starts.
Approved providers come from `COGNEE_APPROVED_LLM_PROVIDERS` (default `anthropic`). Key setup is
in [cognee-anthropic-enterprise-api-setup.md](cognee-anthropic-enterprise-api-setup.md).

Stop the stack:

```bash
uv run --with keyring distributed/deploy/team/cognee_team.py down
```

Run policy checks only:

```bash
uv run --with keyring distributed/deploy/team/cognee_team.py check
```

## Sign-in and Logout

Use one browser address for the UI: `http://127.0.0.1:<port>` (default `http://127.0.0.1:3000`).
Do not open it as `http://0.0.0.0:3000` or `http://localhost:3000`. `0.0.0.0` is the container's
bind address, not a browser address, and `localhost` is a different site from `127.0.0.1` for the
API's `SameSite=Lax` cookie, so sign-in reports a failure even when the password is correct.

Session lifetime is pinned to 15 minutes:

- `docker-compose.yml` sets `JWT_LIFETIME_SECONDS: "900"` and `cognee_team.py check` fails if the
  container reports any other value, including a missing or empty one.
- After 900 seconds the API rejects the token and the dashboard asks for the password again.
- The issued token is not revoked server-side, so a copied token stays valid until expiry; the
  short lifetime bounds that.

The API signs sessions with three stable secrets: `FASTAPI_USERS_JWT_SECRET`,
`FASTAPI_USERS_RESET_PASSWORD_TOKEN_SECRET` and `FASTAPI_USERS_VERIFICATION_TOKEN_SECRET`.
`up` generates each into the keyring (item name equals the variable name) when absent and passes
it to Compose at runtime. The values are never printed and never written to `.env`, so sessions
survive a restart. Rotate one with:

```bash
python -m keyring set cognee-team FASTAPI_USERS_JWT_SECRET
```

With the fork UI image (`COGNEE_UI_TAG=fork`), Logout ends the session immediately: the UI route
forwards the API's cookie deletion to the browser and redirects to a relative `/local-login`, so
the browser stays on the address it used. With upstream `cognee/cognee-ui:latest`, Logout still
clears the wrong cookie and can land on `http://0.0.0.0:3000/local-login`; retype
`http://127.0.0.1:3000` after Logout and the pinned lifetime ends the session.

## Configure MCP Clients

Step-by-step setup for each client (Claude Code, Copilot Chat, Claude Desktop, Kiro Crew) is in
[integrations/README.md](integrations/README.md). This section describes the launcher they all use.

Launch `cognee-mcp` through the wrapper so it always uses `X-Api-Key` auth and local loopback.

```bash
cognee-mcp-launch
```

The launcher enforces:

- `--transport stdio`
- `--tool-mode all`
- `--api-url http://127.0.0.1:${COGNEE_HTTP_PORT:-8000}`
- `COGNEE_API_AUTH_SCHEME=x-api-key`
- proxy vars cleared (`HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY`)

### Desktop apps on macOS

Apps started from the Dock or Spotlight (for example Claude Desktop) do not inherit your shell
`PATH`, so a bare `cognee-mcp-launch` is not found. The launcher also finds `cognee-mcp` through
`PATH`. Use the absolute launcher path and set `env.PATH` so it includes `~/.local/bin`. The
exact entry is in
[the Claude Desktop guide](integrations/claudeDesktop/cognee-integration-claudeDesktop.md#step-3-add-the-server-to-the-claude-desktop-config-macos).

Replace any older `cognee` entry that runs `cognee-mcp` directly (for example `uv run ...
cognee-mcp` with `SYSTEM_ROOT_DIRECTORY` or `DATA_ROOT_DIRECTORY`). That form runs in direct
mode against a local database, so it bypasses the service, the API key and the tool-mode
setting, and it shows different data from the service.

To confirm a client uses the service, check its MCP log for
`Cognee client initialized in API mode: http://127.0.0.1:8000` and
`MCP tool mode 'all': advertising all 4 tools`.

### Read-only keys for MCP clients

Keep the owner (write) key out of MCP clients. Give each client a reader user that holds `read`
on chosen datasets and nothing else. A reader cannot `forget` or `remember` into the owner's
datasets.

1. Register the reader: `POST /api/v1/auth/register` with an email and a password.
2. As the owner, grant `read` on each dataset to the reader's user id:
   `POST /api/v1/permissions/datasets/<reader-id>?permission_name=read` with the dataset ids as
   the JSON body. Leave sensitive datasets ungranted.
3. Sign in as the reader and mint a key with `POST /api/v1/auth/api-keys`.
4. Store that key in the keyring item `COGNEE_API_KEY`. Keep the owner key in
   `COGNEE_WRITE_API_KEY`, which `cognee_ingest.py` and `cognee_team.py check` use.

`cognee-mcp` sends dataset IDs, not names, so shared datasets resolve for the reader. An
unscoped `recall` searches every dataset the key can read. If two readable datasets share a
name, a recall by that name searches both.

A reader gets 403 on `forget` and on `remember` into an owner dataset given by ID. A reader can
still create datasets of its own through `remember`. This includes a `remember` by the name of an
owner dataset: names resolve among the reader's own datasets only, so it creates a separate
reader-owned dataset with that name and leaves the owner's untouched. Those datasets are invisible
to other users. This is an accepted risk (FR-0005).

### Host-header allow-list

The API and the UI refuse any request whose `Host` header is not in `ALLOWED_HOSTS` (HTTP 400,
`Invalid host header`). This stops DNS rebinding: a web page you visit cannot make your browser
talk to `127.0.0.1` under another name. The team compose file pins it to
`localhost,127.0.0.1,[::1],cognee`, and `cognee_team.py check` fails if the API container differs.

- Use `127.0.0.1` or `localhost` in URLs. A LAN address or another host name gets 400 until you
  add it to `ALLOWED_HOSTS` in the compose file (and in the `check` pin).
- The UI has no built-in password. Its server routes sign in as the default user only when
  `DEFAULT_USER_PASSWORD` is set, and the sign-in form starts with an empty password. The team
  file leaves the variable unset in the UI container, so the UI always uses your own login.

### Where the data lives

The Docker service owns its own stores under `~/.cognee/team-local/`. `cognee-cli` run without
`--api-url` uses a separate embedded database (inside the tool install, or the repository's
`.cognee_system` when run from a checkout), so its datasets do not appear in the service and the
service's datasets do not appear there. Pass `--api-url http://127.0.0.1:8000` and the API key
to read the service, and set `COGNEE_ENV_FILE` to an empty file so a repository `.env` is not
loaded.

## Ingest Data Safely

The team deployment enables `COGNEE_STRICT_INGEST_PATHS=true`, so the API server enforces
caller-ingest boundaries (not just `scripts/cognee_ingest.py`): path-shaped `raw_data`/local
file inputs outside configured external roots are refused with HTTP 400, cognee-managed roots
(`data`, `system`, `cache`, `logs`, `repos`) are denied as caller-supplied ingest sources,
and directly named local files are denied when they match built-in or global
`~/.cognee/.cogneeignore` rules. Directory walks keep normal `.cogneeignore`/skip behavior,
and internal cognee reads are unaffected.

Always ingest directories through `scripts/cognee_ingest.py`. Run it from the repository root.

```bash
uv run --with keyring scripts/cognee_ingest.py /sources/1/project-docs --dataset team_docs
```

Arguments:

| Argument | Required | Default | Purpose |
| -------- | -------- | ------- | ------- |
| `path` | yes | | Directory under `/sources/<1\|2\|3>/`, as seen inside the container |
| `--dataset` | yes | | Dataset to create or extend |
| `--http-port` | no | `HTTP_PORT` from `.env`, else 8000 | API port |
| `--timeout` | no | 1800 | Seconds to wait for the API |
| `--background` | no | off | Return once files are stored; cognify continues on the server |

The script exits 0 on success and 1 on any refusal or failed request.

Preflight behavior:

- Runs `cognee_team.py check`.
- Refuses paths outside `/sources/<1|2|3>/`, and paths that resolve outside the slot's host
  directory.
- Refuses file paths (directories only).
- Scans host content with `gitleaks detect --source <path> --no-git`.
- Rejects `.cogneeignore` re-includes that clash with `global.cogneeignore` deny patterns. Only
  the `.cogneeignore` in the target directory is checked.
- Reads the owner key from the keyring item `COGNEE_WRITE_API_KEY`.

The call waits for the whole add and cognify run. Options:

- `--timeout <seconds>` (default 1800). On a timeout the script reports it; the server keeps
  working.
- `--background` returns once the files are stored and cognify continues on the server. Check
  progress with the MCP `cognify_status` tool.

After the call, the script prints the files the server skipped. The API response has no skip
list, so the script reads the new lines the server wrote to `~/.cognee/team-local/home/logs/`.

### Verify an ingest

- `curl -s http://127.0.0.1:8000/health` returns `"health":"healthy"`.
- `curl -s -H "X-Api-Key: <key>" http://127.0.0.1:8000/api/v1/datasets` lists the dataset.
- The UI at `http://127.0.0.1:3000` (started with `--with-ui`) shows the dataset and its graph.
- From an MCP client, `cognify_status` reports the run and `recall` scoped to the dataset returns
  its content.

A dataset created with a local `cognee-cli remember` lives in a different database and does not
appear here (see "Where the data lives").

### Read dataset status versus per-item state

`cognify_status` and `GET /api/v1/datasets/status` report the dataset's latest **run**, ranked by
when that run started (falling back to row creation for older rows). Use them to answer "is the
dataset's most recent processing finished, running, or failed?", not "did every file succeed?".

Per-item `pipeline_status` answers the second question. A dataset can report `COMPLETED` while
individual items show an error, and `ERRORED` is only meaningful for the latest run. Startup
recovery closes abandoned runs as `ERRORED` with their original start time, so an abandoned run
that was followed by a newer completed run no longer masks it (FR-0012). Before re-running a
dataset because it shows `ERRORED`, check the latest run and the per-item state.

## Backup and Restore

Backup state from `~/.cognee/team-local/`:

- `~/.cognee/team-local/system`
- `~/.cognee/team-local/data`
- `~/.cognee/team-local/home`

Restore by stopping the stack, replacing these directories, then starting the stack again.

`~/.cognee/team-local/cache` holds the downloaded models and is not state. Do not back it up;
delete it to force a fresh download.

## Model Cache

In keyless mode the first `cognify` downloads the GLiNER model (about 750 MB). Every mode
downloads the embedding model (about 64 MB). Allow several minutes. The models are stored in `~/.cognee/team-local/cache`, which is
mounted at `/app/.cache`, so re-creating the container (`down` then `up`) does not download
them again. If `COGNEE_CACHE_DIR` is missing from `.env`, Compose falls back to a named volume
(`cognee_cache`), which also survives a re-create; running `cognee_team.py up` writes the
variable.

## Approved Clients Policy

Only connect employer-approved AI clients to this local service.

- Keep MCP transport local (`stdio` or `127.0.0.1`).
- Do not expose ports beyond loopback.
- Do not reuse owner keys in unapproved tools.

## Sensitive Data Recommendation

Use a separate dataset per sensitive document set (for example, one dataset per team or data
classification boundary).

## Troubleshooting

- `check` fails with missing API key: seed `COGNEE_API_KEY` in keyring.
- `gitleaks` missing: install gitleaks and rerun ingest.
- Service not healthy: inspect container logs with:

```bash
docker compose -f distributed/deploy/team/docker-compose.yml logs --tail=200
```

- UI shows "Cannot connect to local Cognee backend at http://cognee:8000": the page handed your
  browser a Docker-only name. The UI container must share the API container's network and use
  `http://127.0.0.1:<port>`, which is how the team file sets it. Re-run `cognee_team.py up
  --with-ui` so both containers are re-created. The UI is published on `127.0.0.1:3000` by the API
  service, not by the UI container.
- Logout lands on `http://0.0.0.0:3000/local-login`, or the dashboard opens without a password
  after Logout: the upstream UI image is in use. Build the fork UI and start with
  `COGNEE_UI_TAG=fork` (see "Build the Images"). If sign-in fails after opening the UI at
  `0.0.0.0` or `localhost`, reopen it at `http://127.0.0.1:3000`.
- A desktop app reports `cognee-mcp is not installed or not on PATH`: set `env.PATH` in the
  client entry as described under "Desktop apps on macOS".
- A client returns data the service does not hold, or `recall` shows `direct mode` in its log:
  it is running its own `cognee-mcp` against a local database. Switch it to `cognee-mcp-launch`.
- `cognee-cli recall` fails with `RecallPreconditionError` (422): it ran against the empty
  embedded database. Add `--api-url`.
- `up` fails with `error from registry: denied` for `ghcr.io/topoteretes/cognee@sha256:1111…`:
  `COGNEE_IMAGE` is not set in this shell. See "Build the Images".
- `up` stops with `RemoteDisconnected` while waiting for health (older copies of
  `cognee_team.py`): Docker dropped the connection before the API listened. The container is
  usually fine. Confirm with `docker ps --filter name=cognee-team`, then run `check` by hand.
- Ingest refuses with `Target must be an existing directory`: the path does not exist inside that
  slot. Check which host directory the slot maps to (`COGNEE_SOURCE_<n>` in `.env`) and remount
  if needed.
- Ingest times out: the server keeps working. Check `cognify_status` or the server log, or rerun
  with `--background` or a larger `--timeout`.
- Ingest reports the server closed the connection: the container restarted or ran out of memory.
  Check `docker logs cognee-team` and `docker inspect cognee-team` (`OOMKilled`), then rerun with
  `--background`. Files stored before the drop stay in the dataset.
- The UI stops loading after `up` re-created the API container: the UI container still holds the
  old container's network. Run `docker restart cognee-team-frontend`.
