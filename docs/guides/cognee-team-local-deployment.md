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

Stop the stack:

```bash
uv run --with keyring distributed/deploy/team/cognee_team.py down
```

Run policy checks only:

```bash
uv run --with keyring distributed/deploy/team/cognee_team.py check
```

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

Always ingest directories through `scripts/cognee_ingest.py`.

```bash
uv run --with keyring scripts/cognee_ingest.py /sources/1/project-docs --dataset team_docs
```

Preflight behavior:

- Runs `cognee_team.py check`.
- Refuses paths outside `/sources/<1|2|3>/`.
- Refuses file paths (directories only).
- Scans host content with `gitleaks detect --source <path> --no-git`.
- Rejects `.cogneeignore` re-includes that clash with `global.cogneeignore` deny patterns.

The call waits for the whole add and cognify run. Options:

- `--timeout <seconds>` (default 1800). On a timeout the script reports it; the server keeps
  working.
- `--background` returns once the files are stored and cognify continues on the server. Check
  progress with the MCP `cognify_status` tool.

After the call, the script prints the files the server skipped. The API response has no skip
list, so the script reads the new lines the server wrote to `~/.cognee/team-local/home/logs/`.

## Backup and Restore

Backup state from `~/.cognee/team-local/`:

- `~/.cognee/team-local/system`
- `~/.cognee/team-local/data`
- `~/.cognee/team-local/home`

Restore by stopping the stack, replacing these directories, then starting the stack again.

`~/.cognee/team-local/cache` holds the downloaded models and is not state. Do not back it up;
delete it to force a fresh download.

## Model Cache

The first `cognify` downloads the GLiNER model (about 750 MB) and the embedding model (about
64 MB). Allow several minutes. The models are stored in `~/.cognee/team-local/cache`, which is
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
- A desktop app reports `cognee-mcp is not installed or not on PATH`: set `env.PATH` in the
  client entry as described under "Desktop apps on macOS".
- A client returns data the service does not hold, or `recall` shows `direct mode` in its log:
  it is running its own `cognee-mcp` against a local database. Switch it to `cognee-mcp-launch`.
- `cognee-cli recall` fails with `RecallPreconditionError` (422): it ran against the empty
  embedded database. Add `--api-url`.
