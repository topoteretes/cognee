# Set up the team Cognee service on a new Mac

Follow these steps in order on a Mac that has never run this service. At the end, the API runs in
Docker on `http://127.0.0.1:8000`, the web UI on `http://127.0.0.1:3000`, and your MCP client is
connected.

This page is the short path. Background, options and troubleshooting are in the
[team deployment guide](cognee-team-local-deployment.md). For Windows, use its
[Windows section](cognee-team-local-deployment.md#windows) (documented, not verified).

> **What has been run.** On 2026-12-25 steps 3 (API image), 4, 5 and 6 ran on an Apple Silicon Mac
> with 24 GB of memory and 8 GB given to Docker Desktop. That Mac already had the tools, a clone and
> the web UI image, and had run an earlier version of the stack. Steps 1, 2, 7 and 8 and the UI image
> build have not been run as written on a new computer.

Nothing is copied between computers. A clone holds no data, settings or secrets, so each laptop
gets its own databases, passwords and API keys, and you ingest your documents again.

## 1. Install the prerequisites

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) and start it. Under
   **Settings → Resources**, set the memory limit to 8 GB (the tested value).
2. Install the command-line tools:

   ```bash
   brew install git uv gitleaks
   uv python install 3.13
   gitleaks version
   ```

   The last command should print `8.30.1`, the version the team image uses.

Allow disk space for the API image (about 4.2 GB), the UI image (about 0.4 GB), the downloaded
models (about 0.8 GB) and Docker's build cache.

## 2. Clone the repository

Use a folder that iCloud, OneDrive or Dropbox does **not** sync. On many Macs `~/Documents` is
synced.

```bash
mkdir -p ~/src
git clone https://github.com/gh-jcastano/cognee.git ~/src/cognee
cd ~/src/cognee
```

Run every later command from this folder. It must be a normal clone: a git worktree may not start
the default stack.

## 3. Build the two images

```bash
docker build --build-arg COGNEE_EXTRAS=docs -t cognee-team:dev .
docker build -t cognee/cognee-ui:fork cognee-frontend
```

Each takes several minutes. Keep `--build-arg COGNEE_EXTRAS=docs`: without it `.docx`, `.pptx`
and `.xlsx` files cannot be ingested.

## 4. Start the service

Choose one to three folders that hold the documents you want to ingest. The container can read
everything below them (read-only), so pick the narrowest folders that work. Do not choose your home
folder or anything under `~/.cognee`.

Replace `~/folder-one` and `~/folder-two` with your folders, and add or remove `--source` lines as
needed:

```bash
unset PIPELINE_COMPACTION_EVERY_N_ITEMS PIPELINE_COMPACTION_INTERVAL_SECONDS \
  LANCEDB_COMPACTION_MAX_TASKS_PER_RUN LANCEDB_COMPACTION_MAX_VERSIONS_PER_RUN \
  LANCEDB_COMPACTION_RETENTION_SECONDS

COGNIFY_PROCESSING_MODE=sequential \
COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH=16 \
KUZU_BUFFER_POOL_SIZE=4294967296 \
uv run --with keyring distributed/deploy/team/cognee_team.py up \
  --image cognee-team:dev \
  --timeout-seconds 600 \
  --skip-check \
  --source ~/folder-one \
  --source ~/folder-two
```

The command prints nothing when it succeeds. The first `uv run` in a new clone also installs the
project's Python packages, which takes a while.

Save your version of this command somewhere. Every later `up` needs the same settings and **all**
the `--source` folders: the three `COGNIFY_`/`KUZU_` values are not saved, and a folder you leave
out is unmounted.

`KUZU_BUFFER_POOL_SIZE` (4 GiB here) must be larger than your largest graph file. `check` reports
it when it is not.

## 5. Create the API key

Open [step 5 of the deployment guide](cognee-team-local-deployment.md#5-mint-the-first-api-key),
copy the whole script block, and run it from the clone. It prints:

```text
Stored the owner API key in COGNEE_WRITE_API_KEY and COGNEE_API_KEY.
```

The key goes straight into your Keychain and is never shown. If macOS asks for Keychain access,
allow it.

## 6. Check the service

```bash
uv run --with keyring distributed/deploy/team/cognee_team.py check; echo "exit status: $?"
curl -s http://127.0.0.1:8000/health; echo
docker exec cognee-team python -c "import docling, docx, pptx, openpyxl; print('office loaders ok')"
```

Expected:

- `exit status: 0`. `check` prints nothing else when everything passes.
- A response containing `"health":"healthy"`.
- `office loaders ok`.

`ERROR: Settings endpoint returned HTTP 401` means step 5 has not run yet, or the stored key belongs
to an earlier database. Run step 5, then `check` again.

## 7. Ingest your first folder

The path is the path **inside the container**: the first `--source` is `/sources/1`, the second
`/sources/2`, the third `/sources/3`. Replace `project-docs` with a folder inside your first source
and `team_docs` with a dataset name:

```bash
uv run --with keyring scripts/cognee_ingest.py /sources/1/project-docs --dataset team_docs \
  --cogneeignore default
```

`--cogneeignore default` creates the required `.cogneeignore` file in that folder when it has none.
The secret scan runs first and stops the ingest on any finding; see
[Review a Gitleaks finding](cognee-team-local-deployment.md#review-a-gitleaks-finding). The first
run also downloads the models.

This stack ingests **documents only**. From a code repository it takes the documents, not the source
code, and it refuses repository URLs.

## 8. Connect your MCP client

An MCP client must use a **read-only** key, not the owner key from step 5. Do this after step 7,
because access is granted per dataset.

1. Create the reader and its key:
   [Read-only keys for MCP clients](cognee-team-local-deployment.md#read-only-keys-for-mcp-clients).
   There is no script for this yet, and these steps have not been run as written.
2. Follow the guide for your client in [integrations/README.md](integrations/README.md).

## Daily use

- **After a reboot:** start Docker Desktop. The containers start on their own.
- **Stop:** `uv run --with keyring distributed/deploy/team/cognee_team.py down`. Your data is kept.
- **Start again after `down`:** run your saved command from step 4 without `--skip-check`.

## Update to newer code

```bash
cd ~/src/cognee
git pull --ff-only origin main
docker build --build-arg COGNEE_EXTRAS=docs -t cognee-team:dev .
```

Also rebuild the UI image if `cognee-frontend` changed. Then run your saved command from step 4
without `--skip-check`. Make sure no ingest is running first.

## If something goes wrong

| What you see | What to do |
| --- | --- |
| `warning: VIRTUAL_ENV=... does not match the project environment path` | Harmless. Run `deactivate` to stop it. |
| `No team image is set` | Run step 3, then pass `--image cognee-team:dev`. |
| `This checkout is a git worktree` | Run from the clone in step 2. |
| `Found databases from an older deployment` | This Mac ran an older stack. See [Replace a Stack from Before FR-0036](cognee-team-local-deployment.md#replace-a-stack-from-before-fr-0036). |
| `Source path does not exist` | Fix the `--source` path. |
| Anything else | [Troubleshooting](cognee-team-local-deployment.md#troubleshooting) |
