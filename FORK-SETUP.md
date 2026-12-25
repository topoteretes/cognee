# Fork Setup

This repository is a team fork of [topoteretes/cognee](https://github.com/topoteretes/cognee).
The upstream `README.md` and its installation guides describe upstream's setup, not this fork's
secure local deployment.

**Start here:** [docs/guides-this-custom-fork/cognee-team-local-deployment.md](docs/guides-this-custom-fork/cognee-team-local-deployment.md)
is the canonical guide. It runs the API headless in Docker and connects MCP clients to it. The Web
UI starts with the stack by default (`up --no-ui` skips it) and is not needed to set up or verify the service.

**New Mac:** follow the checklist in
[docs/guides-this-custom-fork/cognee-team-new-laptop-setup.md](docs/guides-this-custom-fork/cognee-team-new-laptop-setup.md).

**Build and start sequence** (in order; the guide has details for each step):

1. Prerequisites: Docker Desktop running, `uv` with Python 3.10 to 3.13, `gitleaks` on `PATH`.
2. Build the API image with the `docs` extra, which enables `.docx`, `.pptx` and `.xlsx`
   ingestion (without it uploads fail with `No loader found`):
   `docker build --build-arg COGNEE_EXTRAS=docs -t cognee-team:dev .`
3. Build the web UI image: `docker build -t cognee/cognee-ui:fork cognee-frontend`
4. Install the host tooling and optionally seed keyring values (guide steps 2 and 3).
5. Start both with
   `uv run --with keyring distributed/deploy/team/cognee_team.py up --image cognee-team:dev --source <folder>`
6. Mint the first API key and verify (guide steps 5 and 6), including
   `docker exec cognee-team python -c "import docling, docx, pptx, openpyxl"`.
7. Connect MCP clients (guide step 7).

From a git worktree, give the stack its own name (`--env-name`); see
[Run a second stack](docs/guides-this-custom-fork/cognee-team-local-deployment.md#run-a-second-stack-from-a-git-worktree).
Keep clones out of folders that iCloud, OneDrive or Dropbox syncs.

Rebuild both images after every upstream sync, always keeping `--build-arg COGNEE_EXTRAS=docs`.
Legacy `.doc/.ppt`, Outlook `.msg` and Visio files are not supported by this image; see
[Document formats](docs/guides-this-custom-fork/cognee-team-local-deployment.md#document-formats-and-the-docs-extra).

Other fork guides are indexed in [docs/guides-this-custom-fork/README.md](docs/guides-this-custom-fork/README.md). Fork changes and
upstream conflict hotspots are listed in [docs/divergence-register.md](docs/divergence-register.md).

## Status

Status words are used strictly: "documented, unverified" means the steps are written but nobody has
run them on that platform, and "code landed" means the change is in the tree but a check is still
open.

| Area | Status | Notes |
| ---- | ------ | ----- |
| macOS team service (Docker, headless API + MCP) | Start verified | On 2026-12-25 the image build, `up`, key mint and `check` ran on one Mac. A reader key and MCP `recall` ran on a test stack. A setup on a new computer was not run. |
| Windows team service | Documented, unverified | PowerShell steps only. No Windows host has run them. |
| Windows MCP launcher | Documented, unverified | Implemented as a child process with inherited stdio. FR-0015 stays draft until a Windows run confirms the client session and that no `cognee-mcp` process is left behind. |
| Web UI (on by default, `--no-ui` skips it, `http://127.0.0.1:3000/local-login`) | Default since 2026-11-30, live start unverified | Launcher path covered by unit tests; the fork UI image has not been re-run live since the default changed. |
| FR-0015 Windows launcher process handling | Draft | Windows manual criteria are open. |
| FR-0016 `cognee-mcp` API mode import cost | Code landed | The targeted MCP test (`cognee-mcp/tests/test_api_mode_import_light.py`) passed. |
| FR-0017 Fork-specific Claude Code guidance | Partial | `.github/copilot-instructions.md` exists. `docs/fork-agent-guide.md` and its test do not exist yet. |
| FR-0018 Unified fork history and two-remote sync | Draft | The one-time upstream history link has not been made. See the [sync guide](docs/guides-this-custom-fork/cognee-fork-upstream-sync.md). |
| FR-0019 Strict upload and orphan-dataset completeness | Implemented | All acceptance criteria are met by unit and integration tests. The manual Docker image check (8 steps in the work order) was run on 2026-11-14 and passed. |
| FR-0020 Team image fail-fast and persistence | Draft | Code landed. The `docker compose config` check is pending because Docker was unavailable. |

## For agents

Agent-instruction files in this repository (for example `CLAUDE.md`) point to this file. Treat the
canonical guide and the divergence register as the fork's source of truth over upstream
installation docs.
