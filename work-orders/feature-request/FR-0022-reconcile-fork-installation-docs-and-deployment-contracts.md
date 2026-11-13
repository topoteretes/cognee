---
name: FR-0022-reconcile-fork-installation-docs-and-deployment-contracts
primary: docs/guides/cognee-team-local-deployment.md
tests: cognee/tests/unit/deploy/test_cognee_team_checks.py, cognee/tests/unit/deploy/test_team_deployment.py, cognee/tests/unit/deploy/test_mcp_launcher.py
skills: cognee-server, cognee-docker, documentation-writer
status: draft
priority: Critical
sprint: Sprint-2026-Nov
assignee: John Castano
completed_on:
completion_evidence:
workstream_action_item_ref:
---

# Feature Request: Reconcile fork installation docs and deployment contracts

**ID:** FR-0022
**Status:** Draft
**Priority:** Critical
**Raised by:** John Castano
**Date:** 2026-11-13
**Target milestone:** Q4-2026
**Sprint:** Sprint-2026-Nov
**Assignee:** John Castano

---

## Problem

The fork's documented installation path does not match the working tree, and several
deployment contracts are only partially implemented. The canonical team guide requires a WebUI
that is unavailable in the target environment, the team Compose file falls back to a fake image
digest when `COGNEE_IMAGE` is unset, `cognee_team.py up` cannot accept or persist an image, and
Windows guidance is written with POSIX commands even though the MCP launcher uses
`os.execvpe`, which does not keep a stdio session alive on Windows.

The result is expensive and hard to diagnose:

- A new operator can follow the primary guide and reach a UI dependency, a fake image pull, or a
  shell-only `COGNEE_IMAGE` requirement.
- A Windows colleague is told the setup is supported but receives bash commands and a launcher
  that likely exits while the MCP client expects a live stdio process.
- Claude Code and other agents read stale divergence and work-order state, believe FR-0016 and
  FR-0017 are less complete than they are, and do not know that FR-0018 and FR-0019 are only
  scheduled.
- Upstream installation docs remain authoritative-looking but contradict the fork's secure local
  deployment model.
- Python-version guidance conflicts across documents: the root project supports Python
  `>=3.10,<3.15`, while `cognee-mcp` supports `>=3.10,<3.14`.

The cost is failed onboarding, incorrect MCP configuration, repeated image troubleshooting,
wrong git remote assumptions, and documentation churn that has to be rediscovered by every new
session.

---

## Proposed Solution

Treat the fork's installation path as one reconciled contract instead of independent documents.

1. **Implement FR-0020 in this work order.** Make the team image explicit in Compose, add
   `up --image`, resolve and persist `COGNEE_IMAGE`, and keep `down` usable when no image value
   exists.
2. **Implement FR-0015 in this work order.** Keep `os.execvpe` on POSIX. On Windows, launch
   `cognee-mcp` as a child process with inherited stdio, wait for it, and return its exit code.
   Add unit tests for both paths. Keep Windows end-to-end verification explicitly blocked until
   a real Windows run is recorded.
3. **Reconcile the documentation.** Add a fork-only entry point at `FORK-SETUP.md` and a docs
   index at `docs/guides/README.md`. Make `docs/guides/cognee-team-local-deployment.md` the
   canonical headless-first guide with separate macOS and Windows sections. Correct the remote
   names in the sync guide, reframe the macOS developer runbook, and normalize the five MCP
   client guides.
4. **Correct metadata without expanding scope.** Update the divergence register and FR metadata.
   FR-0017, FR-0018, and FR-0019 receive metadata-only corrections. FR-0016 is marked implemented
   only after its MCP test passes. FR-0020 receives completion evidence after its tests pass.
   FR-0015 remains draft because the Windows manual criteria cannot be claimed from unit tests.

Locked decisions from planning:

- Do not edit upstream documentation. The fork-only index and warnings must carry fork-specific
  guidance.
- The WebUI is optional and is not required for setup or verification.
- Windows service setup **and** Windows MCP are documented as **documented, unverified** until real
  Windows QA passes. Neither is called "supported".
- The Web UI stays available as a labelled `## Optional: Web UI` section (`--with-ui`,
  `127.0.0.1:3000/local-login`, logout behavior), marked unverified. It is never required.
- Exception to "do not edit upstream documentation": one plain-text fork pointer line in
  `CLAUDE.md` directly under the header, registered as a merge hotspot. FR-0017 plans one more
  line there.
- The first-run API key bootstrap is documentation only (`up --skip-check`, log in as the default
  user, mint a key, store it in the keyring, then `check`). A `mint-key` subcommand is a separate
  follow-up FR.
- Python statements: the canonical guide says 3.10-3.13 (host tooling and `cognee-mcp`); the
  developer runbook keeps 3.10-3.14 for core work and says `cognee-mcp` supports 3.13 at most.
- Delivery is two stacked PRs: PR-A (code, tests, FR-0015/FR-0020 metadata) then PR-B (docs,
  register, remaining metadata). This FR stays `draft` until both merge.
- FR-0018 history linking and FR-0019 upload/orphan hardening are not implemented in this work
  order.

---

## User Stories

- As a **fork operator on macOS**, I want **one headless-first guide** so that **I can build,
  start, verify, and connect MCP without needing the WebUI or a shell-only image variable**.
- As a **Windows colleague**, I want **PowerShell-compatible service steps and a launcher that
  keeps the stdio session alive** so that **I can use the same team service instead of following
  bash instructions that cannot work**.
- As an **implementation LLM**, I want **a self-contained work order with exact files, decisions,
  evidence limits, and acceptance criteria** so that **I can implement without re-interviewing
  the human or silently expanding scope**.
- As a **peer reviewer**, I want **an explicit review brief and blocked-environment list** so
  that **I can distinguish implemented work from unverified claims and reject overstatement**.
- As a **fork maintainer**, I want **status metadata and divergence records to match the working
  tree** so that **future sessions do not rediscover stale facts or repeat completed analysis**.

---

## Acceptance Criteria

### FR-0020 — team image

- [ ] `distributed/deploy/team/docker-compose.yml` uses a required image expression equivalent
      to `${COGNEE_IMAGE:?Set COGNEE_IMAGE to a built image tag or pinned digest; see docs/guides/cognee-team-local-deployment.md}`
      and no longer contains the fake `sha256:1111...` digest.
- [ ] `cognee_team.py up --image cognee-team:dev` writes `COGNEE_IMAGE=cognee-team:dev` into the
      generated `.env`.
- [ ] Image resolution is deterministic: `--image` beats the `COGNEE_IMAGE` environment variable,
      which beats an existing generated `.env` value.
- [ ] `up` raises `TeamDeployError` with build and `--image` guidance before invoking
      `docker compose up` when no image can be resolved.
- [ ] `down` succeeds when `COGNEE_IMAGE` is absent from both the environment and `.env`, by
      injecting `COGNEE_IMAGE=cognee-team:teardown-placeholder` only when no real image resolves
      (Compose interpolates the required variable for every subcommand). `check`, which runs
      `compose exec`, uses the same fallback. `up` never uses the placeholder.
- [ ] Image values containing whitespace or control characters are rejected.
- [ ] `write_env_file` includes `COGNEE_IMAGE` in a stable order and writes no keyring secret to
      `.env`.
- [ ] Deployment unit tests cover compose requirements, precedence, persistence, missing-image
      failure, and teardown fallback.

### FR-0015 — Windows launcher

- [ ] On POSIX, `main()` still calls `os.execvpe` once with the same binary, arguments, and
      environment as the current implementation.
- [ ] On Windows (`_is_windows()` true in tests, patched at that seam rather than `os.name`,
      which breaks `pathlib` on POSIX), `main()` starts `cognee-mcp` with `subprocess.run`,
      passes inherited stdio, waits, and returns the child's exit code. `os.execvpe` is not called.
- [ ] The Windows branch preserves `COGNEE_API_AUTH_SCHEME=x-api-key`, the keyring API key,
      `TELEMETRY_DISABLED=1`, `COGNEE_ENV_FILE`, and proxy-variable removal.
- [ ] Missing `cognee-mcp` and missing keyring values return `1` with the existing messages on
      both paths.
- [ ] Launcher unit tests live in `cognee/tests/unit/deploy/test_mcp_launcher.py` (collected by
      root pytest and CI) and cover POSIX hand-over, Windows child handling, return codes,
      missing binary, missing keyring value, and API URL precedence.
- [ ] Windows manual verification remains unchecked until a real Windows run records the client
      result and confirms no orphaned `cognee-mcp` process.

### Documentation

- [ ] `FORK-SETUP.md` exists and points to the canonical guide.
- [ ] `docs/guides/README.md` exists and labels upstream installation references as
      upstream-only, not team setup.
- [ ] `docs/guides/cognee-team-local-deployment.md` puts the headless API + MCP path first and
      does not require `--with-ui` or the `:3000` UI in the primary flow.
- [ ] The canonical guide has complete `## macOS` and `## Windows` sections. Windows commands use
      PowerShell forms (`$HOME`, `$env:...`, `Invoke-RestMethod`, `.\` paths) and do not embed
      bash-only constructs.
- [ ] The canonical guide documents the first-run bootstrap without the UI: `up --skip-check`,
      log in as the default user, `POST /api/v1/auth/api-keys`, store the key in the keyring
      without printing it, then `check`.
- [ ] The canonical guide keeps the Web UI in a labelled `## Optional: Web UI` section, marked
      unverified.
- [ ] The canonical guide states Python 3.10-3.13; the developer runbook states 3.10-3.14 and
      that `cognee-mcp` supports 3.13 at most.
- [ ] `CLAUDE.md` carries exactly one added fork pointer line (to `FORK-SETUP.md`) under the
      header, and `docs/divergence-register.md` lists `CLAUDE.md` as a hotspot.
- [ ] Windows service and Windows MCP are labelled "documented, unverified" everywhere; no
      document says "supported" or "verified" for Windows.
- [ ] The canonical guide states the current limitations without overstating them: Windows MCP is
      implemented but unverified; FR-0019 upload/orphan coverage is not implemented; FR-0018
      history linking is pending.
- [ ] `docs/guides/cognee-fork-upstream-sync.md` lists the actual remotes and corrects `origin`
      to `git@github-work:US-CHI-EVDN-MSP/sandbox-cognee.git`.
- [ ] The sync guide notes that FR-0018 remains draft and will supersede the one-time link
      workflow; it does not claim the link is complete.
- [ ] `docs/guides/local-macos-securityreview-setup.md` is labeled optional developer setup, uses
      the current branch/`$HOME`, and no longer installs PyPI cognee as if it were the fork.
- [ ] `docs/guides/integrations/README.md` and all five client guides use shared prerequisites,
      `uv run --with keyring`, consistent PowerShell instructions, and “standard MCP tools”
      wording. Windows remains “not verified.”
- [ ] `docs/divergence-register.md` includes FR-0017 through FR-0021, corrects FR-0008 part 1,
      records FR-0015/FR-0016/FR-0019/FR-0020 accurately, and registers `FORK-SETUP.md` plus
      `docs/guides/README.md` as fork-only files.
- [ ] FR-0017, FR-0018, and FR-0019 receive metadata-only corrections; no FR-0017
      `docs/fork-agent-guide.md`, FR-0018 history link, or FR-0019 implementation is fabricated.
- [ ] No upstream documentation file is edited: `README.md`, `docs/minimal-docker-compose.md`,
      `docs/docker-colima-setup.md`, and `cognee-mcp/README.md` remain untouched.

### Verification

- [ ] `uv run pytest cognee/tests/unit/deploy -q` passes.
- [ ] Launcher tests pass from `scripts/cognee-mcp-launch/`.
- [ ] `uv run pytest cognee-mcp/tests/test_api_mode_import_light.py -q` passes from `cognee-mcp/`
      before FR-0016 is marked implemented.
- [ ] `uv run ruff check .` passes.
- [ ] Stale-string checks find no primary-path use of `securityReview`,
      `US-CHI-EVDN-MSP/cognee.git`, `python -m keyring`, `FR-0016 or later`, or the fake image
      digest.
- [ ] If Docker is available, `docker compose config` fails clearly without an image and succeeds
      with a resolved image. If Docker is unavailable, the limitation is recorded rather than
      claimed as passed.
- [ ] Peer review confirms the diff does not silently implement FR-0017, FR-0018, or FR-0019.

---

## Scope

### In scope

- FR-0020 implementation, tests, and documentation.
- FR-0015 implementation, unit tests, and Windows-status documentation.
- Fork-only documentation entry points and docs-index warnings.
- Canonical team guide rewrite with headless-first setup and OS-specific commands.
- Sync guide remote correction and FR-0018 pending note.
- Optional macOS developer runbook correction.
- MCP integration guide consistency and status normalization.
- Divergence register refresh.
- Metadata-only corrections for FR-0016, FR-0017, FR-0018, FR-0019, and FR-0020.
- Verification commands and blocked-environment evidence.

### Out of scope

- Implementing FR-0017's missing `docs/fork-agent-guide.md` or its test.
- Performing FR-0018's history link, GitHub merge-setting changes, branch deletion, or two-remote
  routine.
- Implementing FR-0019 upload filename denial, preflight validation, or orphan-dataset cleanup.
- Publishing, pinning, or building the UI image automatically.
- Editing upstream documentation or resolving upstream documentation conflicts in place.
- Claiming WebUI, Docker, or Windows verification without actual evidence.
- Committing, pushing, or opening a pull request unless the human explicitly asks.

---

## Affected Components

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `distributed/deploy/team/docker-compose.yml` | Modify | Required `COGNEE_IMAGE` interpolation; remove fake digest. |
| `distributed/deploy/team/cognee_team.py` | Modify | `up --image`, precedence, `.env` persistence, `down` fallback. |
| `cognee/tests/unit/deploy/test_team_deployment.py` | Modify | Static Compose contract checks. |
| `cognee/tests/unit/deploy/test_cognee_team_checks.py` | Modify | Image resolution, persistence, failure, and teardown tests. |
| `scripts/cognee-mcp-launch/src/cognee_mcp_launch/__main__.py` | Modify | Platform-specific process hand-over. |
| `cognee/tests/unit/deploy/test_mcp_launcher.py` | New | POSIX and Windows launcher tests, loaded by path with `keyring` stubbed. |
| `CLAUDE.md` | Modify | One-line fork pointer to `FORK-SETUP.md` (exception to the upstream-docs rule). |
| `scripts/cognee-mcp-launch/README.md` | Modify | One-line Windows behavior note. |
| `FORK-SETUP.md` | New | Root fork-only setup pointer and status matrix. |
| `docs/guides/README.md` | New | Fork docs index and upstream-only warnings. |
| `docs/guides/cognee-team-local-deployment.md` | Modify | Canonical headless-first guide; macOS and Windows sections. |
| `docs/guides/cognee-fork-upstream-sync.md` | Modify | Correct remotes; FR-0018 pending note; headless sync default. |
| `docs/guides/local-macos-securityreview-setup.md` | Modify | Reframe as optional developer setup; correct paths/version/install. |
| `docs/guides/integrations/README.md` | Modify | Shared prerequisites and status language. |
| `docs/guides/integrations/claudeCode/cognee-integration-claudeCode.md` | Modify | Windows warning/status; launcher wording. |
| `docs/guides/integrations/copilotCLI/cognee-integration-copilotCLI.md` | Modify | Windows PowerShell/status consistency. |
| `docs/guides/integrations/copilotChat/cognee-integration-copilotChat.md` | Modify | Windows PowerShell/status consistency; canonical VS Code file. |
| `docs/guides/integrations/claudeDesktop/cognee-integration-claudeDesktop.md` | Modify | Windows PowerShell/status consistency. |
| `docs/guides/integrations/kiroCrew/cognee-integration-kiroCrew.md` | Modify | Windows PowerShell/status consistency. |
| `docs/divergence-register.md` | Modify | Refresh work-order rows, hotspots, and fork-only files. |
| `work-orders/feature-request/FR-0015-mcp-launcher-windows-process-handling.md` | Modify | Implementation note and unit-test evidence; Windows QA remains blocked. |
| `work-orders/feature-request/FR-0016-cognee-mcp-api-mode-import-cost.md` | Modify | Status only after the targeted MCP test passes. |
| `work-orders/feature-request/FR-0017-fork-specific-claude-code-guidance.md` | Modify | Metadata-only partial-delivery note. |
| `work-orders/feature-request/FR-0018-unify-fork-git-history-and-two-remote-sync-workflow.md` | Modify | Correct repository name and note that the sync guide reflects planned work. |
| `work-orders/feature-request/FR-0019-strict-ingest-upload-and-orphan-dataset-completeness.md` | Modify | Metadata-only conflict note; no implementation. |
| `work-orders/feature-request/FR-0020-team-deployment-image-fail-fast-and-persistence.md` | Modify | Completion evidence after tests pass. |

Upstream documentation that must remain untouched:

- `README.md`
- `docs/minimal-docker-compose.md`
- `docs/docker-colima-setup.md`
- `cognee-mcp/README.md`

---

## Architecture Notes

- **Compose interpolation.** The team `.env` is both the service `env_file` and Compose's
  interpolation source. Persisting `COGNEE_IMAGE` there makes raw `docker compose` commands
  reproducible. The environment used for `up` must also carry the resolved image so the selected
  value wins over any stale shell state.
- **Image resolution.** Resolution order is `--image` > `COGNEE_IMAGE` environment > existing
  generated `.env` > explicit error. `up` must resolve before writing `.env`; `down` must not be
  blocked by a missing image because it never starts or pulls the service.
- **Process hand-over.** POSIX keeps process replacement with `os.execvpe`. Windows uses
  `subprocess` with inherited stdio and waits for the child, returning its exit code. The binary
  and argument list are unchanged. No new runtime dependency is expected.
- **Windows orphan question.** Whether `cognee-mcp` exits on stdin EOF, or whether a Windows Job
  object is needed, remains unresolved until a real Windows run. Do not add a Job object based on
  speculation; document the open question if it is not tested.
- **Public interface.** `cognee_team.py up` gains `--image`. The launcher command name and options
  stay the same. No MCP tool schema changes.
- **Configuration.** No new configuration key beyond making the existing `COGNEE_IMAGE` real.
- **ADR.** No new ADR is required for these deployment correctness and process-handling fixes.
- **Documentation architecture.** Fork-only entry points point to one canonical guide. Upstream
  installation docs are indexed as references, not rewritten, so upstream merges do not conflict.

---

## Security Considerations

- **Supply chain.** The fake digest becomes an explicit required image. Production use should pin
  a digest; tags are acceptable for local development. The helper must not silently pull or build.
- **Secrets.** `COGNEE_IMAGE` is not sensitive. Keyring-injected secrets must stay runtime-only and
  must never be written to `.env` or printed. The Windows child receives the API key only through
  its environment, never the command line.
- **Process lifetime.** An orphaned Windows `cognee-mcp` retains an API key in its environment.
  `subprocess.run` kills the child when the launcher is interrupted; a hard kill of the launcher
  relies on stdin EOF, which is untested. Exposure is bounded by the reader-key policy (read-only
  key, same user, loopback API). Verification is pending; if stdin EOF does not terminate the
  child, record the gap and do not mark Windows verified.
- **Input and path handling.** This work order does not change strict-ingest path enforcement.
  FR-0019's upload filename and orphan-dataset gaps remain open; documentation must not imply
  they are covered.
- **Network.** No new outbound destination is added. The launcher continues to target the local
  API URL and removes proxy variables for loopback traffic.
- **Documentation safety.** Examples must not print real keys, must not recommend committing
  `.env`, and must not suggest editing upstream docs in place.

---

## Testing Requirements

### Unit tests

- Compose contract: the image is a required interpolation expression and the fake digest is gone.
- Image resolution: `--image` wins; environment wins over `.env`; `.env` wins over error; no
  source raises `TeamDeployError` before Compose runs.
- Persistence: `write_env_file` writes `COGNEE_IMAGE` in stable order and does not write secrets.
- Teardown: `down` succeeds with no image in the environment or `.env`.
- Launcher POSIX: `os.execvpe` is called once with the exact binary, args, and environment.
- Launcher Windows: `subprocess` is used, `os.execvpe` is not called, stdio is inherited, and the
  child's `0`/non-zero return code is returned.
- Launcher errors: missing binary and missing keyring value return `1` with existing messages.
- API URL: explicit URL wins, then `COGNEE_HTTP_PORT`, then port `8000`.
- FR-0016: `cognee-mcp/tests/test_api_mode_import_light.py` passes before status changes.

### Integration tests

- No new automated integration test is required for the Windows path because no Windows CI runner
  exists.
- If Docker is available, render the team Compose file without an image and confirm the explicit
  failure; then render it with `COGNEE_IMAGE` and confirm success.
- Do not simulate Windows success with `os.name` patching alone; unit tests validate code shape,
  not client behavior.

### Manual verification steps

1. From the repository root, run `uv run pytest cognee/tests/unit/deploy -q`.
2. Run the launcher tests from `scripts/cognee-mcp-launch/`.
3. Build the API image with `docker build -t cognee-team:dev .` if Docker is available.
4. Run `docker compose -f distributed/deploy/team/docker-compose.yml config` without
   `COGNEE_IMAGE` or a generated `.env`; expect the explicit requirement message.
5. Run `uv run python distributed/deploy/team/cognee_team.py up --image cognee-team:dev` with
   test sources; confirm `.env` contains `COGNEE_IMAGE=cognee-team:dev`.
6. Verify `/health`, list datasets through the API, and run an MCP `recall` through the launcher.
7. If Docker is unavailable, record the blocked checks and do not mark them passed.
8. If a Windows machine is available, follow the Windows service steps, then run the FR-0015
   manual client checks before changing any Windows MCP status to verified.
9. Run `uv run ruff check .` and the stale-string checks listed in the acceptance criteria.

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| Is a Windows host available for FR-0015 manual QA? | [unresolved] No Windows host or WSL in the planning environment. Keep Windows MCP unverified. |
| Does `cognee-mcp` exit on stdin EOF on Windows, or is a Job object required? | [unresolved] Test on Windows before adding a Job object. |
| Is Docker available for the FR-0020 Compose rendering check? | [unresolved] Docker was unavailable during planning. Use unit/static tests and record the blocked manual check. |
| Should FR-0020 be marked implemented without the Docker check? | [unresolved] Prefer implemented after unit/static tests, with the Docker-only acceptance recorded as blocked. Do not claim the manual check passed. |
| Are FR-0017's `docs/fork-agent-guide.md` and test intentionally still missing? | [unresolved] `.github/copilot-instructions.md` exists from the merged FR-0017 work, but the primary guide and test do not. Leave status draft and add a partial-delivery note. |
| Should FR-0018's one-time link be performed now? | No. FR-0018 remains draft; correct the sync guide's remotes and note the planned replacement. |
| Should FR-0019's upstream-doc edits be reconciled now? | No. Keep FR-0019 draft; its proposed upstream edits conflict with the fork-only docs policy. |
| Can FR-0016 be marked implemented? | Only after `cognee-mcp/tests/test_api_mode_import_light.py` passes in this work session. |
| Which VS Code MCP file is canonical? | Use the integration guide's existing canonical path, but remove contradictory duplicate references. Do not invent a new file. |

---

## Context Handover — Memory Check

Skip: `workstream_action_item_ref` is empty and this work-order is not part of a named MVP
sprint. The work is fully described in this document.

---

## Implementation Handover

This section exists because a different LLM session will implement the work and another session
will review it independently. Do not assume access to the planning conversation.

### Repository state and remotes

- Repository: `/Users/johncastano/Documents/GIT-HOME/OPENSRC/cognee`
- Planning branch: `updateInstructions` at `baccce053`
- `main`, `origin/main`, and `origin/HEAD` are also at `baccce053`
- Working tree before this FR was created: clean
- Actual remotes:
  - `origin` = `git@github-work:US-CHI-EVDN-MSP/sandbox-cognee.git`
  - `origin-fork` = `git@github-personal:gh-jcastano/cognee.git`
  - `upstream` = `https://github.com/topoteretes/cognee.git`, push `DISABLED`
- The sync guide's claim that `origin` is `US-CHI-EVDN-MSP/cognee.git` is wrong.

### Environment limits

- Docker is unavailable. Do not claim Compose rendering or live stack checks passed.
- No WebUI is available. Do not make the UI part of the primary setup or verification path.
- No Windows host and no WSL are available. Do not claim Windows MCP verification.
- macOS shell commands can be run in this workspace when Docker is not required.

### Execution order

1. Create a feature branch from `baccce053`. Suggested name:
   `feat/fr-0022-reconcile-fork-installation-docs`.
2. Implement FR-0020 first and run its unit tests.
3. Implement FR-0015 second and run launcher unit tests.
4. Reconcile docs and add the two fork-only entry points.
5. Refresh the divergence register and FR metadata.
6. Run verification and record blocked evidence explicitly.

### Evidence rules

- Every completed acceptance criterion needs an observable command result or file inspection.
- Use `git diff`, test output, and `rg` output in the completion evidence.
- Keep FR-0015 `status: draft` until the Windows manual criteria have real evidence.
- Update FR-0016 only after its targeted MCP test passes.
- Keep FR-0017, FR-0018, and FR-0019 in metadata-only status. Do not implement them to make the
  register look cleaner.
- Do not commit, push, or open a PR unless the human explicitly asks.

### Known source facts

- `distributed/deploy/team/docker-compose.yml:5` currently contains the fake digest
  `ghcr.io/topoteretes/cognee@sha256:1111...`.
- `distributed/deploy/team/cognee_team.py:60-73` defines the generated `.env` key order and
  excludes `COGNEE_IMAGE`.
- `cognee_team.py:320-381` implements `command_up`; `:383-388` implements `command_down`.
- `scripts/cognee-mcp-launch/src/cognee_mcp_launch/__main__.py:85` calls `os.execvpe`.
- `cognee/tests/unit/deploy/test_team_deployment.py` already parses the Compose YAML.
- `cognee/tests/unit/deploy/test_cognee_team_checks.py` loads `cognee_team.py` by path and stubs
  keyring when needed.
- Root `pyproject.toml` requires Python `>=3.10,<3.15`; `cognee-mcp/pyproject.toml` requires
  `>=3.10,<3.14`.
- `cognee-mcp` depends on PyPI `cognee[postgres-binary,docs,neo4j]>=1.5.0,<2.0.0`; the doc should
  not imply that installing the MCP tool installs the local checkout's cognee core.
- `docs/divergence-register.md` currently stops at FR-0016 and still says FR-0016 is draft.

---

## Delivery Plan (two stacked PRs)

- **PR-A, code:** `docker-compose.yml`, `cognee_team.py`, launcher `__main__.py` and README, the
  three deploy test files, FR-0015 and FR-0020 metadata.
- **PR-B, docs and metadata** (based on PR-A): the canonical guide, `FORK-SETUP.md`,
  `docs/guides/README.md`, sync guide, macOS runbook, integration guides, `CLAUDE.md` pointer,
  divergence register, FR-0016/0017/0018/0019 metadata.
- Review PR-A for process hand-over and image-resolution correctness; review PR-B for
  overstatement (Windows, FR-0018, FR-0019, UI).
- FR-0018 is excluded locally via `.git/info/exclude`; its metadata note does not appear in any PR.

## Peer Review Brief

The reviewer must independently assess whether the implementation reconciles the fork's actual
state rather than merely making the docs internally consistent.

### Review focus

- Does the Compose image requirement fail before contacting a registry, and can no path still
  resolve to the fake digest?
- Does `up --image` persist the resolved value and honor the stated precedence? Does `down`
  remain usable with no image source?
- Does the Windows launcher branch genuinely preserve stdio and return the child's exit code, or
  does it introduce a new orphan/exit behavior? Are the tests mocking the right boundary?
- Are the launcher tests meaningful, or do they only assert calls without verifying the exact
  environment and argument contract?
- Does the canonical guide work headless? Are there any remaining `--with-ui`, `:3000`, or UI
  sign-in requirements in the primary path?
- Are Windows instructions actually PowerShell, with no bash-only `source`, `VAR=value cmd`, or
  `~/` forms?
- Does any doc claim Windows MCP is verified, FR-0019 coverage exists, or FR-0018 history is
  linked? Any such claim is a review failure unless evidence is attached.
- Were upstream docs edited despite the scope decision? They must remain untouched.
- Is the divergence register consistent with the real FR statuses and the actual remote names?
- Are Python-version and PyPI-vs-local-checkout statements correct?

### Reject conditions

- Windows MCP is marked verified without a recorded Windows run and no-orphan check.
- FR-0019 upload/orphan coverage is described as implemented.
- FR-0018 history linking is described as complete without the link commit and merge-base
  evidence.
- The fake image digest remains as a fallback.
- `down` is blocked when `COGNEE_IMAGE` is absent.
- The primary setup still requires the WebUI.
- Upstream `README.md`, `docs/minimal-docker-compose.md`, `docs/docker-colima-setup.md`, or
  `cognee-mcp/README.md` is edited.
- FR-0016 is marked implemented without the targeted MCP test result.
- FR-0017 is marked complete despite the missing `docs/fork-agent-guide.md` and test.

### Expected review artifacts

- `git diff --stat` and the full diff for changed files.
- Test command output for deployment tests, launcher tests, and the targeted FR-0016 test.
- `ruff check` output.
- Stale-string `rg` output.
- Docker evidence or an explicit blocked note.
- Windows evidence or an explicit blocked note.
- A short reconciliation table mapping each acceptance criterion to evidence or a blocked reason.

---

## References

- FR-0007: `work-orders/feature-request/archive/FR-0007-server-side-ingest-path-and-ignore-enforcement.md`
- FR-0008: `work-orders/feature-request/FR-0008-ui-session-address-and-logout-handling.md`
- FR-0015: `work-orders/feature-request/FR-0015-mcp-launcher-windows-process-handling.md`
- FR-0016: `work-orders/feature-request/FR-0016-cognee-mcp-api-mode-import-cost.md`
- FR-0017: `work-orders/feature-request/FR-0017-fork-specific-claude-code-guidance.md`
- FR-0018: `work-orders/feature-request/FR-0018-unify-fork-git-history-and-two-remote-sync-workflow.md`
- FR-0019: `work-orders/feature-request/FR-0019-strict-ingest-upload-and-orphan-dataset-completeness.md`
- FR-0020: `work-orders/feature-request/FR-0020-team-deployment-image-fail-fast-and-persistence.md`
- Canonical guide: `docs/guides/cognee-team-local-deployment.md`
- Sync guide: `docs/guides/cognee-fork-upstream-sync.md`
- Divergence register: `docs/divergence-register.md`
- Team Compose: `distributed/deploy/team/docker-compose.yml`
- Team helper: `distributed/deploy/team/cognee_team.py`
- Launcher: `scripts/cognee-mcp-launch/src/cognee_mcp_launch/__main__.py`
- MCP test report: `work-orders/COGNEE_MCP_TEST_REPORT.md`
- Bug report: `work-orders/bug-report.md`

---

## Reconciliation Log (2026-11-13)

Status: **draft**. Implemented in the working tree on branch
`feat/fr-0022-reconcile-fork-installation-docs` (based on `992a5f8ca`, which already contains this
work order); nothing committed.

### Interview decisions applied

1. `down` (and `check`) use a named teardown placeholder only when no image resolves.
2. Launcher tests live in `cognee/tests/unit/deploy/test_mcp_launcher.py`.
3. `_is_windows()` seam instead of patching `os.name`.
4. Python: canonical guide 3.10-3.13; developer runbook 3.10-3.14 plus the `cognee-mcp` cap.
5. Windows service and MCP are "documented, unverified".
6. First-run bootstrap is documented only; `mint-key` subcommand is a follow-up FR.
7. FR-0020 stays `draft` (Docker criterion blocked).
8. Two stacked PRs (see Delivery Plan).
9. Plain `subprocess.run`, no Job object; orphan wording softened.
10. `CLAUDE.md` pointer line, registered as a hotspot.
11. Web UI kept as `## Optional: Web UI`, unverified.

### Evidence

- `uv run pytest cognee/tests/unit/deploy -q` -> 96 passed.
- `uv run pytest tests/test_api_mode_import_light.py -q` from `cognee-mcp/` -> 8 passed (FR-0016
  marked implemented).
- `ruff check` and `ruff format --check` clean on `cognee_team.py`, the launcher and
  `cognee/tests/unit/deploy`.
- Stale-string scan: no `securityReview`, `FR-0016 or later`, fake digest or bare
  `python -m keyring` in fork docs; the one `US-CHI-EVDN-MSP/cognee.git` match is the sentence
  saying that URL is wrong.
- `git diff --name-only` for `README.md`, `docs/minimal-docker-compose.md`,
  `docs/docker-colima-setup.md`, `cognee-mcp/README.md` -> none changed.
- Canonical guide: no `--with-ui` or `:3000` outside the Optional section.

### Blocked or open

- Docker: `docker compose config` with and without `COGNEE_IMAGE` not run (FR-0020 AC#1).
- Windows: service, launcher client behavior, and no-orphan check not run (FR-0015).
- First-run bootstrap commands are checked against router code, not executed.
- `/api/v1/settings` acceptance of a reader key (for `check`) is unverified.
- The integration guides still carry pre-existing ProjectMeta references (about 30 at HEAD).
- The `mint-key` subcommand follow-up is filed as
  `work-orders/feature-request/FR-0023-team-helper-mint-key-subcommand.md` (draft).
