---
name: FR-0015-mcp-launcher-windows-process-handling
primary: scripts/cognee-mcp-launch/src/cognee_mcp_launch/__main__.py
tests: cognee/tests/unit/deploy/test_mcp_launcher.py
skills: cognee-server
status: draft
priority:
sprint:
assignee:
completed_on:
completion_evidence:
workstream_action_item_ref:
---

# Feature Request: Make `cognee-mcp-launch` keep its stdio session alive on Windows

**ID:** FR-0015
**Status:** Draft
**Priority:**
**Raised by:** John Castano
**Date:** 2026-10-08
**Target milestone:**
**Sprint:**
**Assignee:**

---

## Problem

`cognee-mcp-launch` is the only supported way for MCP clients (Claude Code, VS Code Copilot Chat, Claude Desktop) to reach the team Cognee service. It reads the API key from the OS keyring, then hands over to `cognee-mcp` with `os.execvpe` (`scripts/cognee-mcp-launch/src/cognee_mcp_launch/__main__.py:85`).

On macOS and Linux, `execvpe` replaces the launcher process. The MCP client keeps one process with the same PID and the same stdio pipes. This was verified on macOS on 2026-10-08: Claude Code in VS Code connected and `recall` returned results.

On Windows, Python's `exec*` functions do not replace the process. The C runtime starts `cognee-mcp` as a new process and the launcher exits immediately (CPython issue bpo-19124; the Python team's advice is "don't use exec on Windows", use `subprocess`). An MCP client that launched the launcher then sees its child exit. It will most likely treat the server as stopped, even though an orphaned `cognee-mcp` may still be running with the inherited pipes.

What is known and not known:

- **Known:** the launcher uses `os.execvpe` on every platform. No platform branch exists.
- **Known:** Windows `exec` semantics as described above (Python bug tracker).
- **Not known:** what each client actually does on Windows. Nobody has run the launcher on Windows. Rollout step 12 (Windows QA, ProjectMeta `cognee-rollout-sequence.md`) has not started.
- **Not known:** whether uv's Windows `.exe` trampoline for `cognee-mcp-launch` changes the outcome. The trampoline waits for its Python child, but that child is the launcher, which exits.

Who is affected: every Windows colleague who follows the team guide or the new client guide `docs/guides/integrations/claudeCode/cognee-integration-claudeCode.md`. That guide marks Windows "Not verified" and links the symptom to this FR.

Cost of not doing this: the documented client setup probably fails on Windows with no clear error, and an orphaned `cognee-mcp` process may stay running per attempt.

---

## Proposed Solution

Keep `os.execvpe` on POSIX, where it is correct and verified. On Windows, run `cognee-mcp` as a child with `subprocess`, inherit stdin, stdout and stderr, wait for it, and exit with its return code. The launcher then stays alive for as long as the server runs, so the client's process and pipes match what it started.

The child must not outlive the launcher. If the client closes the pipes or kills the launcher, `cognee-mcp` must stop too. Options for the implementer: rely on `cognee-mcp` exiting on stdin EOF (verify), or place the child in a Windows Job object with kill-on-close. Choose after a Windows test, and record the reason.

First reproduce on Windows with the current launcher, and record what Claude Code (VS Code) shows. If the reproduction shows no failure, record that and close this FR with the evidence instead of changing the code.

---

## User Stories

- As a **Windows developer**, I want **Claude Code in VS Code to stay connected to the team Cognee service** so that **I can use `recall` like macOS colleagues**.
- As a **stack operator**, I want **no orphaned `cognee-mcp` processes after a client closes** so that **repeated sessions do not pile up background processes**.
- As a **maintainer**, I want **the macOS and Linux behaviour unchanged** so that **the verified setup does not regress**.

---

## Acceptance Criteria

- [ ] A Windows reproduction with the current launcher is recorded in this FR under "Windows reproduction": Windows version, client and version, what the client showed, and whether a `cognee-mcp` process remained afterwards.
- [x] On POSIX, `main()` still calls `os.execvpe` with the same arguments and environment as today (unit test with `os.execvpe` patched).
- [x] On Windows (`os.name == "nt"`, patched in unit tests), `main()` starts `cognee-mcp` with `subprocess` and the same arguments and environment. It passes stdio through, waits, and returns the child's exit code.
- [ ] On Windows, after the client closes the session, no `cognee-mcp` process started by the launcher remains (checked with `Get-Process cognee-mcp` or Task Manager).
- [ ] On a Windows machine, Steps 1 to 6 of `docs/guides/integrations/claudeCode/cognee-integration-claudeCode.md` pass: `claude mcp get cognee` shows `Connected` and `recall` with `search_type` `CHUNKS` returns results or the "warming up" message.
- [ ] The Windows section of that guide is updated with the tested result: the status table shows the date and versions, and the warning and the "connects, then drops" troubleshooting row are removed or corrected.
- [x] The existing error paths are unchanged on both platforms: missing `cognee-mcp` prints `cognee-mcp is not installed or not on PATH.` and returns 1; a missing key prints the keyring message and returns 1.
- [x] `ruff check` and `ruff format` are clean on changed files, and the new unit tests pass.

---

## Scope

### In scope

- The hand-over from the launcher to `cognee-mcp` on Windows.
- Unit tests for the launcher (none exist today).
- One Windows run of the Claude Code client guide, and the guide update.

### Out of scope

- `cognee_team.py` and the Docker stack on Windows (separate Windows QA, rollout step 12).
- Windows guides for other clients (Copilot Chat, Claude Desktop, Kiro Crew).
- Changes to `cognee-mcp` itself, unless the stdin-EOF check shows it does not exit on EOF (then raise a separate FR).
- Keyring behaviour beyond confirming the key is read from Windows Credential Manager.

---

## Affected Components

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `scripts/cognee-mcp-launch/src/cognee_mcp_launch/__main__.py` | Modify | `main()` (`:46-86`); the `os.execvpe` call at `:85`. Add a Windows branch |
| `scripts/cognee-mcp-launch/tests/test_launcher.py` | New | No launcher tests exist (searched `cognee/tests`, `distributed`, `scripts` on 2026-10-08) |
| `scripts/cognee-mcp-launch/pyproject.toml` | Modify (maybe) | Only if a test dependency or a Windows-only dependency is needed. Prefer the standard library |
| `scripts/cognee-mcp-launch/README.md` | Modify | One line on Windows behaviour |
| `docs/guides/integrations/claudeCode/cognee-integration-claudeCode.md` | Modify | Windows status table, warning and troubleshooting row |

---

## Architecture Notes

- **Data flow:** unchanged. The same binary, arguments and environment; only how the process is started on Windows changes.
- **New dependency:** none expected. `subprocess` is standard. A Job object can be created with `ctypes` if needed. [TBD — decide after the Windows test whether a Job object is required]
- **Config or environment:** no new key.
- **Public interface:** none. The command name and options stay the same.
- **Signals and exit codes:** on Windows, the launcher must return the child's exit code, so a client sees the real result. Ctrl+C or a client kill should stop both processes.
- **ADR:** none expected. ADR-0027 (ProjectMeta) requires stdio MCP through this launcher; this FR keeps that design.

---

## Security Considerations

- The launcher handles the API key. It must keep passing the key through the child's environment only. It must never place the key on the command line, where other local users can read process arguments, and it must never log it.
- No user-supplied input reaches the command line. Arguments are fixed, and the API URL comes from `COGNEE_MCP_API_URL` or `COGNEE_HTTP_PORT`, as today.
- The proxy-variable removal and `TELEMETRY_DISABLED=1` must apply to the Windows child exactly as on POSIX.
- An orphaned `cognee-mcp` holds a valid key in its environment. Preventing orphans is a security goal, not only tidiness.
- No new network destination. No new dependency, unless the implementer adds one and justifies it.

---

## Testing Requirements

### Unit tests

- POSIX path: with `os.name` as `posix`, `os.execvpe` is called once with `[binary, "--transport", "stdio", "--tool-mode", "all", "--api-url", <url>]`, and the environment contains `COGNEE_API_AUTH_SCHEME=x-api-key`, `COGNEE_API_KEY`, `TELEMETRY_DISABLED=1`, `COGNEE_ENV_FILE`, and no proxy variables.
- Windows path: with `os.name` patched to `nt`, `subprocess` is called with the same arguments and environment, `os.execvpe` is not called, and `main()` returns the child's exit code (test 0 and a non-zero code).
- `cognee-mcp` missing on PATH returns 1 with the existing message, on both paths.
- Keyring returns nothing: returns 1 with the existing message, on both paths. Use a fake keyring; never a real key.
- `build_api_url()`: `COGNEE_MCP_API_URL` wins; otherwise `COGNEE_HTTP_PORT`; otherwise port 8000.

### Integration tests

- None automated. CI for the fork is disabled, and no Windows runner exists. [TBD — add a Windows CI job if the fork ever enables Actions]

### Manual verification steps

1. On Windows, before changing code, follow Steps 1 to 6 of the Claude Code client guide with the current launcher. Record what the client shows and whether `Get-Process cognee-mcp` lists a process after closing VS Code.
2. Install the changed launcher with `uv tool install --reinstall .\scripts\cognee-mcp-launch`.
3. Repeat Steps 1 to 6. Expect `Connected` and a working `recall`.
4. Close VS Code. Run `Get-Process cognee-mcp`. Expect no process started by this session.
5. On macOS, repeat Step 6 of the guide. Expect the same result as before the change.
6. Record the results in this FR and update the guide's Windows section.

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| Does the current launcher actually fail in Claude Code on Windows? | [unresolved] Likely, given bpo-19124, but not observed. Reproduce first |
| Does `cognee-mcp` exit on stdin EOF, so a closed client ends it without a Job object? | [unresolved] Test on Windows |
| Does uv's `.exe` trampoline change the behaviour? | [unresolved] Probably not; the launcher process itself still exits |
| Do VS Code Copilot Chat and Claude Desktop on Windows behave the same as Claude Code? | [unresolved] Out of scope to fix here; note the result if tested |
| Is anyone on the team on Windows today? | [unresolved] Human to confirm; sets urgency |

---

## Context Handover — Memory Check

Skip: `workstream_action_item_ref` is empty and this work-order is not part of a named MVP sprint.

---

## Implementation note (FR-0022, 2026-11-13)

Status stays `draft`: the Windows criteria need a real Windows run.

- Landed: `_is_windows()` seam and a Windows branch in `cognee_mcp_launch/__main__.py` that runs
  `cognee-mcp` with `subprocess.run(args, env=launch_env, check=False)` (inherited stdio) and
  returns the child's exit code. POSIX still calls `os.execvpe` once. `subprocess.run` kills the
  child if the launcher is interrupted; a hard kill of the launcher is the untested gap.
- Tests live in `cognee/tests/unit/deploy/test_mcp_launcher.py` (not `scripts/.../tests/`) so the
  root pytest run collects them. Tests patch `_is_windows`, not `os.name`, because patching
  `os.name` to `"nt"` breaks `pathlib` on POSIX. Evidence: `uv run pytest cognee/tests/unit/deploy -q` -> 96 passed.
- Still open (unchecked above): Windows reproduction, no-orphan check after the client closes,
  Steps 1 to 6 of the Claude Code guide on Windows, and the guide status table update.
- Open question carried over: whether `cognee-mcp` exits on stdin EOF on Windows, or a Job object is
  needed. No Job object was added without a Windows run.

## References

- Launcher source: `scripts/cognee-mcp-launch/src/cognee_mcp_launch/__main__.py:46-86`.
- Python issue bpo-19124, "os.execv executes in background on Windows": https://bugs.python.org/msg198599
- Client guide: `docs/guides/integrations/claudeCode/cognee-integration-claudeCode.md` (Windows section).
- Team guide: `docs/guides/cognee-team-local-deployment.md`.
- ProjectMeta: `work-orders/feature-request/cognee-rollout-sequence.md` (step 12, Windows QA) and `docs/adr/0027-adr-cognee-vendor-mcp-exception.md`.
- [FR-0004](FR-0004-projectmeta-local-service-compose-launcher-and-runbook.md): delivered the launcher.
