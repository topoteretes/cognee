---
name: FR-0016-cognee-mcp-api-mode-import-cost
primary: cognee-mcp/src/server.py
tests: cognee-mcp/tests/test_api_mode_import_light.py
skills: cognee-server
status: implemented
priority:
sprint:
assignee:
completed_on: 2026-11-13
completion_evidence: "Code was already in main; all acceptance criteria were checked earlier. Re-verified 2026-11-13 from cognee-mcp/: uv run pytest tests/test_api_mode_import_light.py -q -> 8 passed in 12.09s."
workstream_action_item_ref:
---

# Feature Request: Start `cognee-mcp` in API mode without importing the `cognee` SDK

**ID:** FR-0016
**Status:** Draft
**Priority:**
**Raised by:** John Castano
**Date:** 2026-10-08
**Target milestone:**
**Sprint:**
**Assignee:**

---

## Problem

Claude Desktop cancels an MCP server that has not answered `initialize` within 60 seconds. It
sends `notifications/cancelled` at exactly 60 s and shuts the server down. The server then stays
unavailable for that app session.

`cognee-mcp-launch` runs `cognee-mcp` in API mode, where it only forwards HTTP calls to the team
service. It still imports the whole `cognee` SDK at start-up. Any `from cognee.<x> import ...`
runs `cognee/__init__.py`, which loads the V1 and V2 APIs, loaders, databases and models. The
top-level imports that trigger it:

- `cognee-mcp/src/server.py:23` (`JSONEncoder`), `:26` (remediation hints), `:34-35` (logging,
  `log_usage`).
- `cognee-mcp/src/cognee_client.py:24` (`get_logger`).
- `cognee-mcp/src/tool_registry.py:20` (`log_usage`).
- `cognee-mcp/src/server.py:969`, inside `main()` (`set_operation_origin`).

Measured on macOS (Apple silicon), 2026-10-08:

| Measurement | Result |
| --- | --- |
| Claude Desktop, `initialize` to reply, 2026-10-08 | 40.3 s |
| Claude Desktop, 2026-10-07 | more than 60 s; cancelled, server unavailable |
| `cognee-mcp-launch` from a script, cold file cache | 33.9 s |
| Same, warm file cache (2 runs) | 5.3 s, 5.3 s |
| `import cognee`, warm (`-X importtime`) | 4.3 s |
| `import fastmcp, uvicorn, httpx, starlette, mcp`, warm | 0.5 s |

Warm, the `cognee` import is about 90% of start-up. The largest branch is
`cognee.api.v1.remember` and the loaders under `cognee.infrastructure.loaders` (3.4 s). Cold, the
same import reads many more files from disk, which is the 34 to 60+ s case that Claude Desktop
hits at app launch.

Who is affected: every Claude Desktop user of the team service. Claude Code and Copilot Chat have
their own, longer limits, but pay the same cost on every new session.

---

## Proposed Solution

Decide the mode before any `cognee` import, and keep API mode free of `cognee`.

1. New `cognee-mcp/src/_mode.py`: `api_mode_requested(argv, environ)` parses `--api-url` with
   `argparse.parse_known_args`, defaulting to `COGNEE_BASE_URL`, the same as `server.py`.
   `API_MODE` is computed once at import. `--serve-url` without `--api-url` stays direct, because
   that path calls `cognee.serve`.
2. New `cognee-mcp/src/_deps.py`: one place for the symbols listed above. In direct mode it
   re-exports the real `cognee` objects, so behaviour is unchanged. In API mode it gives:
   - stdlib `logging` to stderr for `get_logger` and `setup_logging` (stdout is the JSON-RPC
     channel);
   - `get_log_file_location()` returning `None`;
   - a pass-through `log_usage`. The real one is a no-op by default (`usage_logging: bool = False`
     in `cognee/infrastructure/databases/cache/config.py`);
   - the existing remediation fallback (`server.py:27-31`).
3. Move the `JSONEncoder` import into the direct-mode code that uses it. Skip
   `set_operation_origin` in API mode, because the remote API records the origin.

---

## User Stories

- As a **Claude Desktop user**, I want **`cognee` to start well inside the 60-second limit** so
  that **it is available every time I open the app**.
- As a **developer using direct mode**, I want **no change in direct-mode behaviour or logs** so
  that **local experiments keep working**.
- As a **maintainer**, I want **a test that fails if API mode imports `cognee` again** so that
  **the gain does not silently regress**.

---

## Acceptance Criteria

- [x] With `--api-url` set, importing `src.server` leaves no `cognee` or `cognee.*` module in
      `sys.modules` (subprocess test).
- [x] Without `--api-url`, importing `src.server` loads `cognee.shared.logging_utils`, as today
      (subprocess test).
- [x] `api_mode_requested` is unit-tested for `--api-url X`, `--api-url=X`, `COGNEE_BASE_URL`,
      no URL, and `--serve-url` only.
- [x] `cognee-mcp-launch` answers `initialize` faster than the baselines above, cold and warm,
      measured with the same script. Results recorded in this FR. Warm measured. Cold test
      waived by John Castano on 2026-10-08 as not needed.
- [x] Claude Desktop connects, and a `recall` with `search_type` `CHUNKS` returns results.
      The `initialize`-to-reply gap from `mcp-server-cognee.log` is recorded here. Verified
      2026-10-08 by John Castano: 1.29 s after quitting and reopening the app, `recall`
      answered in the chat.
- [x] `cognee-mcp/tests` results match or beat the baseline: 192 passed, 3 failed. The 3
      failures are in `test_entrypoint_args.py` and predate this FR. After: 200 passed, the
      same 3 failed.
- [x] `ruff check` and `ruff format` are clean on changed files.
- [x] Both client guides show the new start-up numbers.

---

## Results (2026-10-08, macOS, implemented in the fork)

| Measurement | Before | After |
| --- | --- | --- |
| `initialize` reply, cold file cache | 33.9 s | Not measured. Waived by John Castano on 2026-10-08 as not needed |
| `initialize` reply, first start after reinstall | n/a | 10.8 s, then 4.7 s (bytecode being rebuilt) |
| `initialize` reply, warm (3 runs) | 5.3 s | 0.8 s, 1.0 s, 1.0 s |
| `import src.server` in API mode | 4.3 s for `cognee` alone | 0.76 s, 0 `cognee` modules loaded |
| `recall` (`CHUNKS`) through the installed launcher | works | works: 4 tools listed, result returned, no error |
| Claude Desktop, `initialize` to reply (`mcp-server-cognee.log`) | 40.3 s; more than 60 s and cancelled on 2026-10-07 | 1.29 s (19:10:04.517 to 19:10:05.802 UTC) after quit at 19:09:48 and reopen at 19:10:02; an earlier restart gave 0.98 s. Files were already cached, so both are warm |
| Claude Desktop, chat `recall` (`CHUNKS`) | n/a | answered; tool call to reply 1.9 s |

Nothing open. The cold-cache test was waived (see the first criterion).

Deviation from the first plan: `JSONEncoder` is used by `recall` in both modes, so it is not only
a direct-mode import. In API mode `_deps` supplies the standard `json.JSONEncoder`, because API
results come from `response.json()`. The background `remember` message now names the log file
only when one exists.

---

## Scope

### In scope

- Top-level `cognee` imports in `cognee-mcp/src/server.py`, `cognee_client.py` and
  `tool_registry.py`.
- New `_mode.py`, `_deps.py` and their tests.
- Start-up numbers in the Claude Code and Claude Desktop guides.

### Out of scope

- Core `cognee` (`cognee/__init__.py`). `cognee-mcp` installs `cognee` from PyPI, so a core change
  would not reach the installed tool.
- `cognee` imports already inside direct-mode branches (`cognee_client.py:123,395,448`,
  `server.py:863`).
- The launcher (`scripts/cognee-mcp-launch`). Its Windows issue is FR-0015.

---

## Affected Components

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `cognee-mcp/src/_mode.py` | New | Mode detection before imports |
| `cognee-mcp/src/_deps.py` | New | Real or light symbols by mode |
| `cognee-mcp/src/server.py` | Modify | Imports at `:23-35`, `JSONEncoder` use at `:611`, `main()` at `:969` |
| `cognee-mcp/src/cognee_client.py` | Modify | Logger import at `:24` |
| `cognee-mcp/src/tool_registry.py` | Modify | `log_usage` import at `:20` |
| `cognee-mcp/tests/test_api_mode_import_light.py` | New | Regression guard and mode tests |
| `docs/guides/integrations/claudeDesktop/cognee-integration-claudeDesktop.md` | Modify | Step 5 and troubleshooting numbers |
| `docs/guides/integrations/claudeCode/cognee-integration-claudeCode.md` | Modify | Troubleshooting numbers |

---

## Architecture Notes

- **Data flow:** unchanged. API mode still sends every tool call to the service over HTTP.
- **New dependency:** none.
- **Config or environment:** no new key. Mode comes from the existing `--api-url` and
  `COGNEE_BASE_URL`.
- **Logging:** in API mode, `cognee-mcp` no longer writes its own log file under
  `~/.cognee/logs/`. Its stderr still reaches the client's MCP log. The service keeps its own
  logs.
- **ADR:** none. ADR-0027 (ProjectMeta) design is unchanged.

---

## Security Considerations

- Less code runs in the client process: no local database engines, loaders or model code are
  imported in API mode.
- The API key handling is unchanged. It still arrives only through the environment, and is never
  logged.
- The stdlib logger must write to stderr only. Anything on stdout corrupts the JSON-RPC stream.

---

## Testing Requirements

### Unit tests

- Mode detection cases listed in the acceptance criteria.
- Subprocess import tests for API mode (no `cognee`) and direct mode (`cognee` loaded).

### Integration tests

- None automated. CI for the fork is disabled.

### Manual verification steps

1. Run the timing script 3 times against the installed launcher before the change. Record the
   result (done: table above).
2. `uv tool install --reinstall ./cognee-mcp`.
3. Run the timing script 3 times again. Record the result here.
4. Quit and reopen Claude Desktop. Record the `initialize`-to-reply gap from
   `~/Library/Logs/Claude/mcp-server-cognee.log`, and run a `recall` with `CHUNKS`.

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| How fast is a cold start after the change? | [resolved] Not measured; waived by John Castano on 2026-10-08 |
| Does Claude Desktop have a setting for the 60-second limit? | [unresolved] None found |
| Should the same split go upstream to topoteretes/cognee? | [unresolved] Human decision after this lands in the fork |

---

## Context Handover — Memory Check

Skip: `workstream_action_item_ref` is empty and this work-order is not part of a named MVP sprint.

---

## References

- Claude Desktop guide: `docs/guides/integrations/claudeDesktop/cognee-integration-claudeDesktop.md`.
- Claude Code guide: `docs/guides/integrations/claudeCode/cognee-integration-claudeCode.md`.
- [FR-0015](FR-0015-mcp-launcher-windows-process-handling.md): launcher on Windows.
- ProjectMeta `docs/adr/0027-adr-cognee-vendor-mcp-exception.md`.
