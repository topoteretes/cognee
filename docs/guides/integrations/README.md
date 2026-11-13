# Cognee client integrations

One folder per client. Each folder holds one guide and an `images/` subfolder for its
screenshots.

| Client | Guide | Status |
| --- | --- | --- |
| Claude Code (VS Code extension and terminal) | [claudeCode/cognee-integration-claudeCode.md](claudeCode/cognee-integration-claudeCode.md) | macOS verified (both), Windows implemented, not verified |
| GitHub Copilot CLI (terminal) | [copilotCLI/cognee-integration-copilotCLI.md](copilotCLI/cognee-integration-copilotCLI.md) | macOS verified, Windows implemented, not verified |
| GitHub Copilot Chat (VS Code) | [copilotChat/cognee-integration-copilotChat.md](copilotChat/cognee-integration-copilotChat.md) | macOS verified, Windows implemented, not verified |
| Claude Desktop | [claudeDesktop/cognee-integration-claudeDesktop.md](claudeDesktop/cognee-integration-claudeDesktop.md) | macOS verified, Windows implemented, not verified |
| Kiro Crew | [kiroCrew/cognee-integration-kiroCrew.md](kiroCrew/cognee-integration-kiroCrew.md) | macOS verified, Windows implemented, not verified |

Every guide connects to the same team service through `cognee-mcp-launch`. Setting up the service
itself is in [cognee-team-local-deployment.md](../cognee-team-local-deployment.md): its `## macOS`
and `## Windows` sections cover the service, and the Windows section is documented but not
verified.

Every guide gives the client the same four standard Cognee MCP tools (`recall`, `remember`,
`forget`, `cognify_status`).

## Shared prerequisites

Every guide assumes these. Each guide's "Before you start" lists only what is specific to its
client.

1. **The team service is running and healthy**, set up from
   [cognee-team-local-deployment.md](../cognee-team-local-deployment.md).
   `http://127.0.0.1:8000/health` shows a healthy response. The service does not need the Web UI.
2. **A reader API key in the OS keyring** under service `cognee-team`, item `COGNEE_API_KEY`. Use
   a reader key, not the owner (write) key. See
   [Read-only keys for MCP clients](../cognee-team-local-deployment.md#read-only-keys-for-mcp-clients).
   Store it with:

   ```text
   uv run --with keyring python -m keyring set cognee-team COGNEE_API_KEY
   ```

   The command prompts for the key. Do not put the key on the command line, in a file, or in a
   chat. Use `uv run --with keyring`, not a bare `python -m keyring`: your system Python may not
   have `keyring`.
3. **`uv` and this fork checked out locally.**
4. **The two command-line tools, installed from the fork:**
   - `cognee-mcp`, on **Python 3.13 or older** (`uv tool install --python 3.13 ./cognee-mcp`).
     `cognee-mcp` supports Python `>=3.10,<3.14`, although the repository root supports 3.14.
     It installs `cognee` core from PyPI, not from your local checkout, so changes to the fork's
     `cognee/` package do not reach it. The service runs the checkout's code in Docker.
   - `cognee-mcp-launch` (`uv tool install ./scripts/cognee-mcp-launch`), which reads the key from
     the keyring and runs `cognee-mcp` against `127.0.0.1:8000`.

   Each guide's Step 1 gives the exact commands for macOS and for Windows.

## Windows status

Windows is **implemented, not verified** in every guide. On Windows the launcher runs
`cognee-mcp` as a child process with inherited stdio, waits for it, and returns its exit code,
because `os.execvpe` cannot keep a stdio session alive there (FR-0015, still draft). On macOS and
Linux it still hands the process over with `os.execvpe`.

Not yet checked on a real Windows host: whether each client keeps the session connected, and
whether `cognee-mcp` exits when the client closes stdin or is killed. A leftover `cognee-mcp`
process keeps the API key in its environment. After you close a client, check:

```powershell
Get-Process cognee-mcp
```

Expected: no output. Stop a leftover process with:

```powershell
Get-Process cognee-mcp | Stop-Process
```

Use PowerShell forms in every Windows step (`$env:USERPROFILE`, `$env:APPDATA`, `.\path`), not
bash or `cmd` forms.

## Guide template

Keep this section order in every guide:

1. Title, one-paragraph purpose, and a status table (macOS and Windows, date verified).
2. How it connects: a short diagram.
3. Before you start: prerequisites shared by both operating systems.
4. `## macOS`: numbered steps, then a troubleshooting table.
5. `## Windows`: the same numbered steps, then a troubleshooting table. Do not mix the two
   operating systems in one step.
6. Using it.
7. After you change the fork.
8. Remove the integration.
9. References.

Rules:

- Mark an operating system "Not verified" until someone has run the steps on it. Windows is
  "Implemented, not verified" until a real Windows run, including the no-orphan check above, is
  recorded.
- Each step has one action and an expected result.
- End every step and troubleshooting heading with its OS, for example
  `### Step 1. Install the tools (macOS)`, so headings and their links stay unique.
- Never show a real key. Keys go in the OS keyring only.
- Screenshots go in the guide's `images/` folder, named `<os>-<step>-<topic>.png`, and are
  referenced as `images/<name>.png`. Until a screenshot exists, leave an HTML comment
  placeholder where it belongs.
