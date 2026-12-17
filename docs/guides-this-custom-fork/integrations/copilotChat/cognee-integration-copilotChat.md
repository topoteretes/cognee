# Connect GitHub Copilot Chat in VS Code to the team Cognee service

This guide connects GitHub Copilot Chat in VS Code to the local team Cognee service run from this
fork. When you finish, Copilot Chat in **Agent** mode can call the four standard Cognee MCP tools:
`recall`, `remember`, `forget` and `cognify_status`.

| | macOS | Windows |
| --- | --- | --- |
| Status | Verified 2026-10-08 (VS Code 1.133.0, in ProjectMeta with option A, Agent mode) | **Implemented, not verified.** See the note in the Windows section |

## How it connects

```text
VS Code ─ Copilot Chat (Agent mode)
            └─ starts cognee-mcp-launch (stdio, on the first request that needs it)
                 ├─ reads COGNEE_API_KEY from the OS keyring
                 └─ runs cognee-mcp ──HTTP──> 127.0.0.1:8000 (Docker: cognee-team)
```

The MCP server runs on your machine, not in Docker. It holds no data. It forwards each tool call
to the API container with your API key.

Two things decide whether Copilot Chat can use `cognee`:

- **The chat mode must be Agent.** Ask mode does not call MCP tools. In Ask mode Copilot answers
  that the `cognee` tool "isn't available", even when the server runs.
- **`.vscode/mcp.json` is the VS Code file this guide uses.** VS Code also reads a root
  `.mcp.json` (the file Claude Code and Copilot CLI use) and lists a server from each. Where both
  files register `cognee`, it appears twice: keep the `.vscode/mcp.json` entry and disable the
  other (Step 5). Do not create a new config file.

## Before you start

You need these, on either operating system:

1. **The team service is running and healthy.** Follow
   [cognee-team-local-deployment.md](../../cognee-team-local-deployment.md). Opening
   `http://127.0.0.1:8000/health` in a browser should show a healthy response.
2. **A reader API key.** Ask the stack owner for one, or mint one with the steps in
   [Read-only keys for MCP clients](../../cognee-team-local-deployment.md#read-only-keys-for-mcp-clients).
   Do not use the owner (write) key here.
3. **VS Code** with GitHub Copilot Chat, signed in with the GitHub account that holds your
   Copilot Enterprise seat.
4. **`uv`** installed.
5. **This fork checked out locally.**

The service, key, Python-version and tool prerequisites are shared by every client. They are
listed in [Shared prerequisites](../README.md#shared-prerequisites) and are not repeated
here.

If you already set up another client, such as
[Claude Code](../claudeCode/cognee-integration-claudeCode.md), Steps 1 and 2 are done. All
clients use the same tools and the same keyring entry.

Do not register `cognee` with `"type": "http"`, or with `uv run ... cognee-mcp`. Both run a
separate local database and bypass the service and the API key. Do not put the key in an `env`
block: it would be stored in plain text in the config file.

---

## macOS

### Step 1. Install the two command-line tools (macOS)

From the fork's root folder:

```bash
uv tool install --python 3.13 ./cognee-mcp
uv tool install ./scripts/cognee-mcp-launch
```

`--python 3.13` is needed because `cognee-mcp` supports Python 3.10 to 3.13 only. It
installs `cognee` core from PyPI, not from this checkout.

Both land in `~/.local/bin`. Check:

```bash
which cognee-mcp cognee-mcp-launch
```

Expected: two paths under `/Users/<you>/.local/bin/`. If none print, run `uv tool update-shell`
and open a new terminal.

### Step 2. Store the API key in the Keychain (macOS)

```bash
uv run --with keyring python -m keyring set cognee-team COGNEE_API_KEY
```

Paste the reader key at the hidden prompt and press Return. Never put the key in a file, a
command line, or a chat.

### Step 3. Register the server with VS Code (macOS)

Pick one.

**A. Working inside ProjectMeta.** Do not add anything. ProjectMeta's `.vscode/mcp.json`
already registers `cognee`:

```json
"cognee": { "type": "stdio", "command": "cognee-mcp-launch", "args": [] }
```

**B. Working in any other folder.** Register the server in your VS Code user profile. This is
not tested yet:

```bash
code --add-mcp '{"name":"cognee","command":"cognee-mcp-launch","args":[]}'
```

### Step 4. Restart VS Code (macOS)

Quit VS Code fully (Cmd+Q) and reopen it, so it picks up the `PATH` from Step 1.

### Step 5. Keep one `cognee` and switch to Agent mode (macOS)

1. Open the Command Palette (Cmd+Shift+P) and run **MCP: List Servers**.
2. If both files register `cognee`, you see two entries: one from `.vscode/mcp.json`, one from
   `.mcp.json`. Keep the `.vscode/mcp.json` entry. Choose the `.mcp.json` entry and **Disable** it. Both run
   the same command, so this only avoids a second process.
3. In the Chat view, set the mode selector at the bottom left of the chat box to **Agent**.
4. Open the tools picker (the icon beside the model selector) and check that the `cognee` tools
   are ticked.

You do not need to start the server by hand. In Agent mode, Copilot Chat starts it on the first
request that needs it.

If macOS asks for Keychain access the first time the launcher reads the key, choose
**Always Allow**. You will not see the prompt if you already allowed it for another client.

<!-- screenshot: images/macos-05-agent-mode.png -->

### Step 6. Verify (macOS)

1. In Agent mode, ask:

   ```text
   Use the cognee recall tool with search_type CHUNKS to search for "cognee team deployment".
   ```

2. Approve the tool call if Copilot asks.
3. Expected: the chat shows **Ran `recall` – cognee (MCP Server)** and a summary of the
   results. The chunks need not be about the query. Any result from a dataset proves the
   connection works. An empty graph returns a "Memory is still warming up" message, which also
   proves it.

<!-- screenshot: images/macos-06-recall-result.png -->

Optional check: in **MCP: List Servers**, choose `cognee`, then **Show Output**. Expected lines:
`Cognee client initialized in API mode: http://127.0.0.1:8000` and `Discovered 4 tools`.

### Troubleshooting (macOS)

| Symptom | Cause | Fix |
| --- | --- | --- |
| Copilot says the `cognee` recall tool "isn't available", and the mode selector shows **Ask** | Ask mode does not call MCP tools | Switch to **Agent** mode |
| Same message in Agent mode | The `cognee` tools are unticked in the tools picker, or the server failed to start | Tick them in the tools picker. Then check **Show Output** for `cognee` |
| The `cognee` output log is empty | The server has never started in this workspace | Run **MCP: List Servers**, choose `cognee`, then **Start Server** |
| Two `cognee` entries, one stopped | VS Code lists both `.vscode/mcp.json` and `.mcp.json`. The two entries are easy to mix up | Check each entry's **Show Output**. Keep the one that shows `Discovered 4 tools`, disable the other |
| `cognee-mcp is not installed or not on PATH` in the output | VS Code started before Step 1, or `~/.local/bin` is not on `PATH` | Run `uv tool update-shell`, then quit and reopen VS Code |
| `Missing COGNEE_API_KEY in keyring` | Step 2 not done, or stored under another name | Repeat Step 2 exactly. The service name is `cognee-team` |
| `recall` fails with `LLMAPIKeyNotSetError` | The team stack has no LLM key, so search types that write an answer fail | Ask for `search_type` `CHUNKS`, `CHUNKS_LEXICAL` or `SUMMARIES` |
| `forget` or `remember` returns 403 | Expected with a reader key on the owner's datasets | Ingest with `scripts/cognee_ingest.py` instead |
| Copilot suggests `cognee-cli recall` as a fallback | Without `--api-url`, `cognee-cli` searches its own empty local database | Ignore it. Fix the MCP server instead |

---

## Windows

> **Implemented, not verified.** Nobody has run this setup on Windows yet. On Windows
> the launcher runs `cognee-mcp` as a child process with inherited stdio, waits for it,
> and returns its exit code, because `os.execvpe` cannot keep a stdio session alive there
> (FR-0015, still draft). Two things are unverified: whether VS Code keeps the server
> connected, and whether `cognee-mcp` exits when VS Code closes stdin or is killed. A
> leftover `cognee-mcp` process keeps the API key in its environment, so after you close
> VS Code run `Get-Process cognee-mcp`; stop leftovers with
> `Get-Process cognee-mcp | Stop-Process`.
> Record the result when you try it.

### Step 1. Install the two command-line tools (Windows)

In PowerShell, from the fork's root folder:

```powershell
uv tool install --python 3.13 .\cognee-mcp
uv tool install .\scripts\cognee-mcp-launch
Get-Command cognee-mcp, cognee-mcp-launch
```

`--python 3.13` is needed because `cognee-mcp` supports Python 3.10 to 3.13 only. It
installs `cognee` core from PyPI, not from this checkout.

If either is missing, run `uv tool update-shell` and open a new PowerShell window.

### Step 2. Store the API key in Credential Manager (Windows)

```powershell
uv run --with keyring python -m keyring set cognee-team COGNEE_API_KEY
```

Paste the reader key at the hidden prompt and press Enter.

### Step 3. Register the server with VS Code (Windows)

**A. Working inside ProjectMeta.** Do not add anything.

**B. Working in any other folder.** In PowerShell (not tested):

```powershell
code --add-mcp '{\"name\":\"cognee\",\"command\":\"cognee-mcp-launch\",\"args\":[]}'
```

### Step 4. Restart VS Code (Windows)

Close every VS Code window and reopen it, so VS Code picks up the new `PATH`.

### Step 5. Keep one `cognee` and switch to Agent mode (Windows)

Same as macOS Step 5. Windows does not prompt for Credential Manager access.

### Step 6. Verify (Windows)

Ask the same `recall` question in Agent mode. Expected: **Ran `recall` – cognee (MCP Server)**
and results, or the "Memory is still warming up" message on an empty graph.

<!-- screenshot: images/windows-06-recall-result.png -->

After you close every VS Code window, check that no `cognee-mcp` process is left running:

```powershell
Get-Process cognee-mcp
```

Expected: no output. If a process remains, report it against FR-0015 and stop it with
`Get-Process cognee-mcp | Stop-Process`.

### Troubleshooting (Windows)

| Symptom | Cause | Fix |
| --- | --- | --- |
| The server starts, then stops at once | Unknown. The launcher now keeps a child process alive on Windows (FR-0015), so check whether `cognee-mcp` exited | Run `Get-Process cognee-mcp`, keep the **Show Output** log and report it against FR-0015 |
| `Get-Process cognee-mcp` lists a process after VS Code is closed | `cognee-mcp` did not exit when its parent stopped | Stop it with `Get-Process cognee-mcp \| Stop-Process` and report it against FR-0015 |
| "isn't available" in Ask mode | Ask mode does not call MCP tools | Switch to **Agent** mode |
| `cognee-mcp is not installed or not on PATH` | `$env:USERPROFILE\.local\bin` is not on `PATH` | Run `uv tool update-shell`, then restart VS Code |
| `Missing COGNEE_API_KEY in keyring` | Step 2 not done | Repeat Step 2. Check Credential Manager for `cognee-team` |

---

## Using it

- **`recall`** searches every dataset your key can read. Name a dataset to narrow it.
- **`cognify_status`** shows whether a dataset is still processing.
- **`remember`** with a reader key cannot write to the owner's datasets. It creates a dataset
  that only you can see. Load team documents with `scripts/cognee_ingest.py`.
- **`forget`** returns 403 with a reader key. This is intended.
- In ProjectMeta, keep `chat.mcp.discovery.enabled` set to `false`, as `AGENTS.md` requires. It
  stops VS Code from importing MCP servers from other apps' configs.

## After you change the fork

- **API or server code** runs in the Docker image. Rebuild and restart the stack as in the team
  guide. No client change is needed.
- **`cognee-mcp/` code** runs on your machine. Reinstall it, then restart the server with
  **MCP: List Servers** → `cognee` → **Restart Server**:

  ```bash
  uv tool install --reinstall --python 3.13 ./cognee-mcp
  ```

## Remove the integration

- Option A: nothing to remove in VS Code. Disable `cognee` in **MCP: List Servers** if you want
  it off.
- Option B: run **MCP: Open User Configuration** and delete the `cognee` entry.

The keyring entry and the two tools are shared with other clients, such as Claude Code, Claude
Desktop, Copilot CLI and Kiro Crew. Remove them only if no other client uses them:

```bash
uv run --with keyring python -m keyring del cognee-team COGNEE_API_KEY
uv tool uninstall cognee-mcp
uv tool uninstall cognee-mcp-launch
```

## References

- [Team-local deployment guide](../../cognee-team-local-deployment.md): service, keys, ingest.
- [Copilot CLI guide](../copilotCLI/cognee-integration-copilotCLI.md): the terminal client, which
  loads MCP servers differently (ProjectMeta FR-0203).
- `scripts/cognee-mcp-launch/`: the launcher source.
- ProjectMeta `AGENTS.md`: MCP Server Policy and `.vscode/mcp.json` sync rule.
