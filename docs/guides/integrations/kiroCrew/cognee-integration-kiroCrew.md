# Connect Kiro Crew to the team Cognee service

This guide connects Kiro Crew (the desktop app and its chat) to the local team Cognee service run
from this fork. When you finish, Kiro Crew chats can call the four standard Cognee MCP tools: `recall`,
`remember`, `forget` and `cognify_status`.

| | macOS | Windows |
| --- | --- | --- |
| Status | Verified 2026-10-08 (Kiro Crew 0.3.0) | **Implemented, not verified.** See the note in the Windows section |

## How it connects

```text
Kiro Crew app ─ gateway ─ kiro-cli (agent "kirocrew")
                            └─ starts cognee-mcp-launch (stdio)
                                 ├─ reads COGNEE_API_KEY from the OS keyring
                                 └─ runs cognee-mcp ──HTTP──> 127.0.0.1:8000 (Docker: cognee-team)
```

The MCP server runs on your machine, not in Docker. It holds no data. It forwards each tool call
to the API container with your API key.

Where Kiro Crew keeps MCP servers:

- You add servers in **Agent Capabilities → Connections → MCP Servers** in the Kiro Crew app. It saves them in
  `~/.kiro/crew/mcp.json`.
- Kiro Crew then rebuilds `~/.kiro/agents/kirocrew.json`, the agent behind its chat. Do not edit
  that file by hand: Kiro Crew owns it and rewrites it at every gateway start.
- Kiro Crew does not read a project's `.mcp.json`, Claude Code's settings, or
  `claude_desktop_config.json`.
- Only the main chat agent gets the server. Other crew agents, such as `cognee_partner`, have
  their own fixed tool lists.

## Before you start

You need these, on either operating system:

1. **The team service is running and healthy.** Follow
   [cognee-team-local-deployment.md](../../cognee-team-local-deployment.md). Opening
   `http://127.0.0.1:8000/health` in a browser should show a healthy response.
2. **A reader API key.** Ask the stack owner for one, or mint one with the steps in
   [Read-only keys for MCP clients](../../cognee-team-local-deployment.md#read-only-keys-for-mcp-clients).
   Do not use the owner (write) key here.
3. **Kiro Crew** installed, set up, and signed in.
4. **`uv`** installed.
5. **This fork checked out locally.**

The service, key, Python-version and tool prerequisites are shared by every client. They are
listed in [Shared prerequisites](../README.md#shared-prerequisites) and are not repeated
here.

If you already set up another client, such as
[Claude Code](../claudeCode/cognee-integration-claudeCode.md), Steps 1 and 2 are done. All
clients use the same tools and the same keyring entry.

Do not add a `cognee` server with a `url` (remote), or one that runs `uv run ... cognee-mcp`.
Both run a separate local database and bypass the service and the API key. Do not put the key in
the server's `env`: it would be stored in plain text in `~/.kiro/crew/mcp.json`.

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

Expected: two paths under `/Users/<you>/.local/bin/`. Kiro Crew adds `~/.local/bin` to the `PATH`
of every MCP server it starts, so the tools must be there.

### Step 2. Store the API key in the Keychain (macOS)

```bash
uv run --with keyring python -m keyring set cognee-team COGNEE_API_KEY
```

Paste the reader key at the hidden prompt and press Return. Never put the key in a file, a
command line, or a chat.

### Step 3. Add the server in Kiro Crew (macOS)

1. Open the Kiro Crew app. Choose **Agent Capabilities** at the bottom left (1).
2. Choose **Connections** (2), then the **MCP Servers** tab (3).
3. Choose **Add Custom** (4).

   ![Agent Capabilities, Connections, MCP Servers tab, Add Custom, and Apply & Restart](images/macos-03-connections-add-custom.png)

4. In the **Add Custom Server** dialog, paste this block (5):

   ```json
   {
     "mcpServers": {
       "cognee": {
         "command": "cognee-mcp-launch",
         "args": []
       }
     }
   }
   ```

5. Tick **Enable immediately** (6). Without it, the server is added but stays disabled.
6. Choose **Add** (7).

   ![Add Custom Server dialog with the cognee block, Enable immediately ticked, and Add](images/macos-03-add-custom-server.png)

7. Choose **Apply & Restart** at the top right (8), so the chat agent picks up the server.

No `env` block is needed: Kiro Crew finds `cognee-mcp-launch` in `~/.local/bin`, and the launcher
reads the key from the Keychain.

### Step 4. Open a new chat (macOS)

In **Sessions**, choose **+ New**. A chat that is already open keeps the servers it started with
until you reopen it.

If macOS asks for Keychain access the first time the launcher reads the key, choose
**Always Allow**. You will not see the prompt if you already allowed it for another client.

### Step 5. Check the server is connected (macOS)

In **Agent Capabilities → Connections → MCP Servers**, find the `cognee` row. Expected: **Status** `Online` and **Tools** `4 tools`, as in
the first screenshot in Step 3. Use the refresh button above the table to probe again. The probe
waits 15 seconds by default (`dashboard.mcp_probe_timeout_secs`). With `cognee-mcp` installed
from this fork (it has the FR-0016 light-import change), start-up takes about 1 second.

### Step 6. Verify (macOS)

1. In the new chat, ask:

   ```text
   Use the cognee recall tool with search_type CHUNKS to search for "cognee team deployment".
   ```

2. Approve the tool if Kiro Crew asks.
3. Expected: Kiro Crew calls `recall` and returns chunks from your datasets. The chunks need not
   be about the query. Any result from a dataset proves the connection works. An empty graph
   returns a "Memory is still warming up" message, which also proves it.

![Kiro Crew chat: recall with CHUNKS returned 60 memories](images/macos-06-recall-result.png)

Optional file check:

```bash
grep -c '"cognee"' ~/.kiro/crew/mcp.json ~/.kiro/agents/kirocrew.json
```

Expected: at least `1` for each file. The second file shows that the rebuild picked the server
up.

### Troubleshooting (macOS)

Logs: `~/.kiro/crew/gateway.log`, or run `kirocrew logs`.

| Symptom | Cause | Fix |
| --- | --- | --- |
| `cognee` is listed but disabled | **Enable immediately** was not ticked | Enable it in **Agent Capabilities → Connections → MCP Servers**, choose **Apply & Restart**, then start a new chat |
| `cognee` works in a new chat but not in an old one | Open chats keep the servers they started with | Start a new chat, or reopen the old one |
| **Add** fails with `unknown spec key ...` | The block has a key Kiro Crew does not accept. Stdio servers allow only `command`, `args` and `env` | Paste the block in Step 3 exactly |
| `cognee-mcp is not installed or not on PATH` | Step 1 not done, or the tools are not in `~/.local/bin` | Repeat Step 1. Then run `kirocrew restart` |
| `Missing COGNEE_API_KEY in keyring` | Step 2 not done, or stored under another name | Repeat Step 2 exactly. The service name is `cognee-team` |
| `cognee` is in `~/.kiro/crew/mcp.json` but not in `~/.kiro/agents/kirocrew.json` | The agent config was not rebuilt | Run `kirocrew restart`. The gateway rebuilds the agent config at start |
| The probe times out | Installs that predate the FR-0016 change took 5 to 34 seconds to start | Reinstall as in [After you change the fork](#after-you-change-the-fork) |
| `recall` fails with `LLMAPIKeyNotSetError` | The team stack has no LLM key, so search types that write an answer fail | Ask for `search_type` `CHUNKS`, `CHUNKS_LEXICAL` or `SUMMARIES` |
| `forget` or `remember` returns 403 | Expected with a reader key on the owner's datasets | Ingest with `scripts/cognee_ingest.py` instead |

---

## Windows

> **Implemented, not verified.** Nobody has run this setup on Windows yet. On Windows
> the launcher runs `cognee-mcp` as a child process with inherited stdio, waits for it,
> and returns its exit code, because `os.execvpe` cannot keep a stdio session alive there
> (FR-0015, still draft). Two things are unverified: whether Kiro Crew keeps the server
> connected, and whether `cognee-mcp` exits when Kiro Crew closes stdin or is killed. A
> leftover `cognee-mcp` process keeps the API key in its environment, so after you close
> Kiro Crew run `Get-Process cognee-mcp`; stop leftovers with
> `Get-Process cognee-mcp | Stop-Process`.
> Kiro Crew's own Windows behaviour has not been checked.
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

Both land in `$env:USERPROFILE\.local\bin`.

### Step 2. Store the API key in Credential Manager (Windows)

```powershell
uv run --with keyring python -m keyring set cognee-team COGNEE_API_KEY
```

Paste the reader key at the hidden prompt and press Enter.

### Step 3. Add the server in Kiro Crew (Windows)

Same as macOS Step 3: **Agent Capabilities → Connections → MCP Servers** → **Add Custom**, paste the same block, tick
**Enable immediately**, choose **Add**, then **Apply & Restart**.

### Step 4. Open a new chat (Windows)

Start a new chat. Windows does not prompt for Credential Manager access.

### Step 5. Check the server is connected (Windows)

In **Agent Capabilities → Connections → MCP Servers**, the `cognee` row shows **Status** `Online` and `4 tools`.

### Step 6. Verify (Windows)

Ask the same `recall` question as macOS Step 6. Expected: results, or the "Memory is still warming
up" message on an empty graph.

<!-- screenshot: images/windows-06-recall-result.png -->

After you quit Kiro Crew, check that no `cognee-mcp` process is left running:

```powershell
Get-Process cognee-mcp
```

Expected: no output. If a process remains, report it against FR-0015 and stop it with
`Get-Process cognee-mcp | Stop-Process`.

### Troubleshooting (Windows)

| Symptom | Cause | Fix |
| --- | --- | --- |
| The server connects, then drops at once | Unknown. The launcher now keeps a child process alive on Windows (FR-0015), so check whether `cognee-mcp` exited | Run `Get-Process cognee-mcp`, keep `kirocrew logs` output and report it against FR-0015 |
| `Get-Process cognee-mcp` lists a process after Kiro Crew is closed | `cognee-mcp` did not exit when its parent stopped | Stop it with `Get-Process cognee-mcp \| Stop-Process` and report it against FR-0015 |
| `cognee-mcp is not installed or not on PATH` | Kiro Crew did not find `$env:USERPROFILE\.local\bin` | Not tested. Try `"command"` set to the full path from `Get-Command cognee-mcp-launch`, with every `\` written as `\\` |
| `Missing COGNEE_API_KEY in keyring` | Step 2 not done | Repeat Step 2. Check Credential Manager for `cognee-team` |

---

## Using it

- **`recall`** searches every dataset your key can read. Name a dataset to narrow it.
- **`cognify_status`** shows whether a dataset is still processing.
- **`remember`** with a reader key cannot write to the owner's datasets. It creates a dataset
  that only you can see. Load team documents with `scripts/cognee_ingest.py`.
- **`forget`** returns 403 with a reader key. This is intended.
- Tools from a server you add are not auto-approved (Kiro Crew source: new servers' tools go into
  `tools`, not `allowedTools`). Kiro Crew asks before each call unless you opt in.

## After you change the fork

- **API or server code** runs in the Docker image. Rebuild and restart the stack as in the team
  guide. No client change is needed.
- **`cognee-mcp/` code** runs on your machine. Reinstall it, then start a new chat:

  ```bash
  uv tool install --reinstall --python 3.13 ./cognee-mcp
  ```

- Kiro Crew runs the installed copy in `~/.local/bin`, never the fork's `.venv`.

## Remove the integration

1. In **Agent Capabilities → Connections → MCP Servers**, choose **Uninstall** on the `cognee` row, then **Apply & Restart**.
2. Start a new chat.

The keyring entry and the two tools are shared with other clients, such as Claude Code, Claude
Desktop and Copilot CLI. Remove them only if no other client uses them:

```bash
uv run --with keyring python -m keyring del cognee-team COGNEE_API_KEY
uv tool uninstall cognee-mcp
uv tool uninstall cognee-mcp-launch
```

## References

- [Team-local deployment guide](../../cognee-team-local-deployment.md): service, keys, ingest.
- Kiro Crew source (in the app bundle, `kiro_crew/`): `agent.py` `rebuild_agent_config` (merge
  order), `dashboard/handlers/mcp_custom.py` (Add Custom rules), `env.py` `augmented_path` (MCP
  `PATH`).
- `scripts/cognee-mcp-launch/`: the launcher source.
- ProjectMeta `docs/adr/0024-adr-direct-kirocrew-core-mcp-registration.md`: Kiro Crew local runtime.
