# Connect Claude Desktop to the team Cognee service

This guide connects the Claude Desktop app to the local team Cognee service run from this fork.
When you finish, Claude Desktop can call the four standard Cognee MCP tools: `recall`, `remember`, `forget`
and `cognify_status`.

| | macOS | Windows |
| --- | --- | --- |
| Status | Verified 2026-10-08 (Claude Desktop 2.26454.0) | **Implemented, not verified.** See the note in the Windows section |

## How it connects

```text
Claude Desktop
  └─ starts cognee-mcp-launch (stdio, one process while the app runs)
       ├─ reads COGNEE_API_KEY from the OS keyring
       └─ runs cognee-mcp ──HTTP──> 127.0.0.1:8000 (Docker: cognee-team)
```

The MCP server runs on your machine, not in Docker. It holds no data. It forwards each tool call
to the API container with your API key.

Claude Desktop reads only its own config file, `claude_desktop_config.json`. It does not read
`.mcp.json`, VS Code settings, or `claude mcp add` entries.

## Before you start

You need these, on either operating system:

1. **The team service is running and healthy.** Follow
   [cognee-team-local-deployment.md](../../cognee-team-local-deployment.md). Opening
   `http://127.0.0.1:8000/health` in a browser should show a healthy response.
2. **A reader API key.** Ask the stack owner for one, or mint one with the steps in
   [Read-only keys for MCP clients](../../cognee-team-local-deployment.md#read-only-keys-for-mcp-clients).
   Do not use the owner (write) key here.
3. **Claude Desktop**, signed in with your organization account.
4. **`uv`** installed.
5. **This fork checked out locally.**

The service, key, Python-version and tool prerequisites are shared by every client. They are
listed in [Shared prerequisites](../README.md#shared-prerequisites) and are not repeated
here.

If you already set up [Claude Code](../claudeCode/cognee-integration-claudeCode.md), Steps 1 and 2
are done. Both clients use the same tools and the same keyring entry.

Do not add a `cognee` entry that runs `uv run ... cognee-mcp`, or one that sets
`SYSTEM_ROOT_DIRECTORY` or `DATA_ROOT_DIRECTORY`. That form runs a separate local database and
bypasses the service and the API key.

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

Expected: two paths under `/Users/<you>/.local/bin/`. Note the exact path of
`cognee-mcp-launch`. Step 3 needs it.

### Step 2. Store the API key in the Keychain (macOS)

```bash
uv run --with keyring python -m keyring set cognee-team COGNEE_API_KEY
```

Paste the reader key at the hidden prompt and press Return. Never put the key in a file, a
command line, or a chat. Never put it in `claude_desktop_config.json`.

### Step 3. Add the server to the Claude Desktop config (macOS)

1. Open Claude Desktop. Go to **Settings > Developer > Edit Config**. This opens the folder
   that holds `claude_desktop_config.json`:
   `~/Library/Application Support/Claude/claude_desktop_config.json`.
2. Open the file in a text editor. Add a `cognee` entry inside `mcpServers`. Keep any other
   servers already there. If the file is empty, use this whole block:

   ```json
   {
     "mcpServers": {
       "cognee": {
         "command": "/Users/<you>/.local/bin/cognee-mcp-launch",
         "args": [],
         "env": {
           "PATH": "/Users/<you>/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
         }
       }
     }
   }
   ```

3. Replace `<you>` in both places with your macOS user name (`echo $USER` prints it).
4. Save. Check that the file is valid JSON:

   ```bash
   uv run python -m json.tool "$HOME/Library/Application Support/Claude/claude_desktop_config.json" > /dev/null && echo OK
   ```

   Expected: `OK`.

Why the absolute path and `PATH`: apps started from the Dock or Spotlight do not load your shell
`PATH`. Claude Desktop needs the full path to find the launcher. The launcher then finds
`cognee-mcp` through `PATH`, so `env.PATH` must include `~/.local/bin`.

### Step 4. Restart Claude Desktop (macOS)

Quit fully with Cmd+Q (or **Claude > Quit Claude**) and reopen it. Closing the window is not
enough, because the app keeps running and does not reread the config.

### Step 5. Wait for start-up and approve the Keychain prompt (macOS)

1. Claude Desktop gives up on a server that has not started within 60 seconds. With
   `cognee-mcp` installed from this fork (it has the FR-0016 light-import change), start-up
   measured 1 second on 2026-10-08 when the files were cached. The first start after a reinstall took 11 seconds.
   Installs that predate the FR-0016 change took 34 to more than 60 seconds. If you set up before FR-0016, reinstall as in
   [After you change the fork](#after-you-change-the-fork).
2. If macOS asks for Keychain access, choose **Always Allow**. You will not see the prompt if you
   already allowed it for Claude Code.

<!-- screenshot: images/macos-05-keychain-prompt.png -->

### Step 6. Verify (macOS)

1. Open **Settings > Developer**. `cognee` is listed with no error.
2. Start a new chat and ask:

   ```text
   Use the cognee recall tool with search_type CHUNKS to search for "cognee team deployment".
   ```

3. If Claude asks permission to use the tool, allow it.
4. Expected: Claude calls `recall` and returns chunks from your datasets. The chunks need not be
   about the query. Any result from a dataset proves the connection works. An empty graph
   returns a "Memory is still warming up" message, which also proves it.

<!-- screenshot: images/macos-06-recall-result.png -->

Optional log check:

```bash
grep -E "API mode|advertising all" ~/Library/Logs/Claude/mcp-server-cognee.log | tail -2
```

Expected: `Cognee client initialized in API mode: http://127.0.0.1:8000` and
`MCP tool mode 'all': advertising all 4 tools`.

### Troubleshooting (macOS)

Logs: `~/Library/Logs/Claude/mcp-server-cognee.log` (this server) and
`~/Library/Logs/Claude/mcp.log` (all servers).

| Symptom | Cause | Fix |
| --- | --- | --- |
| `cognee` fails to start; `mcp.log` shows `Request timed out`, or the server log shows `notifications/cancelled` 60 seconds after `initialize` | Start-up took longer than Claude Desktop's 60-second limit. Installs that predate the FR-0016 change took 34 to more than 60 seconds | Reinstall: `uv tool install --reinstall --python 3.13 ./cognee-mcp` from the fork, then Cmd+Q and reopen. If it still fails, keep the log and report it. I know of no setting that raises the limit |
| `cognee-mcp is not installed or not on PATH` | `env.PATH` is missing, or lacks `~/.local/bin` | Fix `env.PATH` as in Step 3, then Cmd+Q and reopen |
| The log says the command could not be started (for example `ENOENT`) | The `command` path is wrong, or `<you>` was not replaced | Run `which cognee-mcp-launch` and paste that exact path |
| `cognee` is missing from Settings > Developer | The file is invalid JSON, or the app was not fully restarted | Run the JSON check in Step 3, then Cmd+Q and reopen |
| `Missing COGNEE_API_KEY in keyring` | Step 2 not done, or stored under another name | Repeat Step 2 exactly. The service name is `cognee-team` |
| `recall` fails with `LLMAPIKeyNotSetError` | The team stack has no LLM key, so search types that write an answer fail | Ask for `search_type` `CHUNKS`, `CHUNKS_LEXICAL` or `SUMMARIES` |
| `forget` or `remember` returns 403 | Expected with a reader key on the owner's datasets | Ingest with `scripts/cognee_ingest.py` instead |
| The log shows `direct mode`, or results differ from the Cognee UI | An old `cognee` entry runs `cognee-mcp` directly against a local database | Replace the entry with the one in Step 3 |

---

## Windows

> **Implemented, not verified.** Nobody has run this setup on Windows yet. On Windows
> the launcher runs `cognee-mcp` as a child process with inherited stdio, waits for it,
> and returns its exit code, because `os.execvpe` cannot keep a stdio session alive there
> (FR-0015, still draft). Two things are unverified: whether Claude Desktop keeps the server
> connected, and whether `cognee-mcp` exits when Claude Desktop closes stdin or is killed. A
> leftover `cognee-mcp` process keeps the API key in its environment, so after you close
> Claude Desktop run `Get-Process cognee-mcp`; stop leftovers with
> `Get-Process cognee-mcp | Stop-Process`.
> Record the result when you try it.
>
> Also unknown on Windows: Claude Desktop gives up on a server after 60 seconds. Start-up took
> about 1 second on a Mac with the FR-0016 change.

### Step 1. Install the two command-line tools (Windows)

In PowerShell, from the fork's root folder:

```powershell
uv tool install --python 3.13 .\cognee-mcp
uv tool install .\scripts\cognee-mcp-launch
```

`--python 3.13` is needed because `cognee-mcp` supports Python 3.10 to 3.13 only. It
installs `cognee` core from PyPI, not from this checkout.

Both land in `$env:USERPROFILE\.local\bin`. Check:

```powershell
Get-Command cognee-mcp, cognee-mcp-launch | Select-Object Source
```

Note the exact path of `cognee-mcp-launch.exe`. Step 3 needs it. If either command is missing,
run `uv tool update-shell` and open a new PowerShell window.

### Step 2. Store the API key in Credential Manager (Windows)

```powershell
uv run --with keyring python -m keyring set cognee-team COGNEE_API_KEY
```

Paste the reader key at the hidden prompt and press Enter. The key is stored in Windows
Credential Manager under `cognee-team`. Never put it in `claude_desktop_config.json`.

### Step 3. Add the server to the Claude Desktop config (Windows)

1. Open Claude Desktop. Go to **Settings > Developer > Edit Config**. This opens the folder
   that holds `claude_desktop_config.json`, normally
   `$env:APPDATA\Claude\claude_desktop_config.json`.
2. Open the file in a text editor. Add a `cognee` entry inside `mcpServers`. Keep any other
   servers already there. If the file is empty, use this whole block:

   ```json
   {
     "mcpServers": {
       "cognee": {
         "command": "C:\\Users\\<you>\\.local\\bin\\cognee-mcp-launch.exe",
         "args": []
       }
     }
   }
   ```

3. Replace `<you>` with your Windows user name (`$env:USERNAME` prints it). Every backslash in
   JSON must be doubled.
4. Save. Check that the file is valid JSON:

   ```powershell
   uv run python -m json.tool "$env:APPDATA\Claude\claude_desktop_config.json" > $null; if ($?) { "OK" }
   ```

Do not add `env.PATH` on Windows. It would replace the whole `PATH`, including the Windows system
folders. Claude Desktop inherits your user `PATH`, which `uv tool update-shell` set in Step 1.

### Step 4. Restart Claude Desktop (Windows)

Quit from the system tray icon (right-click > **Quit**) and reopen it. Closing the window is not
enough. If you ran `uv tool update-shell` in Step 1, sign out of Windows and back in first, so
new apps get the new `PATH`.

### Step 5. Wait for start-up (Windows)

Wait a few seconds before you test. Windows does not prompt for Credential Manager access.

<!-- screenshot: images/windows-05-developer-settings.png -->

### Step 6. Verify (Windows)

1. Open **Settings > Developer**. `cognee` is listed with no error.
2. Start a new chat and ask:

   ```text
   Use the cognee recall tool with search_type CHUNKS to search for "cognee team deployment".
   ```

3. Expected: results, or the "Memory is still warming up" message on an empty graph.

<!-- screenshot: images/windows-06-recall-result.png -->

Optional log check in PowerShell:

```powershell
Select-String -Path "$env:APPDATA\Claude\logs\mcp-server-cognee.log" -Pattern "API mode|advertising all" | Select-Object -Last 2
```

After you quit Claude Desktop from the system tray, check that no `cognee-mcp` process is left running:

```powershell
Get-Process cognee-mcp
```

Expected: no output. If a process remains, report it against FR-0015 and stop it with
`Get-Process cognee-mcp | Stop-Process`.

### Troubleshooting (Windows)

Logs: `$env:APPDATA\Claude\logs\mcp-server-cognee.log` and `$env:APPDATA\Claude\logs\mcp.log`.

| Symptom | Cause | Fix |
| --- | --- | --- |
| The server connects, then drops at once | Unknown. The launcher now keeps a child process alive on Windows (FR-0015), so check whether `cognee-mcp` exited | Run `Get-Process cognee-mcp`, keep the log and report it against FR-0015. No workaround is documented yet |
| `Get-Process cognee-mcp` lists a process after Claude Desktop is closed | `cognee-mcp` did not exit when its parent stopped | Stop it with `Get-Process cognee-mcp \| Stop-Process` and report it against FR-0015 |
| `Request timed out`, or `notifications/cancelled` 60 seconds after `initialize` | Start-up took longer than 60 seconds | Quit and reopen Claude Desktop. If it keeps failing, keep the log and report it |
| `cognee-mcp is not installed or not on PATH` | Claude Desktop started without `$env:USERPROFILE\.local\bin` on `PATH` | Sign out of Windows and back in, then reopen Claude Desktop |
| The log says the command could not be started (for example `ENOENT`) | The `command` path is wrong, or a backslash is not doubled | Paste the path from Step 1 with every `\` written as `\\` |
| `Missing COGNEE_API_KEY in keyring` | Step 2 not done | Repeat Step 2. Check Credential Manager for `cognee-team` |
| `recall` fails with `LLMAPIKeyNotSetError` | No LLM key on the team stack | Use `search_type` `CHUNKS`, `CHUNKS_LEXICAL` or `SUMMARIES` |

---

## Using it

- **`recall`** searches every dataset your key can read. Name a dataset to narrow it.
- **`cognify_status`** shows whether a dataset is still processing.
- **`remember`** with a reader key cannot write to the owner's datasets. It creates a dataset
  that only you can see. Load team documents with `scripts/cognee_ingest.py`.
- **`forget`** returns 403 with a reader key. This is intended.

## After you change the fork

- **API or server code** runs in the Docker image. Rebuild and restart the stack as in the team
  guide. No client change is needed.
- **`cognee-mcp/` code** runs on your machine. Reinstall it, then quit and reopen Claude Desktop:

  ```bash
  uv tool install --reinstall --python 3.13 ./cognee-mcp
  ```

- Claude Desktop runs the installed copy in `~/.local/bin`, never the fork's `.venv`, because
  `env.PATH` (macOS) or your user `PATH` (Windows) does not include it.

## Remove the integration

1. Delete the `cognee` entry from `claude_desktop_config.json`.
2. Quit and reopen Claude Desktop.

The keyring entry and the two tools are shared with other clients, such as Claude Code. Remove
them only if no other client uses them:

```bash
uv run --with keyring python -m keyring del cognee-team COGNEE_API_KEY
uv tool uninstall cognee-mcp
uv tool uninstall cognee-mcp-launch
```

## References

- [Team-local deployment guide](../../cognee-team-local-deployment.md): service, keys, ingest.
- [Claude Code guide](../claudeCode/cognee-integration-claudeCode.md): same tools and key.
- `scripts/cognee-mcp-launch/`: the launcher source.
- ProjectMeta `docs/cognee/README.md`: where each component runs.
- ProjectMeta `work-orders/feature-request/cognee-rollout-sequence.md`: verification history.
