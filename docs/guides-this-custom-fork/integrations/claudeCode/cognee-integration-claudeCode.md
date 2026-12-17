# Connect Claude Code (VS Code extension and terminal) to the team Cognee service

This guide connects Claude Code to the local team Cognee service run from this fork. One setup
covers both ways of running Claude Code: the **VS Code extension** and the **`claude` command in
a terminal**. When you finish, Claude Code can call the four standard Cognee MCP tools: `recall`,
`remember`, `forget` and `cognify_status`.

| | macOS | Windows |
| --- | --- | --- |
| VS Code extension | Verified 2026-10-08 (extension 2.1.292) | **Implemented, not verified.** See the note in the Windows section |
| Terminal (`claude`) | Verified 2026-10-08 (Claude Code 2.1.285, in ProjectMeta with option A) | **Implemented, not verified** |

Not covered: the Code tab inside the Claude Desktop app. Which configuration it reads has not been
checked. For the Claude Desktop chat, see the
[Claude Desktop guide](../claudeDesktop/cognee-integration-claudeDesktop.md).

## How it connects

```text
VS Code extension  ─┐
claude (terminal)  ─┴─ starts cognee-mcp-launch (stdio, one process per session)
                         ├─ reads COGNEE_API_KEY from the OS keyring
                         └─ runs cognee-mcp ──HTTP──> 127.0.0.1:8000 (Docker: cognee-team)
```

The MCP server runs on your machine, not in Docker. It holds no data. It forwards each tool call
to the API container with your API key.

The extension and the terminal share one configuration:

- **User and local servers** are in `~/.claude.json`, written by `claude mcp add`.
- **Project servers** are in `.mcp.json` in the folder you work in.
- **The key** is the same keyring entry, read by the same launcher.

So Steps 1 to 3 are done once for both. Only Steps 4 to 6 differ, and each of those steps shows
both.

## Before you start

You need these, on either operating system:

1. **The team service is running and healthy.** Follow
   [cognee-team-local-deployment.md](../../cognee-team-local-deployment.md). Opening
   `http://127.0.0.1:8000/health` in a browser should show a healthy response.
2. **A reader API key.** Ask the stack owner for one, or mint one with the steps in
   [Read-only keys for MCP clients](../../cognee-team-local-deployment.md#read-only-keys-for-mcp-clients).
   Do not use the owner (write) key here.
3. **Claude Code**, signed in with your organization account, in one or both forms:
   - **VS Code** with the **Claude Code** extension (`anthropic.claude-code`);
   - the **`claude`** command in a terminal. Install it from
     [the setup page](https://docs.anthropic.com/en/docs/claude-code/setup). Check with
     `claude --version`.
4. **`uv`** installed.
5. **This fork checked out locally.**

The service, key, Python-version and tool prerequisites are shared by every client. They are
listed in [Shared prerequisites](../README.md#shared-prerequisites) and are not repeated
here.

Do not register `cognee` with HTTP transport or with `uv run ... cognee-mcp`. Both run a
separate local database and bypass the service and the API key.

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

Expected: two paths under `/Users/<you>/.local/bin/`. If none print, run `uv tool update-shell`,
open a new terminal, and check again.

### Step 2. Store the API key in the Keychain (macOS)

```bash
uv run --with keyring python -m keyring set cognee-team COGNEE_API_KEY
```

Paste the reader key at the hidden prompt and press Return. Never put the key in a file, a
command line, or a chat.

### Step 3. Register the server with Claude Code (macOS)

Pick one.

**A. Working inside ProjectMeta.** Skip this step. ProjectMeta's `.mcp.json` already registers
`cognee`. Do not add a second entry.

**B. Working in any other folder.** Register the server for your user, so every folder sees it:

```bash
claude mcp add --scope user cognee cognee-mcp-launch
```

This needs the `claude` command in a terminal, even if you only use the VS Code extension. If it
is missing, install Claude Code from
[the setup page](https://docs.anthropic.com/en/docs/claude-code/setup).

### Step 4. Restart the client (macOS)

- **VS Code extension:** quit VS Code fully (Cmd+Q) and reopen it. A window reload is not enough
  after Step 1, because VS Code reads your shell `PATH` only at start-up.
- **Terminal:** open a new terminal, so it has the `PATH` from Step 1. `cd` to the folder you work
  in and run `claude`.

### Step 5. Approve the server and the Keychain prompt (macOS)

1. Approve `cognee` if Claude Code asks to approve MCP servers from `.mcp.json`:
   - **VS Code extension:** the prompt appears in the Claude Code panel.
   - **Terminal:** the prompt appears when `claude` starts.
2. The first time the launcher reads the key, macOS asks for Keychain access. Choose
   **Always Allow**. You will not see the prompt if you already allowed it for another client.

<!-- screenshot: images/macos-05-keychain-prompt.png -->

### Step 6. Verify (macOS)

1. Ask, in the Claude Code panel (extension) or at the `claude` prompt (terminal):

   ```text
   Use the cognee recall tool with search_type CHUNKS to search for "cognee team deployment".
   ```

2. Expected: Claude calls `recall` and returns chunks from your datasets. The chunks need not be
   about the query. Any result from a dataset proves the connection works. An empty graph
   returns a "Memory is still warming up" message, which also proves it.

<!-- screenshot: images/macos-06-recall-result.png -->

In the terminal, `/mcp` inside a `claude` session shows each server's status.

Optional check from a shell, in the folder you work in:

```bash
claude mcp get cognee
```

Expected: `Status: ✔ Connected` and `Command: cognee-mcp-launch`.

### Troubleshooting (macOS)

| Symptom | Cause | Fix |
| --- | --- | --- |
| `claude mcp get cognee` shows `Failed to connect` / `Request timed out` | Start-up exceeded the check's time limit. Installs that predate the FR-0016 change took 5 to 34 seconds; the first start after a reinstall can take about 11 | Reinstall `cognee-mcp` as in "After you change the fork" if it predates FR-0016. Otherwise run `MCP_TIMEOUT=60000 claude mcp get cognee`. If the panel also fails, add `export MCP_TIMEOUT=60000` to `~/.zshrc` and restart VS Code |
| `cognee-mcp is not installed or not on PATH` | VS Code or the terminal started before Step 1, or `~/.local/bin` is not on `PATH` | Run `uv tool update-shell`, then quit and reopen VS Code, or open a new terminal |
| `Missing COGNEE_API_KEY in keyring` | Step 2 not done, or stored under another name | Repeat Step 2 exactly. The service name is `cognee-team` |
| `recall` fails with `LLMAPIKeyNotSetError` | The team stack has no LLM key, so search types that write an answer fail | Ask for `search_type` `CHUNKS`, `CHUNKS_LEXICAL` or `SUMMARIES` |
| `forget` or `remember` returns 403 | Expected with a reader key on the owner's datasets | Ingest with `scripts/cognee_ingest.py` instead |
| Results differ from the Cognee UI | The client runs its own database (direct mode) | Remove any `cognee` entry that runs `uv run ... cognee-mcp`. Keep only `cognee-mcp-launch` |

---

## Windows

> **Implemented, not verified.** Nobody has run this setup on Windows yet. On Windows
> the launcher runs `cognee-mcp` as a child process with inherited stdio, waits for it,
> and returns its exit code, because `os.execvpe` cannot keep a stdio session alive there
> (FR-0015, still draft). Two things are unverified: whether Claude Code keeps the server
> connected, and whether `cognee-mcp` exits when Claude Code closes stdin or is killed. A
> leftover `cognee-mcp` process keeps the API key in its environment, so after you close
> Claude Code run `Get-Process cognee-mcp`; stop leftovers with
> `Get-Process cognee-mcp | Stop-Process`.
> This applies to the extension and the terminal alike.
> Record the result when you try it.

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
Get-Command cognee-mcp, cognee-mcp-launch
```

If either is missing, run `uv tool update-shell`, open a new PowerShell window, and check again.

### Step 2. Store the API key in Credential Manager (Windows)

```powershell
uv run --with keyring python -m keyring set cognee-team COGNEE_API_KEY
```

Paste the reader key at the hidden prompt and press Enter. The key is stored in Windows
Credential Manager under `cognee-team`.

### Step 3. Register the server with Claude Code (Windows)

Pick one.

**A. Working inside ProjectMeta.** Skip this step. ProjectMeta's `.mcp.json` already registers
`cognee`.

**B. Working in any other folder.**

```powershell
claude mcp add --scope user cognee cognee-mcp-launch
```

Claude Code on Windows needs Git for Windows. See
[the setup page](https://docs.anthropic.com/en/docs/claude-code/setup).

### Step 4. Restart the client (Windows)

- **VS Code extension:** close every VS Code window and reopen it, so VS Code picks up the new
  `PATH`.
- **Terminal:** open a new PowerShell window, `cd` to your folder, and run `claude`.

### Step 5. Approve the server (Windows)

If Claude Code asks to approve MCP servers from `.mcp.json`, approve `cognee`. The prompt appears
in the Claude Code panel (extension) or when `claude` starts (terminal). Windows does not prompt
for Credential Manager access.

<!-- screenshot: images/windows-05-approve-server.png -->

### Step 6. Verify (Windows)

1. Ask, in the Claude Code panel (extension) or at the `claude` prompt (terminal):

   ```text
   Use the cognee recall tool with search_type CHUNKS to search for "cognee team deployment".
   ```

2. Expected: results, or the "Memory is still warming up" message on an empty graph.

<!-- screenshot: images/windows-06-recall-result.png -->

Optional check in PowerShell:

```powershell
claude mcp get cognee
```

After you close Claude Code (close the VS Code window, or exit `claude`), check that no `cognee-mcp` process is left running:

```powershell
Get-Process cognee-mcp
```

Expected: no output. If a process remains, report it against FR-0015 and stop it with
`Get-Process cognee-mcp | Stop-Process`.

### Troubleshooting (Windows)

| Symptom | Cause | Fix |
| --- | --- | --- |
| The server connects, then drops at once | Unknown. The launcher now keeps a child process alive on Windows (FR-0015), so check whether `cognee-mcp` exited | Run `Get-Process cognee-mcp`, record the Claude Code log and report it against FR-0015. No workaround is documented yet |
| `Get-Process cognee-mcp` lists a process after Claude Code is closed | `cognee-mcp` did not exit when its parent stopped | Stop it with `Get-Process cognee-mcp \| Stop-Process` and report it against FR-0015 |
| `Request timed out` | Slow start-up | In PowerShell: `$env:MCP_TIMEOUT = "60000"; claude mcp get cognee`. For VS Code, set `MCP_TIMEOUT` = `60000` as a user environment variable and restart VS Code |
| `cognee-mcp is not installed or not on PATH` | `$env:USERPROFILE\.local\bin` is not on `PATH` | Run `uv tool update-shell`, then restart VS Code or open a new PowerShell window |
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
- **`cognee-mcp/` code** runs on your machine. Reinstall it, then restart VS Code or start a new
  `claude` session:

  ```bash
  uv tool install --reinstall --python 3.13 ./cognee-mcp
  ```

- The launcher runs the first `cognee-mcp` on `PATH`. An activated fork `.venv` puts the fork's
  development copy first. Check with `which cognee-mcp` (macOS) or `Get-Command cognee-mcp`
  (Windows).

## Remove the integration

Option B only. This removes it from both the extension and the terminal:

```bash
claude mcp remove cognee --scope user
```

The keyring entry is shared with other clients, such as Claude Desktop and Copilot CLI. Delete it
only if no other client uses it:

```bash
uv run --with keyring python -m keyring del cognee-team COGNEE_API_KEY
```

## References

- [Team-local deployment guide](../../cognee-team-local-deployment.md): service, keys, ingest.
- `scripts/cognee-mcp-launch/`: the launcher source.
- ProjectMeta `docs/cognee/README.md`: where each component runs.
- ProjectMeta `work-orders/feature-request/cognee-rollout-sequence.md`: verification history.
