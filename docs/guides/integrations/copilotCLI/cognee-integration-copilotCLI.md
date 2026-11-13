# Connect GitHub Copilot CLI to the team Cognee service

This guide connects GitHub Copilot CLI, the `copilot` command in a terminal, to the local team
Cognee service run from this fork. When you finish, Copilot CLI can call the four standard Cognee MCP
tools: `recall`, `remember`, `forget` and `cognify_status`.

| | macOS | Windows |
| --- | --- | --- |
| Status | Verified 2026-10-08 (Copilot CLI 1.0.93) with option B. Option A did not work | **Implemented, not verified.** See the note in the Windows section |

## How it connects

```text
Terminal ─ copilot (GitHub Copilot CLI)
             └─ starts cognee-mcp-launch (stdio, one process per session)
                  ├─ reads COGNEE_API_KEY from the OS keyring
                  └─ runs cognee-mcp ──HTTP──> 127.0.0.1:8000 (Docker: cognee-team)
```

The MCP server runs on your machine, not in Docker. It holds no data. It forwards each tool call
to the API container with your API key.

Copilot CLI reads MCP servers from two places:

- **User:** `~/.copilot/mcp-config.json`, written by `copilot mcp add`. Applies in every folder.
- **Workspace:** `.mcp.json` in the folder you start `copilot` from. Loaded **only after you trust
  the folder** when Copilot asks at start-up.

It does not read `.vscode/mcp.json`, Claude Code's settings, or `claude_desktop_config.json`.

## Before you start

You need these, on either operating system:

1. **The team service is running and healthy.** Follow
   [cognee-team-local-deployment.md](../../cognee-team-local-deployment.md). Opening
   `http://127.0.0.1:8000/health` in a browser should show a healthy response.
2. **A reader API key.** Ask the stack owner for one, or mint one with the steps in
   [Read-only keys for MCP clients](../../cognee-team-local-deployment.md#read-only-keys-for-mcp-clients).
   Do not use the owner (write) key here.
3. **GitHub Copilot CLI**, signed in with the GitHub account that holds your Copilot Enterprise
   seat. Install it from
   [the Copilot CLI documentation](https://docs.github.com/copilot/how-tos/copilot-cli). Check
   with `copilot --version`.
4. **`uv`** installed.
5. **This fork checked out locally.**

The service, key, Python-version and tool prerequisites are shared by every client. They are
listed in [Shared prerequisites](../README.md#shared-prerequisites) and are not repeated
here.

If you already set up [Claude Code](../claudeCode/cognee-integration-claudeCode.md) or
[Claude Desktop](../claudeDesktop/cognee-integration-claudeDesktop.md), Steps 1 and 2 are done.
All clients use the same tools and the same keyring entry.

Do not register `cognee` with `--transport http`, or with `uv run ... cognee-mcp`. Both run a
separate local database and bypass the service and the API key. Do not pass the key with
`--env`: it would be stored in plain text in `mcp-config.json`.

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

### Step 3. Register the server with Copilot CLI (macOS)

Pick one.

**A. Rely on ProjectMeta's `.mcp.json`.** **Did not work on 2026-10-08.** ProjectMeta's
`.mcp.json` registers `cognee`, and Copilot CLI documents `.mcp.json` as a workspace source.
But a session started in ProjectMeta loaded none of its 11 servers. The folder was trusted:
ProjectMeta's repo hook ran in the same session. The cause is unknown and tracked in ProjectMeta
FR-0203. Use B until A is shown to work.

**B. Register the server for your user (recommended).** Every folder sees it, ProjectMeta
included:

```bash
copilot mcp add cognee -- cognee-mcp-launch
```

Check:

```bash
copilot mcp get cognee
```

Expected: a `cognee` server of type local (stdio) with command `cognee-mcp-launch`.

If A starts working later, ProjectMeta will have two `cognee` entries that run the same command.
It is not tested which one Copilot keeps.

### Step 4. Start Copilot and trust the folder (macOS)

1. Open a new terminal, so it has the `PATH` from Step 1.
2. `cd` to the folder you work in and run `copilot`.
3. If Copilot asks whether you trust the files in this folder, trust it. In ProjectMeta, start
   it as `copilot --disable-builtin-mcps` (see [Using it](#using-it)).
4. The first time the launcher reads the key, macOS may ask for Keychain access. Choose
   **Always Allow**. You will not see the prompt if you already allowed it for another client.

<!-- screenshot: images/macos-04-trust-folder.png -->

### Step 5. Check the server is connected (macOS)

In the Copilot session, run:

```text
/mcp list
```

Expected: `cognee` is listed as connected. `/env` also lists the loaded MCP servers.

<!-- screenshot: images/macos-05-mcp-list.png -->

### Step 6. Verify (macOS)

1. In the same session, ask:

   ```text
   Use the cognee recall tool with search_type CHUNKS to search for "cognee team deployment".
   ```

2. When Copilot asks permission to run the `cognee` tool, approve it.
3. Expected: Copilot calls `recall` and returns chunks from your datasets. The chunks need not be
   about the query. Any result from a dataset proves the connection works. An empty graph
   returns a "Memory is still warming up" message, which also proves it.

<!-- screenshot: images/macos-06-recall-result.png -->

### Troubleshooting (macOS)

Logs: `~/.copilot/logs/`, one file per `copilot` process.

| Symptom | Cause | Fix |
| --- | --- | --- |
| `cognee` missing from `/mcp list` inside ProjectMeta, and none of ProjectMeta's other servers are listed | Workspace `.mcp.json` was not loaded, although the folder was trusted (seen 2026-10-08). Cause unknown; ProjectMeta FR-0203 | Use option B |
| `copilot mcp get cognee` says `Server "cognee" not found` inside ProjectMeta | The same workspace-loading problem (ProjectMeta FR-0203) | Use option B |
| `cognee-mcp is not installed or not on PATH` | The terminal started before Step 1, or `~/.local/bin` is not on `PATH` | Run `uv tool update-shell`, open a new terminal, and start `copilot` again |
| `Missing COGNEE_API_KEY in keyring` | Step 2 not done, or stored under another name | Repeat Step 2 exactly. The service name is `cognee-team` |
| `Missing COGNEE_API_KEY in keyring`, and `/mcp list` shows `connected (sandboxed)` | Copilot's optional sandbox blocks Keychain access by default | In `/sandbox`, allow Keychain access (Auth tab), or turn the sandbox off for this session |
| `cognee` times out while loading tools | Tool discovery waits 30 seconds by default. Installs that predate the FR-0016 change took 5 to 34 seconds to start | Reinstall `cognee-mcp` as in [After you change the fork](#after-you-change-the-fork) |
| `recall` fails with `LLMAPIKeyNotSetError` | The team stack has no LLM key, so search types that write an answer fail | Ask for `search_type` `CHUNKS`, `CHUNKS_LEXICAL` or `SUMMARIES` |
| `forget` or `remember` returns 403 | Expected with a reader key on the owner's datasets | Ingest with `scripts/cognee_ingest.py` instead |
| Results differ from the Cognee UI | The client runs its own database (direct mode) | Remove any `cognee` entry that runs `uv run ... cognee-mcp`. Keep only `cognee-mcp-launch` |

---

## Windows

> **Implemented, not verified.** Nobody has run this setup on Windows yet. On Windows
> the launcher runs `cognee-mcp` as a child process with inherited stdio, waits for it,
> and returns its exit code, because `os.execvpe` cannot keep a stdio session alive there
> (FR-0015, still draft). Two things are unverified: whether Copilot CLI keeps the server
> connected, and whether `cognee-mcp` exits when Copilot CLI closes stdin or is killed. A
> leftover `cognee-mcp` process keeps the API key in its environment, so after you close
> Copilot CLI run `Get-Process cognee-mcp`; stop leftovers with
> `Get-Process cognee-mcp | Stop-Process`.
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

If either is missing, run `uv tool update-shell` and open a new PowerShell window.

### Step 2. Store the API key in Credential Manager (Windows)

```powershell
uv run --with keyring python -m keyring set cognee-team COGNEE_API_KEY
```

Paste the reader key at the hidden prompt and press Enter. The key is stored in Windows
Credential Manager under `cognee-team`.

### Step 3. Register the server with Copilot CLI (Windows)

Pick one.

**A. Rely on ProjectMeta's `.mcp.json`.** Did not work on macOS on 2026-10-08 (see the macOS
section). Use B.

**B. Register the server for your user (recommended).**

```powershell
copilot mcp add cognee -- cognee-mcp-launch
copilot mcp get cognee
```

### Step 4. Start Copilot and trust the folder (Windows)

Open a new PowerShell window, `cd` to your folder, run `copilot`, and trust the folder if asked.
Windows does not prompt for Credential Manager access.

<!-- screenshot: images/windows-04-trust-folder.png -->

### Step 5. Check the server is connected (Windows)

Run `/mcp list` in the session. Expected: `cognee` is listed as connected.

### Step 6. Verify (Windows)

1. Ask:

   ```text
   Use the cognee recall tool with search_type CHUNKS to search for "cognee team deployment".
   ```

2. Approve the tool when asked.
3. Expected: results, or the "Memory is still warming up" message on an empty graph.

<!-- screenshot: images/windows-06-recall-result.png -->

After you close the session (`/exit`), check that no `cognee-mcp` process is left running:

```powershell
Get-Process cognee-mcp
```

Expected: no output. If a process remains, report it against FR-0015 and stop it with
`Get-Process cognee-mcp | Stop-Process`.

### Troubleshooting (Windows)

Logs: `$env:USERPROFILE\.copilot\logs\` (not verified).

| Symptom | Cause | Fix |
| --- | --- | --- |
| The server connects, then drops at once | Unknown. The launcher now keeps a child process alive on Windows (FR-0015), so check whether `cognee-mcp` exited | Run `Get-Process cognee-mcp`, keep the log and report it against FR-0015. No workaround is documented yet |
| `Get-Process cognee-mcp` lists a process after the session ends | `cognee-mcp` did not exit when its parent stopped | Stop it with `Get-Process cognee-mcp \| Stop-Process` and report it against FR-0015 |
| `cognee` missing from `/mcp list` inside ProjectMeta | Workspace `.mcp.json` not loaded (seen on macOS; ProjectMeta FR-0203) | Use option B |
| `cognee-mcp is not installed or not on PATH` | `$env:USERPROFILE\.local\bin` is not on `PATH` | Run `uv tool update-shell`, open a new PowerShell window, start `copilot` again |
| `Missing COGNEE_API_KEY in keyring` | Step 2 not done | Repeat Step 2. Check Credential Manager for `cognee-team` |
| `recall` fails with `LLMAPIKeyNotSetError` | No LLM key on the team stack | Use `search_type` `CHUNKS`, `CHUNKS_LEXICAL` or `SUMMARIES` |

---

## Using it

- **`recall`** searches every dataset your key can read. Name a dataset to narrow it.
- **`cognify_status`** shows whether a dataset is still processing.
- **`remember`** with a reader key cannot write to the owner's datasets. It creates a dataset
  that only you can see. Load team documents with `scripts/cognee_ingest.py`.
- **`forget`** returns 403 with a reader key. This is intended.
- **Prompt mode (`copilot -p`)** loads workspace servers only in a trusted folder, and only when
  `GITHUB_COPILOT_PROMPT_MODE_WORKSPACE_MCP` is set (Copilot CLI changelog). User servers from
  option B load without it.
- **In ProjectMeta,** start Copilot with `copilot --disable-builtin-mcps`. The built-in
  `github-mcp-server` is vendor-hosted, and ProjectMeta's `AGENTS.md` (ADR-0002) prohibits
  vendor-hosted MCP servers. With the flag, `/mcp list` still lists it, marked `disabled`
  (seen 2026-10-08).

## After you change the fork

- **API or server code** runs in the Docker image. Rebuild and restart the stack as in the team
  guide. No client change is needed.
- **`cognee-mcp/` code** runs on your machine. Reinstall it, then start a new `copilot` session:

  ```bash
  uv tool install --reinstall --python 3.13 ./cognee-mcp
  ```

- The launcher runs the first `cognee-mcp` on `PATH`. A terminal with the fork's `.venv`
  activated runs the fork's development copy. Check with `which cognee-mcp` (macOS) or
  `Get-Command cognee-mcp` (Windows).

## Remove the integration

Option B only:

```bash
copilot mcp remove cognee
```

The keyring entry and the two tools are shared with other clients, such as Claude Code and
Claude Desktop. Remove them only if no other client uses them:

```bash
uv run --with keyring python -m keyring del cognee-team COGNEE_API_KEY
uv tool uninstall cognee-mcp
uv tool uninstall cognee-mcp-launch
```

## References

- [Team-local deployment guide](../../cognee-team-local-deployment.md): service, keys, ingest.
- [Claude Code guide](../claudeCode/cognee-integration-claudeCode.md) and
  [Claude Desktop guide](../claudeDesktop/cognee-integration-claudeDesktop.md): same tools and key.
- `copilot mcp --help` and the changelog shipped with Copilot CLI: config sources and folder trust.
- `scripts/cognee-mcp-launch/`: the launcher source.
- ProjectMeta `AGENTS.md`: MCP server policy (ADR-0002) and authorized tools (ADR-0014).
