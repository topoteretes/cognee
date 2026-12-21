# `.cogneeignore` — required at every ingested folder root

Cognee keeps files with no knowledge value (OS metadata, editor temp files,
caches, archives, binaries, credential files) out of datasets with layered
ignore rules. Since FR-0033, **every folder ingestion first reconciles a
`.cogneeignore` at the target root**: present, the ingest proceeds; missing,
Cognee offers to create one before anything is listed, scanned, or
previewed — or blocks with a structured, logged refusal.

## The layers (last match wins, gitignore syntax)

1. **Built-in defaults** — cross-platform deny list in
   `cognee/tasks/ingestion/ignore.py` (macOS/Windows/Linux OS junk, editor
   temps, tool caches, secret filenames, archives/binaries). Case-insensitive.
2. **Global** — `~/.cognee/.cogneeignore` on the server (team stack:
   `distributed/deploy/team/global.cogneeignore` mounted in).
3. **Root + nested** — `<root>/.cogneeignore`, then nested files shallow→deep.
4. **Inline `exclude`** — per-call patterns (SDK `exclude=`, CLI `--exclude`,
   folder-source options).

A file inside an ignored directory cannot be re-included with `!`. Patterns
without `/` match at any depth; a `/` anchors at the file's folder.
Cognee **never reads or edits `.gitignore`** — a `.gitignore` alone does not
satisfy the gate.

## When the file is missing

| Surface | Behaviour |
|---|---|
| UI folder source / SDK with files | Create standard template at the target root, or approve custom content (empty accepted) |
| CLI / team wrapper | Prompt on a TTY, or `--cogneeignore default\|custom\|deny` / `--cogneeignore-from <file>`; non-TTY without a flag blocks |
| SDK/REST/MCP without a choice | Blocked: `cogneeignore_denied` (400) with remediation, no dataset created |
| Deny / unwritable / invalid custom | Blocked (`cogneeignore_denied` / `_unwritable` / `_invalid`), logged, notified, no partial state |
| S3 / Drive / Dropbox folder | Creation attempted at the target with existing credentials on approve; read-only credentials block with manual-placement remediation |
| Managed repo clones | Exempt from creation; a committed `.cogneeignore` is honored read-only |
| uploads, named files, text, URLs, record connectors | No folder gate (no target root); built-in denies still apply to named/uploaded filenames |

Create one yourself any time:

```bash
cognee-cli ignore init <folder>    # standard template (or --from <file> for custom)
cognee-cli ignore check <folder>   # validity + how many files an ingest would keep
```

Generated files carry a `# cognee:generated v<N>` header; Cognee never
overwrites your file. Deleting the file later blocks folder syncs until
restored or replaced manually. On writable mounts the source view's
**Restore .cogneeignore** rewrites the recorded approved content. On the
team stack the `/sources` mounts are read-only in the container, so restore
cannot write there (the button is hidden; the error names the host path):
use **Download .cogneeignore** on the blocked tile (or
`cognee-cli ignore init <host-folder>`). Browsers strip leading dots from
download filenames, so the UI downloads `cogneeignore.zip` whose single
entry is exactly `.cogneeignore` — unzip it in the host folder at the slot
path named in the error (show hidden files if needed), then **Recheck** /
re-run Preview. A manually saved `cogneeignore` or `cogneeignore.txt` is
*not* recognized until renamed to `.cogneeignore`. If `cogneeignore.zip`
itself is sitting in the folder, the gate detects it and blocks with
`cogneeignore_compressed` instructions: unzip it in that folder first
(folder sync/add can then proceed) — Cognee never extracts it for you.

## Migration note

Programmatic directory ingests that relied on the old bypass now block until
the target root has a `.cogneeignore` — an empty file is valid. Pass
`cogneeignore_choice="default"` (or `"custom"` with
`custom_cogneeignore_text=...`) on `add()`/`remember()`, or seed the file.
Examples: `await cognee.remember("/path/to/folder", cogneeignore_choice="default")`.
