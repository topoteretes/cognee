# Optional Developer Setup: Build and Test the Fork on macOS (Apple Silicon)

Date: 2026-10-02
Updated: 2026-11-13

> **This is an optional developer runbook, not the team setup.** To run the team service
> (headless API in Docker plus MCP clients), follow
> [cognee-team-local-deployment.md](cognee-team-local-deployment.md). Use this runbook only to
> build the fork from source, run its test suites, or work on the code. The file name is kept so
> existing links still work.

This runbook compiles, installs, and tests this fork's checkout, including telemetry
pseudonymization (FR-0001) and test-collection fixes (FR-0002), on a local Mac laptop. Run every
command from the root of your own clone, on the branch you are working on.

## 1) Capacity check (your machine)

- Current repo size: about 1.2 GiB
- Current virtual environment size: about 912 MiB

Conclusion:

- Keep at least 20 GiB free during setup to avoid cache/build pressure.

## 2) Expected footprint (planning)

Typical ranges for this repository on macOS:

- Repo clone: 1 to 2 GiB
- Python virtual environment (dev): 1 to 3 GiB
- UV/pip caches during install/build: 2 to 8+ GiB
- Optional local model/runtime downloads (GLiNER/torch/fastembed): 1 to 3 GiB additional

Safe planning target:

- 10 to 15 GiB total working headroom for standard dev/test flow
- 20+ GiB headroom if you install all extras and run model-heavy examples

## 3) Prerequisites

Install system tools:

- Xcode Command Line Tools
- Homebrew
- uv
- Python 3.14 (the root project supports 3.10 to 3.14)

```bash
xcode-select --install
brew update
brew install uv python@3.14
uv --version
python3 --version
```

Python versions differ by component. The root project (`requires-python = ">=3.10,<3.15"`) works
on 3.10 to 3.14, so this runbook uses 3.14 for core development. `cognee-mcp`
(`requires-python = ">=3.10,<3.14"`) supports 3.13 at most. If you install or run `cognee-mcp`, use
Python 3.13 or lower, for example `uv tool install --python 3.13 ./cognee-mcp`. Operators who only
run the team service should follow the canonical guide's Python range instead.

## 4) Check out your working branch

```bash
cd <path-to-your-cognee-clone>   # the directory that contains pyproject.toml
git fetch --all --prune
git branch --show-current        # confirm which branch you are on
git switch <your-branch>         # or stay on the current one
```

Use `origin` (the team fork) for fetch and push; `upstream` is fetch-only. See
[cognee-fork-upstream-sync.md](cognee-fork-upstream-sync.md) for the remotes.

If your branch already contains staged work, do not reset it.

## 5) Isolate caches (recommended)

This avoids global cache lock contention. Keep the cache outside the repo so it
is never scanned by `uv build`:

```bash
mkdir -p "$HOME/.cache/uv-cognee"
export UV_CACHE_DIR="$HOME/.cache/uv-cognee"
```

`.local-cache/`, `.tmp/` and `.venv*` are excluded from the sdist in
`pyproject.toml` and gitignored, so an in-repo cache is tolerated, but it slows
`uv build` and is not recommended.

(Optional) persist for your shell session profile.

## 6a) Delete and recreate the `.venv`

Use this when the environment is corrupted, a failed `uv sync` left it
half-installed, or you changed Python versions. `uv sync --reinstall`
reinstalls packages but keeps the existing `.venv`; deleting it gives a clean
start.

1. Leave the environment if it is active (the prompt shows `(.venv)`):

   ```bash
   deactivate
   ```
2. Stop stale uv processes that can hold the cache lock:

   ```bash
   pgrep -fl "uv (sync|run|build)" || echo "none running"
   ```

   Kill any listed PID with `kill <pid>`.
3. Delete the environment from the repo root:

   ```bash
   cd "$(git rev-parse --show-toplevel)"
   rm -rf .venv
   ```

   `rm -rf` is permanent and cannot be undone. Run `pwd` first to confirm you
   are in the repo root. The `.venv` holds only installed packages, so no
   source files or `.env` settings are lost.
4. Recreate the environment with the macOS build flags and cache outside the
   repo, all in the same terminal session:

   ```bash
   export UV_CACHE_DIR="$HOME/.cache/uv-cognee"
   source scripts/macos_psycopg2_env.sh
   uv sync --dev --all-extras --python 3.14
   ```

   If you hit a `psycopg2` build error saying `pg_config executable not found`,
   see [D) psycopg2 build failure](#d-psycopg2-build-failure-pg_config-executable-not-found).

   `uv sync` creates `.venv` automatically when it is missing. Use
   `--python 3.10` to `--python 3.14` to pick a supported version (see
   `requires-python` in `pyproject.toml`).
5. Activate and verify:

   ```bash
   source .venv/bin/activate
   python --version
   python -c "import cognee, psycopg2; print('imports ok')"
   ```

If the rebuild fails on a package that was already downloaded, clear that
package's cache entry instead of the whole cache:

```bash
uv cache clean psycopg2
```

To wipe the uv cache completely (re-downloads everything, several GiB):

```bash
uv cache clean
```

## 7) Compile package artifacts (build)

```bash
uv build
ls -lh dist
```

Expected outputs:

- one wheel (.whl)
- one source archive (.tar.gz)

## 8) Install the built wheel in an isolated runtime venv (optional but recommended)

```bash
python3 -m venv .venv-runtime
source .venv-runtime/bin/activate
python -m pip install --upgrade pip
python -m pip install dist/cognee-*.whl --force-reinstall
python -c "import cognee; print('cognee import ok')"
deactivate
```

This validates that build artifacts install cleanly outside editable dev mode.
After `deactivate` you are back on the bare shell — reactivate the dev
environment before continuing:

```bash
source .venv/bin/activate
```

## 8b) Install cognee-cli globally from your build (optional)

By default `cognee-cli` is only available inside the project `.venv`. To make
it available system-wide — across all workspaces, IDEs, and terminals
regardless of which virtual environment is active — install it from the wheel
you built in step 7:

```bash
uv tool install dist/cognee-*.whl --force-reinstall
```

This installs `cognee-cli` into `~/.local/bin/` (uv adds this to `PATH`
automatically). Verify from any terminal:

```bash
which cognee-cli
cognee-cli --version
```

Do not run `uv tool install cognee` here: that installs the upstream package
from PyPI, which does not contain this fork's changes. To pick up later
changes, rebuild with `uv build` and rerun the install command above.

## 8c) Install document ingestion support (`docs` extra)

If you followed step 6a, `uv sync --dev --all-extras` already installed this
— nothing further to do. This section is for a minimal/production install
that skips `--all-extras` and wants PDF/Word/PowerPoint/Excel ingestion added
back deliberately:

```bash
uv sync --extra docs
# or, outside uv:
pip install -e ".[docs]"
```

This adds `AdvancedPdfLoader` (layout/table-aware PDF extraction via
`unstructured`, falling back to the naive `PyPdfLoader` on failure) and
`UnstructuredLoader` (native `.docx`/`.doc`/`.odt`/`.xlsx`/`.xls`/`.ods`/
`.pptx`/`.ppt`/`.odp`/`.rtf`/`.html`/`.eml`/`.msg`/`.epub` ingestion).

Deliberately **not** installed: `docling`/`docling-full`. It pulls in torch
and `transformers` (multi-GB) for a quality gain over `unstructured` that
isn't established for this use case — see
[ADR-0002](../adr/0002-adr-use-docs-extra-for-document-ingestion.md) for the
full comparison and the residual audio/video transcription gap this doesn't
solve.

Verify:

```bash
python -c "from cognee.infrastructure.loaders.supported_loaders import supported_loaders; print('advanced_pdf_loader' in supported_loaders, 'unstructured_loader' in supported_loaders)"
```

Expected: `True True`

## 9) Configure telemetry pseudonym key for local validation

Generate and export a key:

```bash
export TELEMETRY_PSEUDONYM_KEY="$(python3 -c "
import base64, secrets
print(base64.b64encode(secrets.token_bytes(32)).decode())
")"
```

Validate new FR-0001 behavior:

```bash
source .venv/bin/activate
cognee-cli telemetry pseudonym Q3_layoff_plan_FINAL.docx
```

Expected output pattern:

```text
hmac:<32 hex chars>
```

## 10) Run targeted FR-0001 test suite

Keep the trailing `\` on every line: without them zsh runs `pytest` with no
path arguments and then tries to execute each test path as its own command.

```bash
uv run pytest -q \
  cognee/tests/unit/shared/test_telemetry_dataset_names.py \
  cognee/tests/unit/shared/test_telemetry_tracking.py \
  cognee/tests/unit/shared/test_telemetry_identity.py \
  cognee/tests/unit/shared/test_telemetry_pseudonymization.py \
  cognee/tests/test_telemetry.py \
  cognee/tests/unit/api/v1/improve/test_improve_orchestration.py::test_telemetry_puts_session_ids_under_the_sanitized_key \
  cognee/tests/unit/api/v1/remember/test_remember_improve_result.py::test_telemetry_never_carries_raw_session_ids \
  cognee/tests/cli_tests/cli_unit_tests/test_cli_main.py \
  cognee/tests/cli_tests/cli_unit_tests/test_telemetry_command.py
```

Known-good result from this branch:

- 57 passed

If uv cache locking recurs, run through the venv Python entrypoint:

```bash
.venv/bin/python -c "
import pytest, sys
sys.exit(pytest.main(['-q',
  'cognee/tests/unit/shared/test_telemetry_dataset_names.py',
  'cognee/tests/unit/shared/test_telemetry_tracking.py',
  'cognee/tests/unit/shared/test_telemetry_identity.py',
  'cognee/tests/unit/shared/test_telemetry_pseudonymization.py',
  'cognee/tests/test_telemetry.py',
  'cognee/tests/unit/api/v1/improve/test_improve_orchestration.py::test_telemetry_puts_session_ids_under_the_sanitized_key',
  'cognee/tests/unit/api/v1/remember/test_remember_improve_result.py::test_telemetry_never_carries_raw_session_ids',
  'cognee/tests/cli_tests/cli_unit_tests/test_cli_main.py',
  'cognee/tests/cli_tests/cli_unit_tests/test_telemetry_command.py',
]))
"
```

## 11) Verify bare pytest collection (FR-0002)

Bare `pytest` now collects the full test tree with zero collection errors.
This was broken before FR-0002 (7 collection errors from Neptune adapter
construction at import time, an orphaned test, and basename collisions between
`unit/` and `integration/`).

```bash
uv run pytest -q --collect-only 2>&1 | tail -3
```

Expected: `8959 tests collected` (or similar), 0 errors. Neptune tests skip
rather than error when `GRAPH_ID` is unset:

```bash
env -u GRAPH_ID uv run pytest -q \
  cognee/tests/test_neptune_analytics_graph.py \
  cognee/tests/test_neptune_analytics_hybrid.py
```

Expected: `2 skipped`, exit code 0.

## 12) Optional smoke tests

CLI memory API:

```bash
uv run cognee-cli remember "Cognee turns documents into AI memory."
uv run cognee-cli recall "What does cognee do?"
```

API server:

```bash
uv run python -m cognee.api.client
```

## 13) Footprint verification commands

Run after install/build/test:

```bash
df -h /
du -sh .
du -sh .venv
du -sh "$UV_CACHE_DIR"
```

## 14) Troubleshooting

### A) uv lock timeout

Symptom:

- Install or pytest hangs or times out around UV cache locks.

Actions:

1. Isolate the cache outside the repo:

   ```bash
   export UV_CACHE_DIR="$HOME/.cache/uv-cognee"
   ```
2. Ensure no stale uv jobs are running:

   ```bash
   ps -ef | grep -E "uv run|uv sync" | grep -v grep
   ```
3. Stop stale processes if required: `kill <pid>`
4. Re-run install/tests.

### B) Limited disk space

Actions:

1. Keep at least 20 GiB free.
2. Remove stale local build/test artifacts:

   ```bash
   rm -rf dist .pytest_cache .local-cache "$HOME/.cache/uv-cognee"
   ```
3. Re-run sync/build.

### C) Missing telemetry key behavior

- If `TELEMETRY_PSEUDONYM_KEY` is unset, cognee auto-creates a local key file
  at `~/.cognee/.telemetry_key` with mode `0600`.
- Invalid key format (not valid base64 or fewer than 32 decoded bytes) causes
  fail-closed behavior: telemetry events are dropped silently.

### D) psycopg2 build failure (`pg_config executable not found`)

Symptom:

- `uv sync --dev --all-extras --reinstall` fails on `psycopg2` build with
  missing `pg_config`.

Cause:

- `--all-extras` includes `cognee[postgres]`, which needs source `psycopg2`.
  On Python 3.14 the build often falls back to source, so `pg_config` and the
  OpenSSL linker paths must be in the shell.

Actions:

1. Ensure libpq is installed:

   ```bash
   source scripts/macos_psycopg2_env.sh
   ```
2. Ensure build flags are present in current shell:

   ```bash
   echo "$LDFLAGS"
   echo "$CPPFLAGS"
   echo "$PKG_CONFIG_PATH"
   ```
3. Verify:

   ```bash
   command -v pg_config
   ```
4. Re-run:

   ```bash
   uv sync --dev --all-extras --reinstall
   ```
5. To avoid repeating this in every new terminal, add this line to `~/.zshrc`
   (use the absolute repo path):

   ```bash
   source /path/to/cognee/scripts/macos_psycopg2_env.sh
   ```

If the error is instead `ld: library 'ssl' not found`, the OpenSSL linker
flags are missing from the current shell. Re-run
`source scripts/macos_psycopg2_env.sh` in the same terminal, confirm
`echo "$LDFLAGS"` lists `openssl@3`, then retry.

Alternative for local-only lightweight setup:

```bash
uv sync --dev --extra postgres-binary --reinstall
```

### E) `uv build` fails with `Invalid tar file` / `external symlinks are not allowed`

Symptom:

- `uv build` reports the source distribution includes a virtual environment,
  usually from `.local-cache/uv/builds-v0/...`.

Cause:

- A repo-local `UV_CACHE_DIR` was packed into the sdist.

Actions:

1. Update your branch so it includes the `pyproject.toml` entries that exclude `.local-cache`,
   `.tmp` and `.venv*` from the sdist.
2. Prefer a cache outside the repo:

   ```bash
   export UV_CACHE_DIR="$HOME/.cache/uv-cognee"
   ```
3. Remove the stale in-repo cache:

   ```bash
   rm -rf .local-cache
   ```
4. Re-run:

   ```bash
   uv build
   ```

## 15) Validation checklist (FR-0001, FR-0002)

- [ ] Build artifacts present in `dist/`
- [ ] `cognee-cli telemetry pseudonym <value>` prints `hmac:<32 hex>`
- [ ] FR-0001 targeted tests pass (57 expected)
- [ ] Bare `pytest --collect-only` completes with 0 errors (FR-0002)
- [ ] Neptune tests skip cleanly when `GRAPH_ID` is unset
- [ ] No ruff lint or format errors in changed files
