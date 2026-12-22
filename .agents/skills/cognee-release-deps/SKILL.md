---
name: cognee-release-deps
description: Refresh the root Cognee Python SDK lockfile before a release, test compatible upgrades across supported Python versions, and prepare a PR to dev. Use for release dependency sweeps and lockfile rehearsals.
---

# Refresh Cognee release dependencies

Work from a clean branch of current `origin/dev` in a separate worktree. Follow
`AGENTS.md` for the Linear key, architecture checks and sign-off. Check for an
existing refresh PR first. Scope the refresh to the root SDK. The MCP server,
connectors and integrations have their own locks and release schedules.

## Rebuild

Keep `pyproject.toml` unchanged. Respect Python markers, extras, security
exclusions and upper bounds. A newer lock must still allow consumers to
install older compatible versions. Use the repository's PyPI settings in a
clean environment without secrets, resolver overrides or a local `.env`.

```sh
set -e
uv lock --upgrade --resolution highest
uv run --no-project --python 3.12 python scripts/check_dependency_age.py
uv lock --check
git diff --exit-code origin/dev -- pyproject.toml
```

`--upgrade` re-resolves the full graph. Review the resolver output and the diff
against `origin/dev`. Look for downgrades, removed packages, new sources,
major upgrades and changes in Python-specific selections. Check upstream
compatibility notes for risky changes. Keep separate versions selected for
older Python interpreters. Report blockers to upgrading constrained packages.

Check age **before syncing** and after every re-resolution. Every PyPI file,
including transitive dependencies and the pinned Enola package, must be at
least 48 hours old. Stop on missing evidence. A new wheel for an older version
still counts. Never edit hashes or timestamps. The separate Latest Libraries
workflow deliberately exercises younger releases and cannot approve a lock.

Compare `uv audit --locked --output-format json` on clean dev and on the
candidate. It exits nonzero for findings. Distinguish those reports from
lookup failures. Compare package names and advisory IDs, then check affected
Python versions. Investigate new findings even if the total falls. If a fix
requires a newer Python, keep the compatible version on the older interpreter
and verify the newer branches still upgrade. Report remaining advisories.

## Test the candidate

Run from the repository root. Use separate environments for each supported
minor. Match the range in `requires-python` and the license matrix in
`.github/workflows/pre_test.yml`.

```bash
set -e
for version in 3.10 3.11 3.12 3.13 3.14; do
  (
    export UV_PROJECT_ENVIRONMENT="$PWD/.venv-$version"
    uv sync --locked --python "$version" --extra dev
    uv pip check --python "$UV_PROJECT_ENVIRONMENT/bin/python"
    uv sync --locked --python "$version" --all-extras --dry-run
    "$UV_PROJECT_ENVIRONMENT/bin/python" -m pytest -q \
      cognee/tests/unit/ci/test_dependency_age.py \
      cognee/tests/integration/infrastructure/llm/test_openai_compatible_client_timeout.py
  )
done
uv sync --locked --extra dev
uv run --no-sync ty check .
uv run --no-sync ruff check .
```

Install all extras and run `scripts/check_license_compatibility.py` on each
supported Python where feasible. The Linux CI matrix does this with
`uv sync --locked --all-extras --no-install-project` in separate environments.

Run the unit suite with the extras used by the OS jobs in
`.github/workflows/test_suites.yml` and the setup action. Match the mock
provider and in-process database settings in
`.github/workflows/test_different_operating_systems.yml`. Run locally in
one process or isolate each shard on its own runner. Some tests share
database paths even across worktrees. Exercise changed
adapters and keyless end-to-end paths, including real SDK clients only in
integration or end-to-end tests. Compare failures with the same command on
unchanged dev. A dry run checks resolution only.

For a regression, isolate the responsible update. Use
`uv lock --upgrade-package 'name==verified-version'` to select the newest
passing release in the lock alone. Recheck age, compatibility and the failed
path. Record what failed and why the version was held back. Do not mask
failures, raise minimums, or silently disable an extra to make the tests pass.

## Submit

Skip empty or timestamp-only churn. For a rehearsal, report the diff and
stop before publishing. When a PR is requested and the candidate passes local
checks, push the signed-off branch and open one PR targeting `dev`. Include
the dependency changes, holds, actual tests and any remaining CI coverage.
Verify the PR base, head and CI results. Investigate failures before calling
it release-ready. A lock-only hold protects locked installs. Flag any
incompatibility still possible for PyPI users separately. Leave merging and
releasing to the maintainer.
