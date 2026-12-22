---
name: cognee-release-deps
description: Review and widen the Cognee SDK's pyproject.toml dependency limits before a release, rebuild uv.lock, test new and older versions, and open a draft PR against dev by default. Use for dependency updates, upper-bound reviews and release rehearsals.
---

# Refresh Cognee release dependencies

Invoking this skill alone requests the full refresh, including a draft PR
against `dev` once local checks pass. Honor explicit overrides to the target
branch or PR status. For a dry run, rehearsal, or review-only request, report
the findings locally without pushing or opening a PR.

Work from a clean branch of current `origin/dev` in a separate worktree. Follow
`AGENTS.md` for the Linear key, architecture checks and sign-off. Check for an
existing refresh PR first. Scope the refresh to the root SDK. The MCP server,
connectors and integrations have their own locks and release schedules.

## Review the public dependency ranges first

Start with the root `pyproject.toml`. Use the repository's PyPI settings in
a clean environment without secrets, resolver overrides or a local `.env`.
Read `requires-python` and pass every supported minor to the inventory.

```sh
uv run --no-project --python 3.12 --exclude-newer '2 days' --with packaging \
  python .agents/skills/cognee-release-deps/scripts/list_bound_updates.py \
  3.10 3.11 3.12 3.13 3.14
```

The report probes stable releases for the host platform without resolving
transitive dependencies. The Release Test Workflow includes the Linux report
in its job summary. Reported candidates alone do not fail the job. Review
other OS markers, exact pins, duplicate
requirements across extras and `tool.uv.constraint-dependencies` separately.
Check comments, git history, upstream changes and Cognee call sites for each
blocked upgrade. Group coupled packages such as RDFLib and OWL-RL.

1. Widen the relevant upper bounds in `project.dependencies` and
   `project.optional-dependencies` in small groups. Keep existing minimums,
   exclusions, markers, extras, Python support and intentional pins. A major
   release or a 0.x minor needs explicit API and behavior checks.
2. Resolve each group with `uv lock --upgrade-package NAME` for each member,
   check age, then test the feature with the extra installed. Verify the
   actual version used. A resolver can silently select the old version.
3. If the newest release fails, test earlier eligible releases down to the
   previous range. Record the first failure and keep the highest passing line.
   Defer migrations to a separate change. Only tighten a public range for a
   reproduced incompatibility, in the affected extra where possible.
4. Rerun the inventory. Explain every remaining blocker. If no widening is
   safe, report the evidence before proposing any lock-only refresh.

## Rebuild the root lock after editing the ranges

```sh
set -e
uv lock --upgrade --resolution highest
uv run --no-project --python 3.12 python scripts/check_dependency_age.py
uv lock --check
git diff origin/dev -- pyproject.toml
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

## Test installed packages and the lock

Build a wheel with `uv build --wheel --exclude-newer '2 days'`. Install that
wheel in a clean environment with the changed extras and
`uv pip install --exclude-newer '2 days'`. Repeat in a separate environment
with the previous direct versions from dev as constraints, including on
Python 3.10. Run `uv pip check` and the same feature tests in both. Include
pytest plugin startup with the CI extras. Verify the wheel's `Requires-Dist`
metadata preserves older versions and admits the newly tested ones.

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
      cognee/tests/unit/ci/test_dependency_bounds.py \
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
unchanged dev. `uv sync --dry-run` checks resolution only.

For a lock-specific regression, isolate the responsible update. Use
`uv lock --upgrade-package 'name==verified-version'` to select the newest
passing release in the lock alone. Recheck age, compatibility and the failed
path. Record what failed and why the version was held back. Do not mask
failures, raise minimums, or silently disable an extra to make the tests pass.

## Submit

Skip empty or timestamp-only churn. After local checks pass, push the
signed-off branch and open one draft PR with `gh pr create --draft --base dev`
unless the user specified otherwise. Update an existing PR for the same
refresh in place and preserve its status unless asked to change it. Include
the old and new public ranges, selected versions by Python, deferred upgrades,
lockfile changes, actual tests and any remaining CI coverage.
Verify the PR base, head, draft status and CI results. Investigate failures before calling
it release-ready. A lock-only hold protects locked installs. Flag any
incompatibility still possible for PyPI users separately. Leave merging and
releasing to the maintainer.
