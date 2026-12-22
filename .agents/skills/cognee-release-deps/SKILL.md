---
name: cognee-release-deps
description: Widen Cognee SDK dependency limits in two passes, rebuild uv.lock, test old and new versions, open a draft PR against dev and follow CI through dependency regression fixes. Use for dependency updates, upper-bound reviews and release rehearsals.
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

The report probes direct requirements for the host platform. It permits
prereleases only for requirements already specifying one, such as OpenTelemetry
logging. Review those separately and prefer stable releases. Run from the
repository root and review
other OS markers, exact pins, duplicates across extras and
`tool.uv.constraint-dependencies` separately.
Check comments, git history, upstream changes and Cognee call sites for each
blocked upgrade. Group coupled packages such as RDFLib and OWL-RL.

## Pass 1 — widen and record blockers

Save the inventory and the versions selected on dev. Widen upper bounds in
`project.dependencies` and `project.optional-dependencies` in small related
groups. Preserve minimums, exclusions, markers, extras, Python support and
intentional pins. Resolve with `uv lock --upgrade-package NAME` for each
member, check age before installing, then exercise the affected feature.
Verify which versions actually ran on each Python branch.

For every blocked or unexpectedly old selection, record the desired version,
the package imposing the constraint and the observed failure. Inspect the
resolver explanation and `uv tree --locked --invert --package NAME` to find
the parent. Keep proposed caps and lock holds provisional.

## Pass 2 — retry against the changed dependency graph

Re-resolve the complete graph with `uv lock --upgrade --resolution highest`
and rerun the inventory. Revisit every blocker from pass 1, including
transitive dependencies absent from the report. Try the newer parent and
child together. Remove provisional holds one at a time and check for
dependencies the new parent dropped. Confirm the expected versions actually
resolve together and retest the affected paths after each change.

- When a small change such as a public import or call signature works across
  the supported range, implement it with a regression test. Exercise the old
  and new releases, including the minimum where feasible.
- A failing historical combination alone does not justify a new dependency
  or ceiling for everyone. Before tightening a published range, reproduce the
  failure on the final graph and try a consumer that already uses the newest
  version. Keep tooling and CI restrictions in the lock when possible.
- If support requires a migration or breaks older consumers, defer it. Test
  earlier eligible releases and keep the highest passing line. Document the
  exact failing combination, affected users and any remaining trade-off.

If another change unblocks a previously tested group, revisit that group
before finalizing. Stop when no tested change improves the result. Explain
the remaining blockers, including any lock-only refresh.

## Rebuild the root lock after editing the ranges

```sh
set -e
uv lock --upgrade --resolution highest
uv run --no-project --python 3.12 python .agents/skills/cognee-release-deps/scripts/check_dependency_age.py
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
Python 3.10. Run wheel probes outside the checkout with no inherited
`PYTHONPATH`. Check `cognee.__file__` and the installed dependency versions
to catch accidental imports from the checkout or another environment.
Run `uv pip check` and the same feature tests in both. Verify the wheel's
`Requires-Dist` metadata preserves older versions and admits the new ones.

Exercise real plugin startup with the CI extras in a clean process. Block
outbound connections and remove credentials. Check default initialization
before applying test mocks or telemetry opt-outs that could hide failures.
For DeepEval, use `cognee/tests/e2e/deepeval/pytest_consumer_check.py`
outside the project's pytest configuration, which disables its plugin.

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

## Check what CI will miss

For each widened range and risky transitive change, identify the Cognee
operation at risk. Record the newest eligible version a fresh wheel install
can select, the locked version and the job or local command exercising that
operation. Include extras, Python-specific selections and relevant service
versions. Use installed package metadata and job logs as evidence. A green
job can use an older image, skip the extra or mock the changed API.

Where coverage is missing, run a focused integration or end-to-end test
with the newest eligible version in an isolated environment. Apply the same
48-hour rule. Reuse existing evidence for combinations already exercised.
Check actual outputs for representative inputs, including optional paths
that call the changed API. Two examples illustrate the gaps to look for.

- With pgvector, distinguish the Python client from the PostgreSQL extension.
  Write and read back vector and halfvec values through Cognee.
- With DeepEval, score a known correct and incorrect answer through Cognee's
  adapter. Exercise an optional judge with its required inputs. Inspect
  scores, reasons and stored results for errors hidden as zero or null.

Keep real clients out of unit tests. Use authorized services and synthetic
data. If credentials or infrastructure are unavailable, report the unverified
operation and version. Compare failures with dev before attributing them
to an upgrade. Keep unrelated pre-existing defects separate.

## Submit

Skip empty or timestamp-only churn. After local checks pass, push the
signed-off branch and open one draft PR with `gh pr create --draft --base dev`
unless the user specified otherwise. Update an existing PR for the same
refresh in place unless a fresh comparison was requested. Preserve its status
unless asked to change it. Include the old and new public ranges, versions
selected by Python, what the second pass unlocked, remaining holds and their
scope, actual tests and outstanding CI coverage.
Flag any incompatibility still possible for PyPI users after a lock-only hold.

## Follow CI through completion

After publishing, record the tested base and head SHAs and verify draft
status. Monitor all checks for that commit, including jobs created later
by dependent workflows.

```sh
gh pr view "$pr" --json baseRefName,baseRefOid,headRefOid,isDraft,mergeable
gh pr checks "$pr" --watch --interval 60
gh pr checks "$pr" --json workflow,name,bucket,state,link
```

Allow time for checks to register. Verify the latest workflow runs for the
head SHA and confirm the PR still points to it. Missing, cancelled, skipped
or approval-blocked coverage is not a pass. Report what did not run and why.
Never mark a draft ready just to trigger checks.

For each failure, group jobs by their first shared error. Inspect the failing
step with `gh run view --job "$job_id" --log-failed`. Check which checkout,
Python, OS, extras and actual package versions ran. A job may install an old
release or resolve dependencies outside the lock.

1. Reproduce the failing test on the candidate and the unchanged base with
   matching settings. Compare recent base runs for the same failure. Repeat
   an intermittent case on unchanged inputs when useful. A passing retry
   alone cannot establish flakiness. Check for shared state and timing.
2. Isolate suspected updates by changing one package or coupled group in a
   disposable environment. Verify that reverting it clears the failure and
   restoring it brings the failure back where reproducible.
3. For a dependency regression, apply the smallest compatible fix or hold,
   add a regression test where appropriate, and repeat the affected second-pass,
   age, audit and compatibility checks. Push to the same branch and monitor
   the new head from the start.
4. For a pre-existing failure, suspected flake or infrastructure issue, record
   evidence and job links. Use a targeted retry only when authorized and useful.
   Avoid unrelated edits, weakened assertions and repeated retries to get green.
   Label inconclusive failures as unresolved and explain what blocks diagnosis.

Before recommending a merge, reconcile the final CI logs with the coverage
record. Run any missing targeted checks above on the final head. Fetch the
latest target branch and check for conflicts or overlapping updates. If the
dependency graph changed upstream, preserve those changes, repeat resolution
and verification, and follow CI on the updated head. Report the
SHA, checks passed, failures, uncovered combinations, fixes and remaining
uncertainty. Leave merging and releasing to the maintainer.
