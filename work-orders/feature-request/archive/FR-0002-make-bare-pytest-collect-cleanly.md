---
name: FR-0002-make-bare-pytest-collect-cleanly
primary: pyproject.toml
tests: cognee/tests/unit/, cognee/tests/integration/
skills: lint-compliance
status: implemented
priority: Medium
sprint: Q4-October-2026
assignee: John Castano
completed_on: 2026-10-02
completion_evidence: "Bare `uv run pytest --collect-only` collects 8959 tests with 0 errors. Neptune tests skip cleanly. Orphaned summarization test deleted. 9 __init__.py files added."
workstream_action_item_ref:
---

# Feature Request: Make bare `uv run pytest` collect cleanly so runbooks stop reporting false failures

**ID:** FR-0002
**Status:** Implemented
**Priority:** Medium
**Raised by:** Local runbook validation of the `securityReview` branch ([docs/guides/local-macos-m2-securityreview-setup.md](../../docs/guides/local-macos-m2-securityreview-setup.md), step 10), 2026-10-02
**Date:** 2026-10-02
**Target milestone:** Q4-2026
**Sprint:** Q4-October-2026
**Assignee:** John Castano

---

## Problem

The step-10 command in the local-setup runbook lists its nine test paths on
separate lines **without shell line continuations**. zsh therefore executed
`uv run pytest -q` with zero path arguments and then tried to run each test path as
its own command:

```zsh
uv run pytest -q
  cognee/tests/unit/shared/test_telemetry_dataset_names.py
  ...
# zsh: permission denied: cognee/tests/unit/shared/test_telemetry_dataset_names.py
# zsh: no such file or directory: cognee/tests/unit/api/v1/improve/...
```

Because `testpaths = ["cognee/tests"]` ([pyproject.toml:320-323](../../pyproject.toml)),
the bare invocation collected the **entire** library test tree instead of the nine
intended files, and aborted with 7 collection errors.

Those 7 errors are pre-existing rot, not regressions, and they surface only because a
runbook accidentally triggers whole-tree collection. Three distinct defects:

1. **Two Neptune scenario tests build a live adapter at module import.**
   `cognee/tests/test_neptune_analytics_graph.py:15` and
   `cognee/tests/test_neptune_analytics_hybrid.py:22` call
   `NeptuneGraphDB(graph_id)` / `NeptuneAnalyticsAdapter(graph_id)` at module scope with
   `graph_id = os.getenv("GRAPH_ID", "")`. With no credentials, the adapter rejects the
   empty ID at
   [adapter.py:90-91](../../cognee/infrastructure/databases/graph/neptune_driver/adapter.py)
   and collection aborts.

2. **One orphaned test imports a fixture module that no longer exists.**
   `cognee/tests/tasks/summarization/summarize_code_test.py:3` imports
   `cognee.tests.tasks.graph.code_graph_test_data_generation`. That module is absent
   from the working tree *and* from all git history, and the test is the only file in its
   directory.

3. **Four test files collide on basename between `unit/` and `integration/`.** None of
   the containing directories has an `__init__.py`, so pytest's default `prepend` import
   mode derives the module name from the basename alone and one file shadows the other:

   | basename | `unit/` copy | `integration/` copy |
   |---|---|---|
   | `test_get_triplet_datapoints` | `unit/modules/memify_tasks/` | `integration/tasks/` |
   | `test_bm25_retriever` | `unit/modules/retrieval/` | `integration/retrieval/` |
   | `test_only_context_prompt` | `unit/modules/retrieval/` | `integration/retrieval/` |
   | `test_add_data_points` | `unit/tasks/storage/` | `integration/tasks/` |

   Collection order makes `integration/` import first, so it is the **`unit/` copy that
   errors** and **81 tests never run** (5 + 7 + 27 + 42) whenever both trees are
   collected in one process.

CI never sees any of this: every workflow passes an explicit path
(`basic_tests.yml`, `integration_tests.yml`, `graph_db_tests.yml`, `e2e_tests.yml`),
so `cognee/tests/tasks/` and the top-level `test_neptune_*.py` are never exercised.

**Cost of not fixing it:** the first person to follow a runbook with a malformed
multi-line command gets 7 scary errors and cannot tell which are real. On 2026-10-02
that cost roughly two hours of triage to prove the FR-0001 telemetry work was already
green (54 passed). `cognee/tests/README.md` documents the breakage but undercounts it,
so it cannot be trusted as a workaround.

---

## Proposed Solution

Make bare `uv run pytest` collect with zero errors, and correct the two documents that
misdescribe the current state.

Concretely: turn the four colliding `unit/` directories and the four colliding
`integration/` directories into real packages by adding `__init__.py` at each level
between the test file and `cognee/tests/`. pytest's `prepend` mode then walks the
package chain and derives fully-qualified module names
(`cognee.tests.unit.modules.retrieval.test_bm25_retriever` versus
`cognee.tests.integration.retrieval.test_bm25_retriever`), which are unique. This
requires **no file renames**, so no CI workflow or documentation reference changes.

Defer the Neptune adapter construction out of module scope into a fixture or the test
body, so collection never validates configuration, and gate the tests with a
`skipif` on required config following the existing `has_llm_api_key()` precedent at
[cognee/tests/tasks/translation/providers_test.py:17-23](../../cognee/tests/tasks/translation/providers_test.py).
Delete the orphaned summarization test. Then correct `cognee/tests/README.md` and fix the
runbook's missing line continuations.

**An alternative was tested and rejected:** `--import-mode=importlib` in `addopts`
resolves all four collisions (89 tests collect cleanly, verified), but it breaks
[cognee/tests/deployment/conftest.py:15](../../cognee/tests/deployment/conftest.py) with
`ModuleNotFoundError: No module named 'mcp_harness'`. `mcp_harness` is
`cognee/tests/deployment/mcp_harness.py`, a same-directory module imported as a bare
top-level name; it resolves only because `prepend` mode injects that directory into
`sys.path`. Do not retry this without also fixing that import.

---

## User Stories

- As a **developer following a setup runbook**, I want a documented test command that
  cannot be silently mis-parsed by the shell, so that a mistyped line produces one clear
  error instead of seven misleading ones.
- As a **maintainer bisecting a regression**, I want bare `uv run pytest` to collect
  cleanly, so that "0 collected" unambiguously means "nothing to run" rather than
  "collection aborted".
- As a **reviewer of the `securityReview` branch**, I want telemetry/CLI tests to be
  provably green (54 passed) without cross-contamination from unrelated Neptune and
  integration modules, so that FR-0001 sign-off is trustworthy.

---

## Acceptance Criteria

- [ ] Bare `uv run pytest` completes collection with **0 collection errors** (currently 7).
- [ ] The four formerly-erroring `unit/` files each collect successfully, totalling
      **81** tests (5 + 7 + 27 + 42) that previously did not run.
- [ ] CI gate regression check: `uv run pytest cognee/tests/unit/` still collects
      **7847** tests — the count observed on 2026-10-02 before any change. This suite
      runs alone, so the collisions do not affect it today; it must not regress.
- [ ] The FR-0001 targeted suite still reports **54 passed**:
      `cognee/tests/unit/shared/test_telemetry_dataset_names.py`,
      `test_telemetry_tracking.py`, `test_telemetry_identity.py`,
      `test_telemetry_pseudonymization.py`, `cognee/tests/test_telemetry.py`,
      `test_improve_orchestration.py::test_telemetry_puts_session_ids_under_the_sanitized_key`,
      `test_remember_improve_result.py::test_telemetry_never_carries_raw_session_ids`,
      `cognee/tests/cli_tests/cli_unit_tests/test_cli_main.py`,
      `cognee/tests/cli_tests/cli_unit_tests/test_telemetry_command.py`.
- [ ] `test_neptune_analytics_graph.py` and `test_neptune_analytics_hybrid.py` **skip**
      (not error) when `GRAPH_ID` is unset, and construct adapters only when required
      config is present.
- [ ] `cognee/tests/README.md` states seven failing modules, four colliding basenames,
      and 81 hidden tests, and no longer claims a bare `uv run pytest` "does not
      currently finish".
- [ ] The step-10 command in `docs/guides/local-macos-m2-securityreview-setup.md` uses
      shell line continuations; running it verbatim emits no
      `zsh: permission denied` and no `zsh: no such file or directory`.
- [ ] `uv run ruff check .` and `uv run ruff format --check .` pass.

---

## Scope

### In scope

- Add 9 `__init__.py` files to make the colliding `unit/` and `integration/` directories
  importable as packages (exact list in Affected Components).
- Move Neptune adapter construction out of module scope; add a config-based `skipif`
  guard plus an optional `pytest.importorskip("langchain_aws")`.
- Delete `cognee/tests/tasks/summarization/summarize_code_test.py`.
- Correct the stale counts and the "run a path" caveat in `cognee/tests/README.md`
  (lines 32-38).
- Add `\` line continuations to the step-10 pytest command in the runbook
  (`docs/guides/local-macos-m2-securityreview-setup.md:157-166`).

### Out of scope

- **The `pytest-asyncio 0.21.2` pin** at `pyproject.toml:207` and the
  `asyncio.iscoroutinefunction` / `asyncio.get_event_loop_policy` deprecation warnings it
  emits on Python 3.14 (2,385,269 warnings on a whole-tree run). Pre-existing, capped
  deliberately at `<0.22`, and a dependency-policy decision rather than a collection
  failure. Raise a separate FR.
- **Fixing the `mcp_harness` import in `deployment/conftest.py`.** It is fragile — it
  depends on pytest injecting `cognee/tests/deployment/` into `sys.path` — but it is not
  a collection failure under `prepend` mode, and nothing in this work changes that mode.
  Track separately.
- Renaming any test file, or restructuring the `unit/` / `integration/` layout.
- Wiring the two Neptune tests into CI. They are currently referenced by no workflow;
  adding them is a separate decision about AWS credentials in CI.
- Any change to `testpaths` itself.

---

## Affected Components

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `cognee/tests/unit/__init__.py` | New | Package root for the `unit/` tree |
| `cognee/tests/unit/modules/__init__.py` | New | |
| `cognee/tests/unit/modules/retrieval/__init__.py` | New | Fixes `test_bm25_retriever`, `test_only_context_prompt` |
| `cognee/tests/unit/modules/memify_tasks/__init__.py` | New | Fixes `test_get_triplet_datapoints` |
| `cognee/tests/unit/tasks/__init__.py` | New | |
| `cognee/tests/unit/tasks/storage/__init__.py` | New | Fixes `test_add_data_points` |
| `cognee/tests/integration/__init__.py` | New | Package root for the `integration/` tree |
| `cognee/tests/integration/retrieval/__init__.py` | New | |
| `cognee/tests/integration/tasks/__init__.py` | New | |
| `cognee/tests/test_neptune_analytics_graph.py` | Modify | Defer `NeptuneGraphDB(graph_id)` from line 15; add `skipif` guard |
| `cognee/tests/test_neptune_analytics_hybrid.py` | Modify | Defer `NeptuneAnalyticsAdapter(...)` from lines 22-23; add `skipif` guard |
| `cognee/tests/tasks/summarization/summarize_code_test.py` | Delete | Imports a module absent from tree and all git history |
| `cognee/tests/README.md` | Modify | Correct counts at lines 32-38; remove stale caveat |
| `docs/guides/local-macos-m2-securityreview-setup.md` | Modify | Add `\` continuations to step 10, lines 157-166 |

Reference only, no change expected:

| File or module | Why it matters |
|----------------|----------------|
| `pyproject.toml:320-323` | `testpaths = ["cognee/tests"]` — why a bare `pytest` collects everything |
| `cognee/infrastructure/databases/graph/neptune_driver/adapter.py:90-91` | `validate_graph_id` rejects the empty ID |
| `cognee/tests/tasks/translation/providers_test.py:17-23` | The `has_llm_api_key()` `skipif` convention to follow |
| `cognee/tests/deployment/conftest.py:15` | Fragile `mcp_harness` import; constrains the fix options |

---

## Architecture Notes

**Data flow:** none. This is test-infrastructure only; no runtime, API, or graph change.

**New dependencies:** none.

**New config keys / environment variables:** none. The work *reads* the existing
`GRAPH_ID` (and AWS region/credential env vars) to decide whether to skip; it does not
introduce a new knob. Consider a `has_neptune_config()` helper mirroring
`has_llm_api_key()`, colocated with the tests that use it.

**Public API changes:** none.

**ADR required:** no. No significant design decision — the alternatives were evaluated
and one was measured and rejected.

### Why `__init__.py` and not `--import-mode=importlib`

`--import-mode=importlib` was tested directly and **fails**. It fixes the four
collisions, but pytest no longer injects `cognee/tests/deployment/` into `sys.path`, so
`from mcp_harness import (...)` in `deployment/conftest.py:15` raises
`ModuleNotFoundError`. Adopting it would require changing that import as well — a
repo-wide semantic change to justify a four-file problem.

The `__init__.py` approach is a no-op for module resolution outside the affected
subtrees: for a test file at `unit/foo/test_bar.py` where `foo/` has no `__init__.py`,
pytest still stops at `foo/` and imports `test_bar` exactly as today.

### Scope of the package change is deliberately narrow

`cognee/tests/deployment/` must **not** get an `__init__.py` as part of this work. Doing so
would push `deployment/conftest.py`'s basedir up to the repo root and break the
`mcp_harness` import by the same mechanism described above.

Adding `__init__.py` to `unit/` and `unit/modules/` also changes two conftest module
names from the bare `conftest` to `cognee.tests.unit.conftest` and
`cognee.tests.unit.modules.conftest`. This is harmless: five bare `conftest` modules
already coexist today (`unit/tasks/presort/`, `unit/modules/provenance/`,
`integration/tasks/connectors/`, `deployment/`, `e2e/docker_compose/`) with no collection
error, and this change neither adds nor removes any.

**Performance / scaling:** collection of `cognee/tests/unit/` currently takes ~65s for
7847 tests. Whole-tree collection aborts after ~125s today; after this change it will
proceed past collection, which is the intended outcome. No test runtime changes.

---

## Security Considerations

None identified for the change itself. It touches test files, test package markers, and
two Markdown documents — no production code, no auth or session state, no secrets, no
outbound requests, no new dependencies, no change to filesystem access patterns.

Two notes for the implementer:

- The two Neptune tests read AWS credentials and a Neptune graph identifier from the
  environment. Do not hardcode, log, or echo any of that while adding the guard. Keep
  the skip reason generic (for example `"requires Neptune Analytics configuration"`),
  matching the existing `has_llm_api_key()` style, so the skip message never discloses
  configuration values.
- `deployment/conftest.py` is deliberately left untouched. Do not "tidy" its
  `mcp_harness` import while in these files; changing it is out of scope and would
  require re-validating the deployment suite.

---

## Testing Requirements

This work-order changes the test harness, so its own regression surface is the suite
itself. There is no new feature logic to unit-test; the verification is that existing
tests collect and run.

### Unit tests

No new test modules are required. Instead, add or extend a guard test asserting the
Neptune skip behaviour, so the fix cannot silently regress:

- `test_neptune_analytics_graph.py` / `test_neptune_analytics_hybrid.py`: assert the
  module **skips** (exit code 0, no collection error) when `GRAPH_ID` is unset, and that
  no adapter is constructed at import time.
- Assert the two files are importable with no `GRAPH_ID` and no AWS env vars set —
  importing must not raise.

### Integration tests

- No new integration tests.
- Re-run the existing integration suites that own the colliding basenames to confirm
  they still execute: `cognee/tests/integration/tasks/`,
  `cognee/tests/integration/retrieval/`.
- Re-run the FR-0001 targeted suite (54 tests) to confirm the telemetry/CLI work is
  untouched.

### Manual verification steps

1. Confirm the pre-change baseline before editing:
   ```bash
   uv run pytest -q --collect-only cognee/tests/unit/ | tail -2
   # expect: 7847 tests collected
   ```
2. Add the 9 `__init__.py` files (empty files).
3. Confirm bare collection is now clean:
   ```bash
   uv run pytest -q --collect-only
   # expect: 0 errors; the four formerly-erroring unit files now collect 81 tests
   ```
4. Confirm the CI gate did not regress:
   ```bash
   uv run pytest -q --collect-only cognee/tests/unit/ | tail -2
   # expect: 7847 tests collected (unchanged)
   ```
5. Confirm the Neptune files skip rather than error:
   ```bash
   env -u GRAPH_ID uv run pytest -q cognee/tests/test_neptune_analytics_graph.py \
     cognee/tests/test_neptune_analytics_hybrid.py
   # expect: skipped, exit code 0, no NeptuneAnalyticsConfigurationError
   ```
6. Confirm the targeted FR-0001 suite is green (expect 54 passed):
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
7. Confirm the deployment suite still collects (the `mcp_harness` guard):
   ```bash
   uv run pytest -q --collect-only cognee/tests/deployment/
   ```
8. Confirm the runbook command now runs verbatim with no shell errors, and update
   `cognee/tests/README.md` lines 32-38.
9. Lint: `uv run ruff check .` and `uv run ruff format --check .`

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| Does making `unit/` a package break any unit test that relied on `prepend`-mode `sys.path` injection for a sibling-module import? | Unverified. Step 4 above is the guard: the `unit/` count must stay 7847. If it shifts, investigate `unit/` imports of non-`.py`-suffixed siblings. |
| Should the orphaned `summarize_code_test.py` be deleted, or should a replacement `code_graph_test_data_generation()` fixture be authored to restore coverage for `summarize_code`? | Decision taken: **delete**. The fixture module is absent from the working tree and from all git history, so nothing can be restored, and the test is alone in its directory. Authoring new fixture logic is out of scope. Revisit if `summarize_code` coverage is wanted later. |
| Should the two Neptune tests be wired into a CI workflow (they are referenced by none)? | Out of scope. `test_suites.yml:202` and `release_test.yml:97` install the `neptune` extra but never name these files. Wiring them is a separate decision about AWS credentials in CI. |
| Will `pytest.importorskip("langchain_aws")` be useful, given `langchain_aws` is installed in the dev venv? | Partly. It is **not** the load-bearing guard: the observed failure is `validate_graph_id("")`, not a missing package, and the `neptune` extra (`pyproject.toml:141`) is installed locally. Keep it only to protect environments that omit the extra; the `skipif` on config is what fixes this bug. |
| Should `testpaths` be narrowed so a bare `pytest` cannot collect the credential-gated trees? | Rejected for now. Narrowing `testpaths` would change what `uv run pytest` means repo-wide and could surprise contributors who rely on it; making whole-tree collection actually work is the better outcome. Revisit if new credential-gated modules appear. |
| Should `cognee/tests/README.md`'s "16 top-level test files referenced by no workflow" claim be re-verified while editing that file? | Unverified and not asserted by this work-order. The observed count of 72 top-level `test_*.py` files matches the README's 72. Leave the 16 claim alone unless the implementer has time to check it. |

---

## References

- Runbook with the malformed step 10: [docs/guides/local-macos-m2-securityreview-setup.md](../../docs/guides/local-macos-m2-securityreview-setup.md)
- Test layout, known-broken collection, and credential-guard conventions: [cognee/tests/README.md](../../cognee/tests/README.md)
- Preceding work-order for the telemetry change under validation: [FR-0001-keyed-telemetry-pseudonymization.md](FR-0001-keyed-telemetry-pseudonymization.md)
- Security review that raised the telemetry findings: [docs/code-review/cognee-fork-security-review.md](../../docs/code-review/cognee-fork-security-review.md)
- `testpaths` setting that triggers whole-tree collection: [pyproject.toml:320-323](../../pyproject.toml)
- Graph-ID validation that raises at adapter construction: [cognee/infrastructure/databases/graph/neptune_driver/adapter.py](../../cognee/infrastructure/databases/graph/neptune_driver/adapter.py)
- CI's `importorskip`-on-extras convention, and the note that the unit suite moved to OS-matrix legs: [.github/workflows/basic_tests.yml:40-55](../../.github/workflows/basic_tests.yml)
- Credential-guard precedent to follow: [cognee/tests/tasks/translation/providers_test.py](../../cognee/tests/tasks/translation/providers_test.py)
