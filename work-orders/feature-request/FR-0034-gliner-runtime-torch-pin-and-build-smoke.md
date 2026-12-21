---
name: FR-0034-gliner-runtime-torch-pin-and-build-smoke
primary: cognee/tasks/graph/gliner_demo/install.py
tests: cognee/tests/unit/tasks/graph/test_gliner_install.py
skills: cognee-ingestion, cognee-server
status: implemented
priority: High
sprint: Q4-2026
assignee: John Castano
completed_on: 2026-12-21
completion_evidence: >-
  Evidence: pyproject.toml gliner extra torch>=2.1,<2.16 (uv.lock specifier-only
  churn, no version bumps); Dockerfile bake step followed by fail-fast
  DebertaV2Model/torch.jit import smoke; cognee_team.py run_checks GLiNER probe;
  test_gliner_install.py::test_gliner_extra_pins_torch_below_jit_script_removal.
  Team-deploy + gliner-install suites green in the FR-0033 final combined run.
workstream_action_item_ref:
---

# Feature Request: Pin GLiNER torch below the `torch.jit.script` removal and smoke-test the baked runtime at build time

**ID:** FR-0034
**Status:** Implemented
**Priority:** High
**Raised by:** John Castano
**Date:** 2026-12-21
**Target milestone:**
**Sprint:** Q4-2026
**Assignee:** John Castano

---

## Problem

On the team stack (keyless, GLiNER extraction), every cognify run indexed
chunks successfully but entity extraction failed with
`ValueError: Could not find DebertaV2Model ... transformers 4.57.6`.
Root cause, verified in the running container: the image bakes the GLiNER
runtime via `gliner_demo/install.py` (`Dockerfile` bake step), which resolved
`torch>=2.1,<3` from the `gliner` extra to torch 2.16.0+cpu at build time.
Torch 2.16 removed the public `torch.jit.script`, which
`transformers.models.deberta_v2.modeling_deberta_v2` uses as a decorator at
import — so the import fails, transformers wraps it as "could not find
DebertaV2Model", and keyless graph extraction is silently broken for every
dataset (chunk search keeps working, masking the failure).

## Proposed Solution

Pin the extra, fail fast at build, and probe at deploy check:

1. `gliner` extra: `torch>=2.1,<2.16` (with the reason commented), `uv lock`
   refreshed (specifier-only churn).
2. Dockerfile: after the GLiNER bake step, run an import smoke
   (`torch.jit.script` exists + `DebertaV2Model` importable) so a broken
   runtime fails the build, not a user's cognify run.
3. `cognee_team.py check`: run the same probe in the API container and report
   a rebuild remediation on failure.

## Acceptance Criteria

- [x] `gliner` extra pins `torch<2.16` — Evidence: `pyproject.toml` gliner extra; `test_gliner_extra_pins_torch_below_jit_script_removal`.
- [x] `uv.lock` refreshed with no unrelated version changes — Evidence: lock diff is specifier-line churn only.
- [x] Dockerfile fails the build when the baked runtime cannot import DeBERTa-v2 — Evidence: `Dockerfile` smoke RUN after the bake step.
- [x] `cognee_team.py check` probes the GLiNER runtime in-container — Evidence: `run_checks` probe with rebuild remediation.

## Scope

In scope: pin, lockfile, build smoke, deploy-check probe, tests above.
Out of scope: GLiNER model/extractor behaviour changes; migrating the bake
step into `uv sync --extra gliner` (kept as-is; the CPU-index torch path in
`install.py` is deliberate).

## References

- FR-0033 addendum (live GLiNER failure during team-stack verification)
- `cognee/tasks/graph/gliner_demo/install.py` (runtime installer reading the extra)
- `Dockerfile` bake step; `distributed/deploy/team/cognee_team.py` `run_checks`
