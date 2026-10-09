---
name: FR-0010-local-extraction-apple-gpu-mps-option
primary: cognee/tasks/graph/gliner_demo/extractor.py
tests: cognee/tests/unit/tasks/graph/test_gliner_device.py
skills: cognee-server
status: draft
priority:
sprint:
assignee:
completed_on:
completion_evidence:
workstream_action_item_ref:
---

# Feature Request: Let local GLiNER extraction use the Apple GPU (MPS) when run natively on macOS

**ID:** FR-0010
**Status:** Draft
**Priority:**
**Raised by:** John Castano
**Date:** 2026-10-07
**Target milestone:**
**Sprint:**
**Assignee:**

---

## Problem

Keyless local extraction (the GLiNER demo extractor) runs on the CPU only. On a 16 GB Apple-silicon Mac the CPU sits near 800-1100% during an ingest while the GPU stays idle (observed 2026-10-07 on the team stack; the host CLI run was not measured for GPU use).

Why it is CPU-only, verified in the source and on the machine:

- `cognee/tasks/graph/gliner_demo/extractor.py:105` loads the model with `AutoExtractor.from_pretrained(model_name)`. No device is passed and nothing moves the model afterwards. In the `gliner2` library, `resolve_device` (`joint_ie/scoring.py:121`) returns the device the model is already on when none is requested, so the model stays on the CPU.
- The team service runs in Docker. Docker Desktop on macOS runs containers in a Linux VM and does not pass the Apple GPU through. The container's PyTorch is `2.14.1+cpu` and reports `cuda False`, `mps False`.
- The host environment (`.venv`, PyTorch 2.13.0, arm64) reports `torch.backends.mps.is_built()` and `is_available()` both `True`, so the hardware path exists when cognee runs natively.
- There is no cognee setting for the device. `CognifyConfig` (`cognee/modules/cognify/config.py`) has `graph_extractor`, `gliner_auto_install` and `gliner_torch_index_url` only.

Cost of not doing this: long ingests. The 51-file, 17 MB `HR-Docs` folder did not finish on the team stack, whose single worker was killed for lack of memory several times (see References). The CPU time of one document ran from about 2 seconds to over 60 seconds in the container log. Whether a GPU would help is not known (see Open Questions), so this FR asks for the option and a measurement, not for a promised speed-up.

---

## Proposed Solution

Add an opt-in setting that selects the device for the GLiNER extractor, default unchanged (CPU). Proposed name: `GLINER_DEVICE`, values `cpu` (default), `mps`, `cuda`, `auto`. After the model is loaded in `load_extractor`, move it to the chosen device and make inference inputs follow it. Fall back to the CPU with a logged warning when the requested device is not available, so a missing GPU never fails an ingest.

Add a short measurement step to the acceptance work: time the same documents on `cpu` and `mps` on the host and record both, so the decision to recommend `mps` rests on numbers.

The Docker team stack cannot use this. The FR is for runs on the host (the CLI, or a server started natively). The guide must say so plainly.

[TBD: whether `fastembed` (ONNX Runtime, created at `FastembedEmbeddingEngine.py:139` with no providers) should get the same treatment. Split it into its own FR if the GLiNER measurement shows the embeddings matter.]

---

## User Stories

- As a **developer running cognee natively on an Apple-silicon Mac**, I want **to select the GPU for local extraction** so that **an ingest can finish faster, if the GPU is faster for this model**.
- As a **user of the Docker team stack**, I want **the guide to state that the container cannot use the Mac GPU** so that **I do not spend time trying to configure it**.
- As a **maintainer**, I want **a safe fallback to the CPU** so that **a wrong setting does not break ingestion**.

---

## Acceptance Criteria

- [ ] With `GLINER_DEVICE` unset, behaviour is unchanged: the model loads on the CPU, no new warning.
- [ ] With `GLINER_DEVICE=mps` on a host where `torch.backends.mps.is_available()` is true, the loaded GLiNER model's parameters are on `mps`, and extraction returns a result for a sample document.
- [ ] With `GLINER_DEVICE=mps` where MPS is not available, the extractor loads on the CPU and logs one warning naming the requested and the used device. Ingestion still completes.
- [ ] An invalid value (for example `gpu`) raises a clear configuration error naming the allowed values.
- [ ] The logged "GLiNER model ... ready" line (or a new line) states the device in use.
- [ ] A recorded comparison of the same set of documents on `cpu` and `mps` on one host (wall time and peak memory), stored in this FR under a "Measurement" heading. The FR states the result either way, including "no faster".
- [ ] `.env.template` and the team guide document the setting and state that Docker on macOS cannot use the GPU.
- [ ] Unit tests listed under Testing Requirements pass; `ruff check` and `ruff format` are clean on changed files.

---

## Scope

### In scope

- A `GLINER_DEVICE` setting with `cpu | mps | cuda | auto`, read through the existing config layer.
- Moving the loaded `gliner2` extractor to the chosen device, with CPU fallback and a log line.
- A measurement on one Apple-silicon Mac, recorded in this FR.
- Documentation: `.env.template` and `docs/guides/cognee-team-local-deployment.md`.

### Out of scope

- GPU access inside Docker on macOS (not possible with Docker Desktop).
- Changing the team compose stack or the image's PyTorch build.
- `fastembed` GPU/CoreML use (separate FR if needed).
- Lowering memory use of the worker, `data_per_batch` exposure in `remember`, and the ingest script's PDF scan gap. Those are separate items (see References).
- LLM-based extraction.

---

## Affected Components

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `cognee/tasks/graph/gliner_demo/extractor.py` | Modify | After `AutoExtractor.from_pretrained` (line 105), move the model to the resolved device; log the device; keep the load and inference locks |
| `cognee/modules/cognify/config.py` | Modify | Add `gliner_device: str = "cpu"` to `CognifyConfig` (env `GLINER_DEVICE`), include it in `to_dict()` |
| `cognee/tasks/graph/gliner_demo/install.py` | Review | It installs CPU-only torch from `GLINER_TORCH_INDEX_URL` (default `https://download.pytorch.org/whl/cpu`). [TBD: whether that wheel on macOS includes MPS; the host `.venv` torch 2.13.0 does] |
| `.env.template` | Modify | Document `GLINER_DEVICE` |
| `docs/guides/cognee-team-local-deployment.md` | Modify | One short note: the Docker stack is CPU-only on macOS; the setting applies to native runs |
| `cognee/tests/unit/tasks/graph/test_gliner_device.py` | New | Device selection and fallback tests with a fake extractor and a patched `torch.backends.mps` |

---

## Architecture Notes

- **Data flow:** unchanged apart from where tensors live. `extract_batch` already runs under `asyncio.to_thread` with a process-wide inference lock (`extractor.py:5-6`, `:59-60`), so one batch runs at a time. Device moves must happen once, inside the load lock.
- **New config key:** `GLINER_DEVICE`. Default `cpu`, so existing deployments are unaffected.
- **New dependency:** none. `torch` is already required by the GLiNER path.
- **Public API:** none changed. One new environment variable.
- **Memory:** Apple-silicon CPU and GPU share unified memory, so MPS does not by itself lower memory pressure. Do not claim it does. Measure peak memory in the comparison.
- **ADR impact:** running natively on the host departs from ADR-0027's containment decisions (read-only `/sources` mounts, server-side path and ignore enforcement). The FR adds a setting and does not change the team stack. [TBD: whether recommending native runs in the guide needs an ADR note.]
- **Known unknowns:** PyTorch's MPS backend lacks some operators and falls back to the CPU for them. The model already falls back from `sdpa` to `eager` attention (RuntimeWarning from `gliner2/models/boundary/model.py:1147` on both the container and the host). Whether MPS is faster for this DeBERTa-based model is not known.

---

## Security Considerations

- Accepts a configuration string only, validated against a fixed list. No user-supplied input reaches a path or a command.
- No change to authentication, secrets, network access or file system access.
- No new dependency.
- The GPU path keeps extraction local, so no document text leaves the machine, consistent with ADR-0027 decision 12.

---

## Testing Requirements

### Unit tests

- `GLINER_DEVICE` unset or `cpu`: the extractor is not moved; no warning.
- `mps` with `torch.backends.mps.is_available()` patched true: `.to("mps")` (or the library's equivalent) is called once on load, and the device is logged.
- `mps` with MPS patched unavailable: loads on the CPU, one warning, no exception.
- `auto`: picks `mps`, then `cuda`, then `cpu` in a documented order, with availability patched for each case.
- Invalid value: raises the configuration error naming the allowed values.
- The load runs once per model name (existing cache behaviour) and the device move does not repeat per batch.

### Integration tests

- On an Apple-silicon host with MPS available (skipped elsewhere): extract entities from a short sample text with `GLINER_DEVICE=mps` and with `cpu`; both return results with the same entity labels. [TBD: exact scores may differ slightly; compare labels, not scores.]

### Manual verification steps

1. On the host, run the sampler loop used in the 2026-10-07 test (`ps` RSS plus `vm.swapusage`) while ingesting the same five PDFs with `GLINER_DEVICE=cpu`, then with `mps`. Record elapsed time, peak memory and swap in this FR.
2. Watch GPU use in Activity Monitor (Window > GPU History) during the `mps` run and note whether it rises.
3. Set `GLINER_DEVICE=mps` on a machine without MPS (or patch it) and confirm the warning and a completed ingest.
4. Confirm the Docker team stack is unchanged: `cognee_team.py check` exits 0 and the container still reports `mps False`.

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| Is MPS faster than the CPU for this model on Apple silicon? | [unresolved] Measure; operator fallbacks and the `eager` attention path may erase the gain |
| Does `gliner2` accept a device argument at load time, or must the model be moved after loading? | [unresolved] `AutoExtractor.from_pretrained(..., **kwargs)` forwards kwargs; `resolve_device` honours an explicit device. Read the library to choose the cleaner call |
| Does MPS lower peak memory? | Probably not (unified memory). [unresolved] Measure |
| Does the CPU-index torch wheel that `install.py` installs include MPS on macOS? | [unresolved] The host `.venv` torch does; check what `install.py` produces on a clean machine |
| Should `fastembed` get a CoreML or GPU provider too? | [unresolved] Separate FR if the measurement shows embeddings are a meaningful share of the time |
| Is a native run acceptable under ADR-0027 for sensitive datasets (HR, security)? | [unresolved] Human decision |

---

## Context Handover — Memory Check

Skip: `workstream_action_item_ref` is empty and this work-order is not part of a named MVP sprint.

---

## References

- Source checks, 2026-10-07: `cognee/tasks/graph/gliner_demo/extractor.py:105`, `cognee/modules/cognify/config.py:24-36`, `.venv/lib/python3.13/site-packages/gliner2/joint_ie/scoring.py:121`, `FastembedEmbeddingEngine.py:139`.
- Machine checks, 2026-10-07: container `torch 2.14.1+cpu cuda False mps False`; host `.venv` `torch 2.13.0 mps built True, available True, arm64`.
- The memory findings that prompted this question (not part of this FR): worker killed by the kernel at about 6.9 GB resident during `HR-Docs` ingest; the host CLI run of five PDFs peaked at about 4.5 GiB resident and grew macOS swap by about 4 GB; Docker VM swap raised from 1 GiB to 4 GiB.
- [FR-0006](FR-0006-host-allowlist-and-ui-default-login-removal.md): context on the team stack.
- ADR-0027 (ProjectMeta `docs/adr/0027-adr-cognee-vendor-mcp-exception.md`): decision 12 (keyless local mode) and the containment decisions.
