---
name: FR-0028-cognify-extraction-offload-to-network-llm-host
primary: cognee/modules/cognify/config.py
tests: [TBD - measurement FR; tests only if a code change follows]
skills: cognee-performance, cognee-ingestion, cognee-server
status: draft
priority: Low
sprint:
assignee:
completed_on:
completion_evidence:
workstream_action_item_ref:
---

# Feature Request: Measure graph extraction offloaded to a local LLM on a second machine

**ID:** FR-0028
**Status:** Draft
**Priority:** Low
**Raised by:** John Castano
**Date:** 2026-11-27
**Target milestone:**
**Sprint:**
**Assignee:**

---

> ## Design not yet approved — run `/grill-me` first
>
> Split out of [FR-0026](FR-0026-cognify-storage-throughput-and-llm-offload-experiments.md)
> (its old experiment 3) by that FR's grill-me on 2026-11-27, decision G1. Before any run that
> sends document text over the network, the human runs `/grill-me` against this FR and records
> the outcome in "Grill-me outcome". An implementation agent that finds that section empty MUST
> stop and tell the human.
>
> **Starts after FR-0026's store-step fix lands.** Before that, the store step (10-25 s per chunk)
> dominates every run and hides any extraction difference.

---

## Problem

On a 16 GB Mac (Docker VM 11.67 GiB), cognify with the local GLiNER extractor keeps GLiNER and
torch in the VM: about 1.6 GiB plus inference spikes. GLiNER extraction measured 2-8 s per chunk
in the FR-0025 run (2026-11-25), and the GLiNER demo extractor gives a smaller, closed-schema
graph than LLM extraction.

The operator has a second MacBook Pro running a local LLM that is reachable on the network. It is
not known whether pointing cognify's LLM extractor at that machine:

- lowers peak memory on the Mac under test enough to matter;
- keeps the per-chunk rate acceptable (LLM extraction makes about two generation calls per chunk:
  graph and summary, which on a laptop is usually slower than GLiNER);
- gives a better graph;
- works at all: the local model must return reliable structured (JSON) output.

Without a measurement the operator cannot decide whether to run a shared extraction host.

---

## Proposed Solution

A measurement on FR-0026's fixed sample dataset (`fr0026-sample`), with FR-0026's recommended
configuration (chunk batch, compaction) in place:

1. Run cognify with `extractor="llm"` (or `GRAPH_EXTRACTOR=llm`) and `LLM_PROVIDER`, `LLM_MODEL`,
   `LLM_ENDPOINT` pointed at the second machine. Embeddings stay local (the fastembed default or
   the configured provider; not the remote host).
2. Record the same metrics as FR-0026's stack runs (seconds per chunk for the first and last 100
   chunks of `report`, store-step seconds per chunk, peak `docker stats` memory, `OOMKilled`), plus
   extraction seconds per chunk, the structured-output failure rate, and the model, runtime and
   transport used.
3. Compare the extracted entities against the GLiNER run on three documents.
4. Record a recommendation: keep GLiNER, offload, or use offload only for some document types.

No code change is expected. If the runs show one is needed (for example, a structured-output
mode setting for the runtime), it is described here and approved at the grill-me first.

---

## User Stories

- As an **operator with a second machine**, I want **to know whether offloading extraction to it
  helps** so that **I can decide whether to run a shared extraction host**.
- As a **Cognee operator on a 16 GB Mac**, I want **to know how much memory offloading frees**
  so that **I can tell whether it lets the stack run alongside my other work**.

---

## Acceptance Criteria

- [ ] `/grill-me` outcome is completed before any run that sends document text to the second
  machine.
- [ ] FR-0026's store-step fix is merged and its recommended configuration is used for every run.
- [ ] The runtime (Ollama, LM Studio, MLX, ...), model and version, and transport (plain HTTP on
  the LAN, or a tunnel) are recorded.
- [ ] The same metrics as FR-0026's stack runs are reported for the offloaded run on
  `fr0026-sample`, next to FR-0026's GLiNER result.
- [ ] Structured-output reliability is reported: the number of chunks whose extraction failed or
  fell back, out of the total.
- [ ] Extracted entities are compared against the GLiNER run on three named documents (counts and
  a short sample, never document text beyond entity names).
- [ ] A recommendation is recorded with the numbers behind it.
- [ ] No credentials or document text are written to this FR or its evidence logs.

---

## Scope

### In scope

- The measurement above, on `fr0026-sample`, with the existing `llm` extractor and an
  `LLM_ENDPOINT` on the second machine.
- Documenting the setup steps in the team guide if the recommendation is to offload.

### Out of scope

- Changing the store step (FR-0026) or the run lifecycle (FR-0027).
- Offloading embeddings.
- Running the full `git-repository-prose` dataset.
- Changing the default extractor or weakening the approved-provider check in code.
- A shared multi-user extraction service (a follow-on, if the result is positive).

---

## Affected Components

| File or module | Change type | Notes |
| -------------- | ----------- | ----- |
| `cognee/modules/cognify/config.py` | Verify | `resolve_extractor()`; `extractor="llm"` regardless of credentials |
| `cognee/infrastructure/llm/` | Verify | Provider and structured-output settings for the chosen runtime (`LLM_INSTRUCTOR_MODE`, `STRUCTURED_OUTPUT_FRAMEWORK`) |
| `distributed/deploy/team/cognee_team.py` | Verify | Provider check against `COGNEE_APPROVED_LLM_PROVIDERS` (default `anthropic`) |
| `distributed/deploy/team/docker-compose.yml` | Verify | Which `LLM_*` variables reach the container |
| `docs/guides/cognee-team-local-deployment.md` | Modify (if offload is recommended) | Setup and measured rates |

---

## Architecture Notes

- Data flow: the Mac under test chunks and stores as today; each chunk's extraction call goes to
  the second machine's runtime over HTTP; embeddings and both databases stay on the Mac under test.
- The store step is unchanged by this experiment; any throughput difference comes from the
  extraction step alone, which is why it runs after FR-0026.
- Local runtimes vary in structured-output support. LM Studio needs an explicit
  `LLM_INSTRUCTOR_MODE`; Ollama's endpoint is the bare host unless the instructor framework is
  used (see CLAUDE.md "LLM Provider Configuration").
- No new dependency is expected (`ollama` extra only if the Ollama provider is chosen).

---

## Security Considerations

- The run sends document text from the Mac under test to a second machine over the network. Over
  plain HTTP it is readable on the LAN. Use a tunnel or restrict the run to non-sensitive
  documents, and decide against the employer's data-handling rules before running it (grill-me).
- The sample dataset must not contain secrets (the repository ingest already passes the gitleaks
  preflight).
- The team helper's provider check (`cognee_team.py check`) fails when `LLM_API_KEY` is set and
  the provider is not in `COGNEE_APPROVED_LLM_PROVIDERS` (default `anthropic`). Running a local
  provider means setting that variable for the check in the operator's shell; do not weaken the
  default in code.
- The second machine's runtime must not be exposed beyond the LAN or tunnel used for the test.
- No credentials are written to this FR or to the evidence logs. Logs contain counts, timings and
  entity names only.

---

## Testing Requirements

### Unit tests

- None expected (measurement only). If a code change is approved, its tests are defined then.

### Integration tests

- None expected.

### Manual verification steps

1. Confirm FR-0026's recommended configuration is deployed on the Mac under test.
2. On the second machine, start the runtime and model; record runtime, model, version and the
   structured-output mode used. Confirm reachability and transport from the Mac under test.
3. Set `LLM_PROVIDER`, `LLM_MODEL`, `LLM_ENDPOINT` (and `COGNEE_APPROVED_LLM_PROVIDERS` in the
   shell for `check`), restart the stack, and run cognify with `extractor="llm"` on
   `fr0026-sample` using FR-0026's 5-minute evidence loop.
4. Record metrics, structured-output failures, and the three-document entity comparison.
5. Record the recommendation in this FR.

---

## Open Questions

| Question | Best guess / status |
| -------- | ------------------- |
| Which runtime and model run on the second machine (Ollama, LM Studio, MLX)? | [unresolved] |
| Is traffic encrypted (tunnel) or plain HTTP on the LAN? | [unresolved] - decide at grill-me against data-handling rules |
| Does the model return reliable structured (JSON) output for cognify's graph model? | [unresolved] - the run measures it |
| Does the remote host keep up with two generation calls per chunk? | Expected slower than GLiNER's 2-8 s; [unresolved] |
| Which documents form the three-document entity comparison? | [unresolved] - pick from `fr0026-sample` at grill-me |

---

## Grill-me outcome

**Status: NOT DONE. Runs that send document text to the second machine are blocked until the
human completes this section.**

| Field | Value |
| ----- | ----- |
| Grill-me session date | |
| Run by | |
| Option chosen | |
| Additional requirements (binding) | |
| Requirements that replace text above | |
| Open Questions still unresolved | |

---

## Context Handover — Memory Check

Skip: `workstream_action_item_ref` is empty and this work order is not part of a named MVP sprint.

---

## References

- [FR-0026](FR-0026-cognify-storage-throughput-and-llm-offload-experiments.md) - origin (old
  experiment 3, grill-me decision G1), the sample dataset and the metrics this FR reuses.
- [FR-0025](archive/FR-0025-sequential-cognify-processing-low-memory.md) - GLiNER memory and rate
  measurements on the 16 GB Mac.
- `cognee/modules/cognify/config.py` - `resolve_extractor()`.
- `distributed/deploy/team/cognee_team.py` - approved-provider check.
