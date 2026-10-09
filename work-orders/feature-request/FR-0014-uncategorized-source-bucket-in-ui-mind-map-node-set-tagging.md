---
name: FR-0014-uncategorized-source-bucket-in-ui-mind-map-node-set-tagging
primary: scripts/cognee_ingest.py
tests: cognee/tests/unit/deploy/test_cognee_ingest.py
skills: cognee-server
status: draft
priority:
sprint:
assignee:
completed_on:
completion_evidence:
workstream_action_item_ref:
---

# Feature Request: Give ingested datasets a source tag so the UI mind map does not show everything as "Uncategorized"

**ID:** FR-0014
**Status:** Draft
**Priority:**
**Raised by:** John Castano
**Date:** 2026-10-07
**Target milestone:**
**Sprint:**
**Assignee:**

---

> ## REQUIRED BEFORE IMPLEMENTATION: run `/grill-me`
>
> This FR was raised as a question, not a settled design. The human must run the
> `/grill-me` skill against this document and record the outcome under "Grill-me outcome"
> before any implementation starts. An implementation agent must not start while that section
> reads "NOT DONE". The questions that most need grilling are in Open Questions.

---

## Problem

In the Cognee UI mind map, each of the four team datasets shows dozens to hundreds of entities under a group called "Uncategorized". The user asked what this means and whether it resolves over time, for example with a more powerful LLM or another cognify run. (The count and the exact screen were reported by the user. They were not observed in this investigation.)

What the source code shows (checked 2026-10-07, not run in a browser):

- "Uncategorized" is a **source** bucket, not an entity type. The UI groups nodes by their node-set tag. A node with no `belongs_to_set` and no `source_node_set` is placed under the constant `uncategorized` (`cognee-frontend/src/modules/business/computeBrainState.ts:16-33`). The code comment says this covers content ingested without a tag, such as the UI's own manual upload path.
- The team ingest helper never sends a node set. `post_remember_request` in `scripts/cognee_ingest.py:146` posts only `raw_data`, `datasetName` and optionally `run_in_background`. So nothing in the four datasets carries a source tag.
- The REST routes do accept one. `POST /api/v1/add` and `POST /api/v1/remember` both define a `node_set` form field (`get_add_router.py:106`, `get_remember_router.py:186`).
- A better LLM or another cognify run cannot change this. The bucket depends on whether a tag was supplied at ingest, not on extraction. The team stack extracts with GLiNER (no LLM).
- Tagging will probably **not** empty the bucket. The demo README states that node sets tag each source's documents and chunks, not the entities, because entities are shared across sources (`examples/demos/company_brain/multi_source/README.md:154`). The code agrees so far: `classify_documents.py:100` sets the tag on documents and `extract_chunks_from_documents.py:58` copies it to chunks. For the GLiNER path, `gliner_demo/summary.py:54` copies it to chunk summaries. No line was found that tags GLiNER entities. This was read, not tested.

Cost of not doing this: the UI's source view gives no information (one bucket holds everything), and the user cannot tell which folder or contract set a graph node came from. Whether the entity count in "Uncategorized" would shrink after tagging is not known; it is the main question for the grill-me session.

---

## Proposed Solution

Do not implement from this section. It is a starting point for the grill-me session.

Add an optional node-set argument to the team ingest helper (for example `--node-set hr` or repeated), and pass it as the `node_set` form field on `/api/v1/remember`. Default stays unchanged (no tag). Document in the team guide what the UI then shows and what it still groups under "Uncategorized".

Before building, measure on a scratch dataset: ingest one small folder with a node set and one without, then compare what the UI source panel and mind map show for documents, chunks and entities. The result decides whether the setting is worth shipping, or whether the answer is documentation only ("Uncategorized is expected for entities").

Alternatives to weigh in the grill-me session:

- **A. Documentation only.** Explain the bucket in the team guide. No code change.
- **B. Node-set option on the ingest helper.** Small change. Tags documents and chunks only, if the demo README is right.
- **C. Tag entities too.** A core change to the extraction path. Large, and it conflicts with entities being shared across sources.
- **D. Change the UI label or hide the bucket for datasets with no tags.** A frontend change in the fork. Costs a divergence from upstream.
- **E. Derive a tag automatically** (for example from the dataset name or the mounted folder). Needs a rule and avoids relying on the human to pass one.

---

## User Stories

- As a **team-stack operator**, I want **to know what "Uncategorized" means in the mind map** so that **I do not treat it as an extraction failure or try to fix it with a stronger model**.
- As a **user of a multi-folder dataset**, I want **to tag each ingested folder with a source name** so that **I can see which source a document or chunk came from in the UI**.
- As a **maintainer**, I want **the tagging behaviour proven before it is promised** so that **the guide does not claim entities will be grouped when they will not**.

---

## Acceptance Criteria

- [ ] The "Grill-me outcome" section below records the result of a `/grill-me` run on this FR (date, decisions, who ran it) before any implementation starts.
- [ ] The measurement described in Proposed Solution is recorded in this FR under a "Measurement" heading: what the UI shows for documents, chunks and entities with and without a node set. The result is stated either way, including "entities remain Uncategorized".
- [ ] The chosen option from the grill-me session is recorded, with the reason.
- [ ] If option B (or E) is chosen: the helper sends `node_set` as a form field only when the argument is given, and an unset argument sends exactly the request it sends today.
- [ ] If option B (or E) is chosen: an invalid or empty node-set value is rejected by the helper with a clear message (see Security Considerations for what is valid).
- [ ] The team guide (`docs/guides/cognee-team-local-deployment.md`) states what "Uncategorized" means and what tagging does and does not change, using the measured result, not the README's statement.
- [ ] `ruff check` and `ruff format` are clean on changed files, and the unit tests listed below pass.

---

## Scope

### In scope

- Explaining the "Uncategorized" bucket in the team guide.
- A measurement of what node-set tagging changes in the UI on this stack.
- The option chosen in the grill-me session, if it is a node-set option on the ingest helper.

### Out of scope

- Changing how GLiNER or any extractor tags entities (option C needs its own FR if chosen).
- Re-tagging data already ingested in the four existing datasets. (Whether that is possible without re-ingesting is an open question; deleting or re-ingesting needs explicit human approval.)
- Extraction quality, model choice, and LLM keys.
- Search behaviour, except where `node_name` scoping is affected by tags.

---

## Affected Components

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `scripts/cognee_ingest.py` | Modify (options B, E) | `post_remember_request` (`:146`) builds the form fields; add an optional `node_set`. Argument parsing in `main` (`:254`) |
| `cognee/tests/unit/deploy/test_cognee_ingest.py` | Modify (options B, E) | Tests for the new argument and the unchanged default request |
| `docs/guides/cognee-team-local-deployment.md` | Modify | Explain "Uncategorized" and what tagging changes |
| `cognee/api/v1/remember/routers/get_remember_router.py` | Review | `node_set` field at `:186` (how it is split and validated; not read in full) |
| `cognee/api/v1/add/routers/get_add_router.py` | Review | `node_set` field at `:106`; note the `[""]` default is turned into `None` at `:213` |
| `cognee/tasks/documents/classify_documents.py` | Review | Sets `belongs_to_set` on documents (`:100`) |
| `cognee/tasks/graph/gliner_demo/summary.py` | Review | Copies the tag to chunk summaries (`:54`) |
| `cognee-frontend/src/modules/business/computeBrainState.ts` | Review (option D: Modify) | `UNCATEGORIZED_SOURCE` and `setsOf` (`:16-33`) |

(Paths read on 2026-10-07. The graph is indexed by codebase-memory; this list was built from grep and file reads, so check it for call paths not found.)

---

## Architecture Notes

- **Data flow (options B, E):** the helper adds one form field; the server already carries it to documents and chunks. No server change is expected. No schema change.
- **Config:** no new environment variable for option B. Option E would need a rule and, possibly, a setting. [TBD: decided in the grill-me session]
- **Public API:** the helper gains one optional argument. No REST change.
- **ADR:** none expected for B. Option C or D (core or frontend change in the fork) probably needs an ADR note about divergence from upstream. [TBD — confirm after the grill-me session]
- **Node sets and access:** the REST docstring says node identifiers are for "graph organization and access control" (`get_add_router.py:137`). Whether a node set affects who can read data on this stack is not known. Check before relying on it for the HR dataset.
- **Interaction with other FRs:** FR-0011 (git repository markdown ingestion) and FR-0013 (duplicate PDF and markdown copies) may also want a tag per source type, for example `pdf` versus `md`. Grill them together if the tag scheme is shared.

---

## Security Considerations

- The node-set value is user-supplied text sent to the server. The helper must restrict it to a short allow-list pattern (for example letters, digits, `-`, `_`; a length limit) so a typo cannot inject form fields or odd characters. [TBD: exact pattern; check what the server accepts]
- A node set may be tied to access control (see Architecture Notes). Do not assume a tag grants or limits access. Confirm on a scratch dataset before using tags on `HR-Docs`.
- No new dependency, no secrets read, no new network destination. The helper keeps posting only to `127.0.0.1`.
- Tag names are visible in the UI and logs. Do not put sensitive text (names, case numbers) in a tag.

---

## Testing Requirements

### Unit tests

- With no node-set argument, the request body is exactly the current one (`raw_data`, `datasetName`, optional `run_in_background`).
- With one node set, the form data includes `node_set=<value>`; with several, one field each.
- An invalid value (empty, too long, characters outside the allowed set) raises `IngestError` before any request is sent.

### Integration tests

- On a scratch stack (not the team datasets): ingest a small folder with `--node-set` and one without, then read the dataset data through the API and confirm the tag is present on the documents. [TBD: whether the API shows it; otherwise inspect read-only.]

### Manual verification steps

1. Create two tiny scratch datasets, one tagged, one not, from the same few files (use a scratch folder; do not touch `HR-Docs` or the contract datasets).
2. Open the UI mind map and the sources panel for each. Record what appears for documents, chunks and entities.
3. Record the result in this FR under "Measurement".
4. Delete the scratch datasets only with the human's explicit approval.

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| Does tagging at ingest remove entities from "Uncategorized", or only documents and chunks? | [unresolved] The demo README says only documents and chunks. Measure on a scratch dataset |
| Are the "dozens to hundreds" in the user's screen entities, documents or chunks? | [unresolved] Not observed; the user should say what the panel lists |
| Do the four existing datasets need re-ingesting to get tags, or can tags be added to stored data? | [unresolved] Not checked. Re-ingesting is destructive and needs human approval |
| Does a node set change who can read the data (access control) on this stack? | [unresolved] The docstring links the two. Not tested |
| Which tag scheme: per folder, per dataset, per source type (pdf, md), per customer? | [unresolved] Grill-me |
| Is the label itself the problem (option D), even if tagging works? | [unresolved] Grill-me |
| Do tags affect search through `node_name`, and does that matter for the team's recall use? | [unresolved] |
| Should the tag be derived automatically (option E) so a human cannot forget it? | [unresolved] Grill-me |

---

## Grill-me outcome

**Status: NOT DONE.** Do not implement until this is filled in by the human.

| Date | Run by | Decisions | Changes to this FR |
|------|--------|-----------|--------------------|
| | | | |

---

## Context Handover — Memory Check

Skip: `workstream_action_item_ref` is empty and this work-order is not part of a named MVP sprint.

---

## References

- Source read, 2026-10-07: `cognee-frontend/src/modules/business/computeBrainState.ts:16-33`, `scripts/cognee_ingest.py:146-190`, `cognee/api/v1/add/routers/get_add_router.py:106,137,213`, `cognee/api/v1/remember/routers/get_remember_router.py:186,336`, `cognee/tasks/documents/classify_documents.py:74,100`, `cognee/tasks/documents/extract_chunks_from_documents.py:58`, `cognee/tasks/graph/gliner_demo/summary.py:54`.
- Demo README: `examples/demos/company_brain/multi_source/README.md:154`.
- Related: [FR-0011](FR-0011-git-repository-markdown-ingestion-and-ignore-rules-on-code-projects.md), [FR-0013](FR-0013-duplicate-pdf-and-markdown-copies-best-practice-investigation.md).
