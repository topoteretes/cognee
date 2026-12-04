---
name: FR-0013-duplicate-pdf-and-markdown-copies-best-practice-investigation
primary: docs/guides/cognee-team-local-deployment.md
tests:
skills: cognee-server
status: draft
priority: Medium
sprint: Q4-2026
assignee: John Castano
completed_on:
completion_evidence:
workstream_action_item_ref:
---

# Feature Request: Investigate best practice for PDFs that are ingested alongside converted markdown copies

**ID:** FR-0013
**Status:** Draft
**Priority:**
**Raised by:** John Castano
**Date:** 2026-10-07
**Target milestone:** Q4-2026
**Sprint:** Q4-December-2026
**Assignee:** John Castano

---

> ## This is a human-performed investigation
>
> The human runs the investigation, the tests and the decisions described below. An LLM may help
> prepare scripts and write up results, but it MUST NOT delete, forget or re-ingest any dataset,
> change the team image, or create the ADR without the human's explicit instruction at that step.
>
> **A new ADR is expected to be required** (see "Architecture Notes"). It is **not created by
> this FR's drafting**. The human creates it, or asks for it, after the investigation produces a decision.

---

## Problem

The team datasets hold many documents twice: once as the original PDF and once as a converted markdown file with the same name. A previous LLM session recommended converting PDFs to markdown "for efficiency". A later session said Cognee could use extra PDF tools. Neither claim has been verified against Cognee sources, and nobody has measured whether the duplicates help, hurt or do nothing.

What was verified on 2026-10-07 (read-only, from the `cognee-team` container database and the fork):

| Dataset | PDF items | MD items | Stems with both types | Tokens PDF / MD |
|---|---|---|---|---|
| HR-Docs | 29 | 22 | 22 of 29 | 101,923 / 82,556 |
| cloudreach-IR-contracts | 49 | 47 | 47 of 50 | 298,874 / 297,278 |
| mavenwave-msp-contracts | 6 | 7 | 7 of 8 | PDF 26,044; markdown tokens not yet counted when read (ingest was still running) |
| docs-and-guides | 1 | 1 | 1 of 1 | 5,882 / 7,602 |

- Cognee identifies a stored file by content hash within a dataset. A PDF and its markdown copy differ in bytes, so both are stored, chunked and sent through extraction.
- In cloudreach about half of the 596k tokens repeat text already present. Extraction runs on a CPU-bound, memory-bound worker (see FR-0010).
- The team image reads PDFs with `pypdf` only. It does not contain `docling`, `unstructured`, OCR packages or `pdftotext`. The REST `remember` and `add` calls cannot choose a loader per request (`preferred_loaders` appears only in ingestion code, not in the routers).
- No reference to Acrobat exists in the repo (searched `.py`, `.md`, `.toml`, `.yml`, `.yaml`, Dockerfiles).
- Cognee's own documentation describes paragraph-based chunking and a `pypdf` default for PDFs. It says nothing about heading-aware chunking, markdown conversion, or duplicates. The cognee-community repo has no guidance either. One search summary claiming otherwise came from unrelated projects.
- The markdown copies keep structure that `pypdf` flattens: headings in 20 of 22 HR copies and 26 of 47 cloudreach copies; pipe tables in 11 of 22 HR and 43 of 47 cloudreach.
- Conversion fidelity varies. One HR markdown copy (`ADP_PlanHighlights2020_1_471291_en_00001`) has 1,955 tokens against 7,401 in its PDF.

Not known: whether duplicates produce repeated recall results, whether markdown improves answer quality, how entities merge across the two copies, and which PDF approach is best for this document set.

Cost of not deciding: continued doubled extraction cost on every new dataset, possible repeated or conflicting recall hits, and a pattern (convert everything, ingest both) that spreads to other repositories before anyone knows if it is sound.

---

## Proposed Solution

Run a bounded, measured investigation, then record a decision. Do not change datasets or the image until the decision exists.

Candidate approaches to compare:

- **A — One copy, markdown preferred.** For each document ingest the markdown if it is verified, otherwise the PDF. Select copies with a staging folder, because `.cogneeignore` cannot express "skip the PDF when a markdown sibling exists".
- **B — PDF only, current `pypdf` path.** Drop the markdown copies. Simplest, no conversion step, loses table and heading structure.
- **C — PDF only, better loader.** Add `AdvancedPdfLoader` (needs `unstructured`) or `DoclingLoader` (needs the `docling` extra, and `docling-full` for PDF conversion) to the image. Needs a way to choose the loader on the team stack, which the REST API does not offer today.
- **D — Convert at ingest time.** Keep PDFs as the source of truth and convert to markdown inside a controlled step (staging script, or a Cognee-side change), so the converted copy is derived and reproducible rather than hand-made.
- **E — Keep both** (status quo). Include only as the baseline to measure against.

Investigation work (all human-run):

1. **Retrieval duplication test:** for 5-10 real questions, run recall against the existing datasets and count how often the same passage appears from both copies.
2. **Quality A/B:** build two small test datasets from the same 10 documents (one PDF-only, one markdown-only). Ask the same question set. Score answers against the source documents. Include a document with tables and the ADP document with the short conversion.
3. **Conversion fidelity check:** for each markdown copy compare its token count and a page-level spot check with the PDF. Flag copies under ~0.75 or over ~1.5 of the PDF's tokens (HR had two: 0.26 and 1.74).
4. **Cost measurement:** record extraction time and peak memory for the A/B datasets on the same host.
5. **Loader feasibility (only if C stays in play):** check what `AdvancedPdfLoader` and `DoclingLoader` need in the image, what they add in size and memory, and whether either works under the 8 GB Docker VM.
6. **Dedup behaviour:** record whether entities and chunks from the PDF and the markdown copy merge or double, using the graph visualisation and node counts.
7. **Write the decision and open the ADR request.**

---

## User Stories

- As a **team-stack operator**, I want **one agreed way to ingest documents that exist as PDF and markdown** so that **I do not pay for extraction twice or get duplicate answers**.
- As a **knowledge owner**, I want **evidence on whether converted markdown improves answers** so that **conversion effort is spent only where it helps**.
- As a **security and architecture reviewer**, I want **the chosen approach recorded in an ADR** so that **adding converter tools or loaders to the image is a reviewed decision**.

---

## Acceptance Criteria

- [ ] A written results section is added to this FR (heading "Results") with the numbers from steps 1-4: duplicate hit counts, answer scores per approach, conversion-fidelity table, time and memory per approach.
- [ ] Each candidate approach A-E has a one-line verdict (recommended, acceptable, rejected) with the evidence that supports it.
- [ ] The conversion-fidelity table lists every markdown copy flagged outside the ratio band and says whether it was fixed or removed.
- [ ] The investigation states plainly where it found nothing (for example "no Cognee source recommends markdown conversion", "no Acrobat integration exists").
- [ ] The chosen approach, and any change it needs to ingestion or to the image, is stated in one place.
- [ ] An ADR request exists in `work-orders/adr-request/` (ProjectMeta) for the chosen approach, created by the human. This FR does not create it.
- [ ] No existing dataset is deleted or re-ingested before the human records the decision.
- [ ] If the decision needs code (staging script, REST loader selection, image change), a follow-up FR is raised from the template. This FR does not implement it.

---

## Scope

### In scope

- Measuring and comparing approaches A-E on a small, fixed document set.
- Reviewing Cognee documentation, source and community channels for PDF handling guidance, and recording what was and was not found.
- A recommendation and the ADR request.
- Guidance for the team guide on how to prepare PDF-heavy folders.

### Out of scope

- Implementing any approach, script or image change.
- Deleting duplicate items from existing datasets (a separate, approved step after the decision).
- GPU use and memory tuning (FR-0010), repository markdown ingestion (FR-0011) and dataset status (FR-0012).
- OCR of scanned PDFs, unless the test set contains some and the human adds them.

---

## Affected Components

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `docs/guides/cognee-team-local-deployment.md` | Modify | Add guidance once a decision exists |
| `cognee/infrastructure/loaders/LoaderEngine.py` | Review | Fixed default loader priority; `pypdf_loader` before `advanced_pdf_loader` and `docling_loader` |
| `cognee/infrastructure/loaders/external/pypdf_loader.py`, `advanced_pdf_loader.py`, `docling_loader.py` | Review | Behaviour of each PDF path |
| `cognee/api/v1/add/routers/get_add_router.py`, `cognee/api/v1/remember/routers/get_remember_router.py` | Review | No `preferred_loaders` parameter today |
| `pyproject.toml` | Review | `docling` and `docling-full` extras; `unstructured` extra; comment says the default PDF path uses `pypdf` either way |
| `distributed/deploy/team/` (image build and compose) | Review | Image has `pypdf` only |
| `scripts/cognee_ingest.py` | Review | Possible home for a "prefer markdown copy" staging step (follow-up FR) |
| Datasets `HR-Docs`, `cloudreach-IR-contracts`, `mavenwave-msp-contracts` | Read only until decision | Source of the duplicate counts |

---

## Architecture Notes

- **ADR expected.** Any of these needs a recorded decision: adding `docling` or `unstructured` to the team image (new dependencies, image size, memory), allowing the REST API to choose a loader, adopting a converter in the ingest path, or setting a team standard for "one copy per document". The ADR is **not written yet**. After the investigation the human creates an ADR request (ProjectMeta `work-orders/adr-request/`) and the ADR itself. It should reference ADR-0026 and ADR-0027, which govern the Cognee deployment. [TBD: ADR number, assigned when created.]
- **Data flow today:** file, then loader (`pypdf_loader` for PDFs, `text_loader` for markdown), then chunking (paragraph-based `TextChunker`), then extraction and graph storage.
- **Dedup rule:** by content hash within a dataset. Cross-format duplicates are not detected.
- **Memory pressure:** the team worker runs in an 8 GB Docker VM and was killed for memory several times in one day. Any approach that adds ML-heavy PDF conversion to the container must be tested against that limit.
- **Provenance:** markdown copies carry no `Page N:` markers (the `pypdf` output does). If page citations matter, record whether they are lost.

---

## Security Considerations

- The documents include HR and contract material. Test datasets and any converted copies are as sensitive as the originals. Keep them on the same machine, delete test datasets afterwards, and do not paste document text into LLM prompts or online tools.
- Online converters and cloud OCR send document content to third parties. They are not permitted for this material under the existing ADRs unless an ADR says otherwise. Use local tools only. [TBD: confirm which converter produced the existing markdown copies, and where it ran.]
- New converter packages are a supply-chain addition. Pin versions and review before adding to the image.
- The team ingest script's `gitleaks` step skips document formats, so secrets inside PDFs and markdown copies are not scanned (known gap, separate item). Note this when approving the document set.
- Deleting items is destructive and needs the human's approval per step.

---

## Testing Requirements

### Unit tests

- None for the investigation itself. If a staging script is later written, its tests belong to the follow-up FR.

### Integration tests

- None for the investigation. The A/B test below is a manual comparison.

### Manual verification steps

1. Pick a fixed test set of about 10 documents from `HR-Docs` or `cloudreach-IR-contracts`: include at least one with tables, one long contract, the short ADP document, and one PDF with no markdown copy.
2. Create two test datasets (for example `test-pdf-only` and `test-md-only`) from the same documents, on the team stack or the host CLI.
3. Record extraction time and peak memory for each (same method as the 2026-10-07 samples: container stats or `ps`).
4. Write 5-10 questions whose answers you can find in the documents. Ask them against both datasets and against the existing duplicated dataset. Record the answers and whether each cites the right source.
5. For the existing duplicated dataset, note how many results repeat the same passage from both copies.
6. Fill in the Results section, then decide.
7. Delete the test datasets and any temporary copies.

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| Does markdown improve answer quality for these documents? | [unresolved] Plausible for tables; not measured |
| Do duplicates cause repeated recall hits? | [unresolved] Mechanism plausible; not measured |
| Do entities merge across the PDF and markdown copies, or double? | [unresolved] |
| Which tool produced the existing markdown copies, and was it local? | [unresolved] |
| Which markdown copies are incomplete? | [unresolved] ADP document looks incomplete (0.26 of PDF tokens); one HR file is 1.74 |
| Is `AdvancedPdfLoader` still selectable in this fork without `unstructured`? | [unresolved] A search result says recent upstream versions removed that fallback; not verified in this fork |
| Can the 8 GB Docker VM run `docling` or `unstructured` for PDFs? | [unresolved] Not tested; the repo notes `docling-full` needs the ML pipeline |
| Should the team standard be "one copy per document", and who owns the conversion step? | [unresolved] Decision for the ADR |
| Are page numbers needed in answers? | [unresolved] Markdown copies lack `Page N:` markers |
| Is there Cognee community or forum guidance on this? | [unresolved] None found on 2026-10-07 in the docs, issue #1342 and the community repo. Reddit and Discord were not searchable from the tool used |

---

## Results

_To be filled in by the human during the investigation._

| Approach | Duplicate hits | Answer score | Time | Peak memory | Verdict |
|----------|----------------|--------------|------|-------------|---------|
| A markdown preferred | | | | | |
| B PDF only (`pypdf`) | | | | | |
| C PDF with better loader | | | | | |
| D convert at ingest | | | | | |
| E keep both (baseline) | | | | | |

Decision: _not made_
ADR request: _not created_

---

## Context Handover — Memory Check

Skip: `workstream_action_item_ref` is empty and this work-order is not part of a named MVP sprint.

---

## References

- Evidence, 2026-10-07: read-only queries of `/cognee-storage/system/databases/cognee_db` in the `cognee-team` container (item counts, token counts, loader names, structure checks on stored text); container package check (`pypdf` present; `docling`, `unstructured`, OCR absent); `cognee/infrastructure/loaders/LoaderEngine.py` (loader priority); `pyproject.toml:58,174,234-241`.
- [Cognee loaders documentation](https://docs.cognee.ai/core-concepts/further-concepts/loaders): `pypdf` default, `AdvancedPdfLoader` for layout and OCR, `DoclingLoader` as a fallback; nothing on markdown conversion or duplicates.
- [Cognee chunkers documentation](https://docs.cognee.ai/core-concepts/further-concepts/chunkers): paragraph-based `TextChunker`; no heading-aware chunking.
- [Issue #1342, "Add a task to enhance PDF parsing"](https://github.com/topoteretes/cognee/issues/1342): closed, no recommendation to convert to markdown.
- [topoteretes/cognee-community](https://github.com/topoteretes/cognee-community): no guidance on this topic.
- Related: [FR-0010](FR-0010-local-extraction-apple-gpu-mps-option.md) (extraction cost), [FR-0011](FR-0011-git-repository-markdown-ingestion-and-ignore-rules-on-code-projects.md) (repository markdown), [FR-0012](FR-0012-startup-recovery-must-not-mask-a-newer-completed-run.md) (dataset status).
- ADR-0026 and ADR-0027 (ProjectMeta `docs/adr/`): governing decisions for the Cognee deployment. The new ADR is not yet created.
