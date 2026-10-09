# ADR-0002: Use the `docs` extra (unstructured) for document ingestion, not `docling-full`

## Status

Accepted

## Context

cognee serves two distinct graphs on this machine: codebase-memory-mcp builds a
code/symbol graph (LSP-based call/usage resolution), and cognee itself builds a
documentation/knowledge graph (ECL pipeline: chunk, extract, embed). Document
ingestion quality for the latter depends entirely on which loader handles a
given file type — this was previously a point of confusion ("cognee performs
better with Markdown than PDF") that turned out to be true for the wrong
reason.

Inspection of `cognee/infrastructure/loaders/`:

- `TextLoader` (core, always installed) handles `.md`/`.txt` by reading raw
  bytes as text — zero transformation, zero information loss. Markdown's
  apparent advantage isn't a markdown-specific strength; it's that nothing is
  "extracted" from it at all.
- `PyPdfLoader` (core, always installed, zero extras) is the default PDF path.
  It calls `page.extract_text()` per page and joins the output — no layout
  awareness, no table structure, no column-order handling. This is the loader
  active on any install with no extras, and it is genuinely lossy.
- `AdvancedPdfLoader` (needs the `docs` extra) wraps the `unstructured`
  library for layout/table-aware PDF extraction, falling back to
  `PyPdfLoader` on failure.
- `UnstructuredLoader` (same `docs` extra) handles `.docx/.doc/.odt/.xlsx/.xls
  /.ods/.pptx/.ppt/.odp/.rtf/.html/.htm/.eml/.msg/.epub` natively — i.e. the
  `docs` extra is not just a better PDF loader, it removes the need to
  manually convert Word/PowerPoint/Excel files at all.
- `DoclingLoader` (needs the `docling`/`docling-full` extras) is a second,
  independent option covering PDF, office, HTML, email, markdown, and LaTeX
  through one converter.

Dependency footprint matters here because this session separately flagged
`.venv` bloat (3.3 GiB) and a GLiNER/torch install (multi-GB) as problems
worth avoiding. Checked against `pyproject.toml` and `uv.lock`:

| Extra | New dependencies | Pulls in torch? |
|---|---|---|
| `docs` | `unstructured`, `lxml`, `nltk` (plus `numba`/`numpy`/`spacy` transitively) | No |
| `docling-full` | `docling`, `transformers>=4.55`, and torch — `docling_loader.py`'s own code comments confirm the real PDF/image pipeline hard-depends on `docling-ibm-models`, which hard-depends on torch | Yes, multi-GB |

Separately, cognee's only ingestion idempotency check
(`cognee/tasks/ingestion/ingest_data.py`) hashes the **raw input file's
bytes** to skip re-ingesting an identical file. It does not — and cannot —
detect that a PDF and a hand-converted Markdown version of the same document
carry the same information; they are different byte sequences with different
hashes. Ingesting both duplicates chunks, LLM extraction cost, and graph
entities, with no mechanism in cognee to catch it.

Also surfaced during this review: `AudioLoader` and `VideoLoader`
(`cognee/infrastructure/loaders/core/`) route through `LLMGateway`'s
transcription path, which the code's own comments tie to "the OpenAI
transcription endpoint." Anthropic — the primary configured LLM provider for
this install (see `cognee-anthropic-enterprise-api-setup.md`) — has no
transcription API. Meeting recordings (`.mp4`/`.mp3`/etc.) cannot be
transcribed through the Anthropic path at all.

## Decision

1. Install the `cognee[docs]` extra (`pip install -e ".[docs]"` or
   `uv sync --extra docs`) as the default path for PDF, Word, PowerPoint, and
   Excel ingestion. Do **not** install `docling-full`: the quality gain over
   `unstructured` is not established for this use case, and the torch/
   transformers dependency reintroduces the exact multi-GB bloat this
   environment is actively trying to avoid.
2. Reserve manual PDF-to-Markdown conversion for documents no automated
   parser handles well regardless of library: scanned/OCR-needed PDFs, and
   diagram exports (Visio/Lucidchart) that are images with no extractable
   text structure.
3. Where a document is manually converted, the source PDF must be kept
   outside cognee's `add()`/`remember()` ingestion path (e.g. an
   `_converted/` or `source-pdf/` archive folder) so the PDF and its Markdown
   conversion are never both ingested. This is a workflow convention, not a
   technical control — cognee enforces nothing here.
4. The audio/video transcription gap is **not resolved** by this decision.
   Meeting-recording ingestion remains blocked on either a secondary
   OpenAI-compatible transcription credential or a different transcription
   path; it is an open problem to revisit, not something `docs` or
   `docling-full` addresses.

## Consequences

Positive:

- Native, structured ingestion of `.docx`/`.pptx`/`.xlsx` and other Office
  formats — no manual conversion labor for the bulk of the user's stated
  primary document types.
- Meaningfully better PDF extraction (layout/table-aware) than the
  zero-extras default, without torch.
- Consistent with the earlier `.cbmignore` decision to avoid reintroducing
  dependency bloat.

Negative / residual risk:

- `AdvancedPdfLoader` silently falls back to `PyPdfLoader` on failure — a
  degraded extraction can happen with no explicit alert.
- The manual-conversion isolation convention (point 3 above) is unenforced by
  cognee; a lapse in discipline silently duplicates graph content with no
  built-in detection.
- Audio/video meeting recordings remain uningestable via the current LLM
  provider. Revisit if/when a transcription path compatible with Anthropic
  (or a secondary OpenAI key scoped only to transcription) is set up.
