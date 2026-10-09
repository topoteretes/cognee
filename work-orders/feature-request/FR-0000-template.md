---
name:
primary:
tests:
skills:
status: draft
priority:
sprint:
assignee:
completed_on:
completion_evidence:
workstream_action_item_ref:
---

<!--
  PLAN-MODE INSTRUCTIONS (remove this block before saving as a work-order)
  =========================================================================
  You are an LLM in plan mode. Your job is to interview the human and populate
  every section below. Do NOT leave placeholder text in the final document.

  Interview strategy:
  1. Ask for the problem first — not the solution.
  2. Probe for affected components by searching the codebase (grep_search,
     semantic_search) to find real file paths and module names.
  3. Ask clarifying questions one section at a time, not all at once.
  4. When a section is uncertain, mark it with [TBD — reason] so the
     implementation LLM knows to investigate further.
  5. Ask the human to set Priority, Sprint, and Assignee (see below).
  6. Once all sections are populated, remove this instruction block and save
     the file as work-orders/feature-request/FR-NNNN-<slug>.md where NNNN is the next
     sequential number (e.g. FR-0013-add-dry-run-flag.md).

     IMPORTANT: Check ALL files recursively in work-orders/feature-request/ AND
     all subdirectories (including archive/, mvp*/, etc.) to determine the next
     number. Archived and completed work-orders retain their IDs permanently.
     Run `uv run python -m src.spawngarden next-id FR` for the authoritative
     next ID.

  ID-FILENAME RULE
  ----------------
  The filename MUST start with `FR-NNNN-` and the `**ID:** FR-NNNN` in the
  document body MUST use the same NNNN. Example: file
  `FR-0048-enforce-id-filename-mapping.md` must contain `**ID:** FR-0048`.
  A mismatch between filename and ID is a defect. Always use 4-digit
  zero-padded numbers (FR-0004, not FR-004).

  FRONTMATTER NAME RULE
  ---------------------
  The `name:` field in the YAML frontmatter MUST equal the filename stem
  (the filename without `.md`). spawnGarden uses this to name worktree
  directories and VS Code sessions.
  Example: file `FR-0048-enforce-id-filename-mapping.md` →
  `name: FR-0048-enforce-id-filename-mapping`.

  HUMAN-ASSIGNED FIELDS — MANDATORY INTERVIEW QUESTIONS
  -------------------------------------------------------
  **Target milestone**, **Sprint**, and **Assignee** are HUMAN decisions.
  The LLM MUST stop and ask the human for each of these fields. No exceptions.

  Required questions to ask (verbatim or equivalent):
    Q1: "What is the target milestone for this feature? (e.g. Q2-2026, Sprint 14)"
    Q2: "Which sprint should this be scheduled in? (e.g. Sprint-2026-Apr)"
    Q3: "Who is the assignee? (person name or team)"

  NEVER:
  - Auto-populate these fields with any text, including 'TBD', 'Unscheduled', or 'Unassigned'
  - Infer these from context, file count, severity, or any heuristic
  - Skip the questions and leave silent defaults

  Only write the human's explicit answer into these fields. If the human
  does not answer or skips a field, leave it blank in the frontmatter (empty string) — do NOT write any default text.

  The implementation LLM will receive this document verbatim through the
  spawnGarden orchestrator. It will not have access to the human. Write as if
  the human is unavailable after handoff.

  COMPLETION TRACKING (when work is done)
  ---------------------------------------
  When an implementation agent completes this FR:
    1. Set `completed_on` to ISO 8601 date (YYYY-MM-DD)
    2. Set `completion_evidence` to the workspace-relative path of the deliverable
       (e.g., ".github/prompts/terraform-operations.prompt.md" or
        "src/agents/models.py" for code changes)
    3. Set `workstream_action_item_ref` to the source action item link
       (e.g., if this FR was created from an action item in
        work-orders/feature-request/mvp2/additional-feature-requests.md, link to it:
        "work-orders/feature-request/mvp2/additional-feature-requests.md#workstream-2-runbook-creation--net-new-p1")
    4. CRITICAL: Update the source action item document by adding a checkbox
       marker with a link to this FR. See the example in
       work-orders/feature-request/mvp2/additional-feature-requests.md
  =========================================================================
-->

# Feature Request: <!-- Short, imperative title. E.g. "Add --dry-run flag to validate.py" -->

**ID:** FR-<!-- sequential number, e.g. 042 -->
**Status:** Draft
**Priority:** <!-- Critical | High | Medium | Low -->
**Raised by:** <!-- Name or role -->
**Date:** <!-- YYYY-MM-DD -->
**Target milestone:** <!-- REQUIRED: ask the human — do not auto-populate -->
**Sprint:** <!-- REQUIRED: ask the human — do not auto-populate -->
**Assignee:** <!-- REQUIRED: ask the human — do not auto-populate -->

---

## Problem

<!--
  What is broken, missing, or painful? Describe the situation from the user's
  perspective — not the fix. One clear paragraph.

  Key questions to ask the human:
  - What triggers this request? (specific incident, repeated friction, sprint goal)
  - Who is affected and how often?
  - What is the measurable cost of NOT doing this?
-->

_Describe the problem here._

---

## Proposed Solution

<!--
  High-level description of the desired outcome. One to three paragraphs.
  Not a full design — that is the implementation LLM's job.

  Key questions to ask the human:
  - Do you have a specific approach in mind, or is the implementation open?
  - Are there constraints (must use existing libraries, must not break X)?
  - Is there a preferred interface (CLI flag, config key, API endpoint)?
-->

_Describe the solution here._

---

## User Stories

<!--
  One or more stories in the form: "As a <role>, I want <capability> so that <benefit>."
  Minimum one. Maximum five — if there are more, split into separate work-orders.
-->

- As a **<!-- role -->**, I want **<!-- capability -->** so that **<!-- benefit -->**.

---

## Acceptance Criteria

<!--
  Concrete, testable conditions. The implementation LLM uses these to know when
  the feature is done. Use checkboxes.

  Each criterion should be:
  - Observable (can be verified by running a command or inspecting output)
  - Specific (no "works correctly" — say exactly what the output should be)
-->

- [ ] <!-- Criterion 1 -->
- [ ] <!-- Criterion 2 -->
- [ ] <!-- Criterion 3 -->

---

## Scope

### In scope

<!--
  List what this work-order covers. Be explicit.
-->

- _Item 1_

### Out of scope

<!--
  List what this work-order deliberately excludes. Prevents scope creep in
  the implementation session.
-->

- _Item 1_

---

## Affected Components

<!--
  Real file paths and module names found by searching the codebase.
  Plan-mode LLM: use grep_search and semantic_search to find actual paths.
  Do not guess — check the workspace.

  Format:
  | File or module | Change type | Notes |
  |----------------|-------------|-------|
-->

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `<!-- path -->` | <!-- New / Modify / Delete --> | <!-- Brief note --> |

---

## Architecture Notes

<!--
  Answer each question that applies. Skip questions that do not apply and
  delete them — a blank section is noise for the implementation LLM.

  - What is the data flow change (if any)?
  - Does this add a new external dependency? If so, which package and why?
  - Does this introduce a new config key or environment variable?
  - Does this change any public API (CLI flags, function signatures, MCP tool schemas)?
  - Does this require a new ADR? (Significant design decision → docs/adr/)
  - Are there performance or scaling implications?
-->

_Architecture notes here._

---

## Security Considerations

<!--
  Answer each question that applies. If none apply, write "None identified."
  Do NOT leave this section empty — the implementation LLM treats an empty
  security section as a signal to skip the review.

  - Does this feature accept user-supplied input? (injection risk)
  - Does this touch authentication, authorisation, or session state?
  - Does this read or write secrets, tokens, or credentials?
  - Does this make outbound network requests? (SSRF risk)
  - Does this add a new dependency? (supply chain risk)
  - Does this change file system access patterns? (path traversal risk)
-->

_Security considerations here._

---

## Testing Requirements

<!--
  What test coverage is expected? The implementation LLM will write these tests.
  Be specific about what each test should validate.

  Key questions to ask the human:
  - Are there edge cases that have historically caused bugs?
  - Should any external services be integration-tested (with mocks)?
  - Is there a performance baseline to verify against?
-->

### Unit tests

- _Test 1: describe what it validates_

### Integration tests

- _Test 1: describe what it validates_

### Manual verification steps

<!--
  Steps a human can follow to smoke-test the feature after the implementation
  LLM completes the work. Number them sequentially.
-->

1. _Step 1_

---

## Open Questions

<!--
  Anything unresolved at plan time. The implementation LLM will see these and
  must either resolve them through code exploration or document an assumption.

  Format: question → current best guess or [unresolved]
-->

| Question | Best guess / status |
|----------|---------------------|
| <!-- Question --> | <!-- Answer or [unresolved] --> |

---

## Context Handover — Memory Check

<!--
  REQUIRED when this work-order belongs to an MVP sprint or umbrella workstream
  (i.e. when `workstream_action_item_ref` is set in the frontmatter, or the
  work-order lives under an mvp*/ directory).

  Before starting implementation, the LLM MUST:
  1. User memory (`/memories/`) — auto-loaded at session start. Check for
     workstream state files (e.g. `/memories/<workstream>-state.md`) recording
     completed-work-order decisions, dependency status, and implementation choices
     from prior sessions.
  2. Session memory (`/memories/session/`) — check for any in-progress turnover
     notes written by a prior agent in the same conversation.

  After completing this work-order, the LLM MUST:
  1. Update (or create) the workstream state file in `/memories/` with this
     work-order’s status, key decisions, and the next item’s start checklist.
  2. Optionally write a session turnover note to `/memories/session/` if handing
     off within the same conversation.

  Skip this section if `workstream_action_item_ref` is empty and the work-order
  is not part of a named MVP sprint.
-->

| Step | Memory location | When |
|------|----------------|------|
| Read on start | `/memories/` (user memory, auto-loaded) | Always — workstream state, prior decisions |
| Read on start | `/memories/session/` | Always — in-progress turnover from current session |
| Write on complete | `/memories/<workstream>-state.md` | When `workstream_action_item_ref` is set |

---

## References

<!--
  Links to related documents, ADRs, issues, or prior art. Use relative paths
  for workspace docs.
-->

- <!-- Link or reference -->
