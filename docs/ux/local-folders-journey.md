# Local Folders — User Journey Map

Source: grill-me session 2026-12-15. Persona and jobs: `local-folders-jtbd.md`.

## Journey: "Resync the folders I touched this week"

### Stage 1 — Arrive & orient
- **Doing**: Opens Integrations → Local Folders.
- **Thinking**: "What state is everything in? Anything blocked?"
- **Feeling**: 😟 Uncertain — today: empty-looking page, invisible buttons.
- **Pain**: No fleet view; mounts/datasets/sources are three disconnected lists.
- **Opportunity**: Dataset-centric tile board; every tile carries its sync-state
  badge, so the page answers "anything blocked?" in one glance.

### Stage 2 — Scope
- **Doing**: Finds the mappings for the folders edited this week; adds them to
  resync scope. Two datasets were CLI-ingested long ago (detected, not yet
  sources); the rest are real sources.
- **Thinking**: "These four. The detected ones — will it adopt without
  re-ingesting?"
- **Feeling**: 😌 Moving; 😐 cautious at detected tiles.
- **Pain (today)**: UUID typing; which-folder-is-bound ambiguity; black-on-black
  buttons; slots not presented as choices.
- **Opportunity**: Tiles labeled by dataset+folder with document counts;
  click-to-scope (drag enhancement); scoping a detected tile binds+adopts and
  the tile narrates "Source created · N documents adopted".

### Stage 3 — Preview all
- **Doing**: Presses "Preview all (4)"; tiles flip to previewing, then settle
  with counts (new/changed/missing) or a blocked reason.
- **Thinking**: "One blocked — secret scan. The other three look right."
- **Feeling**: 😊 In control — state narrated per tile, no reload.
- **Pain (today)**: reload-to-see-counts; one opaque error for all failures.
- **Opportunity**: Poll-based per-tile narration; typed errors — transport
  banner (with the API URL + origin hint + Retry), server refusals attached to
  their tile with the server's reason text.

### Stage 4 — Apply the ready ones
- **Doing**: Presses "Apply ready (3)"; the blocked tile stays untouched with
  its Review action. Tiles complete one by one.
- **Thinking**: "Three synced. I'll deal with the secret finding next."
- **Feeling**: 😌 Satisfied, slightly unfinished.
- **Pain (today)**: apply gating invisible (preview-required badge aside).
- **Opportunity**: Per-tile Apply enablement mirrors server gates; batch applies
  the ready subset and reports per-tile outcomes.

### Stage 5 — Set and forget (occasional)
- **Doing**: Expands a tile, sets its schedule ("daily"), collapses.
- **Thinking**: "Now it keeps itself current."
- **Feeling**: 😊 Done.
- **Opportunity**: Schedule lives in tile Details; a `⏰ daily` chip on the tile
  face keeps the fleet readable.

## Success metrics

- Cold page → two existing datasets scoped, previewed, and applied with **no
  CLI, no UUID typing, no page reload**.
- A blocked tile explains itself (reason + next action) without a server log.
- Zero invisible/disabled-looking controls: every interactive element has
  visible text (≥4.5:1) and a label.
