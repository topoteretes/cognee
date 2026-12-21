# Local Folders — Flow Specification (FR-0032 P4 redesign)

Source: grill-me session 2026-12-15. Jobs: `local-folders-jtbd.md`;
journey: `local-folders-journey.md`. Decisions D1–D9 below are settled.

## Page structure (D1, D2)

Dataset-centric **tile board**. One tile per folder↔dataset pairing:

- **Real source tiles** — folder bound to a dataset, syncing on demand/schedule.
- **Detected tiles** — pairings inferred server-side from existing documents'
  origin folders in each dataset (grouped per folder; a dataset fed from two
  folders yields two tiles). Visually distinct: "Detected · not yet a source ·
  N documents found".
- **New-mapping tile** — opens the creation wizard (D5).
- Empty-board state (no mounts configured) says so explicitly with the likely
  cause — never a blank area.

## Tile anatomy (D6)

At rest: dataset name (title), folder path (truncated, full on hover), sync-state
badge, document count, preset chip (Default / Small memory / Custom), schedule
chip when scheduled, primary next action. **Details** expands inline: last run
(mode, trigger, actor, when), per-class counts, scan result + findings count,
schedule editor (D7), secondary actions (Edit preset, Rebind, Remove).

## Scope tray & batch operations (D3, D4)

- Click-to-scope is primary ("Add to resync" → "In scope ✓"); drag-and-drop is
  an enhancement only. Scoping a detected tile binds it immediately (create +
  adopt) and the tile narrates "Source created · N documents adopted" as it
  flips to a real source tile.
- Sticky tray actions: **Preview all (N)**, **Apply ready (N of M)**. Runs are
  per-source sequential; each tile shows its own live state. One blocked tile
  never stalls the others.
- **Stop** appears on tiles with an active run (cooperative stop semantics are
  the server's).

## New-mapping wizard (D5)

Three steps, each validating before advancing:
1. **Dataset** — dropdown by name (UUID shown small beneath; never typed).
2. **Folder** — slot→folder browser; explicit radio-select; chosen path echoed.
   If existing documents for that dataset live under the chosen folder, the
   summary says "N existing documents will be adopted".
3. **Preset & confirm** — Cognee default / Small memory footprint
   (sequential · 1 · 16) / Custom; summary line "folder → dataset · preset ·
   first apply needs a preview". Confirm creates the source and offers Preview.

## Apply gating (D4)

Per-tile Apply enables only when that tile's preview is done-and-current.
"Apply ready" runs exactly the ready subset. Blocked tiles keep their reason
and recovery action (Review findings / Rebind) on the tile.

## Live state (D8)

While any visible tile has an active run, poll the runs surface ~3s for scoped/
visible sources; tiles narrate phase then terminal counts. Polling stops when
all visible tiles are terminal. State re-derives from latest run per source
after reload — no client-side run memory is authoritative.

## Error model (D7)

- **Transport failure** (no response): persistent banner naming the API URL
  attempted, plain-language checks (stack up? UI opened at the pinned origin
  `127.0.0.1:3000`?), Retry button. Never rendered as a form error.
- **Server refusal** (409 overlap, 422 blocked, mount changed): server's reason
  text on the owning tile/field + Details expander (status code inside).
- **Permission** (403): inline "read-only for this dataset" text; actions
  disabled for read-only users.

## Accessibility requirements (per designer agent checklist)

- [ ] All interactive elements reachable by Tab, logical order, visible focus
- [ ] Editor/menus operable by Enter/Space; Escape closes wizard/expanders
- [ ] Text contrast ≥ 4.5:1 (buttons/host paths included — regression here);
      focus outlines ≥ 2px; targets ≥ 24px (44px for primary actions)
- [ ] Status never by color alone (badge text + icon)
- [ ] Inputs have visible labels (not placeholder-only); errors linked via
      `aria-describedby` and announced (`role="alert"` for transport banner)
- [ ] Dynamic tile state changes announced politely (`aria-live`) without
      per-poll chatter — announce terminal transitions only

## Revision 2026-12-15 (v2, after first live use)

Live research on the team stack found three defects in the v1 implementation;
the iterations below are the correction plan (all implemented same-day):

- **R1 — Detection fragmented per directory (2023 tiles).** Grouping by
  immediate parent directory produced one tile per leaf folder (2011 from
  `git-repository-prose`) and included cognee's own storage paths.
  **Fix:** infer the top-level ingested root per dataset — build the folder
  tree over the allowed roots, recurse past aggregate roots, descend
  documentless single-child chains, and stop at the first folder that holds
  documents or branches. Paths outside configured roots and inside cognee
  internal roots are excluded. Indistinguishable cases (one recursive ingest
  vs two sibling ingests) resolve to the branching top-level folder; precise
  binding stays available via the wizard.
- **R2 — Create-source 500: `INTEGRATION_CREDENTIALS_KEY` never provisioned.**
  Server log: `POST /sources 500 RuntimeError: INTEGRATION_CREDENTIALS_KEYS
  (or legacy INTEGRATION_CREDENTIALS_KEY) is not configured`. The crypto
  keyring requires a base64 32-byte key; the team deployment generated
  JWT/salt secrets but not this one (latent: OAuth connects fail the same
  way). The UI made it invisible: the 500 landed as small tile text while
  **Apply ready** (correctly disabled pre-preview) looked like the broken
  button. **Fix:** `cognee_team.py` generates the key once (base64 of 32
  random bytes, only when absent), injects it via compose runtime env;
  `check` verifies it is present; the router maps configuration
  `RuntimeError`s to **503 with a plain-language detail** instead of 500.
- **R3 — Detected tiles had no Details expander (spec deviation).** Only real
  source tiles expanded. **Fix:** detected tiles get the same Details
  treatment (dataset id, folder, counts, adoption explanation, direct
  "Create source & preview" action), plus per-tile "Working…" state during
  batch operations and an explicit Apply-unlocks-after-preview hint in the
  tray, so a correctly-disabled Apply button reads as guidance, not failure.

Iteration order: R1 (backend grouping + tests) → R2 (deployment key +
503 mapping + pin check) → R3 (tile details/working states) → live-stack
verification (rebuild both images, `up`, detected count, create+preview the
serviceNow dataset, confirm drift counts) → close out in FR-0032 evidence.

**Live verification (2026-12-15)**: detected tiles 2,023 → 6 top-level tiles
(one per ingested root); credentials key present in container after `up`
(check passes); `POST /sources` for `serviceNow-Dev-documents` →
`/sources/2/serviceNow-Demo/docs` returns 201 with adoption; preview `done`
with `new=1` (the operator's on-disk test file), `unchanged=2` (adopted),
scan passed. Apply deliberately left to the operator in the UI.

## Revision 2026-12-15 (v3, after first apply): adds never landed

Live evidence: apply run `done`, per-file rows `new → failed (IngestionError)`,
applied counts `{}` — while the tile read "Synced" from *planned* counts.

- **Root cause**: the sync handed `add()`/`update()` the staged **paths**
  under `/tmp/...`. Strict ingest (`COGNEE_STRICT_INGEST_PATHS=true` on the
  team stack) refuses caller paths outside the configured roots, and refuses
  cognee-managed roots too — so *no* staging location can pass as a caller
  path. Every add failed 400 (`Local path is outside allowed ingest roots`).
- **Fix**: hand the loaders an **upload-shaped handle** to the staged copy,
  never a path and never raw bytes (the saver rejects `bytes` inside a
  DataItem — verified live in iteration 2). Adds are
  `DataItem(data=UploadFile(filename, staged_handle), data_id=pinned,
  external_metadata={"source_uri": <original file URI>})`; updates likewise.
  Uploads bypass path policy at every layer (strict preflight, saver,
  incremental loader) while the scan still runs on staged copies.
- **Honesty fix**: per-file failures recorded `failed` rows but the run
  still closed `done`. Runs with any failed file now close `failed`
  (`SyncItemsFailed`); the tile reads Failed, never Synced, over planned
  counts. Failed files keep no member row, so the next apply retries them
  as `new` — no manual cleanup.
- **Iteration 3 (same day, live)**: with adds landing, the run then died in
  `_await_cognify_terminal` — it referenced `PipelineRunStatus.
  DATASET_PROCESSING_COMPLETE`; the real member is `..._COMPLETED`. First
  live apply added one file, then crashed before completing the run. Fixed
  enum name + regression test exercising the real enum. Lesson recorded:
  every layer of this engine needs one live-stack pass per deployment shape
  (strict ingest on, gate open) — unit mocks at the seams missed all three
  successive failures (path policy, saver input shapes, enum names).

## Backend requirements implied

- **Detected-mappings read**: per dataset, group `Data` rows by origin folder
  (path-derived), excluding documents already members of a source; return
  folder, dataset id/name, document count. (New endpoint under
  `/integrations/local_folder/`.)
- **Adoption count** for wizard summary: reuse the same detection grouping for
  a candidate (dataset, folder) pair.
- Existing endpoints suffice for: create/adopt, preview, sync, stop, runs +
  files paging, policy GET/PUT/pause/resume, mounts/browse.

## Design principles

1. Datasets by name; mounts are plumbing revealed only inside flows.
2. The tile is the unit of state — every status, count, and error has a tile
   home; nothing important lives only in a toast or a log.
3. Batch is a tray of singles: convenience without weakening per-source gates.
4. Detection before creation: the common path (already ingested) is one scope
   click, not a form.

## Revision 2026-12-19 (FR-0033): required `.cogneeignore` at the source root

Folder-source creation now reconciles `<root>/.cogneeignore` before the source
exists (after overlap checks, before insert): present proceeds untouched;
missing requires the recorded choice (standard template or custom content,
chosen in the wizard's ".cogneeignore at the folder root" select) installed
atomically at the target root; no choice blocks creation with
`cogneeignore_missing` and creates no source. Preview/sync runs re-check
presence before listing: a deleted file closes the run `blocked`
(`cogneeignore_missing`, members unchanged) and the tile offers **Restore
.cogneeignore**, which rewrites the recorded approved template/custom content.
Preview generation is gated on the same check, so drift counts never appear
for a root that would be refused. Browse marks ignored folders using the
candidate folder's own rules. See `docs/guides-this-custom-fork/cogneeignore.md`.
