# ADR-0004: Folder sources as a non-OAuth integration with destructive sync

## Status

Accepted (FR-0032, 2026-12-14)

## Context

Folder ingest could add new files but could not track drift: an edited file
refused the whole re-ingest (HTTP 409), a deleted file stayed in memory
forever, and the low-memory, secret-scanned CLI ingest had no server-side
equivalent for the UI or a scheduler. The integrations framework already
provides connections, `sync_now`, an opt-in scheduler with per-connection
policies, pause/resume and progress — but its base class demanded an OAuth
round trip a local folder cannot perform.

## Decision

- Split a non-OAuth `Integration` base (sync, resource picker, disconnect
  data rules) out of `OAuthIntegration(Integration)`; the registry and the
  scheduler type on `Integration`, and only the OAuth routes keep refusing
  non-OAuth providers (404).
- A folder source is one `local_folder` connection row per (root, dataset).
  Ownership of `Data` rows is a server-maintained membership table — never
  inferred from caller-supplied origin metadata — and adds are pinned to
  `uuid5(source_id, relative_path)` so content-hash dedup can neither merge
  nor later forget the wrong row. Hash dedup excludes member rows.
- A sync classifies new/changed/incomplete/unchanged/missing under the
  dataset lock, scans staged copies through a registered preflight hook
  (no-op upstream; the team's pinned Gitleaks on the team stack), then
  applies add → update → forget. Stop is cooperative: no new action starts,
  an in-flight background cognify is cancelled via the FR-0027 path, and a
  run stopped before the forget phase forgets nothing.
- Destructive guards fail closed: a fail-closed listing (walk/stat/symlink
  errors block), an empty root with members, an unconfigured slot, a changed
  mount pin, and — for scheduled runs only — forgetting every member.
- `dataset_name()` is `None` for this provider, so the generic disconnect
  refuses `delete_data=true` (400); removing documents goes through the
  local-folder route, which forgets member rows one by one.

## Consequences

- One sync engine serves the UI, the team CLI and the scheduler; behaviour
  cannot diverge between them.
- A manual apply can forget every member (after its preview); a scheduled
  one cannot — the one outcome a lost mount produces.
- The rename of a file is missing + new with a new `data_id`; keeping the id
  across a rename is explicitly out of scope.
- Upstream candidates: the generic engine, the base split, `cognify(data_ids=...)`
  and `update()` option forwarding. Team-proprietary: the Gitleaks hook and
  deployment pins.
