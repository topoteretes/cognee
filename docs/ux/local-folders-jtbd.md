# Local Folders — Jobs-to-be-Done

Source: grill-me design session with the team-stack operator, 2026-12-15
(FR-0032 P4 redesign). Agent: `se-ux-ui-designer`.

## Persona

- **Who**: John — sole operator of the team-local stack on a 16 GB laptop.
  Expert in the CLI/runbook world; new to the sync UI as a *user*.
- **Device/context**: Desktop browser, focused sessions, often right after
  editing files in the source folders on the same machine.
- **Mental model**: thinks in **datasets by name** (10 of them); mounts are
  plumbing. He lists datasets from memory, not UUIDs.
- **Stakes**: a wrong apply can forget documents or ingest a secret; a missed
  drift means `recall()` answers from stale/deleted files.

## Jobs (all four in scope, one page)

1. **Bring an existing dataset under sync.** "When I already ingested a folder
   via CLI, I want it attached to that folder, so drift gets previewed and
   applied without re-ingesting."
2. **Create a brand-new sync.** "When a folder has never been ingested, I want
   to bind it to a dataset and run the first sync through the same engine."
3. **Check drift and apply.** "When I've edited files, I want to see exactly
   what changed per folder — counts first, files on demand — then apply."
4. **Fix a broken sync.** "When a run blocks (mount changed, secret scan,
   empty root), I want the reason on the thing itself and the recovery action
   next to it."

## Current solution & pain points (observed 2026-12-15)

- Current: single form — mount buttons, one UUID text box, preset dropdown.
- Pain: mount buttons rendered black-on-black (invisible); slots not shown as
  choices; no indication that the *last clicked folder* is the bound root;
  UUID required from memory; Create failed with the opaque fetch error
  "No connection to the server." (a CORS-preflight `TypeError`, indistinguishable
  from network/server failure); preview results required a page reload to see.
- Consequence: the operator cannot tell which dataset a folder belongs to,
  whether binding happened, or why Create failed — so he stops trusting the UI
  and goes back to the CLI.

## Job statement (design north star)

> When I've edited my source folders, I want to open Local Folders, scope the
> mappings I care about, preview all of them, and apply the ready ones — so my
> datasets stay current without a CLI session, a UUID hunt, or a reload dance.
