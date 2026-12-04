---
name: FR-0029-merge-upstream-releases-into-the-fork
primary: docs/guides/cognee-fork-upstream-sync.md
tests:
skills: gh-cli, devops-rollout-plan
status: implemented
priority: High
sprint: Sprint-2026-Dec
assignee: John Castano
completed_on: 2026-12-03
completion_evidence: "v1.6.11 merged by merge commit 5df98ac08 (PR #19), v1.6.11 is an ancestor of origin/main; deployed as cognee-team:sync-v1.6.11; dataset compare IDENTICAL, CHUNKS search 3 hits, sync_canary ingested then forgotten, fr0026-clean-sample N=16 about 880 s against the 1,268 s limit, graph_edges falling. Deviations: PR #19 body left as the template (facts recorded in this FR)."
workstream_action_item_ref:
---

# Feature Request: Merge upstream cognee releases into the fork, starting with the first sync

**ID:** FR-0029
**Status:** Implemented (2026-12-03). Merged and deployed; two PR-body criteria met in this document instead; follow-up: rebuild the UI image
**Priority:** High
**Raised by:** John Castano
**Date:** 2026-12-01
**Target milestone:** Q4-2026
**Sprint:** Sprint-2026-Dec
**Assignee:** John Castano

---

## Problem

The team repository has never taken an upstream change. `origin/main` (`US-CHI-EVDN-MSP/sandbox-cognee`)
starts at the squashed import `12a91fb3c`, whose content is upstream `b32d8afc5` (2026-10-01) plus
the fork's changes. Upstream has since released v1.6.5 to **v1.6.11**. The last local fetch on
2026-11-13 already counted 1,661 upstream commits after the base.

The cost of the gap is no longer theoretical. FR-0026 hit four upstream bugs, and each had been
fixed upstream weeks earlier. The first row is the one that blocks the GIT-HOME full-corpus run:

| Problem hit in the fork | Upstream fix | In release |
| --- | --- | --- |
| Ladybug `add_edges` ran a per-row relationship `MERGE`, whose cost grows with graph size. In the 2026-12-01 full-corpus run, one 16-chunk store call took 6 s at the start and 160-290 s after 20 h (graph-edge write 0.7 s → 140-190 s for the same ~370 edges). Projected finish: 23 days at best, about 8 months on trend. Not backported. | COG-6773: `e4cd14967` (#4530, primary-key bulk writes) and `b43c8824b` (#6210, one edge lookup per call, then separate `CREATE` and `UPDATE`) | **v1.6.6** and later |
| LanceDB version growth: 10-25 s per chunk (FR-0025/FR-0026 incident) | `f6052deff` (2026-10-02) bounded compaction | v1.6.8 and later |
| Ladybug 0.19.0 charged every CHECKPOINT about 9 MiB of a 32 GiB budget; long cognify runs die with "Maximum database size … reached" (FR-0026 run G) | `2b0eac807` (2026-11-12) ladybug 0.22.3, `max_db_size` 128 GiB | v1.6.8 and later |
| `chunk_by_sentence` rebuilt the embedding config per word (about 15 s per MB, blocking the event loop) | `2ab510cf3` (2026-11-04) | v1.6.8 and later |

Beyond those:

- **Security backlog:** the image misses upstream security fixes since 2026-10-01 (SSRF blocks in
  SPARQL and JSON-LD, `ALLOW_HTTP_REQUESTS` enforced on every surface, URL inputs refused before
  work starts, dependency-alert fixes; see FR-0018 Problem).
- **FR-0028 overlap:** upstream added GLiNER extraction on a remote worker (`7a0f66ebb`, SDK-980),
  which overlaps FR-0028.
- **Cherry-picking does not scale.** FR-0026 cherry-picked two of these fixes (see "Upstream
  backports" in `docs/divergence-register.md`), but the fixes form dependency chains: the Ladybug
  pin needs the lock file, extension digests and a migration map.
- **The conflict surface grows every week:** 72 files are changed by both sides now.

## Proposed Solution

Bring upstream in by **merge**, origin-first:

1. Merge the latest upstream **release tag** into a `sync/upstream-<tag>` branch cut from
   `origin/main`.
2. Resolve conflicts using the divergence register.
3. Verify locally and on the team stack, with a storage backup and a rehearsed rollback.
4. Land it on `origin/main` through a PR merged with a **merge commit**.

After that, every new upstream release follows the same routine, and `git rerere` replays earlier
conflict resolutions.

**Phase 0, in scope: FR-0018 Part A.** It links `origin/main` to upstream history with a one-time
`-s ours b32d8afc5` merge, and makes "merge commit" the only merge method on `origin`. Without the
link, `git merge <tag>` fails with "refusing to merge unrelated histories", whichever remote the
tag is fetched from. FR-0018 keeps the specification (commands, merge settings, branch protection,
acceptance criteria); this FR executes it as Phase 0 and does not close until FR-0018's acceptance
criteria are checked.

`origin-fork` (`gh-jcastano/cognee`) has no role in the intake. It is already at upstream
(`f63e43e4b` on 2026-12-02, 0 fork commits), so fetching from it returns the same commits as
fetching from `upstream`, and it has no history in common with `origin` either. Fetch release tags
from `upstream` directly: `gh repo sync` moves branches, not tags. Optionally, it can be
fast-forwarded with `gh repo sync gh-jcastano/cognee`, for clean upstream-candidate contributions
only.

---

## User Stories

- As a **fork maintainer**, I want **upstream releases merged into the team repo with only real
  conflicts to resolve**, so that **bug and security fixes reach the deployed image without
  hand-picking commits**.
- As a **team-stack operator**, I want **each sync deployed behind a storage backup with a tested
  rollback**, so that **the ten ingested datasets cannot be lost to an upstream storage migration**.
- As a **team member with a clone of `origin`**, I want **syncs to land as ordinary merge commits**,
  so that **`git pull` keeps working and no published history is rewritten**.
- As a **feature-request author**, I want **fork changes that upstream now covers retired at sync
  time**, so that **the fork carries as little divergence as possible**.

---

## Acceptance Criteria

Status as of 2026-12-03. Every criterion is `[x]`, two with the deviation noted in place. `PR #n` is on
`US-CHI-EVDN-MSP/sandbox-cognee`. Home-directory files are on the operator's laptop and are not in git.

- [x] **Phase 0 is complete (FR-0018 Part A).** Done 2026-12-02, merged as PR #17:
  - [x] `git merge-base origin/main upstream/main` prints `b32d8afc5…`. Link commit `6330fef85`
    (parents `94f44b5b5` and `b32d8afc5`, no file changes); PR #17 merge commit `179f5bde6`.
    The pre-link tip `94f44b5b5` is still an ancestor (no rewrite). Since the sync the merge base is
    `c78a56ff4` (the `v1.6.11` tag): `git merge-base origin/main upstream/main`.
  - [x] `gh api repos/US-CHI-EVDN-MSP/sandbox-cognee --jq '[.allow_merge_commit,.allow_squash_merge,.allow_rebase_merge]'`
    prints `[true,false,false]` (re-run 2026-12-03). The `main` protection API prints `[false,false]` for
    force-push and deletion (recorded 2026-12-02).
  - [x] `git merge-tree --write-tree origin/main v1.6.11` fails with no unrelated-histories error:
    exit 1, **38 conflicted files**, as simulated (FR-0018 Appendix A).
  - [x] The link commit SHA and the PR merge commit SHA are in the sync guide
    ([cognee-fork-upstream-sync.md](../../docs/guides/cognee-fork-upstream-sync.md), "One-Time Setup").
  - [x] FR-0018's documentation criteria: `docs/divergence-register.md` and the deployment-guide
    status row, landed in `3ac0afddd` (PR #18); status row updated again after the deploy (PR #21).
- [x] `git config --get-regexp '^alias\.(pushboth|mirror)'` prints nothing (re-run 2026-12-03).
- [x] `git merge-base --is-ancestor <tag> origin/main` exits 0 for the synced tag: `<tag>` =
  **`v1.6.11`** (`c78a56ff4`), exit 0, run 2026-12-03 on `origin/main` at `6abd45f51`.
- [x] The commit that landed the sync on `origin/main` has two parents: `5df98ac08` (PR #19), parents
  `bea2fee00` and `8a8da0ea2`. The sync commit `8a8da0ea2` also has two parents: `bea2fee00` and the
  tag `c78a56ff4` (`git log --format='%h %p' -1 <merge>`).
- [x] **Accepted deviation.** The PR body records the conflict count, a per-file resolution table, the storage backup path and
  the rollback image tag. **Not met as written, and accepted at closeout:** the body of PR #19 is the unfilled repository
  template, and PR #20 was a docs follow-up. The same facts are recorded here and in the register:
  - conflict count 38: this FR ("Resolution decisions") and the sync guide's sync log;
  - kept side and retired changes: "Resolution decisions" and the register's "Fork changes retired by
    the v1.6.11 sync" table, plus the rewritten hotspot rows (`docs/divergence-register.md`);
  - backup: `~/.cognee/team-local-backup-2026-12-02-pre-sync` (the other two backups in that folder
    are `...-2026-12-01-pre-ladybug-0.22.3` and `...-2026-12-02-run-stopped`);
  - rollback image: `cognee-team:pre-sync` (`50f0281c9763`, built 2026-12-01 20:25 UTC), the same image
    as `cognee-team:dev`.

  The per-file table is the part with no single home: the decisions are grouped by theme in this FR, and
  the file lists are in the register, but there is no one-row-per-file table. To meet the criterion
  literally, edit the PR #19 description on GitHub.
- [x] All of these pass on the sync branch, with the exceptions listed. Results: "Verification
  results" table below; the failures listed there were tested against `main` and upstream `v1.6.11`:
  - `uv lock --check`: pass (the lock file is upstream's, byte for byte).
  - `uv run ruff check .`: pass on touched files; four findings elsewhere were already on `main` or in
    upstream files.
  - `uv run pytest cognee/tests/unit -q`: 17,282 passed, 21 failed (14 missing OpenTelemetry packages,
    1 keyless recall test, 1 `test_code_repo` that also fails on pre-merge `main`, the rest fixed).
  - `uv run pytest cognee/tests/unit/deploy -q`: 131 passed.
  - `(cd cognee-mcp && uv run pytest -q)`: 254 passed.
  - `(cd cognee-frontend && npm ci && npm test)`: 203 suites pass; the 9 failing suites also fail on
    upstream `v1.6.11` (`TextEncoder` in the jsdom setup).
- [x] `docker build -t cognee-team:sync-v1.6.11 .` succeeded: image `e614d9bfb486`, built 2026-12-02
  17:28 PST (`docker images`); `cognee 1.6.11-local`, `ladybug 0.22.3`.
- [x] The team stack on `cognee-team:sync-v1.6.11` reports healthy (`docker ps`: `Up`, `(healthy)`) and its
  startup logs show the migrations completed. First start took about 3 minutes, longer than the compose
  health wait, so `up` reported "unhealthy" while the API was still starting.
- [x] Every baseline dataset still exists with the same document, node and edge counts:
  `sync_baseline.py --compare ~/.cognee/sync-baseline-2026-12-02.json` printed `IDENTICAL` for all 12
  datasets (`~/.cognee/after-sync.json`). A `CHUNKS` search on `cloudreach-IR-contracts` returned 3 hits.
  Since then `fr0026-clean-sample` was deliberately rebuilt by the benchmark (now 3,818 nodes and 8,558
  edges, `~/.cognee/sync-after-bench.json`); the other datasets are unchanged.
- [x] The canary dataset `sync_canary` is ingested, then deleted with `forget`.
  - [x] Ingest: `scripts/cognee_ingest.py /sources/3/OPENSRC/kiro-ecosystem-graph --dataset sync_canary
    --documents-only --processing-mode sequential` ended `status: completed`, 10 items, 490.7 s, pipeline
    run `fae90f28-4eb4-42a6-b0bd-7429ffbab028` (2026-12-03). `docker logs cognee-team` holds 0 lines
    containing `Maximum database size` and 0 containing `Too many concurrent writers`.
  - [x] Deleted with `POST /api/v1/forget {"dataset": "sync_canary"}` on 2026-12-03. A dataset listing
    afterwards (`~/.cognee/sync-after-canary-forget.json`) has 12 datasets and no `sync_canary`; the
    other eleven baseline datasets are unchanged (`fr0026-clean-sample` as rebuilt by the benchmark).
- [x] `fr0026-clean-sample` at N=16 after the sync took about **880 s**, against the 1,268 s limit
  (1,057 s plus 20%). Log timestamps: extraction started 02:08:29, last store call 02:23:08 UTC on
  2026-12-03; the monitor reported `DONE` at 02:23:14 (`~/.cognee/fr0029-bench-2026-12-03.jsonl`). This is
  the log span, not the `pipeline_runs` row.
- [x] COG-6773 is in effect. `graph_edges` in the `add_data_points timing` lines (milliseconds): mean
  1,450 for the first ten calls and 599 for the last ten (124 lines in `docker logs cognee-team`, same
  run), with the thirds at 1,039, 1,167 and 953. It falls, where it grew from 0.7 s to more than 140 s
  per call before the sync. LanceDB versions peaked at 186 and fell back to 142 on this completed
  50-document run. **Scope (2026-12-03):** this does not generalise to an interrupted corpus run;
  FR-0026 run J, on the same sync image, saw `DocumentChunk_text` at 5,522 versions and
  `TextDocument_name` at 5,389 during a 5,756-document indexing pass, because compaction runs only
  after a completed cognify and indexing has no periodic trigger. See FR-0026 for the open fix.
- [x] `docs/divergence-register.md` is updated (PR #21, #22): "Upstream backports" reads "None"; the table
  "Fork changes retired by the v1.6.11 sync" lists each retired change with its FR; the "Fork Base" row
  names `v1.6.11`; the file lists were regenerated from `git diff --name-status upstream/main...origin/main`.
- [x] `docs/guides/cognee-fork-upstream-sync.md` records the first sync and the cadence: the "Sync log and
  cadence" table (tag `v1.6.11`, merge commit `5df98ac08`, PR #19, 38 conflicts) and the rule "each
  upstream release tag, or at least monthly".
- [x] The status row of `docs/guides/cognee-team-local-deployment.md` no longer says the image lacks
  upstream changes: it reads "Deployed" with the evidence (PR #21, #22).
- [x] **Accepted deviation.** The storage backup path and the rollback image tag are recorded in this
  document, not the PR body (see the PR-body item above).

### Follow-ups found while closing (not in the original criteria)

- **The running UI image predates the sync.** `cognee/cognee-ui:fork` was built 2026-11-30; the sync
  changed `cognee-frontend` (four API routes, `LocalSignInForm.tsx`, the deleted default-password file).
  `up` reuses an existing image, so rebuild it with `docker build -t cognee/cognee-ui:fork cognee-frontend`
  and `up` again.
- The API image needs no rebuild: `git diff --stat 8a8da0ea2 origin/main` shows documentation files only.

---

## Scope

### In scope

- **Phase 0: FR-0018 Part A**, as specified in FR-0018: the one-time `-s ours b32d8afc5` link merge
  into `origin/main` through a PR, merge-commit-only and force-push/deletion protection on
  `origin`, and the local git config. FR-0018 stays the specification.
- The first sync, to the latest release tag at execution time: conflict resolution, verification,
  deployment to the team stack, and documentation.
- **Retiring fork changes that upstream supersedes.** At minimum:
  - the two backports (`2b0eac807`, `2ab510cf3`);
  - the FR-0026 LanceDB table maintenance, in favour of upstream's compaction (`f6052deff`, fixed
    again in `2e80c6f24`).
- The documented routine for later syncs: each upstream release, or monthly, whichever comes first.

### Out of scope

- FR-0018 Part B and anything that pushes `origin` content to `origin-fork` (parked).
- Contributing `upstream-candidate` changes upstream.
- Implementing FR-0028. After the sync it is re-scoped against upstream's remote GLiNER worker.
- Syncing upstream `dev`. Only release tags are synced; `upstream/main` is used only for a specific
  fix that is not yet released.

---

## Affected Components

| File or module | Change type | Notes |
| --- | --- | --- |
| `origin` refs: `sync/link-upstream-base` (Phase 0), `sync/upstream-<tag>`, merge commits on `main` | Modify (git) | Merge commit only; never squash or rebase |
| GitHub settings of `US-CHI-EVDN-MSP/sandbox-cognee` | Modify | Phase 0: merge commits only; block force-push and deletion on `main` (FR-0018 "Merge settings and protection") |
| `pyproject.toml`, `uv.lock` | Modify | Taken from upstream, then fork pins reapplied, if any are still needed |
| Conflicted files | Modify | Refreshed list at execution. Latest measurement: **38 files** against v1.6.11 on 2026-12-02 (real merge base since the link, 2026-12-02; the list is in "Context Handover"). Older baselines: FR-0018 Appendix A (19 files on 2026-11-14); files changed by both sides since `b32d8afc5` (72 on 2026-12-01) |
| `cognee/infrastructure/databases/vector/lancedb/LanceDBAdapter.py`, `cognee/infrastructure/databases/vector/config.py`, `cognee/infrastructure/databases/vector/lancedb/subprocess/proxy.py`, `cognee_db_workers/lancedb_worker.py`, `cognee_db_workers/lancedb_protocol.py` | Modify | Retire the FR-0026 LanceDB maintenance in favour of upstream's compaction, unless measurement shows a regression |
| `distributed/deploy/team/docker-compose.yml`, `.env.template` | Modify | Remove the `LANCEDB_OPTIMIZE_*` pass-throughs with the retired code; keep the other fork pins |
| `docs/divergence-register.md` | Modify | Empty the backports section; retire superseded changes; update Fork Base; regenerate the lists |
| `docs/guides/cognee-fork-upstream-sync.md` | Modify | Record the first sync and the routine cadence |
| `docs/guides/cognee-team-local-deployment.md` | Modify | Status row; rebuild note |
| `work-orders/feature-request/FR-0026-…md`, `FR-0028-…md` | Modify | FR-0026: compaction retired. FR-0028: re-scope note against upstream SDK-980 |

---

## Architecture Notes

### Repository topology (verified 2026-12-01)

| Remote | Repository | Visibility | State |
| --- | --- | --- | --- |
| `upstream` | `topoteretes/cognee` | Public | Fetch only (`pushurl = DISABLED`). Newest release `v1.6.11` (2026-11-26). Local refs were fetched 2026-12-02 (`upstream/main` = `f63e43e4b`, 2026-11-28). |
| `origin-fork` | `gh-jcastano/cognee` | Public, a GitHub fork | `main` is exactly upstream: `b32d8afc5` on 2026-12-01, `f63e43e4b` (= `upstream/main`) on 2026-12-02. 0 fork commits |
| `origin` | `US-CHI-EVDN-MSP/sandbox-cognee` | Private, not a fork | The squashed import plus fork PRs. Linked to upstream history at `b32d8afc5` on 2026-12-02 (PR #17, merge commit `179f5bde6`); before that, no shared history with `upstream` or `origin-fork` |

This working clone tracks `origin`. It was not cloned from `origin-fork`.

### Why the intake is origin-first, and not "reconcile in origin-fork, then pull"

- **There is nothing to reconcile in `origin-fork`.** It carries no fork changes, so updating it
  from upstream is a plain fast-forward with no conflicts. Verified 2026-12-02: its `main` is
  `f63e43e4b`, identical to `upstream/main`.
- **Pulling from `origin-fork` would not help `origin`.** Its commits are upstream's commits, with
  the same SHAs, and `origin` shares no history with them, so the pull hits the same
  unrelated-histories error. The cause is the squashed import `12a91fb3c` (a root commit with no
  parent), so only the FR-0018 link fixes it, whichever remote is fetched.
- **Cherry-picking from either remote does not need the link, but it does not scale.** `v1.6.11` is
  2,117 commits past `b32d8afc5`, and the fixes form dependency chains (see Problem).
- **Resolving conflicts there would publish private work.** The conflicts exist only where fork
  changes live. Resolving them in `origin-fork` means pushing work the register tags `proprietary`,
  corporate commit emails and org-identifying documents to a public repository. FR-0018 parked that
  design (Part B) for exactly this reason.

### Merge, not rebase or cherry-pick

| Method | Use | Why |
| --- | --- | --- |
| `git merge <tag>` on a sync branch, PR with a merge commit | **Always**, for intake | Keeps every published commit; clones need only `git pull`; rerere replays resolutions |
| `git rebase` onto upstream | **Never** | Rewrites published history, breaks every clone and open PR, and loses the link |
| `git cherry-pick -x` | Emergency backports only (as in FR-0026) | Recorded in the register as "drops on next sync" |
| Squash merge of a sync PR | **Never** | Drops the upstream parent and recreates the unrelated-history problem |

### Recommended local config (FR-0018)

`rerere.enabled true`, `rerere.autoupdate false`, `pull.ff only`, `fetch.prune true`. The rerere
cache is per clone, so run every sync on the same laptop.

### Other notes

- No new dependency, environment variable or public API from the fork. Upstream brings its own
  changes; read the release notes of every tag in the range.
- Removing the FR-0026 maintenance env vars (`LANCEDB_OPTIMIZE_EVERY_N_WRITES`,
  `LANCEDB_OPTIMIZE_CLEANUP_OLDER_THAN_SECONDS`) is a deployment-config change. List it in the PR.
- No ADR is needed. The topology decision is FR-0018's; an ADR for it is FR-0018's recommended
  follow-up.

---

## Rollout Plan

### 1. Executive summary

| Item | Value |
| --- | --- |
| What | Merge upstream release `<tag>` (v1.6.11 or later) into `origin/main`, and deploy it to the team stack |
| Why | Upstream bug and security fixes; less fork divergence; a base for FR-0028 |
| Risk | **Medium-high.** The code merge is reviewable; the risk is upstream storage migrations (relational Alembic, LanceDB migration code, Ladybug storage code) on the ten ingested datasets |
| Downtime | Team stack down for about 30 minutes during the deploy (Phase 4) |
| Rollback time | About 15 minutes: rollback image plus storage restore |
| Affected | Team stack API and UI, the MCP clients that use it, and clones of `origin` |

### 2. Prerequisites and approvals

- [x] **Phase 0 done: FR-0018 Part A merged** (2026-12-02, PR #17, merge commit `179f5bde6`). This is
  the history link, plus merge-commit-only and force-push and deletion protection on `origin/main`.
  Its documentation criteria remain open (see Acceptance Criteria).
- [x] `pushboth` and `mirror` aliases removed (done 2026-12-02). Both pushed to the public fork;
  this was FR-0018's immediate safety action. Also set that day: `rerere.autoupdate false` and
  `pull.ff only`.
- [ ] The FR-0026 branch is merged into `origin/main` with a merge commit, or explicitly deferred.
  Its backports and LanceDB maintenance are among the files this sync resolves.
- [ ] **No cognify run is active on the stack.** A full-corpus run must have finished or been
  stopped. The deploy restarts the API and migrates storage.
- [ ] Storage backup:
  `cp -a ~/.cognee/team-local/{system,data} ~/.cognee/team-local-backup-<YYYY-MM-DD>-pre-sync/`,
  checked with `diff -rq`.
- [ ] Rollback image: `docker tag cognee-team:dev cognee-team:pre-sync`.
- [ ] `gh auth status` shows the work account (`mw-gh-jcastano`) as active.
- Approval: the requester, John Castano, approves the go/no-go below. No other approver.

### 3. Preflight checks (go/no-go)

1. `git fetch upstream --tags --prune`. Choose `<tag>` as the newest `v1.6.*` release tag, and
   record it in the Acceptance Criteria.
2. Read the release notes from v1.6.5 to `<tag>`. List every storage or schema migration and any
   breaking environment change.
3. Record the pre-merge conflict count with `git merge-tree --write-tree origin/main <tag>`, and
   save the list to the PR draft.
4. Record the stack baseline:
   - from the API: every dataset's id, name and document count, plus graph node and edge counts;
   - from the step timing: the `fr0026-clean-sample` N=16 time, already known as 1,057 s from
     FR-0026 run I.
5. **Go/no-go.** All prerequisites are checked, and the conflict count is understood. The PR draft
   names the migration list, the backup path and the rollback tag.

### 4. Procedure

- **Phase 0, link (about 20 min, no stack impact): FR-0018 Part A. Done 2026-12-02** (steps 1 to 6
  below; step 6 gave 38 conflicts against `v1.6.11`). Run FR-0018's "Merge settings
  and protection" first, then its "One-time link" commands, from the work laptop with
  `gh auth status` showing `mw-gh-jcastano`:
  1. Set merge-commit-only and the `main` protection on `origin`.
  2. `git switch -c sync/link-upstream-base origin/main`, then
     `git merge --allow-unrelated-histories -s ours b32d8afc5`.
  3. Check that the link changes no files (`git diff --stat origin/main HEAD` prints nothing) and
     that `git merge-base HEAD upstream/main` prints `b32d8afc5…`.
  4. Push the branch, open the PR, and merge it with **Create a merge commit**.
  5. Record the link commit SHA and the PR merge commit SHA in the sync guide.
  6. Re-run the preflight conflict count with the real merge base:
     `git merge-tree --write-tree origin/main <tag>`. It replaces the simulated 38.

  Phase 0 touches only the private `origin`. The link is effectively irreversible (reverting the
  merge would not remove the history it added) and there is no reason to undo it.
- **Phase 1, merge (about 5 min):**
  `git switch -c sync/upstream-<tag> origin/main && git merge <tag>`.
- **Phase 2, resolve (hours, depending on conflicts):**
  - Follow the sync guide, "Resolving Conflicts": take upstream's version first, then reapply the
    fork change described in its FR.
  - Retire fork changes upstream now covers, at minimum:
    - the two backports (identical upstream);
    - the FR-0026 LanceDB maintenance and its compose and `.env.template` entries.
  - Fill in the PR resolution table as you go.
  - Commit the merge.
- **Phase 3, local verification (about 30 min):**
  - run every check in the Acceptance Criteria;
  - `gitleaks git --log-opts="origin/main..HEAD"` (a secrets scan of the merged range);
  - `docker build -t cognee-team:sync-<tag> .`
- **Phase 4, deploy to the team stack (about 30 min, stack down):**
  1. `cognee_team.py down`
  2. Take the backup.
  3. `COGNEE_STEP_TIMING=true cognee_team.py up --image cognee-team:sync-<tag> --source …`, with
     the same three sources as before.
  4. Watch the logs for migrations.
  5. Run the dataset and search checks, then the canary.
  6. Check the UI login and one MCP `recall`.
- **Phase 5, land (about 15 min):**
  1. Push the branch.
  2. `gh pr create -R US-CHI-EVDN-MSP/sandbox-cognee --base main --head sync/upstream-<tag>`.
  3. Merge with **Create a merge commit**.
  4. Update the register and both guides, either in the PR or in a follow-up PR.
  5. Merge `main` into the open branches.
- **Phase 6, benchmark (about 20 min):** re-run `fr0026-clean-sample` at N=16 and compare it with
  the run I baseline.

### 5. Verification signals

| Window | Signal |
| --- | --- |
| Immediate (0-2 min) | `docker build` OK; container `healthy`; "Relational migrations applied" plus any storage-migration log lines, with no errors |
| Short term (2-5 min) | Every baseline dataset is listed with the same document count; graph endpoints return the baseline node and edge counts; `CHUNKS` search answers; `/health` is fast |
| Medium term (5-30 min) | The `sync_canary` cognify completes; no `Maximum database size`, `Too many concurrent writers` or `Traceback` lines in the logs; memory is within the FR-0026 range |
| Long term (1 h or more) | `fr0026-clean-sample` N=16 is within 20% of 1,057 s; the next full-corpus run has no storage errors; UI and MCP clients work |

### 6. Rollback procedure

- **Triggers (any one):**
  - a check fails and its cause is not understood;
  - a migration errors;
  - a baseline dataset is missing or its counts changed;
  - the canary fails or shows storage errors;
  - the benchmark is more than 50% slower.
- **Before the PR merges:**
  1. `cognee_team.py down`
  2. `rm -rf ~/.cognee/team-local/{system,data}`, then
     `cp -a ~/.cognee/team-local-backup-<date>-pre-sync/{system,data} ~/.cognee/team-local/`
  3. `cognee_team.py up --image cognee-team:pre-sync --source …`
  4. Keep the sync branch for diagnosis. Do not merge it.
- **After the PR merges:**
  1. Restore storage and the image as above.
  2. `git revert -m 1 <merge-sha>` through a PR.
  3. Record in the sync guide that the next sync must first revert that revert.
- **Afterwards:** the dataset baseline matches, `/health` is OK, and one `CHUNKS` search answers.

### 7. Communication plan

| When | Who | How | Content |
| --- | --- | --- | --- |
| Before Phase 4 | Team-stack users (UI, MCP clients) | Team channel | Stack down for about 30 min; no ingests during the window |
| PR opened | `origin` contributors | PR description | Tag, conflict count, resolution table, retired fork changes, migrations, rollback plan |
| After the merge | Anyone with an `origin` clone | Team channel and PR | Sync landed; `git pull` is enough; merge-commit-only applies; merge `main` into your branches |
| On rollback | Same as above | Team channel | What failed, the state restored, the next step |

### 8. Post-deployment tasks

- **Within 1 hour:** confirm the acceptance criteria; read the logs for warnings introduced by the
  sync.
- **Within 24 hours:** run the benchmark; take the next full-corpus run, or a scheduled ingest, as
  the soak test.
- **Within 1 week:**
  - re-scope FR-0028 against the upstream remote GLiNER worker (SDK-980);
  - decide whether to keep any FR-0026 measurement tooling (step timing, monitor) as fork-only
    files;
  - write down lessons in the sync guide;
  - schedule the next sync.

### 9. Contingency plans

| Scenario | Symptoms | Response |
| --- | --- | --- |
| The conflict set is too large to review | Several dozen conflicted files | Merge in steps through intermediate release tags (for example v1.6.5, then v1.6.8, then `<tag>`), one merge commit and verification per step |
| Dependency or Docker build break | `uv lock --check` or `docker build` fails, for example the GLiNER install or the ladybug extension digest | Take upstream's `pyproject.toml`, `uv.lock` and `Dockerfile` verbatim, then reapply only fork pins still required |
| Slow storage migration | Startup takes many minutes on large LanceDB tables | Let it finish; the backup is the safety net. Rehearse on a copy of the backup first if the release notes mention LanceDB migrations |
| Relational migration failure | Alembic errors at startup | Roll back (section 6), then report upstream with the log |
| Upstream regression | Canary or benchmark fails on the new tag | Roll back; re-sync to the previous release tag |

### 10. Contacts

- Owner and executor: John Castano.
- No secondary on-call.
- Escalation for upstream defects: the `topoteretes/cognee` issue tracker.

---

## Security Considerations

- **Publishes nothing.** The intake touches only the private `origin`. `upstream` stays fetch-only.
  No `origin` content goes to `origin-fork`, and the `pushboth`/`mirror` aliases are removed first.
- **Supply chain.** The merge brings upstream dependency changes, including the lock file.
  - Review the dependency diff in `uv.lock` (package and version changes, not only the hashes).
  - Run gitleaks over the merged range before pushing.
- **The fork's security behaviour must survive the merge.** Several conflicted files are the
  fork's ingestion-safety code (FR-0007, FR-0019: strict ingest paths, `local_path_safety.py`,
  `save_data_item_to_storage.py`). When upstream's version is taken, reapply the fork change and
  keep the fork's tests green. Upstream may now enforce some of it itself; retire a fork change only
  if upstream's protection is equal or stricter.
- **Credentials.** Check `gh auth status` before every `gh` call; keep the `github-work` and
  `github-personal` SSH aliases separate.
- **The backlog is itself a risk.** Until this lands, the deployed image lacks upstream security
  fixes from 2026-10-01 onwards.

---

## Testing Requirements

### Unit tests

- The existing suites, run on the sync branch: `cognee/tests/unit`, `cognee/tests/unit/deploy`,
  `cognee-mcp`, and `cognee-frontend`.
- Fork tests for retired changes are removed together with the change. Fork tests for kept changes
  must pass unchanged, or be updated with the reason recorded in the PR.

### Integration tests

- **Storage migration on real data:** the team stack on the sync image opens every baseline
  dataset with the same counts.
- **End to end:** the `sync_canary` add and cognify, a `CHUNKS` and a `recall` query, then `forget`.
- **Performance:** `fr0026-clean-sample` at N=16 against the FR-0026 run I baseline (1,057 s).

### Manual verification steps

1. Run every prerequisite check, then the preflight steps 1 to 5. Record `<tag>` and the conflict
   count.
2. Merge and resolve. Check that the PR resolution table covers every file in the preflight
   conflict list.
3. Run the Phase 3 checks and the build.
4. Deploy (Phase 4). Walk through the verification signals table in order.
5. Open the UI, log in, and open two older datasets' graphs.
6. Merge the PR with a merge commit. Then confirm the merge commit has two parents and that
   `git merge-base --is-ancestor <tag> origin/main` exits 0.

---

## Open Questions

| Question | Best guess / status |
| --- | --- |
| Which tag? | The newest `v1.6.*` release at execution (v1.6.11 on 2026-12-02). It must be **v1.6.6 or later** for COG-6773. [resolve at execution] |
| Does the FR-0026 branch merge before this sync? | **Resolved 2026-12-02:** yes. The requester merged it into `origin/main` before starting this FR, so the sync resolves its backports and LanceDB changes in one place. |
| When can the stack go down? | **Resolved 2026-12-02:** the GIT-HOME full-corpus run was stopped by the requester, so no cognify run is active. The FR-0026 full-corpus rerun waits for this sync. |
| Keep the FR-0026 LanceDB maintenance, or upstream's compaction? | Upstream's (default). Keep the fork's only if the Phase 6 benchmark shows a regression. [resolve in Phase 6] |
| Require PRs on `origin/main`? | FR-0018 Open Question 4. Phase 0 does not require them (force-push and deletion block only). [unresolved] |
| Disable squash merging on `origin` for every PR, not only sync PRs? | FR-0018 Open Question 5. **Resolved 2026-12-02:** squash and rebase were turned off for the whole repository, and `[true,false,false]` is verified. Still to do: tell the team, since PRs #1 to #12 were squashed. [announce] |
| Track FR-0018 in git? | **Resolved 2026-12-02 by the requester: no.** FR-0018 stays untracked and is iterated on locally. Its content that other readers need (link commit SHAs, remote roles, routine, rules) goes in `docs/guides/cognee-fork-upstream-sync.md`, which is tracked. |

---

## Context Handover — Memory Check

`workstream_action_item_ref` is empty, so there is no memory check. This section is instead the
handover for the session that executes this FR, written on 2026-12-02 by the session that wrote it.

### State at handover

- **`origin/main`:** contains the FR-0026 branch (backports of `2b0eac807` and `2ab510cf3`, N=16
  default, monitor changes), merged on 2026-12-02 (`94f44b5b5`). **Phase 0 is done**: PR #17 linked
  `origin/main` to upstream (merge commit `179f5bde6`, link commit `6330fef85`), so
  `git merge-base origin/main upstream/main` now prints `b32d8afc5`. Before the link (verified
  2026-12-02) it printed nothing, for `upstream/main` and `origin-fork/main` alike; the only root
  commit is `12a91fb3c`. This branch has `origin/main` merged in (a merge commit with no file
  changes). `origin-fork` still shares no history with `origin`, by design.
- **Preflight run 2026-12-02:** newest tag `v1.6.11`; the five fix commits (`e4cd14967`,
  `b43c8824b`, `f6052deff`, `2b0eac807`, `2ab510cf3`) are all ancestors of it; `pyproject.toml` pins
  `ladybug==0.22.3`; the conflict count is 38. It was simulated first and re-run for real from
  `origin/main` after the link, with the identical file list. The `Dockerfile` extension digest
  was not checked.
- **Team stack:** the GIT-HOME full-corpus run (`git-repository-prose`, `01a2cec4-…`) was stopped on
  2026-12-02 at 383 of 5,756 documents. Its status reads `DATASET_PROCESSING_ERRORED` because of
  one document that failed on 2026-12-01 at 22:19 (LanceDB "Too many concurrent writers"), not
  because the run broke. Record its counts in the baseline as they are.
- **Datasets:** `fr0026-sample` was deleted by the requester (its graph file was never migrated to
  Ladybug 0.22.3 and could not be opened). The baseline has the nine production datasets, plus
  `fr0026-clean-sample` and the partial `git-repository-prose`. Two old probe datasets
  (`fr0005_probe`, `reader_own_probe`) belong to a second user.
- **Storage backups:** `~/.cognee/team-local-backup-2026-12-01-pre-ladybug-0.22.3` (before the
  Ladybug migration), and `~/.cognee/team-local-backup-2026-12-02-run-stopped` (after the run was
  stopped). Take a new pre-sync backup anyway (section 2).
- **Aliases:** removed on 2026-12-02 (local `.git/config` only). Re-check with
  `git config --get-regexp '^alias\.(pushboth|mirror)'` on any other clone or laptop.

### Conflict preview (measured 2026-12-02)

FR-0018's link does not exist yet, so the conflicts were simulated by supplying the fork base as
the merge base:

```bash
git merge-tree --write-tree --name-only --merge-base b32d8afc5 origin/main v1.6.11
```

This gives 38 conflicted files, all content conflicts:

- **Config and dependencies:** `.env.template`, `.gitignore`, `CLAUDE.md`, `pyproject.toml`,
  `uv.lock`, `examples/README.md`.
- **LanceDB (FR-0026 maintenance, retire per Scope):** `cognee/infrastructure/databases/vector/config.py`,
  `.../lancedb/LanceDBAdapter.py`, `.../lancedb/subprocess/proxy.py`,
  `cognee_db_workers/lancedb_protocol.py`, `cognee_db_workers/lancedb_worker.py`.
- **Ingestion safety (FR-0007, FR-0019; keep the fork's behaviour):**
  `cognee/infrastructure/files/utils/local_path_safety.py`,
  `cognee/tasks/ingestion/{refuse_changed_existing_documents,resolve_data_directories,save_data_item_to_storage}.py`,
  `cognee/api/v1/add/add.py`.
- **Pipeline and cognify (FR-0025 sequential mode, FR-0026):** `cognee/api/v1/cognify/cognify.py`,
  `cognee/api/v1/remember/remember.py`, `cognee/modules/cognify/config.py`,
  `cognee/modules/pipelines/operations/run_tasks.py`, `.../run_tasks_data_item.py`,
  `cognee/tasks/storage/add_data_points.py`.
- **Telemetry (FR-0001):** `cognee/shared/utils.py`, `cognee/tests/test_telemetry.py`,
  `cognee/tests/unit/shared/test_telemetry_{dataset_names,tracking}.py`.
- **CLI and MCP:** `cognee/cli/_cognee.py`, `cognee/cli/config.py`, `cognee-mcp/src/server.py`.
- **Frontend (FR-0008 and the UI fork):** `LocalSignInForm.tsx`, and the `api/schema-provenance`,
  `api/schema/inventory`, `api/schema/provenance` and `api/visualize` routes.
- **Tests:** `cognee/tests/conftest.py`, `.../integration/tasks/test_cognify_rollback_recovery.py`,
  `.../journeys/README.md`, `.../vector/test_embedding_config.py`.

`cognee/infrastructure/databases/graph/ladybug/adapter.py` merges cleanly, so the COG-6773
edge-write fix arrives without hand edits. Check after the merge that `add_edges` uses upstream's
`_EDGE_CREATE_QUERY` / `_EDGE_UPDATE_QUERY`, and no longer the fork's `MERGE (from)-[r:EDGE …]`.

### Gotchas from FR-0026 (save time)

- **Tests:**
  - Run the unit suite with `GRAPH_EXTRACTOR=llm`. With no LLM key the extractor resolves to
    GLiNER and some tests change behaviour.
  - Also set `COGNEE_STRICT_INGEST_PATHS=false`. On this laptop the flag resolves to `true` even
    with `COGNEE_ENV_FILE` pointing at an empty file; the source was not found. With it on, 12
    `test_cogneeignore.py` tests fail with "Strict ingest requires configured external file roots",
    on `main` too (checked 2026-12-02).
  - Two `test_save_data_item_to_storage` failures were already failing on `main` before the sync.
    List them as pre-existing.
- **Installing dependencies:** `uv sync --dev --all-extras` fails building `psycopg2` on this
  laptop. Use `uv sync --dev`, or install single packages with `uv pip install --python .venv/bin/python …`.
- **Lock file:** if `git apply` or the merge fights over `uv.lock`, take upstream's file and run
  `uv lock`, rather than hand-merging hashes.
- **Ladybug storage:** v1.6.11 keeps ladybug 0.22.3, the version the stack already runs, so no
  second graph migration is expected. Confirm the pin and the `Dockerfile` extension digest
  against the release.
- **Stack:**
  - `sqlite3` on the host cannot open the stack's relational DB. Use `docker exec cognee-team
    python …`, or a copy of the file.
  - Do not open the UI "Brains" overview while a cognify run is active. On 2026-12-01 it opened
    every dataset's graph in turn, and a Ladybug worker crashed with SIGBUS on close.
- **Monitoring:**
  - `scripts/benchmarks/fr0026_run_monitor.py` needs `--chunks-per-batch 16` at N=16, or its
    slow-store thresholds fire falsely.
  - It exits on an `ERRORED` status even when only one document failed.
- **Where to look for slowness:** `add_data_points timing` lines (`COGNEE_STEP_TIMING=true`) split
  each store call into `graph_nodes`, `graph_edges`, `lance_lock_wait`, `vector_edges` and
  `lance_optimize`. That split found COG-6773.

### After this FR

The requester returns to FR-0026 for a full-corpus rerun on the synced image. Check there whether
the rerun skips the 383 completed documents, or re-processes them.

---

## Execution Log (2026-12-02)

Phase 0 (history link, PR #17) and Phase 1 (rehearsal on a copy; production restored and compared
`IDENTICAL`) are done. Phase 2 (merge `v1.6.11` into `sync/upstream-v1.6.11`) and Phase 3
(verification) are done, merged and deployed; only the benchmark and team announcement remain.

### Resolution decisions

- **Retired, upstream covers it:** LanceDB maintenance and its `LANCEDB_OPTIMIZE_*` settings; the UI
  server-side default login (four routes) and `defaultUserPassword.ts`; `python-magic-bin`; cognify
  contradiction settings. Listed in the register's "Fork changes retired" table.
- **Kept over upstream:** FR-0001 HMAC telemetry (tests expect `hmac:`); no prefilled UI password;
  FR-0007/FR-0019 strict ingest on top of upstream's `ACCEPT_LOCAL_FILE_PATH` gate; the embedding
  pins; the hardened signout route.
- **Rebuilt on upstream's structure:** FR-0025 progress and processing mode (`DataItemRunner`
  `item_scope` hook, `plan_gliner_batch_size`); FR-0026 step timing (re-wrapped around upstream's
  overlapped writes); `CLAUDE.md` (fork notice, import, "Fork additions").
- **New fork changes (list in the PR):** `ACCEPT_LOCAL_FILE_PATH=true` in compose, the
  `cognee_team.py` check table and two tests; `branch` passed through the documents-only path; the
  strict preflight skips `literal_text` items; `remote_caller_scope` through `_deps` (no-op in API
  mode); a deferred import in `save_data_item_to_storage.py` to break an import cycle.

### Verification results

| Check | Result |
| ----- | ------ |
| `uv lock --check`, `ruff check` on touched files | Pass; four pre-existing or upstream findings elsewhere |
| Unit suite, local `.env` hidden | 17,282 passed, 21 failed: 14 missing OpenTelemetry packages, 1 keyless recall routing (passes with an LLM key), 1 `test_code_repo` (also fails on pre-merge `main`), the rest passed once stale tests were fixed |
| `cognee-mcp` | 254 passed |
| `cognee-frontend` (jest) | 9 suites / 52 tests fail, identical to upstream `v1.6.11` (`TextEncoder` in the Node/jsdom setup); 203 suites pass against 200 upstream |
| `gitleaks` over 3,124 changed files | 32 findings, all in files identical to upstream; 0 in fork-authored files. Repeat `gitleaks git --log-opts="origin/main..HEAD"` after the commit |
| `docker build` | `cognee-team:sync-v1.6.11` (`e614d9bfb486`); `cognee 1.6.11-local`, `ladybug 0.22.3`; extension digest matches the release |

### Deploy and merge results (2026-12-02 to 2026-12-03)

| Step | Result |
| ---- | ------ |
| Merge | PRs #19 and #20 merged with merge commits; `v1.6.11` is an ancestor of `main` (`1a60beca1`) |
| Deploy | `cognee-team:sync-v1.6.11`; migrations (7 Alembic revisions, LanceDB payload evolution) ran in about 3 minutes, longer than the compose health wait, so `up` reported unhealthy while the API was starting |
| Dataset compare | `sync_baseline.py --compare`: IDENTICAL to the pre-sync baseline (12 datasets) |
| Search | `CHUNKS` on `cloudreach-IR-contracts`: 3 hits |
| Canary | `sync_canary` from `kiro-ecosystem-graph`, `--documents-only --processing-mode sequential`: completed, 10 items, 490.7 s. Confirms the `ACCEPT_LOCAL_FILE_PATH` pin |
| Benchmark | `fr0026-clean-sample` N=16 (2026-12-03): about 880 s (log timestamps; limit 1,268 s, earlier run 1,057 s); graph 3,818 nodes / 8,558 edges (was 3,894 / 8,795, extraction variance); peak memory 4.55 GiB; LanceDB versions peaked at 186 and fell to 142 (50-document run only; an interrupted 5,756-document indexing pass reached 5,522/5,389 versions, FR-0026 run J); `graph_edges` about 1.0 s per call early and 0.95 s late, no upward trend. Pass, scoped to the completed small run |
| Fork size | 191 files against `v1.6.11` (+28,317 / -431) |

### Still to do

1. Announce to the team that squash and rebase merging are off and that the next sync merges the next
   release tag.
2. Optional: delete the leftover `fr0026-sample` record (its graph file is invalid; pre-existing) and
   decide whether `sync_canary` stays as a smoke-test fixture.
3. Optional: decide whether `main` requires PRs (FR-0018 Open Question 4).

## References

- [FR-0018](FR-0018-unify-fork-git-history-and-two-remote-sync-workflow.md): the history link
  (Part A, executed here as Phase 0), merge-only rules, and the dry-run conflict list (Appendix A).
- [FR-0026](FR-0026-cognify-storage-throughput-and-llm-offload-experiments.md): the evidence that
  the fork's slowness and run failures came from missing upstream fixes; the "Upstream backports";
  benchmark run I.
- [FR-0028](FR-0028-cognify-extraction-offload-to-network-llm-host.md): to be re-scoped after this
  sync (upstream SDK-980).
- [`docs/guides/cognee-fork-upstream-sync.md`](../../docs/guides/cognee-fork-upstream-sync.md):
  "Routine Sync", "Resolving Conflicts", "Checks After Merging".
- [`docs/divergence-register.md`](../../docs/divergence-register.md): the fork changes, conflict
  hotspots and upstream backports.
- Upstream releases: <https://github.com/topoteretes/cognee/releases>.
- Key SHAs:
  - fork base `b32d8afc5`;
  - import `12a91fb3c`;
  - FR-0026 branch tip `232143907`;
  - upstream fixes `f6052deff`, `2e80c6f24`, `2b0eac807`, `2ab510cf3`, `7a0f66ebb`;
  - upstream performance fix COG-6773: `e4cd14967`, `b43c8824b` (first in v1.6.6);
  - `upstream/main` at the last local fetch `f63e43e4b` (2026-12-02).
