# Syncing This Fork with Upstream Cognee

This guide covers how to bring upstream `topoteretes/cognee` changes into this fork without
losing fork changes. The list of fork changes and conflict hotspots is in
[../divergence-register.md](../divergence-register.md).

## Remotes

| Remote | URL | Use |
| ------ | --- | --- |
| `upstream` | `https://github.com/topoteretes/cognee.git` | Public. Fetch only; push is disabled (`pushurl = DISABLED`). Source of release tags. |
| `origin` | `git@github-work:US-CHI-EVDN-MSP/sandbox-cognee.git` | Private team repo (not a GitHub fork). `main` tracks `origin/main`. Upstream is merged in here. |
| `origin-fork` | `git@github-personal:gh-jcastano/cognee.git` | Public GitHub fork, plain upstream with no fork commits. Used only for clean upstream-contribution branches. Never push `origin` content to it. |

`origin-fork` is not an intake path: its commits are upstream's own, so fetching from it brings
the same commits as fetching from `upstream`, and release tags come from `upstream`.

Check your clone against this table with `git remote -v`. The repository name on `origin` is
`sandbox-cognee`, not `cognee`; an `origin` that points at `US-CHI-EVDN-MSP/cognee.git` is wrong
for this fork.

Sync to released code: merge the newest `v1.6.*` release tag. Use `upstream/main` only for a
specific fix that is not released yet. Upstream's `dev` branch is ahead of `main` and less stable.

## One-Time Setup: Link the Fork to Upstream History (done)

> **Status: done on 2026-12-02** (FR-0018 Part A, executed as Phase 0 of FR-0029). `origin/main`
> now shares history with upstream: `git merge-base origin/main upstream/main` prints `b32d8afc5…`.
> Do not repeat the procedure; it is recorded here so the history makes sense.

| Item | Value |
| ---- | ----- |
| Squashed import (root commit, no parent) | `12a91fb3c` "Import cognee (single linear commit)" |
| Upstream base recorded as ancestor | `b32d8afc5` (2026-10-01, "fix(ci): Publish cognee-mcp with a token") |
| Link commit (`-s ours`, no file changes) | `6330fef85` |
| PR merge commit on `origin/main` | `179f5bde6` (PR #17, merged with a merge commit) |
| `origin/main` tip before the link | `94f44b5b5` (still an ancestor: no history was rewritten) |

The import's content is upstream `b32d8afc5` plus the fork changes in the divergence register.
Before the link, a plain `git merge <upstream ref>` stopped with
`refusing to merge unrelated histories`. The link was one commit made with
`git merge --allow-unrelated-histories -s ours b32d8afc5` on `sync/link-upstream-base`. Because
`-s ours` keeps the fork's files, the commit and its PR change no files (`git diff --stat` is empty
for both), and the PR can have no conflicts. The real conflicts appear at the first sync, when an
upstream tag is merged: a merge of `v1.6.11` reports 38 conflicted files (2026-12-02).

Repository settings on `origin`, set at the same time: only "Create a merge commit" is allowed
(squash and rebase merges are off), and force-pushes and deletion of `main` are blocked.

## Routine Sync

Set the recommended local config once per clone. rerere replays a conflict resolved earlier, but its
cache is per clone, so run every sync on the same laptop:

```bash
git config fetch.prune true
git config rerere.enabled true       # reuse recorded resolutions in this clone
git config rerere.autoupdate false   # do not stage replayed resolutions unreviewed
git config pull.ff only              # never create a surprise merge or rebase on pull
```

Do not define aliases that push `origin` content to `origin-fork` (the removed `pushboth` and
`mirror`): `origin` holds work that must not go to the public fork.

Then, for each sync (the newest release tag by default):

```bash
git fetch upstream --tags --prune
git tag -l 'v1.6.*' --sort=-v:refname | head -3    # pick <tag>
git merge-tree --write-tree --name-only origin/main <tag>   # conflict count before you start
git switch -c sync/upstream-<tag> origin/main
git merge <tag>
```

Resolve conflicts, then run the checks below and open a pull request to `main` on `origin`. Merge
it with **Create a merge commit**. The repository allows no other method (squash and rebase are
off): a squashed sync PR throws away the parent that records the tag as already merged, so the next
sync would meet the same conflicts again.

Rules:

- Never squash-merge or rebase-merge.
- Never rebase a branch that exists on a remote, and never rebase the fork line onto upstream.
- Never force-push `main` (GitHub blocks it).
- Sync released code (a release tag), not `dev`.
- Sync at least monthly, or at each upstream release, whichever comes first.

### Resolving Conflicts

Conflicts appear only in files both sides changed. Those files are listed under "Edited upstream
files" in the divergence register, with the FR that explains each fork change.

- Take upstream's version first, then reapply the fork change as described in its FR work order
  under `work-orders/feature-request/`.
- If upstream now does what the fork change did, drop the fork change and mark the FR as retired in
  the register.
- Files only the fork added (deployment scripts, fork guides, work orders) never conflict.
- `cognee/tests/tasks/summarization/summarize_code_test.py` was deleted in the fork. If upstream
  changed it, Git reports a modify/delete conflict. Keep it deleted unless upstream fixed it.

### Checks After Merging

```bash
uv sync --dev --all-extras
uv run ruff check .
uv run pytest cognee/tests/unit/ -q
uv run pytest cognee/tests/unit/deploy -q
(cd cognee-mcp && uv run pytest -q)
(cd cognee-frontend && npm ci && npm test)
```

Then rebuild the API image and run the team stack end to end. The default check is headless: it
needs no Web UI. See the [canonical guide](cognee-team-local-deployment.md) for the full setup,
including the first-run API key bootstrap.

```bash
docker build --build-arg COGNEE_EXTRAS=docs -t cognee-team:dev .
uv run --with keyring distributed/deploy/team/cognee_team.py up --image cognee-team:dev --source <dir>
uv run --with keyring distributed/deploy/team/cognee_team.py check
uv run --with keyring scripts/cognee_ingest.py /sources/1/<subdir> --dataset sync_canary --background
```

If the merge touched `cognee-frontend`, rebuild the UI image first
(`docker build -t cognee/cognee-ui:fork cognee-frontend`); `up` starts the UI by default and only
builds the image when no `fork` image exists. The UI is not required to validate a sync
(`--no-ui` skips it).

Delete the `sync_canary` dataset afterwards. Update the register if the merge changed the fork
delta.

### Updating Feature Branches

After a sync lands on `main`, merge `main` into open fork branches (`git merge origin/main`). Branches
cut before the link (PR #17, 2026-12-02) still sit on the old history; merge `origin/main` into them
before their next pull request. That merge changes no files, but it adds the upstream history to
the branch.

### Sync log and cadence

| Tag | Merged | Merge commit | PR | Conflicts | Notes |
| --- | ------ | ------------ | -- | --------- | ----- |
| `v1.6.11` | 2026-12-02 | `5df98ac08` (parents `bea2fee00` and `8a8da0ea2`; the sync commit `8a8da0ea2` has the tag `c78a56ff4` as its second parent) | #19 (docs follow-up #20 to #22) | 38 | First sync, from base `b32d8afc5`. FR-0029. Rolled out to the team stack the same day |

Add one row per sync. Cadence: merge each upstream release tag, or at least monthly, whichever comes
first. Merge tags, not `upstream/main`, which carries unreleased commits (15 at the first sync).

### Lessons from the first sync (`v1.6.11`, 2026-12-02)

38 files conflicted. What recurs, and how it was settled:

- **Restructured upstream files.** When upstream refactors a file the fork also edited
  (`cognify.py`, `run_tasks.py`, `add_data_points.py`, `CLAUDE.md`), a hunk-by-hunk merge is
  wrong. Start from upstream's file, then reapply the fork's delta (`git diff <base> HEAD -- file`)
  at new anchors. `merge-tree` reports these as one huge hunk.
- **Fork code that upstream now covers.** Upstream's own version wins and the fork change is listed
  under "Fork changes retired" in the register (LanceDB compaction, the UI default login).
- **Tests are half the work.** About a third of the conflicts and nearly all of the post-merge
  failures were fork tests asserting old signatures or the fork's own rules (`hmac:` against
  upstream's `fp:`). Update the expectation to the fork's intended behavior, not upstream's.
- **Import cycles.** A new upstream import of a fork-touched module can close a cycle
  (`save_data_item_to_storage` and `strict_ingest_preflight`). Use a deferred import in the
  fork-owned side.
- **Run tests with the repo's local `.env` hidden.** A developer `.env` is re-loaded mid-run and
  injects strict-ingest roots and disabled auth, which fails dozens of tests depending on order.
  Baseline any remaining failure against an export of the upstream tag
  (`git archive v1.6.11 <dir> | tar -x -C <scratch>`) before blaming the merge.
- **Order of work that held up:** config and lock files, docs, then leaf modules, then pipeline and
  ingestion, then tests; `uv lock --check`, `ruff`, the unit suite, MCP and frontend suites,
  `gitleaks` over the changed files, `docker build`.

## Keeping the Conflict Surface Small

- Put new fork behavior in new files (new modules, new tests, new docs under `docs/guides/`)
  rather than editing upstream files.
- Do not edit upstream documentation (`README.md`, `AGENTS.md`, `CLAUDE.md`, `CONTRIBUTING.md`,
  `cognee-mcp/README.md`, `docs/minimal-docker-compose.md`, `docs/docker-colima-setup.md`,
  `docs/how-to-guides/`). Document fork behavior in fork-only guides and link to them. The one
  exception is `CLAUDE.md`, which upstream reduced to `@AGENTS.md`: the fork keeps a notice and a
  "Fork additions" section there (FR-0022, FR-0025), and registers it as a conflict hotspot.
- When an edit to an upstream file is unavoidable, keep it small, record it in the register, and
  reference the FR.
- Offer `upstream-candidate` changes upstream. Each one accepted upstream removes a hotspot.
