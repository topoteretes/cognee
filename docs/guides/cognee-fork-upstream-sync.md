# Syncing This Fork with Upstream Cognee

This guide covers how to bring upstream `topoteretes/cognee` changes into this fork without
losing fork changes. The list of fork changes and conflict hotspots is in
[../divergence-register.md](../divergence-register.md).

## Remotes

| Remote | URL | Use |
| ------ | --- | --- |
| `upstream` | `https://github.com/topoteretes/cognee.git` | Fetch only. Push is disabled (`pushurl = DISABLED`). |
| `origin` | `git@github-work:US-CHI-EVDN-MSP/sandbox-cognee.git` | Team fork. `main` tracks `origin/main`. |
| `origin-fork` | `git@github-personal:gh-jcastano/cognee.git` | Personal fork. |

Check your clone against this table with `git remote -v`. The repository name on `origin` is
`sandbox-cognee`, not `cognee`; an `origin` that points at `US-CHI-EVDN-MSP/cognee.git` is wrong
for this fork.

Track `upstream/main` (released code). Upstream's `dev` branch is ahead of `main` and less stable.

## One-Time Setup: Link the Fork to Upstream History

> **Status: not done.** FR-0018 (unify fork git history and two-remote sync workflow) is still a
> draft. It will supersede this one-time link workflow, so do not treat the procedure below as
> completed or as the final design. Until FR-0018 lands, `main` and `upstream/main` share no
> history, and the merge-base check below will fail.

`main` is a single squashed commit, `12a91fb3c` "Import cognee (single linear commit)". It shares
no history with upstream, so a plain `git pull upstream main` stops with
`refusing to merge unrelated histories`. Do not force it with `--allow-unrelated-histories` on a
normal merge: with no common base, Git reports almost every file the two sides changed as a
conflict.

The import's content is upstream commit `b32d8afc5` (2026-10-01, "fix(ci): Publish cognee-mcp with a
token") plus the fork changes listed in the divergence register. Record `b32d8afc5` as an
ancestor once, with a merge that keeps the fork's files unchanged:

```bash
git fetch upstream
git switch -c sync/link-upstream-base main

# Expect only the fork's own changes (about 120 files, all listed in the register).
git diff --stat b32d8afc5 main | tail -1

git merge --allow-unrelated-histories -s ours b32d8afc5 \
  -m "chore: record upstream b32d8afc5 as the fork base"

# The tree must not change, and upstream must now share a base with the fork.
git diff --stat main HEAD          # expect no output
git merge-base HEAD upstream/main  # expect b32d8afc5...
```

Push the branch to `origin` and merge it into `main` through a pull request. This adds a commit;
it does not rewrite history, so no force-push is needed. Every later sync uses the normal
workflow below.

## Routine Sync

Enable conflict-resolution reuse once, so a conflict resolved in one sync is replayed in the next:

```bash
git config rerere.enabled true
```

Then, for each sync:

```bash
git fetch upstream
git switch main && git pull origin main
git switch -c sync/upstream-$(date +%Y-%m-%d)
git merge upstream/main
```

Resolve conflicts, then run the checks below and open a pull request to `main` on `origin`. Merge
it with a merge commit, not a squash: squashing drops the upstream parent and brings back the
unrelated-history problem.

Do not rebase fork branches onto `upstream/main` and do not force-push shared branches.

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
docker build -t cognee-team:dev .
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

After a sync lands on `main`, merge `main` into open fork branches (`git merge main`). Branches cut
before the one-time setup still sit on the old history; merge `main` into them after the setup
lands, before their next pull request.

## Keeping the Conflict Surface Small

- Put new fork behavior in new files (new modules, new tests, new docs under `docs/guides/`)
  rather than editing upstream files.
- Do not edit upstream documentation (`README.md`, `AGENTS.md`, `CLAUDE.md`, `CONTRIBUTING.md`,
  `cognee-mcp/README.md`, `docs/minimal-docker-compose.md`, `docs/docker-colima-setup.md`,
  `docs/how-to-guides/`). Document fork behavior in fork-only guides and link to them. The one
  exception is the short fork pointer at the top of `CLAUDE.md` (FR-0022); keep it small and
  registered in the divergence register as a conflict hotspot.
- When an edit to an upstream file is unavoidable, keep it small, record it in the register, and
  reference the FR.
- Offer `upstream-candidate` changes upstream. Each one accepted upstream removes a hotspot.
