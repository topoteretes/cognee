---
name: FR-0017-fork-specific-claude-code-guidance
primary: docs/fork-agent-guide.md
tests: cognee/tests/unit/docs/test_fork_agent_guide.py
skills: documentation-writer
status: draft
priority:
sprint:
assignee:
completed_on:
completion_evidence:
workstream_action_item_ref:
---

# Feature Request: Add fork-specific agent guidance without diverging the upstream CLAUDE.md

**ID:** FR-0017
**Status:** Draft
**Priority:**
**Raised by:** John Castano
**Date:** 2026-10-16
**Target milestone:**
**Sprint:**
**Assignee:**

---

## Problem

`CLAUDE.md` (945 lines) and `AGENTS.md` (179 lines) are copied from upstream
`topoteretes/cognee`. They describe upstream's workflow, not this fork's. Every Claude Code
session in this repo loads `CLAUDE.md` and acts on wrong instructions:

- **Branching is wrong.** `CLAUDE.md` § "Branching Strategy" says always branch from `dev`.
  This repo has no `dev` branch. Work branches off `main` per feature request
  (`feat/fr-0001-keyed-telemetry`, `fix/fr-0002-pytest-collection`,
  `fr-0003-cogneeIgnore-directory-ingestion-filter`).
- **The Linear rule doesn't apply.** "Core-team PRs must reference a Linear issue (`COG-123`)"
  is an upstream core-team rule. Fork work is tracked by `FR-NNNN` IDs.
- **Remotes are undocumented.** The repo has three: `origin` (work org,
  `US-CHI-EVDN-MSP/cognee`), `origin-fork` (personal, `gh-jcastano/cognee`), and `upstream`
  (`topoteretes/cognee`, push disabled). An agent has no way to know which one to push to.
- **The work-order flow is undocumented.** `work-orders/feature-request/FR-0000-template.md`
  tells the agent to run `uv run python -m src.spawngarden next-id FR`. There is no `src/`
  directory in this repo, so the command fails.
- **Commit style conflicts.** `CLAUDE.md` says `(type): summary`, 50 characters or fewer.
  `AGENTS.md` says 72 characters or fewer, `feat(scope): …`, plus DCO sign-off. Fork history
  actually uses `type(scope): Summary (FR-NNNN)` (e.g.
  `feat(telemetry): HMAC-SHA256 keyed pseudonymization (FR-0001)`), with `Signed-off-by`
  present on some commits and missing on others.
- **Fork controls go unmentioned.** Nothing points an agent at `docs/divergence-register.md`
  (the proprietary vs upstream-candidate ledger), `docs/adr/`, or `.cbmignore` (scopes
  codebase-memory-mcp indexing).
- **Commands are split across files.** `AGENTS.md` has `uv sync --dev --all-extras --reinstall`,
  `uv run python -m cognee.api.client`, and the `cognee-mcp/` and `cognee-frontend/` commands.
  `CLAUDE.md` has none of them, and Claude Code does not read `AGENTS.md` on its own.

The cost: agents branch from a missing `dev` branch, write commit subjects that don't match
fork history, burn tool calls on a broken `next-id` command, and can push to the wrong remote.

Editing `CLAUDE.md` in place to fix this is not an option. It would conflict on every upstream
sync.

---

## Proposed Solution

Create one committed, fork-only guide at `docs/fork-agent-guide.md` and pull it into Claude
Code's context with a single import line at the top of `CLAUDE.md`, directly under the
standard header:

```
@docs/fork-agent-guide.md
```

That keeps the diff against upstream `CLAUDE.md` to one line. The import also tells the agent
that the fork guide overrides the conflicting upstream sections (branching, Linear, commit
style).

The guide is short (target: 80 lines or fewer, since it adds to every session's context) and
covers only what is fork-specific:

1. **Precedence.** The guide wins over `CLAUDE.md` and `AGENTS.md` where they conflict. Name the
   overridden sections explicitly.
2. **Remotes and branching.** Base branch is `main`. Branch name `<type>/fr-NNNN-<slug>`. Which
   remote to push to and which to open PRs against. Never push to `upstream`.
3. **Work orders.** FR files live in `work-orders/feature-request/`, use `FR-0000-template.md`,
   follow the ID-filename and `name:` = filename-stem rules, and take the next number by
   scanning all files recursively (archives included). Point to wherever `spawngarden`
   actually lives, or say it isn't available in this repo.
4. **Commit style.** One rule that matches fork history:
   `type(scope): Imperative summary (FR-NNNN)`, plus the decided DCO sign-off policy.
5. **Fork controls.** Register every new fork-only file in `docs/divergence-register.md` as
   `proprietary` or `upstream-candidate`. Major design decisions go in `docs/adr/` using
   `0001-adr-template.md`. `.cbmignore` scopes codebase-memory-mcp.
6. **Commands missing from `CLAUDE.md`.** Link to the `AGENTS.md` sections for `uv sync`, the
   API server, `cognee-mcp/` and `cognee-frontend/`. Don't copy them.

Also fix the broken `spawngarden` reference in `FR-0000-template.md` so new FRs stop telling
agents to run a command that doesn't exist.

---

## User Stories

- As an **AI coding agent working in this fork**, I want **fork-correct branching, remote, and
  commit rules in my loaded context** so that **I don't branch from a missing `dev` branch or
  push to the wrong remote**.
- As the **fork maintainer**, I want **fork guidance kept in a separate file with a one-line
  hook in `CLAUDE.md`** so that **upstream syncs don't conflict on a 945-line file**.
- As an **agent creating a work order**, I want **a next-ID procedure that works in this repo**
  so that **I don't waste tool calls on a missing module or reuse an ID**.

---

## Acceptance Criteria

- [ ] `docs/fork-agent-guide.md` exists and is 80 lines or fewer (`wc -l`).
- [ ] `CLAUDE.md` contains the line `@docs/fork-agent-guide.md`, placed directly after the
      standard 3-line header.
- [ ] `git diff <upstream-ref> -- CLAUDE.md` shows only that import line (plus at most one
      blank line) as added.
- [ ] The guide names the `CLAUDE.md` sections it overrides: "Branching Strategy" (the `dev`
      base and the Linear rule) and "Commit & PR Title Style".
- [ ] The guide lists all three remotes and their URLs exactly as `git remote -v` prints them,
      states the push target, and says never to push to `upstream`.
- [ ] The guide's commit-subject example matches the form of fork commits already in history
      (e.g. `feat(telemetry): HMAC-SHA256 keyed pseudonymization (FR-0001)`).
- [ ] The guide states the DCO sign-off policy explicitly: required or not required.
- [ ] `FR-0000-template.md` no longer tells agents to run `uv run python -m src.spawngarden
      next-id FR` without a working path. Either the reference points to the real location,
      or it is replaced with the manual recursive-scan rule.
- [ ] `docs/divergence-register.md` has an `FR-0017` row, and the new files appear in an
      inventory with their tags.
- [ ] A fresh Claude Code session started in the repo root shows the guide's content as loaded.
      Check with `/memory`, or ask the agent which branch it would base new work on and expect
      `main`.
- [ ] `uv run pytest cognee/tests/unit/docs/test_fork_agent_guide.py` passes.

---

## Scope

### In scope

- New `docs/fork-agent-guide.md`.
- A one-line `@` import added to `CLAUDE.md`.
- Fixing the `spawngarden` next-ID instruction in `FR-0000-template.md`.
- Adding the FR-0017 row and file inventory to `docs/divergence-register.md`.
- A small unit test guarding the import line and the guide's existence and size.

### Out of scope

- Trimming or restructuring upstream `CLAUDE.md` content. That includes sections that repeat
  `.agents/skills/cognee-*`, such as the GLiNER install details, improve internals,
  `only_context`, provider setup and permissions. Only worth doing if the fork stops syncing
  upstream. Separate FR.
- Editing `AGENTS.md` beyond what's needed to settle the commit-style conflict (preferably
  not at all; the guide's precedence rule handles it).
- `mise.toml` pinning `python = "latest"` while `pyproject.toml` requires Python below 3.15.
  Separate FR.
- The stray top-level `tests/test_exif_perceptualhash.py`, which bare `pytest` never collects
  because `testpaths = ["cognee/tests"]`. Separate FR.
- `CLAUDE.local.md`, which is personal and not shared with the team.
- Importing Gemini CLI or Codex configs.

---

## Affected Components

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `docs/fork-agent-guide.md` | New | Fork-only agent guidance, 80 lines or fewer |
| `CLAUDE.md` | Modify | Add `@docs/fork-agent-guide.md` after the header; nothing else |
| `work-orders/feature-request/FR-0000-template.md` | Modify | Fix the `src.spawngarden next-id FR` reference in the plan-mode block |
| `docs/divergence-register.md` | Modify | Add FR-0017 work-order row and file inventory |
| `cognee/tests/unit/docs/test_fork_agent_guide.py` | New | Asserts import line present, target exists, guide ≤ 80 lines |
| `cognee/tests/unit/docs/__init__.py` | New (if needed) | Only if the directory doesn't exist; FR-0002 added `__init__.py` files for clean collection |
| `AGENTS.md` | Reference only | Source for linked commands; not modified |

---

## Architecture Notes

- **Mechanism.** Claude Code expands `@path` imports in `CLAUDE.md`, with paths relative to the
  importing file. The guide loads every session with no tooling change. Imports nest at most
  5 levels deep; this adds one.
- **Precedence.** Imported text has no built-in priority over the rest of `CLAUDE.md`. The guide
  must say plainly that it overrides the named upstream sections, and name them, so the agent
  resolves conflicts the same way every time.
- **Upstream sync.** On a sync that changes `CLAUDE.md`, take upstream's version and re-apply
  the one import line. Note this procedure in the guide or the divergence register.
- **Context cost.** The guide is added on top of the existing 945 lines. Keep it at 80 lines or
  fewer, and link to `AGENTS.md` sections instead of copying them.
- **No new dependencies, config keys, environment variables, or public API changes.**
- **ADR.** Not required. This is a documentation convention, not an architectural decision.
  Revisit if the fork later decides to stop syncing upstream `CLAUDE.md`.

---

## Security Considerations

- **Secrets.** Remote URLs use SSH host aliases (`github-work`, `github-personal`), not tokens.
  The guide must not include credentials, tokens, or `.env` values.
- **Push-target safety.** Pushing fork-proprietary work (see `docs/divergence-register.md`)
  to the wrong place is a disclosure risk. The guide must name the push target clearly and
  restate that `upstream` is push-disabled and must stay that way.
- **Prompt-injection surface.** The guide becomes agent instructions on every session. Keep it
  in a reviewed path (`docs/`), changed only through PRs. It must not import external URLs or
  generated content.
- No user input, auth, network, file-system access, or dependency changes.

---

## Testing Requirements

### Unit tests

- `test_claude_md_imports_fork_guide`: `CLAUDE.md` contains the line
  `@docs/fork-agent-guide.md`, and it appears within the first 10 lines.
- `test_fork_guide_exists_and_is_bounded`: `docs/fork-agent-guide.md` exists and is 80 lines
  or fewer.
- `test_fork_guide_names_overridden_sections`: the guide text contains "Branching Strategy" and
  "Commit & PR Title Style".
- `test_fr_template_has_no_dead_next_id_command`: `FR-0000-template.md` does not contain
  `src.spawngarden`, unless the referenced module path exists. Keep it to plain file reads; no
  network, no git calls.

Mark the module as fork-only in `docs/divergence-register.md`, the way FR-0004 registers
`cognee/tests/unit/deploy/test_team_deployment.py`.

### Integration tests

- None. No runtime behavior changes.

### Manual verification steps

1. Run `wc -l docs/fork-agent-guide.md` and confirm 80 or fewer.
2. Run `git diff <upstream-ref> -- CLAUDE.md` and confirm the only addition is the import line.
3. Start a fresh Claude Code session in the repo root. Run `/memory` and confirm the guide is
   listed as loaded.
4. In that session, ask: "What branch should a new feature branch be based on, and which remote
   do I push to?" Expect `main` and the push target named in the guide. It must not say `dev`.
5. Ask the agent to draft a commit subject for a fix under FR-0099. Expect
   `fix(<scope>): <Imperative summary> (FR-0099)`.
6. Run `uv run pytest cognee/tests/unit/docs/test_fork_agent_guide.py -v` and confirm it passes.

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| Which remote is the PR target for fork work: `origin` (work org) or `origin-fork` (personal)? | [unresolved]. Merge commits reference `mw-gh-jcastano/*` branches, which appear to be PRs into one of these. Confirm with the maintainer before writing the guide. |
| Is DCO `Signed-off-by` required on fork commits? | [unresolved]. History is inconsistent. Recommend: required only on `upstream-candidate` work, since upstream enforces DCO. |
| Where does `spawngarden` live? | [unresolved]. Not in this repo (no `src/`). If it's in another repo, link to it. Otherwise replace with the manual recursive-scan rule. |
| Canonical branch-name prefix? | Best guess `<type>/fr-NNNN-<slug>`, matching `feat/fr-0001-…` and `fix/fr-0002-…`. `fr-0003-cogneeIgnore-…` has no type prefix and mixed case; treat it as the outlier. |
| Should the upstream ref for the diff check be a tag or `upstream/main`? | `upstream/main` isn't fetched locally (`git diff upstream/main` fails). Run `git fetch upstream` first, or compare against the import commit `12a91fb3c`. |
| Is `docs/fork-agent-guide.md` the right path, or does the team want `.claude/`? | Best guess `docs/`, alongside `divergence-register.md` and `adr/`. `.claude/` holds harness config and the skills symlink. |

---

## Partial delivery note (FR-0022, 2026-11-13)

Metadata only; nothing here is implemented by FR-0022. `.github/copilot-instructions.md` exists
from merged work, but `docs/fork-agent-guide.md` and
`cognee/tests/unit/docs/test_fork_agent_guide.py` do not, so this FR stays `draft`.
FR-0022 added one plain-text fork pointer line to `CLAUDE.md` (to `FORK-SETUP.md`) directly under
the header. When this FR lands its `@docs/fork-agent-guide.md` import, the acceptance criterion
that `git diff -- CLAUDE.md` shows only that one line must be amended to allow both lines.

## References

- `CLAUDE.md` § "Branching Strategy" and § "Commit & PR Title Style": the upstream rules being
  overridden
- `AGENTS.md` § "Build, Test, and Development Commands" and § "Commit & Pull Request Guidelines"
- `docs/divergence-register.md`: fork-only change ledger
- `.cbmignore`: codebase-memory-mcp scoping. Its header cites "ADR-0002", but
  `docs/adr/0002-adr-use-docs-extra-for-document-ingestion.md` covers a different subject.
  Confirm which ADR is meant before the guide cites it.
- `work-orders/feature-request/FR-0000-template.md`: work-order template and ID rules
- `work-orders/feature-request/FR-0002-make-bare-pytest-collect-cleanly.md`: precedent for clean test collection
- Claude Code memory docs, CLAUDE.md `@` imports: https://docs.claude.com/en/docs/claude-code/memory
