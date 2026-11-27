---
name: FR-0024-gitleaks-preflight-false-positive-controls
primary: scripts/cognee_ingest.py
tests: cognee/tests/unit/deploy/test_cognee_ingest.py
skills: cognee-server
status: draft
priority: High
sprint: Q4-November-2026
assignee: John Castano
completed_on:
completion_evidence:
workstream_action_item_ref:
---

# Feature Request: Add actionable false-positive controls to the gitleaks ingest preflight

**ID:** FR-0024
**Status:** Draft
**Priority:** High
**Raised by:** John Castano
**Date:** 2026-11-23
**Target milestone:** Q4-2026
**Sprint:** Q4-November-2026
**Assignee:** John Castano

---

> ## ABSOLUTE PREREQUISITE — do not implement from this document
>
> This FR is a problem statement and a set of candidate approaches, not an approved design.
> Before any implementation work starts, the human MUST run the `/grill-me` skill against this
> FR and record the outcome in the "Grill-me outcome" section below. The additional requirements
> produced by that session are binding and replace or refine the proposed options in this
> document.
>
> An implementation agent that finds the "Grill-me outcome" section empty MUST stop and tell
> the human. It must not choose an option, edit the implementation, or open a work branch.

---

## Problem

The team-ingest helper rejects a repository when its host-side gitleaks preflight reports any
finding, but it discards gitleaks stdout and stderr and only returns the generic message
`gitleaks detected potential secrets. Resolve findings before ingesting.` This makes it difficult
to determine whether a finding is a real credential or a false positive.

Gitleaks is deterministic, not semantically intelligent. It may flag synthetic secrets used in
redaction tests, mocks, examples, fixtures, documentation, and token-shape tests. Disabling
broad rules or test scanning is unsafe: a repository can contain real secrets outside tests, and
one allowlist can accidentally suppress unrelated credentials.

The current preflight therefore has two linked problems:

- Operators do not receive the rule ID, secret fingerprint, file, line, and finding context needed
  to review or remediate a finding.
- The helper has no reviewed-finding workflow, repository allowlist, baseline, or narrow
  suppression mechanism for established false positives.

Ten thousands of findings can be noise, but suppressing them requires explicit, auditable review;
copying broad regexes or disabling `generic-api-key` could hide real credentials.

---

## Proposed Solution

Add an explicit gitleaks review and suppression contract to the team ingest helper.

The implementation should remain deterministic and should not claim AI-based judgment. Gitleaks
must continue to detect secrets, while the team helper provides actionable reports and narrowly
scoped, reviewed suppression methods.

Candidate approaches include:

- **Option A — Baseline first.** Scan into a JSON report, let the operator review and approve
  fingerprints, and generate/pass a gitleaks baseline that ignores only reviewed findings.
- **Option B — Repository config allowlists.** Support a reviewed team or repository
  `.gitleaks.toml` containing narrow path, regex, stopword, or rule-specific allowlists.
- **Option C — Inline and ignore-file controls.** Use gitleaks inline `gitleaks:allow` comments
  or a `.gitleaksignore` fingerprint file for exact reviewed findings.
- **Option D — Diagnostic-only improvement.** Keep the scan fail-fast behavior but always print
  or write a structured finding report for human review.
- **Option E — Hybrid recommended baseline.** Combine a baseline for established findings,
  repository allowlists for documented test/fixture areas, exact inline/fingerprint exceptions
  for individual findings, and diagnostic reports on every rejection.

The recommended starting point is Option E, but the grill-me session must decide the exact
interface, precedence, security policy, and whether automated false-positive classification is
allowed.

---

## User Stories

- As a **team-stack operator**, I want **a readable gitleaks report on preflight failure** so that
  I can distinguish synthetic test secrets from credentials that require remediation.
- As a **security reviewer**, I want **only explicitly reviewed fingerprints or narrow test
  allowlists suppressed** so that broad false-positive filtering does not hide real secrets.
- As a **repository maintainer**, I want **false-positive rules stored in the repository or team
  configuration** so that repeat ingests do not repeatedly fail on the same reviewed findings.
- As a **developer**, I want **an opt-in baseline or allowlist workflow** so that legacy findings
  can be handled separately from newly introduced secrets.

---

## Acceptance Criteria

- [ ] The "Grill-me outcome" section below is completed before implementation starts.
- [ ] A failed preflight produces an actionable finding report containing at least rule ID,
  description, file, line, fingerprint, and an appropriately redacted secret/match for review.
- [ ] The report does not leak an unredacted secret by default.
- [ ] The implementation provides at least one reviewed suppression mechanism; it must not rely
  only on path broadening or rule-wide disablement.
- [ ] A synthetic test secret may be suppressed only by an explicit, reviewed rule; an allowlist
  cannot match unrelated real secrets merely because it shares a rule or directory.
- [ ] Exact repository/test allowlists and baseline findings are auditable, versioned or documented,
  and can be regenerated or removed.
- [ ] New findings not present in the reviewed baseline or allowlists fail the preflight.
- [ ] The helper clearly distinguishes "scan failed," "findings detected," "findings baselined,"
  "allowlisted," and "gitleaks unavailable."
- [ ] Unit tests cover JSON report generation, secret redaction, baseline/allowlist behavior,
  newly introduced findings, and gitleaks-not-installed behavior.
- [ ] The team deployment guide documents the review workflow, report location, baseline or config
  precedence, and commands for diagnosis and remediation.
- [ ] `uv run pytest cognee/tests/unit/deploy/test_cognee_ingest.py -v` passes and changed Python
  files pass `ruff check` and `ruff format`.

---

## Scope

### In scope

- Gitleaks preflight reporting and finding presentation.
- Repository/team allowlist, ignore, or baseline configuration selected by the grill-me session.
- Secret redaction and safe report storage.
- Unit and manual verification for reviewed findings and newly introduced findings.
- Documentation in `docs/guides/cognee-team-local-deployment.md`.

### Out of scope

- AI or LLM classification of whether a gitleaks finding is real or false.
- Automatically rewriting source code or rotating credentials.
- Disabling gitleaks, changing broad secret rules, or skipping the preflight without an explicit
  review artifact.
- PDF/DOCX gitleaks coverage and `data_per_batch` behavior; those remain separate work items.
- Historical Git-history scanning unless the grill-me session explicitly chooses it.

---

## Affected Components

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `scripts/cognee_ingest.py` | Modify | Capture gitleaks output, write or print structured diagnostics, pass reviewed suppression options. |
| `cognee/tests/unit/deploy/test_cognee_ingest.py` | Modify | Test reports, redaction, suppression precedence, and failure modes. |
| `distributed/deploy/team/global.cogneeignore` | Review | It governs Cognee ingest ignores, not gitleaks allowlists; do not confuse the two mechanisms. |
| `docs/guides/cognee-team-local-deployment.md` | Modify | Document diagnosis, review, baseline/allowlist policy, and rerun commands. |
| Repository `.gitleaks.toml`, baseline, or `.gitleaksignore` | New, if selected | Exact location and precedence must be decided in the grill-me session. |

---

## Architecture Notes

- Gitleaks 8.30.1 already provides directory/file scanning, JSON/CSV/SARIF reports, baseline
  fingerprints, repository `.gitleaks.toml`, and `.gitleaksignore` support.
- The team helper currently invokes `gitleaks detect --source <host-path> --no-git` and captures
  stdout/stderr. The implementation should move to a report-producing invocation and reviewable
  output while preserving `--no-git` unless Git-history scanning is separately approved.
- Avoid allowing `.gitleaksignore` to be rewritten automatically without operator review.
- Suppression precedence and configuration location are unresolved:
  team-wide config, per-source config, per-repository config, baseline, inline allow comments,
  or a combination.
- Performance: generating reports for tens of thousands of findings can be large. The interface
  should support bounded terminal summaries and persistent reports.
- A new ADR may be needed if repository trust, team-wide baseline ownership, or secret findings
  become a formal security policy.

---

## Security Considerations

- Reports may contain valid secrets. The default terminal output and on-disk report must redact
  them; an explicitly requested diagnostic reveal should be protected by local security controls
  and should not enter logs or shell history.
- The report should be written outside ingested source directories or under an explicit team state
  location, with normal filesystem permissions.
- Suppression files must not grant ingestion permission or bypass Cognee's `.cogneeignore`,
  strict path, or gitleaks enforcement.
- A test-directory allowlist is not proof that every value there is fake; reviewers must confirm
  synthetic values and placeholders.
- The preflight must fail closed on gitleaks execution errors, invalid configuration, unreadable
  reports, or unresolved findings.

## Temporary False-Positive Workflow

Until FR-0024 is implemented and its final suppression policy is approved, the existing
preflight can be handled with a manual Gitleaks review:

1. Run Gitleaks with JSON output for the exact host directory mapped to source slot 3:

   ```bash
   SOURCE3="$(
     awk -F= '$1=="COGNEE_SOURCE_3" {print substr($0,index($0,"=")+1)}' \
       distributed/deploy/team/.env
   )"

   gitleaks detect \
     --source "$SOURCE3" \
     --no-git \
     --verbose \
     --report-format json \
     --report-path /tmp/fr0011-gitleaks.json
   ```

2. Review findings in a compact form:

   ```bash
   jq '.[] | {
     Rule: .RuleID,
     File: .File,
     Line: .StartLine,
     Description: .Description,
     Fingerprint: .Fingerprint
   }' /tmp/fr0011-gitleaks.json
   ```

   Do not whitelist a finding solely because it is in a test. Confirm that the value is synthetic,
   placeholder, mock, redaction fixture, or otherwise not usable. Keep real-shaped values outside
   test fixtures visible until they are remediated or rotated.

3. To create a temporary exact-fingerprint allowlist, copy the reviewed JSON fingerprints into
   `.gitleaksignore`:

   ```bash
   jq -r '.[] | .Fingerprint' /tmp/fr0011-gitleaks.json > .gitleaksignore
   ```

   This is intentionally an exact-fingerprint method. Do not replace it with a broad path,
   directory, rule, or secret-value pattern for all findings.

   The repository has `.gitleaksignore` added to `.gitignore`, so the temporary file is not
   committed or exposed through normal Git changes. That rule is temporary and must be reviewed
   when FR-0024 is implemented.

4. Gitleaks also supports a repository-level `.gitleaks.toml`. A temporary file may be narrow and
   test/repository specific, for example:

   ```toml
   [allowlist]
   description = "Temporary reviewed exclusions for the team scan"

   paths = [
       '''(?i)(^|/)(tests?|fixtures?|mocks?|__tests__)(/|$)''',
       '''\.venv/''',
       '''__pycache__/''',
       '''\.cache/''',
       '''\.pytest_cache/''',
   ]

   stopwords = []
   ```

   `.gitleaks.toml` must not disable `generic-api-key`, and it must not contain broad or unknown
   placeholders. Prefer exact fingerprint entries or a baseline for reviewable findings.

   Gitleaks resolves `.gitleaks.toml` beside the target unless `--config` or another supported
   config precedence explicitly supplies it. Pass the temporary config explicitly if it is stored
   outside the scanned repository:

   ```bash
   gitleaks detect \
     --source "$SOURCE3" \
     --no-git \
     --config /path/to/.gitleaks.toml \
     --verbose \
     --report-format json \
     --report-path /tmp/fr0011-gitleaks-after.json
   ```

5. Re-run Gitleaks after `.gitleaksignore` or `.gitleaks.toml` is created:

   ```bash
   gitleaks detect \
     --source "$SOURCE3" \
     --no-git \
     --verbose \
     --report-format json \
     --report-path /tmp/fr0011-gitleaks-after.json
   ```

   The re-run must remove only the reviewed findings. It must not hide new findings in source,
   configuration, environment, deployment, or newly changed test files.

6. Use the baseline form when the temporary JSON report itself should represent reviewed findings:

   ```bash
   gitleaks detect \
     --source "$SOURCE3" \
     --no-git \
     --baseline-path /tmp/fr0011-gitleaks.json \
     --verbose \
     --report-format json \
     --report-path /tmp/fr0011-gitleaks-after.json
   ```

   Regenerate the report and baseline only after review. Do not treat the baseline as automatic
   approval of every finding.

7. Keep `/tmp/fr0011-gitleaks.json` and the post-scan report local and remove them when no longer
   needed. Reports may contain usable secrets; do not attach them to commits, tickets, or
   screenshots.

### Temporary cleanup when FR-0024 is implemented

After FR-0024 establishes a supported reporting and suppression policy, revisit all temporary
artifacts:

- Remove or migrate reviewed entries from `.gitleaksignore`.
- Remove or migrate temporary `.gitleaks.toml` allowlists.
- Remove temporary baselines or retain only the approved, versioned baseline chosen by the final
  FR-0024 design.
- Reconsider the `.gitignore` entry for `.gitleaksignore` once the final implementation decides
  whether exact ignore fingerprints are repository-controlled, team-state-only, or removed.
- Remove temporary `/tmp/fr0011-gitleaks*.json` reports.
- Rerun Gitleaks and the Cognee ingest helper with newly introduced findings present to prove that
  the temporary exceptions do not suppress new secrets.

---

## Testing Requirements

### Unit tests

- Synthetic generic API key is represented with rule, file, line, fingerprint and redacted secret.
- Exact placeholder or fingerprint suppression removes only the reviewed finding.
- A new finding not in the baseline or allowlist is still returned as a failure.
- Test-directory allowlist does not suppress a finding outside the reviewed directory.
- Invalid configuration and gitleaks-not-installed produce distinct errors.
- Report and baseline files contain no unredacted secrets by default.

### Integration tests

- Run the helper against a temporary repository with one synthetic secret and one real-shaped
  secret, then verify only the reviewed synthetic finding is suppressible.
- Verify rerunning after a new finding is introduced fails and reports the new fingerprint.

### Manual verification steps

1. Run the team helper against a repository containing the reviewed token-shape test.
2. Confirm the report contains actionable details and does not expose the secret.
3. Create an allowlist/baseline and rerun; confirm only the reviewed finding is suppressed.
4. Add a new synthetic or real-shaped finding and confirm the rerun fails.
5. Re-run gitleaks directly from the mounted source slot and compare fingerprints with the helper.

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| Which suppression mechanism should be canonical: baseline, `.gitleaks.toml`, `.gitleaksignore`, inline comments, or a hybrid? | [unresolved] |
| Should suppression be team-wide, per source slot, per repository, or per dataset? | [unresolved] |
| Where should reports and baselines be stored: repository root, team state folder, or host temporary directory? | [unresolved] |
| What is the maximum terminal report size; should findings paginate or remain bounded? | [unresolved] |
| Should the helper support a redacted report only, or an explicit reveal command for authorized operators? | [unresolved] |
| Should test and fixture directories be allowlisted automatically, or only through reviewed configuration? | [unresolved] |
| How should Gitleaks config precedence interact with team config and repository config? | [unresolved] |
| How should exact secret-value allowlists compare with fingerprint baselines for rotated or moved findings? | [unresolved] |
| Is Git-history scanning out of scope, or is `--no-git` the permanent preflight contract? | [unresolved] |
| Is a new ADR needed for team-wide secret-review policy? | [unresolved] |

---

## Grill-me outcome

**Status: NOT DONE. Implementation is blocked until this section is completed by the human.**

| Field | Value |
|-------|-------|
| Grill-me session date | |
| Run by | |
| Option chosen | |
| Additional requirements (binding) | |
| Requirements that replace text above | |
| Open Questions still unresolved | |

---

## Context Handover — Memory Check

Skip: `workstream_action_item_ref` is empty and this work order is not part of a named MVP sprint.

---

## References

- `scripts/cognee_ingest.py` — current host-side gitleaks preflight implementation.
- Gitleaks 8.30.1 — directory scan, JSON report, baseline, `.gitleaks.toml`, and
  `.gitleaksignore` support.
- FR-0011 — team repository documents-only ingest and source-slot behavior.
- `docs/guides/cognee-team-local-deployment.md` — canonical team ingest guide.
