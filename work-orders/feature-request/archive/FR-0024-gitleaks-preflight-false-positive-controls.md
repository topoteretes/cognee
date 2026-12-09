---
name: FR-0024-gitleaks-preflight-false-positive-controls
primary: scripts/cognee_ingest.py
tests: cognee/tests/unit/deploy/test_cognee_ingest.py
skills: cognee-server
status: implemented
priority: High
sprint: Q4-November-2026
assignee: John Castano
completed_on: 2026-12-09
completion_evidence: 63 focused tests passed with real Gitleaks coverage; ruff check and format passed; live slot-3 comparison produced helper=214, direct=214, fingerprint diff=0 bytes, redacted=true, report mode=600.
workstream_action_item_ref:
---

# Feature Request: Add actionable false-positive controls to the gitleaks ingest preflight

**ID:** FR-0024
**Status:** Implemented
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

- [x] The "Grill-me outcome" section below is completed before implementation starts.
- [x] A failed preflight produces an actionable finding report containing at least rule ID,
  description, file, line, fingerprint, and an appropriately redacted secret/match for review.
- [x] The report does not leak an unredacted secret by default.
- [x] The implementation provides at least one reviewed suppression mechanism; it must not rely
  only on path broadening or rule-wide disablement.
- [x] A synthetic test secret may be suppressed only by an explicit, reviewed rule; an allowlist
  cannot match unrelated real secrets merely because it shares a rule or directory.
- [x] Exact reviewed fingerprints are documented in the state file, include their review
  rationale, and can be regenerated or removed.
- [x] New findings not present in the reviewed fingerprint file fail the preflight.
- [x] The helper clearly distinguishes unavailable Gitleaks, invalid suppression, source
  suppression, scan failure, unreviewed findings, and a passing preflight.
- [x] Unit tests cover JSON report generation, secret redaction, exact reviewed fingerprints,
  newly introduced findings, and gitleaks-not-installed behavior.
- [x] The team deployment guide documents the review workflow, report location, config
  precedence, and commands for diagnosis and remediation.
- [x] `uv run pytest cognee/tests/unit/deploy/test_cognee_ingest.py -v` passes and changed Python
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

- Reports may contain valid secrets. The terminal output and on-disk report must always redact
  them. There is no diagnostic reveal option: open the reported `File` at `StartLine` locally
  when the candidate value must be inspected.
- The report should be written outside ingested source directories or under an explicit team state
  location, with normal filesystem permissions. (Resolved: `~/.cognee/<env-name>/`, kept outside
  every source slot by `assert_no_state_overlap`.)
- Suppression files must not grant ingestion permission or bypass Cognee's `.cogneeignore`,
  strict path, or gitleaks enforcement.
- A test-directory allowlist is not proof that every value there is fake; reviewers must confirm
  synthetic values and placeholders.
- The preflight must fail closed on gitleaks execution errors, invalid configuration, unreadable
  reports, or unresolved findings.

## Temporary workflow retirement

The temporary repository-root `.gitleaksignore` and `.gitleaks.toml` workflow is retired. The
untracked files were removed, their `.gitignore` rules were removed, and no entries were migrated.
Use the state-root exact-fingerprint workflow documented in
`docs/guides/cognee-team-local-deployment.md`. Do not use repository config, baselines, bulk
fingerprint imports, or path/rule allowlists for reviewed findings.

---

## Testing Requirements

### Unit tests

- Synthetic generic API key is represented with rule, file, line, fingerprint and redacted secret.
- Exact placeholder or fingerprint suppression removes only the reviewed finding.
- A new finding not in the reviewed fingerprint file is still returned as a failure.
- A reviewed fingerprint in a test directory does not suppress another directory or finding.
- Invalid configuration and gitleaks-not-installed produce distinct errors.
- The report and the team exceptions file contain no unredacted secrets.

### Integration tests

- Run the helper against a temporary repository with one synthetic secret and one real-shaped
  secret, then verify only the reviewed synthetic finding is suppressible.
- Verify rerunning after a new finding is introduced fails and reports the new fingerprint.

### Manual verification steps

#### Controlled helper workflow

This walkthrough uses a disposable repository below the slot-3 root. It intentionally reaches
the real team helper command, not just the scan function. A first run is expected to fail before
the API request, the reviewed run may ingest the tiny fixture into a uniquely named test dataset,
and the final run is expected to fail on the new finding.

1. From the fork root, confirm the stack and select one unique test directory under slot 3:

   ```bash
   cd /Users/johncastano/Documents/GIT-HOME/OPENSRC/cognee
   uv run python distributed/deploy/team/cognee_team.py check

   SOURCE3="$(
     awk -F= '$1=="COGNEE_SOURCE_3" {print substr($0,index($0,"=")+1)}' \
       distributed/deploy/team/.env
   )"
   CASE_NAME="fr0024-gitleaks-acceptance-$(date +%Y%m%d-%H%M%S)"
   CASE_DIR="$SOURCE3/$CASE_NAME"
   TARGET_CONTAINER="/sources/3/$CASE_NAME"
   DATASET="fr0024-gitleaks-manual-$(date +%Y%m%d%H%M%S)"
   mkdir -p "$CASE_DIR/tests"
   git -C "$CASE_DIR" init -q
   ```

2. Create one synthetic private-key-shaped fixture. It is deliberately in a test directory,
   but that directory has no special suppression:

   ```bash
   {
     printf '%s\n' '-----BEGIN RSA PRIVATE KEY-----'
     for _ in $(seq 1 8); do
       LC_ALL=C tr -dc 'A-Z' </dev/urandom | head -c 64
       printf '\n'
     done
     printf '%s\n' '-----END RSA PRIVATE KEY-----'
   } > "$CASE_DIR/tests/synthetic.md"
   ```

3. Run the exact team helper command. The command must fail with
   `gitleaks findings detected`:

   ```bash
   uv run --with keyring scripts/cognee_ingest.py \
     "$TARGET_CONTAINER" \
     --dataset "$DATASET" \
     --documents-only
   ```

   Capture the terminal exit code and output. The helper has not called `/api/v1/remember`
   because its Gitleaks preflight failed.

4. Read the redacted state-root report and prove the required fields exist without exposing the
   synthetic value:

   ```bash
   COGNEE_HOME="$(
     awk -F= '$1=="COGNEE_HOME_DIR" {print substr($0,index($0,"=")+1)}' \
       distributed/deploy/team/.env
   )"
   STATE_ROOT="$(dirname "$COGNEE_HOME")"
   REPORT="$STATE_ROOT/gitleaks-report.json"
   jq '.[] | {RuleID, Description, File, StartLine, Fingerprint, Secret, Match}' "$REPORT"
   jq -e 'length == 1 and all(.[]; .Secret == "REDACTED" and
     (.Match | contains("REDACTED")))' "$REPORT"
   stat -f '%Lp' "$REPORT"
   ```

   Required evidence: one finding; rule ID, description, file, line and fingerprint are
   present; both `Secret` and `Match` are redacted; and mode is `600`. Open
   `tests/synthetic.md` locally to confirm the value is your synthetic fixture, never rely on
   the test path alone.

5. Approve only that one fingerprint. Do not bulk-copy all fingerprints. The review header and
   file mode are mandatory:

   ```bash
   IGNORE="$STATE_ROOT/gitleaks.ignore"
   umask 077
   touch "$IGNORE"
   chmod 600 "$IGNORE"
   test "$(jq -r 'length' "$REPORT")" -eq 1
   FINGERPRINT="$(jq -er '.[0].Fingerprint' "$REPORT")"
   {
     printf '# reviewed %s %s: synthetic FR-0024 private-key fixture\n' \
       "$(date +%F)" "$(whoami)"
     printf '%s\n\n' "$FINGERPRINT"
   } >> "$IGNORE"
   ```

6. Re-run the same helper command. This run should print `gitleaks preflight: passed` with one
   reviewed finding suppressed and proceed to the API ingest:

   ```bash
   uv run --with keyring scripts/cognee_ingest.py \
     "$TARGET_CONTAINER" \
     --dataset "$DATASET" \
     --documents-only
   ```

   Capture the terminal output, including `Ingestion request accepted` and the returned
   `dataset_name`.

7. Add a second synthetic finding, then run the helper again. It must fail with
   `gitleaks findings detected`; the first reviewed fingerprint must not appear in the
   unreviewed-finding output:

   ```bash
   cp "$CASE_DIR/tests/synthetic.md" "$CASE_DIR/tests/new-synthetic.md"
   uv run --with keyring scripts/cognee_ingest.py \
     "$TARGET_CONTAINER" \
     --dataset "$DATASET" \
     --documents-only
   jq -r '.[].Fingerprint' "$REPORT"
   ```

   Required evidence: the new report has two fingerprints; the terminal error reports only the
   new unreviewed fingerprint; the reviewed first fingerprint was not listed as a new finding.

8. Complete the **real slot-3 fingerprint comparison** in Grill-me requirement 12 below. Record
   the terminal evidence described there. A source-root `.gitleaksignore` is not allowed;
   a source-root `.gitleaks.toml` may exist only to prove that the helper ignores it.

After capturing evidence, remove only the disposable `"$CASE_DIR"` directory and the temporary
review block from `"$IGNORE"`. Do not delete unrelated state-root files or the report from the
failed new-finding run until the evidence is recorded.

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| Which suppression mechanism should be canonical: baseline, `.gitleaks.toml`, `.gitleaksignore`, inline comments, or a hybrid? | Resolved (grill-me Q1): one team-owned exact-fingerprint file. No baseline, no config allowlists, no inline comments. |
| Should suppression be team-wide, per source slot, per repository, or per dataset? | Resolved (Q3): one file per host covering all three slots. |
| Where should reports and baselines be stored: repository root, team state folder, or host temporary directory? | Resolved (Q3, Q4, corrected 2026-12-09): `<state root>/gitleaks.ignore` and `<state root>/gitleaks-report.json`, where `<state root>` is `~/.cognee/<env-name>`, mode 0600. No baseline. |
| What is the maximum terminal report size; should findings paginate or remain bounded? | Resolved (Q5): no cap. Summary plus every finding line; the report is complete. |
| Should the helper support a redacted report only, or an explicit reveal command for authorized operators? | Resolved (Q4): always redacted, no reveal command. |
| Should test and fixture directories be allowlisted automatically, or only through reviewed configuration? | Resolved (Q1): never. Only exact reviewed fingerprints. |
| How should Gitleaks config precedence interact with team config and repository config? | Resolved (Q2, Q11): the team config always wins (`--config`, `-i` to an empty dir). Target `.gitleaks.toml`, inline `gitleaks:allow` and CWD `.gitleaksignore` have no effect; a scan-root `.gitleaksignore` fails closed. |
| How should exact secret-value allowlists compare with fingerprint baselines for rotated or moved findings? | Resolved (Q1, Q6): no secret-value allowlists. Fingerprints include the line, so a moved or edited finding fails again as new and its old entry is reported stale. |
| Is Git-history scanning out of scope, or is `--no-git` the permanent preflight contract? | Resolved (Q9): `--no-git` is permanent. |
| Is a new ADR needed for team-wide secret-review policy? | Resolved (Q10): no. Recorded in this FR and the team guide. |

---

## Grill-me outcome

**Status: COMPLETE. The decisions below are binding. Implementation may start.**

| Field                 | Value |
| --------------------- | ----- |
| Grill-me session date | 2026-12-09 |
| Run by                | John Castano. Questions and recommendations were drafted by Copilot (Software Engineer Agent v1 with the `grill-me` skill) from a code review and from probes against gitleaks 8.30.1. |
| Option chosen         | A narrowed Option C plus Option D: one team-owned, per-host, exact-fingerprint file applied by the helper; an always-redacted JSON report with full terminal output; six distinct statuses; team-only control of suppression. Options A, B and E are rejected. |

### Facts verified on gitleaks 8.30.1 (2026-12-09)

These facts drive the requirements below. Re-verify them if the gitleaks version changes.

- Fingerprint is `<File>:<RuleID>:<StartLine>`, and `File` is the path as passed to `--source`.
  The helper passes an absolute host path, so fingerprints are absolute and host-specific.
- `--redact` masks both `Secret` and `Match` in the JSON report.
- Exit code 1 means both "leaks found" and fatal errors (invalid config, missing source). With
  `--exit-code 0`, a non-zero exit always means the scan failed. The current helper reports an
  invalid config as "potential secrets"; this is a defect that FR-0024 fixes.
- `.gitleaksignore` supports whole-line `#` comments only. A trailing comment on a fingerprint
  line stops the match.
- Without `-i`, gitleaks loads `.gitleaksignore` from the current working directory.
  `<scan root>/.gitleaksignore` is always loaded, even with `-i`, and no flag disables it.
  A nested `.gitleaksignore` below the scan root is not loaded.
- A missing `-i` path is silently treated as empty.
- Inline `gitleaks:allow` is honored by default and disabled by `--ignore-gitleaks-allow`.
- `--config` takes precedence over `GITLEAKS_CONFIG`, `GITLEAKS_CONFIG_TOML` and
  `<target>/.gitleaks.toml`.
- The temporary repository-root `.gitleaks.toml` fails to load ("rule |id| is missing or
  empty").

### Additional requirements (binding)

1. **One suppression mechanism (Q1).** Use only a team-owned exact-fingerprint file. No gitleaks
   baseline, no `.gitleaks.toml` path, rule, regex or stopword allowlists for secret suppression,
   no inline `gitleaks:allow`, and no automatic test or fixture allowlisting. A moved or edited
   finding fails again and needs a new review (fail closed).
2. **Team-only control (Q2, Q11).** The helper always passes its generated config via `--config`.
   The config is `[extend] useDefault = true` plus the existing FR-0026 directory allowlist for
   directories cognee never ingests. That allowlist is kept: it is ingest parity, not secret
   suppression, and it reports separately.
   - The helper no longer extends `<target>/.gitleaks.toml`.
   - It passes `--ignore-gitleaks-allow`.
   - It always passes `-i <empty temporary directory>` so the working-directory
     `.gitleaksignore` has no effect. The result must not depend on where the helper is launched.
   - If `<scan root>/.gitleaksignore` exists, the preflight fails closed with the distinct status
     `source-controlled suppression present: <path>`. Remove the file, or ingest a parent or
     child directory.
3. **File location and scope (Q3, corrected 2026-12-09).** The file is
   `<state root>/gitleaks.ignore`, where `<state root>` is `~/.cognee/<env-name>`, the parent of
   `COGNEE_HOME_DIR` in `distributed/deploy/team/.env`. It is mode 0600, one file per host and
   env name, and covers all three source slots. A missing file means "no exceptions". A new
   `--env-name` starts with no exceptions, which fails closed.
   - If `COGNEE_HOME_DIR` is missing from `.env`, the preflight stops before scanning with a
     clear error. It never silently runs without the exceptions file.
   - **Correction:** the grill-me first recorded `distributed/deploy/team/`. That folder is
     inside source slot 3 on this host (`COGNEE_SOURCE_3=/Users/johncastano/Documents/GIT-HOME`),
     and neither `global.cogneeignore` nor the built-in skip patterns exclude these files, so
     both would be ingestable. `cognee_team.py`'s `assert_no_state_overlap` already keeps the
     state root out of every source slot.
4. **File format and validation (Q7).** Only manual edits are allowed. The helper never writes
   the file, and there is no approve subcommand.
   - Entries are blocks: one comment `# reviewed YYYY-MM-DD <reviewer>: <reason>` with a
     non-empty reason, then one or more fingerprint lines. A block ends at a blank line or the
     next comment.
   - The file is invalid if it has any of these: a fingerprint not covered by a review comment,
     a fingerprint that is not absolute or not shaped `path:rule:line`, a trailing comment on a
     fingerprint line, or a duplicate fingerprint.
   - An invalid file fails closed with the status `invalid suppression file`, giving the line
     number.
5. **Scan and application (Q6).** Run gitleaks once:
   `detect --source <host path> --no-git --config <generated> -i <empty dir>
   --ignore-gitleaks-allow --redact --exit-code 0 --report-format json --report-path <report>`.
   The helper applies the team file itself, as an exact string match on `Fingerprint`. It does
   not pass the team file to gitleaks.
6. **Statuses (Q6).** These are distinct and mutually exclusive:
   1. `gitleaks unavailable`
   2. `invalid suppression file`
   3. `source-controlled suppression present`
   4. `scan failed`: non-zero exit, or a missing or unparseable report. Include the gitleaks
      stderr tail. Never label this as findings.
   5. `findings detected`: one or more unreviewed findings. Blocks the ingest.
   6. `passed`: report the number of findings suppressed by reviewed exceptions and the
      FR-0026 skipped-directory rule count.

   Stale entries (fingerprints under the scanned path that matched nothing) are listed as a
   warning to remove. They do not fail the preflight.
7. **Report (Q4, corrected 2026-12-09).** The report is always redacted, and there is no option
   to disable redaction. It lives at `<state root>/gitleaks-report.json`.
   - The helper deletes any previous report before each preflight. It writes a new report
     whenever gitleaks runs, pass or fail. When gitleaks does not run (`gitleaks unavailable`,
     `invalid suppression file`, `source-controlled suppression present`), no report exists.
   - Gitleaks creates the file itself, so the helper must guarantee mode 0600: create the empty
     file with 0600 before the scan and pass that path, or set 0600 right after the scan and
     before printing the path. A unit test checks the mode.
   - There is no history, no rotation and no reveal command. A reviewer opens `File` at
     `StartLine` when the value must be seen.
8. **Terminal output (Q5).** There is no cap. On `findings detected`, print:
   1. counts by rule and by top-level directory under the scanned path;
   2. one line per unreviewed finding: `RuleID  File:StartLine  Fingerprint  Description`;
   3. the report path.

   No secret value is ever printed.
9. **Temporary artifacts (Q8).**
   - Delete the repository-root `.gitleaks.toml` and `.gitleaksignore`, and remove the three
     "Remove me after FR-0024" lines from `.gitignore`.
   - Do not migrate any of the 51,867 temporary fingerprints. 49,344 were under the
     now-skipped `.local-cache/`; the rest were never individually reviewed.
   - Rebuild the team file from the first helper report, block by block, with review.
10. **History (Q9).** `--no-git` is permanent. Scanning Git history is out of scope for the
    ingest helper.
11. **No ADR (Q10).** Record the policy in this FR and in
    `docs/guides/cognee-team-local-deployment.md`. The guide must cover:
    - file locations (`~/.cognee/<env-name>/gitleaks.ignore` and `gitleaks-report.json`) and
      the entry format, and the fact that a new `--env-name` starts with no exceptions;
    - the review rule ("a test path is not proof that a value is synthetic"), including the rule
      that pasting fingerprints in bulk without reviewing each entry violates the policy;
    - the `jq` command that lists fingerprints from the report;
    - the statuses, and what to do for each;
    - precedence (the team config always wins);
    - `--no-git`.

    Update the preflight bullet that currently reads
    `gitleaks detect --source <path> --no-git`.
12. **Test gating (Q10).**
    - Merge-blocking unit tests, in `cognee/tests/unit/deploy/test_cognee_ingest.py`, cover:
      report parsing; no secret in the report or terminal output; exact-fingerprint
      suppression; a new finding still fails; the same rule in another directory is not
      suppressed; stale entries warn; every status, including a gitleaks error that is not
      reported as findings; invalid-file cases; a target `.gitleaks.toml`, inline
      `gitleaks:allow` and a CWD `.gitleaksignore` have no effect; a scan-root
      `.gitleaksignore` fails closed; an unavailable gitleaks; the report has mode 0600; a
      stale report is removed when gitleaks does not run; a missing `COGNEE_HOME_DIR` fails
      closed.
    - A real-gitleaks test (skipped when gitleaks is absent) uses one synthetic secret and one
      real-shaped secret, approves only the synthetic one, checks that only that one is
      suppressed, and checks that a newly added finding fails.
    - Before `status: completed`, but not merge-blocking, complete the real slot-3 acceptance
      comparison below.

      #### Real slot-3 fingerprint comparison

      This is a terminal-only acceptance check. Run each shell block in Bash. It exercises the helper's actual
      `run_gitleaks_scan` implementation but does not call `/api/v1/remember`, so the comparison
      cannot ingest a dataset. Use an existing, representative directory from source slot 3. It
      must be small enough to finish promptly, contain no `.gitleaksignore` at its scan root, and
      include enough real or synthetic Gitleaks-shaped content to produce at least one finding.
      Record the exact container path chosen.

      From the repository root:

      ```bash
      set -euo pipefail

      TARGET_CONTAINER="/sources/3/path/to/existing-directory"
      ENV_FILE="distributed/deploy/team/.env"
      SOURCE3="$(
        awk -F= '$1=="COGNEE_SOURCE_3" {print substr($0,index($0,"=")+1)}' "$ENV_FILE"
      )"
      COGNEE_HOME="$(
        awk -F= '$1=="COGNEE_HOME_DIR" {print substr($0,index($0,"=")+1)}' "$ENV_FILE"
      )"
      TARGET_REL="${TARGET_CONTAINER#/sources/3/}"
      TARGET_HOST="$(cd "$SOURCE3/$TARGET_REL" && pwd -P)"
      STATE_ROOT="$(dirname "$COGNEE_HOME")"
      export TARGET_CONTAINER TARGET_HOST

      HELPER_REPORT="$STATE_ROOT/gitleaks-report.json"
      DIRECT_REPORT="$STATE_ROOT/gitleaks-direct-acceptance.json"
      EVIDENCE="$STATE_ROOT/fr0024-acceptance"
      GENERATED_CONFIG="$EVIDENCE/helper-config.toml"
      EMPTY_IGNORE="$EVIDENCE/empty-ignore"
      HELPER_OUT="$EVIDENCE/helper.log"
      mkdir -p "$EMPTY_IGNORE"
      chmod 700 "$EVIDENCE" "$EMPTY_IGNORE"
      umask 077

      printf 'target_container=%s\ntarget_host=%s\nstate_root=%s\n' \
        "$TARGET_CONTAINER" "$TARGET_HOST" "$STATE_ROOT" | tee "$EVIDENCE/context.txt"
      gitleaks version | tee "$EVIDENCE/gitleaks-version.txt"
      stat -f '%Sp %N' "$STATE_ROOT/gitleaks.ignore" 2>/dev/null \
        | tee "$EVIDENCE/ignore-mode.txt" || true
      ```

      Run the helper's exact scan implementation. A status 0 means no unreviewed findings; status
      1 is expected when the selected path contains unreviewed findings and is still valid for
      the fingerprint comparison. Save the helper output and status:

      ```bash
      set +e
      uv run --with keyring python - <<'PY' 2>&1 | tee "$HELPER_OUT"
      import os
      import sys
      from pathlib import Path

      from scripts import cognee_ingest as ingest

      env = ingest.parse_env_file(ingest.TEAM_ENV_FILE)
      try:
          _, host_path = ingest.resolve_container_path(
              os.environ["TARGET_CONTAINER"], env
          )
          ingest.run_gitleaks_scan(
              host_path,
              ingest.gitleaks_state_root(env),
              ingest.load_global_patterns(),
          )
      except ingest.IngestError as exc:
          print(f"ERROR: {exc}", file=sys.stderr)
          raise SystemExit(1)
      PY
      HELPER_EXIT=${PIPESTATUS[0]}
      set -e
      printf '%s\n' "$HELPER_EXIT" | tee "$EVIDENCE/helper-exit.txt"
      test "$HELPER_EXIT" -eq 0 -o "$HELPER_EXIT" -eq 1
      ```

      Generate the helper's effective config and run a direct Gitleaks scan with that same
      config, the same redaction, and the same empty ignore directory:

      ```bash
      rm -f "$DIRECT_REPORT"
      uv run --with keyring python - "$GENERATED_CONFIG" <<'PY'
      import sys
      from pathlib import Path

      from scripts import cognee_ingest as ingest

      config_text, skipped = ingest.gitleaks_config_text(
          Path(__import__("os").environ["TARGET_HOST"]),
          ingest.load_global_patterns(),
      )
      Path(sys.argv[1]).write_text(config_text, encoding="utf-8")
      print(f"generated helper config with {skipped} skipped directory rules")
      PY

      gitleaks detect \
        --source "$TARGET_HOST" \
        --no-git \
        --config "$GENERATED_CONFIG" \
        --gitleaks-ignore-path "$EMPTY_IGNORE" \
        --ignore-gitleaks-allow \
        --redact \
        --exit-code 0 \
        --report-format json \
        --report-path "$DIRECT_REPORT" \
        --no-banner \
        --no-color
      chmod 600 "$DIRECT_REPORT"
      ```

      Compare the complete sorted fingerprint sets and verify redaction and permissions:

      ```bash
      jq -er 'type == "array"' "$HELPER_REPORT" >/dev/null
      jq -er 'type == "array"' "$DIRECT_REPORT" >/dev/null
      jq -r '.[].Fingerprint' "$HELPER_REPORT" | sort -u \
        > "$EVIDENCE/helper-fingerprints.txt"
      jq -r '.[].Fingerprint' "$DIRECT_REPORT" | sort -u \
        > "$EVIDENCE/direct-fingerprints.txt"
      diff -u "$EVIDENCE/helper-fingerprints.txt" \
        "$EVIDENCE/direct-fingerprints.txt" \
        | tee "$EVIDENCE/fingerprint-diff.txt"

      jq -e 'all(.[]; .Secret == "REDACTED" and
        ((.Match // "") | contains("REDACTED")))' "$HELPER_REPORT" \
        | tee "$EVIDENCE/helper-redaction.txt"
      stat -f '%Lp' "$HELPER_REPORT" | tee "$EVIDENCE/helper-mode.txt"
      jq -r 'length' "$HELPER_REPORT" | tee "$EVIDENCE/helper-count.txt"
      jq -r 'length' "$DIRECT_REPORT" | tee "$EVIDENCE/direct-count.txt"
      test "$(cat "$EVIDENCE/helper-mode.txt")" = "600"
      test ! -s "$EVIDENCE/fingerprint-diff.txt"
      test "$(cat "$EVIDENCE/helper-count.txt")" = \
        "$(cat "$EVIDENCE/direct-count.txt")"
      test "$(cat "$EVIDENCE/helper-count.txt")" -gt 0
      ```

      Open the evidence in the terminal or a UI file viewer only if no secret values are shown:

      ```bash
      printf 'Helper status: '; cat "$EVIDENCE/helper-exit.txt"
      printf 'Gitleaks version: '; cat "$EVIDENCE/gitleaks-version.txt"
      printf 'Findings: '; paste "$EVIDENCE/helper-count.txt" "$EVIDENCE/direct-count.txt"
      printf 'Report mode: '; cat "$EVIDENCE/helper-mode.txt"
      printf 'Fingerprint diff bytes: '; wc -c < "$EVIDENCE/fingerprint-diff.txt"
      ```

      In VS Code, the safe UI artifacts to inspect are `context.txt`, `gitleaks-version.txt`,
      `helper.log`, `helper-exit.txt`, `helper-count.txt`, `direct-count.txt`,
      `fingerprint-diff.txt`, `helper-redaction.txt`, and `helper-mode.txt`. Do not open or share
      the JSON reports in a screenshot or issue comment; although redacted, they contain host
      paths and exact secret locations.

      The comparison is satisfied only when all of the following are supplied:

      - the chosen container path, resolved host path, state root, and Gitleaks version;
      - the helper exit/status and its printed reason (`passed`, `findings detected`, or another
        explicit status);
      - helper and direct finding counts, both greater than zero;
      - an empty `fingerprint-diff.txt` and an identical set of fingerprint strings;
      - `helper-redaction.txt` equal to `true`;
      - `helper-mode.txt` equal to `600`;
      - the relevant `helper.log`; and
      - confirmation that no target file changed and no `/api/v1/remember` request ran.

      After evidence is copied to the work-order completion notes, remove the temporary direct
      report, generated config, and working evidence:

      ```bash
      rm -f "$DIRECT_REPORT"
      rm -rf "$EVIDENCE"
      ```

### Requirements that replace text above

- **Proposed Solution:** Option E ("recommended starting point") is replaced by requirements 1
  and 2. There is no baseline, no repository or test allowlists, and no inline controls.
- **Acceptance criteria:** "findings baselined" and "allowlisted" become requirement 6:
  `passed` with a count of reviewed exceptions, plus the separate FR-0026 skipped-directory
  count. "Baseline/allowlist behavior" in tests means the team exact-fingerprint file.
- **Architecture Notes:** "move to a report-producing invocation" is fixed by requirement 5.
  Configuration precedence is fixed by requirement 2.
- **Affected Components:** the "Repository `.gitleaks.toml`, baseline, or `.gitleaksignore`"
  row is replaced by `<state root>/gitleaks.ignore` and `<state root>/gitleaks-report.json`
  (`~/.cognee/<env-name>/`, outside every source slot). Neither file goes in the repository,
  so no `.gitignore` entry is needed. Deleting the root `.gitleaks.toml` and `.gitleaksignore` and editing the root `.gitignore`
  are added.
- **Temporary False-Positive Workflow:** retired once FR-0024 is implemented. Its
  `.gitleaks.toml` path-allowlist example (step 4) and its bulk
  `jq -r '.[] | .Fingerprint' > .gitleaksignore` command (step 3) are not part of the approved
  policy.
- **Security Considerations:** "an explicitly requested diagnostic reveal" is replaced by
  "no reveal".

### Open Questions still unresolved

None. All Open Questions are resolved above.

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
