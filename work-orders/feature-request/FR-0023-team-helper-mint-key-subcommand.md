---
name: FR-0023-team-helper-mint-key-subcommand
primary: distributed/deploy/team/cognee_team.py
tests: cognee/tests/unit/deploy/test_cognee_team_checks.py
skills: cognee-server, cognee-permissions
status: draft
priority:
sprint:
assignee:
completed_on:
completion_evidence:
workstream_action_item_ref:
---

# Feature Request: Add a `mint-key` subcommand to the team helper

**ID:** FR-0023
**Status:** Draft
**Priority:**
**Raised by:** John Castano
**Date:** 2026-11-13
**Target milestone:**
**Sprint:**
**Assignee:**

---

## Problem

On a fresh machine there is no API key, and the key can only be minted by the running service.
The service hashes keys (`HASH_API_KEY=true` plus a salt), so a key cannot be seeded into the
keyring beforehand. `cognee_team.py up` ends with `check`, which needs `COGNEE_API_KEY` in the
keyring, so a first `up` fails at the end unless it is run with `--skip-check`.

FR-0022 made the Web UI optional and documented the first-run bootstrap by hand in
`docs/guides/cognee-team-local-deployment.md`: `up --skip-check`, log in as the default user,
`POST /api/v1/auth/api-keys`, store the key in the keyring, then `check`. That is a long sequence
of bash and PowerShell, and it was checked against router code only. It was never executed because
no Docker host was available. Every new operator has to copy it by hand, and a mistake can leave a
key on screen or in shell history.

## Proposed Solution

Add `cognee_team.py mint-key`. It logs in as the default user with the password already in the
keyring, calls `POST /api/v1/auth/api-keys`, and writes the returned key to the keyring items
`COGNEE_API_KEY` and `COGNEE_WRITE_API_KEY`. The key is never printed, never placed on a command
line, and never written to `.env`. The canonical guide's manual bootstrap is then replaced by one
command.

Known API shape (read from the routers during FR-0022, not executed):

- Login is `POST /api/v1/auth/login`, form-encoded `username` and `password`, and returns
  `access_token`.
- Minting is `POST /api/v1/auth/api-keys`, JSON `{"name": ...}`, Bearer token, and returns `key`,
  `label`, `name` and `id`.
- The default user email is `default_user@example.com` unless `DEFAULT_USER_EMAIL` is set.
- `check` reads `COGNEE_API_KEY`; only `cognee_ingest.py` reads `COGNEE_WRITE_API_KEY`.

## User Stories

- As a **fork operator**, I want **one command to create my first API key** so that **I do not
  hand-write login and key-minting requests or risk exposing the key**.
- As a **Windows colleague**, I want **the same command in PowerShell** so that **I do not need
  separate bash and PowerShell bootstrap snippets**.

---

## Acceptance Criteria

- [ ] `cognee_team.py mint-key` exists, takes an optional `--http-port` (default from the generated
      `.env`, as `check` does), and an optional key `--name`.
- [ ] The key is stored in the keyring items `COGNEE_API_KEY` and `COGNEE_WRITE_API_KEY` and is
      never printed, logged, put in argv, or written to `.env` (test captures stdout, stderr and
      `.env`).
- [ ] When the service is down, `mint-key` fails with a clear `TeamDeployError` that says to run
      `up` first.
- [ ] When login is rejected (for example `LOGIN_BAD_CREDENTIALS` because a reused state folder
      holds a different default password), `mint-key` fails with guidance and does not store
      anything.
- [ ] Behavior when a key already exists is stated and tested (overwrite only with an explicit
      flag, otherwise refuse).
- [ ] Unit tests in `cognee/tests/unit/deploy/test_cognee_team_checks.py` mock HTTP and the keyring
      and cover success, service down, rejected login, and existing-key handling.
- [ ] The canonical guide's manual bootstrap is replaced by the command, and `FORK-SETUP.md` and
      the divergence register are updated.
- [ ] `uv run pytest cognee/tests/unit/deploy -q` and `uv run ruff check .` pass for the changed
      files.

---

## Scope

### In scope

- The `mint-key` subcommand, its keyring writes, and its unit tests.
- Replacing the manual bootstrap in the canonical guide.

### Out of scope

- Minting reader keys for MCP clients and the permission grants they need (see Open Questions).
- Any change to the cognee API, auth routers, or key hashing.
- Windows end-to-end verification (needs a Windows host).
- Running a live Docker check; if Docker is unavailable, record the limitation rather than claim a
  pass.

---

## Affected Components

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `distributed/deploy/team/cognee_team.py` | Modify | New `mint-key` subcommand; reuse the existing keyring helpers. |
| `cognee/tests/unit/deploy/test_cognee_team_checks.py` | Modify | Mocked-HTTP tests. |
| `docs/guides/cognee-team-local-deployment.md` | Modify | Replace the manual first-run bootstrap. |
| `FORK-SETUP.md` | Modify | Status matrix row. |
| `docs/divergence-register.md` | Modify | Work-order row and hotspot entry. |

---

## Architecture Notes

- Reuse `get_or_create_keyring_value`, `get_keyring_value` and `parse_env_file` in
  `cognee_team.py`, and the standard-library `urllib` already used by `check_settings_endpoint`.
  No new dependency.
- Public interface: one new subcommand on `cognee_team.py`. No new configuration key or MCP tool
  schema change.
- No new ADR is required.

## Security Considerations

- The command handles the default user's password and a freshly minted key. Both must stay out of
  argv, logs, stdout, stderr and `.env`; they travel in the keyring and in HTTP bodies and headers
  to the loopback API only.
- Outbound requests go only to `http://127.0.0.1:<port>`. Do not follow redirects off host.
- Storing the owner key as `COGNEE_WRITE_API_KEY` is intended. Storing it as `COGNEE_API_KEY` for
  MCP clients contradicts the guide's read-only key policy; see Open Questions.

---

## Testing Requirements

### Unit tests

- Success path stores both keyring items and prints no secret.
- Service down raises `TeamDeployError` and writes nothing.
- Rejected login raises `TeamDeployError` with guidance and writes nothing.
- Existing key is refused without the overwrite flag and replaced with it.
- Neither the key nor the password appears in captured output or in `.env`.

### Integration tests

- No automated integration test is required. If Docker is available, run the manual steps below.

### Manual verification steps

1. Build the image and run `up --image cognee-team:dev --skip-check` on a clean state folder.
2. Run `cognee_team.py mint-key` and confirm it prints no key.
3. Run `cognee_team.py check` and confirm it passes.
4. Run `mint-key` again and confirm it refuses without the overwrite flag.
5. If Docker is unavailable, record the blocked checks and do not mark them passed.

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| Should `mint-key` also create a reader key for MCP clients? | [unresolved] The guide's read-only policy wants MCP clients on a reader key, but that needs a registered reader and a dataset grant. Likely a separate FR. |
| Does `/api/v1/settings` accept a reader key, so `check` keeps working once `COGNEE_API_KEY` is a reader key? | [unresolved] Not verified in FR-0022. |
| Should `up` skip `check` with a clear message when no key exists, instead of raising? | [unresolved] Smaller alternative to this FR; FR-0022 chose documentation only. |

---

## Context Handover — Memory Check

Skip: `workstream_action_item_ref` is empty and this work order is not part of a named MVP sprint.

---

## References

- FR-0022: `work-orders/feature-request/FR-0022-reconcile-fork-installation-docs-and-deployment-contracts.md`
- FR-0020: `work-orders/feature-request/FR-0020-team-deployment-image-fail-fast-and-persistence.md`
- Canonical guide: `docs/guides/cognee-team-local-deployment.md`
- Team helper: `distributed/deploy/team/cognee_team.py`
