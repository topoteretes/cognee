---
name: FR-0009-restrict-dataset-creation-for-read-only-users
primary: cognee/modules/data/methods/create_authorized_dataset.py
tests: cognee/tests/unit/modules/users/test_dataset_creation_gate.py, cognee/tests/unit/deploy/test_team_deployment.py, cognee/tests/unit/deploy/test_cognee_team_checks.py
skills: cognee-server, cognee-permissions
status: draft
priority: Medium
sprint: Q4-October-2026
assignee: John Castano
completed_on:
completion_evidence:
workstream_action_item_ref:
---

# Feature Request: Stop read-only users from creating datasets through `remember`

**ID:** FR-0009
**Status:** Draft
**Priority:** Medium
**Raised by:** John Castano
**Date:** 2026-10-07
**Target milestone:** Q4-2026
**Sprint:** Q4-October-2026
**Assignee:** John Castano

---

## Problem

[FR-0005](FR-0005-cognee-mcp-dataset-ids-for-read-only-keys.md) gave every MCP client a read-only key: a reader user holding `read` on chosen datasets. Its live run (2026-10-07) showed the key is not read-only in one respect. The reader can still write, into datasets it creates itself.

- `POST /api/v1/remember` with a new `datasetName` returned **200** for the reader (`reader_own_probe`).
- `remember` by the **name** of an owner dataset also returned 200. Names resolve among the caller's own datasets, so the server created a separate reader-owned dataset with the owner's name. The owner's dataset was untouched (still 1 item).
- The same reader got 403 on `forget` by dataset ID and on `remember` by dataset ID into the owner's dataset.

So a leaked or misused reader key cannot damage the owner's data. It can still store content on the server, spend LLM and embedding budget on `cognify`, and leave look-alike datasets whose names match the owner's. Anyone browsing by name in a client sees duplicate names. The key does what "read-only" implies in the permission model, but not what a team means by it.

FR-0005 recorded this as an accepted risk, because closing it needs a server-side change and FR-0005 is client-side. This FR is that change.

Evidence: the Success Criteria table in FR-0005.

---

## Proposed Solution

Add an opt-in server setting that limits who may create datasets. Default off, so upstream behavior and every current deployment are unchanged. The team compose file turns it on.

Working shape (to be confirmed in the proof phase):

- Setting `COGNEE_DATASET_CREATION_USERS` (working name): empty means anyone authenticated may create (today). A comma-separated list of user emails means only those users may create datasets.
- Where a write path would create a dataset (`create_authorized_dataset`), a caller outside the list gets 403 with a message naming the setting. Writes into datasets the caller already owns or holds `write` on are unaffected.
- `cognee_team.py` writes the owner's email into the setting and `check` pins it.
- The guide's "Read-only keys for MCP clients" section drops the accepted-risk paragraph and states the 403.

Proof phase first: write down which write routes reach `create_authorized_dataset` (`remember`, `add`, `cognify`, the datasets `POST`, any others), and test each with a reader key before changing code.

---

## User Stories

- As a **team admin**, I want a reader key that cannot store anything on the server so that giving an MCP client a key does not give it write capacity or LLM spend.
- As a **developer using an MCP client**, I want a clear 403 when my key tries to write so that I know the key is read-only by design and not broken.
- As a **maintainer of the fork**, I want the default behavior unchanged so that the setting stays an upstream candidate.

---

## Acceptance Criteria

- [ ] With the setting on, a reader key gets 403 on `remember` with a new dataset name.
- [ ] With the setting on, a reader key gets 403 on `remember` by the name of an owner dataset, and no reader-owned dataset is created.
- [ ] Every other route that can create a dataset is listed and returns 403 for the reader.
- [ ] The owner can still create datasets and write to existing ones.
- [ ] A reader still recalls from granted datasets (FR-0005 behavior unchanged).
- [ ] With the setting empty, behavior is identical to today (reader create returns 200).
- [ ] `cognee_team.py up` sets it from the owner's email; `check` fails if it is empty or missing in the team deployment.
- [ ] Unit tests cover the gate (allowed, denied, empty setting, case-insensitive email match).
- [ ] The guide no longer lists reader-created datasets as an accepted risk.
- [ ] Tagged `upstream-candidate` in `docs/divergence-register.md`.

---

## Scope

### In scope

- The dataset-creation gate and its setting.
- Compose and launcher wiring, `check` pin, guide text.
- A live reader-key re-run of the FR-0005 write probes.

### Out of scope

- Open user registration (`POST /api/v1/auth/register` created a reader with no owner credential). It decides who can get a key at all, and belongs with [FR-0006](FR-0006-host-allowlist-and-ui-default-login-removal.md)'s hardening. Until it is closed, anyone who can reach the port can register a user. That user holds no grants, but under the current default can create datasets. This FR removes that second part.
- Cleaning up the datasets and the reader user that the FR-0005 live run left behind.
- A general "create" permission or role model.

---

## Affected Components

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `cognee/modules/data/methods/create_authorized_dataset.py` | Modify | The gate. Confirm this is the only creation point in the proof phase. |
| `cognee/modules/pipelines/layers/resolve_authorized_user_datasets.py` | Review | Reached by `remember`; may need the gate's error to pass through unchanged. |
| `cognee/api/v1/remember/routers/get_remember_router.py` | Review | Confirm the 403 surfaces as 403, not 500. |
| `cognee/base_config.py` or the existing config module | Modify | Hosts the setting [TBD — confirm where similar settings live]. |
| `distributed/deploy/team/docker-compose.yml` | Modify | Pass the setting through. |
| `distributed/deploy/team/cognee_team.py` | Modify | Write the owner email; pin in `check`. |
| `docs/guides/cognee-team-local-deployment.md` | Modify | Replace the accepted-risk paragraph. |
| `docs/divergence-register.md` | Modify | Add FR-0009 as `upstream-candidate`. |
| `cognee/tests/unit/modules/users/test_dataset_creation_gate.py` | New | Gate tests. |

---

## Architecture Notes

- New environment variable (working name `COGNEE_DATASET_CREATION_USERS`). No new dependency, no API schema change; the only visible change is a 403 where there was a 200.
- Why a list of users, not a permission: the permission model has `read`, `write`, `delete` and `share` on datasets, and nothing for creating a dataset, because a dataset does not exist yet. A real "create" permission is a larger change to the model. The list is the smallest control that closes the gap.
- Compose already pins `REQUIRE_AUTHENTICATION` and `ENABLE_BACKEND_ACCESS_CONTROL`; this setting is only meaningful with both on, and `check` should say so.
- No ADR needed unless the proof phase shows the gate has to move into the permission model.

---

## Security Considerations

- Touches authorization. The default must stay allow, so the change cannot lock out upstream users by surprise. The team deployment sets it explicitly.
- Fail closed in the team deployment: an empty value there is a `check` failure, not an open gate.
- Email matching must be exact and case-insensitive. Reject a setting that contains a wildcard.
- A 403 must not reveal whether a dataset name exists among other users' datasets.
- Registration stays open until FR-0006 lands. The gate limits what a self-registered user can do; it does not stop registration.

---

## Testing Requirements

### Unit tests

- Gate off (empty setting): any authenticated user creates a dataset.
- Gate on: a listed user creates; an unlisted user gets 403.
- Email matching is case-insensitive; surrounding whitespace in the list is ignored.
- A user who owns an existing dataset can still write to it when unlisted.
- `check` fails when the setting is empty in the team deployment.

### Integration tests

- Reader key, setting on: `remember` with a new name, `remember` by an owner dataset's name, `add` with a new name, datasets `POST`. Each returns 403.
- Owner key, setting on: create and write succeed.

### Manual verification steps

1. Rebuild and start the team stack with the setting on.
2. Re-run the FR-0005 live script (scratch copy in the FR-0005 session; copy it into the repo first if this FR needs it as a fixture).
3. Confirm the reader's `remember` into a new dataset and into an owner dataset's name both return 403 and `GET /api/v1/datasets` as the owner shows no extra dataset.
4. Confirm the reader's recall still works.
5. Clear the setting, restart, and confirm the reader's create returns 200 again.

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| Which routes create datasets? | [unresolved] — proof phase lists them from code, then tests each. |
| List of user emails or user IDs? | Emails. They are known before the user exists in a fresh stack; IDs are not. |
| Should the gate apply to the default user's own writes through the UI? | No. The default user is the owner and is always listed. |
| Does the gate belong upstream as is, or as a role? | [unresolved] — raise it with upstream only after the fork has run it. |
| Is the 403 returned by the router, or does a wrapper turn it into a 500? | [unresolved] — proof phase. |

---

## References

- [FR-0005](FR-0005-cognee-mcp-dataset-ids-for-read-only-keys.md) — read-only keys; accepted-risk decision and the live evidence.
- [FR-0006](FR-0006-host-allowlist-and-ui-default-login-removal.md) — hardening; where open registration belongs.
- [FR-0007](archive/FR-0007-server-side-ingest-path-and-ignore-enforcement.md) — same pattern: an opt-in server setting with the default unchanged.
- `docs/guides/cognee-team-local-deployment.md` — "Read-only keys for MCP clients".
