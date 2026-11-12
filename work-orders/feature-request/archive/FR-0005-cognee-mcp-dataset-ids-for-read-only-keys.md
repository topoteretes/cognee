---
name: FR-0005-cognee-mcp-dataset-ids-for-read-only-keys
primary: cognee-mcp/src/cognee_client.py
tests: cognee-mcp/tests/test_cognee_client_dataset_ids.py
skills: cognee-permissions, cognee-recall
status: implemented
priority: High
sprint: Q4-October-2026
assignee: John Castano
completed_on: 2026-10-07
completion_evidence: Live reader-user run on the team stack 2026-10-07 plus 10 unit tests; see Success Criteria
workstream_action_item_ref:
---

# Feature Request: Let `cognee-mcp` work with read-only API keys by sending dataset IDs

**ID:** FR-0005
**Status:** Implemented
**Priority:** High
**Raised by:** John Castano
**Date:** 2026-10-06
**Target milestone:** Q4-2026
**Assignee:** John Castano

## Problem

The team deployment (FR-0004) wants one write key for the human and read-only keys for every MCP
client, so no client can call `forget` or `remember`. Cognee's permission model supports this:
a second user granted `read` on the owner's datasets. `cognee-mcp` does not.

- A `recall` with no `datasets` makes `cognee-mcp` list the readable datasets and send them back
  **by name** (`cognee-mcp/src/cognee_client.py:845-853`; `search` does the same at `:348-360`).
- The server resolves names only among datasets the caller **owns**, and read paths raise
  `DatasetNotFoundError` for any other name (`cognee/modules/data/methods/get_dataset_ids.py:27-41`).
- So a read-only user's plain recall fails on every shared dataset.

## Proposed Solution

1. In API mode, when `cognee-mcp` fills datasets from `list_datasets()`, send their IDs in the
   `dataset_ids` field, not names in `datasets`. `/api/v1/recall` accepts `dataset_ids:
   list[UUID]` (`cognee/api/v1/recall/routers/get_recall_router.py:46`); UUIDs sent as strings in
   `datasets` would still be treated as names (`get_dataset_ids.py:23-27`). Confirm the same
   field on `/api/v1/search`.
2. When a caller passes dataset names explicitly, resolve them against `list_datasets()` and send
   the matching IDs, so shared datasets resolve by name for read-only users.
3. Document the read-only client setup in `docs/guides/cognee-team-local-deployment.md`: create
   a reader user, grant `read` on each dataset, mint its key into the keyring item
   `COGNEE_API_KEY`. Datasets with sensitive sets can be left ungranted.
4. Decide whether a read-only user can create datasets of its own through `remember`. If yes,
   record it as an accepted risk, or block it in a follow-up.

## Acceptance Criteria

- [x] A reader user with `read` grants recalls from the owner's datasets through `cognee-mcp`
      with no `datasets` argument and with explicit names.
- [x] The same reader gets 403 on `forget` and on `remember` into an owner dataset.
- [x] Owner-key behavior is unchanged.
- [x] Unit tests cover ID substitution and name-to-ID resolution with a mocked API.
- [x] Tagged `upstream-candidate` in the divergence register.
- [x] Open point 4 decided: a reader may create datasets of its own. Recorded as an accepted risk.

## Success Criteria (evidence)

Live run, 2026-10-07, against the team stack (`127.0.0.1:8000`, auth required). Setup: the owner
seeded dataset `fr0005_probe` (one document); a throwaway reader was registered, given `read` on
that dataset only, and a temporary key minted (deleted at the end). Recall used `CHUNKS`, which
makes no LLM call.

| Check | Result |
| ----- | ------ |
| Reader sees datasets before the grant | `[]` |
| Reader sees datasets after the grant | `['fr0005_probe']` |
| Old behaviour: raw `POST /api/v1/recall` with the dataset name, reader key | **404** (the defect) |
| `cognee-mcp` client `recall`, no `datasets`, reader key | OK, 1 result |
| `cognee-mcp` client `recall`, `datasets=["fr0005_probe"]`, reader key | OK, 1 result |
| `cognee-mcp` client `search`, no `datasets`, reader key | OK, 1 result |
| Owner key, `recall` with no datasets and with the name | OK, 1 result each |
| Reader `forget` by `dataset_id` | **403** |
| Reader `forget` by name | 404 (names resolve among the reader's own datasets; nothing is deleted) |
| Reader `remember` into the owner dataset by `datasetId` | **403** |
| Reader `remember` by the owner dataset's name | 200, but it created a separate reader-owned dataset. The owner's dataset still holds exactly 1 item (checked afterwards). |
| Reader `remember` into a new dataset name | 200 (decision 4) |

Unit tests: `cognee-mcp/tests/test_cognee_client_dataset_ids.py` (10 tests) cover no-dataset
fallback to IDs, name-to-ID for `recall` and `search`, an unknown name falling back to names,
duplicate names, one name owned and shared, session-only recall left unscoped, nothing visible,
and a dataset with no `id`. Full `cognee-mcp` suite: 195 passed. `ruff check` and `ruff format`
clean.

Divergence register: `docs/divergence-register.md` tags FR-0005 `upstream-candidate`.

Guide: "Read-only keys for MCP clients" in `docs/guides/cognee-team-local-deployment.md`.

## Decisions

- **Unknown names fall back to names.** The server ignores `datasets` when `dataset_ids` is
  present, so mixing would silently drop an unknown name. The client sends IDs only when every
  name resolves.
- **Same name in two readable datasets:** a recall by that name searches both.
- **Reader-created datasets: accepted risk.** A reader can write to datasets it owns. It cannot
  touch the owner's. Blocking it needs a server-side change (out of scope here); tracked in
  [FR-0009](FR-0009-restrict-dataset-creation-for-read-only-users.md).

## Observations outside this FR

- `POST /api/v1/auth/register` created the reader (201) with no owner credential. Registration
  is open to anyone who can reach the port. Not tested for this FR beyond that call; a candidate
  for FR-0006's hardening scope.
- After the live run the stack held no earlier datasets (`team_docs` etc. absent); cause not
  investigated.
- Test leftovers: reader user `76f6e96f-3969-482c-b194-9c90637e432b` and two reader-owned
  datasets (`fr0005_probe`, `reader_own_probe`) remain; the owner's `fr0005_probe` also remains.

## Out of Scope

- Server-side changes to name resolution.
- Host-header allowlist (FR-0006).
