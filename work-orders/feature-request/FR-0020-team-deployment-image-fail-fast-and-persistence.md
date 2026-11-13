---
name: FR-0020-team-deployment-image-fail-fast-and-persistence
primary: distributed/deploy/team/cognee_team.py
tests: cognee/tests/unit/deploy/test_team_deployment.py
skills:
status: draft
priority: Medium
sprint:
assignee:
completed_on:
completion_evidence:
workstream_action_item_ref:
---

# Feature Request: Require and persist the team deployment image

**ID:** FR-0020
**Status:** Draft
**Priority:** Medium
**Raised by:** John Castano
**Date:** 2026-11-12
**Target milestone:**
**Sprint:**
**Assignee:**

## Plain-language summary

The team deployment still has a fake image digest in its compose file. If nobody sets
`COGNEE_IMAGE`, Docker may try to pull an image that does not exist, and the helper script
overwrites `.env` without remembering the image the user chose. This work-order makes the image
an explicit requirement, lets `up` take `--image`, and saves the value so raw `docker compose`
commands keep working.

---

## Problem

`distributed/deploy/team/docker-compose.yml` uses a placeholder image reference:

```yaml
image: ${COGNEE_IMAGE:-ghcr.io/topoteretes/cognee@sha256:1111...}
```

The documentation says `COGNEE_IMAGE` is required, but the compose file silently falls back to a
digest that cannot exist. A raw `docker compose up` without the variable therefore produces a
confusing registry error instead of a clear setup error.

The helper script has the matching gap:

- `cognee_team.py up` has no `--image` option.
- `write_env_file` rewrites `.env` from an ordered key list that does not include
  `COGNEE_IMAGE`, so a manually added value is wiped.
- `compose_runtime_env` only injects keyring secrets; the image relies on the caller's exported
  environment.

The result is that the documented "required" setting is not enforced, is easy to lose, and makes
raw `docker compose` commands dependent on shell state.

---

## Proposed Solution

1. **Make the image explicit in compose.** Replace the fake default with
   `${COGNEE_IMAGE:?Set COGNEE_IMAGE to a built image tag or pinned digest; see docs/guides/cognee-team-local-deployment.md}`.
   Compose now fails before it contacts a registry.
2. **Add `up --image IMAGE`.** Resolve precedence as `--image` > `COGNEE_IMAGE` environment >
   existing generated `.env` > error. The error tells the user to build an image or pass
   `--image`.
3. **Persist the resolved image.** Add `COGNEE_IMAGE` to the generated `.env` (stable order), so
   raw `docker compose` commands and later `down` calls work without re-exporting the variable.
4. **Keep teardown unblocked.** If `down` cannot resolve an image from the environment or `.env`,
   inject a harmless placeholder into the compose runtime environment. `down` does not pull or
   start the service, so it should still be able to remove the stack.
5. **Update the guide.** Show `up --image cognee-team:dev`, explain the precedence, and keep the
   pinned-digest recommendation for production.

No automatic build and no automatic pull are added. Compose keeps its normal pull behavior when
the image is not present locally.

---

## User Stories

- As a **team operator**, I want a missing image to fail immediately with a clear message so that
  I do not chase a fake registry digest.
- As a **team operator**, I want `cognee-team up --image ...` to remember my choice so that later
  `docker compose` and `down` commands work without extra environment setup.
- As a **maintainer**, I want the compose file and the helper script to agree on the same
  required setting so that the documentation is true.

---

## Acceptance Criteria

- [ ] Running `docker compose -f distributed/deploy/team/docker-compose.yml config` without
      `COGNEE_IMAGE` fails with the explicit message; it never resolves to the placeholder
      digest.
- [ ] `cognee_team.py up --image cognee-team:dev` writes `COGNEE_IMAGE=cognee-team:dev` into the
      generated `.env`.
- [ ] Precedence is deterministic: `--image` beats the `COGNEE_IMAGE` environment variable, which
      beats an existing generated `.env` value.
- [ ] If no image is supplied by any source, `up` raises `TeamDeployError` before invoking
      `docker compose up`, with build and `--image` guidance.
- [ ] `cognee_team.py down` succeeds when `COGNEE_IMAGE` is absent from both the environment and
      `.env`; teardown is not blocked by image interpolation.
- [ ] `write_env_file` includes `COGNEE_IMAGE` and keeps the generated key order stable.
- [ ] Existing deployment tests and compose pin checks pass.
- [ ] The guide documents `--image`, precedence, the fail-fast behavior, and the pinned-digest
      recommendation.
- [ ] UI image handling (`COGNEE_UI_TAG`) is unchanged.
- [ ] No secret is written to `.env`; keyring-injected secrets remain runtime-only.

---

## Scope

### In scope

- Compose fail-fast image expression.
- `--image` option, precedence resolution, and `.env` persistence in `cognee_team.py`.
- A teardown fallback so `down` is not blocked by a missing image.
- Unit tests for resolution, persistence, and teardown behavior.
- Compose rendering test for the required image.
- Documentation updates.

### Out of scope

- Choosing or pinning a specific released digest as the default.
- Changing the UI image or `COGNEE_UI_TAG` behavior.
- Building images automatically.
- Pulling images from the helper script.
- Reworking keyring or secret injection.
- Adding health-check retries to `check`; `up` already waits for `/health`.

---

## Affected Components

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `distributed/deploy/team/docker-compose.yml` | Modify | Replace the placeholder digest with `${COGNEE_IMAGE:?...}`. |
| `distributed/deploy/team/cognee_team.py` | Modify | Add `--image`; resolve precedence; persist `COGNEE_IMAGE`; add the `down` fallback. |
| `cognee/tests/unit/deploy/test_team_deployment.py` | Modify | Assert the compose image is required and not a placeholder. |
| `cognee/tests/unit/deploy/test_cognee_team_checks.py` | Modify | Cover image resolution, `.env` persistence, and teardown fallback. |
| `docs/guides/cognee-team-local-deployment.md` | Modify | Document `--image`, precedence, fail-fast, and pinned digests. |

---

## Architecture Notes

- **Compose interpolation:** the team `.env` serves both as the service `env_file` and as
  compose's interpolation source. Persisting `COGNEE_IMAGE` there makes raw compose commands
  reproducible.
- **Resolution order:** `--image` > `COGNEE_IMAGE` environment > existing `.env` > error. The
  helper reads the existing `.env` before `write_env_file` overwrites it.
- **No new dependency.**
- **No new config key.** `COGNEE_IMAGE` already exists; this work-order makes it real.
- **CLI change:** `cognee_team.py up` gains `--image`; existing callers are unaffected.
- **No ADR needed.** This is a deployment correctness fix.

---

## Security Considerations

- **Supply chain:** an explicit tag or digest replaces an impossible placeholder. Production
  users should pass a pinned digest; the guide already recommends that.
- **No accidental network pull** from the helper script; compose retains its normal behavior.
- **Secrets:** `COGNEE_IMAGE` is not sensitive. Keyring-injected secrets must not be written to
  `.env`.
- **File permissions:** `.env` contains host paths and the image reference, not secrets. If the
  implementation finds secrets added later, write the file with restrictive permissions.

---

## Testing Requirements

### Unit tests

- `write_env_file` includes `COGNEE_IMAGE` and preserves the expected key order.
- Image resolution prefers `--image`, then the environment, then the generated `.env`.
- A missing image raises `TeamDeployError` before `run_compose` is called.
- `down` injects a fallback image when none is configured, and the compose call receives it.
- An existing `.env` value survives when no new value is supplied.

### Integration tests

- `docker compose config` fails without `COGNEE_IMAGE` and includes the guidance message.
- `docker compose config` succeeds with `COGNEE_IMAGE=cognee-team:dev`.
- `up --image` writes `.env` and starts the stack; `down` tears it down.
- After `up`, a raw `docker compose` command resolves the same image from `.env`.

### Manual verification steps

1. Unset `COGNEE_IMAGE` and run `docker compose -f distributed/deploy/team/docker-compose.yml config`;
   confirm the explicit error.
2. Run `cognee-team up --image cognee-team:dev`; confirm the stack starts and `/health` returns
   200.
3. Inspect `distributed/deploy/team/.env`; confirm `COGNEE_IMAGE=cognee-team:dev`.
4. Run a raw `docker compose` command without exporting the variable; confirm it resolves the
   persisted image.
5. Run `cognee-team down` with the variable unset; confirm the stack is removed.
6. Restore the previous `.env` and container state.

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| Should `up` default to `cognee/cognee:latest` for first-run convenience? | No. An explicit image or digest is reproducible; a default tag reintroduces drift. |
| Should `up` validate the image with `docker image inspect` before compose? | Optional. Compose already pulls or errors; add a clearer local-tag error only if the implementation finds the compose error confusing. |
| Should `--image` accept a digest? | Yes. Pass the value through unchanged. |
| Should `down` use the image from a running container instead of a fallback? | Not necessary. `down` does not start the service; a fixed placeholder is sufficient to satisfy interpolation. |
| Should `check` verify the image too? | No. `check` validates runtime policy over HTTP; image resolution belongs to `up`. |

---

## Implementation evidence (FR-0022, 2026-11-13)

Status stays `draft`: the first acceptance criterion needs Docker, which is unavailable.

Criteria met (evidence: `uv run pytest cognee/tests/unit/deploy -q` -> 96 passed; `ruff check` and
`ruff format --check` clean):

- Compose uses `${COGNEE_IMAGE:?...}` and the fake `sha256:1111...` digest is gone (static test).
- `up --image` persists `COGNEE_IMAGE` to `.env`; precedence is `--image` > environment > saved
  `.env`; `up` raises `TeamDeployError` before any state or Compose call when no image resolves.
- `down` and `check` (which uses `compose exec`) use `COGNEE_IMAGE=cognee-team:teardown-placeholder`
  only when no real image resolves, because Compose interpolates the required variable for every
  subcommand. `up` never uses the placeholder.
- `write_env_file` writes `COGNEE_IMAGE` second, in stable order; no secret is written to `.env`.
- Image values containing whitespace or control characters are rejected so they cannot add lines
  to `.env`.

Blocked: `docker compose -f distributed/deploy/team/docker-compose.yml config` without and with
`COGNEE_IMAGE` (no Docker here). Run it, record the result, then mark this FR implemented.

## References

- `work-orders/feature-request/archive/FR-0004-projectmeta-local-service-compose-launcher-and-runbook.md`
- `work-orders/feature-request/archive/FR-0007-server-side-ingest-path-and-ignore-enforcement.md`
- `distributed/deploy/team/docker-compose.yml`
- `distributed/deploy/team/cognee_team.py`
- `docs/guides/cognee-team-local-deployment.md`
- `cognee/tests/unit/deploy/test_team_deployment.py`
- `cognee/tests/unit/deploy/test_cognee_team_checks.py`
