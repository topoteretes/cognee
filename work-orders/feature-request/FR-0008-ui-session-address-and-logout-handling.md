---
name: FR-0008-ui-session-address-and-logout-handling
primary: cognee-frontend/src/app/api/local-signout/route.ts
tests: cognee-frontend/src/app/api/local-signout/__tests__/route.test.ts, cognee/tests/unit/deploy/test_team_deployment.py, cognee/tests/unit/deploy/test_cognee_team_checks.py
skills: cognee-server, cognee-permissions, cognee-docker
status: draft
priority: Low
sprint: Q4-October-2026
assignee: John Castano
completed_on:
completion_evidence:
workstream_action_item_ref:
---

# Feature Request: Make UI logout end the session and keep the UI on one browser address

**ID:** FR-0008
**Status:** Draft
**Priority:** Low
**Raised by:** John Castano
**Date:** 2026-10-07
**Target milestone:** Q4-2026
**Sprint:** Q4-October-2026
**Assignee:** John Castano

---

## Problem

Verification task V12 of [FR-0004](FR-0004-projectmeta-local-service-compose-launcher-and-runbook.md) (2026-10-07) found that the browser UI in the team deployment signs a person in but does not sign them out, and that it can send them to an address where sign-in fails. The UI is the published `cognee/cognee-ui` image; the defects are in `cognee-frontend`. Evidence is in the V12 row of FR-0004. Four defects:

1. **Logout does not end the session.** Confirmed by a human test and the API log: `POST /api/v1/auth/logout 200` at 16:06:32Z, then `GET /api/v1/users/me 200` at 16:06:37Z with no login between them; the dashboard opened without a password. Cause from the code: `cognee-frontend/src/app/api/local-signout/route.ts` calls the backend logout from the server, so the backend's delete-cookie header never reaches the browser, then clears a cookie named `fastapiusersauth`. The backend's session cookie is `auth_token` (`cognee/modules/users/authentication/default/default_transport.py`, `AUTH_TOKEN_COOKIE_NAME` unset). The token is a signed JWT with no server-side revocation, and its lifetime is the code default of 3600 s (`JWT_LIFETIME_SECONDS` unset in `get_client_auth_backend.py`). So after "Logout" the account stays open for up to an hour. The session cookie itself was not inspected in the browser.
2. **Logout sends the browser to `http://0.0.0.0:3000/local-login`.** The same route builds the redirect with `new URL("/local-login", request.url)`, and the standalone server runs with `HOSTNAME=0.0.0.0` (`cognee-frontend/Dockerfile:64`), so `request.url` carries that host.
3. **Sign-in fails at the `0.0.0.0` address.** The backend accepts the password (`POST /auth/login 200` at 15:55:07Z) but the next `GET /users/me` returns 401 (15:55:42Z). The cookie is `SameSite=Lax`, and a page at `0.0.0.0:3000` calling an API at `127.0.0.1:8000` is cross-site, so the browser does not keep it. The form reports a failed sign-in although the password was right.
4. **Sign-in secrets are generated per process.** `FASTAPI_USERS_JWT_SECRET` and two others are unset in the team stack, so `get_auth_secret` generates a random value at each start (`cognee/modules/users/authentication/get_auth_secret.py`; the API runs `gunicorn -w 1`, so there is no cross-worker mismatch). A restart invalidates every browser session. This partly hides defect 1 today.

Who is affected: anyone using the UI on a Mac that more than one person can use, or a browser profile that is shared or left open. The measurable cost: an account that appears signed out while still open for up to an hour. API keys, the MCP launcher and the CLI are not affected.

The pre-filled public default password in the sign-in form is a fifth finding from the same test. It is already covered by [FR-0006](FR-0006-host-allowlist-and-ui-default-login-removal.md) (item 4) and is not repeated here.

---

## Proposed Solution

Two phases, so the cheap protection does not wait for a UI image.

**Phase A: no UI image change.** Limit the exposure in the team deployment itself.
- Pin a short session lifetime in `distributed/deploy/team/docker-compose.yml` (`JWT_LIFETIME_SECONDS`, working value 900) and add it to the `cognee_team.py check` pins and the compose test.
- Tell users in the guide to use `http://127.0.0.1:3000` only, never `0.0.0.0` or `localhost`, to retype that address after Logout, and that Logout alone does not end a session.
- Decide about stable sign-in secrets (see Open Questions). Do not make them stable without the short lifetime, because the restart is currently what ends sessions.

**Phase B: fix `cognee-frontend` and publish an image.** In `local-signout/route.ts`:
- Forward the backend logout response's `Set-Cookie` header to the browser, so the cookie that is actually deleted is the one the backend set, whatever `AUTH_TOKEN_COOKIE_NAME` is.
- Redirect with the host the browser used (the `Host` or `x-forwarded-host` header), or with a relative `Location`, so logout lands on `127.0.0.1` and not `0.0.0.0`.
- Cover both with route tests.

Phase B changes a file in the fork that ships in an image the team does not build today. The team compose uses `cognee/cognee-ui:${COGNEE_UI_TAG:-latest}`. Using a fixed image means building and publishing a UI image from this fork under the same promotion rule as the API image (FR-0004 D-6). Whether that is worth the cost for a Low item is the first open question.

Server-side revocation of an issued token (a deny list keyed by token id) is a larger change in `cognee/modules/users/authentication/` and is out of scope; the short lifetime and the cookie fix are the proposed controls.

---

## User Stories

- As a **team member using the local UI**, I want **Logout to end my session** so that **the next person at my Mac cannot open my account**.
- As a **team member**, I want **Logout to land on a working sign-in page** so that **I do not retype my address or think my password is wrong**.
- As a **platform owner**, I want **the session lifetime pinned and checked** so that **a missed logout is a short exposure and a changed value is caught by `check`**.
- As a **cognee maintainer**, I want **the UI fixes as small, tested route changes** so that **they can be offered upstream**.

---

## Acceptance Criteria

- [ ] Phase A: `distributed/deploy/team/docker-compose.yml` sets `JWT_LIFETIME_SECONDS` and the running container shows it (`docker compose exec cognee printenv JWT_LIFETIME_SECONDS`).
- [ ] Phase A: `cognee_team.py check` reports a changed or missing `JWT_LIFETIME_SECONDS`, with a unit test for each, and `test_team_deployment.py` asserts the compose value.
- [ ] Phase A: the guide states the `127.0.0.1` rule, the retype-after-Logout step and that Logout alone does not end a session.
- [ ] Phase A: a manual test shows a session that was left open is rejected after the pinned lifetime (API log: `users/me 401`).
- [ ] Phase B: after Logout, a request to `/api/v1/users/me` from the same browser returns 401 (API log shows `logout 200` followed by `users/me 401`, not 200), and opening the dashboard asks for a password.
- [ ] Phase B: Logout redirects to the host the browser used (`http://127.0.0.1:3000/local-login`), not `0.0.0.0`.
- [ ] Phase B: route tests cover the `Set-Cookie` forwarding, a renamed cookie (`AUTH_TOKEN_COOKIE_NAME` set), a backend that is down, and the redirect host; they fail on the current code and pass after the change.
- [ ] Phase B: a UI image built from the fork is used by the team compose with the digest rule from FR-0004 D-6, or the item is closed as "not built" with the reason recorded.
- [ ] The decision on stable sign-in secrets is recorded, and if made, the secrets come from the keyring and are never printed (same pattern as `API_KEY_HASH_SALT`).
- [ ] FR-0004 V12 and the divergence register point to this FR; the guide matches the final behavior.
- [ ] `npm test` in `cognee-frontend`, `uv run pytest cognee/tests/unit/deploy`, `ruff check` and `ruff format` pass.

---

## Scope

### In scope

- The Phase A compose pin, `check` pin, tests and guide text.
- The logout route fixes (cookie and redirect) and their tests.
- A decision on stable `FASTAPI_USERS_*` secrets, with the keyring work if the answer is yes.
- A fork-built UI image, if the human chooses to build one.

### Out of scope

- The pre-filled default password and the server routes' `default_password` fallback ([FR-0006](FR-0006-host-allowlist-and-ui-default-login-removal.md)).
- Server-side token revocation, a deny list, or switching to server-side sessions.
- Host-header allowlist for the API and UI (FR-0006).
- Multi-user sign-in, roles, or tenants in the UI.
- API keys, the MCP launcher and the CLI.
- Changing the `SameSite=Lax` cookie policy.

---

## Affected Components

| File or module | Change type | Notes |
|----------------|-------------|-------|
| `cognee-frontend/src/app/api/local-signout/route.ts` | Modify | Forward the backend's `Set-Cookie`; redirect using the browser's host. Phase B. |
| `cognee-frontend/src/app/api/local-signout/__tests__/route.test.ts` | New | Route tests. Phase B. |
| `cognee-frontend/Dockerfile` | Verify | `HOSTNAME=0.0.0.0` (line 64) is why `request.url` carries `0.0.0.0`; do not change the bind address. |
| `cognee-frontend/src/modules/config/serverRuntimeConfig.ts` | Verify | Source of the server's backend URL; unchanged. |
| `cognee/modules/users/authentication/default/default_transport.py` | Verify | Cookie name, `SameSite=Lax`, no domain. Unchanged. |
| `cognee/modules/users/authentication/get_client_auth_backend.py` | Verify | `JWT_LIFETIME_SECONDS` default 3600. Unchanged. |
| `cognee/modules/users/authentication/get_auth_secret.py` | Verify | Per-process secret behavior. Unchanged. |
| `distributed/deploy/team/docker-compose.yml` | Modify | `JWT_LIFETIME_SECONDS`; the secrets pass-through if stable secrets are chosen; the UI image reference if a fork image is built. |
| `distributed/deploy/team/cognee_team.py` | Modify | Pin check; keyring generation of the secrets if chosen. |
| `cognee/tests/unit/deploy/test_team_deployment.py` | Modify | Assert the compose pin. |
| `cognee/tests/unit/deploy/test_cognee_team_checks.py` | Modify | Pin and missing-value cases. |
| `docs/guides/cognee-team-local-deployment.md` | Modify | Address rule, Logout caveat, lifetime. |
| `docs/divergence-register.md` | Modify | List this FR; tag each change. |
| `work-orders/feature-request/FR-0004-projectmeta-local-service-compose-launcher-and-runbook.md` | Modify | One-line pointer from V12. |

---

## Architecture Notes

- **Data flow.** Browser signs in directly against the API (`POST /api/v1/auth/login` with credentials), and the API sets `auth_token`. The UI server's logout route calls the API from the server, so the API's `Set-Cookie` stops at the UI server. The fix is to pass it on.
- **Shared network.** Since 2026-10-07 the UI container shares the API container's network (`network_mode: service:cognee`) so `http://127.0.0.1:8000` works for the browser and the UI's server routes. Phase A and B keep that.
- **New configuration.** `JWT_LIFETIME_SECONDS` in the team compose. If stable secrets are chosen, `FASTAPI_USERS_JWT_SECRET` (and the two others) pass through from the keyring at `up`, like `API_KEY_HASH_SALT`.
- **Public API.** No change to the API. The UI route's behavior changes.
- **Dependencies.** None added. A fork-built UI image is a new artifact to publish and pin.
- **ADR.** None. If the UI image is built from the fork, ADR-0027 may need a line in ProjectMeta; that is the human's call.
- **Performance.** A shorter lifetime means more sign-ins; no scaling effect.

---

## Security Considerations

- **Authentication and session state.** This is the feature. Today a logged-out session stays valid for up to an hour; the goal is to end it at logout and bound the exposure when logout is skipped.
- **Secrets.** If stable sign-in secrets are chosen, they are generated into the keyring, passed to the container at runtime, and never printed or written to a file. A stable secret lets sessions survive a restart, so it increases the cost of defect 1 until Phase B ships; do not make them stable first.
- **Input.** The redirect host comes from a request header. Use only a value that matches the host the server expects (loopback names), or a relative `Location`, so a forged `Host` header cannot make logout redirect off-site (open redirect).
- **Cookies.** Deleting a cookie needs the same name, path and domain it was set with. Forwarding the backend's own header avoids a name or domain mismatch.
- **Outbound requests.** None added; the route already calls the configured backend only.
- **Supply chain.** A fork-built UI image adds a build and publish step. It needs the same SBOM and one-approval rule as the API image (FR-0004 D-6).
- **File system.** None.
- **Residual risk.** A token issued before logout stays cryptographically valid until it expires, even after the cookie is gone; only server-side revocation closes that, and it is out of scope.

---

## Testing Requirements

### Unit tests

- `local-signout` route (Phase B): the backend's `Set-Cookie` header is present on the browser response; the response deletes the cookie named by the backend (default `auth_token`) and a renamed one.
- Route: a backend that is down or errors still returns a redirect and still clears the cookie.
- Route: the redirect `Location` uses the request's `Host` (`127.0.0.1:3000`), not `0.0.0.0`, and a forged `Host` is not followed off-site.
- `cognee_team.py check`: a wrong, missing or empty `JWT_LIFETIME_SECONDS` is reported by name (Phase A).
- `test_team_deployment.py`: the compose file pins `JWT_LIFETIME_SECONDS`.

### Integration tests

- On the team stack with the Phase B image: sign in at `127.0.0.1:3000`, click Logout, reopen the dashboard. Expect a sign-in page and an API log of `logout 200` then `users/me 401`.
- Phase A only: sign in, wait past the pinned lifetime, reload. Expect `users/me 401` and a sign-in page.

### Manual verification steps

1. Re-create the stack with `cognee_team.py up --with-ui`. Confirm `JWT_LIFETIME_SECONDS` in the container.
2. Sign in at `http://127.0.0.1:3000` with the keyring password (copied with `pbcopy`, not printed).
3. Click Logout. Note the address you land on.
4. Open `http://127.0.0.1:3000` again. Record whether the dashboard opens without a password.
5. Read the API log for the order of `auth/logout` and `users/me` and their status codes.
6. Sign in again, leave the tab for longer than the pinned lifetime, reload, and record the result.
7. Clear the clipboard with `pbcopy < /dev/null`.

---

## Open Questions

| Question | Best guess / status |
|----------|---------------------|
| Is a fork-built UI image worth it for a Low item? | Probably not on its own; Phase A bounds the exposure. Build it with the next UI change, or offer the route fix upstream. [unresolved] |
| Value for `JWT_LIFETIME_SECONDS`. | 900 s. Shorter means more sign-ins. [unresolved] |
| Make `FASTAPI_USERS_*` secrets stable? | Only together with Phase B, or with the short lifetime. [unresolved] |
| Should the sign-in page redirect `0.0.0.0` to `127.0.0.1`? | Not proposed; fixing the logout redirect removes the usual path there. [unresolved] |
| Is the browser cookie `HttpOnly` and is its expiry the JWT lifetime? | Likely, from fastapi-users defaults. Not inspected. [unresolved] |
| Are there other UI routes that build redirects from `request.url`? | [unresolved]; search `cognee-frontend/src/app` before the change. |
| Is the upstream `cognee-ui` image built from the same source as this fork's `cognee-frontend`? | Assumed (`.github/workflows/dockerhub-ui.yml`). [unresolved] |
| Upstream tagging. | Route fix `upstream-candidate`; team compose pins `proprietary`. [unresolved] |

---

## References

- [FR-0004](FR-0004-projectmeta-local-service-compose-launcher-and-runbook.md): verification task V12 and decision D-10 (amended 2026-10-07).
- [FR-0006](FR-0006-host-allowlist-and-ui-default-login-removal.md): pre-filled default password and the UI's literal default.
- [FR-0007](archive/FR-0007-server-side-ingest-path-and-ignore-enforcement.md): sibling hardening.
- `cognee-frontend/src/app/api/local-signout/route.ts`, `cognee-frontend/src/app/(auth)/local-login/partials/LocalSignInForm.tsx`, `cognee-frontend/Dockerfile`, `.github/workflows/dockerhub-ui.yml`.
- `cognee/modules/users/authentication/default/default_transport.py`, `get_client_auth_backend.py`, `get_auth_secret.py`.
- `distributed/deploy/team/docker-compose.yml`, `distributed/deploy/team/cognee_team.py`.
- OWASP Top 10: A01 Broken Access Control, A04 Insecure Design, A07 Identification and Authentication Failures; OWASP Session Management Cheat Sheet.
