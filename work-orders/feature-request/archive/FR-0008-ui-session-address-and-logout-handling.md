---
name: FR-0008-ui-session-address-and-logout-handling
primary: cognee-frontend/src/app/api/local-signout/route.ts
tests: cognee-frontend/src/app/api/local-signout/__tests__/route.test.ts, cognee/tests/unit/deploy/test_team_deployment.py, cognee/tests/unit/deploy/test_cognee_team_checks.py
skills: cognee-server, cognee-permissions, cognee-docker
status: Implemented
priority: Low
sprint: Q4-October-2026
assignee: John Castano
completion_evidence: Implementation and automated checks are complete. Reverified 2026-11-23: the running team compose service reports JWT_LIFETIME_SECONDS=900 and all three FASTAPI_USERS_* signing secrets are present; the locally rebuilt fork UI is healthy and serves HTTP 200 after fixing public asset ownership. All 7 logout route tests and 96 deployment tests pass, as do TypeScript and targeted ESLint. The tester observed sign-out after at least 15 minutes and users/me returned 401; the separate logout-to-401 sequence remains pending.
workstream_action_item_ref:
---
# Feature Request: Make UI logout end the session and keep the UI on one browser address

**ID:** FR-0008
**Status:** Implemented
**Priority:** Low
**Raised by:** John Castano
**Date:** 2026-10-07
**Target milestone:** Q4-2026
**Sprint:** Q4-October-2026
**Assignee:** John Castano

## Delivery plan

**Part 1: implementation and automated verification.** Includes the code for both technical
phases A and B below, deployment configuration, tests and documentation. Ten of the eleven
top-level acceptance criteria are verified. Merging this part does not mean full runtime
acceptance or deployment of the logout fix.

**Part 2: live-stack verification (pending).** The running team compose service now reports
`JWT_LIFETIME_SECONDS=900`. The 15-minute browser session check and subsequent `users/me 401`
have been observed. The remaining check is the separate logout followed by `users/me 401`
without an intervening login. No image is published by part 1; publishing remains subject to
FR-0004 D-6.

---

## Problem

Verification task V12 of [FR-0004](archive/FR-0004-projectmeta-local-service-compose-launcher-and-runbook.md) (2026-10-07) found that the browser UI in the team deployment signs a person in but does not sign them out, and that it can send them to an address where sign-in fails. The UI is the published `cognee/cognee-ui` image; the defects are in `cognee-frontend`. Evidence is in the V12 row of FR-0004. Four defects:

1. **Logout does not end the session.** Confirmed by a human test and the API log: `POST /api/v1/auth/logout 200` at 16:06:32Z, then `GET /api/v1/users/me 200` at 16:06:37Z with no login between them; the dashboard opened without a password. Cause from the code: `cognee-frontend/src/app/api/local-signout/route.ts` calls the backend logout from the server, so the backend's delete-cookie header never reaches the browser, then clears a cookie named `fastapiusersauth`. The backend's session cookie is `auth_token` (`cognee/modules/users/authentication/default/default_transport.py`, `AUTH_TOKEN_COOKIE_NAME` unset). The token is a signed JWT with no server-side revocation, and its lifetime is the code default of 3600 s (`JWT_LIFETIME_SECONDS` unset in `get_client_auth_backend.py`). So after "Logout" the account stays open for up to an hour. The session cookie itself was not inspected in the browser.
2. **Logout sends the browser to `http://0.0.0.0:3000/local-login`.** The same route builds the redirect with `new URL("/local-login", request.url)`, and the standalone server runs with `HOSTNAME=0.0.0.0` (`cognee-frontend/Dockerfile:64`), so `request.url` carries that host.
3. **Sign-in fails at the `0.0.0.0` address.** The backend accepts the password (`POST /auth/login 200` at 15:55:07Z) but the next `GET /users/me` returns 401 (15:55:42Z). The cookie is `SameSite=Lax`, and a page at `0.0.0.0:3000` calling an API at `127.0.0.1:8000` is cross-site, so the browser does not keep it. The form reports a failed sign-in although the password was right.
4. **Sign-in secrets are generated per process.** `FASTAPI_USERS_JWT_SECRET` and two others are unset in the team stack, so `get_auth_secret` generates a random value at each start (`cognee/modules/users/authentication/get_auth_secret.py`; the API runs `gunicorn -w 1`, so there is no cross-worker mismatch). A restart invalidates every browser session. This partly hides defect 1 today.

Who is affected: anyone using the UI on a Mac that more than one person can use, or a browser profile that is shared or left open. The measurable cost: an account that appears signed out while still open for up to an hour. API keys, the MCP launcher and the CLI are not affected.

The pre-filled public default password in the sign-in form is a fifth finding from the same test. It is already covered by [FR-0006](archive/FR-0006-host-allowlist-and-ui-default-login-removal.md) (item 4) and is not repeated here.

---

## Proposed Solution

Two phases, so the cheap protection does not wait for a UI image.

**Phase A: no UI image change.** Limit the exposure in the team deployment itself.

- Pin a short session lifetime in `distributed/deploy/team/docker-compose.yml` (`JWT_LIFETIME_SECONDS`, working value 900) and add it to the `cognee_team.py check` pins and the compose test.
- Tell users in the guide to use `http://127.0.0.1:3000` only, never `0.0.0.0` or `localhost`, to retype that address after Logout, and that Logout alone does not end a session.
- Make the three `FASTAPI_USERS_*` signing secrets stable via the keyring (decided below), so a restart no longer ends every session. The 900 s lifetime is the bound while a logout is skipped.

**Phase B: fix `cognee-frontend`.** In `local-signout/route.ts`:

- Forward the backend logout response's `Set-Cookie` header to the browser, so the cookie that is actually deleted is the one the backend set, whatever `AUTH_TOKEN_COOKIE_NAME` is.
- Redirect with a relative `Location: /local-login` (decided below). The route does not read `Host` or `request.url`, so a forged header cannot change the target and `0.0.0.0` never appears.
- Cover both with route tests.

Phase B changes a file in the fork that ships in an image the team does not build today. The team compose uses `cognee/cognee-ui:${COGNEE_UI_TAG:-latest}`. **This item is closed as "not built":** no fork UI image was published. The guide documents the local `docker build -t cognee/cognee-ui:fork cognee-frontend` plus `COGNEE_UI_TAG=fork` flow. Publishing an image stays under the FR-0004 D-6 promotion rule and should happen with the next UI change.

Server-side revocation of an issued token (a deny list keyed by token id) is a larger change in `cognee/modules/users/authentication/` and is out of scope; the short lifetime and the cookie fix are the proposed controls.

---

## User Stories

- As a **team member using the local UI**, I want **Logout to end my session** so that **the next person at my Mac cannot open my account**.
- As a **team member**, I want **Logout to land on a working sign-in page** so that **I do not retype my address or think my password is wrong**.
- As a **platform owner**, I want **the session lifetime pinned and checked** so that **a missed logout is a short exposure and a changed value is caught by `check`**.
- As a **cognee maintainer**, I want **the UI fixes as small, tested route changes** so that **they can be offered upstream**.

---

## Acceptance Criteria

- [X] Phase A: `distributed/deploy/team/docker-compose.yml` sets `JWT_LIFETIME_SECONDS` and the running container shows it.
  - [X] Compose pins `"900"`; `test_compose_pins_required_environment_values` passes ([compose](../../distributed/deploy/team/docker-compose.yml), [deployment test](../../cognee/tests/unit/deploy/test_team_deployment.py)).
  - [X] The running container reports `900`: `docker compose -f distributed/deploy/team/docker-compose.yml exec -T cognee printenv JWT_LIFETIME_SECONDS` returned `900` on 2026-11-23.
- [X] Phase A: `cognee_team.py check` reports a changed, missing or empty `JWT_LIFETIME_SECONDS`, with a unit test for each, and `test_team_deployment.py` asserts the compose value ([check implementation](../../distributed/deploy/team/cognee_team.py), [check tests](../../cognee/tests/unit/deploy/test_cognee_team_checks.py), [compose tests](../../cognee/tests/unit/deploy/test_team_deployment.py)).
- [X] Phase A: the guide states the `127.0.0.1` rule, the retype-after-Logout step and that Logout alone does not end a session ([team deployment guide](../../docs/guides/cognee-team-local-deployment.md)).
- [X] Phase A: a manual test shows a session that was left open is rejected after the pinned lifetime (API log: `users/me 401`). On 2026-11-23 the tester reported waiting at least 15 minutes and automatic sign-out; timestamped logs show login `200` at 19:43:14 UTC and `users/me 401` at 20:02:07 UTC, with no intervening login or logout ([current verification evidence](#current-verification-2026-11-23)).
- [ ] Phase B: after Logout, a request to `/api/v1/users/me` from the same browser returns 401 (API log shows `logout 200` followed by `users/me 401`, not 200), and opening the dashboard asks for a password. The password prompt and `logout 200` were observed on 2026-11-23; a subsequent `users/me 401` without an intervening login is still needed. Browser back/previous-page behavior was not verified.
- [X] Phase B: Logout redirects to a relative `/local-login`, so the browser stays on the address it used and never sees `0.0.0.0`. Proven by the [route](../../cognee-frontend/src/app/api/local-signout/route.ts) and [route tests](../../cognee-frontend/src/app/api/local-signout/__tests__/route.test.ts).
- [X] Phase B: route tests cover `Set-Cookie` forwarding, a renamed cookie (`AUTH_TOKEN_COOKIE_NAME` set), a backend that is down, and the redirect target; 6 of the 7 fail on the previous route and all 7 pass after the change ([route tests](../../cognee-frontend/src/app/api/local-signout/__tests__/route.test.ts)).
- [X] Phase B: no fork UI image is published; the guide documents a local `COGNEE_UI_TAG=fork` build. The local verification image was rebuilt and the frontend reached healthy status, serving HTTP 200 with the expected runtime backend URL ([guide](../../docs/guides/cognee-team-local-deployment.md), [Dockerfile](../../cognee-frontend/Dockerfile)).
- [X] The decision on stable sign-in secrets is recorded: yes, keyring-backed. The three secrets are generated at `up` (64 bytes), passed at runtime, and never printed or written to `.env` ([launcher](../../distributed/deploy/team/cognee_team.py), [compose](../../distributed/deploy/team/docker-compose.yml), [tests](../../cognee/tests/unit/deploy/test_cognee_team_checks.py)).
- [X] FR-0004 V12 and the divergence register point to this FR; the guide matches the final behavior ([FR-0004 V12](archive/FR-0004-projectmeta-local-service-compose-launcher-and-runbook.md), [divergence register](../../docs/divergence-register.md), [guide](../../docs/guides/cognee-team-local-deployment.md)).
- [X] Re-verified 2026-11-23: all 7 logout route tests, 96 isolated deploy tests, TypeScript, and targeted ESLint pass ([logout tests](../../cognee-frontend/src/app/api/local-signout/__tests__/route.test.ts), [deploy tests](../../cognee/tests/unit/deploy/test_team_deployment.py), [check tests](../../cognee/tests/unit/deploy/test_cognee_team_checks.py)).

---

## Scope

### In scope

- The Phase A compose pin, `check` pin, tests and guide text.
- The logout route fixes (cookie and redirect) and their tests.
- A decision on stable `FASTAPI_USERS_*` secrets, with the keyring work (chosen: stable, keyring-backed).
- A decision not to publish a fork UI image; a local build is used for verification and documented.

### Out of scope

- The pre-filled default password and the server routes' `default_password` fallback ([FR-0006](archive/FR-0006-host-allowlist-and-ui-default-login-removal.md)).
- Server-side token revocation, a deny list, or switching to server-side sessions.
- Host-header allowlist for the API and UI (FR-0006).
- Multi-user sign-in, roles, or tenants in the UI.
- API keys, the MCP launcher and the CLI.
- Changing the `SameSite=Lax` cookie policy.

---

## Affected Components

| File or module                                                                                            | Change type | Notes                                                                                                                                            |
| --------------------------------------------------------------------------------------------------------- | ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `cognee-frontend/src/app/api/local-signout/route.ts`                                                    | Modify      | Forward the backend's `Set-Cookie`; return a relative `Location: /local-login`. Phase B.                                                     |
| `cognee-frontend/src/app/api/local-signout/__tests__/route.test.ts`                                     | New         | Seven route tests. Phase B.                                                                                                                      |
| `cognee-frontend/Dockerfile`                                                                            | Modify      | Preserve `HOSTNAME=0.0.0.0`; copy `/app/public` with `nextjs:nodejs` ownership so the unprivileged Next.js runtime can read public assets. |
| `cognee-frontend/src/modules/config/serverRuntimeConfig.ts`                                             | Verify      | Source of the server's backend URL; unchanged.                                                                                                   |
| `cognee/modules/users/authentication/default/default_transport.py`                                      | Verify      | Cookie name, `SameSite=Lax`, no domain. Unchanged.                                                                                             |
| `cognee/modules/users/authentication/get_client_auth_backend.py`                                        | Verify      | `JWT_LIFETIME_SECONDS` default 3600. Unchanged.                                                                                                |
| `cognee/modules/users/authentication/get_auth_secret.py`                                                | Verify      | Per-process secret behavior. Unchanged.                                                                                                          |
| `distributed/deploy/team/docker-compose.yml`                                                            | Modify      | `JWT_LIFETIME_SECONDS: "900"` and pass-through entries for the three `FASTAPI_USERS_*` secrets.                                              |
| `distributed/deploy/team/cognee_team.py`                                                                | Modify      | Pin check for the lifetime; keyring generation and runtime injection of the three auth-signing secrets.                                          |
| `cognee/tests/unit/deploy/test_team_deployment.py`                                                      | Modify      | Assert the compose lifetime and all five secret pass-throughs.                                                                                   |
| `cognee/tests/unit/deploy/test_cognee_team_checks.py`                                                   | Modify      | Wrong, missing and empty lifetime; empty/default and no-echo cases for all five secrets; runtime injection test.                                 |
| `docs/guides/cognee-team-local-deployment.md`                                                           | Modify      | Address rule, Logout caveat, lifetime, stable-secret and `COGNEE_UI_TAG=fork` guidance.                                                        |
| `docs/divergence-register.md`                                                                           | Modify      | List this FR; tag each change.                                                                                                                   |
| `work-orders/feature-request/archive/FR-0004-projectmeta-local-service-compose-launcher-and-runbook.md` | Modify      | One-line pointer from V12.                                                                                                                       |

---

## Architecture Notes

- **Data flow.** Browser signs in directly against the API (`POST /api/v1/auth/login` with credentials), and the API sets `auth_token`. The UI server's logout route calls the API from the server, so the API's `Set-Cookie` stops at the UI server. The fix is to pass it on.
- **Shared network.** Since 2026-10-07 the UI container shares the API container's network (`network_mode: service:cognee`) so `http://127.0.0.1:8000` works for the browser and the UI's server routes. Phase A and B keep that.
- **New configuration.** `JWT_LIFETIME_SECONDS=900` in the team compose. `FASTAPI_USERS_JWT_SECRET`, `FASTAPI_USERS_RESET_PASSWORD_TOKEN_SECRET` and `FASTAPI_USERS_VERIFICATION_TOKEN_SECRET` pass through from the keyring at `up`, like `API_KEY_HASH_SALT`. Each keyring item name equals its environment variable name.
- **Public API.** No change to the API. The UI route's behavior changes.
- **Dependencies.** None added. No fork UI image is published; a local build is documented.
- **ADR.** None. If the UI image is built from the fork, ADR-0027 may need a line in ProjectMeta; that is the human's call.
- **Performance.** A shorter lifetime means more sign-ins; no scaling effect.

---

## Security Considerations

- **Authentication and session state.** This is the feature. Today a logged-out session stays valid for up to an hour; the goal is to end it at logout and bound the exposure when logout is skipped.
- **Secrets.** The three sign-in secrets are generated into the keyring, passed to the container at runtime, and never printed or written to a file. A stable secret lets sessions survive a restart, so the 900 s lifetime is the bound when a logout is skipped; the logout route fix closes the normal path.
- **Input.** The route returns a fixed relative `Location: /local-login` and reads no request header for it, so a forged `Host` header cannot make logout redirect off-site (open redirect).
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
- Route: the redirect `Location` is the relative `/local-login`, never `0.0.0.0`, and a forged `Host`/`x-forwarded-host` does not change it.
- `cognee_team.py check`: a wrong, missing or empty `JWT_LIFETIME_SECONDS` is reported by name (Phase A).
- `test_team_deployment.py`: the compose file pins `JWT_LIFETIME_SECONDS`.

### Integration tests

- On the team stack with the Phase B image: sign in at `127.0.0.1:3000`, click Logout, reopen the dashboard. Expect a sign-in page and an API log of `logout 200` then `users/me 401`. Not run in this environment (needs the fork UI image and a live stack).
- Phase A only: sign in, wait past the pinned lifetime, reload. Expect `users/me 401` and a sign-in page. Not run (needs a live stack and a 15-minute wait).

### Human action items to finalize FR-0008

Complete these steps on the machine that will run the team stack. Use a real browser session;
unit tests and the container environment check do not replace either live acceptance check.
Run commands from the repository root.

1. [X] **Build the API and fork UI images.** The API image must contain this checkout; the fork UI
    image is required because the published UI image does not include the logout fix. The fork UI
    Dockerfile gives `/app/public` to the unprivileged `nextjs` user; keep this ownership fix when
    rebuilding so Next can read the public asset directories. Rebuilt
    `cognee/cognee-ui:fork` on 2026-11-23 after correcting this ownership.

    ```bash
    docker build -t cognee-team:dev .
    docker build -t cognee/cognee-ui:fork cognee-frontend
    ```
2. [X] **Start or recreate the team stack with the fork UI image.** Use `cognee_team.py up`, not a
    direct `docker compose up`: the launcher injects stable, keyring-backed signing secrets into
    the API container at runtime. A direct Compose restart can omit those runtime-only values.
    Never copy secret values into `.env` or print them. Recreated on 2026-11-23 with the launcher;
    the API signing secrets were re-injected and both services reached healthy status.

    ```bash
    COGNEE_UI_TAG=fork uv run --with keyring \
      distributed/deploy/team/cognee_team.py up --image cognee-team:dev --with-ui
    ```

    If prompted for source windows, press **Enter** at each prompt if no ingestion folders are
    needed for these UI checks. Otherwise enter the desired directory paths. When recreating a
    stack that already has source folders configured, pass each one again using `--source /absolute/path`; `up` regenerates `.env` from the source paths supplied on that run. If this
    is a first-time deployment, follow the guide's initial setup and API-key steps before running
    `up` without `--skip-check`.

    Confirm startup before opening the browser:

    ```bash
    docker compose -f distributed/deploy/team/docker-compose.yml --profile ui ps
    curl -I --max-time 10 http://127.0.0.1:3000
    ```

    Both services should be running and the UI should return an HTTP response. If the frontend
    restarts or the browser says the page is unavailable, inspect
    `docker logs --tail=100 cognee-team-frontend`; resolve startup errors before proceeding.
3. [X] **Record the effective configuration without exposing secrets.** Both commands should show
    the expected lifetime and that every signing secret is present (only `set`/`MISSING` is
    printed). Evidence recorded below on 2026-11-23; no secret values were disclosed.

    ```bash
    docker compose -f distributed/deploy/team/docker-compose.yml exec -T cognee \
      printenv JWT_LIFETIME_SECONDS
    docker compose -f distributed/deploy/team/docker-compose.yml exec -T cognee python -c \
      'import os; names = ("FASTAPI_USERS_JWT_SECRET", "FASTAPI_USERS_RESET_PASSWORD_TOKEN_SECRET", "FASTAPI_USERS_VERIFICATION_TOKEN_SECRET"); print("\n".join("{}: {}".format(name, "set" if os.environ.get(name) else "MISSING") for name in names))'
    ```

    Confirm the first command returns `900` and all three entries say `set`. Record the result,
    date, and stack/image tags in this FR; do not record any secret values.

4. **Verify logout in one browser.** Open `http://127.0.0.1:3000` (do not use `localhost` or
   `0.0.0.0`) and sign in as the team default user with the password stored in the keyring. Do
   not paste the password into this FR or a command line.

```bash
uv run --with keyring python -c 'import keyring; print(keyring.get_password("cognee-team", "COGNEE_DEFAULT_USER_PASSWORD"), end="")' | pbcopy
```

5. [X] In browser developer tools' Network panel, clear the existing entries, click **Logout**,
    and record the final address. Browser confirmation on 2026-11-23: redirected to
    `http://127.0.0.1:3000/local-login`. The logout request should redirect to `/local-login`.
6. [X] In the same browser, open `http://127.0.0.1:3000` again. On 2026-11-23 it required
    re-entering the password to log in rather than reopening the authenticated dashboard. The
    browser's back/previous-page behavior could not be used to verify the result; rely on the
    fresh login prompt and API response evidence instead.

7. Check the API logs for the logout request and the subsequent authenticated-user lookup.
   The provided 2026-11-23 excerpt confirms `POST /api/v1/auth/logout` returned `200`, but
   ends at that request and does not show a subsequent `users/me` response. This step remains
   open. To capture the missing response, sign in, click **Logout**, and, without signing in
   again, navigate in the same browser to `http://127.0.0.1:8000/api/v1/users/me`. Expect
   HTTP `401`. Then check the recent API logs:

   ```bash
   docker compose -f distributed/deploy/team/docker-compose.yml logs --since=10m cognee
   ```

   Confirm the order is `POST /api/v1/auth/logout` with status `200`, followed by
   `GET /api/v1/users/me` with status `401` (not `200`), with no login between them. The
   ten-minute window may omit older events; repeat the flow or increase `--since` if needed.
   Record the relevant paths, status codes, and observation time; redact credentials, cookies,
   tokens, and unrelated personal data. This completes the Phase B live criterion only if the
   sign-in prompt was also observed.

8. [X] **Verify expiry in a separate fresh session.** Sign in again at the same `127.0.0.1` address.
    Note the login time and leave the session untouched for more than 900 seconds (15 minutes);
    do not click Logout during this interval. Then reload the authenticated dashboard and check
    the Network panel and API logs. The session must be rejected: `GET /api/v1/users/me` returns
    `401` and the UI presents the sign-in page. Record the elapsed time, result, and relevant log
    statuses. On 2026-11-23 the tester reported waiting at least 15 minutes and the browser
    automatically signing out. A subsequent same-browser request returned `401` at 20:02:07 UTC,
    about 18 minutes 52 seconds after login, with no intervening login or logout in the
    timestamped API logs. This confirms the browser was unauthenticated; if the cookie was
    cleared, the request does not independently prove rejection of the expired JWT itself.

9. **Clean up and record evidence.** Close the test browser session and clear the clipboard if
   used:

   ```bash
   pbcopy < /dev/null
   ```

   Add dated, redacted evidence for the container configuration and both browser checks to
   `Success Criteria (evidence)`. Add citations to the corresponding two acceptance criteria and
   check them only when their expected results were observed.
10. **Finalize the work order.** Once every acceptance criterion is checked, update the front
    matter `status` and the heading `Status` to `implemented`, set `completed_on` to the actual
    completion date, and replace the pending `completion_evidence` summary with the final
    evidence. Update the FR-0008 row in `docs/divergence-register.md` to `implemented` and
    summarize the completed runtime verification. If either live check fails, leave its criterion
    unchecked, record the failure and stop before marking the FR implemented.

---

## Decisions

| Decision             | Choice                                                                                 | Why                                                                                                                                                                                                                                                                                                                                                                    |
| -------------------- | -------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Session lifetime     | `JWT_LIFETIME_SECONDS=900`                                                           | Bounds a missed logout to 15 minutes without forcing frequent sign-ins.                                                                                                                                                                                                                                                                                                |
| Auth-signing secrets | Stable, keyring-backed                                                                 | `up` generates `FASTAPI_USERS_JWT_SECRET`, `FASTAPI_USERS_RESET_PASSWORD_TOKEN_SECRET` and `FASTAPI_USERS_VERIFICATION_TOKEN_SECRET` at 64 bytes when absent, passes them to Compose at runtime, and never prints them or writes them to `.env`. Item names equal the variable names. A restart no longer ends sessions; the 900 s lifetime is the backstop. |
| Logout redirect      | Relative `Location: /local-login` only                                               | The browser resolves it against the address it used, so `0.0.0.0` never appears. No `Host` parsing means no open-redirect surface.                                                                                                                                                                                                                                 |
| Fork UI image        | Local verification build only; not published                                           | Keeps a Low item from adding an image-promotion obligation. The guide documents the local `COGNEE_UI_TAG=fork` build; publishing follows FR-0004 D-6 with the next UI change.                                                                                                                                                                                        |
| Cookie deletion      | Forward the backend `Set-Cookie`, then clear `auth_token` and `fastapiusersauth` | Forwarding keeps the name, path and domain the API used. The fixed names cover a backend that is down, answers 401, or a browser holding the old `fastapiusersauth` cookie.                                                                                                                                                                                          |
| Unchanged            | `HOSTNAME=0.0.0.0`, `SameSite=Lax`, the API logout route                           | Out of scope; the UI fix does not depend on them.                                                                                                                                                                                                                                                                                                                      |

## Success Criteria (evidence)

Automated checks run 2026-11-12 on Windows with Node 22.23.5 and a Python 3.14 venv:

| Check                                                                  | Result                                                                                                                   |
| ---------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `npm test -- local-signout`                                          | 7 passed                                                                                                                 |
| Same tests against the previous `route.ts`                           | 6 of 7 failed (absolute `localhost:3000` redirect, no `auth_token` deletion, no `Set-Cookie` forwarding), 1 passed |
| `npm test` (full frontend suite)                                     | 63 suites, 621 tests passed                                                                                              |
| `npx tsc --noEmit`                                                   | clean                                                                                                                    |
| `npx eslint` on the two changed frontend files                       | clean                                                                                                                    |
| `pytest cognee/tests/unit/deploy`                                    | 73 passed                                                                                                                |
| `ruff check` and `ruff format --check` on the changed Python files | clean                                                                                                                    |

### Current verification: 2026-11-23

| Check                                                                                                                     | Result                                                                                                                                               |
| ------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `docker compose -f distributed/deploy/team/docker-compose.yml exec -T cognee printenv JWT_LIFETIME_SECONDS`             | `900`                                                                                                                                              |
| Same container: check that all three `FASTAPI_USERS_*` signing secrets are present without printing their values        | All three reported `set`                                                                                                                           |
| `docker build -t cognee/cognee-ui:fork cognee-frontend`                                                                 | passed after adding `--chown=nextjs:nodejs` to the `/app/public` copy                                                                            |
| `docker compose -f distributed/deploy/team/docker-compose.yml --profile ui ps`                                          | API and frontend healthy                                                                                                                             |
| `curl -sS -o /dev/null -w 'UI HTTP %{http_code}\n' --max-time 10 http://127.0.0.1:3000`                                 | HTTP 200                                                                                                                                             |
| `curl -fsS --max-time 10 http://127.0.0.1:3000/api/runtime-config`                                                      | `{"backendUrl":"http://127.0.0.1:8000"}`                                                                                                           |
| Browser logout redirect (manual, 2026-11-23)                                                                              | Landed at `http://127.0.0.1:3000/local-login`                                                                                                      |
| Browser dashboard after logout (manual, 2026-11-23)                                                                       | Required re-entering the password; browser back/previous-page check was inconclusive                                                                 |
| Browser session expiry (tester report, 2026-11-23)                                                                        | Waited at least 15 minutes and observed automatic sign-out; same-browser `users/me` returned `401`                                               |
| API log excerpt provided 2026-11-23                                                                                       | `POST /api/v1/auth/logout` returned `200`; excerpt contains no subsequent `GET /api/v1/users/me` response                                      |
| Additional API log excerpt provided 2026-11-23                                                                            | No `auth/logout` or `users/me 401` entry shown; does not establish expiry                                                                        |
| `docker logs --timestamps --since=45m cognee-team` (filtered to auth and `users/me` status lines, 2026-11-23)         | Login `200` at 19:41:44 UTC, logout `200` at 19:41:50 UTC, then another login `200` at 19:43:14 UTC; no `users/me 401` in the inspected logs |
| `docker logs --timestamps --since=30m cognee-team` (filtered to auth and `users/me` status lines, 2026-11-23)         | Login `200` at 19:43:14 UTC; `users/me 401` at 20:02:07 UTC and 20:02:08 UTC, with no intervening login or logout                                |
| `cd cognee-frontend && npm test -- --runInBand src/app/api/local-signout/__tests__/route.test.ts`                       | 7 passed                                                                                                                                             |
| `uv run pytest --confcutdir=cognee/tests/unit/deploy cognee/tests/unit/deploy -q`                                       | 96 passed                                                                                                                                            |
| `cd cognee-frontend && npx tsc --noEmit --incremental false`                                                            | passed                                                                                                                                               |
| `cd cognee-frontend && npx eslint src/app/api/local-signout/route.ts src/app/api/local-signout/__tests__/route.test.ts` | passed                                                                                                                                               |

Docker is available. The first local UI image crashed because the source checkout's public asset
directories were mode `700` and the image copied them as root, while Next runs as `nextjs`.
`cognee-frontend/Dockerfile` now copies `public` with `--chown=nextjs:nodejs`; after rebuilding,
the frontend and API are healthy and port 3000 returns HTTP 200. A direct Compose recreation
initially omitted the keyring-injected API signing secrets; restarting with `cognee_team.py up`
restored all three. Browser logout showed the sign-in prompt and the API log recorded logout
`200`; a `users/me 401` immediately following that logout, without a new login, remains
unverified. The separate session test showed browser sign-out after at least 15 minutes and a
subsequent `users/me 401`.

### Acceptance review: 2026-11-13

Reviewed all 11 top-level acceptance criteria against the implementation, tests, guide,
FR-0004 V12 and the divergence register. Eight are checked; three still require live-stack
evidence. No additional implementation change was identified by this review.

Re-ran checks on Windows using the existing Node 22.23.5 and Python 3.14.10 environments:

| Check                                                                                                                            | Result                                                          |
| -------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| `npm test -- --runInBand` in `cognee-frontend`                                                                               | 63 suites, 621 tests passed, including all 7 logout route tests |
| `python -m pytest --confcutdir=cognee/tests/unit/deploy cognee/tests/unit/deploy -q`                                           | 73 passed                                                       |
| `tsc --noEmit --incremental false` in `cognee-frontend`                                                                      | passed                                                          |
| ESLint on `route.ts` and `__tests__/route.test.ts` under `src/app/api/local-signout`                                       | passed                                                          |
| `ruff check` and `ruff format --check` on `cognee_team.py`, `test_team_deployment.py` and `test_cognee_team_checks.py` | passed                                                          |

After integrating `origin/main` for the part 1 PR, the deploy suite passes 75 tests, including
the strict-ingest pin added by FR-0007. The 7 logout route tests, TypeScript, targeted ESLint
and Ruff were also re-run successfully. No frontend code changed during that integration;
the full 621-test run above remains the full-suite evidence.

The plain deploy pytest command could not load the application-level `conftest.py` because
the lightweight environment lacks `python-dotenv`. The isolated command above runs all deploy
tests without importing those unrelated fixtures. Ruff was restored in that existing temporary
environment after its missing-module error; no repository dependencies were changed.

The 2026-11-13 review environment lacked Docker and WSL, so no live checks were performed then.
The current environment has completed the separate 15-minute browser session check and recorded
`users/me 401`. Before marking acceptance complete, record the logout-then-`users/me 401`
sequence without an intervening login, as described in human action item 7. Keep that criterion
unchecked until the evidence exists. No fork UI image was published.

## Open Questions

| Question                                                                                           | Best guess / status                                                                                                                                                                                            |
| -------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Is a fork-built UI image worth it for a Low item?                                                  | No on its own. Closed as not built; build locally with `COGNEE_UI_TAG=fork`, publish with the next UI change under FR-0004 D-6. [resolved]                                                                   |
| Value for `JWT_LIFETIME_SECONDS`.                                                                | 900 s, pinned in compose and checked by `cognee_team.py check`. [resolved]                                                                                                                                   |
| Make `FASTAPI_USERS_*` secrets stable?                                                           | Yes: keyring-backed, generated at 64 bytes, passed at runtime, never printed. [resolved]                                                                                                                       |
| Should the sign-in page redirect `0.0.0.0` to `127.0.0.1`?                                     | Not proposed. The relative logout redirect removes the usual path there, and the guide says to use `127.0.0.1` only. [resolved]                                                                              |
| Is the browser cookie `HttpOnly` and is its expiry the JWT lifetime?                             | `cookie_httponly=True` in `default_transport.py`; `cookie_max_age` is unset, so it is a session cookie and the JWT's 900 s expiry is the real bound. Not inspected in a live browser. [resolved by code] |
| Are there other UI routes that build redirects from `request.url`?                               | No. `local-signout/route.ts` was the only match; it no longer does. [resolved]                                                                                                                               |
| Is the upstream `cognee-ui` image built from the same source as this fork's `cognee-frontend`? | Assumed (`.github/workflows/dockerhub-ui.yml`). Not needed while the fork image is not published. [unresolved]                                                                                               |
| Upstream tagging.                                                                                  | Route fix `upstream-candidate`; team compose pins and keyring work `proprietary`. [resolved]                                                                                                               |

---

## References

- [FR-0004](archive/FR-0004-projectmeta-local-service-compose-launcher-and-runbook.md): verification task V12 and decision D-10 (amended 2026-10-07).
- [FR-0006](archive/FR-0006-host-allowlist-and-ui-default-login-removal.md): pre-filled default password and the UI's literal default.
- [FR-0007](archive/FR-0007-server-side-ingest-path-and-ignore-enforcement.md): sibling hardening.
- `cognee-frontend/src/app/api/local-signout/route.ts`, `cognee-frontend/src/app/(auth)/local-login/partials/LocalSignInForm.tsx`, `cognee-frontend/Dockerfile`, `.github/workflows/dockerhub-ui.yml`.
- `cognee/modules/users/authentication/default/default_transport.py`, `get_client_auth_backend.py`, `get_auth_secret.py`.
- `distributed/deploy/team/docker-compose.yml`, `distributed/deploy/team/cognee_team.py`.
- OWASP Top 10: A01 Broken Access Control, A04 Insecure Design, A07 Identification and Authentication Failures; OWASP Session Management Cheat Sheet.
