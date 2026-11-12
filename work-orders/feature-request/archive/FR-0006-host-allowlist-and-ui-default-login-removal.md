---
name: FR-0006-host-allowlist-and-ui-default-login-removal
primary: cognee/api/client.py
tests: cognee/tests/unit/api/test_trusted_hosts.py
skills: cognee-server, cognee-permissions
status: implemented
priority: High
sprint: Q4-October-2026
assignee: John Castano
completed_on: 2026-10-07
completion_evidence: Live run on the team stack and a local replay of the root compose CI steps (see Success Criteria); 23 API, 19 UI and 52 deploy tests; limits listed under Not covered.
workstream_action_item_ref:
---

# Feature Request: Host-header allowlist for the API and UI, and remove the UI's literal default password

**ID:** FR-0006
**Status:** Implemented
**Priority:** High
**Raised by:** John Castano
**Date:** 2026-10-06
**Target milestone:** Q4-2026
**Assignee:** John Castano

## Problem

A loopback bind does not stop a web page from reaching a local service. With DNS rebinding, a
page the user visits can make the browser send same-origin requests to `127.0.0.1`.

- The FastAPI app has no Host-header check (`cognee/api/client.py` adds CORS middleware only,
  lines 219-235).
- The UI's server-side routes log in as the superuser default user when the browser sends no
  credentials, and fall back to the literal `default_password` when `DEFAULT_USER_PASSWORD` is
  unset (`cognee-frontend/src/app/api/visualize/route.ts:19-44`;
  `cognee-frontend/src/app/api/schema/inventory/route.ts`,
  `schema/provenance/route.ts`, `schema-provenance/route.ts`).
- The sign-in form pre-fills `default_password`
  (`cognee-frontend/src/app/(auth)/local-login/partials/LocalSignInForm.tsx:14`).

FR-0004 mitigates this by configuration (mandatory API key; no password in the UI container).
This FR fixes it in code.

## Proposed Solution

1. API: add `TrustedHostMiddleware` driven by a new setting `ALLOWED_HOSTS` (comma-separated).
   Default to `localhost,127.0.0.1,[::1]` plus the service name used inside Compose, so existing
   local setups keep working. `*` restores today's behavior.
2. UI: reject requests whose `Host` is not in the same allowlist in the Next.js server routes
   (middleware).
3. UI: remove the literal `default_password` fallback from every server route. Only an explicit
   `DEFAULT_USER_PASSWORD` enables the server-side default-user login.
4. UI: stop pre-filling the sign-in form with `default_password`.
5. Document `ALLOWED_HOSTS` in `.env.template` and the team guide.

## Acceptance Criteria

- [x] A request to the API with `Host: evil.example` gets 400; `Host: 127.0.0.1:<port>` works.
- [x] The same holds for the UI's server routes.
- [x] With `DEFAULT_USER_PASSWORD` unset, no UI route attempts a default-user login.
- [x] The root `docker-compose.yml` stack and its CI job still pass. GitHub Actions is disabled on this fork, so the CI job cannot run. The steps that do not need an LLM were replayed locally against the root stack (see Success Criteria). The LLM-dependent steps and the MCP service were not run (see Not covered).
- [x] Unit tests for the middleware; frontend lint passes.
- [x] Tagged `upstream-candidate` in the divergence register. Offering it upstream as a hardening PR is a human step and is not done (see Not covered).

## Out of Scope

- Read-only client keys (FR-0005).
- CSRF tokens on state-changing routes (the mandatory API key already blocks cross-site writes).

## Success Criteria (evidence)

Live run 2026-10-07, team stack rebuilt from this branch (`cognee-team:fr0006`, `cognee/cognee-ui:fr0006`), started with `cognee_team.py up --with-ui`. Status codes only; no key or password was printed.

| Check | Result |
| ----- | ------ |
| API container `ALLOWED_HOSTS` | `localhost,127.0.0.1,[::1],cognee` |
| API `GET /health`, `Host: evil.example` | 400 `Invalid host header` |
| API `GET /health`, `Host` 127.0.0.1:8000 / localhost:8000 / [::1]:8000 / cognee:8000 | 200 each |
| API `Host: 127.0.0.1.evil.example` | 400 |
| API `POST /api/v1/auth/login`, `Host: evil.example` | 400 (API log shows it from the Docker gateway, not the UI) |
| UI `/`, `/api/visualize`, `/api/schema/inventory`, `Host: evil.example` | 400 `Invalid host header` each |
| UI `/`, `Host` 127.0.0.1:3000 / localhost:3000 | 200 each |
| UI `/api/visualize` with no credentials, `DEFAULT_USER_PASSWORD` unset in the UI container | 401 from the API; the API log shows `GET /api/v1/visualize` with no login before it |
| Served sign-in page JS (14 chunks) | contains the form, contains no `default_password` |
| `cognee_team.py check` with the new `ALLOWED_HOSTS` pin | exit 0 |
| cognee MCP `recall` through the new stack | 1 result from `fr0005_probe` |

Tests:

- `cognee/tests/unit/api/test_trusted_hosts.py`: 23 passed (defaults, port stripping, IPv6, look-alike hosts, `*.suffix`, `*`, env var, WebSocket refused, app registers the middleware).
- `cognee-frontend`: 19 new tests (`hostAllowlist.test.ts`, `defaultUserLogin.test.ts`: all four routes make no login when the password is unset, send no `default_password`, log in with the configured one, skip login when the browser sent credentials; middleware 400 and 200). Full suite 614 passed; `eslint` and `tsc --noEmit` clean.
- `cognee/tests/unit/deploy`: 52 passed (compose and `check` pin `ALLOWED_HOSTS`).
- `ruff check` and `ruff format` clean on the changed Python files.

## Decisions

- Own middleware, not Starlette's `TrustedHostMiddleware`. Starlette splits the header on the first `:`, so `[::1]:8000` becomes `[` and never matches. `cognee/api/trusted_hosts.py` parses the port correctly and also closes WebSockets before accept.
- The UI shares the variable and the defaults with the API, so one setting covers both.
- The default list is stricter than before. A deployment reached by another host name (proxy, LAN name, cloud URL) gets 400 until it sets `ALLOWED_HOSTS` or `*`. Recorded in the divergence register for the upstream offer.
- `cognee/tests/conftest.py` sets `ALLOWED_HOSTS` with `testserver` added, because Starlette's `TestClient` sends that Host.

## Root compose stack (local replay of the CI steps, 2026-10-07)

GitHub Actions is disabled on this fork, so `.github/workflows/docker_compose.yml` cannot run. Its steps were replayed by hand against the root `docker-compose.yml` (`cognee` and `frontend --profile ui`, image built from this branch, `ENV=dev`, `DEFAULT_USER_PASSWORD=ci-default-user-password`, `ALLOWED_HOSTS` unset so the defaults applied). The developer's own `.env` was moved aside for the run and put back afterwards, because it points the container at host paths and makes the server fail with `PermissionError: /Users`; CI writes its own minimal `.env`.

| Check (CI step it mirrors) | Result |
| -------------------------- | ------ |
| Image contains `cognee/api/trusted_hosts.py` | yes |
| `GET http://localhost:8000/health` (wait for server health) | 200 |
| Default-user login with `DEFAULT_USER_PASSWORD` (verify round-trip, step 1) | 200 and a token |
| `GET /api/v1/datasets` with the token | 200 |
| `POST /api/v1/add` of the CI fact, `Host: localhost` | 200 `PipelineRunCompleted`; dataset `compose_smoke` then listed |
| The same `POST /api/v1/add`, `Host: evil.example` | 400 `Invalid host header` |
| `Host: evil.example` on `/health` and on `POST /auth/login` | 400 and 400 |
| `Host: cognee:8000` (the Compose service name) | 200 |
| Root UI `GET localhost:3000/` | 200 |
| Root UI `Host: evil.example` on `/` and `/api/visualize` | 400 and 400 |
| Root `frontend` container has `DEFAULT_USER_PASSWORD` | yes (the root file passes it through, so its default-user login keeps working) |

One thing to know: the first login attempt, made seconds after `/health` turned green, returned 400. The same request a minute later returned 200. The log shows the server sets the default user's password once at start-up, so this looks like a start-up race and not the Host check (the request used `Host: localhost:8000`, which the middleware allows, and a foreign Host returns the middleware's own text, not a login error). I did not prove the race.

## Not covered

- CI itself cannot run on this fork (Actions disabled). A green check on a PR from a fork with Actions enabled would still be the strongest evidence.
- Steps that need an LLM through repository secrets were not run: `remember`'s extraction, `recall` with `CHUNKS` and `GRAPH_COMPLETION`, and the "Verify remember and recall round-trip" assertions. Only `add` and the auth path were exercised.
- The `cognee-mcp` service (`--profile mcp`, port 8001), the Postgres profile and the full-stack e2e suite (`cognee/tests/e2e/docker_compose`) were not run. The MCP service does not call the API's Host check in the root compose.
- Offering the change upstream as a general hardening PR is a human step and is not done.
- The root stack run left a `compose_smoke` dataset in the root stack's storage. `down` was used without `-v`, so nothing was deleted.

## Observations outside this FR

- 17 tests under `cognee/tests/unit/api` and `unit/modules/integrations` fail (for example `test_dataset_processing_status_router`, `test_cognify_ontology_resolution`). They fail the same way with the middleware switched off (`ALLOWED_HOSTS=*`) and with this change stashed, so they pre-date it. Not investigated.
- The first live attempt was lost to a Docker Desktop storage error while the laptop was short of memory. It was an environment fault; the rebuild after the restart succeeded.
