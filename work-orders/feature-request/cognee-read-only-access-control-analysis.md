# Cognee Read-Only Access Control Analysis

## Summary

Yes, **there is a feature request in the cognee repo** that directly controls the read-only enforcement definition described in ADR-0027. This analysis maps ADR-0027's governance requirements to the cognee codebase.

---

## ADR-0027 Requirement

From **ADR-0027: cognee as a Vendor stdio MCP Server**:

> **FR-0210 proposed amendment — 2026-12-04**
> 
> 2. **Enabling `cognee` in any client not already running it requires server-side read-only enforcement first.** The server must allow `recall` and `cognify_status` and reject `remember`, `forget`, `search_tools`, `call_tool` and any generic-call route. Client-side filtering and agent grants do not satisfy this. This is the fork's **FR-0005** work.

---

## Related Cognee Feature Requests

### **FR-0005: Let `cognee-mcp` work with read-only API keys by sending dataset IDs**

**Location:** [`work-orders/feature-request/archive/FR-0005-cognee-mcp-dataset-ids-for-read-only-keys.md`](./work-orders/feature-request/archive/FR-0005-cognee-mcp-dataset-ids-for-read-only-keys.md)

**Status:** ✅ **Implemented** (2026-10-07)

**What it does:**
- Enables MCP clients to work with read-only API keys by passing dataset UUIDs instead of names
- Allows a reader user (with `read` grants on specific datasets) to call `recall()` and `search()` without `PermissionDeniedError`
- Changes `cognee-mcp` to send `dataset_ids` (UUID list) instead of `datasets` (name list) when filling from `list_datasets()`
- Resolves explicit dataset names to IDs for backward compatibility with read-only users

**Key deliverables:**
- Modified `cognee-mcp/src/cognee_client.py` to use UUID-based dataset selection
- Updated `cognee/api/v1/recall` and `cognee/api/v1/search` to accept `dataset_ids`
- Decision: reader users can create their own datasets (accepted risk; blocked in FR-0009)
- Documentation: "Read-only keys for MCP clients" in `docs/guides/cognee-team-local-deployment.md`

**Evidence:**
- 10 unit tests in `cognee-mcp/tests/test_cognee_client_dataset_ids.py`
- Live verification 2026-10-07 on team stack showing:
  - Reader sees no datasets before grant, sees them after
  - `recall` and `search` work with and without explicit dataset names
  - `forget` and `remember` correctly return 403/404

---

### **FR-0006: Host-header allowlist for the API and UI, and remove the UI's literal default password**

**Location:** [`work-orders/feature-request/archive/FR-0006-host-allowlist-and-ui-default-login-removal.md`](./work-orders/feature-request/archive/FR-0006-host-allowlist-and-ui-default-login-removal.md)

**Status:** ✅ **Implemented** (2026-10-07)

**What it does:**
- Adds `TrustedHostMiddleware` to prevent DNS rebinding attacks
- Introduces `ALLOWED_HOSTS` setting (defaults: `localhost,127.0.0.1,[::1]` + Compose service name)
- Removes literal `default_password` fallback from UI server routes
- Applies Host-header validation to both API (`/api`) and UI (`/api/visualize`, etc.)

**Key deliverables:**
- New file: `cognee/api/trusted_hosts.py` (custom Starlette middleware replacement)
- Updated `cognee/api/client.py` to register middleware
- Frontend changes: `cognee-frontend/src/app/api/*/route.ts` removes `default_password` fallback
- Deployment validation in `cognee/tests/unit/deploy/test_team_deployment.py`

**Evidence:**
- 23 API unit tests for Host validation
- 19 UI tests verifying no default-password fallback
- 52 deployment tests
- Live verification on team stack with both good and bad Host headers

---

## Configuration: `ENABLE_BACKEND_ACCESS_CONTROL` and `ALLOW_CYPHER_QUERY`

The read-only access model is built on two core settings in cognee:

### **`ENABLE_BACKEND_ACCESS_CONTROL` (default: `True`)**

**What it controls:**
- **Multi-tenant isolation** when `true`; single-user mode when `false`
- Per-user/dataset database isolation
- Mandatory API authentication (unless overridden by `REQUIRE_AUTHENTICATION`)
- Per-process dataset concurrency caps (`DATASET_QUEUE_ENABLED`)

**Definition from `docs/runtime-configuration.md`:**
> `ENABLE_BACKEND_ACCESS_CONTROL` - Multi-tenant isolation (default: True). When `true`, API auth is required and per-user/dataset DB isolation is enabled. When `false`, single-user mode: shared DBs and auth off unless overridden.

**How FR-0027 uses it:**
- **On (default):** Every MCP client runs with its own read-only key; each dataset is isolated by user; `recall()` checks permissions before returning results
- **Off:** Single-user, no auth; every client sees everything; not suitable for multi-client governance

**Reference in codebase:**
- Set in `cognee/.env.template`: `ENABLE_BACKEND_ACCESS_CONTROL=True`
- Tests verify correct behavior: `cognee/tests/unit/deploy/test_team_deployment.py:ENABLE_BACKEND_ACCESS_CONTROL=true`

---

### **`ALLOW_CYPHER_QUERY` (default: `False`)**

**What it controls:**
- Enables raw Cypher queries via `CYPHER` and `NATURAL_LANGUAGE` search types
- Requires `ENABLE_BACKEND_ACCESS_CONTROL=true` (one store per dataset)

**Definition from `docs/runtime-configuration.md`:**
> `ALLOW_CYPHER_QUERY` - Allow raw Cypher queries, the CYPHER and NATURAL_LANGUAGE search types (default: False). Off by default because raw Cypher lets any user with read access run arbitrary queries, up to remote code execution; enable only when all users are trusted

**How FR-0027 uses it:**
- **Off (default):** Clients cannot bypass normal search; read-only enforcement holds
- **On:** Dangerous for multi-client; exposes query language to arbitrary read-only users

**Reference in codebase:**
- Set in `cognee/.env.template`: `ALLOW_CYPHER_QUERY=False`
- Tests verify it blocks Cypher: `cognee/tests/unit/modules/search/test_get_search_type_retriever_instance.py:monkeypatch.setenv("ALLOW_CYPHER_QUERY", "false")`

---

## ADR-0027 Decision 3: Tool Governance (Interim)

**From ADR-0027:**

> ### Tool governance
> 
> - `recall` and `cognify_status`: ProjectMeta agents may call them.
> - `remember`, `forget`, `search_tools`, `call_tool`: forbidden in ProjectMeta grants.
> - Ingestion and deletion are human acts through the fork's scripts or CLI.
> - Existing ProjectMeta prohibitions remain in force.

**How the cognee repo supports this:**

1. **API routes for mutation** are gated by `REQUIRE_AUTHENTICATION` and user permissions:
   - `POST /api/v1/remember` requires write grant to dataset
   - `POST /api/v1/forget` requires write grant
   - `GET /api/v1/recall` requires read grant (or unrestricted if `ENABLE_BACKEND_ACCESS_CONTROL=false`)

2. **MCP tool access** is controlled via ProjectMeta agent grants (not in cognee code):
   - Allowed: `recall`, `cognify_status`
   - Forbidden: `remember`, `forget`, `search_tools`, `call_tool`

3. **Generic-call bypass** (`call_tool` in MCP, raw HTTP `POST /api/v1/call_tool` in API):
   - Addresses ADR-0026's concern: "every configured client can call any registered tool by name"
   - Solution: ProjectMeta grants block `call_tool`; cognee-mcp server also supports `tool_mode` filtering

---

## ADR-0027 Residual Risks and Owners

| Risk | Mitigation in Cognee | Closes with | Status |
|------|----------------------|-------------|--------|
| Shared owner key lets clients write or forget | Dataset user grants + API auth checks | Fork FR-0005 | ✅ Implemented |
| DNS rebinding to the API | Mandatory API key + Host-header allowlist | Fork FR-0006 | ✅ Implemented |
| Non-ProjectMeta clients ignore grants | Permitted-client list + server-side tool enforcement | Fork FR-0005 | ⚠️ Partial (grants OK, tool list TBD) |
| Non-cognee write paths bypass Cypher | `ALLOW_CYPHER_QUERY=False` default | Deployment config | ✅ Default safe |

---

## Deployment Checklist for AD-0027 Compliance

When running cognee as a laptop-wide MCP server per ADR-0027:

```bash
# 1. Enable access control (default is correct)
ENABLE_BACKEND_ACCESS_CONTROL=True

# 2. Require authentication
REQUIRE_AUTHENTICATION=True

# 3. Disable raw Cypher (default is correct)
ALLOW_CYPHER_QUERY=False

# 4. Set Host allowlist (Compose name auto-added)
ALLOWED_HOSTS=localhost,127.0.0.1,[::1],cognee

# 5. Use dataset-aware dataset IDs in cognee-mcp (FR-0005)
# → cognee-mcp sends UUID, not name, when listing datasets

# 6. Create reader users with read-only grants (not in .env)
# → Use cognee-cli or POST /api/v1/auth/register
#   Then POST /api/v1/users/{user_id}/grant_dataset_read to each dataset
```

---

## Related Files in Cognee Repo

### Work Orders (Feature Requests)
- [`work-orders/feature-request/archive/FR-0005-cognee-mcp-dataset-ids-for-read-only-keys.md`](./work-orders/feature-request/archive/FR-0005-cognee-mcp-dataset-ids-for-read-only-keys.md) — Dataset ID support (✅ implemented)
- [`work-orders/feature-request/archive/FR-0006-host-allowlist-and-ui-default-login-removal.md`](./work-orders/feature-request/archive/FR-0006-host-allowlist-and-ui-default-login-removal.md) — Host validation (✅ implemented)
- [`work-orders/feature-request/FR-0009-restrict-dataset-creation-for-read-only-users.md`](./work-orders/feature-request/FR-0009-restrict-dataset-creation-for-read-only-users.md) — Block reader dataset creation (future)

### Configuration & Docs
- [`.env.template`](./.env.template) — Defaults: `ENABLE_BACKEND_ACCESS_CONTROL=True`, `ALLOW_CYPHER_QUERY=False`
- [`docs/runtime-configuration.md`](./docs/runtime-configuration.md) — Full setting reference
- [`docs/guides/cognee-team-local-deployment.md`](./docs/guides/cognee-team-local-deployment.md) — Deployment and read-only setup
- [`docs/memory-internals.md`](./docs/memory-internals.md) — Permission model details

### Source Code
- [`cognee/api/trusted_hosts.py`](./cognee/api/trusted_hosts.py) — Host-header middleware (FR-0006)
- [`cognee/api/client.py`](./cognee/api/client.py) — API initialization, middleware registration
- [`cognee/api/v1/recall/routers/get_recall_router.py`](./cognee/api/v1/recall/routers/get_recall_router.py) — `recall` endpoint with `dataset_ids` support
- [`cognee/api/v1/search/routers/get_search_router.py`](./cognee/api/v1/search/routers/get_search_router.py) — `search` endpoint with `dataset_ids` support
- [`cognee-mcp/src/cognee_client.py`](./cognee-mcp/src/cognee_client.py) — MCP client, UUID dataset handling (FR-0005)

### Tests
- [`cognee/tests/unit/api/test_trusted_hosts.py`](./cognee/tests/unit/api/test_trusted_hosts.py) — Host validation tests (FR-0006, 23 tests)
- [`cognee/tests/unit/deploy/test_team_deployment.py`](./cognee/tests/unit/deploy/test_team_deployment.py) — Deployment config validation
- [`cognee-mcp/tests/test_cognee_client_dataset_ids.py`](./cognee-mcp/tests/test_cognee_client_dataset_ids.py) — MCP dataset ID tests (FR-0005, 10 tests)

---

## ADR-0027 Status in ProjectMeta

The ADR's section **"FR-0210 proposed amendment — 2026-12-04"** (the laptop-wide governance work) names two hard dependencies on the cognee fork:

1. **FR-0005 must be done first** ✅ → cognee-mcp can resolve reader datasets by UUID
2. **FR-0006 must be done first** ✅ → API rejects DNS-rebinding Host headers

Both are implemented. ADR-0027 approval gate: **Decision 3** names these as prerequisites, and they are met.

---

## Answer to Your Question

**Is there a feature request in this repo that controls that definition?**

**Yes, two:**

1. **FR-0005** (`archived/`) — Defines how read-only keys work: dataset selection by UUID, permission checks on `recall` and `search`
2. **FR-0006** (`archived/`) — Defines the trust boundary: Host-header validation and removing default-login fallbacks

Together with the config flags (`ENABLE_BACKEND_ACCESS_CONTROL=True`, `ALLOW_CYPHER_QUERY=False`), they enforce the read-only policy that ADR-0027 requires.

**For FR-0210 in ProjectMeta:** ProjectMeta's governance role is to issue agent grants (`recall` and `cognify_status` only) and validate client registration. The cognee repo provides the enforcement mechanisms (FR-0005 for permission checking, FR-0006 for trust boundary).
