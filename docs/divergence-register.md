# Divergence Register

This register tracks fork-only changes related to the team-local deployment plan and marks each
item as `proprietary` or `upstream-candidate`.

## Work Orders

| ID | File | Tag | Notes |
| -- | ---- | --- | ----- |
| FR-0001 | work-orders/feature-request/FR-0001-*.md | proprietary | Existing fork policy workstream (tracked by ID only in this branch set) |
| FR-0002 | work-orders/feature-request/FR-0002-*.md | proprietary | Existing fork policy workstream (tracked by ID only in this branch set) |
| FR-0003 | work-orders/feature-request/FR-0003-*.md | proprietary | Existing fork policy workstream (tracked by ID only in this branch set) |
| FR-0004 | work-orders/feature-request/FR-0004-projectmeta-local-service-compose-launcher-and-runbook.md | proprietary | Team-local deployment baseline in this fork |
| FR-0005 | work-orders/feature-request/FR-0005-cognee-mcp-dataset-ids-for-read-only-keys.md | upstream-candidate | Improves least-privilege read-only key behavior |
| FR-0006 | work-orders/feature-request/FR-0006-host-allowlist-and-ui-default-login-removal.md | upstream-candidate | Host-header hardening and UI auth fallback removal |

## FR-0004 File Inventory

| File | Tag | Reason |
| ---- | --- | ------ |
| distributed/deploy/team/docker-compose.yml | proprietary | Team-owned local deployment recipe with branch-specific policy pins |
| distributed/deploy/team/cognee_team.py | proprietary | Team operational wrapper around compose lifecycle and policy checks |
| distributed/deploy/team/global.cogneeignore | proprietary | Team deny-list for ingestion windows |
| distributed/deploy/team/.gitignore | proprietary | Prevents committing team-local `.env` |
| scripts/cognee-mcp-launch/pyproject.toml | proprietary | Standalone local launcher package metadata |
| scripts/cognee-mcp-launch/src/cognee_mcp_launch/__main__.py | proprietary | Keyring-backed stdio launcher for local MCP |
| scripts/cognee-mcp-launch/src/cognee_mcp_launch/__init__.py | proprietary | Package marker |
| scripts/cognee-mcp-launch/README.md | proprietary | Launcher usage instructions |
| scripts/cognee_ingest.py | proprietary | Guarded ingestion workflow with gitleaks preflight |
| docs/guides/cognee-team-local-deployment.md | proprietary | Team-local runbook |
| cognee/tests/unit/deploy/test_team_deployment.py | proprietary | Safety assertions for team compose configuration |

## Upstream Candidate Notes

Potential upstream candidates identified in FR-0004:

- Loopback-only defaults for local Compose publishes.
- `DEBUG` as an explicit environment toggle.
- `redisinsight` behind an explicit profile.
- Clear documentation for empty `CORS_ALLOWED_ORIGINS` fallback behavior.
- Local auth-scheme defaults for `cognee-mcp` when targeting loopback APIs.

Upstream candidate from FR-0006: `ALLOWED_HOSTS` (Host-header allow-list, API and UI) and no built-in default-user password in the UI. The default list is loopback plus `cognee`, so a deployment reached by another host name must set `ALLOWED_HOSTS` or `*`.
