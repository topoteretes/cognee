# ADR-0036: Cognee documents-only deployment pin

## Status

Accepted

## Context

Cognee is the document knowledge graph, while codebase structure belongs to Codebase Memory.
The upstream defaults allow code and arbitrary files to enter ingestion. That behavior caused
repository previews and the team prose dataset to ingest code/configuration outside scope.

## Decision

The fork team deployment pins `COGNEE_DOCUMENTS_ONLY=true`. The pin defines a document
ceiling for directory listings and direct named inputs; source `documents_only=true` remains
the stricter `{md, mdx, html}` repository subset. The pin requires the gitleaks ingest
preflight hook and refuses codegraph repository ingestion.

## Consequences

- New team-folder sources default to prose-only unless explicitly set to `false`.
- Explicit `false` is still limited to the document ceiling.
- Existing rows are grandfathered; `cognify()` remains ungated.
- Upstream behavior is unchanged when the environment pin is absent or false.

## Implementation evidence

- Document extension ceiling and listing filter: `cognee/tasks/ingestion/resolve_data_directories.py:37-73,216-224,727-735`.
- Direct add/update/codegraph preflight: `cognee/tasks/ingestion/strict_ingest_preflight.py:64-140`, `cognee/api/v1/add/add.py:434-442`, and `cognee/api/v1/update/update.py:299-305`.
- Mandatory startup gitleaks coupling: `cognee/modules/integrations/local_folder/preflight.py:80-92`.
- Team compose and startup-pin mirrors: `distributed/deploy/team/docker-compose.yml:19`, `distributed/deploy/team/cognee_team.py:390`.
- Legacy audit script: `scripts/audit_legacy_document_secrets.py`.
- Verification: 169 affected unit tests passed; 226 broader local-folder/cogneeignore/strict-ingest tests passed; Enola worktree baseline check passed.
