git 

> **Fork:** this checkout is a fork. For setup, deployment and MCP client work start at [FORK-SETUP.md](FORK-SETUP.md); the fork docs there override the upstream setup instructions in the imported guidance below.

@AGENTS.md

## Fork additions

Upstream moved its reference material out of this file into `AGENTS.md` and `docs/`. What follows exists only in this fork.

### Processing mode (low-memory hosts)

`cognify(processing_mode="sequential")` (also `remember`, `POST /cognify`, `POST /remember`, `cognee-cli cognify|remember --processing-mode`, `scripts/cognee_ingest.py`, and the `COGNIFY_PROCESSING_MODE` default) processes one data item, one chunk batch and one GLiNER runtime batch at a time. It is a policy over the existing `data_per_batch` / `chunks_per_batch` machinery, resolved in one place (`cognee/modules/cognify/processing_mode.py`). Explicit `sequential` plus a numeric control above 1 raises before any work starts; the env value is only a default. On `remember` it reaches the cognify stage only. Progress snapshots carry `active_items`, `queued_items`, `pending_items`, `last_progress_at`, and `/datasets/status/progress` derives `stalled` at read time (`PIPELINE_PROGRESS_INTERVAL_SECONDS`, `PIPELINE_STALLED_AFTER_SECONDS`). Runbook: `docs/guides-this-custom-fork/cognee-team-local-deployment.md`.
