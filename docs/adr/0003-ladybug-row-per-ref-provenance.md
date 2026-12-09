# ADR-003: Store Ladybug provenance in row-per-ref tables

## Status

Accepted

## Context

FR-0031 measured that Ladybug provenance was stored as four delimiter-joined
STRING values on every Node and EDGE row. Shared hub artifacts rewrote strings
whose size grew with every chunk owner, and a 2 GiB graph buffer pool was not
sufficient for the observed 2.01 GiB graph. The first measured remediation
raises the pool to 4 GiB; the storage design must remove the per-owner rewrite
growth.

Postgres already uses source-ref tables in which every artifact/ref pair is one
row. Ladybug needs the same ownership semantics for attach, remove, delete,
dataset deletion and failed-run rollback.

## Decision

1. Ladybug provenance is stored in `NodeSourceRef` and `EdgeSourceRef` node
   tables. Each row carries one artifact identity, one source ref, its dataset
   id, optional pipeline run id and position.
2. Artifact writes no longer fold provenance strings into `SET` statements.
   Provenance attach uses deterministic row ids and `MERGE`; removal and
   rollback delete individual rows.
3. Existing `source_ref_keys`, `source_dataset_ids`, `source_run_ids` and
   `source_run_refs` columns are migration-only legacy fields. A Ladybug
   migration copies them in batches, is resumable and idempotent, and drops the
   columns only after both ref tables are populated.
4. Existing Ladybug databases without the row tables and without the migration
   layout marker are refused by provenance operations instead of mixing layouts.
5. `KUZU_BUFFER_POOL_SIZE` remains the only operator sizing control. A 4 GiB
   pool is the FR-0031 16 GB-host stopgap; the pool should exceed the graph
   file size and preferably be at least twice it.

## Consequences

Positive:

- Provenance write volume for a shared hub is one ref-row insert or delete,
  independent of the hub's existing owner count.
- Hub nodes and edges are not rewritten when the incoming content is unchanged.
- Delete and rollback keep row-based exact source-ref semantics.

Negative / residual risk:

- Migration and ref-table lookups add Ladybug table/storage surface and require
  migration execution before provenance writes resume.
- The 4 GiB pool remains a stopgap; future graph growth is still visible through
  graph-file-size preflight and operator capacity checks.
