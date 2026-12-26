# Graph / Vector Data Migrations

ONE alembic-style revision chain for cognee's **data migrations** — each
migration is a cross-store transformation that may touch the graph database,
vector database and relational delete-ledger together (the relational schema
has its own Alembic setup under `cognee/alembic/`). Each database pair records
the slug of the last migration applied to it; on startup the runner walks the
chain forward, stamping after every step.

## Where state lives

| Mode | Revision | Written by |
|---|---|---|
| Access control ON (default) | `dataset_database.migration_revision` — one row per dataset's database pair | head-stamped at row creation (`get_or_create_dataset_database`); advanced per applied step by `runner.run_database_migrations` |
| Access control OFF | `global_database_version.global_migration_revision` — one row, one global pair | `runner._run_global_migrations` |

`cognee_version` columns are **audit-only** (which release last migrated /
last started); nothing gates on them. Revisions are the only gates.

## When migrations run

- FastAPI lifespan (`api/client.py`) — every server start, once per worker
- the first `remember()` or `cognify()` call in an SDK process (both write
  new-scheme ids, so both migrate first; once-per-process guarded)
- explicitly: `await cognee.run_migrations()`

Steady state is cheap: an in-memory revision comparison per database, nothing
opened, nothing written.

## Operator commands (alembic-style)

```
cognee-cli upgrade [revision]              # head (default) or a slug; partial-chain ok
cognee-cli downgrade <revision> [--dataset ID]   # 'base' or a slug; data-rewriting, confirmed
cognee-cli stamp <revision> [--dataset ID] # set the stored revision WITHOUT running anything
cognee-cli history                         # the chains, newest first
cognee-cli current                         # each database's stamped revision
```

`stamp` is the bookkeeping-repair escape hatch: `stamp base --dataset <id>`
re-arms the chain for a database whose data drifted from its stamp (restored
backup, old-code writes after migration), letting the idempotent chain
converge it on the next upgrade.

## Upgrading connector staging from 1.6.12 and earlier

Pause connector workers, including workers on the old release, before running
`cognee-cli upgrade`. The `drop_name_keyed_dlt_staging` step moves an existing
`dlt_database_<normalized name>` to `dlt_database_<dataset UUID in hex>` and
updates the pipeline names used to restore sync cursors. A dataset that already
completed this revision skips it. The step cannot recover previously deleted staging.

On PostgreSQL, the migration role must be able to connect directly to the staging
database and to the `postgres` maintenance database. A non-superuser needs ownership
of the staging database and `CREATEDB` to rename it. Close other connections first.
On SQLite, stop other processes using the staging files and allow the migration to
write to their directory.

Cognee uses system metadata on imported documents and relational manifests to
identify which dataset used staging. A plain-text dataset with the same name
doesn't claim it. The one dataset that claims a database receives it as it is:
the migration doesn't compare the staged rows with the dataset. Unclaimed
staging stays in place.

If several datasets claim one database, it stays in place too. The migration
logs a warning that names them and completes, and each of them stages from the
beginning under its own UUID. Database and CSV imports are not affected. The
next step, `carry_documents_of_shared_dlt_staging`, records the documents each
of them holds in `_cognee_carried_documents` of its id-keyed staging (the
`public` schema on PostgreSQL, the staging database file on SQLite). A
connector's sync never forgets a carried document for being missing from
staging. It tracks the document as usual once its row is staged again, or once a
replace load stages its whole table, so a carried document deleted at its source
stays until then. The documents of a table a dataset already synced under its
UUID on an earlier release are not carried: the ones its syncs forgot are gone.
Downgrading keeps the record. Never assign the shared database to one owner.

Forgetting a single document leaves its source row in staging. The row moves
with the database, and a subsequent connector sync can import the forgotten
document again.

Run `cognee-cli current` to identify the datasets whose migration failed. Correct
the role or connection problem before retrying `cognee-cli upgrade`. Never stamp
past a failed migration. Verify the revision and a successful incremental sync
before restarting workers.

By default, a failed data migration blocks writes to the affected datasets.
With access control off it blocks all writes. A deployment that exits when
`run_migrations()` returns a failure list also loses reads until startup succeeds.

**Rollback warning.** Downgrading does not undo the rename. A 1.6.12 worker
starts with empty name-keyed staging. Its first partial sync can delete stored
documents missing from that batch. Keep old workers stopped unless the complete
name-keyed staging and matching pipeline state have been restored.

## Authoring contract — read before writing migration #2

1. **Slugs are append-only and immutable.** The slug IS the revision stored in
   every deployed database. Renaming or removing a shipped entry orphans every
   stamped database: `pending_migrations` logs a warning and runs NOTHING for
   it, forever. Never "swap" an existing entry — append after it with
   `down_revision=<previous slug>`.
2. **Idempotent, and cheap on empty stores.** Fresh deployments execute the
   whole chain once (revisions start NULL); your migration must no-op quickly
   against an empty database, and re-running it against an already-migrated
   one must change nothing.
3. **Crash-retry safe, derived stores first.** If you rewrite ids that live in
   several stores, compute the map while the source of truth (the graph) still
   holds the source ids; re-key the derived stores (vector points, relational
   ledger) first and rename the graph LAST, so a crash at any point leaves a
   state the next startup finishes. See `versions/namespace_entity_type_node_ids.py`
   for the worked example.
4. **Freeze everything you derive.** Vendor private copies of id derivations,
   normalization rules and collection names into the migration module
   (`_frozen_*`). A revision must mean one deterministic transformation
   forever — never import live models (`Entity`, `id_for`, `index_fields`)
   into a migration; when the live scheme changes, that is a NEW migration.
5. **`MigrationContext`** carries `graph_engine`, `vector_engine`, and
   `dataset_id` (`None` in global mode → ledger updates unscoped). Get the
   relational engine yourself via `get_relational_engine()` (lazy import).
6. **Downgrades** are optional per migration (`down=`), explicit-only
   (`runner.downgrade_database_migrations`), and a chain can only be
   downgraded through a contiguous span where every entry defines `down`.
   `postgres_graph_kg_tables` and `remove_edge_text_vectors` have none (the
   graph's properties only Python rebuilds, and the edge-text vectors, would
   have to be made again), so no database can be
   downgraded below them; the span is refused before anything runs.
7. **Validate at import.** The registry validates the chain (linearity,
   unique slugs, reserved keywords) at module bottom so a typo'd
   `down_revision` fails in CI, not at customer startup. The unit tests
   additionally pin the shipped slugs.

## Landmine index (things migration #1 had to learn the hard way)

- Vector payloads are **`IndexSchema`-shaped** (`{id, text, belongs_to_set}`),
  written by `index_data_points` — never a dump of the source model. Re-insert
  through `index_data_points` with a small carrier; never reconstruct models
  from payloads.
- Re-keys must be **merge-safe**: the target id may already exist (an SDK
  process wrote new-scheme data before migrating). Delete the old row instead
  of moving it onto a duplicate key.
- Ladybug fabricates `(id, id, "SELF")` placeholder edges for edgeless graphs —
  filter them or you persist fake relationships.
- cognify embeds `source_node_id`/`target_node_id` INSIDE edge properties and
  retrieval prefers them over topology — remap them with the edge.
- `Triplet_text` point ids are hashed from edge endpoint ids — entity renames
  move triplet points too.
- The relational delete-ledger (`nodes.slug`, `edges.source/destination`) and
  the legacy `graph_relationship_ledger` key on graph node ids.
- Engines arrive wrapped in the cache's leased proxy — it spoofs `__class__`,
  so dispatch on `engine.__class__.__name__`, never `type(engine)`.
- lance 0.32's `merge_insert` can panic on tables carrying deletion vectors —
  prefer plain `add` + delete in migrations, compact when the handle allows.
- Hybrid graph+vector backends (one store for both roles) store vectors as graph
  nodes sharing the entity id — id migrations must detect
  (`_is_hybrid_provider`) and refuse rather than corrupt.
- `get_graph_data()` loads the ENTIRE graph into memory; fine at current
  scales, budget for it in a migration that targets chunk-scale data.
- The runner enters a dataset WITHOUT the embedding-model check
  (`runner._dataset_context`), so a migration can meet a vector store the
  configured model cannot write to (another width), or one whose re-embed did
  not finish. Do not embed into a store before comparing widths.
- `PostgresDemoAdapter` refuses a database (or dataset schema) that still holds
  the previous graph tables. While a dataset is in that layout the runner
  gives the entries up to `postgres_graph_kg_tables` that layout's graph adapter
  (`runner._migration_context`: `PostgresPreviousLayoutAdapter`), and
  `PostgresDemoAdapter` to the entries after it. An entry before it may
  therefore meet that adapter.
- A migration cannot take the dataset lock: the runner already holds the
  dataset's queue slot, and slot -> lock raises (SDK-483). Re-embed with
  `reembed_dataset_in_context`, never `reembed_dataset`. See
  `versions/reembed_local_default_embedding_model.py`.

## A conversion fails only for what a later run can get past

A migration that raises is retried on every start, so it must raise only for
something a later run can get past: the environment (a full disk, a server
that went away, a lock) or another writer. It must never raise for the content
of the data, which is the same on every run: such a dataset would stay
unconverted, and with `postgres_graph_kg_tables` refused by `PostgresDemoAdapter`, for good.
A row the new layout cannot hold is left out on purpose, counted, and kept.

`postgres_graph_kg_tables` leaves out, per kind (the `reason` column):

| Previous table | Reason | Why the new tables cannot hold it |
|---|---|---|
| `graph_edge` | edge whose source / target node is missing | an edge names its ends by id |
| `graph_edge` | edge whose properties are not a JSON object | properties are an object |
| `graph_node` | node without a type | every node has a class |
| `graph_node` | node whose properties are not a JSON object | as above |
| `graph_node_source_ref` / `graph_edge_source_ref` | source row whose node / edge is missing | a source row belongs to a node or an edge |
| both source-ref tables | source ref key of no known format | the key is stored taken apart (dataset, data, chunk) |
| both source-ref tables | source row whose run id is not a uuid | a run is a uuid |

Every release declares the foreign keys between the previous tables, so the
rows with a missing node or edge appear only in a database restored without its
constraints or written with triggers off. The known key formats are the two
`make_source_ref_key` and `make_chunk_source_ref_key` build, with canonical
lower-case uuids (`source_ref:v1:<dataset>:<data>`,
`source_ref:v2:<dataset>:<data>:<chunk>`). The previous adapter refused a key
whose parts do not parse as uuids, but Python's `UUID` also parses other
spellings (upper case, no hyphens, braces); a key spelled so could only have
come from a caller that built it by hand, and the previous adapter matched it
only by equality, so no forget or rollback the SDK builds would have found it.
It is left out and kept rather than read as the canonical key, which could
collide with that key's own row. Source stamps
too long for the stamp lookup (its unique index holds about 2.7 kB) stay in
the node's properties, which the adapter reads back the same way.

The rows left out are logged at warning level, a line per kind with its count,
and kept as they were stored in `kg_conversion_left_out` of the dataset's
schema (`source` = the previous table, `reason`, `row` = the row as JSON). The table exists only when something
was left out. The last transaction checks that what was copied plus what was
left out equals what each previous table holds, so a row lost for any other
reason still fails the conversion. Read it with:

```sql
SELECT source, reason, count(*) FROM kg_conversion_left_out GROUP BY 1, 2;
SELECT row FROM kg_conversion_left_out WHERE source = 'graph_edge';
```

Nothing reads the table; drop it (`DROP TABLE kg_conversion_left_out`) once
you have looked at it.

## Concurrency

The runner serializes migrate-then-stamp per database with a Postgres
advisory lock held on a dedicated connection (no open transaction, so long
migrations don't block anything relational). SQLite has no cross-process
primitive: multi-worker startup against one SQLite metadata store during a
migration window is unsupported. Out-of-process writers (rolling deploys, SDK
scripts on old code) are NOT serialized against — ship id-scheme changes with
a maintenance window.

## Testing a migration

- Unit: drive the store-helpers against the fakes in
  `cognee/tests/unit/modules/migrations/` — they mirror the REAL adapter
  contracts (IndexSchema payloads; no `create_data_points` on the vector fake,
  so model-reconstruction regressions fail loudly).
- Integration: `cognee/tests/migrations/test_migration_lockstep.py` — seed via real cognify,
  downgrade via the migration's own `down`, re-migrate, verify all stores,
  re-cognify, hard-delete. Run per phase in separate processes.
- Cross-version: `cognee/tests/backwards_compatibility/phase{1,2}` against a
  `main`-seeded database.
