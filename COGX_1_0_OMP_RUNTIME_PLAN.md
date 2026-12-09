# Plan: COGX 1.0 = the OMP Runtime v0.1 interchange payload

Nothing was run; this is from reading the spec and the tree. Keys as above.

## 0. Base plan and grafts

Base: interchange-minimal, PR-sized units off `dev`, no merge of the 0.3 or 0.4 branches. Kept from the earlier draft:

- `Data` row as the memory, graph as a cognee extension, dataset as the space, version `1.0`.
- Envelope on the revision row, not in `Data.system_metadata` (overwritten at `ingest_data.py:589`).
- Import record as a column; tombstones per dataset with no FK; one checksum algorithm.
- Reader before writer; `scope` and `access` stamping lands with the export flip.
- "Held" is `unchanged` with no checksum comparison.

Changed by this review:

| Topic | Now | Defect |
|---|---|---|
| Own identifier | uuid4 minted with the first revision row | 10 |
| Rev trigger | Stored fingerprint of body hash, title, tags, media type | 4 |
| Landing | Revision row written first, `landed` flipped after `add()` | 12 |
| Imported body | Read from the original file in binary | 11 |
| Dangling | Flag only, reference kept | 2 |
| `access.imported` | Flat on the wire | 3 |
| Withdrawal guard | In the first reader | 1 |
| Permissions | `delete` checked per destructive item | 14 |
| Legacy identifier | `str(record_data_id(record))`, adopts pre-1.0 rows | 26 |
| Graph attribution | Per-element owners in existing batches | 33 |

## 1. Scope and non-goals

**In scope**

- Payload `{manifest, memories[], tombstones[]}`: read bundle (directory, tar, zip) and both inline shapes; write bundle; inline write later.
- Import of any `selection` value and of `intent` `copy` or `move`.
- `rev`, `ancestors`, self-targeting `supersedes` links, per-record `origin`.
- Checksum: S:60 layout plus the rule-5 line (R:551).
- Tombstones with optional `rev`, kept forever, in every export.
- Receiving rule (R:165), receiver-minted `rev`, import record (R:172).
- Narrow-only landing, `access.imported`, `consent` and `risk` as claims, manifest `grants` never applied.
- Withdrawal records: never executed as forgets (from the first reader); stored and re-exported later.
- Conflict resolution by a resolution revision.
- COGX 0.2 archives and adapters; unknown-field preservation; uncapped per-item receipts.

**Non-goals**

- Runtime call shapes and the capability declaration, beyond two optional units.
- `promote`, `demote`, `grant`, `revoke`, `merge` as OMP functions; principal mapping tables. Imported copies are served only in the target dataset, so withdrawals and revokes have nothing to stop.
- Heads in recall or `/v1/conflicts`.
- Export of `selection: history` or `intent: move`; `references/` with `body_uri`; the markdown carrier; the sync binding.
- Content of superseded revisions (S:173 allows edit in place).
- Entities and facts as first-class memories.

## 2. Data model

One idempotent Alembic revision in unit 3 carries everything except withdrawals, following `f2b4c6d8e0a1_add_system_metadata_to_data.py`. Tables are independent of `PROVENANCE_TRACKING`, with no TTL and no caps.

| Table | Columns | Notes |
|---|---|---|
| `omp_store` | `id` (constant pk), `origin` (`store:<uuid4>`), `created_at` | Insert if absent, then re-read. |
| `memory_revisions` | `id`, `dataset_id`, `origin`, `identifier`, `rev`, `parents`, `ancestors`, `data_id`, `is_head`, `emptied`, `landed`, `conflict_id`, `fingerprint`, `checksum`, `envelope`, `minted_access`, `consent`, `risk`, `imported_at` | Unique `(dataset_id, origin, identifier, rev)`; unique `(dataset_id, data_id)` where not null. Deleted with the dataset. |
| `memory_tombstones` | `id`, `dataset_id`, `origin`, `identifier`, `rev`, `checksum`, `forgotten_at`, `reason`, `provenance`, `extensions` | No FK; survives dataset deletion (ids are deterministic, `get_unique_dataset_id.py:48-63`). Unrelated to `modules/provenance/tombstones.py`. |
| `memory_withdrawals` | `id`, `dataset_id`, `record` (verbatim) | Second revision, unit 11, chained after the first. |
| `datasets.acl_version` | int, `server_default "0"` | Raised by revoke only. |

- **Identifier.** Own: uuid4 minted with the first row. Imported: the exporter's string, exact (decision 15). Legacy: `str(record_data_id(record))`.
- **Own or imported** is `imported_at IS NULL`, never an origin comparison; own-origin memories can return by import.
- **`envelope`**: the raw received object minus `body`. For local mints: frozen `created_at`, `updated_at`, `provenance`, plus the parent's unknown fields. Nulled when emptied.
- **`minted_access`**: `{scope?, access?}` as hashed, set on arrival from `access.imported` if present, else from top level. Null for local mints.
- **`ancestors`**: received lists verbatim. Null for local mints; their closure is walked from `parents` at export.
- **`fingerprint`**: hash of `{raw_content_hash, title, tags, media_type}`. For received rows, the hash of the body as received.
- **Local data id of a landed revision**: `uuid5(NAMESPACE_OID, "omp:{dataset_id}:{origin}:{identifier}:{rev}")`. The mapping is always read from `data_id`, because a local `update()` keeps the row. This replaces `record_data_id` as the data id (foreign-pin refusal, `ingest_data.py:536-550`).
- **Rev.**
  - Local: `sha256(canonical_json({identifier, parents, fingerprint}))`.
  - Receiver-minted: the same hash over the received object minus `rev`, `ancestors`, `checksum`, `consent`, `risk`, `scope`, `access`; no parents.
- **Field map.**

| Wire | Store |
|---|---|
| `title` | `label`, else `name` |
| `tags` | `node_set` |
| `weight` | `importance_weight` |
| `cognee.external_metadata` | `external_metadata` |
| `media_type` | stored text mime type |
| `created_at` | `Data.created_at` |
| `provenance` | owner as `{id, kind, contribution: authored}` |

Route stamps in `system_metadata` are not carried; such rows travel as text and the manifest says so.

## 3. Module layout

**New**

- `cognee/shared/canonical_json.py`: `canonical_json(value) -> bytes`, full RFC 8785 (UTF-16 key order, ECMAScript numbers, raises on integers past 2^53 and lone surrogates).
- `cognee/modules/migration/omp.py`: wire models with `extra="allow"` and `str` timestamps; `memory_checksum`, `verify_memory`, `supersedes_parents`, `mark_dangling` (flag only), `flatten_imported` / `unflatten_imported`.
- `cognee/modules/migration/omp_bundle.py`: `write_bundle`, `write_inline`, `read_payload`.
  - Follows `files[].path` through `_archive_file`.
  - Ignores unknown kinds; streams `.jsonl`.
  - Yields `withdrawal: true` records separately.
- `cognee/modules/memory_revisions/`:
  - `models.py`, `get_store_origin`
  - `sync_local_revisions(dataset_id, identifiers=None)`
  - `receive_revision`, `receive_tombstone`
  - `record_forget`, `resolve_conflict`
  - `list_heads`, `list_tombstones`
  - `delete_dataset_revisions`
- `cognee/modules/migration/receipt.py`: `ImportReceipt`, uncapped.
- `cognee/modules/migration/sources/omp.py`: `OMPSource(source, mode="preserve")`.
- `get_dataset_space.py`, `get_dataset_grants.py` and their test, copied from the 0.4 worktree.

**Changed**

- `sources/base.py`: `origin`, `memories()`, `tombstones()`, `withdrawals()`.
- `cogx.py`: `COGX_VERSION = "1.0"`, `OMP_PROTOCOL_VERSION = "0.6"`, legacy value map. `cogx_version` stays undotted so 0.2 readers raise (`cogx.py:501-512`).
- `export.py`, `import_source.py`, `loader.py`, `archive.py` (zip).
- `forget.py:416-458`: optional `reason`.
- `datasets.py`: dataset deletion calls `delete_dataset_revisions`.
- `get_remember_router.py:33-107`; `telemetry_schema.py:131`; `push.py:154`.
- `authorized_revoke_permission_on_datasets.py`: bump `acl_version`.
- `tasks/storage/add_data_points.py`: optional per-element owner map.

## 4. Export algorithm

`export_dataset(format="cogx")`:

1. Authorize `read` (`export.py:548`), then `sync_local_revisions(dataset_id)`: two column-projected queries, no file reads.

   | State | Action |
   |---|---|
   | Row with `external_metadata.external_system` and `external_id`, no revision row | Adopt as a legacy import: origin `source:<system>`, identifier `str(record_data_id)`, envelope seeded from `omp_header`. |
   | Other row, no revision row | Mint identifier and initial rev under the store origin. |
   | Fingerprint differs from its head | Mint a child of that head, `imported_at` null, parent's unknown fields carried. |
   | Landed head's Data row is gone | Remove that head row; drop history only if no head remains. Nothing travels. |
   | Non-head row still has a `data_id` | Finish the interrupted delete. |

2. Manifest: `protocol_version "0.6"`, `origin`, `origin_name "cognee"`, `exported_at`, `selection "snapshot"`, `intent "copy"`, `media_types`, `files[]` (tombstones and memories only), `grants` when the caller holds `share`, `cogx_version`, and flat `cognee.*` keys including `cognee.files`.
3. `tombstones.jsonl`: every row of the dataset, each with `origin`.
4. `memories.jsonl`: one object per head with `emptied = false`.
   - **Local mint:** fields from the map, `ancestors` walked from `parents`, one `supersedes` link per parent, per-record `origin` when it is not the store's, `scope` and `access {owner, promotion, acl}` from the dataset.
   - **Imported, fingerprint unchanged:** envelope replayed, body read from `original_data_location` in `"rb"`, stored checksum, local `scope` and `access`, `access.imported = flatten_imported(minted_access)`.
   - Never `auditable`, `session_id` or the import record.
   - `mark_dangling` sets the flag on references outside the export and keeps them.
5. Checksum, for local mints:
   ```
   sha256( identifier\n [version\n] created_at\n [updated_at\n] media_type\n
           canonical_json({scope, access minus imported})\n  body_bytes )
   ```
   Absent keys omitted; both absent gives `{}`. `body_bytes` are decoded when `body_encoding` is set. Numeric `version`: integral as an integer, else `repr`.
6. `cognee/graph/{entities,facts,nodes}.jsonl` with the existing writer. Each element carries `cognee.derived_from` from its source refs; elements with none are written without it and counted in the manifest.
7. Hashing and encoding run in `asyncio.to_thread`.

## 5. Import algorithm

`import_memory_source`:

0. **Envelope.** These raise `ValueError` before anything is applied:
   - missing manifest, bad JSON, missing `protocol_version`, `origin` or `exported_at`;
   - non-list record sets;
   - `intent: federation`;
   - a `files[]` count or checksum mismatch, checked in a threaded pre-pass.
1. **Target.** Resolve or create the dataset. With access control on, the importer needs `write` and `share`; `delete` is read once as a flag. Manifest `grants` go to `receipt.grants_seen`.
2. **Tombstones first.** Each needs `delete`, else `rejected: forbidden`.
   - No `rev`: delete every held Data row of the identifier, drop its revision rows, keep the tombstone.
   - With `rev`: delete that row's Data row, null its content columns, mark it `emptied`; it stays head (R:191).
   - Unknown identifier: stored. Withdrawals never reach this step.
3. **Each batch:** `sync_local_revisions(dataset_id, identifiers)` for the batch, then per memory, first match decides:

   | Order | Test | Outcome |
   |---|---|---|
   | a | `body` missing, or `body_encoding` or `stub` set (decision 11) | `rejected: invalid` |
   | b | A tombstone covers `(origin, identifier)` or this `rev` | `rejected: forgotten` |
   | c | A checksum is present and fails | `rejected: invalid` |
   | d | Held, landed | `unchanged`; `consent` and `risk` refreshed |
   | e | In a head's `ancestors` or reachable through `parents` | `stale` |
   | f | Would supersede a held head and the importer lacks `delete` | `rejected: forbidden` |
   | g | Otherwise apply | `accepted` when sole head, else `branched` with `heads[]` and a `conflict_id` |

   A missing `rev` is minted before d. A missing checksum counts as `unverified`. Step c hashes `access.imported` when present, else top level.
4. **Apply.**
   - Insert the revision row with `landed = false`, envelope, `minted_access`, claims, `imported_at`; mark superseded heads non-head.
   - `add()` with `DataItem(literal_text=True, data_id=<derived id>)` in the existing batches.
   - Delete superseded Data rows and null their `data_id`.
   - Set `landed`. A retry finds an unlanded row and replays only these steps.
5. **Mode.** `preserve`: stored only. `hybrid` and `re-derive`: cognify the landed rows.
6. **Narrow landing.** Target dataset only; no principal matched by name or email; all go to `receipt.unmapped_principals`.
7. **Graph extension** (`preserve` or `hybrid`, `cognee/graph/` present).
   - Existing bounded batches and global edge dedup stay.
   - Each element is stamped with the source-ref key of its landed memory through the owner map.
   - Elements of rejected or stale memories are skipped and counted.
   - Elements without `derived_from` stay on the single import item and are reported as unattributed; forgetting a memory does not remove them.
8. **Receipt.** One outcome per record, on `RememberResult` and `summary["receipt"]`.

## 6. Backward compatibility

- **Old readers** raise "Upgrade cognee" on `1.0`.
- **Old servers.** The export flip ships only after the cloud runs the reader release (decision 18).
- **Dispatch.** `cogx_version` major 0: `COGXArchiveSource`. Major 1, or `protocol_version` alone: `OMPSource`. `.json`: inline.
- **0.2 content records** through the default `MemorySource.memories()`:
  - `origin = "source:<external_system>"`, identifier `str(record_data_id(record))`, original in `cognee.external_id`.
  - Contributors with a known kind map to provenance (`initiator` to `instructed`, `author` to `authored`, `approver` to `approved`); the rest go under `cognee.contributors`.
  - `content_hash`, `subject`, `semantic_kind`, `confidence`, `ai_involvement`, `invalidated_by` go under `cognee.*`.
  - The 0.2 checksum is not verified, as today.
- **0.2 graph records** load unchanged, unattributed.
- **`permissions.json`**: decision 4.
- **Tests and code that change:**
  - `test_cogx_header.py:215`
  - `cognee/tests/test_cogx_roundtrip.py:98` and `:269`
  - `test_export_roundtrip.py:374`
  - `test_import_source.py:477`
  - `test_social_layer_gate.py`
  - `test_push.py`
  - `test_demo_command.py`
  - `examples/integrations/daytona/`

## 7. Work units

One PR each, off `dev`, Linear key in the title. Units 1 to 4 change no behaviour.

| # | Unit | Files | Tests | Needs |
|---|---|---|---|---|
| 1 | Canonical JSON, wire models, checksum | `shared/canonical_json.py`, `migration/omp.py` | RFC 8785 Appendix B vectors; RUNTIME example round-trips; unknown fields survive; checksum with access, `{}`, `version` 2 and 2.0, base64 body; flat `imported` round-trips | none |
| 2 | Payload reader and writer | `omp_bundle.py`, `archive.py` | Directory, tar, zip, both inline shapes; split memory files; path escape refused; unknown kind ignored; withdrawal routed out of tombstones | 1 |
| 3 | Tables, origin, local revisions | Alembic revision, `memory_revisions/` | Origin stable under concurrent first reads; initial, child on tag change, local delete of one of two heads, legacy adoption | 1 |
| 4 | Receiving rule, receipt, resolve | `receive*.py`, `receipt.py` | One fixture per step-3 row; skipped edits through `ancestors`; history payload; emptied head has no envelope; resolution closes a conflict | 3 |
| 5 | Forget writes a tombstone | `forget.py`, `datasets.py` | Forget then re-import is `forgotten`; both heads erased; failed tombstone leaves content; re-pinned id gets a new identifier; dataset delete clears revisions, keeps tombstones | 4 |
| 6 | Import of OMP payloads, SDK | `sources/base.py`, `sources/omp.py`, `import_source.py`, `loader.py` | Double import `unchanged`; crash between row and `add()` replays; CRLF body verifies after A to B to C; write-only importer gets `forbidden`; claimed `org:all` lands in target only; modes | 2, 4 |
| 7 | Router and telemetry | `get_remember_router.py`, `telemetry_schema.py` | Tar and `.json` upload; 0.2 upload unchanged | 6 |
| 8 | Graph attribution on import | `add_data_points.py`, `loader.py` | Forgetting a landed memory removes its graph; shared edge written once; unattributed counted | 6 |
| 9 | Space derivation | copied helpers, revoke path | Four kinds; revoke bumps the version | 3 |
| 10 | Export flip to 1.0 | `export.py`, `cogx.py`, `push.py` | Manifest; tombstones in every export; `rev` stable, new after `update()` and after a tag change; checksum verifies on re-read; reference kept with `dangling`; push with memories and no graph | 5, 7, 8, 9 |
| 11 | Legacy sources on the receive path | `cogx_archive.py`, adapters | Frozen 0.2 archive and demo archive import, `unchanged` the second time; pre-1.0 row adopted | 6 |
| 12 | Withdrawals | second revision, export, import | Stored, re-exported, erases nothing | 10 |
| 13 | Inline export, docs, examples | `export.py`, `SKILL.md`, `docs/memory-internals.md`, `examples/` | Examples run | 10 |
| 14 | Optional: `GET /omp/info` | `api/client.py` | Schema test | 10 |
| 15 | Optional: `lookup(identifier, rev?)` | `api/v1/…` | Forgotten and unauthorized both `not_found` | 6 |

Until unit 11, non-OMP sources keep the current path.

## 8. Risks

- **Unit 8 is unverified.** I did not confirm that every exported element has a source ref, or that the owner map fits every graph adapter; it needs a spike first.
- **Unattributed graph** stays after a forget, which S:231 forbids for content.
- **Empty bodies.** I did not confirm `add()` accepts `""`.
- **Applying a successor** is delete plus insert, and re-derives graph in `hybrid`.
- **Receipt size** grows with the import.
- **Sync writes under `read`**: an export mints revision rows.
- **A cloned database** duplicates the store origin.
- **Spec drift.** RUNTIME shows `evidence[]` where SPEC folded it into links; the reader accepts both.

---

## Decisions needed from the user

1. **Memory unit**: `Data` row, graph as extension. Foreign stores never see entities and facts.
2. **Version `1.0`**.
3. **Rule-5 checksum line**: always inserted, so a plain v0.6.1 checksum fails and the memory is rejected. A manifest-level switch breaks at the second hop. You own RUNTIME.md; a per-memory marker there is the clean fix.
4. **`permissions.json`**: I recommend keeping it as a non-OMP file, written on request and applied only with an explicit import flag by a superuser. Removal breaks the Daytona handover example.
5. **Withdrawal carrier on write**: separate list (R-2 is open). The read guard is not optional.
6. **Landing rule**: importer holds `share`; `delete` only for tombstones and supersession.
7. **Which forget writes a tombstone**: only `forget(data_id=…)`, whole identifier, and only for memories that have a revision row.
8. **Tombstone reach**: per dataset. Store-wide would let any importer block an identifier for every tenant.
9. **Own `scope` and `access`**: read at export, the literal reading of R:542, so the checksum can change under one `rev` (against S:362). The alternative freezes them at mint.
10. **Rev-less changed content**: I recommend adapters supersede their previous head, keeping today's overwrite, and OMP rev-less payloads branch. Cost: two instances with different import histories diverge.
11. **`body_encoding` and stub memories**: reject with a receipt entry in this version, or store verbatim and never cognify.
12. **Absent `media_type`** hashes as `text/plain`.
13. **RFC 8785**: own full helper or the `rfc8785` dependency.
14. **Linear key**.
15. **Non-UUID identifiers**: accept exactly as given (recommended) or reject per S:36.
16. **Own identifier**: uuid4 minted at first sync (recommended) or `str(Data.id)`.
17. **Emitted `ancestors`**: full closure (recommended; any bound is a cap under AGENTS rule 8) or a bounded list per S:38.
18. **Release order**: cloud runs the reader before the SDK export flips.
19. **DLT and code rows**: exported as plain text memories, or excluded.