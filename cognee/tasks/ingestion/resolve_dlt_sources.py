"""DLT adapter: resolve DLT resources into standard DataItem objects.

Called *before* the add pipeline so that ingest_data never sees DLT types.
A relational DLT source becomes a single manifest DataItem (one Data record
per source); the manifest is a JSON document describing every unique row,
materialized as individual graph/vector nodes later by the dedicated DLT
cognify pipeline (see extract_dlt_source_edges). A source may instead opt
into the document path — each row becomes a text document that flows through
normal cognify — by declaring a document-source tag (see
dlt_utils.document_source_tag)."""

import hashlib
import json
import os
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NoReturn
from urllib.parse import urlparse
from urllib.request import url2pathname
from uuid import UUID

from cognee.modules.data.methods.get_existing_data_ids import get_existing_data_ids, id_batches
from cognee.modules.data.methods.get_unique_data_id import get_unique_data_id, get_unique_data_ids
from cognee.modules.engine.models.node_set import NodeSet
from cognee.modules.users.models import User
from cognee.shared.logging_utils import get_logger

from .config import get_ingestion_config
from .create_dlt_source import (
    create_dlt_source_from_connection_string,
    is_connection_string,
    is_csv_path,
    is_csv_upload,
)
from .data_item import DataItem
from .dlt_row_data import DltRowData, DltRows
from .dlt_row_state import MOVED_LINKS_KEY, REBUILD_KEY, StoredManifest
from .dlt_temporal import temporal_cells
from .dlt_utils import (
    BLANK_STAGED_KEY,
    BLANKED_CONTENT,
    DLT_CLEANUP_COMPLETED,
    DLT_CLEANUP_INCOMPLETE,
    DLT_CLEANUP_SKIPPED_EMPTY_PARTIAL_READ,
    DLT_CLEANUP_SKIPPED_EMPTY_SOURCE,
    DLT_CLEANUP_SKIPPED_NO_DELETE_PERMISSION,
    LEGACY_DATABASE_SOURCE_NAME,
    NODE_SET_COLUMN,
    REMOVED_TABLES_KEY,
    SOURCE_LABEL_ATTR,
    SOURCE_NAME_ATTR,
    STRUCTURE_COLUMN,
    blanks_staged_content,
    column_selected,
    document_source_tag,
    document_write_disposition,
    load_dlt_manifest,
    table_source_name,
    tables_gone_from_source,
    tables_not_among,
    worst_dlt_cleanup,
)
from .exceptions.exceptions import InvalidDLTArgumentError
from .ingest_dlt_source import (
    DOCUMENT_ID_COLUMN,
    DocumentRead,
    StagedSource,
    blank_staged_documents,
    committed_document_loads,
    ingest_dlt_source,
    read_staged_documents,
    record_committed_document_loads,
    require_valid_write_disposition,
    stage_dlt_source,
    staged_document_keys,
)

logger = get_logger("resolve_dlt_sources")

# Cells longer than this never become ColumnValue nodes — long values are
# free text, not categorical data, and would produce useless one-off nodes.


def dlt_manifest_identifier(dataset_name: str, source_name: str) -> str:
    """The identity a DLT source's manifest is seeded from: (dataset, source name)."""
    return f"dlt_source:{dataset_name}:{source_name}"


def is_dlt_input(item: Any) -> bool:
    """Whether ``item`` is a dlt resource, source, or source factory."""
    try:
        from dlt.extract import DltResource, SourceFactory
        from dlt.extract.source import DltSource
    except ImportError:
        return False
    return isinstance(item, (DltResource, DltSource, SourceFactory))


async def check_dlt_replacement(
    dlt_item: Any, pinned_id: UUID, dataset_name: str, user: User
) -> None:
    """Refuse a dlt source that cannot replace the document ``pinned_id``.

    update()'s full rebuild drops the document's memory and re-adds the
    replacement pinned to its id, so this runs BEFORE that: a replacement that
    would not resolve to the same manifest must be refused while the
    document's memory still exists. A document-tagged source yields one document per
    row and has no single identity; a relational source under another name
    resolves to a different manifest, and rebuilding it under the old id
    would leave the next plain add() of that source minting a second one.
    """
    from cognee.exceptions import CogneeValidationError

    if document_source_tag(dlt_item):
        raise CogneeValidationError(
            message=(
                "A document-tagged DLT source yields one document per row, so it cannot "
                "replace a single document; update() cannot take it. Re-add the source."
            ),
            name="DltDocumentSourceNotUpdatable",
        )
    source_name = table_source_name(dlt_item, dataset_name)
    manifest_id = await get_unique_data_id(dlt_manifest_identifier(dataset_name, source_name), user)
    if manifest_id != pinned_id:
        hint = ""
        dlt_name = getattr(dlt_item, "name", None)
        if dlt_name and dlt_name != source_name:
            shared_id = await get_unique_data_id(
                dlt_manifest_identifier(dataset_name, dlt_name), user
            )
            if shared_id == pinned_id:
                # A database stored before each database had a name of its own.
                hint = (
                    f" Document {pinned_id} was stored under the name {dlt_name!r}, which "
                    "every database shared; this database is now stored under its own. "
                    "Add it again with add() and forget that document."
                )
        raise CogneeValidationError(
            message=(
                f"DLT source {source_name!r} resolves to manifest {manifest_id}, not the "
                f"document {pinned_id} being updated. update() replaces a DLT source under "
                f"the same source name.{hint}"
            ),
            name="DltSourceIdentityMismatch",
        )


async def resolve_dlt_sources(
    data: Any,
    dataset_name: str,
    user: User,
    dataset_id: UUID | None = None,
    **kwargs,
) -> Any:
    """Resolve DLT resources (and auto-detected structured data) into DataItems.

    Non-DLT items pass through unchanged. Each relational DLT resource is
    ingested via ``ingest_dlt_source`` and wrapped in a *single* manifest
    ``DataItem`` with a stable ``data_id``; the manifest carries all unique
    rows, their enriched text, and resolved FK references. Document-tagged
    sources instead yield one text-document DataItem per row, routed through
    normal cognify.

    Returns a ``(data, orphan_cleanup)`` tuple. ``data`` is the (possibly
    expanded) data — a single item, a list, or unchanged if nothing was DLT.
    ``orphan_cleanup`` is an async callable the caller must await *after* the
    fresh rows are committed: it deletes dlt rows no longer in the source and
    records the dlt loads each document source committed, so its next sync reads
    only what changed. It returns what became of the deleting, one of the
    ``DLT_CLEANUP_*`` outcomes (``dlt_utils``). ``None`` when there is no manifest to
    clean and no document source. Skipping it (as a background add does) loses neither data:
    the next sync deletes those rows and reads every staged row again.

    A relational source whose tables loaded and hold no row is forgotten by
    ``orphan_cleanup`` only when the caller passed ``forget_empty_source`` and the load
    read every table its manifest holds (``_kept_empty_source``); otherwise the
    manifest is kept and the outcome says why. A source that raises while it is read
    fails the add before anything is deleted, and one that staged no table changes
    nothing.
    """
    # Lazy-import DLT types so the dlt package is not a hard dependency
    try:
        from dlt.extract import DltResource, SourceFactory
        from dlt.extract.source import DltSource
    except ImportError:
        # dlt not installed — nothing to resolve. Inputs that would have matched the
        # auto-detection below otherwise degrade to plain document ingestion.
        #
        # For a connection string that degradation is a credential leak, not just a
        # loss of function: the DSN is returned unchanged, ingested as a text
        # document, and written verbatim to disk by LocalFileStorage.store(). A DSN
        # like postgresql://user:pw@host/db -- the form .env.template itself uses --
        # lands in clear text on the filesystem, and the user does not get the table
        # contents they asked for either. Refuse instead.
        items = data if isinstance(data, list) else [data]
        _log_structured_inputs_without_dlt(items)
        if any(isinstance(item, str) and is_connection_string(item) for item in items):
            from cognee.exceptions import CogneeValidationError

            raise CogneeValidationError(
                message="A database connection string was passed but the 'dlt' extra is "
                "not installed, so it cannot be read. Install it with "
                "`pip install cognee[dlt]`. Refusing to ingest the connection string "
                "as a plain document: it would be stored on disk in clear text.",
                name="DltExtraNotInstalled",
            )
        return data, None

    primary_key = kwargs.get("primary_key", None)
    # "replace" when the caller named none. Document sources then follow what
    # their resources declare instead (document_write_disposition).
    write_disposition = kwargs.get("write_disposition", "replace")
    write_disposition_passed = "write_disposition" in kwargs
    query = kwargs.get("query", None)
    max_rows_per_table = kwargs.get("max_rows_per_table")
    column_value_columns = kwargs.get("column_value_columns")
    temporal_columns = kwargs.get("temporal_columns")
    forget_empty_source = bool(kwargs.get("forget_empty_source"))

    # Normalise to list for uniform processing
    data_list = data if isinstance(data, list) else [data]

    # --- Auto-detect structured data (connection strings) ------------------
    # CSVs are NOT handled here anymore: they route through the loader engine
    # (dlt_csv_loader, registered above csv_loader) inside the ingest
    # pipeline, which owns localization (s3/file://) and manifest emission.
    data_list = await _normalize_structured_inputs(
        data_list, query, kwargs.get("cursor_columns"), primary_key
    )

    dlt_items = []
    non_dlt_items = []
    # update()'s full rebuild re-adds the replacement wrapped in a DataItem
    # pinned to the manifest's id. Unwrap it here so the source is ingested
    # like a bare one, and remember the pin to check it against the manifest
    # identity the source resolves to.
    pinned_ids: dict[int, UUID] = {}

    for item in data_list:
        if isinstance(item, DataItem) and isinstance(
            item.data, (DltResource, DltSource, SourceFactory)
        ):
            if item.data_id is not None:
                pinned_ids[id(item.data)] = item.data_id
            item = item.data
        if isinstance(item, (DltResource, DltSource, SourceFactory)):
            dlt_items.append(item)
        else:
            non_dlt_items.append(item)

    if not dlt_items:
        # Nothing to expand — return original data unchanged
        return data, None

    # A pinned item must resolve to the manifest it is pinned to; update()
    # checks this before deleting the document, and it is re-checked here so
    # a pinned wrapper from any caller is held to the same rule.
    for dlt_item in dlt_items:
        if id(dlt_item) in pinned_ids:
            await check_dlt_replacement(dlt_item, pinned_ids[id(dlt_item)], dataset_name, user)

    # A dlt source may opt into the document path (each row → a text document
    # that goes through normal cognify) by declaring a document-source tag;
    # every other dlt source takes the relational manifest path below.
    document_items = [i for i in dlt_items if document_source_tag(i)]
    relational_items = [i for i in dlt_items if not document_source_tag(i)]

    # --- Document-tagged sources: one text document per row -----------------
    # Both sync models work: "replace" for snapshot sources (each run rewrites
    # staging with exactly the rows currently visible) and "merge" (+ a
    # hard_delete tombstone column) for incremental sources that emit their own
    # deletions (Google Drive's Changes API, Notion's re-walk against the ids it
    # saw last run). The caller's write_disposition wins; without one a source
    # whose resources declare "merge" keeps it, and any other is replaced: an
    # incremental run stages only the changed rows, so replacing them would make
    # orphan cleanup forget every document the run did not touch.
    # primary_key defaults to "id".
    # Checked here, before any staging run: ingest_dlt_source takes None as
    # "the resources' own", which a caller's value must never reach it as.
    require_valid_write_disposition(write_disposition)
    document_data_items: list[DataItem] = []
    document_syncs: list[_DocumentSync] = []
    for dlt_item in document_items:
        sync = await _sync_document_source(
            dlt_item,
            dataset_name,
            user,
            dataset_id,
            primary_key=primary_key or "id",
            write_disposition=write_disposition
            if write_disposition_passed
            else document_write_disposition(dlt_item),
        )
        document_syncs.append(sync)
        document_data_items.extend(sync.items)

    # --- Relational sources: one manifest DataItem per source -----------
    expanded_items: list[DataItem] = []
    manifest_data_ids: set[UUID] = set()
    # Sources whose tables loaded and hold no row. A run that staged no table (an
    # incremental source with nothing new, a source that has never loaded) is not one,
    # and changes nothing. The manifests to forget, by id, with the content hash each
    # had when its source was read empty; and why the others are kept.
    emptied_manifests: dict[UUID, str] = {}
    # Records a database left under the name all databases shared, to forget likewise.
    superseded_manifests: dict[UUID, str] = {}
    kept_empty_outcomes: list[str] = []
    # What is left to do in staging once the add stored the manifests (``DltRows.after_commit``).
    staged_cleanups: list[Callable[[], Any]] = []
    for dlt_item in relational_items:
        source_name = table_source_name(dlt_item, dataset_name)
        rows = await ingest_dlt_source(
            dlt_item,
            dataset_name,
            dataset_id,
            primary_key=primary_key,
            write_disposition=write_disposition,
            max_rows_per_table=max_rows_per_table,
            stored_manifest=await stored_table_manifest(
                source_name,
                dataset_name,
                dataset_id,
                user,
                primary_key=primary_key,
                column_value_columns=column_value_columns,
                temporal_columns=temporal_columns,
                source_label=getattr(dlt_item, SOURCE_LABEL_ATTR, None),
                node_set=kwargs.get("node_set"),
                # What a cursor has read past depends on the rows the query selects:
                # under another query the cursor says nothing, so the source is read whole.
                query=query if kwargs.get("cursor_columns") else None,
            ),
        )
        if rows.after_commit is not None:
            staged_cleanups.append(rows.after_commit)
        superseded = await _superseded_database_record(
            dlt_item, source_name, dataset_name, user, dataset_id, rows
        )
        if superseded is not None:
            superseded_manifests[superseded.id] = superseded.content_hash
        # A source read through its row state that continues from what is applied names
        # only what changed; any other load is the source, or the part of it that was read.
        continuing = rows.changes is not None and rows.changes.base is not None
        if not rows and rows.emptied_tables and not continuing:
            # Nothing arrived since cognee emptied the staged tables: the stored rows stand.
            continue
        if source_is_empty(rows):
            if write_disposition != "append":
                # A source the dataset holds no manifest for owes nothing.
                stored = await _stored_manifest(source_name, dataset_name, user, dataset_id)
                if stored is not None:
                    kept = _kept_empty_source(
                        stored, rows.loaded_tables, forget_empty_source, rows.source_tables
                    )
                    if kept is None:
                        emptied_manifests[stored.id] = stored.content_hash
                    else:
                        kept_empty_outcomes.append(kept)
            continue
        item = await _build_source_manifest_item(
            rows,
            source_name,
            dataset_name,
            user,
            column_value_columns=column_value_columns,
            temporal_columns=temporal_columns,
            source_label=getattr(dlt_item, SOURCE_LABEL_ATTR, None),
            # Nothing is built from a load that staged no row, so nothing is kept for it;
            # and a manifest of changes names no row it leaves as it is.
            unread=await _kept_stored_rows(
                source_name, dataset_name, user, dataset_id, rows, write_disposition
            )
            if rows and not continuing
            else None,
        )
        if item is not None:
            item.system_metadata[REMOVED_TABLES_KEY] = await _tables_left_in_graph(
                source_name, dataset_name, user, dataset_id, item
            )
            if item.data_id in manifest_data_ids:
                # Stable ids are seeded from (dataset, source name): two
                # resources sharing a name would silently overwrite each
                # other's manifest. Fail loudly instead of last-write-wins.
                raise ValueError(
                    f"Two DLT sources in one add() resolve to the same identity "
                    f"(dataset {dataset_name!r}, source {source_name!r}). "
                    "Give each source a unique name."
                )
            expanded_items.append(item)
            manifest_data_ids.add(item.data_id)

    # Manifest source names, collected before document items join the list.
    ingested_source_names = {item.system_metadata["source_name"] for item in expanded_items}
    expanded_items.extend(document_data_items)

    logger.info(
        "Resolved %d DLT source(s) into %d DataItem(s) (%d manifest(s), %d document(s)).",
        len(dlt_items),
        len(expanded_items),
        len(manifest_data_ids),
        len(document_data_items),
    )

    # --- Prepare the deferred post-commit step (orphan cleanup) --------------
    # Deletion of orphaned dlt rows is deferred to *after* the fresh rows are
    # committed by the add pipeline, to avoid a data-loss window: if ingestion
    # failed between deletion and commit, the orphans would be gone and the
    # replacements never stored. We return a coroutine for the caller to await
    # post-commit instead of deleting here.
    #
    # Relational sources skip cleanup for "append" (each run intentionally adds
    # new rows). Document sources forget the stored documents their sync found
    # stale: a row gone from staging (a tombstone, a replace that dropped it) or a
    # version replaced this run. The two paths are cleaned separately so an append
    # relational run never treats document rows as orphans, or vice versa.
    #
    # Each document source's loads are recorded last, once its rows are committed and
    # its stale documents handled: a failed add leaves them to be read again
    # (_settle_document_syncs).
    do_manifest_cleanup = write_disposition != "append" and bool(manifest_data_ids)
    do_document_cleanup = bool(document_syncs)

    orphan_cleanup: Callable[[], Any] | None = None
    if (
        do_manifest_cleanup
        or do_document_cleanup
        or emptied_manifests
        or superseded_manifests
        or kept_empty_outcomes
        or staged_cleanups
    ):

        async def _after_commit() -> str:
            for staged_cleanup in staged_cleanups:
                await staged_cleanup()
            outcomes = [DLT_CLEANUP_COMPLETED, *kept_empty_outcomes]
            if emptied_manifests or superseded_manifests:
                outcomes.append(
                    await _forget_sources(
                        {**emptied_manifests, **superseded_manifests},
                        dataset_name,
                        user,
                        dataset_id,
                    )
                )
            if do_manifest_cleanup:
                outcomes.append(
                    await _delete_dlt_orphans(
                        dataset_name,
                        user,
                        manifest_data_ids,
                        manifest_source_names=ingested_source_names,
                        dataset_id=dataset_id,
                    )
                )
            if do_document_cleanup:
                outcomes.append(
                    await _settle_document_syncs(document_syncs, dataset_name, user, dataset_id)
                )
            return worst_dlt_cleanup(*outcomes)

        orphan_cleanup = _after_commit

    result = non_dlt_items + expanded_items
    return result, orphan_cleanup


async def _normalize_structured_inputs(
    data_list: list,
    query: str | None,
    cursor_columns: dict[str, str] | None = None,
    primary_key: str | None = None,
) -> list:
    """Wrap auto-detected structured inputs in dlt sources.

    Connection strings become dlt sql_database sources; everything else
    passes through unchanged. CSV inputs are deliberately NOT handled here —
    the loader engine's dlt_csv_loader owns them inside the ingest pipeline
    (with localization of s3:// and file:// locations built in).

    Building a sql_database source connects to the database and reflects its
    schema, a blocking call that can wait out a connect timeout, so it runs in a
    worker thread (the operation-origin context travels with it).
    """
    import asyncio

    normalized = []
    for item in data_list:
        if isinstance(item, str) and is_connection_string(item):
            normalized.append(
                await asyncio.to_thread(
                    create_dlt_source_from_connection_string,
                    item,
                    query=query,
                    cursor_columns=cursor_columns,
                    primary_key=primary_key,
                )
            )
        else:
            normalized.append(item)
    return normalized


def _log_structured_inputs_without_dlt(data_list: list) -> None:
    """Warn when inputs that would auto-route to the DLT path are about to be
    ingested as plain documents because dlt is not installed. Only counts are
    logged — the inputs themselves may embed credentials (connection strings)."""
    csv_paths = 0
    connection_strings = 0
    csv_uploads = 0
    for item in data_list:
        if isinstance(item, str) and is_csv_path(item):
            csv_paths += 1
        elif isinstance(item, str) and is_connection_string(item):
            connection_strings += 1
        elif is_csv_upload(item):
            csv_uploads += 1
    total = csv_paths + connection_strings + csv_uploads
    if total:
        logger.warning(
            "dlt is not installed: %d structured input(s) (%d CSV path(s), %d connection "
            "string(s), %d CSV upload(s)) will be ingested as plain documents through the "
            "standard LLM pipeline instead of the DLT manifest path. Install the dlt extra "
            '(pip install "cognee[dlt]") to route them through DLT.',
            total,
            csv_paths,
            connection_strings,
            csv_uploads,
        )


async def _stored_manifest(source_name: str, dataset_name: str, user: User, dataset_id: UUID):
    """The manifest record the dataset holds for a table source, or None."""
    from cognee.modules.data.methods.get_dataset_data_by_ids import get_dataset_data_by_ids

    manifest_id = await get_unique_data_id(dlt_manifest_identifier(dataset_name, source_name), user)
    for record in await get_dataset_data_by_ids(dataset_id, [manifest_id]):
        scope = _metadata_scope(record.system_metadata)
        if scope is not None and scope[0] == "dlt_source":
            return record
    return None


async def _kept_stored_rows(
    source_name: str,
    dataset_name: str,
    user: User,
    dataset_id: UUID,
    rows: DltRows,
    write_disposition: str,
) -> dict | None:
    """The tables and rows of a source's stored manifest that this load does not replace,
    as ``{"tables": ..., "rows": ..., "partial_tables": ...}``; None when it replaces all.

    A load reads the tables it selected (a source loaded with some of its resources, a
    database read with a ``query`` on one table). What it read replaces what is stored
    for those tables, and says nothing about the others (``tables``), whose rows the new
    manifest keeps (``_carry_unread_rows``).

    A table cognee emptied in staging after an earlier ``replace`` load
    (``DltRows.emptied_tables``) holds only what a merge or append load staged since, so
    such a load is applied to the stored rows of the table (``partial_tables``): the ones
    it does not replace are kept too (``_rows_not_staged``).
    """
    stored = await _stored_manifest(source_name, dataset_name, user, dataset_id)
    if stored is None:
        return None
    # A table the source no longer has (dropped, or renamed) is not one to keep.
    stored_tables = set(stored.system_metadata["tables"])
    stored_tables -= tables_gone_from_source(stored_tables, rows.source_tables)
    partial = stored_tables & rows.emptied_tables
    if stored_tables <= rows.loaded_tables and not partial:
        return None
    manifest = await load_dlt_manifest(stored.raw_data_location)
    if "base" in manifest:
        # A manifest of changes names the rows that changed, not the rows of the source.
        raise InvalidDLTArgumentError(
            message=(
                f"This load reads part of DLT source '{source_name}' and has to be read "
                "whole (its output settings or tables changed since its last sync), so the "
                "rest of the source cannot be kept from what is stored. Load the whole "
                "source with write_disposition='replace'."
            )
        )
    unread_tables = {
        name: table
        for name, table in manifest["tables"].items()
        if name not in rows.loaded_tables and name in stored_tables
    }
    kept = [row for row in manifest["rows"] if row["table_name"] in unread_tables]
    for table_name in sorted(partial):
        kept.extend(
            _rows_not_staged(
                table_name,
                [row for row in manifest["rows"] if row["table_name"] == table_name],
                [row for row in rows if row.table_name == table_name],
                source_name,
                write_disposition,
            )
        )
    return {
        "tables": unread_tables,
        "rows": kept,
        "partial_tables": {name: manifest["tables"][name] for name in partial},
    }


def _rows_not_staged(
    table_name: str,
    stored_rows: list[dict],
    staged_rows: list[DltRowData],
    source_name: str,
    write_disposition: str,
) -> list[dict]:
    """The stored rows of a table emptied in staging that the staged rows do not replace.

    An ``append`` load adds rows: every stored row stays, less one staged again as it is.
    Any other load (``merge``) replaces a stored row by the staged row with its key, so
    the rows of the table have to be told apart by key: stored or staged rows that share
    one, or a key on other columns than the stored rows have, raise, since guessing would
    keep a replaced row or drop a kept one. A row deleted at the source is in no such
    load and stays until the next ``replace`` load.
    """
    if write_disposition == "append":
        staged = {(row.primary_key_value, row.content_hash) for row in staged_rows}
        return [
            row
            for row in stored_rows
            if (row["primary_key_value"], row["content_hash"]) not in staged
        ]

    def unmatched(reason: str) -> InvalidDLTArgumentError:
        return InvalidDLTArgumentError(
            message=(
                f"Table '{table_name}' of DLT source '{source_name}' was loaded with "
                "write_disposition='replace' before, which leaves no row of it in staging, "
                f"so this '{write_disposition}' load is applied to the rows cognee stored. "
                f"They cannot be matched by key: {reason}. Load the source with "
                "write_disposition='replace' instead."
            )
        )

    stored_keys = [row["primary_key_value"] for row in stored_rows]
    staged_keys = [row.primary_key_value for row in staged_rows]
    for kind, keys in (("stored", stored_keys), ("staged", staged_keys)):
        if len(set(keys)) != len(keys):
            raise unmatched(f"several {kind} rows share a key")
    if stored_rows and staged_rows:
        stored_key, staged_key = (
            stored_rows[0]["primary_key_column"],
            ", ".join(staged_rows[0].primary_key_columns),
        )
        if stored_key != staged_key:
            raise unmatched(
                f"the stored rows are keyed on '{stored_key}' and the staged ones on '{staged_key}'"
            )
    replaced = set(staged_keys)
    return [row for row in stored_rows if row["primary_key_value"] not in replaced]


def _carry_unread_rows(
    unread: dict, fk_lookup: dict, key_columns: dict[str, list[str]], column_lookup
) -> list[dict]:
    """The stored rows a load does not replace (``_kept_stored_rows``), as they go into
    the new manifest.

    A row is kept as it was stored. Its foreign keys into a table that was read are
    pointed at the rows the manifest now holds for it, by the value recorded with each
    (a row's node id changes with its content), and one whose target is gone is dropped,
    as it would be had the row been read. A target that is a kept row itself, which no
    index of the rows just read finds (a foreign key to a UNIQUE column), stays.
    """
    kept_node_ids = {stored_row["node_id"] for stored_row in unread["rows"]}
    rows = []
    for stored_row in unread["rows"]:
        references = []
        for reference in stored_row["fk_references"]:
            target_table = reference["target_table"]
            if target_table not in unread["tables"]:
                value = reference["target_pk_value"]
                if reference["target_column"] == ", ".join(key_columns.get(target_table, [])):
                    node_id = fk_lookup.get((target_table, value))
                else:
                    columns = tuple(reference["target_column"].split(", "))
                    node_id = column_lookup(target_table, columns).get(value)
                if node_id is None:
                    if reference["target_node_id"] not in kept_node_ids:
                        continue
                    node_id = reference["target_node_id"]
                reference = {**reference, "target_node_id": str(node_id)}
            references.append(reference)
        rows.append({**stored_row, "fk_references": references})
    return rows


def _carry_waiting_rows(changes, fk_lookup: dict, key_columns: dict[str, list[str]]) -> list:
    """The rows of the manifest that waits for cognify which this sync did not read
    (``SourceChanges.carried_rows``), as they go into the new manifest.

    A row is kept as that manifest holds it. Its foreign key to a row this sync read is
    pointed at the node that row has now, by the value recorded with it, and one to a row
    this sync found gone is dropped, as it would be had the row been read.
    """
    gone = {row.node_id for row in changes.removed} | changes.dropped_node_ids
    rows = []
    for stored_row in changes.carried_rows:
        references = []
        for reference in stored_row["fk_references"]:
            target_table = reference["target_table"]
            node_id = None
            if reference["target_column"] == ", ".join(key_columns.get(target_table, [])):
                node_id = fk_lookup.get((target_table, reference["target_pk_value"]))
            if node_id is not None:
                reference = {**reference, "target_node_id": str(node_id)}
            elif reference["target_node_id"] in gone:
                continue
            references.append(reference)
        rows.append({**stored_row, "fk_references": references})
    return rows


def _kept_empty_source(
    stored,
    loaded_tables: frozenset[str],
    forget: bool,
    source_tables: frozenset[str] | None = None,
) -> str | None:
    """Why the manifest ``stored`` of a source that loaded empty is kept, as a
    ``DLT_CLEANUP_*`` outcome; None when it is to be forgotten.

    Zero rows prove nothing about a table the load did not read, so a manifest holding
    one is kept whole (a source loaded with some of its resources selected), unless the
    source no longer has the table (``source_tables``, ``tables_gone_from_source``). An empty
    read of every table is still what a table truncated for a reload, a wrong database
    or a permission that hides the rows looks like, so the caller says it is real
    (``forget_empty_source``).

    A table dlt made of a nested value is read with its table: an empty load stages the
    table and none of the tables its rows' lists went to (``tables_not_among``).
    """
    stored_tables = set(stored.system_metadata["tables"])
    still_in_source = stored_tables - tables_gone_from_source(stored_tables, source_tables)
    if tables_not_among(still_in_source, loaded_tables):
        return DLT_CLEANUP_SKIPPED_EMPTY_PARTIAL_READ
    if not forget:
        return DLT_CLEANUP_SKIPPED_EMPTY_SOURCE
    return None


async def _tables_left_in_graph(
    source_name: str, dataset_name: str, user: User, dataset_id: UUID, item: DataItem
) -> list[str]:
    """The tables the graph may hold a node for that the new manifest ``item`` no longer
    has (``REMOVED_TABLES_KEY``): the ones the stored manifest has, and the ones it was
    to remove itself while cognify has not built it."""
    from cognee.modules.pipelines.models.DataItemStatus import is_item_stamped
    from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME

    stored = await _stored_manifest(source_name, dataset_name, user, dataset_id)
    if stored is None:
        return []
    metadata = stored.system_metadata or {}
    earlier = set(metadata.get("tables", []))
    if not is_item_stamped(stored, COGNIFY_PIPELINE_NAME, dataset_id):
        earlier |= set(metadata.get(REMOVED_TABLES_KEY, []))
    return sorted(earlier - set(item.system_metadata["tables"]))


async def _superseded_database_record(
    dlt_item, source_name: str, dataset_name: str, user: User, dataset_id: UUID, rows: DltRows
):
    """The record a database left under the name all databases shared
    (``LEGACY_DATABASE_SOURCE_NAME``), when this sync is to forget it; else None.

    Every connection-string source was stored under one name, so a database added before
    each got a name of its own has a record this sync does not find, with the rows as
    they were then. That record names no database. It is taken for this one's when every
    table it lists is a table of this database, and forgotten once the record under the
    database's own name is built, so the database is never absent from the graph. A
    record with another table may be a source of the caller's own that dlt names the
    same: it is kept, and said.
    """
    from cognee.modules.pipelines.models.DataItemStatus import is_item_stamped
    from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME

    if (
        getattr(dlt_item, SOURCE_NAME_ATTR, None) is None
        or source_name == LEGACY_DATABASE_SOURCE_NAME
    ):
        return None
    legacy = await _stored_manifest(LEGACY_DATABASE_SOURCE_NAME, dataset_name, user, dataset_id)
    if legacy is None:
        return None
    tables = rows.source_tables
    if tables is None:
        tables = frozenset(name.split(".")[-1] for name in rows.loaded_tables)
    other_tables = tables_gone_from_source(legacy.system_metadata["tables"], tables)
    if other_tables:
        logger.warning(
            "Dataset '%s' holds a database source stored under the name every database "
            "shared before ('%s'), with table(s) %s that the database synced now does not "
            "have. It is kept: if it is what an earlier release stored for a database, its "
            "rows are no longer updated, and forgetting it removes them.",
            dataset_name,
            LEGACY_DATABASE_SOURCE_NAME,
            sorted(other_tables),
        )
        return None
    own = await _stored_manifest(source_name, dataset_name, user, dataset_id)
    if own is None or not is_item_stamped(own, COGNIFY_PIPELINE_NAME, dataset_id):
        logger.info(
            "Dataset '%s': the record an earlier release stored for this database under "
            "'%s' is forgotten by the first sync after cognify built the database's own.",
            dataset_name,
            LEGACY_DATABASE_SOURCE_NAME,
        )
        return None
    return legacy


async def _forget_sources(
    emptied: dict[UUID, str], dataset_name: str, user: User, dataset_id: UUID
) -> str:
    """Forget the manifests of sources that loaded empty or that another record took the
    place of, each only while it still has the content hash it had when its source was
    read. Returns the outcome (``_delete_dlt_orphans``).

    Checked under the dataset lock: a sync that refilled the source since stored another
    manifest under the same id, which is not this load's to delete.
    """
    from cognee.infrastructure.locks import dataset_lock
    from cognee.modules.data.methods.get_dataset_data_by_ids import get_dataset_data_by_ids

    async with dataset_lock(dataset_id):
        unchanged = {
            record.id
            for record in await get_dataset_data_by_ids(dataset_id, list(emptied))
            if record.content_hash == emptied[record.id]
        }
        if not unchanged:
            return DLT_CLEANUP_COMPLETED
        return await _delete_dlt_orphans(
            dataset_name,
            user,
            set(),
            sources=("dlt_source",),
            dataset_id=dataset_id,
            candidate_ids=unchanged,
        )


async def _build_source_manifest_item(
    rows: list[DltRowData],
    source_name: str,
    dataset_name: str,
    user: User,
    column_value_columns: dict | None = None,
    temporal_columns: dict | None = None,
    source_label: str | None = None,
    unread: dict | None = None,
) -> DataItem | None:
    """Build a single manifest DataItem describing a whole DLT source.

    ``unread`` holds the tables and rows of the source's stored manifest that this load
    does not replace (``_kept_stored_rows``): the rows are kept as stored, so a load of
    some of a source's tables replaces those tables only, and a merge or append load of a
    table emptied in staging the rows it staged only. A new row's foreign key to a kept
    row finds its target when it references the table's key; one that references another
    column (a UNIQUE column) does not, since a manifest keeps a row's key and text, not
    its cells.

    ``source_label`` names the database a connection-string source reads
    (``SOURCE_LABEL_ATTR``); the manifest records it so the source's table nodes
    can name it.

    Rows are deduplicated by identity (table, pk_value, content_hash) — DLT
    child tables can contain rows that are byte-identical once dlt bookkeeping
    columns are stripped. Each unique row keeps a stable ``node_id`` (the same
    id the legacy per-row ingestion used as its Data id) so the graph/vector
    node ids match the previous per-row pipeline output.

    ``column_value_columns`` selects cells to record for ColumnValue node
    emission ({"table": ["col", ...]}, "*" wildcards); None falls back to the
    ``dlt_column_value_columns`` ingestion config setting. ``temporal_columns``
    selects the date cells that become Timestamp edges the same way (default
    setting ``dlt_temporal_columns``: every date cell).

    Rows read through their row state (``DltRows.changes``) make a manifest of the
    whole source as any other rows do, or one of changes (version 2): the changed rows,
    each with the nodes it replaces, and the nodes to delete. Either is recorded with
    the row state as waiting for cognify.
    A source with no change keeps the manifest it has.
    """
    if not rows and getattr(getattr(rows, "changes", None), "base", None) is None:
        return None

    if column_value_columns is None:
        column_value_columns = get_ingestion_config().dlt_column_value_columns
    if temporal_columns is None:
        temporal_columns = get_ingestion_config().dlt_temporal_columns

    changes = getattr(rows, "changes", None)
    if changes is not None and changes.base is not None:
        if not rows and not changes.removed and not changes.dropped_node_ids:
            return await _stored_manifest_item(changes.stored, source_name, dataset_name, user)
        # The unchanged rows a foreign key finds by a UNIQUE column take part in resolving
        # it, under the node ids applied for them. The manifest does not show them.
        rows = [*rows, *changes.kept_rows]

    dlt_db_name = rows[0].dlt_db_name if rows else changes.staged.dlt_db_name
    unique_rows = _dedupe_rows(rows, source_name)

    # Stable per-row node ids via the shared identifier formula. FK lookup
    # maps (table, pk_value) → node_id; when multiple rows share a PK value,
    # the last one wins (best-effort).
    node_ids: dict[tuple[str, str, str], UUID] = dict(
        zip(
            unique_rows,
            await get_unique_data_ids(
                [_dlt_row_identifier(row) for row in unique_rows.values()], user
            ),
        )
    )

    if changes is not None:
        for key, row in unique_rows.items():
            applied_id = changes.node_ids.get((row.table_name, row.row_key))
            if applied_id is not None:
                node_ids[key] = UUID(applied_id)

    # The unchanged rows that changed ones point at by their table's key are not read:
    # the row records name their nodes.
    fk_lookup: dict[tuple[str, str], UUID] = (
        {target: UUID(node_id) for target, node_id in changes.target_node_ids.items()}
        if changes is not None
        else {}
    )
    shadowed: dict[str, int] = {}
    seen_keys: set[tuple[str, str]] = set()
    kept = (
        {(row.table_name, row.row_key) for row in changes.kept_rows}
        if changes is not None
        else set()
    )
    for key, row in unique_rows.items():
        fk_key = (row.table_name, row.primary_key_value)
        if fk_key in seen_keys:
            shadowed[row.table_name] = shadowed.get(row.table_name, 0) + 1
        seen_keys.add(fk_key)
        fk_lookup[fk_key] = node_ids[key]
    for table_name, count in shadowed.items():
        logger.warning(
            "Table '%s': %d rows share a primary key value with an earlier row; a foreign "
            "key to such a value resolves to the last of those rows.",
            table_name,
            count,
        )
    # The columns each table's rows are keyed on: an FK to those finds its target
    # row through fk_lookup; an FK to other columns through an index of their values.
    key_columns = {row.table_name: row.primary_key_columns for row in unique_rows.values()}
    if changes is not None:
        # Every staged table has a key, also one none of these rows belongs to.
        for table_name, table in changes.tables.items():
            key_columns.setdefault(table_name, table["primary_key"].split(", "))
    carried_rows = changes.carried_rows if changes is not None else []
    # The rows of the waiting manifest this sync did not read are targets too.
    for stored_row in carried_rows:
        fk_lookup.setdefault(
            (stored_row["table_name"], stored_row["primary_key_value"]),
            UUID(stored_row["node_id"]),
        )
    if unread is not None:
        # The stored rows this load does not replace are targets too. A row just read
        # comes first where an append load left both under one key.
        for stored_row in unread["rows"]:
            table_name = stored_row["table_name"]
            fk_lookup.setdefault(
                (table_name, stored_row["primary_key_value"]), UUID(stored_row["node_id"])
            )
            key_columns.setdefault(table_name, stored_row["primary_key_column"].split(", "))
    rows_of: dict[str, list[tuple[DltRowData, UUID]]] = {}
    for key, row in unique_rows.items():
        rows_of.setdefault(row.table_name, []).append((row, node_ids[key]))
    column_indexes: dict[tuple[str, tuple[str, ...]], dict] = {}

    def column_lookup(table_name: str, columns: tuple[str, ...]) -> dict:
        if (table_name, columns) not in column_indexes:
            column_indexes[(table_name, columns)] = _column_index(
                rows_of.get(table_name, []), columns
            )
        return column_indexes[(table_name, columns)]

    tables: dict[str, dict] = {}
    manifest_rows: list[dict] = []
    # (source_table, fk_column, ref_table, fk_value) for FKs whose target row
    # was not loaded — collected here and reported once after the loop.
    missing_fk_targets: list[tuple[str, str, str, str]] = []
    # (source_table, fk_columns, ref_table, ref_columns) for FKs to a UNIQUE column
    # whose value several loaded rows hold.
    ambiguous_fks: set[tuple[str, str, str, str]] = set()
    for key, row in unique_rows.items():
        if row.table_name not in tables:
            tables[row.table_name] = {
                "schema_info": row.schema_info,
                "foreign_keys": row.foreign_keys,
                "dlt_db_name": row.dlt_db_name,
            }

        if (row.table_name, row.row_key) in kept:
            continue
        record = manifest_row(
            row,
            node_ids[key],
            _resolve_fk_references(
                row, fk_lookup, missing_fk_targets, key_columns, column_lookup, ambiguous_fks
            ),
            column_value_columns=column_value_columns,
            temporal_columns=temporal_columns,
        )
        if changes is not None:
            # The nodes the graph may hold for the row as it was: deleted, and the edges
            # other rows had to them written again to this one.
            replaced = changes.replaces.get((row.table_name, row.row_key), set()) - {
                record["node_id"]
            }
            if replaced:
                record["replaces"] = sorted(replaced)
        manifest_rows.append(record)

    _report_missing_fk_targets(missing_fk_targets, set(key_columns))
    for src, col, ref, ref_col in sorted(ambiguous_fks):
        logger.warning(
            "Foreign key %s.%s -> %s.%s skipped values that several rows of '%s' hold; "
            "a foreign key must reference a unique column, so none of them is linked.",
            src,
            col,
            ref,
            ref_col,
            ref,
        )

    if carried_rows:
        manifest_rows.extend(_carry_waiting_rows(changes, fk_lookup, key_columns))
    if unread is not None:
        tables.update(unread["tables"])
        # A table emptied in staging keeps what was stored for it only when this load
        # staged none of its rows.
        for table_name, table in unread.get("partial_tables", {}).items():
            tables.setdefault(table_name, table)
        manifest_rows.extend(_carry_unread_rows(unread, fk_lookup, key_columns, column_lookup))

    # Deterministic ordering so the manifest content hash is stable across
    # re-ingests of unchanged data (content change drives reprocessing).
    manifest_rows.sort(key=lambda r: (r["table_name"], r["node_id"]))

    manifest = {
        "version": 1,
        "source_name": source_name,
        "tables": tables,
        "rows": manifest_rows,
    }
    row_count = len(manifest_rows)
    if changes is not None and changes.base is not None:
        # A manifest of changes: the rows to examine, the nodes to delete, and what it
        # no longer shows of the source, which is every table and its size.
        emitted_ids = {row["node_id"] for row in manifest_rows}
        manifest.update(
            version=2,
            base=changes.base,
            tables=changes.tables,
            removed=sorted(
                (
                    changes.dropped_node_ids
                    | {row.node_id for row in changes.removed}
                    | {node_id for row in manifest_rows for node_id in row.get("replaces", [])}
                )
                - emitted_ids
            ),
        )
        row_count = sum(table["row_count"] for table in changes.tables.values())
    if source_label:
        manifest["source_label"] = source_label
    manifest_text = json.dumps(manifest, sort_keys=True, separators=(",", ":"), default=str)
    # The tables the record says the source has: a manifest of changes shows the tables
    # its load staged, which may be some of them, so the ones recorded before stay.
    record_tables = set(manifest["tables"])
    if changes is not None and changes.base is not None:
        record_tables |= set((changes.stored.system_metadata or {}).get("tables", [])) - set(
            changes.gone_tables
        )
    record_tables = sorted(record_tables)
    # A manifest that keeps stored rows (``unread``) leaves rows applied that the row
    # records, which were started over for it, do not name. Recorded, they would pass for
    # the source and a later sync would take the kept rows for new; left empty, the next
    # sync reads the source whole.
    if changes is not None and unread is None:
        from cognee.modules.data.content_hash import compute_content_hash

        await changes.record(
            compute_content_hash(manifest_text),
            [
                {
                    "table_name": row.table_name,
                    "row_key": row.row_key,
                    "detection_hash": row.detection_hash,
                    "node_id": str(node_ids[key]),
                }
                for key, row in unique_rows.items()
                if (row.table_name, row.row_key) not in kept
            ],
        )

    # The data_id is STABLE — seeded from (dataset, source name) with no
    # content hash — so a changed source updates its Data row in place instead
    # of orphaning it (which left the source absent from the graph between add
    # and cognify). A re-add of an unchanged source keeps the completed record
    # as it is; a changed one replaces its content, so the next cognify builds
    # the source again (the whole source: its rows are not updated one by one).
    # Renaming a source (or dataset) changes this identity and is remove + add,
    # a one-time full rebuild, by design.
    data_id = await get_unique_data_id(dlt_manifest_identifier(dataset_name, source_name), user)

    return DataItem(
        data=manifest_text,
        replaces_stored=await _stored_manifest_differs(data_id, manifest_text),
        label=f"dlt_source:{source_name}",
        system_metadata={
            "source": "dlt_source",
            "source_name": source_name,
            "dlt_db_name": dlt_db_name,
            "tables": record_tables,
            "row_count": row_count,
        },
        data_id=data_id,
    )


def source_is_empty(rows) -> bool:
    """Whether a load staged tables of a table source that hold no row: a confirmed empty
    read of them.

    A run that staged no table is not one, and neither is a source read through its row
    state that has no change to show. The tables counted are the ones this load staged:
    the manifest of a source read by its changes also lists the tables it did not stage.
    """
    if rows or not rows.loaded_tables:
        return False
    changes = getattr(rows, "changes", None)
    if changes is None or changes.base is None:
        return True
    return not any(
        table["row_count"] for name, table in changes.tables.items() if name in rows.loaded_tables
    )


async def stored_table_manifest(
    source_name: str,
    dataset_name: str,
    dataset_id: UUID,
    user: User,
    node_set: list[str] | None = None,
    **settings,
) -> StoredManifest | None:
    """What cognee stores for a table source, for a sync that reads only what changed.

    ``settings`` is whatever decides what is emitted for a row; unset ones take their
    configured defaults, as building the manifest does. None when the graph keeps no
    record of which row wrote what, so the rows of a source cannot be replaced one by
    one: the source is then read and built whole, as before.

    ``node_set`` is the one this add gives the source (None keeps the stored one). Every
    row of a source belongs to its node sets, so under another one the source is built
    whole: a manifest of changes would leave the rows it does not name in the old ones.
    """
    from cognee.infrastructure.databases.graph import get_graph_engine
    from cognee.infrastructure.databases.provenance.markers import stores_provenance_in_graph
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.infrastructure.databases.unified import get_unified_engine
    from cognee.modules.data.models import Data
    from cognee.modules.engine.models.node_set import parse_node_set_names
    from cognee.modules.pipelines.models.DataItemStatus import is_item_stamped
    from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME

    unified = await get_unified_engine()
    graph = await get_graph_engine()
    # An empty graph is marked as keeping ownership by its first write.
    if not unified.supports_graph_provenance_delete() or not (
        await stores_provenance_in_graph(graph) or await graph.is_empty()
    ):
        return None

    config = get_ingestion_config()
    defaults = {
        "column_value_columns": config.dlt_column_value_columns,
        "temporal_columns": config.dlt_temporal_columns,
    }
    settings = {
        name: defaults.get(name) if value is None else value for name, value in settings.items()
    }
    data_id = await get_unique_data_id(dlt_manifest_identifier(dataset_name, source_name), user)
    async with get_relational_engine().get_async_session() as session:
        stored = await session.get(Data, data_id)
    if stored is None:
        return StoredManifest(source_name, None, False, settings)
    other_node_set = node_set is not None and sorted(node_set) != sorted(
        parse_node_set_names(stored.node_set)
    )
    marks = stored.system_metadata or {}
    completed = is_item_stamped(stored, COGNIFY_PIPELINE_NAME, dataset_id)
    # A run that moved edges and did not complete may have lost them.
    if other_node_set or marks.get(REBUILD_KEY) or (marks.get(MOVED_LINKS_KEY) and not completed):
        return StoredManifest(source_name, None, False, settings, exists=True)
    # The hash of the manifest text, which is the record's content for a source that is
    # added as a manifest and the text derived from the file for a CSV file.
    return StoredManifest(
        source_name,
        stored.raw_content_hash,
        completed,
        settings,
        raw_data_location=stored.raw_data_location,
        system_metadata=stored.system_metadata,
        exists=True,
    )


async def _stored_manifest_item(
    stored: StoredManifest, source_name: str, dataset_name: str, user: User
) -> DataItem:
    """The manifest already stored for a source that has no change to show: the same
    content under the same id, so the add keeps the record as it is."""
    from cognee.infrastructure.files.utils.open_data_file import open_data_file

    async with open_data_file(stored.raw_data_location, mode="r", encoding="utf-8") as file:
        manifest_text = file.read()
    return DataItem(
        data=manifest_text,
        label=f"dlt_source:{source_name}",
        system_metadata=stored.system_metadata,
        data_id=await get_unique_data_id(dlt_manifest_identifier(dataset_name, source_name), user),
    )


async def _stored_manifest_differs(data_id: UUID, manifest_text: str) -> bool:
    """Whether a manifest is stored under ``data_id`` with other content than this one.

    The content hash is the one ingestion records for the manifest text, so an unchanged
    source compares equal and its re-add is skipped as before.
    """
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.content_hash import compute_content_hash
    from cognee.modules.data.models import Data

    async with get_relational_engine().get_async_session() as session:
        stored = await session.get(Data, data_id)
    return stored is not None and str(stored.content_hash) != compute_content_hash(manifest_text)


def manifest_row(
    row: DltRowData,
    node_id: UUID | str,
    fk_references: list,
    *,
    column_value_columns: dict | None,
    temporal_columns: dict | None,
) -> dict:
    """One row as a source manifest records it: its node id, its text, the rows its foreign
    keys resolve to and the cells that become value and time nodes."""
    record = {
        "node_id": str(node_id),
        "table_name": row.table_name,
        "primary_key_column": ", ".join(row.primary_key_columns),
        "primary_key_value": row.primary_key_value,
        "content_hash": row.content_hash,
        "text": _build_schema_context_text(row),
        "fk_references": fk_references,
    }
    timestamps = temporal_cells(row, temporal_columns)
    if timestamps:
        record["timestamps"] = timestamps
    # A date cell that anchors to a Timestamp is already a shared node for
    # its value, so it is not a ColumnValue as well: one node per cell.
    column_values = {
        column: value
        for column, value in _selected_column_values(row, column_value_columns).items()
        if column not in timestamps
    }
    if column_values:
        record["column_values"] = column_values
    return record


# ---------------------------------------------------------------------------
# Helpers (moved from ingest_data.py)
# ---------------------------------------------------------------------------


def _dedupe_rows(rows: list[DltRowData], source_name: str) -> dict[tuple, DltRowData]:
    """Deduplicate rows by identity (table, pk_value, content_hash).

    DLT child tables can contain rows that are byte-identical once dlt
    bookkeeping columns are stripped. The last occurrence wins, matching the
    previous FK-target behavior for duplicate keys.
    """
    unique_rows: dict[tuple[str, str, str], DltRowData] = {}
    duplicates = 0
    for row in rows:
        key = (row.table_name, row.primary_key_value, row.content_hash)
        if key in unique_rows:
            duplicates += 1
        unique_rows[key] = row

    if duplicates:
        logger.info(
            "Source '%s': collapsed %d duplicate row(s) into %d unique row(s).",
            source_name,
            duplicates,
            len(unique_rows),
        )

    return unique_rows


def _selected_column_values(dlt_row: DltRowData, selection: dict | None) -> dict:
    """Pick row cells that should become shared ColumnValue graph nodes.

    ``selection`` maps table name to a column list; "*" is a wildcard for
    either side. Primary-key and foreign-key columns are excluded (they are
    row identity and edges already), as are null and empty values. A positive
    ``dlt_max_column_value_length`` (default 0 = unlimited) additionally
    skips values longer than the bound.
    """
    if not selection:
        return {}
    max_value_length = get_ingestion_config().dlt_max_column_value_length

    fk_columns = {fk.get("column", "") for fk in dlt_row.foreign_keys}
    picked = {}
    for column, value in dlt_row.row_data.items():
        if column in dlt_row.primary_key_columns or column in fk_columns:
            continue
        if not column_selected(selection, dlt_row.table_name, column):
            continue
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        if max_value_length and len(text) > max_value_length:
            continue
        picked[column] = text
    return picked


def _dlt_row_identifier(row: DltRowData) -> str:
    """Stable identifier for a dlt row, used to derive a deterministic data_id.

    Includes ``content_hash`` so that unchanged rows keep the same data_id
    across runs (no re-ingest/re-cognify) while edited rows get a fresh one.

    The source is not part of it: rows that agree on table, key value and content share one
    Data id, whether they are two rows of a table under a caller key that repeats or one row
    of two sources staging the same table name. The Data row keeps the first source's tag,
    so the other source reads that row by id on every sync (a cost, not a loss).
    """
    return f"dlt:{row.table_name}:{row.primary_key_value}:{row.content_hash}"


def _document_identifier(source_tag: str, row: DltRowData) -> str:
    """Identifier of a document by the record it renders, with no content in it.

    The source, its table, the record's key (the caller's ``primary_key``) and its own id:
    an edited record is the same document, and two sources that stage the same table name
    and key are two documents. Both the key and the id, because either alone can repeat in
    a table: the id under another merge key, the key when it fell back to a column that is
    not one.
    """
    return f"dlt_document:{source_tag}:{row.table_name}:{row.primary_key_value}:{_external_id(row)}"


def document_revision(item: DataItem) -> str:
    """Hash of what cognee renders from a document row: its text, its url and its node sets.

    Not the row's content hash, which covers every column: a column cognee does not render
    (a new field of a connector, a first non-null value) changes nothing about the
    document, so it must not make the document look edited. The place of the row in its
    source's tree is left out too: a moved row is the same revision (``_refresh_row_metadata``
    writes the new place).
    """
    rendered = {
        "text": item.data,
        "url": item.system_metadata.get("url"),
        "node_set": row_node_set(item),
    }
    return hashlib.sha256(json.dumps(rendered, sort_keys=True).encode()).hexdigest()


def row_node_set(item: DataItem) -> list[str]:
    """The node sets a document row names, as recorded on its document
    (``ROW_NODE_SET_KEY``)."""
    return sorted(item.node_set or [])


def _external_id(row: DltRowData) -> str | None:
    """The record id a document stores as ``external_id``; None for a row that has none."""
    return str(row.row_data["id"]) if row.row_data.get("id") else None


# ``system_metadata`` keys of a document-source row. The record key is the row's key under
# the caller's ``primary_key``, which says which record a stored document renders. The
# revision is the hash of what cognee renders from the row the document was built from
# (``document_revision``), kept apart from the document's id. The pending revision is that
# hash of a newer row that waits in staging: the document still holds the revision before,
# and the next cognify builds the new one from the staged row
# (``pending_document_revisions``). The row's own node sets are kept beside the revision:
# an edit that changes them cannot be applied chunk by chunk, and the revision alone does
# not say whether it did.
RECORD_KEY = "record_key"
REVISION_KEY = "revision"
ROW_NODE_SET_KEY = "row_node_set"
PENDING_REVISION_KEY = "pending_revision"


@dataclass(frozen=True)
class _StoredDocument:
    """A stored document of a source: its id, the record it renders, the revision of that
    record's row it holds and the one that waits for it.

    ``record_key`` and ``revision`` are None for a document stored before they were
    recorded; its id then says which content it holds (``_dlt_row_identifier``).
    """

    id: UUID
    record_key: str | None = None
    revision: str | None = None
    pending_revision: str | None = None


@dataclass(frozen=True)
class _DocumentIdentity:
    """The id a staged row is stored under, and how the row stands to the document stored
    there.

    ``pending``: the document holds another revision, so the row is not added and waits as
    the document's pending revision. ``withdrawn``: the document holds the row's revision
    and another one waits for it (an edit undone before it was built), which no longer does.
    """

    data_id: UUID
    pending: bool = False
    withdrawn: bool = False


@dataclass(frozen=True)
class _DocumentSync:
    """One document source's part of an add: what to store, and what it replaced or lost.

    ``loads`` are the (table, dlt load) pairs its staged rows carry, recorded once the add
    committed; None when the source staged no table, so there is nothing to record.
    ``seen`` are the ids of the source's stored documents when the sync resolved.
    ``revisions`` is the revision of each row the sync resolved, by the id it is stored
    under.
    """

    items: list[DataItem]
    fresh_ids: set[UUID]
    stale_ids: set[UUID]
    scopes: set[tuple[str, str]]
    staged: StagedSource
    loads: frozenset[tuple[str, str]] | None
    seen: frozenset[UUID] = frozenset()
    revisions: dict[UUID, str] = field(default_factory=dict)
    # For a source that blanks its staged text (``BLANK_STAGED_CONTENT_ATTR``): the staged
    # row, as (table, row id, content), of each document the sync added or found stored
    # as read.
    to_blank: dict[UUID, tuple[str, Any, Any]] = field(default_factory=dict)


async def _sync_document_source(
    dlt_item,
    dataset_name: str,
    user: User,
    dataset_id: UUID,
    *,
    primary_key: str,
    write_disposition: str | None,
) -> _DocumentSync:
    """Stage a document source and resolve the staged rows the dataset may not hold.

    Those carry a dlt load cognee has not committed into the dataset, or their key has
    no stored document (forgotten here, an add that failed) or two. The rest were read
    and committed by an earlier sync. A row keeps the id of the document stored for its
    record (``_document_identities``). A row whose document holds another revision is not
    added: the document is marked as having a pending revision, which the next cognify
    builds from the staged row, so the revision before stays searchable until then.
    Stale: stored documents whose row left staging, and any other document of a row read
    again. A table holding a document with no external id is compared whole.
    """
    source_tag = document_source_tag(dlt_item)
    staged = await stage_dlt_source(
        dlt_item, dataset_name, dataset_id, primary_key, write_disposition
    )
    if not staged.schema:
        return _DocumentSync([], set(), set(), set(), staged, loads=None)
    committed = await committed_document_loads(staged, dataset_id)
    stored = await _stored_documents(dataset_id, source_tag, set(staged.schema))
    snapshot = await staged_document_keys(staged)
    unkeyed = {table for table, key in stored if key is None}
    keys = {
        table: None if table in unkeyed else table_keys for table, table_keys in snapshot.items()
    }

    to_read = {
        table: None if table_keys is None else _document_read(table, table_keys, committed, stored)
        for table, table_keys in keys.items()
    }
    # A row whose text was blanked is no document to build: what it said is in the
    # document stored for it, or was forgotten with it. The record is still there, so
    # the document stored for it is not one whose row is gone.
    rows, blanked_keys = [], set()
    for row in await read_staged_documents(staged, to_read, primary_key):
        if row.row_data.get("content") != BLANKED_CONTENT:
            rows.append(row)
        elif _external_id(row) is not None:
            blanked_keys.add((row.table_name, _external_id(row)))
    blanks = blanks_staged_content(dlt_item)
    rendered = [_build_document_data_item(row, None, source_tag) for row in rows]
    revisions = [document_revision(item) for item in rendered]
    identities = await _document_identities(rows, revisions, stored, source_tag, user, dataset_id)
    items = []
    for row, item, revision, identity in zip(rows, rendered, revisions, identities):
        if identity.pending:
            continue
        item.data_id = identity.data_id
        item.system_metadata[RECORD_KEY] = row.primary_key_value
        item.system_metadata[REVISION_KEY] = revision
        item.system_metadata[ROW_NODE_SET_KEY] = row_node_set(item)
        items.append(item)
    await _refresh_row_metadata(items, dataset_id)
    await _mark_pending_revisions(
        {
            identity.data_id: {
                RECORD_KEY: row.primary_key_value,
                PENDING_REVISION_KEY: revision if identity.pending else None,
                BLANK_STAGED_KEY: True if identity.pending and blanks else None,
            }
            for row, revision, identity in zip(rows, revisions, identities)
            if identity.pending or identity.withdrawn
        },
        dataset_id,
    )

    fresh_ids = {identity.data_id for identity in identities}
    # Keyed as stored documents are (external id), not by the caller's primary key.
    read_keys = {(row.table_name, _external_id(row)) for row in rows}
    stale_ids = {
        document.id
        for (table, key), documents in stored.items()
        if (table, key) not in blanked_keys
        and _replaced_or_gone(keys[table], table, key, read_keys)
        for document in documents
        if document.id not in fresh_ids
    }
    return _DocumentSync(
        items=items,
        fresh_ids=fresh_ids,
        stale_ids=stale_ids,
        scopes={(source_tag, table) for table in staged.schema},
        staged=staged,
        loads=frozenset(
            (table, load)
            for table, table_keys in snapshot.items()
            if table_keys
            for _, load in table_keys.values()
        ),
        seen=frozenset(document.id for documents in stored.values() for document in documents),
        revisions={identity.data_id: revision for revision, identity in zip(revisions, identities)},
        to_blank={
            identity.data_id: (
                row.table_name,
                row.row_data.get(DOCUMENT_ID_COLUMN),
                row.row_data.get("content"),
            )
            for row, identity in zip(rows, identities)
            if blanks and not identity.pending
        },
    )


def _document_read(
    table: str, table_keys: dict, committed: set[tuple[str, str]], stored: dict
) -> DocumentRead:
    """A keyed table's rows to read: every row of a load cognee has not committed, by load,
    and by id the rows of committed loads whose key has no stored document or two."""
    uncommitted = {load for _, load in table_keys.values() if (table, load) not in committed}
    return DocumentRead(
        loads=sorted(uncommitted),
        ids=[
            raw_id
            for key, (raw_id, load) in table_keys.items()
            if load not in uncommitted and len(stored.get((table, key), ())) != 1
        ],
    )


async def _settle_document_syncs(
    syncs: list[_DocumentSync], dataset_name: str, user: User, dataset_id: UUID
) -> str:
    """Forget the stale documents of committed syncs, then record their loads. Returns what
    became of the forgetting (``_delete_dlt_orphans``).

    A sync's loads are recorded only while every document it saw is still stored, less the
    stale ones it forgot, and every row it resolved is stored, or pending, at the revision it
    read; otherwise another sync's sweep took a document or another sync resolved a different
    revision, and recording would hide the key from later syncs, so the pairs of the sync's
    tables are cleared instead. A fresh
    document that is gone needs no check: the next sync reads its key by id. Under the
    dataset lock, so no other sweep runs between the check and the record.
    """
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.infrastructure.locks import dataset_lock

    outcome = DLT_CLEANUP_COMPLETED
    async with dataset_lock(dataset_id):
        stale_ids = {data_id for sync in syncs for data_id in sync.stale_ids}
        fresh_ids = {data_id for sync in syncs for data_id in sync.fresh_ids}
        if stale_ids:
            scopes = {scope for sync in syncs for scope in sync.scopes}
            outcome = await _delete_dlt_orphans(
                dataset_name,
                user,
                fresh_ids,
                sources=tuple({source for source, _ in scopes}),
                document_scopes=scopes,
                dataset_id=dataset_id,
                candidate_ids=stale_ids,
            )
        for sync in syncs:
            if sync.loads is None:
                continue
            relied_on = sync.seen - stale_ids
            async with get_relational_engine().get_async_session() as session:
                stored = await get_existing_data_ids(session, list(relied_on), dataset_id)
                stored_revisions = await _stored_revisions(session, sync.revisions, dataset_id)
            superseded = [
                data_id
                for data_id, revisions in stored_revisions.items()
                if sync.revisions[data_id] not in revisions
            ]
            if relied_on <= stored and not superseded:
                await record_committed_document_loads(sync.staged, dataset_id, sync.loads)
                if sync.to_blank:
                    # Only the rows whose document is stored: a row whose add failed is read
                    # again by the next sync.
                    async with get_relational_engine().get_async_session() as session:
                        kept = await get_existing_data_ids(session, list(sync.to_blank), dataset_id)
                    rows_by_table: dict[str, list] = defaultdict(list)
                    for data_id in kept:
                        table_name, row_id, content = sync.to_blank[data_id]
                        rows_by_table[table_name].append((row_id, content))
                    await blank_staged_documents(sync.staged, rows_by_table)
                continue
            (source_tag,) = {source for source, _ in sync.scopes}
            logger.warning(
                "Not recording the dlt loads of '%s': %d document(s) its sync relied on are "
                "gone and %d hold another revision than it read, so the next sync reads the "
                "source's tables again.",
                source_tag,
                len(relied_on - stored),
                len(superseded),
            )
            await record_committed_document_loads(sync.staged, dataset_id, frozenset())
    return outcome


async def _stored_revisions(session, data_ids, dataset_id: UUID) -> dict[UUID, set]:
    """The revision each of these documents the dataset holds was built from, and the one
    that waits for it."""
    from sqlalchemy import select

    from cognee.modules.data.models import Data

    revisions: dict[UUID, set] = {}
    for batch in id_batches(list(data_ids)):
        statement = select(Data.id, Data.system_metadata).where(
            Data.id.in_(batch), Data.dataset_id == dataset_id
        )
        for data_id, meta in await session.execute(statement):
            meta = meta if isinstance(meta, dict) else {}
            revisions[data_id] = {meta.get(REVISION_KEY), meta.get(PENDING_REVISION_KEY)}
    return revisions


async def _mark_pending_revisions(pending: dict[UUID, dict], dataset_id: UUID) -> None:
    """Record on each of these documents the revision of the staged row that waits for it
    (None: no row waits for it any more), and the record it renders (a document stored
    before record keys has none)."""
    if not pending:
        return

    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Data

    async with get_relational_engine().get_async_session() as session:
        for batch in id_batches(list(pending)):
            rows = await session.execute(
                select(Data).filter(Data.id.in_(batch), Data.dataset_id == dataset_id)
            )
            for data in rows.scalars():
                marks = pending[data.id]
                if any(data.system_metadata.get(key) != value for key, value in marks.items()):
                    data.system_metadata = {
                        key: value
                        for key, value in {**data.system_metadata, **marks}.items()
                        if value is not None
                    }
            await session.commit()
            session.expunge_all()


def _replaced_or_gone(table_keys: dict | None, table: str, key: str | None, read_keys: set) -> bool:
    """Whether a stored document's staged row is gone or was read again this run.

    A whole-read table compares every document against the rows read.
    """
    return table_keys is None or key not in table_keys or (table, key) in read_keys


async def _stored_documents(
    dataset_id: UUID | None, source_tag: str, tables: set[str]
) -> dict[tuple[str, str | None], list[_StoredDocument]]:
    """The dataset's documents of one source and its tables, by (table, external id).

    Two columns per Data row, filtered here on ``system_metadata``: the keys the orphan
    sweep decides by. Parsed here rather than with ``->>``, which makes PostgreSQL decode
    the whole JSON text and fails on a non-ASCII title in a SQL_ASCII database.
    """
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Data

    stored: dict[tuple[str, str | None], list[_StoredDocument]] = defaultdict(list)
    if dataset_id is None:
        return stored
    scopes = {(source_tag, table) for table in tables}
    statement = select(Data.id, Data.system_metadata).where(Data.dataset_id == dataset_id)
    async with get_relational_engine().get_async_session() as session:
        for data_id, meta in await session.execute(statement):
            if _metadata_scope(meta) in scopes:
                stored[(meta["table_name"], meta.get("external_id"))].append(
                    _StoredDocument(
                        data_id,
                        meta.get(RECORD_KEY),
                        meta.get(REVISION_KEY),
                        meta.get(PENDING_REVISION_KEY),
                    )
                )
    return stored


def _metadata_scope(meta: Any) -> tuple[Any, Any] | None:
    """The (source, table_name) a Data row's ``system_metadata`` names; None if it is not a dict.

    The document sync and the orphan sweep decide which stored rows belong to a source by
    this alone: ``external_metadata`` is user-writable and must never make a row stale or
    deletable.
    """
    if not isinstance(meta, dict):
        return None
    return meta.get("source"), meta.get("table_name")


async def _document_identities(
    rows: list[DltRowData],
    revisions: list[str],
    stored: dict[tuple[str, str | None], list[_StoredDocument]],
    source_tag: str,
    user: User,
    dataset_id: UUID,
) -> list[_DocumentIdentity]:
    """The id each staged row is stored under, and whether the document stored there holds
    another revision, so that the row waits as its pending revision.

    A row keeps the id of the document stored for its record, whatever content that
    document holds, so an edited record stays one document. Stored documents are looked up
    by their external id, and the one of the row's record key is the row's. Its content is
    the row's when its recorded revision is the row's (``revisions``, one per row);
    otherwise the row is its pending revision, which replaces one that waited before.

    A document stored before record keys were recorded is the row's when its id is the one
    the row's content gives (``_stable_row_ids``), and so unchanged. One whose content
    differs is taken for the row's only when nothing else could claim it: it is the only
    such document under that external id, and no other row read shares the id. Otherwise
    the row gets a new id and the caller forgets the old document, as every edit did before.

    A record with no stored document gets an id from the record alone
    (``_document_identifier``), unless the dataset holds a document under the id its
    content gives: one stored without the stamps it is looked up by, or by another source
    that staged the same row, which is adopted as before.

    A row that cannot be told from another by its record (it has no external id, two rows
    read share table, key and external id, or two stored documents do) has no record to
    keep an id for: its id follows its content, so an edit of it is a new document, as
    before.
    """
    if not rows:
        return []

    from cognee.infrastructure.databases.relational import get_relational_engine

    content_ids = await _stable_row_ids(rows, user, dataset_id)
    lookups = [(row.table_name, _external_id(row)) for row in rows]
    records = [(row.table_name, row.primary_key_value, _external_id(row)) for row in rows]
    rows_sharing_id: dict = defaultdict(int)
    rows_of_record: dict = defaultdict(int)
    for lookup, record in zip(lookups, records):
        rows_sharing_id[lookup] += 1
        rows_of_record[record] += 1

    def told_apart(position: int) -> bool:
        if lookups[position][1] is None or rows_of_record[records[position]] > 1:
            return False
        key = rows[position].primary_key_value
        return sum(doc.record_key == key for doc in stored.get(lookups[position], [])) <= 1

    def stored_for(position: int) -> _StoredDocument | None:
        """The stored document that renders the row's record, if one can be told."""
        candidates = stored.get(lookups[position], [])
        key = rows[position].primary_key_value
        for document in candidates:
            if document.record_key == key:
                return document
        unkeyed = [document for document in candidates if document.record_key is None]
        for document in unkeyed:
            if document.id == content_ids[position]:
                return document
        if len(unkeyed) == 1 == rows_sharing_id[lookups[position]]:
            return unkeyed[0]
        return None

    def identity_of(document: _StoredDocument, position: int) -> _DocumentIdentity:
        """How the row stands to the document stored for its record."""
        revision = revisions[position]
        if document.pending_revision == revision:
            return _DocumentIdentity(document.id, pending=True)
        held = (
            document.revision == revision
            if document.revision is not None
            else document.id == content_ids[position]
        )
        if not held:
            return _DocumentIdentity(document.id, pending=True)
        return _DocumentIdentity(document.id, withdrawn=document.pending_revision is not None)

    recorded = [told_apart(position) for position in range(len(rows))]
    matched = [
        stored_for(position) if recorded[position] else None for position in range(len(rows))
    ]
    unmatched = [
        position
        for position, document in enumerate(matched)
        if document is None and recorded[position]
    ]
    record_ids: dict[int, UUID] = {}
    adopted: set[UUID] = set()
    if unmatched:
        async with get_relational_engine().get_async_session() as session:
            minted = await get_unique_data_ids(
                [_document_identifier(source_tag, rows[position]) for position in unmatched],
                user,
                dataset_id,
                session,
            )
            adopted = await get_existing_data_ids(
                session, [content_ids[position] for position in unmatched], dataset_id
            )
        record_ids = dict(zip(unmatched, minted))

    identities: list[_DocumentIdentity] = []
    for position, document in enumerate(matched):
        if document is not None:
            identities.append(identity_of(document, position))
        elif position not in record_ids or content_ids[position] in adopted:
            identities.append(_DocumentIdentity(content_ids[position]))
        else:
            identities.append(_DocumentIdentity(record_ids[position]))
    return identities


async def _stable_row_ids(rows: list[DltRowData], user: User, dataset_id: UUID) -> list[UUID]:
    """Dataset-scoped ids that follow a row's content, adopting pre-scoping rows in place.

    The id of every document stored before a document kept its id across edits
    (``_document_identities``).

    Ids are derived from (dataset, table, pk, content_hash, user), so the same
    source loaded into two datasets yields two independent id families and
    dataset-scoped rows never collide across datasets (a cross-dataset
    collision would trip ingestion's foreign-pin guard). Rows ingested before
    ids were dataset-namespaced carry the old derivation as their primary id;
    those are adopted — the old id kept — ONLY when the row lives in this
    dataset, so unchanged rows stay stable through the upgrade instead of
    being re-minted (and orphan-cleanup never mistakes them for stale rows).
    A row of another dataset never matches the probe.
    """
    if not rows:
        return []

    from cognee.infrastructure.databases.relational import get_relational_engine

    identifiers = [_dlt_row_identifier(row) for row in rows]
    engine = get_relational_engine()
    async with engine.get_async_session() as session:
        new_ids = await get_unique_data_ids(identifiers, user, dataset_id, session)
        old_ids = await get_unique_data_ids(identifiers, user, session=session)
        adopted = await get_existing_data_ids(session, old_ids, dataset_id)
    return [old_id if old_id in adopted else new_id for old_id, new_id in zip(old_ids, new_ids)]


async def _refresh_row_metadata(items: list[DataItem], dataset_id: UUID) -> None:
    """Write the tree position, the record key, the revision and the row's node sets onto
    rows that are already ingested. add() skips a record whose content is unchanged, so a
    moved row would otherwise keep its old parent, and a document stored before record keys
    and revisions were recorded would never get them. Only these keys change, and only
    where they differ."""
    wanted = {
        item.data_id: refreshed
        for item in items
        if (
            refreshed := {
                key: item.system_metadata[key]
                for key in ("structure", RECORD_KEY, REVISION_KEY, ROW_NODE_SET_KEY)
                if key in item.system_metadata
            }
        )
    }
    if not wanted:
        return

    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Data

    ids = list(wanted)
    async with get_relational_engine().get_async_session() as session:
        for batch in id_batches(ids):
            rows = await session.execute(
                select(Data).filter(Data.id.in_(batch), Data.dataset_id == dataset_id)
            )
            for data in rows.scalars():
                refreshed = wanted[data.id]
                if any(data.system_metadata.get(key) != value for key, value in refreshed.items()):
                    data.system_metadata = {**data.system_metadata, **refreshed}
            # One transaction per batch: the first sync after the upgrade touches every row.
            await session.commit()
            session.expunge_all()


def _build_document_data_item(row: DltRowData, data_id: UUID, source_tag: str) -> DataItem:
    """Build a text-document DataItem from a document-source dlt row.

    The row is expected to carry ``title``/``content`` columns (and optionally
    ``url``/``id``). Tagging ``system_metadata["source"] = source_tag``
    routes the document through normal cognify entity extraction rather
    than the deterministic manifest path. A ``cognee_node_set`` column names
    the row's own node sets (``_row_node_set``); they ride on the DataItem and
    ingest_data unions them with the call-level node_set. A ``cognee_structure``
    column says where the row sits in its source's tree (``_row_structure``);
    it is kept in ``system_metadata["structure"]`` for the structure pass.

    ``literal_text=True`` because ``content`` is provider data cognee did not
    write: an untitled row (no "# title" prefix) whose content happens to be
    just a URL or an existing local path must still be stored as that text,
    not fetched or read as if the caller had passed it directly to ``add()``.
    """
    row_data = row.row_data
    title = _clean(row_data.get("title"))
    content = _clean(row_data.get("content"))
    text = f"# {title}\n\n{content}".strip() if title else content

    # A search with references carries this title and url in the row's chunk payloads
    # (document_sources); Data.label is the caller's and Cognee Cloud's display name.
    system_metadata = {
        "source": source_tag,
        "title": title or None,
        "table_name": row.table_name,
    }
    if row_data.get("url"):
        system_metadata["url"] = row_data["url"]
    if row_data.get("id"):
        system_metadata["external_id"] = str(row_data["id"])
    structure = _row_structure(row, source_tag)
    if structure is not None:
        if "external_id" not in system_metadata:
            # Without an external_id the structure pass could not find this row as a parent.
            _raise_structure_shape(row, source_tag, "a structure on a row with no id")
        system_metadata["structure"] = structure

    return DataItem(
        data=text,
        label=title or str(row_data.get("id")),
        system_metadata=system_metadata,
        data_id=data_id,
        literal_text=True,
        node_set=_row_node_set(row, source_tag),
    )


def _reserved_json_column(row: DltRowData, source_tag: str, column: str, raise_shape) -> Any:
    """The parsed value of a json-hinted reserved column, ``None`` when unset.

    The column is loaded with a json type hint, so dlt moves a value that is
    not a list or object (a bare string, a number) into a variant column such
    as ``<column>__v_text`` and leaves the column itself NULL. Reading only the
    column would then ingest the row without it and no sign of it, so a
    variant raises through ``raise_shape``. The value comes back as parsed json
    or, on SQLite, as its JSON text, which text that is not JSON also raises
    for.
    """
    variants = sorted(
        name
        for name, value in row.row_data.items()
        if name.startswith(f"{column}__v_") and value is not None
    )
    if variants:
        raise_shape(row, source_tag, f"a value dlt stored in {', '.join(variants)}")
    raw = row.row_data.get(column)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            # ValueError only, no RecursionError guard: the column is loaded with a
            # json type hint (DOCUMENT_COLUMN_HINTS) and dlt refuses a value nested
            # deep enough to break json.loads, failing at extract before the row is
            # stored (checked on dlt 1.28.2: 200 levels load, 1000 fail). On Postgres
            # the value comes back already parsed. There is no input to guard against.
            raise_shape(row, source_tag, "text that is not JSON")
    return raw


def _row_node_set(row: DltRowData, source_tag: str) -> list[str]:
    """The node sets a document row names in its ``cognee_node_set`` column.

    A row states its full current node sets, so a row without the column, or
    with an empty list, has none: ``[]``, never ``None``. Re-ingesting an
    existing document treats ``None`` as "keep the stored node sets" (the
    PATCH rule of update()), which would leave a page that lost all its labels
    in the node sets it was removed from; ``[]`` clears them.

    The column must hold a JSON list of names. It comes back as that list (a
    json column) or as its JSON text (SQLite). Any other shape raises: the
    column is loaded with a json type hint, so dlt moves a value that is not a
    list or object (a bare string, a number) into a variant column such as
    ``cognee_node_set__v_text`` and leaves this one NULL. Reading only this
    column would then ingest the row with none of its node sets and no sign
    of it, so the sync stops instead and names the source, table and row.

    Every name is namespaced under ``source_tag`` unless it already is, so
    provider data can never name one of cognee's own node sets (``skills``,
    ``user_context``, ...), and deduplicated by node-set identity, so two
    spellings of one node set (``Project A``, ``project_a``) keep the first.
    An entry that is not a non-empty string raises too, matching what
    ingest_data does for a node_set passed to add().
    """
    raw = _reserved_json_column(row, source_tag, NODE_SET_COLUMN, _raise_node_set_shape)
    if raw is None:
        return []
    if not isinstance(raw, list):
        _raise_node_set_shape(row, source_tag, f"a JSON {type(raw).__name__}")
    # No cap on the number or length of names, on purpose. A cap would cut a
    # row's group memberships silently: the document lands with only some of
    # its node sets and nobody is told. If a source ever floods the graph with
    # node sets, fail the sync loudly, naming the source, table and count.
    # Never truncate.
    if not all(isinstance(value, str) and value.strip() for value in raw):
        _raise_node_set_shape(row, source_tag, "an entry that is not a non-empty string")
    prefix = f"{source_tag}:"
    # One entry per node set: spellings that normalize to the same id keep the first.
    unique: dict = {}
    for value in raw:
        name = value.strip()
        name = name if name.startswith(prefix) else prefix + name
        try:
            key = NodeSet.id_for(name)
        except UnicodeEncodeError:
            _raise_node_set_shape(row, source_tag, "an entry that cannot be encoded as a name")
        unique.setdefault(key, name)
    return list(unique.values())


_STRUCTURE_ENTRY_KEYS = {"kind", "id", "name", "document"}


def _row_structure(row: DltRowData, source_tag: str) -> dict | None:
    """The row's ``cognee_structure`` (``dlt_utils.STRUCTURE_COLUMN``), or ``None`` when
    unset, which is not the empty list of a row at the top of its tree. Any other
    shape stops the sync, naming the row, like a bad node set does."""
    raw = _reserved_json_column(row, source_tag, STRUCTURE_COLUMN, _raise_structure_shape)
    if raw is None:
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("ancestors"), list):
        _raise_structure_shape(row, source_tag, "a value without an ancestors list")
    # No check for text a backend cannot store: dlt refuses a lone surrogate at
    # extract (checked on 1.28.2), and a graph write that refuses a value fails loudly.
    for position, entry in enumerate(raw["ancestors"]):
        if (
            not isinstance(entry, dict)
            or set(entry) - _STRUCTURE_ENTRY_KEYS
            or not all(isinstance(entry.get(key), str) and entry[key] for key in ("kind", "id"))
            or not isinstance(entry.get("name", ""), str)
            or not isinstance(entry.get("document", False), bool)
        ):
            _raise_structure_shape(row, source_tag, "an ancestor that is not a valid entry")
        if entry.get("document") and position != len(raw["ancestors"]) - 1:
            _raise_structure_shape(row, source_tag, "an ancestor after a document ancestor")
        if entry.get("document") and entry["id"] == str(row.row_data.get("id")):
            _raise_structure_shape(row, source_tag, "the row itself as its parent")
    return {"ancestors": raw["ancestors"]}


def _raise_structure_shape(row: DltRowData, source_tag: str, found: str) -> NoReturn:
    """Stop the sync: a row's ``cognee_structure`` is not a valid tree position."""
    from cognee.exceptions import CogneeValidationError

    raise CogneeValidationError(
        message=(
            f"Source '{source_tag}' table '{row.table_name}' row '{row.primary_key_value}': "
            f"{STRUCTURE_COLUMN} must be an object with an ancestors list of "
            '{"kind", "id", "name"?, "document"?} entries, but it holds '
            f"{found}. Fix the source and re-sync the affected rows. "
            "No document from this sync was stored."
        ),
        name="DltStructureColumnInvalid",
    )


def _raise_node_set_shape(row: DltRowData, source_tag: str, found: str) -> NoReturn:
    """Stop the sync: a row's ``cognee_node_set`` is not a JSON list of names."""
    from cognee.exceptions import CogneeValidationError

    raise CogneeValidationError(
        message=(
            f"Source '{source_tag}' table '{row.table_name}' row '{row.primary_key_value}': "
            f"{NODE_SET_COLUMN} must be a JSON list of names, but it holds {found}. "
            'Emit a list, even for one name (["name"]), and re-sync the affected rows. '
            "No document from this sync was stored."
        ),
        name="DltNodeSetColumnNotAList",
    )


def _clean(value: Any) -> str:
    """Coerce a possibly-None cell value to a stripped string."""
    return str(value).strip() if value is not None else ""


def _build_schema_context_text(dlt_row: DltRowData) -> str:
    """Build the text of a DLT row: its table, then one line per cell.

    The text is the row's document content and what vector search embeds, so it
    holds only what is specific to the row; the table's columns and foreign keys
    are on its SchemaTable node. DLT rows bypass LLM extraction — their graph is
    built deterministically from the relational schema by
    ``extract_dlt_source_edges``.
    """
    lines = [f"Table: {dlt_row.table_name}", "Row Data:"]
    lines.extend(f"  {key}: {value}" for key, value in dlt_row.row_data.items())
    return "\n".join(lines)


def _resolve_fk_references(
    dlt_row: DltRowData,
    row_id_lookup: dict,
    missing_targets: list | None = None,
    key_columns: dict[str, list[str]] | None = None,
    column_lookup=None,
    ambiguous_fks: set | None = None,
) -> list:
    """Resolve foreign key columns to target row node ids for graph edge creation.

    Returns a list of dicts:
    [{"column": "dept_id", "target_table": "departments", "target_column": "id",
      "target_pk_value": "10", "target_node_id": "uuid-string",
      "relationship_name": "dept_id_references_departments"}]
    ``target_pk_value`` is the referenced value, which is the target's key value
    unless the FK references a UNIQUE column.

    When ``missing_targets`` is provided, FK references whose target row was not
    loaded are appended to it as ``(source_table, column, ref_table, value)`` so
    the caller can report the dropped edges instead of silently losing them.

    ``row_id_lookup`` finds a row by the whole key its table is keyed on, given per
    table in ``key_columns``, so the row's per-column FKs are first grouped into the
    keys they form (``_fk_keys``): a composite FK finds its row by all its columns,
    in the target's key order. An FK that references other columns (a UNIQUE
    column) finds its row through ``column_lookup(ref_table, ref_columns)``, a
    ``_column_index`` of the target's rows. A value several rows hold creates no
    edge and is recorded in ``ambiguous_fks`` as
    ``(source_table, columns, ref_table, ref_columns)``, each joined by ", ".

    Both lookups hold only the rows of this manifest, so an FK finds its target
    only when both tables are loaded by the same ``add()``. A target loaded by an
    earlier or a later ``add()`` is never linked, and nothing revisits this row
    when it arrives. The exception is a source loaded a few tables at a time: the
    rows its manifest keeps for the tables a load did not read are in
    ``row_id_lookup`` too (``_build_source_manifest_item``).
    """
    references = []
    key_columns = key_columns or {}
    for ref_table, pairs, target_key_columns in _fk_keys(dlt_row.foreign_keys, key_columns):
        fk_columns = [column for column, _ in pairs]
        ref_columns = [ref_column for _, ref_column in pairs]
        fk_values = [dlt_row.row_data.get(column) for column in fk_columns]
        if any(value is None for value in fk_values):
            continue

        # Joined like the target's primary_key_value (see _key_value).
        fk_value_str = ":".join(str(value) for value in fk_values)
        fk_column = ", ".join(fk_columns)
        if target_key_columns is not None:
            target_node_id = row_id_lookup.get((ref_table, fk_value_str))
        else:
            index = column_lookup(ref_table, tuple(ref_columns)) if column_lookup else {}
            target_node_id = index.get(fk_value_str)
            if target_node_id is None and fk_value_str in index:
                if ambiguous_fks is not None:
                    ambiguous_fks.add(
                        (dlt_row.table_name, fk_column, ref_table, ", ".join(ref_columns))
                    )
                continue

        if target_node_id is not None:
            # The bare table name, so Postgres' "<dataset>.<table>" names the edge as SQLite does.
            relationship_name = f"{'_'.join(fk_columns)}_references_{ref_table.split('.')[-1]}"
            references.append(
                {
                    "column": fk_column,
                    "target_table": ref_table,
                    "target_column": ", ".join(target_key_columns or ref_columns),
                    "target_pk_value": fk_value_str,
                    "target_node_id": str(target_node_id),
                    "relationship_name": relationship_name,
                }
            )
        elif missing_targets is not None:
            missing_targets.append((dlt_row.table_name, fk_column, ref_table, fk_value_str))

    return references


def _report_missing_fk_targets(missing_targets: list, loaded_tables: set[str]) -> None:
    """Warn about FK references that found no target row, by why they missed.

    ``missing_targets`` holds ``(source_table, column, ref_table, value)`` tuples
    from ``_resolve_fk_references``; ``loaded_tables`` are the tables with rows in
    this manifest. A key whose target table has no rows here gets one warning of
    its own: edges are made only within one ``add()``, so loading that table in a
    separate one never links these rows (see ``_resolve_fk_references``). Misses
    against a table that was loaded keep the row-limit hint, where it can apply.
    """
    unloaded: dict[tuple[str, str, str], int] = {}
    unresolved = []
    for src, col, ref, val in missing_targets:
        if ref in loaded_tables:
            unresolved.append((src, col, ref, val))
        else:
            unloaded[(src, col, ref)] = unloaded.get((src, col, ref), 0) + 1

    for (src, col, ref), count in sorted(unloaded.items()):
        logger.warning(
            "Foreign key %s.%s -> %s: %d row(s) get no edge, because this add() loaded "
            "no rows of '%s'. Foreign keys link rows only within one add(): load '%s' "
            "in the same add() as '%s' to link them.",
            src,
            col,
            ref,
            count,
            ref,
            ref,
            src,
        )
    if unresolved:
        sample = ", ".join(f"{src}.{col} -> {ref}:{val}" for src, col, ref, val in unresolved[:5])
        logger.warning(
            "%d foreign key reference(s) could not be resolved to a loaded row "
            "and were dropped (no edge created). The target row was likely not "
            "ingested (e.g. it is beyond max_rows_per_table). "
            "Sample (source_table.column -> ref_table:value): %s",
            len(unresolved),
            sample,
        )


def _fk_keys(foreign_keys: list, key_columns: dict[str, list[str]]):
    """Group per-column FKs into the keys they form against their target's key.

    dlt lists every FK to one table as aligned column pairs, a composite FK's
    columns next to each other, so consecutive pairs to one table that together
    cover the target's key columns are one FK. Yields
    ``(ref_table, [(column, ref_column), ...], target_key_columns)`` with the pairs
    in the target's key order.

    ``target_key_columns`` is None for pairs that reference columns the target's
    rows are not keyed on (a UNIQUE column, or part of a composite key); the row
    is then found by those columns' values (``_column_index``). Consecutive such
    pairs to one table are one group, the way dlt lists a composite UNIQUE key.
    dlt's merged hints cannot tell that from separate single-column FKs that sit
    next to each other; matching them together only finds fewer rows, never a
    wrong one. A target with no loaded rows has no known key, and its pairs are
    taken one column each, to be reported as unresolved.
    """
    open_keys: dict[str, list[tuple[str, str]]] = {}
    open_columns: dict[str, list[tuple[str, str]]] = {}

    def close(groups, ref_table):
        pairs = groups.pop(ref_table, None)
        if pairs:
            yield ref_table, pairs, None

    for fk in foreign_keys:
        # Hints are written by _dlt_key_hints with all three fields; one without
        # them is a bug, not a key to skip.
        column, ref_table, ref_column = fk["column"], fk["ref_table"], fk["ref_column"]
        if not column or not ref_table or not ref_column:
            raise ValueError(f"Foreign key hint {fk!r} does not name its column, table and target")
        key = key_columns.get(ref_table)
        if key is None:
            yield ref_table, [(column, ref_column)], [ref_column]
            continue
        if ref_column not in key:
            yield from close(open_keys, ref_table)
            if any(ref_column == taken for _, taken in open_columns.get(ref_table, [])):
                yield from close(open_columns, ref_table)
            open_columns.setdefault(ref_table, []).append((column, ref_column))
            continue
        yield from close(open_columns, ref_table)
        pairs = open_keys.setdefault(ref_table, [])
        if any(ref_column == taken for _, taken in pairs):
            yield from close(open_keys, ref_table)
            pairs = open_keys.setdefault(ref_table, [])
        pairs.append((column, ref_column))
        if len(pairs) == len(key):
            open_keys.pop(ref_table)
            by_key_column = {taken: column for column, taken in pairs}
            yield ref_table, [(by_key_column[k], k) for k in key], key

    for groups in (open_keys, open_columns):
        for ref_table in list(groups):
            yield from close(groups, ref_table)


def _column_index(rows: list[tuple[DltRowData, UUID]], columns: tuple[str, ...]) -> dict:
    """Each value of ``columns`` among ``rows``, joined like a key value, to its row's
    node id, or to None when several rows hold it.

    A foreign key may only reference a primary key or a UNIQUE column set, so one
    loaded row holding the value is the referenced row. Several means the data
    breaks that constraint, and no row is the right one.
    """
    index: dict[str, UUID | None] = {}
    for row, node_id in rows:
        values = [row.row_data.get(column) for column in columns]
        if any(value is None for value in values):
            continue
        value = ":".join(str(v) for v in values)
        index[value] = None if value in index else node_id
    return index


async def _delete_dlt_orphans(
    dataset_name: str,
    user: User,
    fresh_data_ids: set[UUID],
    # "dlt" stays in the sweep purely as residue cleanup: pre-manifest per-row
    # records are unsupported (classification raises on them), and re-adding a
    # source deletes any that linger.
    sources: tuple[str, ...] = ("dlt", "dlt_source"),
    manifest_source_names: set[str] | None = None,
    document_scopes: set[tuple[str, str]] | None = None,
    dataset_id: UUID | None = None,
    candidate_ids: set[UUID] | None = None,
) -> str:
    """Delete dlt-sourced Data records (and their graph/vector artifacts) that
    are no longer present in the freshly-ingested dlt sources.

    Returns what became of it, one of the ``DLT_CLEANUP_*`` outcomes: completed, skipped
    for want of delete permission, or incomplete when a record could not be deleted.

    ``candidate_ids`` limits the records considered to these, read by id, instead of
    every record of the dataset: a document sync already knows which stored documents
    it replaced or lost, and the rules below still decide each one.

    This handles the case where rows are deleted from the upstream database
    and the user re-ingests.  dlt cleans its own staging DB, but cognee's
    relational, graph, and vector stores still hold stale data.

    ``dataset_id`` is the dataset the rows were just written to and is
    authoritative when given: a name resolves only among the caller's own
    datasets, so for a shared dataset written by id a name lookup would pick
    the caller's own same-named dataset (and sweep its rows) or nothing at all.

    ``sources`` restricts cleanup to Data whose ``system_metadata["source"]``
    is one of the given tags: the default covers relational manifests and
    legacy per-row records, while document cleanup passes its document tags
    (e.g. ``("notion",)``) so reconciling one path never removes the other's
    records. For manifests, ``manifest_source_names`` additionally restricts
    candidates to those source names — a dataset can hold several DLT sources,
    and re-ingesting one must not delete the others. Legacy per-row records
    (source == "dlt") predate source attribution and are always migrated away.

    Document scopes pair the provider tag with its staging table, so syncing
    one selected Drive folder cannot sweep another folder's documents. Legacy
    documents without a table stamp are retained: their owning scope cannot be
    proved, and deleting another source's data is worse than retaining residue.
    """
    from cognee.context_global_variables import set_database_global_context_variables
    from cognee.infrastructure.locks import dataset_lock
    from cognee.modules.conflicts.methods import retire_forgotten_decisions
    from cognee.modules.data.methods import get_authorized_existing_datasets
    from cognee.modules.data.methods.delete_data import delete_data
    from cognee.modules.data.methods.get_dataset_data import get_dataset_data
    from cognee.modules.data.methods.get_dataset_data_by_ids import get_dataset_data_by_ids
    from cognee.modules.graph.methods.delete_data_nodes_and_edges import (
        delete_data_nodes_and_edges,
    )
    from cognee.modules.provenance.edge_evidence import delete_documents_evidence
    from cognee.modules.provenance.tombstones import tombstone_data_items
    from cognee.modules.users.exceptions import PermissionDeniedError

    # Find the dataset — if it doesn't exist yet this is a first ingestion,
    # so there can be no orphans. Prefer the id: add() already resolved and
    # authorized it, and a name only matches datasets the caller owns.
    # Cleanup deletes, so it needs delete permission; a write-only grantee's
    # rows are committed by now, so skip the sweep instead of failing add().
    try:
        existing_datasets = await get_authorized_existing_datasets(
            user=user,
            permission_type="delete",
            datasets=[dataset_id] if dataset_id is not None else [dataset_name],
        )
    except PermissionDeniedError:
        logger.warning(
            "Skipping dlt orphan cleanup for dataset '%s': no delete permission, "
            "so rows deleted upstream stay in the dataset.",
            dataset_name,
        )
        return DLT_CLEANUP_SKIPPED_NO_DELETE_PERMISSION
    if not existing_datasets:
        return DLT_CLEANUP_COMPLETED

    dataset = existing_datasets[0]
    all_data: list = (
        await get_dataset_data(dataset.id)
        if candidate_ids is None
        else await get_dataset_data_by_ids(dataset.id, list(candidate_ids))
    )

    orphans = []
    for data_item in all_data:
        meta = data_item.system_metadata
        scope = _metadata_scope(meta)
        if scope is None or scope[0] not in sources:
            continue
        if document_scopes is not None and scope not in document_scopes:
            continue
        if (
            scope[0] == "dlt_source"
            and manifest_source_names is not None
            and meta.get("source_name") not in manifest_source_names
        ):
            continue
        if data_item.id not in fresh_data_ids:
            orphans.append(data_item)

    if not orphans:
        return DLT_CLEANUP_COMPLETED

    logger.info(
        "Deleting %d orphaned dlt row(s) from dataset '%s'.",
        len(orphans),
        dataset_name,
    )

    failed: list = []
    # The graph + vector engines are dataset-scoped under access control, so run
    # the per-orphan delete inside the dataset DB context (mirrors the canonical
    # datasets.delete_data routing). Without it, cleanup resolves the *default*
    # engines — the background-ingest path invokes orphan_cleanup before any
    # pipeline establishes the context — so the graph + vector purge silently
    # targets the wrong DB and leaves the forgotten row's chunks/entities
    # searchable under ENABLE_BACKEND_ACCESS_CONTROL. The dataset lock comes
    # first, as in datasets.delete_data: retiring conflict decisions rewrites
    # conflict nodes that a pipeline or a resolve_conflict call may be writing.
    async with (
        dataset_lock(dataset.id),
        set_database_global_context_variables(dataset.id, dataset.owner_id),
    ):
        # The orphans' evidence goes first, in one commit (per row, thousands of commits
        # under the dataset lock). Decisions are re-read below while the Data rows still
        # make it readable, and conflict review refuses evidence citing a chunk the graph
        # delete removed. Before the graph, so a failure leaves every graph for the next
        # ingest's retry, which gets the deleted elements its session invalidation
        # needs. The delete permission was checked when the dataset was read. An orphan
        # whose graph delete then fails keeps its Data row and graph without evidence, so
        # conflict review skips its facts until the next ingest deletes it.
        await delete_documents_evidence(dataset.id, [orphan.id for orphan in orphans])
        purged: list = []  # (orphan, its deleted graph elements)
        for orphan in orphans:
            try:
                # Called unconditionally: gating on has_data_related_nodes would
                # skip graphs whose provenance is stamped in-graph instead of the
                # relational ledger (the function handles both paths and no-ops
                # when nothing is related).
                deleted_elements = await delete_data_nodes_and_edges(dataset.id, orphan.id, user.id)
                purged.append((orphan, deleted_elements))
            except Exception:
                failed.append(orphan.id)
                logger.warning(
                    "Failed to delete orphaned dlt row data_id=%s, skipping.",
                    orphan.id,
                    exc_info=True,
                )

        # One call for every purged row: their index nodes and routing rows go
        # in one round of store writes (per row, a sweep of thousands would
        # serialize thousands of commits under the dataset lock), then the
        # rows. A row whose delete fails keeps its Data row, so the next index
        # build rewrites what was removed for it.
        #
        # A row removed upstream is forgotten like forget(data_id=...): a user
        # decision whose chosen fact went with it is retired before the rows go.
        # One pass covers every purged row, since it reads what the graph holds
        # now; a failure keeps the rows for the next ingest's retry.
        retired: set[str] = set()
        removed: list = []  # ids of the orphans whose Data rows are gone
        if purged:
            try:
                retired = await retire_forgotten_decisions(dataset, user)
                await delete_data([orphan for orphan, _ in purged], dataset.id, user)
                removed = [orphan.id for orphan, _ in purged]
            except Exception:
                failed.extend(orphan.id for orphan, _ in purged)
                logger.warning(
                    "Failed to delete %d orphaned dlt row(s), skipping.",
                    len(purged),
                    exc_info=True,
                )

        # Invalidate session answers that used the orphans' graph elements or a
        # retired decision (best-effort; must not fail the cleanup). The graph
        # purge above is what they depend on, not the row delete.
        invalidations = [(deleted.node_ids, deleted.edge_ids) for _orphan, deleted in purged]
        if retired:
            invalidations.append((retired, set()))
        for node_ids, edge_ids in invalidations:
            try:
                from cognee.modules.session_lifecycle.invalidate_sessions import (
                    invalidate_sessions_for_deleted_data,
                )

                await invalidate_sessions_for_deleted_data(
                    dataset.id,
                    node_ids,
                    edge_ids,
                    user_id=user.id,
                )
            except Exception:
                logger.warning(
                    "Session invalidation after orphan cleanup failed (non-fatal).",
                    exc_info=True,
                )

        # The Data rows of ``removed`` are gone, so the audit ledger retracts
        # them (a no-op unless PROVENANCE_TRACKING recorded them). Last, and
        # under the dataset lock, so no re-ingest of an id comes in between.
        # Not swallowed: a removed document without a tombstone is a gap
        # nothing reports. forget(data_id=...) on a logged id writes it.
        try:
            await tombstone_data_items(dataset.id, removed, user=user)
        except Exception:
            logger.error(
                "Removed %d orphaned dlt row(s) from dataset '%s' but could not write "
                "their audit-ledger tombstones. data_ids=%s",
                len(removed),
                dataset_name,
                ", ".join(str(i) for i in removed),
            )
            raise

    if failed:
        # Surface partial-cleanup failures loudly: the stale rows remain across
        # the relational, graph, and vector stores and will be retried on the
        # next ingest. We log rather than raise — the fresh rows are already
        # committed by this point and best-effort cleanup should not fail an
        # otherwise-successful add.
        logger.error(
            "Failed to delete %d of %d orphaned dlt row(s) from dataset '%s'. "
            "Stale data remains and will be retried on the next ingest. data_ids=%s",
            len(failed),
            len(orphans),
            dataset_name,
            ", ".join(str(i) for i in failed),
        )
        return DLT_CLEANUP_INCOMPLETE
    return DLT_CLEANUP_COMPLETED
