"""The staged rows that wait as pending revisions of dlt documents.

A document of a dlt document source keeps its id when its record is edited
(``resolve_dlt_sources._document_identities``). The sync does not store the edited row: it
marks the stored document with the revision that waits for it
(``system_metadata["pending_revision"]``), and the row stays in the dataset's dlt staging
database. The next cognify of the dataset reads it from there and builds the new revision,
so the one before stays searchable until its replacement exists, and an add never has to
drop memory it cannot rebuild itself.

This module reads those rows back as the ``DataItem`` the sync would have added, and
records on the document that a revision has been built.
"""

import os
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import select

from cognee.infrastructure.databases.relational import (
    get_relational_config,
    get_relational_engine,
)
from cognee.modules.data.models import Data, Dataset
from cognee.shared.logging_utils import get_logger

from .data_item import DataItem
from .dlt_utils import BLANK_STAGED_KEY
from .ingest_dlt_source import (
    DOCUMENT_ID_COLUMN,
    DocumentRead,
    StagedSource,
    _extract_dlt_schema,
    _pg_staging_exists,
    _to_safe_ident,
    blank_staged_documents,
    dlt_staging_db_name,
    read_staged_documents,
    staged_document_keys,
)
from .resolve_dlt_sources import (
    PENDING_REVISION_KEY,
    RECORD_KEY,
    REVISION_KEY,
    ROW_NODE_SET_KEY,
    _build_document_data_item,
    _external_id,
    document_revision,
    row_node_set,
)

logger = get_logger("pending_document_revisions")

# Not a dlt pipeline: the name the staging lock of this reader is taken under.
_READER_NAME = "pending_document_revisions"


@dataclass(frozen=True)
class PendingRevision:
    """A stored document and the staged row that waits to replace its content.

    ``item`` is what the sync would have added for the row, pinned to the document's id;
    None when the row cannot be read from staging (it left staging, the staging database
    is gone, or several staged rows could be the one), so the revision stays pending.
    ``node_set_changed``: the row names other node sets than the document was built with,
    or the document predates their recording, so they cannot be compared.
    """

    data_id: UUID
    item: DataItem | None
    node_set_changed: bool = False
    # The revision the document was marked with when this was read: a sync that marks
    # another one meanwhile is told by it (``publish_document_revision``).
    marked: str | None = None
    # For a document of a source that blanks its staged text: the staged row the item was
    # built from, as (table, row id, content), to blank once the revision is built.
    staged_row: tuple[str, Any, Any] | None = None


async def pending_document_revisions(
    dataset: Dataset, data_ids: Iterable[UUID] | None = None
) -> list[PendingRevision]:
    """The documents of ``dataset`` a staged row waits for, each with that row as an item.

    ``data_ids`` limits them to those documents. A dataset with no dlt staging database
    has none, and costs one lookup of that database.
    """
    staged = await _staging_of(dataset)
    if staged is None:
        return []

    wanted = None if data_ids is None else set(data_ids)
    statement = select(Data.id, Data.system_metadata).where(Data.dataset_id == dataset.id)
    async with get_relational_engine().get_async_session() as session:
        pending = {
            data_id: meta
            for data_id, meta in await session.execute(statement)
            if isinstance(meta, dict)
            and meta.get(PENDING_REVISION_KEY)
            and (wanted is None or data_id in wanted)
        }
    if not pending:
        return []

    rows = await _staged_rows(staged, pending)
    revisions = []
    for data_id, meta in pending.items():
        staged = rows.get((meta.get("table_name"), meta.get("external_id")), [])
        items = [_build_document_data_item(row, data_id, meta["source"]) for row in staged]
        rows_read = {
            id(item): (row.row_data.get(DOCUMENT_ID_COLUMN), row.row_data.get("content"))
            for item, row in zip(items, staged)
        }
        item = _item_of(items, meta)
        node_set_changed = False
        if item is not None:
            item.system_metadata[RECORD_KEY] = meta.get(RECORD_KEY)
            item.system_metadata[REVISION_KEY] = document_revision(item)
            item.system_metadata[ROW_NODE_SET_KEY] = row_node_set(item)
            node_set_changed = meta.get(ROW_NODE_SET_KEY) != row_node_set(item)
        staged_row = None
        if item is not None and meta.get(BLANK_STAGED_KEY):
            staged_row = (meta["table_name"], *rows_read[id(item)])
        revisions.append(
            PendingRevision(
                data_id,
                item,
                node_set_changed=node_set_changed,
                marked=meta[PENDING_REVISION_KEY],
                staged_row=staged_row,
            )
        )
    return revisions


async def blank_built_revision(dataset: Dataset, revision: PendingRevision) -> None:
    """Blank the staged text of a revision that was built and published, for a source that
    asked for it (``BLANK_STAGED_CONTENT_ATTR``)."""
    if revision.staged_row is None:
        return
    staged = await _staging_of(dataset)
    if staged is not None:
        table_name, row_id, content = revision.staged_row
        await blank_staged_documents(staged, {table_name: [(row_id, content)]})


async def publish_document_revision(
    data_id: UUID, dataset_id: UUID, item: DataItem, marked: str | None
) -> bool:
    """Record that the document now holds the revision ``item`` was built from: its
    metadata and label become the item's. Returns whether nothing waits for it any more.

    A sync marks a document outside the dataset lock, so it may have marked another
    revision while this one was built: ``marked`` is the mark the build started from. A
    mark that is neither that one nor the revision built is the newer sync's, and stays,
    with what that sync asked for the row (``BLANK_STAGED_KEY``): the next cognify builds
    it. Written over, the document would pass for current with a newer row in staging.
    """
    async with get_relational_engine().get_async_session() as session:
        data = (
            await session.execute(
                select(Data).where(Data.id == data_id, Data.dataset_id == dataset_id)
            )
        ).scalar_one_or_none()
        if data is None:
            return True
        stored = data.system_metadata or {}
        waiting = stored.get(PENDING_REVISION_KEY)
        metadata = dict(item.system_metadata)
        newer = waiting not in (None, marked, metadata.get(REVISION_KEY))
        if newer:
            metadata[PENDING_REVISION_KEY] = waiting
            if BLANK_STAGED_KEY in stored:
                metadata[BLANK_STAGED_KEY] = stored[BLANK_STAGED_KEY]
        data.system_metadata = metadata
        data.label = item.label
        await session.commit()
        return not newer


async def _staging_of(dataset: Dataset) -> StagedSource | None:
    """The dataset's dlt staging, with no table scoped yet; None when it has none."""
    relational_config = get_relational_config()
    dlt_db_name = dlt_staging_db_name(dataset.id)
    dataset_name = _to_safe_ident(dataset.name)
    if relational_config.db_provider == "sqlite":
        exists = os.path.exists(
            os.path.join(relational_config.db_path, f"{dlt_db_name}__{dataset_name}")
        )
    elif relational_config.db_provider == "postgres":
        exists = await _pg_staging_exists(dlt_db_name)
    else:
        exists = False
    if not exists:
        return None
    return StagedSource(
        dlt_db_name=dlt_db_name,
        dataset_name=dataset_name,
        pipeline_name=_READER_NAME,
        schema={},
        relational_config=relational_config,
    )


async def _staged_rows(staged: StagedSource, pending: dict[UUID, dict]) -> dict:
    """The staged rows of the pending documents' tables, by (table, external id)."""
    tables = {meta["table_name"] for meta in pending.values() if meta.get("table_name")}
    _, schema = await _extract_dlt_schema(
        staged.relational_config,
        staged.dlt_db_name,
        staged.dataset_name,
        {table.split(".")[-1] for table in tables},
    )
    staged = StagedSource(
        dlt_db_name=staged.dlt_db_name,
        dataset_name=staged.dataset_name,
        pipeline_name=staged.pipeline_name,
        schema={table: info for table, info in schema.items() if table in tables},
        relational_config=staged.relational_config,
    )
    if not staged.schema:
        return {}

    external_ids = defaultdict(set)
    for meta in pending.values():
        external_ids[meta.get("table_name")].add(meta.get("external_id"))
    keys = await staged_document_keys(staged)
    reads = {
        # A table that cannot be read by id (``staged_document_keys``) is read whole.
        table: None
        if table_keys is None
        else DocumentRead(
            loads=[],
            ids=[raw for key, (raw, _load) in table_keys.items() if key in external_ids[table]],
        )
        for table, table_keys in keys.items()
    }
    rows = defaultdict(list)
    # The key the caller synced on is not known here and not needed: the record a
    # document renders is on the document.
    for row in await read_staged_documents(staged, reads, "id"):
        rows[(row.table_name, _external_id(row))].append(row)
    return rows


def _item_of(items: list[DataItem], meta: dict) -> DataItem | None:
    """The staged row that waits for a document, as an item: the one of its pending
    revision, else the only row of its external id (the record was edited again since the
    sync marked it)."""
    for item in items:
        if document_revision(item) == meta[PENDING_REVISION_KEY]:
            return item
    return items[0] if len(items) == 1 else None
