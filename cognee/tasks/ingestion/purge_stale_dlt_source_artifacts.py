"""Remove what a DLT source no longer says, before its current rows are emitted.

Runs right after classify_documents in the DLT cognify route. A manifest's Data id is
stable (dlt_source:{dataset}:{source}), so processing a changed source writes under the
identity the graph already holds rows for.

Each row owns its node, its vector and the edges that start at it (``chunk_ownership``,
``emit_dlt_schema_graph``), so only the rows that changed are replaced. The rows the graph
holds are compared with the manifest's by node id, which follows a row's content, and by
the revision of what was emitted for them (``manifest_row_revision``):

* a row the manifest no longer has, or has with another revision, is deleted here: its
  node, its vector and its edges, and with them the edges other rows had to it;
* a row the graph holds as the manifest has it is left alone: the run does not read,
  write or embed it (``DltSourceDocument._applied_row_ids``). It has to hold the row
  whole: a row's edge to its table is the last thing written for it, so a row a run
  stopped in the middle of has none and is replaced like a changed one;
* every other row of the manifest is emitted by the tasks that follow, which also write
  again the foreign-key edges of kept rows that point at a row emitted now.

The graph is the record of what was applied: nothing else is kept that could disagree
with it. A run that failed after this task deleted rows leaves them absent and pending,
and the next run emits them; a row forgotten from the graph is emitted again.

Value and time nodes belong to the source, not to its rows, so one many rows share
carries one owner. The ones the deleted rows pointed at are noted, and those no row points
at any more are removed once the run has written its rows (``dlt_unheld_values``).

Tables and columns are the source's too. They are written with the first rows a run
emits; a run that emits none (only removals, or a change to the source that leaves every
row as it was, such as its label) writes the tables here.

The source is purged whole, as before, when its rows cannot be told apart in the graph:
it was built before rows owned their output, or the graph keeps no ownership in it. That
is a no-op on first processing. The window where a row is absent is inside this cognify
run; between add and cognify, search returns the old rows: stale beats absent.
"""

from typing import TYPE_CHECKING, Optional
from uuid import UUID

from cognee.modules.data.processing.document_types import DltSourceDocument, Document
from cognee.shared.logging_utils import get_logger

if TYPE_CHECKING:
    from cognee.modules.pipelines.models import PipelineContext

logger = get_logger("purge_stale_dlt_source_artifacts")


async def purge_stale_dlt_source_artifacts(
    documents: list[Document],
    ctx: Optional["PipelineContext"] = None,
) -> list[Document]:
    manifest_docs = [doc for doc in documents if isinstance(doc, DltSourceDocument)]
    if not manifest_docs:
        return documents

    if ctx is None or ctx.dataset is None or ctx.user is None:
        raise ValueError(
            "purge_stale_dlt_source_artifacts requires a PipelineContext with "
            "dataset and user — it deletes per (dataset, data id) and must "
            "never guess the scope."
        )

    from cognee.tasks.ingestion.dlt_utils import load_dlt_manifest

    for doc in manifest_docs:
        applied = await _applied_rows(ctx.dataset.id, doc.id)
        if applied is None:
            await _purge_whole_source(doc, ctx)
            continue
        manifest = await load_dlt_manifest(doc.raw_data_location)
        await _replace_changed_rows(doc, manifest, applied, ctx)

    return documents


async def _applied_rows(dataset_id: UUID, data_id: UUID) -> dict[str, str | None] | None:
    """The revision of each row of the source the graph holds, by node id.

    None when the rows cannot be told apart: the graph keeps no ownership in it, or the
    source has no node owned by a row (it was never built, or was built before rows owned
    their output).
    """
    from cognee.infrastructure.databases.graph import get_graph_engine
    from cognee.infrastructure.databases.provenance import make_chunk_source_ref_key_prefix
    from cognee.infrastructure.databases.provenance.markers import stores_provenance_in_graph
    from cognee.infrastructure.databases.unified import get_unified_engine

    graph = await get_graph_engine()
    unified = await get_unified_engine()
    if not unified.supports_graph_provenance_delete() or not await stores_provenance_in_graph(
        graph
    ):
        return None

    row_key_prefix = make_chunk_source_ref_key_prefix(dataset_id, data_id)
    owners = await graph.find_node_source_refs_by_data(str(dataset_id), str(data_id))
    row_ids = [
        node_id
        for node_id, keys in owners.items()
        if any(key.startswith(row_key_prefix) for key in keys)
    ]
    if not row_ids:
        return None
    rows = await graph.get_node_delete_data(row_ids)
    return {
        node_id: data.node_properties.get("row_revision")
        for node_id, data in rows.items()
        if data.node_type == "DltRow"
    }


async def _purge_whole_source(doc: Document, ctx: "PipelineContext") -> None:
    """Delete everything the source wrote; the tasks that follow emit every row."""
    from cognee.modules.graph.methods.delete_data_nodes_and_edges import (
        delete_data_nodes_and_edges,
    )
    from cognee.modules.provenance.edge_evidence import delete_edge_evidence

    # Document.id IS the manifest's Data id (classify_documents builds it
    # so). Deletion re-authorizes with "delete" permission; a denial
    # propagates loudly — silently skipping would present stale rows as
    # fresh, which is worse than a failed run. Reprocessing a changed DLT
    # source therefore requires delete permission on the dataset.
    deleted_elements = await delete_data_nodes_and_edges(ctx.dataset.id, doc.id, ctx.user.id)
    await _invalidate_sessions(ctx, deleted_elements.node_ids, deleted_elements.edge_ids)
    # After the authorized graph delete and the invalidation, which uses the ids
    # only this delete returns. The Data row stays, so evidence lookups would
    # still cite the purged chunks; a retry purges by data id again.
    await delete_edge_evidence(ctx.dataset.id, doc.id)
    logger.info(
        "Purged prior derived artifacts of DLT source data item %s before re-emission.",
        doc.id,
    )


async def _replace_changed_rows(
    doc: DltSourceDocument, manifest: dict, applied: dict[str, str | None], ctx: "PipelineContext"
) -> None:
    """Delete the rows the manifest no longer has as the graph holds them, and tell the
    tasks that follow which rows to leave alone."""
    from cognee.infrastructure.databases.provenance import make_chunk_source_ref_key
    from cognee.infrastructure.databases.unified import get_unified_engine
    from cognee.modules.data.methods import get_authorized_dataset
    from cognee.modules.graph.methods.deleted_graph_elements import DeletedGraphElements
    from cognee.modules.users.exceptions import PermissionDeniedError
    from cognee.tasks.ingestion.dlt_schema_graph import (
        column_value_node_id,
        emit_dlt_schema_graph,
    )
    from cognee.tasks.ingestion.dlt_unheld_values import note_values_of_deleted_rows
    from cognee.tasks.ingestion.dlt_utils import manifest_row_revision
    from cognee.tasks.ingestion.extract_dlt_source_edges import manifest_tables

    tables = manifest.get("tables", {})
    node_set = doc.node_set_names()
    wanted = {
        row["node_id"]: manifest_row_revision(
            row, tables.get(row["table_name"], {}).get("foreign_keys", []), node_set
        )
        for row in manifest.get("rows", [])
    }
    kept = await _rows_written_whole(
        doc,
        manifest,
        {node_id for node_id, revision in applied.items() if wanted.get(node_id) == revision},
    )
    stale = sorted(set(applied) - kept)

    if stale:
        # Replacing rows deletes from the dataset, as purging the source does: a denial
        # is raised, since skipping would present stale rows as fresh.
        if await get_authorized_dataset(ctx.user, ctx.dataset.id, "delete") is None:
            raise PermissionDeniedError(
                message=(
                    f"{len(stale)} row(s) of a DLT source in dataset {ctx.dataset.id} changed. "
                    "Replacing them needs delete permission on the dataset."
                )
            )
        unified = await get_unified_engine()
        removal = await unified.delete_by_source_refs(
            [make_chunk_source_ref_key(ctx.dataset.id, doc.id, UUID(node_id)) for node_id in stale]
        )
        deleted = DeletedGraphElements.from_source_ref_removal(removal)
        # The value nodes they pointed at are checked once the run has written its rows.
        note_values_of_deleted_rows(
            ctx.dataset.id, doc.id, ctx.user.id, removal.deleted_edges, set(stale)
        )
        await _invalidate_sessions(ctx, deleted.node_ids, deleted.edge_ids)

    doc._applied_row_ids = kept
    # The tasks that follow take these as written by an earlier batch of the run: a kept
    # row's foreign-key edge to a row emitted now is written again, and a value node a
    # kept row holds is neither written nor embedded again.
    ctx.extras.setdefault("dlt_written_row_ids", set()).update(kept)
    ctx.extras.setdefault("dlt_emitted_value_node_ids", set()).update(
        column_value_node_id(row["table_name"], column, value)
        for row in manifest.get("rows", [])
        if row["node_id"] in kept
        for column, value in (row.get("column_values") or {}).items()
    )

    emitted = len(wanted) - len(kept)
    if not emitted:
        # No row follows to carry the tables through the tasks after this one, and the
        # manifest differs from the one the graph was built from: a table's row count,
        # or something of the source that is in no row, such as its label.
        await emit_dlt_schema_graph(manifest_tables(str(doc.id), manifest), [], ctx)
    logger.info(
        "DLT source data item %s: %d row(s) kept, %d deleted, %d to emit.",
        doc.id,
        len(kept),
        len(stale),
        emitted,
    )


async def _rows_written_whole(doc: Document, manifest: dict, row_ids: set[str]) -> set[str]:
    """The rows of ``row_ids`` that have their edge to their table.

    That edge is the last thing ``emit_dlt_schema_graph`` writes for a row, after its node,
    its vector and its other edges. A run that stopped between those writes without
    rolling back (the process was killed, or the rollback failed too) left the row with
    its node and revision and without some of its edges; taking it for written would
    leave them missing for good.
    """
    from cognee.infrastructure.databases.graph import get_graph_engine
    from cognee.tasks.ingestion.dlt_schema_graph import ROW_OF_TABLE_EDGE, _table_node_id

    if not row_ids:
        return set()
    scope = str(doc.id)
    table_node_ids: dict[str, str] = {}
    edges = []
    for row in manifest.get("rows", []):
        if row["node_id"] not in row_ids:
            continue
        table_name = row["table_name"]
        if table_name not in table_node_ids:
            table_node_ids[table_name] = str(_table_node_id(table_name, scope))
        edges.append((row["node_id"], table_node_ids[table_name], ROW_OF_TABLE_EDGE))
    graph = await get_graph_engine()
    return {str(source_id) for source_id, _, _ in await graph.has_edges(edges)}


async def _invalidate_sessions(ctx: "PipelineContext", node_ids, edge_ids) -> None:
    """Session answers that used the deleted elements would replay the stale content after
    the re-emission (the "revise" contamination of COG-5835); invalidate them best-effort."""
    try:
        from cognee.modules.session_lifecycle.invalidate_sessions import (
            invalidate_sessions_for_deleted_data,
        )

        await invalidate_sessions_for_deleted_data(
            ctx.dataset.id, node_ids, edge_ids, user_id=ctx.user.id
        )
    except Exception as error:
        logger.warning(
            "Session invalidation after DLT purge failed (non-fatal): %s", error, exc_info=True
        )
