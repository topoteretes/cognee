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
carries one owner. One that no row of the manifest holds any more is removed here too,
and the source's ownership of it only when something else still holds it.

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

# The node types of what one column of a table holds, a value or an instant
# (``emit_dlt_schema_graph``): the source's, shared by every row that holds it.
_VALUE_NODE_TYPES = frozenset({"DltColumn", "Timestamp"})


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
        manifest = await load_dlt_manifest(doc.raw_data_location)
        applied = await _applied_rows(ctx.dataset.id, doc.id)
        if applied is None:
            await _purge_whole_source(doc, ctx)
            continue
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
        deleted.merge(
            await _remove_unheld_values(removal, set(stale), _held_values(manifest), doc, ctx)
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


def _held_values(manifest: dict) -> set[str]:
    """The node id of every value and instant a row of the manifest holds."""
    from cognee.modules.engine.utils.timestamp_from_text import timestamp_from_text
    from cognee.tasks.ingestion.dlt_schema_graph import column_value_node_id

    held: set[str] = set()
    instants: dict[str, str | None] = {}  # time string -> node id, None when it is no date
    for row in manifest.get("rows", []):
        for column, value in (row.get("column_values") or {}).items():
            held.add(str(column_value_node_id(row["table_name"], column, value)))
        for timestamp_str in (row.get("timestamps") or {}).values():
            if timestamp_str not in instants:
                timestamp = timestamp_from_text(timestamp_str)
                instants[timestamp_str] = None if timestamp is None else str(timestamp.id)
            if instants[timestamp_str] is not None:
                held.add(instants[timestamp_str])
    return held


async def _remove_unheld_values(removal, stale_row_ids: set[str], held_values: set[str], doc, ctx):
    """Remove the value and time nodes the deleted rows pointed at that no row of the
    manifest holds.

    Such a node is the source's, so it survives its rows. The ones to check are the
    targets of the edges that went with the deleted rows; one the manifest still names
    stays, also when only a row emitted later in this run holds it. The source's ownership
    of the rest is removed with its ``has_value`` edge from the column: a node something
    else still owns stays in the graph (another source, or for an instant a document that
    states it), and one nothing owns goes with its vector.
    """
    from cognee.infrastructure.databases.graph import get_graph_engine
    from cognee.infrastructure.databases.provenance import make_source_ref_key
    from cognee.infrastructure.databases.provenance.delete_data import EdgeIdentity
    from cognee.infrastructure.databases.unified import get_unified_engine
    from cognee.infrastructure.databases.unified.provenance_delete_planner import (
        execute_source_ref_removal,
    )
    from cognee.modules.graph.methods.deleted_graph_elements import DeletedGraphElements
    from cognee.tasks.ingestion.dlt_schema_graph import (
        ROW_OF_TABLE_EDGE,
        column_node_id_of_table,
    )

    row_edges = [edge for edge in removal.deleted_edges if edge.source_id in stale_row_ids]
    # A cell's column node is found from its row's table (``column_node_id_of_table``).
    table_of_row = {
        edge.source_id: edge.target_id
        for edge in row_edges
        if edge.relationship_name == ROW_OF_TABLE_EDGE
    }
    # (value node id, column, table node id) of every cell edge that went with a deleted
    # row. A row deleted without its edge to its table was not written whole: the row that
    # replaces it holds the same cells.
    cells = {
        (edge.target_id, edge.relationship_name, table_of_row[edge.source_id])
        for edge in row_edges
        if edge.relationship_name != ROW_OF_TABLE_EDGE
        and edge.target_id not in held_values
        and edge.source_id in table_of_row
    }
    if not cells:
        return DeletedGraphElements()

    graph = await get_graph_engine()
    candidates = await graph.get_node_delete_data(sorted({value_id for value_id, _, _ in cells}))
    values = {
        node_id: data for node_id, data in candidates.items() if data.node_type in _VALUE_NODE_TYPES
    }
    if not values:
        return DeletedGraphElements()

    source_key = make_source_ref_key(ctx.dataset.id, doc.id)
    column_edges = [
        EdgeIdentity(str(column_node_id_of_table(table_id, column)), value_id, "has_value")
        for value_id, column, table_id in sorted(cells)
        if value_id in values
    ]
    unified = await get_unified_engine()
    removed = await execute_source_ref_removal(
        graph,
        unified.vector,
        node_data=values,
        edge_data=await graph.get_edge_delete_data(column_edges),
        refs_by_node={value_id: [source_key] for value_id in values},
        refs_by_edge={edge: [source_key] for edge in column_edges},
    )
    return DeletedGraphElements.from_source_ref_removal(removed)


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
