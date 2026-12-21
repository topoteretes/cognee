"""Remove the value and time nodes of a DLT table source that no row points at any more.

A value node (one value of one column of one table) and a time node (the instant a date
cell states) belong to the source that emitted them, not to the rows that hold them, so
one many rows share carries one owner. It therefore survives the rows that held it. When
rows of a source are deleted (``purge_stale_dlt_source_artifacts``), the nodes they pointed
at are noted here, and once the items of the cognify run are done, the ones no row points
at any more are removed.

After the run's writes, not before: a changed row is deleted and then written again, so
between the two nothing points at a value the row still holds.
"""

from dataclasses import dataclass, field
from uuid import UUID

from cognee.context_global_variables import current_dataset_id
from cognee.shared.logging_utils import get_logger

logger = get_logger("dlt_unheld_values")

# The node type of a value one column of a table holds (``emit_dlt_schema_graph``).
_VALUE_NODE_TYPE = "DltColumn"
# The node type of the instant a date cell states. Unlike a value node it is not a DLT
# source's alone: a document that states the same instant owns the same node.
_TIME_NODE_TYPE = "Timestamp"


@dataclass
class _Noted:
    """The nodes to check for one source of a dataset, and who deleted the rows."""

    user_id: UUID
    value_ids: set[str] = field(default_factory=set)
    # (node id, column, table node id) of the cell edges that went with the deleted rows:
    # where the source's ``has_value`` edge to a time node starts.
    cells: set[tuple[str, str, str]] = field(default_factory=set)


# dataset id -> source (manifest data id) -> what its deleted rows pointed at. Filled within
# one cognify run of the dataset, which holds the dataset's lock, and emptied by the check
# after it; what a failed check leaves is checked by the next run.
_noted: dict[UUID, dict[UUID, _Noted]] = {}


def note_values_of_deleted_rows(
    dataset_id: UUID, data_id: UUID, user_id: UUID, deleted_edges, deleted_row_ids: set[str]
) -> None:
    """Note what the edges that went with deleted rows pointed at, for the check after the
    run's writes (``remove_unheld_dlt_values``)."""
    from cognee.tasks.ingestion.dlt_schema_graph import ROW_OF_TABLE_EDGE

    row_edges = [edge for edge in deleted_edges if edge.source_id in deleted_row_ids]
    targets = {edge.target_id for edge in row_edges}
    if not targets:
        return
    # A cell's column node is found from its row's table. A row deleted without its edge
    # to its table was not written whole; the row that replaces it holds the same cells.
    table_of_row = {
        edge.source_id: edge.target_id
        for edge in row_edges
        if edge.relationship_name == ROW_OF_TABLE_EDGE
    }
    noted = _noted.setdefault(dataset_id, {}).setdefault(data_id, _Noted(user_id))
    noted.value_ids |= targets
    noted.cells |= {
        (edge.target_id, edge.relationship_name, table_of_row[edge.source_id])
        for edge in row_edges
        if edge.relationship_name != ROW_OF_TABLE_EDGE and edge.source_id in table_of_row
    }


async def remove_unheld_dlt_values() -> int:
    """Part of the ``after_items_ran`` step of cognify: remove the noted value and time
    nodes that no row points at any more. Returns how many nodes went.

    A value node keeps one ``has_value`` edge from the column node of each source that owns
    it, and gains an edge from every row that holds the value. So one with no more edges
    than owners is held by no row of any source, and goes with its vector and those edges,
    whichever sources own it. A node with more edges is held by a row and is left as it
    is, with every owner it has: when the rows are another source's only, this source's
    ownership stays on it until that happens.

    A time node with no more edges than owners is held by no row of this source either,
    but its other owners need not be DLT sources, so only this source's ownership and its
    edge from the column are removed: the node goes when nothing else owns it.

    A source is dropped from the noted ones once its check is done, so a check that failed
    is made again by the next cognify run of the dataset.
    """
    from cognee.infrastructure.databases.graph import get_graph_engine

    dataset_id = current_dataset_id.get()
    sources = _noted.get(dataset_id, {})
    if not sources:
        return 0

    graph = await get_graph_engine()
    removed_nodes = 0
    for data_id in list(sources):
        removed_nodes += await _remove_unheld(graph, dataset_id, data_id, sources[data_id])
        del sources[data_id]
    _noted.pop(dataset_id, None)
    if removed_nodes:
        logger.info(
            "Dataset %s: removed %d DLT value node(s) no row holds.", dataset_id, removed_nodes
        )
    return removed_nodes


async def _remove_unheld(graph, dataset_id: UUID, data_id: UUID, noted: _Noted) -> int:
    """Remove the nodes noted for one source that no row holds. Returns how many went."""
    from cognee.infrastructure.databases.provenance import (
        make_source_ref_key,
        parse_source_ref_key,
    )
    from cognee.infrastructure.databases.provenance.delete_data import EdgeIdentity
    from cognee.infrastructure.databases.unified import get_unified_engine
    from cognee.infrastructure.databases.unified.provenance_delete_planner import (
        execute_source_ref_removal,
    )
    from cognee.modules.graph.methods.deleted_graph_elements import DeletedGraphElements
    from cognee.modules.session_lifecycle.invalidate_sessions import (
        invalidate_sessions_for_deleted_data,
    )
    from cognee.tasks.ingestion.dlt_schema_graph import _column_node_id, column_node_id_of_table

    candidates = await graph.get_node_delete_data(sorted(noted.value_ids))
    nodes = {
        node_id: data
        for node_id, data in candidates.items()
        if data.node_type in (_VALUE_NODE_TYPE, _TIME_NODE_TYPE)
    }
    if not nodes:
        return 0
    most_owners = max(len(data.source_ref_keys) for data in nodes.values())
    edges = await graph.count_relations(list(nodes), at_most=most_owners + 1)
    unheld = {
        node_id: data
        for node_id, data in nodes.items()
        if edges.get(node_id, 0) <= len(data.source_ref_keys)
    }
    if not unheld:
        return 0

    source_key = make_source_ref_key(dataset_id, data_id)
    refs_by_node: dict[str, list[str]] = {}
    column_edges: list[EdgeIdentity] = []
    time_edges: set[EdgeIdentity] = set()
    for node_id, data in unheld.items():
        if data.node_type == _TIME_NODE_TYPE:
            # This source's ownership only, and the edges its columns have to the instant.
            refs_by_node[node_id] = [source_key]
            for value_id, column, table_id in noted.cells:
                if value_id == node_id:
                    time_edges.add(
                        EdgeIdentity(
                            str(column_node_id_of_table(table_id, column)), node_id, "has_value"
                        )
                    )
            continue
        # No row of any source holds a value node, so it goes whole: every owner's key, and
        # the ``has_value`` edges that are all it has left. It is named
        # ``<table>:<column>:<value>``, and each owner's column node is scoped to that source.
        refs_by_node[node_id] = data.source_ref_keys
        table_name, column, _ = str(data.node_properties.get("name", "")).split(":", 2)
        column_edges.extend(
            EdgeIdentity(
                str(_column_node_id(table_name, column, str(owner.data_id))), node_id, "has_value"
            )
            for owner in map(parse_source_ref_key, data.source_ref_keys)
        )

    edge_data = await graph.get_edge_delete_data([*column_edges, *sorted(time_edges, key=str)])
    unified = await get_unified_engine()
    removal = await execute_source_ref_removal(
        graph,
        unified.vector,
        node_data=unheld,
        edge_data=edge_data,
        refs_by_node=refs_by_node,
        refs_by_edge={
            edge: [source_key] if edge in time_edges else data.source_ref_keys
            for edge, data in edge_data.items()
        },
    )
    deleted = DeletedGraphElements.from_source_ref_removal(removal)
    # Session answers that used a removed value would repeat it (best-effort).
    try:
        await invalidate_sessions_for_deleted_data(
            dataset_id, deleted.node_ids, deleted.edge_ids, user_id=noted.user_id
        )
    except Exception as error:
        logger.warning(
            "Session invalidation after removing DLT values failed (non-fatal): %s",
            error,
            exc_info=True,
        )
    return len(deleted.node_ids)
