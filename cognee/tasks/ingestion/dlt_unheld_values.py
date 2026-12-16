"""Remove the value nodes of a DLT table source that no row points at any more.

A value node (one value of one column of one table) belongs to the source that emitted it,
not to the rows that hold the value, so a value many rows share carries one owner. It
therefore survives the rows that held it. When rows of a source are deleted
(``purge_stale_dlt_source_artifacts``), the value nodes they pointed at are noted here, and
once the items of the cognify run are done, the ones no row points at any more are removed.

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


@dataclass
class _Noted:
    """The value nodes to check for one source of a dataset, and who deleted the rows."""

    user_id: UUID
    value_ids: set[str] = field(default_factory=set)


# dataset id -> source (manifest data id) -> what its deleted rows pointed at. Filled and
# emptied within one cognify run of the dataset, which holds the dataset's lock.
_noted: dict[UUID, dict[UUID, _Noted]] = {}


def note_values_of_deleted_rows(
    dataset_id: UUID, data_id: UUID, user_id: UUID, deleted_edges, deleted_row_ids: set[str]
) -> None:
    """Note what the edges that went with deleted rows pointed at, for the check after the
    run's writes (``remove_unheld_dlt_values``)."""
    targets = {edge.target_id for edge in deleted_edges if edge.source_id in deleted_row_ids}
    if targets:
        noted = _noted.setdefault(dataset_id, {}).setdefault(data_id, _Noted(user_id))
        noted.value_ids |= targets


async def remove_unheld_dlt_values() -> int:
    """Part of the ``after_items_ran`` step of cognify: remove the noted value nodes that no
    row points at any more. Returns how many nodes went.

    A value node keeps one ``has_value`` edge from the column node of each source that owns
    it, and gains an edge from every row that holds the value. So one with no more edges
    than owners is held by no row of any source, and goes with its vector and those edges,
    whichever sources own it. A node with more edges is held by a row and is left as it
    is, with every owner it has: when the rows are another source's only, this source's
    ownership stays on it until that happens.
    """
    from cognee.infrastructure.databases.graph import get_graph_engine
    from cognee.infrastructure.databases.provenance import parse_source_ref_key
    from cognee.infrastructure.databases.provenance.delete_data import EdgeIdentity
    from cognee.infrastructure.databases.unified import get_unified_engine
    from cognee.infrastructure.databases.unified.provenance_delete_planner import (
        execute_source_ref_removal,
    )
    from cognee.modules.graph.methods.deleted_graph_elements import DeletedGraphElements
    from cognee.modules.session_lifecycle.invalidate_sessions import (
        invalidate_sessions_for_deleted_data,
    )
    from cognee.tasks.ingestion.dlt_schema_graph import _column_node_id

    dataset_id = current_dataset_id.get()
    sources = _noted.pop(dataset_id, {})
    if not sources:
        return 0

    graph = await get_graph_engine()
    unified = await get_unified_engine()
    removed_nodes = 0
    for noted in sources.values():
        candidates = await graph.get_node_delete_data(sorted(noted.value_ids))
        values = {
            node_id: data
            for node_id, data in candidates.items()
            if data.node_type == _VALUE_NODE_TYPE
        }
        if not values:
            continue
        most_owners = max(len(data.source_ref_keys) for data in values.values())
        edges = await graph.count_relations(list(values), at_most=most_owners + 1)
        unheld = {
            node_id: data
            for node_id, data in values.items()
            if edges.get(node_id, 0) <= len(data.source_ref_keys)
        }
        if not unheld:
            continue

        # No row of any source holds them, so they go whole: every owner's key, and the
        # ``has_value`` edges that are all they have left.
        # A value node is named ``<table>:<column>:<value>``, and each owner's column node
        # is scoped to that source.
        column_edges = []
        for node_id, data in unheld.items():
            table_name, column, _ = str(data.node_properties.get("name", "")).split(":", 2)
            column_edges.extend(
                EdgeIdentity(
                    str(_column_node_id(table_name, column, str(owner.data_id))),
                    node_id,
                    "has_value",
                )
                for owner in map(parse_source_ref_key, data.source_ref_keys)
            )
        edge_data = await graph.get_edge_delete_data(column_edges)
        removal = await execute_source_ref_removal(
            graph,
            unified.vector,
            node_data=unheld,
            edge_data=edge_data,
            refs_by_node={node_id: data.source_ref_keys for node_id, data in unheld.items()},
            refs_by_edge={edge: data.source_ref_keys for edge, data in edge_data.items()},
        )
        deleted = DeletedGraphElements.from_source_ref_removal(removal)
        removed_nodes += len(deleted.node_ids)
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
    if removed_nodes:
        logger.info(
            "Dataset %s: removed %d DLT value node(s) no row holds.", dataset_id, removed_nodes
        )
    return removed_nodes
