"""Read-only detection of graph/vector artifacts that lost their ``Data`` row.

Deleting or restoring only one store can leave artifacts behind in another:
graph nodes whose source ref points at a ``Data`` row that no longer exists,
and vector rows whose graph node is gone. Every existing delete path starts
from graph source refs, so the vector-only rows are unreachable by any API.

This module reports both classes without deleting anything. An operator can
inspect the report and decide whether to repair, re-ingest, or clean up; a
later change can add a cleanup command once the detection is trusted.
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from cognee.context_global_variables import (
    backend_access_control_enabled,
    set_database_global_context_variables,
)
from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.infrastructure.databases.provenance.source_refs import parse_source_ref_key
from cognee.infrastructure.databases.vector import get_vector_engine_async
from cognee.modules.users.exceptions import PermissionDeniedError
from cognee.modules.users.models import User

from .get_authorized_dataset import get_authorized_dataset
from .get_data_ids_by_dataset import get_data_ids_by_dataset

# Collections whose rows are graph-backed DataPoints. Other collections (for
# example truth centroids) are intentionally vector-only and must not be
# reported as drift.
_GRAPH_BACKED_VECTOR_COLLECTIONS = (
    "DocumentChunk_text",
    "TextDocument_name",
    "TextSummary_text",
)

# Keep graph lookups bounded; a dataset can hold many chunks.
_GRAPH_ID_BATCH = 500


@dataclass(frozen=True)
class CrossStoreDriftReport:
    """What a read-only cross-store scan found for one dataset.

    Attributes:
        dataset_id: The scanned dataset.
        data_item_count: Number of ``Data`` rows that still exist.
        graph_nodes_missing_data: Node id -> source-ref data ids that have no
            ``Data`` row. The node may still have other, valid refs.
        vector_rows_missing_graph: Collection -> vector row ids with no graph
            node. These are the rows no delete path can reach.
        vector_row_scope: ``"dataset"`` when access control gives the dataset
            its own vector store, or ``"shared"`` when all datasets share one.
            In shared scope the orphaned rows cannot be attributed to a single
            dataset, so the caller must treat them as store-wide findings.
    """

    dataset_id: UUID
    data_item_count: int
    graph_nodes_missing_data: dict[str, list[str]]
    vector_rows_missing_graph: dict[str, list[str]]
    vector_row_scope: str

    @property
    def has_drift(self) -> bool:
        return bool(self.graph_nodes_missing_data or self.vector_rows_missing_graph)

    def as_dict(self) -> dict:
        """Serialize the report for a CLI or an API response."""
        return {
            "dataset_id": str(self.dataset_id),
            "data_item_count": self.data_item_count,
            "has_drift": self.has_drift,
            "graph_nodes_missing_data": self.graph_nodes_missing_data,
            "vector_rows_missing_graph": self.vector_rows_missing_graph,
            "vector_row_scope": self.vector_row_scope,
        }


async def _existing_graph_node_ids(graph_engine, node_ids: list[str]) -> set[str]:
    """Return the subset of ``node_ids`` the graph currently holds."""
    found: set[str] = set()
    for start in range(0, len(node_ids), _GRAPH_ID_BATCH):
        batch = node_ids[start : start + _GRAPH_ID_BATCH]
        for node in await graph_engine.get_nodes(batch):
            node_id = getattr(node, "id", node)
            found.add(str(node_id))
    return found


async def detect_cross_store_drift(
    dataset_id: UUID,
    user: User,
) -> CrossStoreDriftReport:
    """Report graph/vector artifacts whose ``Data`` row or graph node is gone.

    Read-only: no node, vector row, or ``Data`` row is deleted. The caller must
    be able to read ``dataset_id``. Detection is limited to graph-provenance
    stores; an adapter without ``find_node_source_refs_by_dataset`` raises its
    usual unsupported-capability error rather than reporting a false clean bill.
    """
    dataset = await get_authorized_dataset(user, dataset_id, "read")
    if dataset is None:
        raise PermissionDeniedError(f"Dataset {dataset_id} not accessible.")

    data_by_dataset = await get_data_ids_by_dataset([dataset.id])
    data_ids = {str(data_id) for data_id in data_by_dataset.get(dataset.id, [])}

    graph_nodes_missing_data: dict[str, list[str]] = {}
    vector_rows_missing_graph: dict[str, list[str]] = {}
    vector_row_scope = "dataset" if backend_access_control_enabled() else "shared"

    async with set_database_global_context_variables(dataset.id, dataset.owner_id):
        graph_engine = await get_graph_engine()
        vector_engine = await get_vector_engine_async()

        refs_by_node = await graph_engine.find_node_source_refs_by_dataset(str(dataset.id))
        for node_id, refs in refs_by_node.items():
            missing: set[str] = set()
            for ref in refs:
                try:
                    parsed = parse_source_ref_key(ref)
                except ValueError:
                    # A malformed ref is a different defect; it cannot name a
                    # Data row, so it does not belong in this report.
                    continue
                if parsed.dataset_id != dataset.id:
                    continue
                if str(parsed.data_id) not in data_ids:
                    missing.add(str(parsed.data_id))
            if missing:
                graph_nodes_missing_data[str(node_id)] = sorted(missing)

        existing_collections = set(await vector_engine.get_collection_names())
        for collection in _GRAPH_BACKED_VECTOR_COLLECTIONS:
            if collection not in existing_collections:
                continue
            row_ids = [str(row_id) for row_id in await vector_engine.get_data_point_ids(collection)]
            if not row_ids:
                continue
            graph_ids = await _existing_graph_node_ids(graph_engine, row_ids)
            orphaned = [row_id for row_id in row_ids if row_id not in graph_ids]
            if orphaned:
                vector_rows_missing_graph[collection] = sorted(orphaned)

    return CrossStoreDriftReport(
        dataset_id=dataset.id,
        data_item_count=len(data_ids),
        graph_nodes_missing_data=graph_nodes_missing_data,
        vector_rows_missing_graph=vector_rows_missing_graph,
        vector_row_scope=vector_row_scope,
    )
