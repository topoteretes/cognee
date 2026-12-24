import os
from uuid import UUID

from cognee.base_config import get_base_config
from cognee.context_global_variables import backend_access_control_enabled
from cognee.infrastructure.databases.exceptions import DatasetStorageMissingError
from cognee.infrastructure.databases.graph.config import get_graph_context_config
from cognee.infrastructure.databases.graph.get_graph_engine import (
    get_graph_engine,
    is_corrupt_graph_store_open_error,
)
from cognee.infrastructure.databases.provenance.markers import stores_provenance_in_graph
from cognee.infrastructure.databases.unified import get_unified_engine
from cognee.infrastructure.databases.unified.unified_store_engine import (
    GraphProvenanceReadCorruptionError,
)
from cognee.infrastructure.databases.utils.get_or_create_dataset_database import (
    _existing_dataset_database,
)
from cognee.infrastructure.databases.utils.preflight_dataset_storage import (
    ensure_dataset_storage_exists,
)
from cognee.modules.data.methods.get_authorized_dataset import get_authorized_dataset
from cognee.modules.graph.legacy.has_edges_in_legacy_ledger import has_edges_in_legacy_ledger
from cognee.modules.graph.legacy.has_nodes_in_legacy_ledger import has_nodes_in_legacy_ledger
from cognee.modules.graph.methods import (
    delete_dataset_related_edges,
    delete_dataset_related_nodes,
    get_dataset_related_edges,
    get_dataset_related_nodes,
    get_global_dataset_related_edges,
    get_global_dataset_related_nodes,
)
from cognee.modules.graph.methods.delete_from_graph_and_vector import (
    delete_from_graph_and_vector,
)
from cognee.modules.graph.methods.deleted_graph_elements import DeletedGraphElements
from cognee.modules.users.methods.get_user import get_user
from cognee.shared.logging_utils import get_logger

logger = get_logger("delete_dataset_nodes_and_edges")


async def delete_dataset_nodes_and_edges(
    dataset_id: UUID, user_id: UUID, *, allow_missing_storage: bool = False
) -> DeletedGraphElements:
    """Remove dataset artifacts and ownership records.

    Only a full dataset delete may allow missing storage: its caller must then
    drop the remaining stores through the dataset handlers. Standalone artifact
    cleanup still fails if a store is missing.
    """
    user = await get_user(user_id)
    # Check if user has delete permission for the dataset before proceeding with deletion of related graph/vector nodes and edges.
    dataset = await get_authorized_dataset(user, dataset_id, "delete")
    dataset_id = dataset.id

    storage_missing = False
    if allow_missing_storage and backend_access_control_enabled():
        row = await _existing_dataset_database(dataset_id)
        if row is not None:
            try:
                await ensure_dataset_storage_exists(row, use_cache=False)
            except DatasetStorageMissingError:
                storage_missing = True

    if not storage_missing:
        provider = get_graph_context_config()["graph_database_provider"].lower()
        corruption_error = None
        graph_provenance = False
        if provider in ("ladybug", "kuzu"):
            try:
                await get_graph_engine()
            except Exception as error:
                if not is_corrupt_graph_store_open_error(error):
                    raise
                corruption_error = error

        if corruption_error is None:
            unified = await get_unified_engine()
            if unified.supports_graph_provenance_delete():
                graph_engine = unified.graph
                try:
                    graph_provenance = await stores_provenance_in_graph(graph_engine)
                except Exception as error:
                    if provider not in ("ladybug", "kuzu") or not is_corrupt_graph_store_open_error(
                        error
                    ):
                        raise
                    corruption_error = error

        if graph_provenance:
            try:
                await unified.delete_by_dataset_id(str(dataset_id))
            except GraphProvenanceReadCorruptionError as error:
                if provider not in ("ladybug", "kuzu"):
                    raise
                corruption_error = error
            else:
                return DeletedGraphElements()

        if corruption_error is not None:
            if not allow_missing_storage or not backend_access_control_enabled():
                raise corruption_error
            graph_database_name = (
                f"{dataset_id}.pkl" if provider == "kuzu" else f"{dataset_id}.lbug"
            )
            owner_id = getattr(dataset, "owner_id", getattr(user, "id", "unknown"))
            graph_database_path = os.path.join(
                get_base_config().system_root_directory,
                "databases",
                str(owner_id),
                graph_database_name,
            )

            logger.warning(
                "Corrupt or unreadable graph store detected during dataset deletion; "
                "skipping graph traversal and continuing store cleanup: "
                "dataset_id=%s owner_id=%s provider=%s graph_database_name=%s "
                "graph_database_path=%s original_error=%s",
                dataset_id,
                owner_id,
                provider,
                graph_database_name,
                graph_database_path,
                corruption_error,
                exc_info=(
                    type(corruption_error),
                    corruption_error,
                    corruption_error.__traceback__,
                ),
            )

            await delete_dataset_related_nodes(dataset_id)
            await delete_dataset_related_edges(dataset_id)
            return DeletedGraphElements()

    if backend_access_control_enabled():
        affected_nodes = await get_dataset_related_nodes(dataset_id)
        affected_edges = await get_dataset_related_edges(dataset_id) if affected_nodes else []
    else:
        affected_nodes = await get_global_dataset_related_nodes(dataset_id)
        affected_edges = (
            await get_global_dataset_related_edges(dataset_id) if affected_nodes else []
        )

    if affected_nodes and not storage_missing:
        is_legacy_node = await has_nodes_in_legacy_ledger(affected_nodes)
        is_legacy_edge = await has_edges_in_legacy_ledger(affected_edges)

        await delete_from_graph_and_vector(
            affected_nodes, affected_edges, is_legacy_node, is_legacy_edge
        )

    # Always clean up relational ownership records, even when no unique
    # graph/vector nodes needed deletion (e.g. shared nodes across datasets).
    await delete_dataset_related_nodes(dataset_id)
    await delete_dataset_related_edges(dataset_id)
    return DeletedGraphElements.from_ledger_rows(
        affected_nodes or [], affected_edges or [], owned=bool(affected_nodes)
    )
