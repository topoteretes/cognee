"""Check per-dataset Postgres storage before starting a write pipeline (CLO-1871)."""

from cognee.infrastructure.databases.graph.config import get_graph_config
from cognee.infrastructure.databases.postgres import ensure_pg_database_exists
from cognee.infrastructure.databases.utils.get_or_create_dataset_database import (
    _existing_dataset_database,
    get_or_create_dataset_database,
)
from cognee.infrastructure.databases.utils.resolve_dataset_database_connection_info import (
    resolve_dataset_database_connection_info,
)
from cognee.infrastructure.databases.vector import get_vectordb_config
from cognee.modules.users.methods import get_user
from cognee.modules.users.models import DatasetDatabase


async def preflight_dataset_storage(dataset) -> None:
    """Called after authorization, under the write/delete lock, before any run starts.

    Only database-per-dataset Postgres handlers need this check. Shared-schema
    handlers do not consume additional databases. No project API credentials or
    guessed database-count cap are needed: the provider's CREATE is authoritative.
    Existing storage is untouched. Missing registered storage raises an actionable
    error instead of silently recreating an empty graph/vector store that
    incremental loading would skip rebuilding. Successful existence checks are
    memoized by the Postgres admin helper for this process.
    """
    from cognee.context_global_variables import backend_access_control_enabled

    if not backend_access_control_enabled():
        return
    if (
        get_graph_config().graph_dataset_database_handler != "postgres_graph"
        and get_vectordb_config().vector_dataset_database_handler != "pgvector"
    ):
        return

    from cognee.infrastructure.databases.dataset_queue import dataset_queue

    row = await _existing_dataset_database(dataset.id)
    if row is None:
        # Only first provisioning competes for a slot. Existing datasets must
        # reach the background run handoff before waiting on the execution queue.
        async with dataset_queue().acquire():
            owner = await get_user(dataset.owner_id)
            row = await get_or_create_dataset_database(dataset.id, owner)
    await ensure_dataset_storage_exists(row)


async def ensure_dataset_storage_exists(row: DatasetDatabase, *, use_cache: bool = True) -> None:
    """Check registered per-dataset Postgres stores without creating anything."""
    row = await resolve_dataset_database_connection_info(row)
    stores = []
    if row.graph_dataset_database_handler == "postgres_graph":
        info = row.graph_database_connection_info
        stores.append(
            (
                row.graph_database_name,
                info["graph_database_host"],
                info["graph_database_port"],
                info["graph_database_username"],
                info["graph_database_password"],
            )
        )
    if row.vector_dataset_database_handler == "pgvector":
        info = row.vector_database_connection_info
        stores.append(
            (
                row.vector_database_name,
                info["host"],
                info["port"],
                info["username"],
                info["password"],
            )
        )
    # Graph and vectors normally share one Neon database. Check it once; never
    # connect to either store's payload tables simply to check capacity.
    for name, host, port, username, password in dict.fromkeys(stores):
        await ensure_pg_database_exists(name, host, port, username, password, use_cache=use_cache)
