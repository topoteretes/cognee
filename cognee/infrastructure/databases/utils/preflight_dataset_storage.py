"""Check per-dataset Postgres storage before starting a write pipeline (CLO-1871)."""

from cognee.infrastructure.databases.graph.config import get_graph_config
from cognee.infrastructure.databases.postgres import create_pg_database_if_not_exists
from cognee.infrastructure.databases.utils.get_or_create_dataset_database import (
    get_or_create_dataset_database,
)
from cognee.infrastructure.databases.utils.resolve_dataset_database_connection_info import (
    resolve_dataset_database_connection_info,
)
from cognee.infrastructure.databases.vector import get_vectordb_config
from cognee.modules.users.methods import get_user


async def preflight_dataset_storage(dataset) -> None:
    """Called after authorization, under the write/delete lock, before any run starts.

    Only database-per-dataset Postgres handlers need this check. Shared-schema
    handlers do not consume additional databases. No project API credentials or
    guessed database-count cap are needed: the provider's CREATE is authoritative.
    Existing storage is untouched. A missing physical database is recreated using
    the registry's stored host/name; graph/vector adapters initialize its tables
    on use. This repairs failed provisioning, not lost data: recreating a database
    cannot restore content that was deleted outside Cognee.
    """
    from cognee.context_global_variables import backend_access_control_enabled

    if not backend_access_control_enabled():
        return
    if (
        get_graph_config().graph_dataset_database_handler != "postgres_graph"
        and get_vectordb_config().vector_dataset_database_handler != "pgvector"
    ):
        return

    owner = await get_user(dataset.owner_id)
    row = await get_or_create_dataset_database(dataset.id, owner)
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
        created = await create_pg_database_if_not_exists(name, host, port, username, password)
        if created:
            # Cached adapters may have initialized the database before it went
            # missing. Discard those handles so their next use builds tables.
            from cognee.infrastructure.databases.graph.get_graph_engine import graph_engine_cache
            from cognee.infrastructure.databases.vector.create_vector_engine import (
                vector_engine_cache,
            )

            graph_engine_cache.evict_for_database(name)
            vector_engine_cache.evict_for_database(name)
