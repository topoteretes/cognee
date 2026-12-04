import os
from uuid import UUID

from cognee.base_config import get_base_config
from cognee.infrastructure.databases.dataset_database_handler import DatasetDatabaseHandlerInterface
from cognee.infrastructure.databases.graph.get_graph_engine import (
    graph_engine_cache,
)
from cognee.infrastructure.files.storage.get_file_storage import get_file_storage
from cognee.modules.users.models import DatasetDatabase, User


class LadybugDatasetDatabaseHandler(DatasetDatabaseHandlerInterface):
    """
    Handler for interacting with Ladybug Dataset databases.
    """

    @classmethod
    async def create_dataset(cls, dataset_id: UUID | None, user: User | None) -> dict:
        """
        Create a new Ladybug instance for the dataset. Return connection info that will be mapped to the dataset.

        Args:
            dataset_id: Dataset UUID
            user: User object who owns the dataset and is making the request

        Returns:
            dict: Connection details for the created Ladybug instance

        """
        from cognee.infrastructure.databases.graph.config import get_graph_config

        graph_config = get_graph_config()

        if graph_config.graph_database_provider not in ("ladybug", "kuzu"):
            raise ValueError(
                "LadybugDatasetDatabaseHandler can only be used with Ladybug graph database provider."
            )

        graph_db_name = (
            f"{dataset_id}.pkl"
            if graph_config.graph_database_provider == "kuzu"
            else f"{dataset_id}.lbug"
        )
        graph_db_url = graph_config.graph_database_url
        graph_db_key = graph_config.graph_database_key

        return {
            "graph_database_name": graph_db_name,
            "graph_database_url": graph_db_url,
            "graph_database_provider": graph_config.graph_database_provider,
            "graph_database_key": graph_db_key,
            "graph_dataset_database_handler": graph_config.graph_dataset_database_handler,
            "graph_database_connection_info": {},
        }

    @classmethod
    async def delete_dataset(cls, dataset_database: DatasetDatabase):
        base_config = get_base_config()
        databases_directory_path = os.path.join(
            base_config.system_root_directory, "databases", str(dataset_database.owner_id)
        )
        graph_db_name = dataset_database.graph_database_name

        # Never open the database to drop it: opening spawns a fresh engine
        # (in subprocess mode, a worker that must take the on-disk file lock)
        # which races the just-torn-down one. Evict every cached engine for
        # this database — the same DB can sit under multiple cache keys —
        # wait for their in-flight closes to finish (a close deferred behind
        # an idle holder is not waited on; see graph_engine_cache.aevict_for_database),
        # then remove the files directly. Server-backed handlers (e.g.
        # Postgres) are different on purpose: they drop the per-dataset
        # database over a connection, so no file handling applies there.
        await graph_engine_cache.aevict_for_database(graph_db_name)

        file_storage = get_file_storage(databases_directory_path)
        if not await file_storage.is_file(graph_db_name) and await file_storage.file_exists(
            graph_db_name
        ):
            await file_storage.remove_all(graph_db_name)

        # Workers can leave more than the primary lock/WAL behind while
        # checkpointing. Match only this dataset's exact database name so a
        # failed checkpoint, corrupt primary, or already-removed primary cannot
        # strand intent/apply locks or checkpoint WAL files.
        for file_name in await file_storage.list_files("", recursive=False):
            if file_name == graph_db_name or file_name.startswith(f"{graph_db_name}."):
                await file_storage.remove(file_name)
