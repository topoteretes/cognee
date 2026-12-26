from uuid import UUID

from sqlalchemy import text

from cognee.infrastructure.databases.dataset_database_handler import DatasetDatabaseHandlerInterface
from cognee.infrastructure.databases.postgres import (
    create_pg_database_if_not_exists,
    drop_pg_database_if_exists,
    lock_provisioning,
)
from cognee.infrastructure.databases.vector import get_vectordb_config
from cognee.infrastructure.databases.vector.create_vector_engine import (
    create_vector_engine,
    vector_engine_cache,
)
from cognee.modules.users.models import DatasetDatabase, User


class PGVectorDatasetDatabaseHandler(DatasetDatabaseHandlerInterface):
    """
    Handler for interacting with PGVector Dataset databases.
    """

    @classmethod
    async def create_dataset(cls, dataset_id: UUID | None, user: User | None) -> dict:
        vector_config = get_vectordb_config()

        if vector_config.vector_db_provider != "pgvector":
            raise ValueError(
                "PGVectorDatasetDatabaseHandler can only be used with PGVector vector database provider."
            )

        vector_db_name = f"{dataset_id}"

        await create_pg_database_if_not_exists(
            vector_db_name,
            host=vector_config.vector_db_host,
            port=vector_config.vector_db_port,
            username=vector_config.vector_db_username,
            password=vector_config.vector_db_password,
        )

        new_vector_engine = create_vector_engine(
            vector_db_provider=vector_config.vector_db_provider,
            vector_db_url=vector_config.vector_db_url,
            vector_db_name=vector_db_name,
            vector_db_port=vector_config.vector_db_port,
            vector_db_key="",
            vector_db_username=vector_config.vector_db_username,
            vector_db_password=vector_config.vector_db_password,
            vector_db_host=vector_config.vector_db_host,
            vector_dataset_database_handler="pgvector",
        )
        async with new_vector_engine.engine.begin() as connection:
            # IF NOT EXISTS is not race-free: two first uses of a dataset (a recall
            # racing an add) collide on pg_extension's unique index unless serialized.
            await lock_provisioning(connection, vector_db_name)
            await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))

        return {
            "vector_database_provider": vector_config.vector_db_provider,
            "vector_database_url": vector_config.vector_db_url,
            "vector_database_name": vector_db_name,
            "vector_database_connection_info": {
                "port": vector_config.vector_db_port,
                "host": vector_config.vector_db_host,
            },
            "vector_dataset_database_handler": "pgvector",
        }

    @classmethod
    async def resolve_dataset_connection_info(
        cls, dataset_database: DatasetDatabase
    ) -> DatasetDatabase:
        vector_config = get_vectordb_config()
        # Note: For PGVector, we use the vector DB username/password from configuration so it's never stored in the DB
        dataset_database.vector_database_connection_info["username"] = (
            vector_config.vector_db_username
        )
        dataset_database.vector_database_connection_info["password"] = (
            vector_config.vector_db_password
        )
        return dataset_database

    @classmethod
    async def delete_dataset(cls, dataset_database: DatasetDatabase):
        dataset_database = await cls.resolve_dataset_connection_info(dataset_database)

        info = dataset_database.vector_database_connection_info
        await drop_pg_database_if_exists(
            dataset_database.vector_database_name,
            host=info["host"],
            port=info["port"],
            username=info["username"],
            password=info["password"],
        )

        # The pipeline caches its engine for this database under a context-config
        # key (pgvector handler) that differs from other creation paths, so evict
        # by database name — closing every engine and its cached collection
        # metadata. Evict AFTER the drop: an engine resolved concurrently during
        # the drop's awaits would be re-cached and survive a pre-drop eviction.
        # Post-drop nothing stale can persist — engines connect lazily and a fresh
        # adapter starts with empty collection metadata.
        vector_engine_cache.evict_for_database(dataset_database.vector_database_name)
