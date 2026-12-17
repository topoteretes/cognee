import json
import os
from functools import lru_cache
from pathlib import Path

import pydantic
from pydantic_settings import BaseSettings, SettingsConfigDict

from cognee.base_config import get_base_config
from cognee.infrastructure.files.storage.remote_storage import is_remote_path
from cognee.root_dir import ensure_absolute_path


class VectorConfig(BaseSettings):
    """
    Manage the configuration settings for the vector database.

    Public methods:
    - to_dict: Convert the configuration to a dictionary.

    Instance variables:
    - vector_db_url: The URL of the vector database.
    - vector_db_port: The port for the vector database.
    - vector_db_name: The name of the vector database.
    - vector_db_key: The key for accessing the vector database.
    - vector_db_provider: The provider for the vector database.
    """

    vector_db_url: str = ""
    vector_db_port: int = 1234
    vector_db_name: str = ""
    vector_db_key: str = ""
    vector_db_provider: str = "lancedb"
    vector_dataset_database_handler: str = "lancedb"
    vector_db_username: str = ""
    vector_db_password: str = ""
    vector_db_host: str = ""
    vector_db_subprocess_enabled: bool = True
    vector_pool_args: str | None = None
    # pgvector only: the number of hash partitions a new collection's table is
    # created with. 1 = one plain table, the layout of every collection created while
    # that was the default. See PGVectorAdapter.create_collection.
    pgvector_collection_partitions: int = pydantic.Field(default=16, ge=1)
    # Rows per vector write (one upsert per batch), ``VECTOR_WRITE_BATCH_SIZE``. Kept
    # apart from the embedding request size: EmbeddingGateway embeds a batch larger
    # than one request in provider-sized requests under the shared request concurrency
    # limit. 128 measured best on pgvector (fewer statements and commits); larger
    # batches stopped paying off and cost memory.
    # Not part of ``to_dict()``, which only carries the engine-construction settings.
    vector_write_batch_size: int = pydantic.Field(default=128, gt=0)
    # LanceDB compaction budgets (FR-0026), shared across the store's tables in one
    # pass: at most this many fragment-rewrite tasks and old-version deletions, and
    # a version is deleted only once its successor is this old. 0 means unlimited
    # for the two budgets; the defaults are the bounded upstream values. Not part of
    # ``to_dict()``.
    lancedb_compaction_max_tasks_per_run: int = pydantic.Field(default=4, ge=0)
    lancedb_compaction_max_versions_per_run: int = pydantic.Field(default=1000, ge=0)
    lancedb_compaction_retention_seconds: int = pydantic.Field(default=300, ge=0)
    # Run a bounded compaction pass while a pipeline is in flight (FR-0026), not
    # only at the end of a completed cognify: after this many completed items
    # and/or once this many seconds have passed since the last pass. 0 disables
    # that trigger. Not part of ``to_dict()``.
    pipeline_compaction_every_n_items: int = pydantic.Field(default=50, ge=0)
    pipeline_compaction_interval_seconds: int = pydantic.Field(default=300, ge=0)
    # Collection name -> length of its vectors, ``VECTOR_COLLECTION_DIMENSIONS`` (JSON),
    # for collections that keep only the first numbers of each vector. Empty: every
    # collection keeps the embedding model's length. See ``collection_vector_length``.
    # Not part of ``to_dict()``: it does not change which engine is built.
    vector_collection_dimensions: dict[str, int] = pydantic.Field(default_factory=dict)

    model_config = SettingsConfigDict(extra="allow")

    @pydantic.model_validator(mode="after")
    def fill_derived(self):
        # Note: When the vector provider is pgvector, automatically use the pgvector
        # dataset handler instead of the default lancedb one. This mirrors the same
        # pattern used in GraphConfig for postgres → postgres_graph.
        provider = self.vector_db_provider.lower()
        self.vector_db_provider = provider
        vector_dataset_database_handler = self.vector_dataset_database_handler.lower()
        self.vector_dataset_database_handler = vector_dataset_database_handler
        if provider == "pgvector" and vector_dataset_database_handler in ("lancedb", "pgvector"):
            self.vector_dataset_database_handler = "pgvector"
        elif provider == "turso" and vector_dataset_database_handler in ("lancedb", "turso"):
            self.vector_dataset_database_handler = "turso"
        return self

    @pydantic.field_validator("vector_collection_dimensions")
    @classmethod
    def check_collection_dimensions(cls, lengths: dict[str, int]) -> dict[str, int]:
        """Refuse an entry that cannot name a collection or a length below 1.

        Whether a length fits the embedding model is checked when a vector engine is
        built (``require_collection_lengths_apply``): the model is known there.
        """
        from .collection_vector_length import check_collection_dimensions_setting

        check_collection_dimensions_setting(lengths)
        return lengths

    @pydantic.model_validator(mode="after")
    def parse_vector_pool_args(self):
        if self.vector_pool_args and isinstance(self.vector_pool_args, str):
            try:
                parsed = json.loads(self.vector_pool_args)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"VECTOR_POOL_ARGS must be valid JSON: {e.msg} (line {e.lineno}, column {e.colno})"
                ) from e
            if isinstance(parsed, dict):
                # Stored as sorted tuple for hashability (cache key compatibility).
                self.vector_pool_args = tuple(sorted(parsed.items()))
            else:
                raise ValueError("VECTOR_POOL_ARGS must be a JSON string representing a dictionary")
        return self

    @pydantic.model_validator(mode="after")
    def validate_paths(self):
        base_config = get_base_config()

        if (
            self.vector_db_url
            and not is_remote_path(self.vector_db_url)
            and Path(self.vector_db_url).exists()
        ):
            # Relative path to absolute
            self.vector_db_url = ensure_absolute_path(
                self.vector_db_url,
            )
        elif not self.vector_db_url:
            # Default path
            databases_directory_path = os.path.join(base_config.system_root_directory, "databases")
            self.vector_db_url = os.path.join(databases_directory_path, "cognee.lancedb")

        import sys

        if sys.platform == "win32" and self.vector_db_url and "://" not in self.vector_db_url:
            if os.path.isabs(self.vector_db_url) and not self.vector_db_url.startswith("\\\\?\\"):
                self.vector_db_url = "\\\\?\\" + os.path.normpath(self.vector_db_url)

        return self

    def to_dict(self) -> dict:
        """
        Convert the configuration settings to a dictionary.

        Returns:
        --------

            - dict: A dictionary containing the vector database configuration settings.
        """
        return {
            "vector_db_url": self.vector_db_url,
            "vector_db_port": self.vector_db_port,
            "vector_db_name": self.vector_db_name,
            "vector_db_key": self.vector_db_key,
            "vector_db_provider": self.vector_db_provider,
            "vector_dataset_database_handler": self.vector_dataset_database_handler,
            "vector_db_username": self.vector_db_username,
            "vector_db_password": self.vector_db_password,
            "vector_db_host": self.vector_db_host,
            "vector_db_subprocess_enabled": self.vector_db_subprocess_enabled,
        }


@lru_cache
def get_vectordb_config():
    """
    Retrieve the cached vector database configuration.

    This function uses the LRU cache to store the instance of `VectorConfig`, allowing for
    efficient reuse without needing to recreate the object multiple times. If a
    configuration is already cached, it returns that instead of creating a new one.

    Returns:
    --------

        - VectorConfig: An instance of `VectorConfig` containing the vector database
          configuration.
    """
    return VectorConfig()


def get_vectordb_context_config():
    """This function will get the appropriate vector db config based on async context."""
    from cognee.context_global_variables import vector_db_config

    if vector_db_config.get():
        return vector_db_config.get()
    return get_vectordb_config().to_dict()
