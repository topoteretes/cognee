from cognee.modules.data.deletion import prune_data as _prune_data
from cognee.modules.data.deletion import prune_system as _prune_system


class prune:
    """Reset Cognee's stored state, exposed as ``cognee.prune``.

    Use these to start from a clean slate in development, tests and examples. A full reset is
    ``await cognee.prune.prune_data()`` followed by
    ``await cognee.prune.prune_system(metadata=True)``. Both are irreversible and perform no
    permission checks: they act on every user's and dataset's data, so keep them out of
    request paths serving real users.
    """

    @staticmethod
    async def prune_data():
        """Delete every stored raw file under the configured data root directory.

        Removes the original files that ``add()`` saved for ingestion. Graph, vector,
        relational and cache stores are left untouched; call ``prune_system`` to clear those.
        Closes any open cache engine before removing files. The call is recorded as a
        ``prune_data`` operation.
        """
        await _prune_data()

    @staticmethod
    async def prune_system(graph=True, vector=True, metadata=False, cache=True):
        """Delete Cognee's stores, choosing which ones with the flags.

        With backend access control enabled, the graph and vector flags delete each
        dataset's own database listed in the ``dataset_database`` table; otherwise they clear
        the single configured graph or vector store. The cached graph and vector engines are
        reset for the flags that are set, so the next use builds fresh ones. Unless ``metadata`` is
        True, the call is recorded as a ``prune_system`` operation.

        Args:
            graph: Delete the knowledge graph (nodes and edges built by ``cognify()``).
            vector: Delete vector collections. With access control enabled, also drops the
                dataset routing collection and the recorded embedding models, so a model
                change after the prune does not report a false dimension mismatch.
            metadata: Delete the relational database, including users, datasets, permissions
                and pipeline run history. Defaults to False so accounts and dataset
                definitions survive a data reset.
            cache: Delete the Cognee cache directory and, when session caching or usage
                logging is enabled, empty the cache backend (session memory, usage logs).

        Raises:
            SharedDatabasePruneError: ``vector`` is True, ``metadata`` is False, backend
                access control is disabled, and PGVector shares the relational PostgreSQL
                database. Raised before the graph is deleted. Pass ``metadata=True`` or point
                ``VECTOR_DB_NAME`` at a dedicated database.
        """
        await _prune_system(graph, vector, metadata, cache)


if __name__ == "__main__":
    import asyncio

    async def main():
        await prune.prune_data()
        await prune.prune_system()

    asyncio.run(main())
