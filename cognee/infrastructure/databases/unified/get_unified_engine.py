from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.infrastructure.databases.graph.config import get_graph_context_config
from cognee.infrastructure.databases.vector import get_vector_engine_async
from cognee.infrastructure.databases.vector.config import get_vectordb_context_config

from .capabilities import EngineCapability
from .unified_store_engine import UnifiedStoreEngine

HYBRID_PROVIDERS = {}
# Providers selected by USE_UNIFIED_PROVIDER rather than by the graph/vector
# provider pair. Empty since the Postgres hybrid adapter moved out of tree —
# the hook stays so a future unified backend has somewhere to register.
UNIFIED_PROVIDERS = set()


def _is_hybrid_provider(graph_config: dict, vector_config: dict) -> bool:
    import os

    # USE_UNIFIED_PROVIDER flag overrides both graph and vector providers
    unified = os.environ.get("USE_UNIFIED_PROVIDER", "")
    if unified and unified in UNIFIED_PROVIDERS:
        return True

    # Paired providers: graph and vector name the same hybrid backend
    graph_provider = graph_config.get("graph_database_provider", "")
    vector_provider = vector_config.get("vector_db_provider", "")
    return graph_provider in HYBRID_PROVIDERS and graph_provider == vector_provider


async def _create_hybrid_adapter(graph_config: dict, vector_config: dict):
    """Create a single adapter instance for a hybrid backend."""
    import os

    unified_provider = os.environ.get("USE_UNIFIED_PROVIDER", "")
    provider = unified_provider or graph_config["graph_database_provider"]

    raise OSError(f"Unsupported hybrid provider: {provider}")


def _same_postgres_database(graph_engine, vector_engine) -> bool:
    """Whether the graph and the vectors are Postgres adapters of one database with one
    user, so one statement can join the graph's edges to the stored vectors.

    The adapters announce their side of the join with a class attribute. They may be
    pinned to different schemas of the database: the vector tables carry their schema
    in the SQL. The user must be the same because the statement runs on the graph's
    connection and reads the vector tables.
    """
    if not getattr(graph_engine, "supports_nearest_neighbors", False):
        return False
    if not getattr(vector_engine, "supports_scoring_tables", False):
        return False
    graph_url, vector_url = graph_engine.engine.url, vector_engine.engine.url
    return (graph_url.host, graph_url.port, graph_url.database, graph_url.username) == (
        vector_url.host,
        vector_url.port,
        vector_url.database,
        vector_url.username,
    )


async def get_unified_engine() -> UnifiedStoreEngine:
    """Build a UnifiedStoreEngine for the current async context.

    - Reads the same context variables as get_graph_engine / get_vector_engine_async
      so multi-tenant routing works identically.
    - Detects hybrid providers (where graph and vector share a backend) and
      creates a single adapter instance with HYBRID_* capabilities.
    - For separate backends, delegates to the existing cached factories. A Postgres
      graph and pgvector in one database stay two adapters and get HYBRID_SEARCH:
      their tables can be joined in one statement (``nearest_neighbors``).

    This function is NOT cached itself because it must respect per-request
    ContextVar values.  The underlying engine factories (get_graph_engine,
    get_vector_engine_async) do their own caching.
    """
    graph_config = get_graph_context_config()
    vector_config = get_vectordb_context_config()

    if _is_hybrid_provider(graph_config, vector_config):
        adapter = await _create_hybrid_adapter(graph_config, vector_config)
        if hasattr(adapter, "initialize"):
            await adapter.initialize()
        return UnifiedStoreEngine(
            graph_engine=adapter,
            vector_engine=adapter,
            capabilities=(
                EngineCapability.GRAPH
                | EngineCapability.VECTOR
                | EngineCapability.HYBRID_WRITE
                | EngineCapability.HYBRID_SEARCH
            ),
        )

    graph_engine = await get_graph_engine()
    vector_engine = await get_vector_engine_async()

    capabilities = EngineCapability.GRAPH | EngineCapability.VECTOR
    if _same_postgres_database(graph_engine, vector_engine):
        capabilities |= EngineCapability.HYBRID_SEARCH
    return UnifiedStoreEngine(
        graph_engine=graph_engine,
        vector_engine=vector_engine,
        capabilities=capabilities,
    )
