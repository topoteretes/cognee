import os
from typing import Any

from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.infrastructure.databases.graph.config import get_graph_context_config
from cognee.infrastructure.databases.graph.supported_databases import (
    supported_databases as graph_supported_databases,
)
from cognee.infrastructure.databases.vector import get_vector_engine_async
from cognee.infrastructure.databases.vector.config import get_vectordb_context_config
from cognee.infrastructure.databases.vector.supported_databases import (
    supported_databases as vector_supported_databases,
)

from .capabilities import EngineCapability
from .unified_store_engine import UnifiedStoreEngine

HYBRID_PROVIDERS = {}
# Providers selected by USE_UNIFIED_PROVIDER rather than by the graph/vector
# provider pair. Empty since the Postgres hybrid adapter moved out of tree —
# the hook stays so a future unified backend has somewhere to register.
UNIFIED_PROVIDERS = set()
# Out-of-tree hybrid graph+vector backends registered via use_graph_adapter and
# use_vector_adapter (e.g. FalkorDB) where graph nodes and vector points share
# one store and identity space, without routing through _create_hybrid_adapter.
EXTERNAL_HYBRID_PROVIDERS: set[str] = set()


def _normalize_provider_name(provider_name: str) -> str:
    """Validate and normalize a hybrid provider name to lowercase."""
    if not isinstance(provider_name, str) or not provider_name.strip():
        raise ValueError("Hybrid provider name must be a non-empty string.")
    return provider_name.strip().lower()


def register_hybrid_provider(provider_name: str) -> None:
    """Declare an out-of-tree provider name as a hybrid graph+vector backend."""
    EXTERNAL_HYBRID_PROVIDERS.add(_normalize_provider_name(provider_name))


def unregister_hybrid_provider(provider_name: str) -> None:
    """Remove an out-of-tree provider name from the hybrid backend registry."""
    EXTERNAL_HYBRID_PROVIDERS.discard(_normalize_provider_name(provider_name))


def _lookup_registered_adapter(
    registry: dict[str, Any], raw_provider: str, normalized_provider: str
) -> Any:
    """Look up a registered adapter class by exact or case-normalized provider key."""
    if raw_provider in registry:
        return registry[raw_provider]
    if normalized_provider in registry:
        return registry[normalized_provider]
    for name, adapter in registry.items():
        if isinstance(name, str) and name.strip().lower() == normalized_provider:
            return adapter
    return None


def _has_hybrid_flag(adapter_or_engine: Any) -> bool:
    """Return True when an adapter class or engine instance explicitly sets ``is_hybrid = True``."""
    return getattr(adapter_or_engine, "is_hybrid", False) is True


def _uses_in_core_hybrid_factory(graph_config: dict, vector_config: dict) -> bool:
    """Return True when the active configuration uses the in-core ``_create_hybrid_adapter``."""
    # USE_UNIFIED_PROVIDER flag overrides both graph and vector providers
    unified = os.environ.get("USE_UNIFIED_PROVIDER", "").strip()
    if unified and (unified in UNIFIED_PROVIDERS or unified.lower() in UNIFIED_PROVIDERS):
        return True

    raw_graph = graph_config.get("graph_database_provider", "")
    raw_vector = vector_config.get("vector_db_provider", "")
    if not isinstance(raw_graph, str) or not isinstance(raw_vector, str):
        return False
    graph_provider = raw_graph.strip().lower()
    vector_provider = raw_vector.strip().lower()
    if not graph_provider or graph_provider != vector_provider:
        return False
    return raw_graph in HYBRID_PROVIDERS or graph_provider in HYBRID_PROVIDERS


def _is_hybrid_provider(graph_config: dict, vector_config: dict) -> bool:
    """Return True when graph and vector configs select the same hybrid backend."""
    if _uses_in_core_hybrid_factory(graph_config, vector_config):
        return True

    # Paired providers: graph and vector name the same hybrid backend
    raw_graph = graph_config.get("graph_database_provider", "")
    raw_vector = vector_config.get("vector_db_provider", "")
    if not isinstance(raw_graph, str) or not isinstance(raw_vector, str):
        return False
    graph_provider = raw_graph.strip().lower()
    vector_provider = raw_vector.strip().lower()
    if not graph_provider or graph_provider != vector_provider:
        return False

    if graph_provider in EXTERNAL_HYBRID_PROVIDERS:
        return True

    graph_adapter = _lookup_registered_adapter(graph_supported_databases, raw_graph, graph_provider)
    vector_adapter = _lookup_registered_adapter(
        vector_supported_databases, raw_vector, vector_provider
    )
    return _has_hybrid_flag(graph_adapter) or _has_hybrid_flag(vector_adapter)


def is_hybrid_backend(
    graph_config: dict | None = None,
    vector_config: dict | None = None,
    *,
    graph_engine: Any = None,
    vector_engine: Any = None,
) -> bool:
    """Return True when graph and vector storage share a single hybrid backend.

    Checks provider configuration (in-core ``HYBRID_PROVIDERS`` / ``UNIFIED_PROVIDERS``,
    out-of-tree ``EXTERNAL_HYBRID_PROVIDERS``, and ``is_hybrid = True`` on adapters
    registered via ``use_graph_adapter`` / ``use_vector_adapter`` when both configs
    name the same provider) as well as live engine instances (shared object identity
    or ``is_hybrid = True`` on either engine).
    """
    resolved_graph_config = get_graph_context_config() if graph_config is None else graph_config
    resolved_vector_config = (
        get_vectordb_context_config() if vector_config is None else vector_config
    )
    if _is_hybrid_provider(resolved_graph_config, resolved_vector_config):
        return True
    if graph_engine is not None and graph_engine is vector_engine:
        return True
    return _has_hybrid_flag(graph_engine) or _has_hybrid_flag(vector_engine)


async def _create_hybrid_adapter(graph_config: dict, vector_config: dict):
    """Create a single adapter instance for a hybrid backend."""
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
    - Detects in-core hybrid providers (``HYBRID_PROVIDERS`` / ``UNIFIED_PROVIDERS``)
      and creates a single adapter instance with HYBRID_* capabilities.
    - For separate backends and out-of-tree adapters registered via
      ``use_graph_adapter`` / ``use_vector_adapter``, delegates to the existing
      cached factories. A Postgres graph and pgvector in one database stay two
      adapters and get HYBRID_SEARCH: their tables can be joined in one statement
      (``nearest_neighbors``).

    This function is NOT cached itself because it must respect per-request
    ContextVar values.  The underlying engine factories (get_graph_engine,
    get_vector_engine_async) do their own caching.
    """
    graph_config = get_graph_context_config()
    vector_config = get_vectordb_context_config()

    if _uses_in_core_hybrid_factory(graph_config, vector_config):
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
