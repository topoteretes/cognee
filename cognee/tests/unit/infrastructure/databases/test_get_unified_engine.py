"""Unit tests for get_unified_engine factory and hybrid backend detection."""

from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest

from cognee.context_global_variables import graph_db_config, vector_db_config
from cognee.infrastructure.databases.graph import use_graph_adapter
from cognee.infrastructure.databases.graph.get_graph_engine import graph_engine_cache
from cognee.infrastructure.databases.graph.supported_databases import (
    supported_databases as graph_supported_databases,
)
from cognee.infrastructure.databases.unified.capabilities import EngineCapability
from cognee.infrastructure.databases.unified.get_unified_engine import (
    EXTERNAL_HYBRID_PROVIDERS,
    HYBRID_PROVIDERS,
    _is_hybrid_provider,
    is_hybrid_backend,
    register_hybrid_provider,
    unregister_hybrid_provider,
)
from cognee.infrastructure.databases.vector import use_vector_adapter
from cognee.infrastructure.databases.vector.create_vector_engine import vector_engine_cache
from cognee.infrastructure.databases.vector.supported_databases import (
    supported_databases as vector_supported_databases,
)


class _FakeOutOfTreeAdapter:
    """Minimal stand-in for an out-of-tree adapter registered via use_*_adapter."""

    def __init__(self, **kwargs):
        """Record constructor arguments without touching external services."""
        self.kwargs = kwargs


class _FakeFlaggedHybridAdapter(_FakeOutOfTreeAdapter):
    """Out-of-tree hybrid adapter declaring ``is_hybrid = True`` on its class."""

    is_hybrid = True


@contextmanager
def _registered_out_of_tree_provider(
    provider_name: str,
    adapter_cls: type,
    *,
    declare_hybrid: bool = False,
):
    """Temporarily register an out-of-tree graph+vector adapter and clean up all caches."""
    had_graph = provider_name in graph_supported_databases
    prev_graph = graph_supported_databases.get(provider_name)
    had_vector = provider_name in vector_supported_databases
    prev_vector = vector_supported_databases.get(provider_name)
    normalized = provider_name.strip().lower()
    was_external_hybrid = normalized in EXTERNAL_HYBRID_PROVIDERS

    g_cfg = {
        "graph_database_provider": provider_name,
        "graph_database_url": "localhost",
        "graph_database_port": "6379",
        "graph_database_name": "test_hybrid_db",
        "graph_file_path": "",
        "graph_database_subprocess_enabled": False,
    }
    v_cfg = {
        "vector_db_provider": provider_name,
        "vector_db_url": "localhost",
        "vector_db_port": "6379",
        "vector_db_name": "test_hybrid_db",
        "vector_db_key": "",
        "vector_db_subprocess_enabled": False,
    }

    use_graph_adapter(provider_name, adapter_cls)
    use_vector_adapter(provider_name, adapter_cls)
    if declare_hybrid:
        register_hybrid_provider(provider_name)

    token_g = graph_db_config.set(g_cfg)
    token_v = vector_db_config.set(v_cfg)
    try:
        yield g_cfg, v_cfg
    finally:
        graph_db_config.reset(token_g)
        vector_db_config.reset(token_v)
        graph_engine_cache.evict(**g_cfg)
        vector_engine_cache.evict(**v_cfg)
        if not was_external_hybrid:
            EXTERNAL_HYBRID_PROVIDERS.discard(normalized)
        if had_graph:
            graph_supported_databases[provider_name] = prev_graph
        else:
            graph_supported_databases.pop(provider_name, None)
        if had_vector:
            vector_supported_databases[provider_name] = prev_vector
        else:
            vector_supported_databases.pop(provider_name, None)


class TestIsHybridProvider:
    """Verify config- and registry-based hybrid provider detection."""

    def test_ladybug_lancedb_is_not_hybrid(self, monkeypatch):
        """Default separate embedded providers are not hybrid."""
        monkeypatch.delenv("USE_UNIFIED_PROVIDER", raising=False)
        assert HYBRID_PROVIDERS == {}
        g = {"graph_database_provider": "ladybug"}
        v = {"vector_db_provider": "lancedb"}
        assert _is_hybrid_provider(g, v) is False

    def test_hybrid_graph_only_is_not_hybrid(self):
        """A hybrid graph paired with a separate vector store is not hybrid."""
        g = {"graph_database_provider": "some_hybrid"}
        v = {"vector_db_provider": "lancedb"}
        assert _is_hybrid_provider(g, v) is False

    def test_mismatched_hybrid_is_not_hybrid(self):
        """Mismatched graph and vector provider names are not hybrid."""
        g = {"graph_database_provider": "neo4j"}
        v = {"vector_db_provider": "some_hybrid"}
        assert _is_hybrid_provider(g, v) is False

    def test_empty_configs(self):
        """Empty config dictionaries do not falsely match as hybrid."""
        assert _is_hybrid_provider({}, {}) is False

    def test_register_and_unregister_hybrid_provider(self, monkeypatch):
        """register_hybrid_provider marks matching graph+vector configs hybrid."""
        monkeypatch.delenv("USE_UNIFIED_PROVIDER", raising=False)
        try:
            register_hybrid_provider("  Falkor  ")
            assert "falkor" in EXTERNAL_HYBRID_PROVIDERS
            assert (
                _is_hybrid_provider(
                    {"graph_database_provider": "falkor"},
                    {"vector_db_provider": "falkor"},
                )
                is True
            )
            assert (
                _is_hybrid_provider(
                    {"graph_database_provider": "Falkor"},
                    {"vector_db_provider": "FALKOR"},
                )
                is True
            )
            assert (
                _is_hybrid_provider(
                    {"graph_database_provider": "falkor"},
                    {"vector_db_provider": "lancedb"},
                )
                is False
            )

            unregister_hybrid_provider("FALKOR")
            assert "falkor" not in EXTERNAL_HYBRID_PROVIDERS
            assert (
                _is_hybrid_provider(
                    {"graph_database_provider": "falkor"},
                    {"vector_db_provider": "falkor"},
                )
                is False
            )
            # Second unregister is an idempotent no-op.
            unregister_hybrid_provider("falkor")
        finally:
            EXTERNAL_HYBRID_PROVIDERS.discard("falkor")

    @pytest.mark.parametrize("invalid_name", ["", "   ", None, 123])
    def test_register_and_unregister_reject_invalid_names(self, invalid_name):
        """Empty or non-string provider names fail fast with ValueError."""
        with pytest.raises(ValueError, match="non-empty string"):
            register_hybrid_provider(invalid_name)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="non-empty string"):
            unregister_hybrid_provider(invalid_name)  # type: ignore[arg-type]

    def test_registered_adapter_with_is_hybrid_flag_is_detected(self, monkeypatch):
        """Adapters declaring ``is_hybrid = True`` are detected without register_hybrid_provider."""
        monkeypatch.delenv("USE_UNIFIED_PROVIDER", raising=False)
        with _registered_out_of_tree_provider(
            "falkor_flagged", _FakeFlaggedHybridAdapter, declare_hybrid=False
        ) as (g_cfg, v_cfg):
            assert _is_hybrid_provider(g_cfg, v_cfg) is True
            assert is_hybrid_backend(g_cfg, v_cfg) is True
            assert is_hybrid_backend() is True
            assert (
                _is_hybrid_provider(
                    g_cfg,
                    {"vector_db_provider": "lancedb"},
                )
                is False
            )

    def test_same_provider_name_without_hybrid_declaration_is_not_hybrid(self, monkeypatch):
        """Matching provider names (e.g. turso+turso or separate custom stores) stay non-hybrid."""
        monkeypatch.delenv("USE_UNIFIED_PROVIDER", raising=False)
        assert (
            _is_hybrid_provider(
                {"graph_database_provider": "turso"},
                {"vector_db_provider": "turso"},
            )
            is False
        )
        with _registered_out_of_tree_provider(
            "custom_separate", _FakeOutOfTreeAdapter, declare_hybrid=False
        ) as (g_cfg, v_cfg):
            assert _is_hybrid_provider(g_cfg, v_cfg) is False
            assert is_hybrid_backend(g_cfg, v_cfg) is False

    def test_is_hybrid_backend_checks_engine_instances_safely(self, monkeypatch):
        """is_hybrid_backend detects shared or flagged engine instances while ignoring MagicMocks."""
        monkeypatch.delenv("USE_UNIFIED_PROVIDER", raising=False)
        shared = _FakeOutOfTreeAdapter()
        assert is_hybrid_backend({}, {}, graph_engine=shared, vector_engine=shared) is True

        flagged = _FakeFlaggedHybridAdapter()
        separate = _FakeOutOfTreeAdapter()
        assert is_hybrid_backend({}, {}, graph_engine=flagged, vector_engine=separate) is True
        assert is_hybrid_backend({}, {}, graph_engine=separate, vector_engine=flagged) is True
        assert (
            is_hybrid_backend({}, {}, graph_engine=separate, vector_engine=_FakeOutOfTreeAdapter())
            is False
        )

        # MagicMock fabricates truthy child mocks for unknown attributes; only explicit True counts.
        assert (
            is_hybrid_backend({}, {}, graph_engine=MagicMock(), vector_engine=MagicMock()) is False
        )


@pytest.mark.asyncio
async def test_get_unified_engine_returns_separate_for_defaults(monkeypatch):
    """With default ladybug+lancedb config, get_unified_engine returns separate backends."""
    monkeypatch.delenv("USE_UNIFIED_PROVIDER", raising=False)

    from cognee.infrastructure.databases.unified import get_unified_engine

    engine = await get_unified_engine()

    assert engine.has_capability(EngineCapability.GRAPH)
    assert engine.has_capability(EngineCapability.VECTOR)
    assert not engine.has_capability(EngineCapability.HYBRID_WRITE)
    assert not engine.has_capability(EngineCapability.HYBRID_SEARCH)
    assert not engine.is_hybrid
    assert not engine.is_same_backend
    assert engine.graph is not None
    assert engine.vector is not None


@pytest.mark.asyncio
async def test_get_unified_engine_constructs_registered_out_of_tree_hybrid_provider(monkeypatch):
    """register_hybrid_provider('falkor') marks backend hybrid without crashing get_unified_engine."""
    monkeypatch.delenv("USE_UNIFIED_PROVIDER", raising=False)

    from cognee.infrastructure.databases.unified import get_unified_engine

    with _registered_out_of_tree_provider("falkor", _FakeOutOfTreeAdapter, declare_hybrid=True):
        assert is_hybrid_backend() is True
        engine = await get_unified_engine()
        assert engine.has_capability(EngineCapability.GRAPH)
        assert engine.has_capability(EngineCapability.VECTOR)
        assert not engine.has_capability(EngineCapability.HYBRID_WRITE)
        assert not engine.has_capability(EngineCapability.HYBRID_SEARCH)
        assert engine.graph.__class__ is _FakeOutOfTreeAdapter
        assert engine.vector.__class__ is _FakeOutOfTreeAdapter


@pytest.mark.asyncio
async def test_get_unified_engine_constructs_flagged_out_of_tree_hybrid_adapter(monkeypatch):
    """An adapter class with is_hybrid = True works through get_unified_engine without OSError."""
    monkeypatch.delenv("USE_UNIFIED_PROVIDER", raising=False)

    from cognee.infrastructure.databases.unified import get_unified_engine

    with _registered_out_of_tree_provider(
        "falkor_cls_flag", _FakeFlaggedHybridAdapter, declare_hybrid=False
    ):
        assert is_hybrid_backend() is True
        engine = await get_unified_engine()
        assert engine.has_capability(EngineCapability.GRAPH)
        assert engine.has_capability(EngineCapability.VECTOR)
        assert engine.graph.__class__ is _FakeFlaggedHybridAdapter
        assert engine.vector.__class__ is _FakeFlaggedHybridAdapter
