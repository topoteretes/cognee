"""Unit tests for the UnifiedStoreEngine and EngineCapability."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from cognee.infrastructure.databases.unified.capabilities import EngineCapability
from cognee.infrastructure.databases.unified.unified_store_engine import UnifiedStoreEngine

# ---------------------------------------------------------------------------
# EngineCapability flag tests
# ---------------------------------------------------------------------------


class TestEngineCapability:
    def test_none_is_falsy(self):
        assert not EngineCapability.NONE

    def test_single_flags(self):
        assert EngineCapability.GRAPH
        assert EngineCapability.VECTOR
        assert EngineCapability.HYBRID_WRITE
        assert EngineCapability.HYBRID_SEARCH

    def test_composition(self):
        combo = EngineCapability.GRAPH | EngineCapability.VECTOR
        assert combo & EngineCapability.GRAPH
        assert combo & EngineCapability.VECTOR
        assert not (combo & EngineCapability.HYBRID_WRITE)

    def test_full_hybrid(self):
        full = (
            EngineCapability.GRAPH
            | EngineCapability.VECTOR
            | EngineCapability.HYBRID_WRITE
            | EngineCapability.HYBRID_SEARCH
        )
        assert full & EngineCapability.GRAPH
        assert full & EngineCapability.VECTOR
        assert full & EngineCapability.HYBRID_WRITE
        assert full & EngineCapability.HYBRID_SEARCH


# ---------------------------------------------------------------------------
# UnifiedStoreEngine tests with separate engines
# ---------------------------------------------------------------------------


class _FakeGraph:
    """Minimal stand-in for GraphDBInterface."""


class _FakeVector:
    """Minimal stand-in for VectorDBInterface."""


class TestUnifiedStoreEngineSeparateBackends:
    def setup_method(self):
        self.graph = _FakeGraph()
        self.vector = _FakeVector()
        self.engine = UnifiedStoreEngine(
            graph_engine=self.graph,
            vector_engine=self.vector,
            capabilities=EngineCapability.GRAPH | EngineCapability.VECTOR,
        )

    def test_capabilities(self):
        assert self.engine.has_capability(EngineCapability.GRAPH)
        assert self.engine.has_capability(EngineCapability.VECTOR)
        assert not self.engine.has_capability(EngineCapability.HYBRID_WRITE)
        assert not self.engine.has_capability(EngineCapability.HYBRID_SEARCH)

    def test_graph_property(self):
        assert self.engine.graph is self.graph

    def test_vector_property(self):
        assert self.engine.vector is self.vector

    def test_is_hybrid_false(self):
        assert not self.engine.is_hybrid

    def test_is_same_backend_false(self):
        assert not self.engine.is_same_backend

    @pytest.mark.asyncio
    async def test_nearest_neighbors_needs_the_hybrid_search_capability(self):
        with pytest.raises(RuntimeError, match="HYBRID_SEARCH"):
            await self.engine.nearest_neighbors(["node"], [1.0], {"Entity": "Entity_name"}, 5)


# ---------------------------------------------------------------------------
# UnifiedStoreEngine tests with a single hybrid engine
# ---------------------------------------------------------------------------


class _FakeHybridAdapter:
    """Simulates a backend that implements both graph and vector interfaces."""


class TestUnifiedStoreEngineHybridBackend:
    def setup_method(self):
        self.adapter = _FakeHybridAdapter()
        self.engine = UnifiedStoreEngine(
            graph_engine=self.adapter,
            vector_engine=self.adapter,
            capabilities=(
                EngineCapability.GRAPH
                | EngineCapability.VECTOR
                | EngineCapability.HYBRID_WRITE
                | EngineCapability.HYBRID_SEARCH
            ),
        )

    def test_capabilities(self):
        assert self.engine.has_capability(EngineCapability.GRAPH)
        assert self.engine.has_capability(EngineCapability.VECTOR)
        assert self.engine.has_capability(EngineCapability.HYBRID_WRITE)
        assert self.engine.has_capability(EngineCapability.HYBRID_SEARCH)

    def test_graph_and_vector_are_same_object(self):
        assert self.engine.graph is self.engine.vector

    def test_is_hybrid_true(self):
        assert self.engine.is_hybrid

    def test_is_same_backend_true(self):
        assert self.engine.is_same_backend


@pytest.mark.asyncio
async def test_nearest_neighbors_scores_each_type_from_its_existing_collection():
    """The vector side names the tables of the collections that exist; the graph side
    joins its edges to them, for the node types that have one."""
    entity_table = ('"Entity_name"', "HALFVEC(8)", [1.0])
    vectors = SimpleNamespace(scoring_tables=AsyncMock(return_value={"Entity_name": entity_table}))
    graph = SimpleNamespace(nearest_neighbors=AsyncMock(return_value=["near"]))
    engine = UnifiedStoreEngine(
        graph,
        vectors,
        EngineCapability.GRAPH | EngineCapability.VECTOR | EngineCapability.HYBRID_SEARCH,
    )

    found = await engine.nearest_neighbors(
        ["hub"], [1.0], {"Entity": "Entity_name", "DltRow": "DltRow_text"}, 5
    )

    assert found == ["near"]
    vectors.scoring_tables.assert_awaited_once_with(["DltRow_text", "Entity_name"], [1.0])
    graph.nearest_neighbors.assert_awaited_once_with(["hub"], {"Entity": entity_table}, 5)


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------


class TestUnifiedStoreEngineErrors:
    def test_graph_raises_without_capability(self):
        engine = UnifiedStoreEngine(capabilities=EngineCapability.NONE)
        with pytest.raises(RuntimeError, match="no GRAPH capability"):
            _ = engine.graph

    def test_vector_raises_without_capability(self):
        engine = UnifiedStoreEngine(capabilities=EngineCapability.NONE)
        with pytest.raises(RuntimeError, match="no VECTOR capability"):
            _ = engine.vector

    def test_graph_raises_when_none_despite_capability(self):
        engine = UnifiedStoreEngine(
            graph_engine=None,
            capabilities=EngineCapability.GRAPH,
        )
        with pytest.raises(RuntimeError, match="no GRAPH capability"):
            _ = engine.graph

    def test_vector_raises_when_none_despite_capability(self):
        engine = UnifiedStoreEngine(
            vector_engine=None,
            capabilities=EngineCapability.VECTOR,
        )
        with pytest.raises(RuntimeError, match="no VECTOR capability"):
            _ = engine.vector

    def test_no_capabilities_is_not_hybrid(self):
        engine = UnifiedStoreEngine(capabilities=EngineCapability.NONE)
        assert not engine.is_hybrid
        assert not engine.is_same_backend
