"""Unit tests verifying data migration guards detect out-of-tree hybrid adapters."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from cognee.context_global_variables import graph_db_config, vector_db_config
from cognee.infrastructure.databases.graph import use_graph_adapter
from cognee.infrastructure.databases.graph.supported_databases import (
    supported_databases as graph_supported_databases,
)
from cognee.infrastructure.databases.unified.get_unified_engine import (
    EXTERNAL_HYBRID_PROVIDERS,
    register_hybrid_provider,
)
from cognee.infrastructure.databases.vector import use_vector_adapter
from cognee.infrastructure.databases.vector.supported_databases import (
    supported_databases as vector_supported_databases,
)
from cognee.modules.migrations.migration import MigrationContext
from cognee.modules.migrations.versions import (
    namespace_edge_type_point_ids as edge_migration,
)
from cognee.modules.migrations.versions import (
    namespace_entity_type_node_ids as entity_migration,
)


class _SpyGraphEngine:
    """Fake graph engine recording all read/write operations."""

    def __init__(self, nodes: list | None = None, edges: list | None = None):
        """Initialize fake graph nodes, edges, and call counters."""
        self.nodes = list(nodes or [])
        self.edges = list(edges or [])
        self.get_graph_data_calls = 0
        self.added_nodes: list = []
        self.added_edges: list = []
        self.deleted_nodes: list = []

    async def get_graph_data(self):
        """Return stored nodes and edges while recording access."""
        self.get_graph_data_calls += 1
        return list(self.nodes), list(self.edges)

    async def get_graph_metadata(self):
        """Simulate a pre-provenance graph without graph-level source refs."""
        return {}

    async def add_nodes(self, nodes):
        """Record newly added nodes."""
        self.added_nodes.extend(nodes)

    async def add_edges(self, edges):
        """Record newly added edges."""
        self.added_edges.extend(edges)

    async def delete_nodes(self, node_ids):
        """Record deleted node ids."""
        self.deleted_nodes.extend(node_ids)

    async def attach_node_source_refs(self, node_ids, refs, pipeline_run_id=None):
        """No-op GraphDBInterface provenance hook for non-provenance spy graphs."""

    async def attach_edge_source_refs(self, edges, refs, pipeline_run_id=None):
        """No-op GraphDBInterface provenance hook for non-provenance spy graphs."""


class _SpyVectorEngine:
    """Fake vector engine recording retrieve, index, and delete calls."""

    def __init__(self, rows_by_collection: dict[str, list] | None = None):
        """Initialize canned vector rows per collection and call logs."""
        self.rows_by_collection = dict(rows_by_collection or {})
        self.embedding_engine = SimpleNamespace(get_batch_size=lambda: 64)
        self.retrieve_calls: list[tuple[str, list[str]]] = []
        self.indexed_calls: list[tuple[str, str, list]] = []
        self.delete_calls: list[tuple[str, list[str]]] = []

    async def retrieve(self, collection: str, ids: list[str]):
        """Return stored rows matching the requested ids."""
        self.retrieve_calls.append((collection, list(ids)))
        wanted = set(ids)
        return [row for row in self.rows_by_collection.get(collection, []) if str(row.id) in wanted]

    async def index_data_points(self, index_name: str, index_property_name: str, data_points: list):
        """Record re-indexed data points."""
        self.indexed_calls.append((index_name, index_property_name, list(data_points)))

    async def delete_data_points(self, collection: str, point_ids: list[str]):
        """Record deleted vector point ids."""
        self.delete_calls.append((collection, list(point_ids)))


class _FlaggedHybridGraphEngine(_SpyGraphEngine):
    """Spy graph engine declaring ``is_hybrid = True`` on its class."""

    is_hybrid = True


class _FlaggedHybridVectorEngine(_SpyVectorEngine):
    """Spy vector engine declaring ``is_hybrid = True`` on its class."""

    is_hybrid = True


class _UnifiedSpyHybridEngine(_SpyGraphEngine, _SpyVectorEngine):
    """Single engine instance implementing both graph and vector spy methods."""

    def __init__(self, nodes: list | None = None, edges: list | None = None):
        """Initialize both graph and vector spy state on one shared instance."""
        _SpyGraphEngine.__init__(self, nodes=nodes, edges=edges)
        _SpyVectorEngine.__init__(self)


@contextmanager
def _hybrid_provider_context(
    provider_name: str,
    *,
    graph_cls: type = _SpyGraphEngine,
    vector_cls: type = _SpyVectorEngine,
    declare_via_hook: bool = False,
):
    """Set ContextVar provider configs and temporary adapter registrations with clean teardown."""
    had_graph = provider_name in graph_supported_databases
    prev_graph = graph_supported_databases.get(provider_name)
    had_vector = provider_name in vector_supported_databases
    prev_vector = vector_supported_databases.get(provider_name)
    normalized = provider_name.strip().lower()
    was_registered = normalized in EXTERNAL_HYBRID_PROVIDERS

    use_graph_adapter(provider_name, graph_cls)
    use_vector_adapter(provider_name, vector_cls)
    if declare_via_hook:
        register_hybrid_provider(provider_name)

    token_g = graph_db_config.set({"graph_database_provider": provider_name})
    token_v = vector_db_config.set({"vector_db_provider": provider_name})
    try:
        yield
    finally:
        graph_db_config.reset(token_g)
        vector_db_config.reset(token_v)
        if not was_registered:
            EXTERNAL_HYBRID_PROVIDERS.discard(normalized)
        if had_graph:
            graph_supported_databases[provider_name] = prev_graph
        else:
            graph_supported_databases.pop(provider_name, None)
        if had_vector:
            vector_supported_databases[provider_name] = prev_vector
        else:
            vector_supported_databases.pop(provider_name, None)


def _sample_entity_old_graph():
    """Return graph data containing an old bare-scheme Entity node."""
    old_id = entity_migration._frozen_bare_id("alice")
    return [(old_id, {"id": old_id, "name": "alice", "type": "Entity"})], []


def _sample_entity_new_graph():
    """Return graph data containing a model-namespaced Entity node."""
    new_id = entity_migration._frozen_model_id("Entity", "alice")
    return [(new_id, {"id": new_id, "name": "alice", "type": "Entity"})], []


def _sample_edge_graph():
    """Return graph data containing an indexed relationship edge."""
    return [], [("n1", "n2", "knows", {"edge_text": "knows"})]


def test_zero_arg_is_hybrid_backend_backwards_compatibility(monkeypatch):
    """Direct 0-arg calls to _is_hybrid_backend() keep working in both migration modules."""
    monkeypatch.delenv("USE_UNIFIED_PROVIDER", raising=False)
    assert entity_migration._is_hybrid_backend() is False
    assert edge_migration._is_hybrid_backend() is False

    with _hybrid_provider_context("falkor", declare_via_hook=True):
        assert entity_migration._is_hybrid_backend() is True
        assert edge_migration._is_hybrid_backend() is True

    with _hybrid_provider_context(
        "falkor_cls",
        graph_cls=_FlaggedHybridGraphEngine,
        vector_cls=_FlaggedHybridVectorEngine,
        declare_via_hook=False,
    ):
        assert entity_migration._is_hybrid_backend() is True
        assert edge_migration._is_hybrid_backend() is True


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["hook", "adapter_flag", "shared_instance", "engine_flag"])
async def test_entity_id_migration_and_downgrade_skip_out_of_tree_hybrid(monkeypatch, caplog, mode):
    """namespace_entity_type_node_ids refuses migrate() and downgrade() on out-of-tree hybrid stores."""
    monkeypatch.delenv("USE_UNIFIED_PROVIDER", raising=False)

    for action_fn, make_graph in (
        (entity_migration.migrate, _sample_entity_old_graph),
        (entity_migration.downgrade, _sample_entity_new_graph),
    ):
        nodes, edges = make_graph()
        caplog.clear()

        if mode == "hook":
            graph = _SpyGraphEngine(nodes=nodes, edges=edges)
            vector = _SpyVectorEngine()
            ctx = MigrationContext(graph_engine=graph, vector_engine=vector)
            with (
                _hybrid_provider_context("falkor", declare_via_hook=True),
                caplog.at_level("WARNING", logger=entity_migration.__name__),
            ):
                await action_fn(ctx)
        elif mode == "adapter_flag":
            graph = _SpyGraphEngine(nodes=nodes, edges=edges)
            vector = _SpyVectorEngine()
            ctx = MigrationContext(graph_engine=graph, vector_engine=vector)
            with (
                _hybrid_provider_context(
                    "falkor",
                    graph_cls=_FlaggedHybridGraphEngine,
                    vector_cls=_FlaggedHybridVectorEngine,
                    declare_via_hook=False,
                ),
                caplog.at_level("WARNING", logger=entity_migration.__name__),
            ):
                await action_fn(ctx)
        elif mode == "shared_instance":
            shared = _UnifiedSpyHybridEngine(nodes=nodes, edges=edges)
            graph = shared
            vector = shared
            ctx = MigrationContext(graph_engine=shared, vector_engine=shared)
            with caplog.at_level("WARNING", logger=entity_migration.__name__):
                await action_fn(ctx)
        else:
            graph = _FlaggedHybridGraphEngine(nodes=nodes, edges=edges)
            vector = _SpyVectorEngine()
            ctx = MigrationContext(graph_engine=graph, vector_engine=vector)
            with caplog.at_level("WARNING", logger=entity_migration.__name__):
                await action_fn(ctx)

        assert graph.get_graph_data_calls == 0
        assert graph.added_nodes == []
        assert graph.deleted_nodes == []
        assert vector.retrieve_calls == []
        assert vector.delete_calls == []
        assert any("hybrid" in record.message.lower() for record in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["hook", "adapter_flag", "shared_instance", "engine_flag"])
async def test_edge_type_point_id_migration_and_downgrade_skip_out_of_tree_hybrid(
    monkeypatch, caplog, mode
):
    """namespace_edge_type_point_ids refuses migrate() and downgrade() on out-of-tree hybrid stores."""
    monkeypatch.delenv("USE_UNIFIED_PROVIDER", raising=False)

    for action_fn in (edge_migration.migrate, edge_migration.downgrade):
        nodes, edges = _sample_edge_graph()
        caplog.clear()

        if mode == "hook":
            graph = _SpyGraphEngine(nodes=nodes, edges=edges)
            vector = _SpyVectorEngine()
            ctx = MigrationContext(graph_engine=graph, vector_engine=vector)
            with (
                _hybrid_provider_context("falkor", declare_via_hook=True),
                caplog.at_level("WARNING", logger=edge_migration.__name__),
            ):
                await action_fn(ctx)
        elif mode == "adapter_flag":
            graph = _SpyGraphEngine(nodes=nodes, edges=edges)
            vector = _SpyVectorEngine()
            ctx = MigrationContext(graph_engine=graph, vector_engine=vector)
            with (
                _hybrid_provider_context(
                    "falkor",
                    graph_cls=_FlaggedHybridGraphEngine,
                    vector_cls=_FlaggedHybridVectorEngine,
                    declare_via_hook=False,
                ),
                caplog.at_level("WARNING", logger=edge_migration.__name__),
            ):
                await action_fn(ctx)
        elif mode == "shared_instance":
            shared = _UnifiedSpyHybridEngine(nodes=nodes, edges=edges)
            graph = shared
            vector = shared
            ctx = MigrationContext(graph_engine=shared, vector_engine=shared)
            with caplog.at_level("WARNING", logger=edge_migration.__name__):
                await action_fn(ctx)
        else:
            graph = _SpyGraphEngine(nodes=nodes, edges=edges)
            vector = _FlaggedHybridVectorEngine()
            ctx = MigrationContext(graph_engine=graph, vector_engine=vector)
            with caplog.at_level("WARNING", logger=edge_migration.__name__):
                await action_fn(ctx)

        assert graph.get_graph_data_calls == 0
        assert vector.retrieve_calls == []
        assert vector.delete_calls == []
        assert any("hybrid" in record.message.lower() for record in caplog.records)


@pytest.mark.asyncio
async def test_non_hybrid_backends_still_execute_both_migrations(monkeypatch):
    """Standard separate backends (including same-named non-hybrid adapters) proceed normally."""
    monkeypatch.delenv("USE_UNIFIED_PROVIDER", raising=False)

    ledger_calls: list[dict] = []

    async def _fake_migrate_ledger(id_map: dict, dataset_id):
        ledger_calls.append(dict(id_map))

    monkeypatch.setattr(entity_migration, "_migrate_ledger", _fake_migrate_ledger)

    old_entity_id = entity_migration._frozen_bare_id("alice")
    new_entity_id = entity_migration._frozen_model_id("Entity", "alice")
    old_edge_id = str(edge_migration._frozen_bare_id("knows"))
    new_edge_id = str(edge_migration._frozen_model_id("knows"))

    # Run under both default (ladybug + lancedb) and same-named non-hybrid custom provider.
    for use_same_non_hybrid_name in (False, True):
        nodes = [(old_entity_id, {"id": old_entity_id, "name": "alice", "type": "Entity"})]
        edges = [("n1", "n2", "knows", {"edge_text": "knows"})]
        graph = _SpyGraphEngine(nodes=nodes, edges=edges)
        vector = _SpyVectorEngine(
            rows_by_collection={
                "Entity_name": [
                    SimpleNamespace(
                        id=old_entity_id,
                        payload={"id": old_entity_id, "text": "alice", "belongs_to_set": []},
                    )
                ],
                "EdgeType_relationship_name": [
                    SimpleNamespace(
                        id=old_edge_id,
                        payload={"id": old_edge_id, "text": "knows", "belongs_to_set": []},
                    )
                ],
            }
        )
        ctx = MigrationContext(graph_engine=graph, vector_engine=vector)

        if use_same_non_hybrid_name:
            with _hybrid_provider_context("custom_separate", declare_via_hook=False):
                await entity_migration.migrate(ctx)
                await edge_migration.migrate(ctx)
        else:
            await entity_migration.migrate(ctx)
            await edge_migration.migrate(ctx)

        assert ("Entity_name", [old_entity_id]) in vector.retrieve_calls
        assert ("Entity_name", [old_entity_id]) in vector.delete_calls
        assert graph.deleted_nodes == [old_entity_id]
        assert [str(n.id) for n in graph.added_nodes] == [new_entity_id]
        assert ("EdgeType_relationship_name", [old_edge_id]) in vector.retrieve_calls
        assert ("EdgeType_relationship_name", [old_edge_id]) in vector.delete_calls
        assert [str(p.id) for p in vector.indexed_calls[-1][2]] == [new_edge_id]
