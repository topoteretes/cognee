from __future__ import annotations

from typing import cast
from uuid import UUID

from cognee.infrastructure.databases.exceptions import UnsupportedProvenanceCapability
from cognee.infrastructure.databases.graph.get_graph_engine import is_corrupt_graph_store_open_error
from cognee.infrastructure.databases.graph.graph_db_interface import GraphDBInterface
from cognee.infrastructure.databases.vector.vector_db_interface import VectorDBInterface

from ..provenance.source_refs import get_data_id_from_source_ref_key
from .capabilities import EngineCapability
from .graph_vector_store_interface import GraphVectorStoreInterface
from .provenance_delete_planner import SourceRefRemovalResult, execute_source_ref_removal


class GraphProvenanceReadCorruptionError(RuntimeError):
    """A graph-only provenance read reported a known corruption signature."""


def _without_kept_refs(refs_by_artifact: dict, keep_data_ids: set[UUID]) -> dict:
    """Drop the refs that point at a kept data item; drop artifacts left with none."""
    trimmed = {}
    for artifact_id, refs in refs_by_artifact.items():
        remaining = [
            ref for ref in refs if get_data_id_from_source_ref_key(ref) not in keep_data_ids
        ]
        if remaining:
            trimmed[artifact_id] = remaining
    return trimmed


class UnifiedStoreEngine(GraphVectorStoreInterface):
    """Facade that wraps graph and vector engines with capability flags.

    For separate backends (e.g. Ladybug + LanceDB), holds two independent engine
    instances.  For hybrid backends (one store for both roles), both properties
    point to the same adapter object.

    The pipeline can check ``has_capability()`` to decide whether to optimise
    writes or searches for hybrid backends.
    """

    def __init__(
        self,
        graph_engine: GraphDBInterface | None = None,
        vector_engine: VectorDBInterface | None = None,
        capabilities: EngineCapability = EngineCapability.NONE,
    ):
        self._graph = graph_engine
        self._vector = vector_engine
        self._capabilities = capabilities

    @property
    def capabilities(self) -> EngineCapability:
        return self._capabilities

    def has_capability(self, cap: EngineCapability) -> bool:
        return bool(self._capabilities & cap)

    @property
    def graph(self) -> GraphDBInterface:
        if not self.has_capability(EngineCapability.GRAPH) or self._graph is None:
            raise RuntimeError(
                "This UnifiedStoreEngine has no GRAPH capability. "
                "Check has_capability(EngineCapability.GRAPH) before accessing .graph"
            )
        return self._graph

    @property
    def vector(self) -> VectorDBInterface:
        if not self.has_capability(EngineCapability.VECTOR) or self._vector is None:
            raise RuntimeError(
                "This UnifiedStoreEngine has no VECTOR capability. "
                "Check has_capability(EngineCapability.VECTOR) before accessing .vector"
            )
        return cast(VectorDBInterface, self._vector)

    @property
    def is_hybrid(self) -> bool:
        return self.has_capability(EngineCapability.HYBRID_WRITE) or self.has_capability(
            EngineCapability.HYBRID_SEARCH
        )

    @property
    def is_same_backend(self) -> bool:
        return self._graph is not None and self._graph is self._vector

    async def nearest_neighbors(
        self,
        node_ids: list[str],
        query_vector: list[float],
        collections_by_type: dict[str, str],
        limit: int,
    ) -> list[str]:
        """The ids of each node's graph neighbours nearest ``query_vector``, up to
        ``limit`` of each node type, read by one store that holds both the edges and
        the vectors.

        ``collections_by_type`` maps a node type name to the vector collection its nodes
        are scored from; a type whose collection does not exist is left out.
        """
        if not self.has_capability(EngineCapability.HYBRID_SEARCH):
            raise RuntimeError(
                "This UnifiedStoreEngine has no HYBRID_SEARCH capability. "
                "Check has_capability(EngineCapability.HYBRID_SEARCH) before calling "
                ".nearest_neighbors()"
            )
        tables = await self.vector.scoring_tables(
            sorted(set(collections_by_type.values())), query_vector
        )
        tables_by_type = {
            type_name: tables[collection]
            for type_name, collection in collections_by_type.items()
            if collection in tables
        }
        return await self.graph.nearest_neighbors(node_ids, tables_by_type, limit)

    def supports_graph_provenance_delete(self) -> bool:
        """Return True when this engine can perform graph-provenance delete/rollback.

        Requires both GRAPH and VECTOR capabilities and present engines. Routing
        additionally checks ``stores_provenance_in_graph`` on the graph; unsupported
        provenance reads raise ``UnsupportedProvenanceCapability`` from the
        adapter (there is no separate provenance-capability flag).
        """
        return (
            self.has_capability(EngineCapability.GRAPH)
            and self.has_capability(EngineCapability.VECTOR)
            and self._graph is not None
            and self._vector is not None
        )

    async def delete_by_source_ref(self, source_ref_key: str) -> SourceRefRemovalResult:
        """Delete artifacts owned only by the given source ref; detach the rest.

        Returns the hard-deleted node/edge identities so callers can invalidate
        derived caches (e.g. session entries that used the deleted elements).
        """
        if not self.supports_graph_provenance_delete():
            raise UnsupportedProvenanceCapability()
        graph = self.graph
        vector = self.vector

        node_ids = await graph.find_nodes_by_source_ref(source_ref_key)
        edges = await graph.find_edges_by_source_ref(source_ref_key)

        node_data = await graph.get_node_delete_data(node_ids)
        edge_data = await graph.get_edge_delete_data(edges)

        refs_by_node = {node_id: [source_ref_key] for node_id in node_data}
        refs_by_edge = {edge: [source_ref_key] for edge in edge_data}

        return await execute_source_ref_removal(
            graph,
            vector,
            node_data=node_data,
            edge_data=edge_data,
            refs_by_node=refs_by_node,
            refs_by_edge=refs_by_edge,
        )

    async def delete_by_source_refs(self, source_ref_keys) -> SourceRefRemovalResult:
        """Remove MANY source refs in one planner pass (chunk-level updates).

        Reads the dataset-independent ref maps once through the per-ref finders
        and hands the planner every retired key together, so an artifact owned
        by several retired chunks is detached or deleted in a single decision
        and the post-delete cleanup (orphaned EdgeTypes, NodeSet tags) runs
        once per call instead of once per chunk.
        """
        if not self.supports_graph_provenance_delete():
            raise UnsupportedProvenanceCapability()
        graph = self.graph
        vector = self.vector

        keys = list(dict.fromkeys(source_ref_keys))
        refs_by_node: dict = {}
        refs_by_edge: dict = {}
        for key in keys:
            for node_id in await graph.find_nodes_by_source_ref(key):
                refs_by_node.setdefault(node_id, []).append(key)
            for edge in await graph.find_edges_by_source_ref(key):
                refs_by_edge.setdefault(edge, []).append(key)

        node_data = await graph.get_node_delete_data(list(refs_by_node.keys()))
        edge_data = await graph.get_edge_delete_data(list(refs_by_edge.keys()))

        return await execute_source_ref_removal(
            graph,
            vector,
            node_data=node_data,
            edge_data=edge_data,
            refs_by_node=refs_by_node,
            refs_by_edge=refs_by_edge,
        )

    async def delete_by_document(self, dataset_id: str, data_id: str) -> SourceRefRemovalResult:
        """Remove EVERY ref a document owns — v1 doc-scope AND v2 chunk-scope.

        Chunk-scoped ownership (source_ref:v2) means a document's artifacts
        may carry only their producing chunk's ref; deleting by the v1 key
        alone would strand them. The graph is asked for the refs whose data id
        is this document — any version — and the planner deletes what is left
        unowned, detaching shared output. Asking for the whole dataset's refs
        and filtering them here made one document's delete cost what the
        dataset holds.
        """
        if not self.supports_graph_provenance_delete():
            raise UnsupportedProvenanceCapability()

        graph = self.graph
        vector = self.vector

        refs_by_node = await graph.find_node_source_refs_by_data(dataset_id, data_id)
        refs_by_edge = await graph.find_edge_source_refs_by_data(dataset_id, data_id)

        node_data = await graph.get_node_delete_data(list(refs_by_node.keys()))
        edge_data = await graph.get_edge_delete_data(list(refs_by_edge.keys()))

        return await execute_source_ref_removal(
            graph,
            vector,
            node_data=node_data,
            edge_data=edge_data,
            refs_by_node=refs_by_node,
            refs_by_edge=refs_by_edge,
        )

    async def delete_by_dataset_id(self, dataset_id: str) -> None:
        """Remove the dataset's source refs; delete artifacts left unowned."""
        if not self.supports_graph_provenance_delete():
            raise UnsupportedProvenanceCapability()
        graph = self.graph
        vector = self.vector

        try:
            refs_by_node = await graph.find_node_source_refs_by_dataset(dataset_id)
            refs_by_edge = await graph.find_edge_source_refs_by_dataset(dataset_id)

            node_data = await graph.get_node_delete_data(list(refs_by_node.keys()))
            edge_data = await graph.get_edge_delete_data(list(refs_by_edge.keys()))
        except Exception as error:
            if not is_corrupt_graph_store_open_error(error):
                raise
            raise GraphProvenanceReadCorruptionError(str(error)) from error

        await execute_source_ref_removal(
            graph,
            vector,
            node_data=node_data,
            edge_data=edge_data,
            refs_by_node=refs_by_node,
            refs_by_edge=refs_by_edge,
        )

    async def rollback_by_pipeline_run_id(
        self, pipeline_run_id: str, *, keep_data_ids: set[UUID] | None = None
    ) -> None:
        """Remove the refs a run attached; delete artifacts left unowned.

        Refs pointing at a data item in ``keep_data_ids`` stay: that document's
        work is complete and stays owned by this run.
        """
        if not self.supports_graph_provenance_delete():
            raise UnsupportedProvenanceCapability()
        graph = self.graph
        vector = self.vector

        refs_by_node = await graph.find_node_source_refs_by_pipeline_run(pipeline_run_id)
        refs_by_edge = await graph.find_edge_source_refs_by_pipeline_run(pipeline_run_id)
        if keep_data_ids:
            refs_by_node = _without_kept_refs(refs_by_node, keep_data_ids)
            refs_by_edge = _without_kept_refs(refs_by_edge, keep_data_ids)

        node_data = await graph.get_node_delete_data(list(refs_by_node.keys()))
        edge_data = await graph.get_edge_delete_data(list(refs_by_edge.keys()))

        await execute_source_ref_removal(
            graph,
            vector,
            node_data=node_data,
            edge_data=edge_data,
            refs_by_node=refs_by_node,
            refs_by_edge=refs_by_edge,
        )
