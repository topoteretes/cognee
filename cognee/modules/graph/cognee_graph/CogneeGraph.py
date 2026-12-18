import heapq
import time
from collections.abc import Callable, Iterable
from typing import Any

from cognee.base_config import get_base_config
from cognee.infrastructure.databases.graph.graph_db_interface import GraphDBInterface
from cognee.infrastructure.engine import is_internal_node
from cognee.modules.graph.cognee_graph.CogneeAbstractGraph import CogneeAbstractGraph
from cognee.modules.graph.cognee_graph.CogneeGraphElements import Edge, Node
from cognee.modules.graph.exceptions import (
    EntityNotFoundError,
    InvalidDimensionsError,
)
from cognee.modules.graph.models.EdgeType import EdgeType
from cognee.modules.graph.utils.edge_distance import edge_distance, relation_text_matches
from cognee.modules.graph.utils.prepare_edges_for_storage import get_edge_retrieval_text
from cognee.modules.user_preferences.weights import personal_factor
from cognee.shared.logging_utils import get_logger

logger = get_logger("CogneeGraph")


class CogneeGraph(CogneeAbstractGraph):
    """
    Concrete implementation of the AbstractGraph class for Cognee.

    This class provides the functionality to manage nodes and edges,
    and project a graph from a database using adapters.
    """

    nodes: dict[str, Node]
    edges: list[Edge]
    directed: bool
    triplet_distance_penalty: float
    feedback_influence: float
    personal_influence: float

    def __init__(self, directed: bool = True, excluded_node_types: tuple[str, ...] = ()):
        self.excluded_node_types = excluded_node_types
        self.nodes = {}
        self.edges = []
        self.directed = directed
        self.triplet_distance_penalty = 6.5
        self.feedback_influence = get_base_config().default_feedback_influence
        self.personal_influence = get_base_config().personalization_influence

    def add_node(self, node: Node) -> None:
        if node.id in self.nodes:
            logger.debug(
                "Skipping duplicate node",
                extra={"node_id": node.id},
            )
            return
        self.nodes[node.id] = node

    def add_edge(self, edge: Edge) -> None:
        self.edges.append(edge)

        edge_text = edge.attributes.get("edge_text") or edge.attributes.get("relationship_type")
        edge.attributes["edge_type_id"] = (
            EdgeType.id_for(edge_text) if edge_text else None
        )  # Update edge with generated edge_type_id

        edge.node1.add_skeleton_edge(edge)
        edge.node2.add_skeleton_edge(edge)

    def get_node(self, node_id: str) -> Node:
        return self.nodes.get(node_id, None)

    def get_edges_from_node(self, node_id: str) -> list[Edge]:
        node = self.get_node(node_id)
        if node:
            return node.skeleton_edges
        else:
            raise EntityNotFoundError(message=f"Node with id {node_id} does not exist.")

    def get_edges(self) -> list[Edge]:
        return self.edges

    def reset_distances(self, collection: Iterable[Node | Edge], query_count: int) -> None:
        """Reset vector distances for a collection of nodes or edges."""
        for item in collection:
            item.reset_vector_distances(query_count, self.triplet_distance_penalty)

    def _normalize_query_distance_lists(
        self, distances: list, query_list_length: int | None = None, name: str = "distances"
    ) -> list:
        """Normalize shape: flat list -> single-query; nested list -> multi-query."""
        if not distances:
            return []
        first_item = distances[0]
        if isinstance(first_item, (list, tuple)):
            per_query_lists = distances
        else:
            per_query_lists = [distances]
        if query_list_length is not None and len(per_query_lists) != query_list_length:
            raise ValueError(
                f"{name} has {len(per_query_lists)} query lists, "
                f"but query_list_length is {query_list_length}"
            )
        return per_query_lists

    async def _get_nodeset_subgraph(self, adapter, node_type, node_name, node_name_filter_operator):
        """Retrieve subgraph based on node type and name."""
        logger.info("Retrieving graph filtered by node type and node name (NodeSet).")
        nodes_data, edges_data = await adapter.get_nodeset_subgraph(
            node_type=node_type,
            node_name=node_name,
            node_name_filter_operator=node_name_filter_operator,
        )
        if not nodes_data:
            raise EntityNotFoundError(
                message="Nodeset does not exist, or empty nodeset projected from the database."
            )
        edges_data = edges_data or []
        return nodes_data, edges_data

    async def _get_full_or_id_filtered_graph(
        self,
        adapter,
        relevant_ids_to_filter,
    ):
        """Retrieve full or ID-filtered graph with fallback."""
        if relevant_ids_to_filter is None:
            logger.info("Retrieving full graph.")
            nodes_data, edges_data = await adapter.get_graph_data()
            # Nodes decide emptiness, edges do not: a graph can legitimately
            # have nodes and no relationships (a fresh dataset, or extraction
            # that produced entities but no links between them). Treating that
            # as "empty" is what forced the Ladybug adapter to fabricate
            # (id, id, "SELF") self-loops just to keep this guard quiet -- and
            # those fakes then flowed into retrieval as real triplets. Same
            # rule get_neighborhood already applies below.
            if not nodes_data:
                raise EntityNotFoundError(message="Empty graph projected from the database.")
            return nodes_data, edges_data or []

        get_graph_data_fn = getattr(adapter, "get_id_filtered_graph_data", adapter.get_graph_data)
        if getattr(adapter.__class__, "get_id_filtered_graph_data", None):
            logger.info("Retrieving ID-filtered graph from database.")
            nodes_data, edges_data = await get_graph_data_fn(target_ids=relevant_ids_to_filter)
        else:
            logger.info("Retrieving full graph from database.")
            nodes_data, edges_data = await get_graph_data_fn()
        if hasattr(adapter, "get_id_filtered_graph_data") and not nodes_data:
            logger.warning(
                "Id filtered graph returned empty, falling back to full graph retrieval."
            )
            logger.info("Retrieving full graph")
            nodes_data, edges_data = await adapter.get_graph_data()

        if not nodes_data:
            raise EntityNotFoundError("Empty graph projected from the database.")
        return nodes_data, edges_data or []

    async def _get_filtered_graph(
        self,
        adapter,
        memory_fragment_filter,
    ):
        """Retrieve graph filtered by attributes."""
        logger.info("Retrieving graph filtered by memory fragment")
        nodes_data, edges_data = await adapter.get_filtered_graph_data(
            attribute_filters=memory_fragment_filter
        )
        if not nodes_data:
            raise EntityNotFoundError(message="Empty filtered graph projected from the database.")
        return nodes_data, edges_data or []

    def _process_nodes_and_edges(
        self,
        nodes_data,
        edges_data,
        node_properties_to_project: list[str],
        edge_properties_to_project: list[str],
        directed: bool,
        node_dimension: int,
        edge_dimension: int,
        triplet_distance_penalty: float,
    ) -> None:
        """Process raw node and edge data into graph elements."""
        self.triplet_distance_penalty = triplet_distance_penalty

        start_time = time.time()
        # Process nodes
        for node_id, properties in nodes_data:
            if is_internal_node(properties) or properties.get("type") in self.excluded_node_types:
                continue
            node_attributes = {key: properties.get(key) for key in node_properties_to_project}
            self.add_node(
                Node(
                    str(node_id),
                    node_attributes,
                    dimension=node_dimension,
                    node_penalty=triplet_distance_penalty,
                )
            )

        # Process edges
        for source_id, target_id, relationship_type, properties in edges_data:
            source_node = self.get_node(str(source_id))
            target_node = self.get_node(str(target_id))
            if source_node and target_node:
                edge_attributes = {key: properties.get(key) for key in edge_properties_to_project}
                edge_attributes["relationship_type"] = relationship_type

                edge = Edge(
                    source_node,
                    target_node,
                    attributes=edge_attributes,
                    directed=directed,
                    dimension=edge_dimension,
                    edge_penalty=triplet_distance_penalty,
                )
                self.add_edge(edge)
            else:
                # Skip edges whose endpoints were not projected (e.g. filtered out
                # by node_properties_to_project or label filters) instead of aborting
                # the whole projection. Raising EntityNotFoundError here breaks
                # retrieval on real-world graphs where partial filtering is the norm.
                # See issue #2897. Same pattern as merged PR #2485.
                logger.debug(
                    "Skipping edge with unprojectable endpoints: %s -> %s",
                    source_id,
                    target_id,
                )
                continue

        # Final statistics
        projection_time = time.time() - start_time
        logger.info(
            f"Graph projection completed: {len(self.nodes)} nodes, {len(self.edges)} edges in {projection_time:.2f}s"
        )

    async def project_graph_from_db(
        self,
        adapter: GraphDBInterface,
        node_properties_to_project: list[str],
        edge_properties_to_project: list[str],
        directed=True,
        node_dimension=1,
        edge_dimension=1,
        memory_fragment_filter=None,
        node_type: type | None = None,
        node_name: list[str] | None = None,
        node_name_filter_operator: str = "OR",
        relevant_ids_to_filter: list[str] | None = None,
        triplet_distance_penalty: float = 6.5,
        feedback_influence: float = get_base_config().default_feedback_influence,
    ) -> None:
        if memory_fragment_filter is None:
            memory_fragment_filter = []
        if node_dimension < 1 or edge_dimension < 1:
            raise InvalidDimensionsError()
        try:
            if node_type is not None and node_name not in [None, [], ""]:
                nodes_data, edges_data = await self._get_nodeset_subgraph(
                    adapter, node_type, node_name, node_name_filter_operator
                )
            elif len(memory_fragment_filter) == 0:
                nodes_data, edges_data = await self._get_full_or_id_filtered_graph(
                    adapter, relevant_ids_to_filter
                )
            else:
                nodes_data, edges_data = await self._get_filtered_graph(
                    adapter, memory_fragment_filter
                )

            self.feedback_influence = feedback_influence

            self._process_nodes_and_edges(
                nodes_data,
                edges_data,
                node_properties_to_project,
                edge_properties_to_project,
                directed,
                node_dimension,
                edge_dimension,
                triplet_distance_penalty,
            )

        except EntityNotFoundError:
            raise
        except Exception:
            logger.exception("Error during graph projection")
            raise

    async def project_neighborhood_from_db(
        self,
        adapter: GraphDBInterface,
        node_properties_to_project: list[str],
        edge_properties_to_project: list[str],
        seed_node_ids: list[str],
        depth: int = 1,
        edge_types: list[str] | None = None,
        directed: bool = True,
        node_dimension: int = 1,
        edge_dimension: int = 1,
        triplet_distance_penalty: float = 6.5,
        feedback_influence: float = get_base_config().default_feedback_influence,
    ) -> None:
        """
        Project a neighborhood subgraph from the database around seed nodes.

        Calls adapter.get_neighborhood() and processes nodes/edges the same way
        as project_graph_from_db.
        """
        if node_dimension < 1 or edge_dimension < 1:
            raise InvalidDimensionsError()
        if depth < 1:
            raise ValueError("depth must be >= 1")
        if not seed_node_ids:
            raise ValueError("seed_node_ids must not be empty")
        try:
            logger.info(f"Retrieving {depth}-hop neighborhood for {len(seed_node_ids)} seed nodes.")
            nodes_data, edges_data = await adapter.get_neighborhood(
                node_ids=seed_node_ids,
                depth=depth,
                edge_types=edge_types,
            )

            if not nodes_data:
                raise EntityNotFoundError(message="Empty neighborhood projected from the database.")
            edges_data = edges_data or []

            self.feedback_influence = feedback_influence

            self._process_nodes_and_edges(
                nodes_data,
                edges_data,
                node_properties_to_project,
                edge_properties_to_project,
                directed,
                node_dimension,
                edge_dimension,
                triplet_distance_penalty,
            )

        except Exception:
            logger.exception("Error during neighborhood projection")
            raise

    async def map_vector_distances_to_graph_nodes(
        self,
        node_distances,
        query_list_length: int | None = None,
    ) -> None:
        """Map vector distances to nodes, supporting single- and multi-query input shapes."""

        query_count = query_list_length or 1

        self.reset_distances(self.nodes.values(), query_count)

        for collection_name, scored_results in node_distances.items():
            if not scored_results:
                continue

            per_query_scored_results = self._normalize_query_distance_lists(
                scored_results, query_list_length, f"Collection '{collection_name}'"
            )

            for query_index, scored_results in enumerate(per_query_scored_results):
                for result in scored_results:
                    node_id = str(getattr(result, "id", None))
                    if not node_id:
                        continue
                    node = self.get_node(node_id)
                    if node is None:
                        continue
                    # A cosine distance computed in floating point can land a hair below 0
                    # for an exact match (about -1e-7); it is a distance of 0.
                    score = max(0.0, float(getattr(result, "score", self.triplet_distance_penalty)))
                    node.update_distance_for_query(
                        query_index=query_index,
                        score=score,
                        query_count=query_count,
                        default_penalty=self.triplet_distance_penalty,
                    )

    def map_node_distances_to_graph_edges(self, queries: list[str]) -> None:
        """Score every edge for each query, after the node distances are mapped.

        Edges have no vectors of their own; ``edge_distance`` scores one from its endpoints
        (a chunk's ``contains`` edge takes the chunk's distance, any other edge the mean
        of its endpoints') and from the share of the query's words its own text carries,
        weighed over every edge of this graph. Only real vector distances count, not the
        missing-distance penalty; an edge with no endpoint to score it from keeps the
        penalty. ``queries`` holds one query, or the batch in its order.
        """
        query_count = len(queries)
        self.reset_distances(self.edges, query_count)
        texts = [
            get_edge_retrieval_text(
                edge.attributes.get("edge_text"), edge.attributes.get("relationship_type")
            )
            for edge in self.edges
        ]
        for query_index, query in enumerate(queries):
            matches = relation_text_matches(query, texts)
            for edge, text_match in zip(self.edges, matches):
                relationship = edge.attributes.get("relationship_type") or edge.attributes.get(
                    "relationship_name"
                )
                distance = edge_distance(
                    relationship,
                    edge.node1.attributes.get("type"),
                    self._matched_distance(edge.node1, query_index),
                    self._matched_distance(edge.node2, query_index),
                    text_match,
                )
                if distance is not None:
                    edge.update_distance_for_query(
                        query_index=query_index,
                        score=distance,
                        query_count=query_count,
                        default_penalty=self.triplet_distance_penalty,
                    )

    def _matched_distance(self, node: Node, query_index: int) -> float | None:
        """The node's vector distance for one query, or None when it only has the penalty.

        The same test the feedback and personal-weight blends apply: a value at or above
        the penalty, or outside a cosine distance's range, is not a match.
        """
        distances = node.attributes.get("vector_distance")
        if not isinstance(distances, list) or query_index >= len(distances):
            return None
        distance = float(distances[query_index])
        if distance >= self.triplet_distance_penalty or distance < 0.0 or distance > 2.0:
            return None
        return distance

    def apply_personal_weights(self, weights: dict[str, float]) -> None:
        """Set ``personal_weight`` on nodes matched by id; unknown ids are ignored.

        Called after projection and distance mapping. The weight lands in its
        own attribute rather than ``feedback_weight`` so the personal and
        global signals stay separable when debugging a ranking change.
        """
        if not weights:
            return
        for node_id, weight in weights.items():
            node = self.nodes.get(str(node_id))
            if node is not None:
                node.add_attribute("personal_weight", weight)

    def _calculate_query_top_triplet_importances(
        self,
        k: int,
        query_index: int = 0,
        feedback_influence: float | None = None,
    ) -> list[Edge]:
        """Calculate top k triplet importances for a specific query index."""
        active_feedback_influence = (
            self.feedback_influence if feedback_influence is None else feedback_influence
        )
        active_personal_influence = self.personal_influence

        def _effective_distance(distance: float, feedback_weight: Any) -> float:
            if active_feedback_influence <= 0.0:
                return distance

            # Only blend real cosine distances in [0, 2].
            # Fallback penalties and out-of-range values must remain unchanged so
            # missing components stay ranked below valid matches.
            if distance >= self.triplet_distance_penalty or distance < 0.0 or distance > 2.0:
                return distance

            try:
                normalized_feedback_weight = float(feedback_weight)
            except (TypeError, ValueError):
                normalized_feedback_weight = 0.5

            normalized_feedback_weight = max(0.0, min(1.0, normalized_feedback_weight))
            # Blend in a normalized space (cosine distance in [0, 2] -> [0, 1]),
            # then project back to distance scale so score magnitudes stay consistent.
            normalized_distance = distance / 2.0
            blended_normalized = (1.0 - active_feedback_influence) * normalized_distance + (
                active_feedback_influence * (1.0 - normalized_feedback_weight)
            )
            return blended_normalized * 2.0

        def _personal_distance(raw: float, blended: float, element) -> float:
            if active_personal_influence <= 0.0:
                return blended
            # Same eligibility test _effective_distance applies, on the same
            # input it saw. RAW decides whether, BLENDED decides what: the
            # blend always returns a value in [0, 2], so testing the returned
            # value instead would scale fallback penalties like real matches —
            # and at feedback influence 0 the blend short-circuits without
            # ever consulting its range guard.
            if raw >= self.triplet_distance_penalty or raw < 0.0 or raw > 2.0:
                return blended
            weight = element.attributes.get("personal_weight")
            if weight is None:
                return blended
            return blended * personal_factor(weight, active_personal_influence, distance_space=True)

        def score(edge: Edge) -> float:
            elements = (
                (edge.node1, f"node {edge.node1.id}"),
                (edge.node2, f"node {edge.node2.id}"),
                (edge, f"edge {edge.node1.id}->{edge.node2.id}"),
            )

            importances = []
            for element, label in elements:
                distances = element.attributes.get("vector_distance")
                importance_weight = element.attributes.get("importance_weight")
                try:
                    importance_weight = float(importance_weight)
                except (TypeError, ValueError):
                    importance_weight = 0.5
                if not isinstance(distances, list) or query_index >= len(distances):
                    raise ValueError(
                        f"{label}: vector_distance must be a list with length > {query_index} "
                        f"before scoring (got {type(distances).__name__} with length "
                        f"{len(distances) if isinstance(distances, list) else 'n/a'})"
                    )
                value = distances[query_index]
                try:
                    distance = float(value)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"{label}: vector_distance[{query_index}] must be float-like, "
                        f"got {type(value).__name__}"
                    )
                distance = (2 - importance_weight) * distance
                feedback_weight = element.attributes.get("feedback_weight", 0.5)
                blended = _effective_distance(distance, feedback_weight)
                importances.append(_personal_distance(distance, blended, element))

            return sum(importances)

        return heapq.nsmallest(k, self.edges, key=score)

    async def calculate_top_triplet_importances(
        self,
        k: int,
        query_list_length: int | None = None,
        feedback_influence: float | None = None,
    ) -> list[Edge] | list[list[Edge]]:
        """Calculate top k triplet importances, supporting both single and multi-query modes."""
        query_count = query_list_length or 1
        results = [
            self._calculate_query_top_triplet_importances(
                k=k, query_index=i, feedback_influence=feedback_influence
            )
            for i in range(query_count)
        ]

        if query_list_length is None:
            return results[0]
        return results
