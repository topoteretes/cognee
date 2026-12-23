from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterable
from typing import Any
from uuid import UUID

from cognee.infrastructure.databases.exceptions import UnsupportedProvenanceCapability
from cognee.infrastructure.databases.graph.bounded_neighborhood import (
    DEFAULT_NEIGHBORHOOD_CHUNK_SIZE,
    chunk_members,
    order_members,
    unique_node_ids,
    validate_bounded_neighborhood_args,
)
from cognee.infrastructure.databases.provenance import (
    EdgeDeleteData,
    EdgeIdentity,
    NodeDeleteData,
    data_source_ref_key_selector,
)
from cognee.infrastructure.engine import DataPoint
from cognee.shared.logging_utils import get_logger

logger = get_logger()

# Type aliases for better readability
NodeData = dict[str, Any]
EdgeData = tuple[
    str, str, str, dict[str, Any]
]  # (source_id, target_id, relationship_name, properties)
Node = tuple[str, NodeData]  # (node_id, properties)


_warned_degree_fallbacks: set[type] = set()
_warned_neighborhood_fallbacks: set[type] = set()
_warned_graph_counts_fallbacks: set[type] = set()
_warned_data_source_ref_fallbacks: set[type] = set()
_warned_edge_text_fallbacks: set[type] = set()


def timestamp_overlaps(node: dict, start: int | None, end: int | None) -> bool:
    """Whether a Timestamp node's period ``[time_at, time_until)`` meets ``[start, end)``.

    ``time_until`` defaults to one second after ``time_at`` for nodes written
    before the field existed.
    """
    try:
        time_at = int(node["time_at"])
    except (KeyError, TypeError, ValueError):
        return False
    time_until = node.get("time_until")
    time_until = int(time_until) if time_until not in (None, "") else time_at + 1000
    return (end is None or time_at < end) and (start is None or time_until > start)


def empty_temporal_anchors() -> dict:
    return {
        "timestamp_ids": set(),
        "chunk_ids": set(),
        "entity_ids": set(),
        "chunk_timestamps": {},
    }


def temporal_anchors_from_rows(
    direct_rows: Iterable[tuple[str, str]],
    via_rows: Iterable[tuple[str, str, str]],
    chunk_ids: Iterable[str],
) -> dict[str, set[str]]:
    """Assemble ``get_temporal_anchors``' result from the two row shapes the
    adapters produce: ``(candidate_id, timestamp_id)`` for an edge straight into a
    matching timestamp, and ``(chunk_id, entity_id, timestamp_id)`` for a candidate
    chunk that ``contains`` an entity with such an edge. A directly anchored
    candidate is a chunk when the caller passed it as one (``chunk_ids``), not by
    its node type: DLT rows are chunks of their own graph type (``DltRow``).

    ``chunk_timestamps`` maps each anchored chunk to the matching timestamp ids
    it reached, directly or through an entity. The retriever ranks anchored
    chunks by how tightly the best of those timestamps fits the window: a chunk
    dated "1965-03-18" is about that day, a chunk that says "1965" merely
    overlaps it."""
    chunk_set = {str(node_id) for node_id in chunk_ids}
    anchors = empty_temporal_anchors()
    for candidate_id, timestamp_id in direct_rows:
        anchors["timestamp_ids"].add(str(timestamp_id))
        if str(candidate_id) in chunk_set:
            anchors["chunk_ids"].add(str(candidate_id))
            anchors["chunk_timestamps"].setdefault(str(candidate_id), set()).add(str(timestamp_id))
        else:
            anchors["entity_ids"].add(str(candidate_id))
    for chunk_id, entity_id, timestamp_id in via_rows:
        anchors["timestamp_ids"].add(str(timestamp_id))
        anchors["chunk_ids"].add(str(chunk_id))
        anchors["chunk_timestamps"].setdefault(str(chunk_id), set()).add(str(timestamp_id))
        anchors["entity_ids"].add(str(entity_id))
    return anchors


class GraphDBInterface(ABC):
    """
    Interface every graph backend implements (Ladybug/Kuzu, Neo4j, Turso, Postgres demo).

    Cognify's ``add_data_points``, the retrievers, ``improve()`` stages, ``forget()`` and
    the graph view all talk to the engine through these methods, so a backend's graph code
    lives in its adapter and one that satisfies the contract below plugs into the
    remember → recall flow (with access control on, it also needs the dataset-database
    handler described at the end). Get an instance with ``get_graph_engine()``;
    never construct adapters directly. A community backend is registered with
    ``use_graph_adapter(provider_name, AdapterClass)`` and selected by
    ``GRAPH_DATABASE_PROVIDER``; ``get_graph_engine`` then constructs it with the
    ``graph_database_url`` / ``_username`` / ``_password`` / ``_port`` / ``_key`` and
    ``database_name`` keyword arguments.

    What an adapter provides, in layers:

    * **Required** (``@abstractmethod``): node and edge upserts, node and whole-graph
      deletes, reads by id, edge checks, whole-graph, neighbourhood, node-set and
      filtered reads, metrics, and raw ``query()``.
    * **Inherited defaults** that work on any adapter but read more than they need
      (``get_top_degree_node_ids``, ``iter_bounded_neighborhood``,
      ``get_entity_type_names``, ``get_graph_counts``, ``get_timestamps_in_range``,
      ``get_temporal_anchors``): override them with native queries to keep graph views,
      graph summaries and ``TEMPORAL`` search bounded on large graphs.
    * **Optional capabilities** whose defaults raise; callers check for them and take
      another path, so leaving them out narrows features but never breaks ingestion:

      - Graph provenance (``set_graph_metadata`` / ``get_graph_metadata`` plus the
        ``attach_*`` / ``remove_*`` / ``find_*`` source-ref methods,
        ``get_*_delete_data`` and ``delete_edge_triples``): ``add_data_points`` marks an
        empty graph through ``set_graph_metadata``, and a marked graph keeps document
        ownership in the graph itself, which ``forget()`` and failed-run rollback use to
        remove one document's nodes and edges. Where these raise
        ``UnsupportedProvenanceCapability`` the graph is never marked and ownership is
        tracked in the relational ledger instead.
      - Feedback weights and truth state (``get_/set_node_feedback_weights``,
        ``get_/set_edge_feedback_weights``, ``get_/set_node_truth_state``): the
        ``improve()`` loop probes once per run whether the adapter overrides the
        setters and truth-state methods (or declares ``supports_feedback_weights`` /
        ``supports_truth_state``) and skips the stages that need them with
        ``backend_unsupported`` when it does not.
      - ``update_chunk_index`` (chunk-level ``update()``), ``update_node`` (user
        preference patching) and ``remove_belongs_to_set_tags`` (node-set cleanup on
        delete; the default is a no-op).

    Contract shared by all adapters:

    * **Ids are strings.** Node ids are ``str(DataPoint.id)``; an edge is identified by
      ``(source_id, target_id, relationship_name)``.
    * **Writes are idempotent upserts.** ``add_node``/``add_nodes`` merge on node id and
      overwrite the stored properties on match; ``add_edge``/``add_edges`` merge on the
      edge identity and overwrite properties. Re-running a pipeline over the same data
      therefore never duplicates nodes or edges -- this is what ``DataPoint``'s
      ``identity_fields`` relies on. Edges whose endpoints do not exist are skipped.
    * **Deletes are tolerant.** Deleting an id that is not present is a no-op; deleting a
      node removes its edges (detach delete).
    * **Writes return ``None``.** Reads return plain tuples/dicts (``Node = (id,
      properties)``, ``EdgeData = (source_id, target_id, relationship_name,
      properties)``), never adapter-native objects.
    * Optional provenance: ``source_ref_key``/``pipeline_run_id`` on the bulk writers stamp
      graph source-refs in the same statement so ``forget()`` can delete or roll back by
      document; see ``cognee.infrastructure.databases.provenance``.

    Capability flags (class attributes, read by callers on the engine instance they
    already hold, so no optional backend package is imported to check them):

    * ``supports_cypher_queries`` (default True): ``CYPHER`` and ``NATURAL_LANGUAGE``
      search raise ``SearchTypeNotSupported`` when False.
    * ``supports_per_row_source_refs`` (default False): when True and the graph is
      provenance-marked, ``add_data_points`` passes ``add_nodes`` / ``add_edges`` one
      mapping of row → owner key and writes a batch in a single call; otherwise it makes
      one call per owner key.
    * ``supports_incremental_chunk_updates`` (default False): chunk-level ``update()``
      requires this to be True, along with a provenance-marked graph and a vector store
      that supports payload updates; when any is missing it rebuilds the whole document.
      Declare it only with a working ``update_chunk_index``.

    A new backend also needs a ``DatasetDatabaseHandlerInterface`` registration (see
    ``dataset_database_handler/``) to give each dataset its own database; without one,
    cognee raises while ``ENABLE_BACKEND_ACCESS_CONTROL`` is on (its default).
    """

    # Whether this backend executes raw Cypher through ``query()``. Declared on
    # the adapter class so callers (CYPHER / NATURAL_LANGUAGE retrievers) can
    # check the capability on the engine instance they already hold, without
    # importing optional backend packages that slim images do not ship.
    supports_cypher_queries: bool = True

    # Whether ``add_nodes`` / ``add_edges`` accept a per-row source-ref mapping
    # (node id / edge identity -> ref key) instead of one scalar key per call.
    # Backends that support it stamp chunk-scoped ownership in a single batch
    # statement; others get one grouped call per owner key from the caller.
    supports_per_row_source_refs: bool = False

    # Whether chunk-level incremental updates can run against this backend.
    # The adapter must provide compatible connection shapes, graph provenance,
    # and a narrow ``update_chunk_index`` implementation. Declared on the
    # adapter so a runtime-registered backend can participate by satisfying the
    # full contract.
    supports_incremental_chunk_updates: bool = False

    @abstractmethod
    async def is_empty(self) -> bool:
        """Return True when the graph contains no nodes."""
        logger.warning("is_empty() is not implemented")
        return True

    @abstractmethod
    async def query(self, query: str, params: dict) -> list[Any]:
        """
        Execute a raw database query and return the results.

        Parameters:
        -----------

            - query (str): The query string to execute against the database.
            - params (dict): A dictionary of parameters to be used in the query.
        """
        raise NotImplementedError

    @abstractmethod
    async def add_node(
        self, node: DataPoint | str, properties: dict[str, Any] | None = None
    ) -> None:
        """
        Add a single node with specified properties to the graph.

        Idempotent upsert keyed on the node id: an existing node's properties are
        overwritten, a missing one is created. Returns ``None``.

        Parameters:
        -----------

            - node (Union[DataPoint, str]): Either a DataPoint object or a string identifier for the node being added.
            - properties (Optional[Dict[str, Any]]): A dictionary of properties associated with the node.
              Required when node is a string, ignored when node is a DataPoint.
        """
        raise NotImplementedError

    @abstractmethod
    async def add_nodes(
        self,
        nodes: list[Node] | list[DataPoint],
        source_ref_key: str | None = None,
        pipeline_run_id: str | None = None,
        *,
        replace: bool = False,
    ) -> None:
        """
        Add multiple nodes to the graph in a single operation.

        Idempotent upsert keyed on each node id (see ``add_node``); duplicates within
        ``nodes`` collapse to one row. Returns ``None``.

        Parameters:
        -----------

            - nodes (Union[List[Node], List[DataPoint]]): A list of Node objects or DataPoint objects to be added to the graph.
            - source_ref_key (Optional[str]): Graph provenance source ref to stamp
              atomically as part of this write. Backends that support graph provenance
              fold it into the same statement, so no node is written without its owner;
              others may ignore it. Adapters declaring ``supports_per_row_source_refs``
              also receive a mapping of node id -> ref key here. (default None)
            - pipeline_run_id (Optional[str]): Run id recorded with the provenance stamp so
              the write is rollbackable by run. Ignored when source_ref_key is None. (default None)
            - replace (bool): When True, every node that already exists is stored with the
              incoming properties, even where the adapter would otherwise keep the stored
              node. An adapter that always replaces may ignore it, but must accept it:
              entity consolidation and the consolidate_entity_descriptions pipeline pass
              it, and fail with TypeError on an adapter that does not. (default False)
        """
        raise NotImplementedError

    @abstractmethod
    async def delete_node(self, node_id: str) -> None:
        """
        Delete a specified node from the graph by its ID.

        Removes the node and every edge attached to it. A missing id is a no-op, not an
        error. Returns ``None``.

        Parameters:
        -----------

            - node_id (str): Unique identifier for the node to delete.
        """
        raise NotImplementedError

    @abstractmethod
    async def delete_nodes(self, node_ids: list[str]) -> None:
        """
        Delete multiple nodes from the graph by their identifiers.

        Same semantics as ``delete_node`` for each id, in one statement. Returns ``None``.

        Parameters:
        -----------

            - node_ids (List[str]): A list of unique identifiers for the nodes to delete.
        """
        raise NotImplementedError

    async def remove_belongs_to_set_tags(
        self,
        tags: list[str],
        node_ids: list[str] | None = None,
    ) -> None:
        """
        Remove the given tag names from every node's `belongs_to_set` property
        array. Keeps the property consistent with the additive
        `belongs_to_set` edges after a NodeSet or its containing dataset is
        deleted.

        When `node_ids` is provided, the detag only applies to nodes whose
        id appears in the list — used to reconcile shared nodes that lose
        membership in one dataset without disturbing unrelated nodes that
        legitimately still carry the tag.

        Default no-op; Ladybug, postgres_demo, Neo4j, and Turso override this
        today. Other list-property-storing adapters are free to implement it
        later.
        """
        return

    async def update_chunk_index(self, chunk_indexes: "dict[str, int]") -> None:
        """
        Update ONLY the ``chunk_index`` property of the given chunk nodes.

        A narrow positional move: a retained chunk shifts after text is
        inserted or removed before it. Implementations must change nothing
        but ``chunk_index`` (and bookkeeping timestamps) — full node rewrites
        rebuilt from models erase any property the model forgets to carry.

        Parameters:
        -----------

            - chunk_indexes (dict[str, int]): node id -> new chunk_index.

        Default implementation raises UnsupportedGraphOperation. Adapters that
        do not override it must not declare incremental chunk-update support.
        """
        from cognee.infrastructure.databases.exceptions import UnsupportedGraphOperation

        raise UnsupportedGraphOperation("update_chunk_index is not implemented by this adapter")

    async def attach_node_source_refs(
        self,
        node_ids: list[str],
        source_ref_keys: list[str],
        pipeline_run_id: str | None = None,
    ) -> None:
        """
        Attach source refs to existing graph nodes.

        Implementations append the supplied source_ref_keys, derive and append
        source_dataset_ids from those refs, and when pipeline_run_id is
        provided, append source_run_ids and source_run_refs as rollback indexes.

        Parameters:
        -----------

            - node_ids (list[str]): Unique identifiers of the nodes to update.
            - source_ref_keys (list[str]): Source refs to append to each node.
            - pipeline_run_id (str | None): Pipeline run that attached the refs.

        Default implementation raises UnsupportedProvenanceCapability.
        """
        raise UnsupportedProvenanceCapability()

    async def attach_edge_source_refs(
        self,
        edges: list[EdgeIdentity],
        source_ref_keys: list[str],
        pipeline_run_id: str | None = None,
    ) -> None:
        """
        Attach source refs to existing graph edges.

        Implementations append the supplied source_ref_keys, derive and append
        source_dataset_ids from those refs, and when pipeline_run_id is
        provided, append source_run_ids and source_run_refs as rollback indexes.

        Parameters:
        -----------

            - edges (list[EdgeIdentity]): Edge identities to update.
            - source_ref_keys (list[str]): Source refs to append to each edge.
            - pipeline_run_id (str | None): Pipeline run that attached the refs.

        Default implementation raises UnsupportedProvenanceCapability.
        """
        raise UnsupportedProvenanceCapability()

    async def remove_node_source_refs(
        self,
        node_ids: list[str],
        source_ref_keys: list[str],
    ) -> None:
        """
        Remove source refs from graph nodes.

        Implementations also keep source_dataset_ids, source_run_ids, and
        source_run_refs consistent with the remaining source_ref_keys.

        Parameters:
        -----------

            - node_ids (list[str]): Unique identifiers of the nodes to update.
            - source_ref_keys (list[str]): Source refs to remove from each node.

        Default implementation raises UnsupportedProvenanceCapability.
        """
        raise UnsupportedProvenanceCapability()

    async def remove_edge_source_refs(
        self,
        edges: list[EdgeIdentity],
        source_ref_keys: list[str],
    ) -> None:
        """
        Remove source refs from graph edges.

        Implementations also keep source_dataset_ids, source_run_ids, and
        source_run_refs consistent with the remaining source_ref_keys.

        Parameters:
        -----------

            - edges (list[EdgeIdentity]): Edge identities to update.
            - source_ref_keys (list[str]): Source refs to remove from each edge.

        Default implementation raises UnsupportedProvenanceCapability.
        """
        raise UnsupportedProvenanceCapability()

    async def delete_edge_triples(
        self,
        edges: list[EdgeIdentity],
    ) -> None:
        """
        Delete graph edges by source id, target id, and relationship name.

        Parameters:
        -----------

            - edges (list[EdgeIdentity]): Edge identities to delete.

        Default implementation raises UnsupportedProvenanceCapability.
        """
        raise UnsupportedProvenanceCapability()

    async def get_node_delete_data(
        self,
        node_ids: list[str],
    ) -> dict[str, NodeDeleteData]:
        """
        Return node properties needed by graph-provenance delete and vector cleanup.

        Returned data includes node identity, indexed fields, node properties,
        and all four provenance fields.

        Parameters:
        -----------

            - node_ids (list[str]): Unique identifiers of the nodes to inspect.

        Returns:
        --------

            - dict[str, NodeDeleteData]: Delete data keyed by node id.
        """
        raise UnsupportedProvenanceCapability()

    async def get_edge_delete_data(
        self,
        edges: list[EdgeIdentity],
    ) -> dict[EdgeIdentity, EdgeDeleteData]:
        """
        Return edge properties needed by graph-provenance delete and rollback.

        Returned data includes edge identity, edge text, edge properties, and
        all four provenance fields.

        Parameters:
        -----------

            - edges (list[EdgeIdentity]): Edge identities to inspect.

        Returns:
        --------

            - dict[EdgeIdentity, EdgeDeleteData]: Delete data keyed by edge identity.
        """
        raise UnsupportedProvenanceCapability()

    async def find_nodes_by_source_ref(
        self,
        source_ref_key: str,
    ) -> list[str]:
        """
        Find graph node ids that currently contain a source ref.

        Parameters:
        -----------

            - source_ref_key (str): Source ref key to match.
        """
        raise UnsupportedProvenanceCapability()

    async def find_edges_by_source_ref(
        self,
        source_ref_key: str,
    ) -> list[EdgeIdentity]:
        """
        Find graph edges that currently contain a source ref.

        Parameters:
        -----------

            - source_ref_key (str): Source ref key to match.
        """
        raise UnsupportedProvenanceCapability()

    async def find_node_source_refs_by_dataset(
        self,
        dataset_id: str,
    ) -> dict[str, list[str]]:
        """
        Find node source refs owned by a dataset.

        Parameters:
        -----------

            - dataset_id (str): Dataset id to match.

        Returns:
        --------

            - dict[str, list[str]]: Matching source refs keyed by node id.
        """
        raise UnsupportedProvenanceCapability()

    async def find_edge_source_refs_by_dataset(
        self,
        dataset_id: str,
    ) -> dict[EdgeIdentity, list[str]]:
        """
        Find edge source refs owned by a dataset.

        Parameters:
        -----------

            - dataset_id (str): Dataset id to match.

        Returns:
        --------

            - dict[EdgeIdentity, list[str]]: Matching source refs keyed by edge identity.
        """
        raise UnsupportedProvenanceCapability()

    async def find_node_source_refs_by_data(
        self,
        dataset_id: str,
        data_id: str,
    ) -> dict[str, list[str]]:
        """
        Find the node source refs one data item of a dataset owns: its v1
        document key and every v2 chunk key of that data item.

        This default reads every ref of the dataset and keeps the data item's,
        so its cost follows the dataset. An adapter that can select the rows in
        its store overrides it, and deleting or replacing one document then
        costs what that document holds.

        Parameters:
        -----------

            - dataset_id (str): Dataset id to match.
            - data_id (str): Data item id to match.

        Returns:
        --------

            - dict[str, list[str]]: The data item's source refs keyed by node id.
        """
        self._warn_data_source_ref_fallback()
        select = data_source_ref_key_selector(UUID(str(dataset_id)), UUID(str(data_id)))
        refs_by_node = await self.find_node_source_refs_by_dataset(dataset_id)
        return {
            node_id: data_refs
            for node_id, refs in refs_by_node.items()
            if (data_refs := select(refs))
        }

    async def find_edge_source_refs_by_data(
        self,
        dataset_id: str,
        data_id: str,
    ) -> dict[EdgeIdentity, list[str]]:
        """
        Find the edge source refs one data item of a dataset owns: its v1
        document key and every v2 chunk key of that data item.

        Same default and same reason to override as
        ``find_node_source_refs_by_data``.

        Parameters:
        -----------

            - dataset_id (str): Dataset id to match.
            - data_id (str): Data item id to match.

        Returns:
        --------

            - dict[EdgeIdentity, list[str]]: The data item's source refs keyed by
              edge identity.
        """
        self._warn_data_source_ref_fallback()
        select = data_source_ref_key_selector(UUID(str(dataset_id)), UUID(str(data_id)))
        refs_by_edge = await self.find_edge_source_refs_by_dataset(dataset_id)
        return {
            edge: data_refs for edge, refs in refs_by_edge.items() if (data_refs := select(refs))
        }

    def _warn_data_source_ref_fallback(self) -> None:
        adapter_type = type(self)
        if adapter_type not in _warned_data_source_ref_fallbacks:
            _warned_data_source_ref_fallbacks.add(adapter_type)
            logger.warning(
                "%s has no native find_node_source_refs_by_data / "
                "find_edge_source_refs_by_data; deleting one document reads every source "
                "ref of its dataset. This is O(dataset) in memory.",
                adapter_type.__name__,
            )

    async def find_edge_texts_in_use(self, edge_texts: list[str]) -> set[str]:
        """
        Find which of the given retrieval texts a stored edge still has.

        An edge's retrieval text is ``get_edge_retrieval_text`` of its
        ``edge_text`` property and its relationship name. Graph-provenance
        delete asks this after removing edges, to drop the EdgeType of a text no
        edge uses any more.

        This default reads every edge of the graph. An adapter that can ask its
        store overrides it.

        Parameters:
        -----------

            - edge_texts (list[str]): Retrieval texts to look for.

        Returns:
        --------

            - set[str]: The given texts that at least one stored edge has.
        """
        from cognee.modules.graph.utils.prepare_edges_for_storage import get_edge_retrieval_text

        wanted = set(edge_texts)
        if not wanted:
            return set()

        adapter_type = type(self)
        if adapter_type not in _warned_edge_text_fallbacks:
            _warned_edge_text_fallbacks.add(adapter_type)
            logger.warning(
                "%s has no native find_edge_texts_in_use; a delete that removes edges "
                "reads the whole graph. This is O(graph) in memory.",
                adapter_type.__name__,
            )
        _, edges = await self.get_graph_data()
        in_use: set[str] = set()
        for edge in edges:
            properties = edge[3] if len(edge) > 3 and isinstance(edge[3], dict) else {}
            edge_text = get_edge_retrieval_text(properties.get("edge_text"), edge[2])
            if edge_text in wanted:
                in_use.add(edge_text)
        return in_use

    async def find_node_source_refs_by_pipeline_run(
        self,
        pipeline_run_id: str,
    ) -> dict[str, list[str]]:
        """
        Find node source refs attached by a pipeline run.

        Parameters:
        -----------

            - pipeline_run_id (str): Pipeline run id to match.

        Returns:
        --------

            - dict[str, list[str]]: Matching source refs keyed by node id.
        """
        raise UnsupportedProvenanceCapability()

    async def find_edge_source_refs_by_pipeline_run(
        self,
        pipeline_run_id: str,
    ) -> dict[EdgeIdentity, list[str]]:
        """
        Find edge source refs attached by a pipeline run.

        Parameters:
        -----------

            - pipeline_run_id (str): Pipeline run id to match.

        Returns:
        --------

            - dict[EdgeIdentity, list[str]]: Matching source refs keyed by edge identity.
        """
        raise UnsupportedProvenanceCapability()

    async def set_graph_metadata(
        self,
        metadata: dict[str, str],
    ) -> None:
        """
        Store graph-level metadata used to identify provenance schema support.

        Parameters:
        -----------

            - metadata (dict[str, str]): Metadata keys and values to persist.
        """
        raise UnsupportedProvenanceCapability()

    async def get_graph_metadata(self) -> dict[str, str]:
        """Return graph-level metadata used to identify provenance schema support."""
        raise UnsupportedProvenanceCapability()

    @abstractmethod
    async def get_node(self, node_id: str) -> NodeData | None:
        """
        Retrieve a single node from the graph using its ID.

        Parameters:
        -----------

            - node_id (str): Unique identifier of the node to retrieve.
        """
        raise NotImplementedError

    @abstractmethod
    async def get_nodes(self, node_ids: list[str]) -> list[NodeData]:
        """
        Retrieve multiple nodes from the graph using their IDs.

        Parameters:
        -----------

            - node_ids (List[str]): A list of unique identifiers for the nodes to retrieve.
        """
        raise NotImplementedError

    @abstractmethod
    async def add_edge(
        self,
        source_id: str,
        target_id: str,
        relationship_name: str,
        properties: dict[str, Any] | None = None,
    ) -> None:
        """
        Create a new edge between two nodes in the graph.

        Idempotent upsert keyed on ``(source_id, target_id, relationship_name)``: an
        existing edge has its properties overwritten. If either endpoint node does not
        exist the edge is silently not created. Returns ``None``.

        Parameters:
        -----------

            - source_id (str): The unique identifier of the source node.
            - target_id (str): The unique identifier of the target node.
            - relationship_name (str): The name of the relationship to be established by the
              edge.
            - properties (Optional[Dict[str, Any]]): Optional dictionary of properties
              associated with the edge. (default None)
        """
        raise NotImplementedError

    @abstractmethod
    async def add_edges(
        self,
        edges: list[EdgeData] | list[tuple[str, str, str, dict[str, Any] | None]],
        source_ref_key: str | None = None,
        pipeline_run_id: str | None = None,
    ) -> None:
        """
        Add multiple edges to the graph in a single operation.

        Same upsert semantics as ``add_edge`` for each tuple; edges whose endpoints are
        missing are skipped. Returns ``None``.

        Parameters:
        -----------

            - edges (Union[List[EdgeData], List[Tuple[str, str, str, Optional[Dict[str, Any]]]]]): A list of EdgeData objects or tuples representing edges to be added.
            - source_ref_key (Optional[str]): Graph provenance source ref to stamp
              atomically as part of this write. Backends that support graph provenance
              fold it into the same statement, so no edge is written without its owner;
              others may ignore it. Adapters declaring ``supports_per_row_source_refs``
              also receive a mapping of edge identity -> ref key here. (default None)
            - pipeline_run_id (Optional[str]): Run id recorded with the provenance stamp so
              the write is rollbackable by run. Ignored when source_ref_key is None. (default None)
        """
        raise NotImplementedError

    @abstractmethod
    async def delete_graph(self) -> None:
        """
        Remove the entire graph, including all nodes and edges.
        """
        raise NotImplementedError

    @abstractmethod
    async def get_graph_data(self) -> tuple[list[Node], list[EdgeData]]:
        """
        Retrieve all nodes and edges within the graph.
        """
        raise NotImplementedError

    async def get_node_ids_by_property(
        self, node_types: list[str], property_name: str, values: list[Any]
    ) -> list[str]:
        """Ids of the nodes of one of ``node_types`` whose ``property_name`` is one of ``values``.

        Values compare as text: a stored value matches when its text equals
        ``str(value)`` of a wanted one, and a missing or null property never
        matches. Only string and integer values are supported: booleans and
        floats have no text form every backend agrees on (``str(True)`` is
        "True", a database prints "true").

        Filter in the database; the code graph load calls this to find one
        repository's nodes, so it must not read the whole graph.

        Required for the code graph, but not abstract: an adapter without it
        still serves everything else, and only a code graph load fails.
        """
        raise NotImplementedError(f"{type(self).__name__} has no get_node_ids_by_property")

    async def get_outgoing_edge_keys(self, source_ids: list[str]) -> list[tuple[str, str, str]]:
        """``(source_id, target_id, relationship_name)`` of every edge leaving ``source_ids``.

        Ids that are not in the graph have no edges. Look the sources up by
        index; the code graph load calls this once per batch of edges, so it
        must not read the whole graph.

        Required for the code graph, but not abstract: an adapter without it
        still serves everything else, and only a code graph load fails.
        """
        raise NotImplementedError(f"{type(self).__name__} has no get_outgoing_edge_keys")

    async def count_relations(self, node_ids: list[str], at_most: int) -> dict[str, int]:
        """How many edges touch each of ``node_ids``, counted up to ``at_most``.

        Keyed by node id; a node with more edges than ``at_most`` reports ``at_most``, and
        a node that is not in the graph reports 0. Overriding adapters stop counting at
        ``at_most`` through their edge index, so a node with many edges costs no more to
        probe than one with ``at_most``. This default reads each node's edges.
        """
        if at_most < 0:
            raise ValueError("at_most must be >= 0")
        return {
            node_id: min(len(await self.get_edges(node_id)), at_most)
            for node_id in dict.fromkeys(str(node_id) for node_id in node_ids)
        }

    async def get_edges_between(
        self, node_ids: list[str], other_ids: list[str]
    ) -> tuple[list[Node], list[EdgeData]]:
        """The edges with one end in ``node_ids`` and the other in ``other_ids``, either
        way round, and the nodes at their ends, in the form ``get_neighborhood`` returns.

        Overriding adapters look the edges up from both sets through their edge index,
        so the read does not grow with the other edges of a node in ``node_ids``. This
        default filters the one-hop neighbourhood of ``node_ids``.
        """
        if not node_ids or not other_ids:
            return [], []
        nodes, edges = await self.get_neighborhood(list(node_ids), depth=1)
        first = {str(node_id) for node_id in node_ids}
        second = {str(node_id) for node_id in other_ids}
        kept = [
            edge
            for edge in edges
            if (str(edge[0]) in first and str(edge[1]) in second)
            or (str(edge[1]) in first and str(edge[0]) in second)
        ]
        ends = {str(end) for edge in kept for end in edge[:2]}
        return [node for node in nodes if str(node[0]) in ends], kept

    async def get_top_degree_node_ids(self, top_k: int) -> list[str]:
        """Ids of up to ``top_k`` well-connected nodes, to seed a graph view.

        **Approximate by contract.** An adapter may sample rather than count
        exactly, and the order of near-equal nodes may differ between calls, so
        callers must not treat the result as a ranking — only as "some nodes
        worth starting from". Ranking exactly is what made this unusable: see
        below.

        ``top_k`` must be positive. Isolated nodes are valid seeds; a graph
        without edges should still produce a nonempty view if it has nodes.

        Deliberately NOT abstract: every adapter inherits this working
        implementation, so a community adapter keeps loading. But the default
        is the expensive one — it reads the whole graph and counts degree in
        Python, which on a 5.59M-node / 35.6M-edge graph means tens of
        gigabytes of Python objects to produce ten ids, and got the worker
        OOM-killed at ~20.8 GB RSS instead of answering.

        This is the seed source for the default (no query, no explicit seed)
        graph visualization, so it is a hot path, not a corner — which is why
        the exactness is what gives, not the feature. Note that an exact SQL
        aggregate is not the answer either: measured on that graph it took 57 s
        and spilled ~8.5 GB to temp, because it must group 71M endpoint rows
        into 5.59M distinct ids. Overriding adapters should bound the work,
        not just move it into the database.
        """
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        adapter_type = type(self)
        if adapter_type not in _warned_degree_fallbacks:
            _warned_degree_fallbacks.add(adapter_type)
            logger.warning(
                "%s has no native get_top_degree_node_ids; falling back to a full "
                "graph read to rank %d seeds. This is O(graph) in memory.",
                adapter_type.__name__,
                top_k,
            )
        nodes, edges = await self.get_graph_data()
        if not nodes:
            return []

        degree: dict[str, int] = {str(node_id): 0 for node_id, _ in nodes}
        for edge in edges:
            for endpoint in (str(edge[0]), str(edge[1])):
                if endpoint in degree:
                    degree[endpoint] += 1

        ranked = sorted(degree.items(), key=lambda item: item[1], reverse=True)
        return [node_id for node_id, _ in ranked[:top_k]]

    async def iter_bounded_neighborhood(
        self,
        node_ids: list[str],
        depth: int,
        max_nodes: int,
        chunk_size: int = DEFAULT_NEIGHBORHOOD_CHUNK_SIZE,
        property_keys: list[str] | None = None,
    ) -> AsyncIterator[tuple[list[Node], list[EdgeData]]]:
        """The neighbourhood of ``node_ids``, capped at ``max_nodes``, in chunks.

        This is what a graph view reads. ``get_neighborhood`` returns everything
        within ``depth`` hops, and the default view seeds from the
        highest-degree nodes: two hops from a hub reach almost the whole graph.
        On a 13959-node / 33488-edge dataset that meant reading every node with
        its full properties to draw 1000, and at 20k nodes a single response is
        over 100 MB.

        **Membership.** At most ``max_nodes`` nodes: the seeds in the given
        order, then nodes by hop distance. Which nodes of the last admitted hop
        are kept is the adapter's choice. Native adapters share the budget
        round robin over the frontier, so one hub cannot take all of it. A seed
        that is not in the graph takes no slot.

        **Chunks.** Nodes arrive in membership order, at most ``chunk_size`` per
        chunk. Every edge between two members is yielded exactly once, in the
        chunk holding its later endpoint, so no chunk refers to a node the
        caller has not received yet.

        **Consistency.** Membership is decided once, before the first chunk.
        Content is read per chunk: a node deleted in between is skipped along
        with its edges, and a node created in between is not included.

        **Properties.** ``property_keys=None`` returns every property. A list
        returns only those keys, plus ``name`` and ``type``.

        ``depth``, ``max_nodes`` and ``chunk_size`` must be positive and are
        checked before anything is read.

        Deliberately NOT abstract, for the same reason as
        ``get_top_degree_node_ids``: a community adapter keeps working. The
        default honours the whole contract except the bound on the read. It
        calls ``get_neighborhood``, so the store still returns the full
        ``depth``-hop neighbourhood, and the cap is applied in Python.
        Overriding adapters should stop the traversal once they hold
        ``max_nodes`` ids and read node content one chunk at a time.
        """
        validate_bounded_neighborhood_args(depth, max_nodes, chunk_size)
        seed_ids = unique_node_ids(node_ids)
        if not seed_ids:
            return

        adapter_type = type(self)
        if adapter_type not in _warned_neighborhood_fallbacks:
            _warned_neighborhood_fallbacks.add(adapter_type)
            logger.warning(
                "%s has no native iter_bounded_neighborhood; reading the whole %d-hop "
                "neighbourhood to keep %d nodes. This is O(neighbourhood) in memory.",
                adapter_type.__name__,
                depth,
                max_nodes,
            )
        nodes, edges = await self.get_neighborhood(node_ids=seed_ids, depth=depth)
        members = order_members(nodes, edges, seed_ids, max_nodes)
        for chunk in chunk_members(members, edges, chunk_size, property_keys):
            yield chunk

    async def get_entity_type_names(self, entity_ids: list[str]) -> dict[str, str]:
        """The EntityType name each of ``entity_ids`` points to through ``is_a``.

        Keyed by entity id; an entity with no ``is_a`` edge is left out. A graph
        view uses this to label entities whose EntityType node is outside a
        bounded read, so it reads one hop, never from a type node outward.

        Deliberately NOT abstract, like ``get_top_degree_node_ids``. The default
        goes through ``get_neighborhood``, which hydrates the entities with all
        their properties and returns every edge among the returned nodes;
        overriding adapters should read just the ``is_a`` edges and the target
        names.
        """
        if not entity_ids:
            return {}
        nodes, edges = await self.get_neighborhood(
            node_ids=entity_ids, depth=1, edge_types=["is_a"]
        )
        type_names = {
            str(node_id): properties.get("name")
            for node_id, properties in nodes
            if properties.get("type") == "EntityType"
        }
        members = {str(entity_id) for entity_id in entity_ids}
        # get_neighborhood returns every edge among the returned nodes, not only
        # the traversed ones, so relation and direction are checked here.
        return {
            str(edge[0]): type_names[str(edge[1])]
            for edge in edges
            if edge[2] == "is_a" and str(edge[0]) in members and type_names.get(str(edge[1]))
        }

    @abstractmethod
    async def get_graph_metrics(self, include_optional: bool = False) -> dict[str, Any]:
        """
        Fetch metrics and statistics of the graph, possibly including optional details.

        Parameters:
        -----------

            - include_optional (bool): Flag indicating whether to include optional metrics or
              not. (default False)
        """
        raise NotImplementedError

    async def get_graph_counts(self) -> tuple[int, int]:
        """
        Return ``(num_nodes, num_edges)`` and nothing else.

        For callers that only need the two counts (the graph-summary endpoints), so they
        do not pay for the component and density work ``get_graph_metrics`` also does.
        In-tree adapters override this with two count queries. This default derives the
        counts from ``get_graph_metrics`` so adapters that predate the method keep working.
        """
        adapter_type = type(self)
        if adapter_type not in _warned_graph_counts_fallbacks:
            _warned_graph_counts_fallbacks.add(adapter_type)
            logger.warning(
                "%s has no native get_graph_counts; falling back to get_graph_metrics, "
                "which also computes connected components.",
                adapter_type.__name__,
            )
        metrics = await self.get_graph_metrics(include_optional=False) or {}
        return metrics.get("num_nodes") or 0, metrics.get("num_edges") or 0

    @abstractmethod
    async def has_edge(self, source_id: str, target_id: str, relationship_name: str) -> bool:
        """
        Verify if an edge exists between two specified nodes.

        Parameters:
        -----------

            - source_id (str): Unique identifier of the source node.
            - target_id (str): Unique identifier of the target node.
            - relationship_name (str): Name of the relationship to verify.
        """
        raise NotImplementedError

    @abstractmethod
    async def has_edges(self, edges: list[EdgeData]) -> list[EdgeData]:
        """
        Determine the existence of multiple edges in the graph.

        Parameters:
        -----------

            - edges (List[EdgeData]): A list of EdgeData objects to check for existence in the
              graph.
        """
        raise NotImplementedError

    @abstractmethod
    async def get_edges(self, node_id: str) -> list[EdgeData]:
        """
        Retrieve all edges that are connected to the specified node.

        Parameters:
        -----------

            - node_id (str): Unique identifier of the node whose edges are to be retrieved.
        """
        raise NotImplementedError

    @abstractmethod
    async def get_neighbors(self, node_id: str) -> list[NodeData]:
        """
        Get all neighboring nodes connected to the specified node.

        Parameters:
        -----------

            - node_id (str): Unique identifier of the node for which to retrieve neighbors.
        """
        raise NotImplementedError

    @abstractmethod
    async def get_nodeset_subgraph(
        self, node_type: type[Any], node_name: list[str], node_name_filter_operator: str = "OR"
    ) -> tuple[list[tuple[int, dict]], list[tuple[int, int, str, dict]]]:
        """
        Fetch a subgraph consisting of a specific set of nodes and their relationships.

        Parameters:
        -----------

            - node_type (Type[Any]): The type of nodes to include in the subgraph.
            - node_name (List[str]): A list of names of the nodes to include in the subgraph.
        """
        raise NotImplementedError

    @abstractmethod
    async def get_connections(
        self, node_id: str | UUID
    ) -> list[tuple[NodeData, dict[str, Any], NodeData]]:
        """
        Get all nodes connected to a specified node and their relationship details.

        Parameters:
        -----------

            - node_id (Union[str, UUID]): Unique identifier of the node for which to retrieve connections.
        """
        raise NotImplementedError

    async def get_timestamps_in_range(self, start: int | None, end: int | None) -> list[NodeData]:
        """
        Return the ``Timestamp`` nodes whose period overlaps the half-open window
        ``[start, end)``, both in milliseconds since the epoch (UTC); ``None``
        leaves that side open. A timestamp's period is ``[time_at, time_until)``
        (see ``cognee.modules.engine.models.Timestamp``), so the test is
        ``time_at < end`` and ``time_until > start``. Each result carries at
        least ``id``, ``timestamp_str``, ``time_at`` and ``time_until``.

        This default scans ``get_graph_data``; adapters with a native query
        override it (Ladybug, Neo4j, Postgres demo).

        Parameters:
        -----------

            - start (Optional[int]): Inclusive window start in ms, or None.
            - end (Optional[int]): Exclusive window end in ms, or None.
        """
        nodes, _edges = await self.get_graph_data()
        matches: list[NodeData] = []
        for node_id, properties in nodes:
            if (properties or {}).get("type") != "Timestamp":
                continue
            node = {**properties, "id": str(node_id)}
            if timestamp_overlaps(node, start, end):
                matches.append(node)
        return matches

    async def get_temporal_anchors(
        self,
        chunk_ids: Iterable[str],
        entity_ids: Iterable[str],
        start: int | None,
        end: int | None,
    ) -> dict[str, set[str]]:
        """
        Which of the given candidates are attached to a ``Timestamp`` inside the
        half-open window ``[start, end)`` (ms since the epoch, UTC; ``None`` leaves
        a side open).

        A chunk is anchored when it ``contains`` a matching timestamp, or
        ``contains`` an entity that has any edge into one — an entity anchored to
        a time carries it into every chunk that mentions it. An entity is anchored
        when any of its edges points at a matching timestamp; the relationship
        name is not inspected. Returns ``{"timestamp_ids", "chunk_ids",
        "entity_ids", "chunk_timestamps"}``: the matched timestamps, the anchored
        candidate chunks, the anchored entities (candidates and the ones reached
        through chunks), and per anchored chunk the matched timestamp ids it
        reached.

        Reading from the candidate side keeps the cost proportional to the
        candidate count whatever the window matches — the retriever's reason for
        asking this instead of listing every timestamp in the window. This
        default walks ``get_neighborhood`` and filters in Python; adapters with a
        native query override it (Ladybug, Neo4j, Postgres demo).
        """
        chunk_set = {str(node_id) for node_id in chunk_ids}
        entity_set = {str(node_id) for node_id in entity_ids}
        if not chunk_set and not entity_set:
            return empty_temporal_anchors()

        nodes, edges = await self.get_neighborhood(sorted(chunk_set | entity_set), depth=1)
        properties_by_id = {str(node_id): dict(props or {}) for node_id, props in nodes}

        def _in_window(node_id: str) -> bool:
            props = properties_by_id.get(node_id)
            return (
                props is not None
                and props.get("type") == "Timestamp"
                and timestamp_overlaps({**props, "id": node_id}, start, end)
            )

        direct_rows: list[tuple[str, str]] = []
        contained: dict[str, set[str]] = {}  # candidate chunk -> entities it contains
        for source, target, relationship, _props in edges:
            source_id, target_id = str(source), str(target)
            if (
                source_id in chunk_set
                and relationship == "contains"
                and properties_by_id.get(target_id, {}).get("type") == "Entity"
            ):
                contained.setdefault(source_id, set()).add(target_id)
            if _in_window(target_id) and (source_id in chunk_set or source_id in entity_set):
                direct_rows.append((source_id, target_id))

        via_rows: list[tuple[str, str, str]] = []
        reached = set().union(*contained.values()) if contained else set()
        if reached:
            via_nodes, via_edges = await self.get_neighborhood(sorted(reached), depth=1)
            via_properties = {str(node_id): dict(props or {}) for node_id, props in via_nodes}
            for source, target, _relationship, _props in via_edges:
                source_id, target_id = str(source), str(target)
                props = via_properties.get(target_id)
                if source_id not in reached or props is None or props.get("type") != "Timestamp":
                    continue
                if timestamp_overlaps({**props, "id": target_id}, start, end):
                    for chunk_id, entities in contained.items():
                        if source_id in entities:
                            via_rows.append((chunk_id, source_id, target_id))
        return temporal_anchors_from_rows(direct_rows, via_rows, chunk_set)

    @abstractmethod
    async def get_neighborhood(
        self,
        node_ids: list[str],
        depth: int = 1,
        edge_types: list[str] | None = None,
    ) -> tuple[list[Node], list[EdgeData]]:
        """
        Get the k-hop neighborhood subgraph around a set of seed nodes.

        Returns all nodes and edges within `depth` hops of any seed node,
        in the same format as get_graph_data().
        Optional edge_type filtering to constrain traversal paths.

        Parameters:
        -----------

            - node_ids (List[str]): Seed node identifiers to start traversal from.
            - depth (int): Number of hops to traverse from each seed node. (default 1)
            - edge_types (Optional[List[str]]): If provided, only traverse edges of these
              relationship types. (default None)
        """
        raise NotImplementedError

    @abstractmethod
    async def get_filtered_graph_data(
        self, attribute_filters: list[dict[str, list[str | int]]], *, include_edges: bool = True
    ) -> tuple[list[Node], list[EdgeData]]:
        """
        Retrieve nodes and edges filtered by the provided attribute criteria.

        Parameters:
        -----------

            - attribute_filters: A list of dictionaries where keys are attribute names and values
              are lists of attribute values to filter by.
            - include_edges: False reads only nodes; no edge query is performed.
        """
        raise NotImplementedError

    async def get_node_feedback_weights(self, node_ids: list[str]) -> dict[str, float]:
        """
        Retrieve node feedback weights for multiple node ids.
        Returns only found node ids.
        """
        raise NotImplementedError("get_node_feedback_weights is not implemented for this adapter")

    async def set_node_feedback_weights(
        self, node_feedback_weights: dict[str, float]
    ) -> dict[str, bool]:
        """
        Persist node feedback weights for multiple node ids.
        Returns per-id update success.
        """
        raise NotImplementedError("set_node_feedback_weights is not implemented for this adapter")

    async def get_node_truth_state(self, node_ids: list[str]) -> dict[str, dict[str, Any]]:
        """
        Retrieve node truth alignment state for multiple node ids.
        Returns only found node ids.
        """
        raise NotImplementedError("get_node_truth_state is not implemented for this adapter")

    async def set_node_truth_state(
        self, node_truth_state: dict[str, dict[str, Any]]
    ) -> dict[str, bool]:
        """
        Persist node truth alignment state for multiple node ids.
        Returns per-id update success.
        """
        raise NotImplementedError("set_node_truth_state is not implemented for this adapter")

    async def update_node(self, node_id: str, values: dict[str, Any]) -> bool:
        """
        Merge *values* into an existing node's properties, leaving every field not
        named in *values* untouched. Used to patch user preferences without
        rewriting the whole node.

        Optional extension — implemented by LadybugAdapter (the default backend).
        Other adapters may not support partial node updates yet and raise here.

        Parameters:
        -----------

            - node_id (str): Id of the node to patch.
            - values (Dict[str, Any]): Property name -> new value to merge in.

        Returns:
        --------

            - bool: True if the node existed and was updated, False if not found.
        """
        raise NotImplementedError("update_node is not implemented for this adapter")

    async def get_edge_feedback_weights(self, edge_object_ids: list[str]) -> dict[str, float]:
        """
        Retrieve edge feedback weights for multiple edge_object_ids.
        Returns only found edge ids.
        """
        raise NotImplementedError("get_edge_feedback_weights is not implemented for this adapter")

    async def set_edge_feedback_weights(
        self, edge_feedback_weights: dict[str, float]
    ) -> dict[str, bool]:
        """
        Persist edge feedback weights for multiple edge_object_ids.
        Returns per-id update success.
        """
        raise NotImplementedError("set_edge_feedback_weights is not implemented for this adapter")

    async def get_triplets_batch(self, offset: int, limit: int) -> list[dict[str, Any]]:
        """Retrieve a batch of triplets (source, edge, target).

        Optional extension — implemented by PostgresDemoAdapter, Neo4jAdapter
        and LadybugAdapter.

        Parameters
        ----------

            - offset: Number of triplets to skip.
            - limit: Maximum number of triplets to return.
        """
        raise NotImplementedError("get_triplets_batch is not implemented for this adapter")
