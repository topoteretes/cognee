"""Neo4j Adapter for Graph Database"""

import asyncio
import json
from collections.abc import Coroutine
from contextlib import asynccontextmanager, nullcontext
from datetime import datetime, timezone
from textwrap import dedent
from typing import Any
from uuid import UUID

from neo4j import AsyncGraphDatabase, AsyncSession
from neo4j.exceptions import Neo4jError

from cognee.infrastructure.databases.exceptions import DatabaseCredentialsError
from cognee.infrastructure.databases.graph.graph_db_interface import (
    GraphDBInterface,
    temporal_anchors_from_rows,
)
from cognee.infrastructure.databases.provenance import (
    EdgeDeleteData,
    EdgeIdentity,
    NodeDeleteData,
    data_source_ref_key_selector,
    get_dataset_id_from_source_ref_key,
    get_pipeline_run_id_from_source_run_ref,
    get_source_ref_key_from_source_run_ref,
    make_chunk_source_ref_key_prefix,
    make_source_ref_key,
)
from cognee.infrastructure.databases.provenance.source_ref_state import (
    provenance_after_attach,
    provenance_after_remove,
    provenance_attach_inputs,
)
from cognee.infrastructure.engine import DataPoint
from cognee.infrastructure.locks.loop_agnostic_lock import LoopAgnosticLock
from cognee.modules.observability import OtelStatusCode as StatusCode
from cognee.modules.observability import new_span
from cognee.modules.observability.tracing import (
    COGNEE_DB_QUERY,
    COGNEE_DB_ROW_COUNT,
    COGNEE_DB_SYSTEM,
    redact_secrets,
)
from cognee.modules.storage.utils import JSONEncoder
from cognee.shared.logging_utils import ERROR, get_logger

from .deadlock_retry import deadlock_retry
from .neo4j_metrics_utils import (
    count_self_loops,
    get_avg_clustering,
    get_num_connected_components,
    get_shortest_path_lengths,
    get_size_of_connected_components,
)

logger = get_logger("Neo4jAdapter")


BASE_LABEL = "__Node__"

# ------------------------------------------------------------------
# Graph provenance (COG-5522)
#
# The four provenance fields live in NATIVE list properties on the node /
# relationship (no delimiter encoding like Ladybug/Kuzu needs). Every read
# normalizes a missing property to []. Provenance is storage-internal, so it is
# stripped out of the domain node/edge dicts returned to retrieval and DataPoint
# reconstruction — the same hygiene Postgres/Ladybug get for free by holding
# provenance outside the property blob.
# ------------------------------------------------------------------
PROVENANCE_COLUMNS = (
    "source_ref_keys",
    "source_dataset_ids",
    "source_run_ids",
    "source_run_refs",
)
_PROVENANCE_KEY_SET = frozenset(PROVENANCE_COLUMNS)


def _strip_provenance(properties: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return ``properties`` without the four provenance list properties."""
    if not properties:
        return properties
    if any(key in properties for key in _PROVENANCE_KEY_SET):
        return {key: value for key, value in properties.items() if key not in _PROVENANCE_KEY_SET}
    return properties


def _prov_list(value: Any) -> list[str]:
    """Normalize a native provenance list property (or None) to ``list[str]``."""
    return list(value) if value else []


def _provenance_fold_clause(alias: str) -> str:
    """Cypher ``SET`` fragment that stamps provenance inside the artifact write.

    Appended to ``add_nodes`` / ``add_edges`` so a node/edge is created and
    stamped in one atomic statement — no read-then-write window (closes the
    write-then-attach gap and the concurrent lost update, COG-5522 #4/#8). Sets
    are native-list appends against the committed property. The run ref/id are
    appended only when the key is *not* already present (Model A): the ``CASE``
    guards read ``source_ref_keys`` before this statement mutates it, because
    that column is assigned AFTER the run columns in the SET list (verified: an
    earlier SET item reads the pre-mutation value of a column a later item
    changes).

    ``alias`` is the bound variable (``n`` for nodes, ``rel`` for edges). The
    ``$prov_*`` params are scalars shared across the UNWIND batch — one source
    ref key is attached per call.
    """
    return f"""
            SET {alias}.source_run_refs = CASE
                    WHEN $prov_sr_key IN coalesce({alias}.source_ref_keys, [])
                    THEN coalesce({alias}.source_run_refs, [])
                    ELSE coalesce({alias}.source_run_refs, []) + $prov_add_run_refs
                END,
                {alias}.source_run_ids = CASE
                    WHEN $prov_sr_key IN coalesce({alias}.source_ref_keys, [])
                    THEN coalesce({alias}.source_run_ids, [])
                    ELSE coalesce({alias}.source_run_ids, []) + $prov_add_run_ids
                END,
                {alias}.source_ref_keys = CASE
                    WHEN $prov_sr_key IN coalesce({alias}.source_ref_keys, [])
                    THEN coalesce({alias}.source_ref_keys, [])
                    ELSE coalesce({alias}.source_ref_keys, []) + $prov_add_keys
                END,
                {alias}.source_dataset_ids = CASE
                    WHEN $prov_ds_id IN coalesce({alias}.source_dataset_ids, [])
                    THEN coalesce({alias}.source_dataset_ids, [])
                    ELSE coalesce({alias}.source_dataset_ids, []) + $prov_add_dataset_ids
                END
            """


def _provenance_fold_params(source_ref_key: str, pipeline_run_id: str | None) -> dict[str, Any]:
    """Scalar query params consumed by :func:`_provenance_fold_clause`."""
    inputs = provenance_attach_inputs(source_ref_key, pipeline_run_id)
    return {
        "prov_sr_key": inputs.source_ref_key,
        "prov_add_keys": list(inputs.add_keys),
        "prov_ds_id": inputs.add_dataset_ids[0],
        "prov_add_dataset_ids": list(inputs.add_dataset_ids),
        "prov_add_run_refs": list(inputs.add_run_refs),
        "prov_add_run_ids": list(inputs.add_run_ids),
    }


class Neo4jAdapter(GraphDBInterface):
    """
    Adapter for interacting with a Neo4j graph database, implementing the GraphDBInterface.
    This class provides methods for querying, adding, deleting nodes and edges, as well as
    managing sessions and projecting graphs.
    """

    # get_connections returns triples edge_endpoints can normalise.
    supports_incremental_chunk_updates = True

    def __init__(
        self,
        graph_database_url: str,
        graph_database_username: str | None = None,
        graph_database_password: str | None = None,
        graph_database_name: str | None = None,
        graph_database_allow_anonymous: bool = False,
        driver: Any | None = None,
    ):
        """Initialize the Neo4j driver from the given connection params and optional auth."""
        # Only use auth if both username and password are provided
        auth = None

        if graph_database_username and graph_database_password:
            auth = (graph_database_username, graph_database_password)
        elif graph_database_username or graph_database_password:
            provided = "username" if graph_database_username else "password"
            missing = "password" if graph_database_username else "username"
            raise DatabaseCredentialsError(
                message=(
                    f"Neo4j credentials are incomplete: '{provided}' was provided but "
                    f"'{missing}' is missing. Please provide both "
                    f"GRAPH_DATABASE_USERNAME and GRAPH_DATABASE_PASSWORD, or neither."
                ),
            )
        elif not graph_database_allow_anonymous:
            raise DatabaseCredentialsError(
                message=(
                    "Neo4j credentials not provided. Set GRAPH_DATABASE_USERNAME and "
                    "GRAPH_DATABASE_PASSWORD in your .env file, or configure them programmatically."
                ),
            )

        self.graph_database_name = graph_database_name
        self.driver = driver or AsyncGraphDatabase.driver(
            graph_database_url,
            auth=auth,
            max_connection_lifetime=120,
            notifications_min_severity="OFF",
            keep_alive=True,
        )
        # Serializes the read-modify-write in explicit attach/remove source-ref
        # calls so two concurrent updates to the same artifact within this
        # adapter instance cannot overwrite each other (the atomic fold path in
        # add_nodes/add_edges does not need it).
        # Loop-agnostic: the adapter is cached across event loops, and an
        # asyncio.Lock binds to the first loop that awaits it.
        self._source_ref_change_lock = LoopAgnosticLock()

    async def close(self) -> None:
        """
        Close the underlying Neo4j driver connection pool.
        """
        if hasattr(self, "driver") and self.driver is not None:
            await self.driver.close()

    async def initialize(self) -> None:
        """
        Initializes the database: adds uniqueness constraint on id and performs indexing
        """
        await self.query(
            f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:`{BASE_LABEL}`) REQUIRE n.id IS UNIQUE;"
        )

    @asynccontextmanager
    async def get_session(self) -> AsyncSession:
        """
        Get a session for database operations.
        """
        async with self.driver.session(database=self.graph_database_name) as session:
            yield session

    async def is_empty(self) -> bool:
        """Return True if the graph contains no data nodes.

        Scoped to ``:__Node__`` so the ``GraphMetadata`` marker (written by
        ``set_graph_metadata``) never makes a data-empty graph read as non-empty
        — the graph-provenance marking gate depends on this.
        """
        query = f"""
        RETURN EXISTS {{
        MATCH (n:`{BASE_LABEL}`)
        }} AS node_exists;
        """
        query_result = await self.query(query)
        return not query_result[0]["node_exists"]

    @deadlock_retry()
    async def query(
        self,
        query: str,
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Execute a Cypher query against the Neo4j database and return the result.

        Parameters:
        -----------

            - query (str): A string containing the Cypher query to execute.
            - params (Optional[Dict[str, Any]]): A dictionary of parameters to be passed to the
              query. (default None)

        Returns:
        --------

            - List[Dict[str, Any]]: A list of dictionaries representing the result of the query
              execution.
        """
        with new_span("cognee.db.graph.query") as otel_span:
            otel_span.set_attribute(COGNEE_DB_SYSTEM, "neo4j")
            otel_span.set_attribute(COGNEE_DB_QUERY, redact_secrets(query[:500]))

            try:
                async with self.get_session() as session:
                    result = await session.run(query, parameters=params)
                    data = await result.data()
                    otel_span.set_attribute(COGNEE_DB_ROW_COUNT, len(data))
                    return data
            except Neo4jError as error:
                otel_span.set_status(StatusCode.ERROR, str(error))
                otel_span.record_exception(error)
                logger.exception("Neo4j query error")
                raise

    async def has_node(self, node_id: str) -> bool:
        """
        Check if a node with the specified ID exists in the database.

        Parameters:
        -----------

            - node_id (str): The ID of the node to check for existence.

        Returns:
        --------

            - bool: True if the node exists, otherwise False.
        """
        results = await self.query(
            f"""
                MATCH (n:`{BASE_LABEL}`)
                WHERE n.id = $node_id
                RETURN COUNT(n) > 0 AS node_exists
            """,
            {"node_id": node_id},
        )
        return results[0]["node_exists"] if len(results) > 0 else False

    async def add_node(self, node: DataPoint):
        """
        Add a new node to the database based on the provided DataPoint object.

        Parameters:
        -----------

            - node (DataPoint): An instance of DataPoint representing the node to add.

        Returns:
        --------

            The result of the query execution, typically the ID of the added node.
        """
        serialized_properties = self.serialize_properties(node.model_dump())

        # Capture the existing belongs_to_set before `+=` overwrites it, then
        # write back the union so a DataPoint cognified into multiple datasets
        # retains every dataset tag on its node property (edges are already
        # additive; this keeps the property consistent with them).
        query = dedent(
            f"""MERGE (node: `{BASE_LABEL}`{{id: $node_id}})
                WITH node, node.feedback_weight AS kept_feedback_weight, apoc.coll.toSet(
                    coalesce(node.belongs_to_set, [])
                    + coalesce($properties.belongs_to_set, [])
                ) AS merged_belongs_to_set
                SET node += $properties, node.updated_at = timestamp()
                SET node.belongs_to_set = merged_belongs_to_set
                SET node.feedback_weight = coalesce(kept_feedback_weight, node.feedback_weight)
                WITH node, $node_label AS label
                CALL apoc.create.addLabels(node, [label]) YIELD node AS labeledNode
                RETURN ID(labeledNode) AS internal_id, labeledNode.id AS nodeId"""
        )

        params = {
            "node_id": str(node.id),
            "node_label": type(node).__name__,
            "properties": serialized_properties,
        }

        return await self.query(query, params)

    async def add_nodes(
        self,
        nodes: list[DataPoint],
        source_ref_key: str | None = None,
        pipeline_run_id: str | None = None,
        *,
        replace: bool = False,
    ) -> None:
        """
        Add multiple nodes to the database in a single query.

        Parameters:
        -----------

            - nodes (list[DataPoint]): A list of DataPoint instances representing the nodes to
              add.
            - replace (bool): Ignored: every write stores the incoming properties.

        Returns:
        --------

            - None: None
        """
        # Capture the existing belongs_to_set before `+=` overwrites it, then
        # write back the union so the property on a shared DataPoint reflects
        # every dataset that cognified it (consistent with the additive
        # belongs_to_set edges). See add_node for the single-node variant.
        # When a source ref is supplied the provenance stamp is folded into the
        # same statement that MERGEs the node (atomic — no write-then-attach
        # window). The fold SET must run while `n` and `node` are still bound,
        # i.e. before the aggregating `WITH n, node.label`.
        fold_clause = ""
        provenance_params: dict[str, Any] = {}
        if source_ref_key is not None:
            fold_clause = _provenance_fold_clause("n")
            provenance_params = _provenance_fold_params(source_ref_key, pipeline_run_id)

        query = f"""
        UNWIND $nodes AS node
        MERGE (n: `{BASE_LABEL}`{{id: node.node_id}})
        WITH n, node, n.feedback_weight AS kept_feedback_weight, apoc.coll.toSet(
            coalesce(n.belongs_to_set, [])
            + coalesce(node.properties.belongs_to_set, [])
        ) AS merged_belongs_to_set
        SET n += node.properties, n.updated_at = timestamp()
        SET n.belongs_to_set = merged_belongs_to_set
        SET n.feedback_weight = coalesce(kept_feedback_weight, n.feedback_weight)
        {fold_clause}
        WITH n, node.label AS label
        CALL apoc.create.addLabels(n, [label]) YIELD node AS labeledNode
        RETURN ID(labeledNode) AS internal_id, labeledNode.id AS nodeId
        """

        # Dedup by node_id within the batch — UNWIND on a list with
        # duplicates yields the same `n` twice, and each pass recomputes
        # merged_belongs_to_set from the pre-SET state. The second SET then
        # overwrites the first, losing any tag only seen on the first
        # duplicate. Collapsing duplicates here (union of tags kept) avoids
        # the race and matches the batch-dedup already done in PGVector.
        deduped: dict[str, dict[str, Any]] = {}
        for node in nodes:
            # Read the serializable form via model_dump() like the Ladybug/Postgres
            # adapters (fall back to dict() for non-pydantic inputs). model_dump()
            # recurses nested DataPoints into dicts (which serialize_properties can
            # JSON-encode); a bare dict() would leave them as raw objects Neo4j
            # rejects. Take the id and label from the node's own serialized
            # properties / ``type`` field rather than the Python object: for a
            # DataPoint these equal ``node.id`` / ``type(node).__name__`` (the base
            # forces ``type`` to the class name), but this also accepts any
            # DataPoint-shaped object such as migration node carriers.
            raw = node.model_dump() if hasattr(node, "model_dump") else dict(node)
            props = self.serialize_properties(raw)
            key = str(props.get("id"))
            label = props.get("type") or type(node).__name__
            existing_entry = deduped.get(key)
            if existing_entry:
                existing_tags = existing_entry["properties"].get("belongs_to_set") or []
                incoming_tags = props.get("belongs_to_set") or []
                if existing_tags or incoming_tags:
                    merged = list(dict.fromkeys(list(existing_tags) + list(incoming_tags)))
                    props["belongs_to_set"] = merged
                existing_entry["properties"] = props
                existing_entry["label"] = label
            else:
                deduped[key] = {
                    "node_id": key,
                    "label": label,
                    "properties": props,
                }

        # A folded provenance write is a read-modify-write against the same
        # source_ref_keys that attach/remove rewrite under the lock; without the
        # lock a fold landing between their read and write is lost.
        async with self._source_ref_change_lock if source_ref_key is not None else nullcontext():
            results = await self.query(
                query, {"nodes": list(deduped.values()), **provenance_params}
            )
        return results

    async def remove_belongs_to_set_tags(
        self,
        tags: list[str],
        node_ids: list[str] | None = None,
    ) -> None:
        """
        Strip the given tag names from every node's `belongs_to_set`
        property array AND delete the matching `belongs_to_set` edges
        to surviving NodeSet nodes whose `name` is one of the tags.

        Used to reconcile surviving shared nodes after a dataset or its
        NodeSet is deleted. When the NodeSet node itself is hard-deleted
        upstream, no edges survive — this call is a no-op on the edge
        side. When the NodeSet survives (scoped detag for shared slugs),
        the edge from the detagged node to that NodeSet is stale and
        must be dropped so the graph and the property stay in sync.

        When `node_ids` is provided, the update is restricted to nodes
        whose `id` is in the list — used when a shared node must lose
        one dataset's tag while the dataset itself (and its other
        members) remains.
        """
        if not tags:
            return

        if node_ids is not None and not node_ids:
            return

        id_filter = "AND n.id IN $node_ids" if node_ids is not None else ""
        node_scope_clause = "WHERE n.id IN $node_ids" if node_ids is not None else ""
        edge_scope_keyword = "AND" if node_ids is not None else "WHERE"
        # Single Cypher statement → single transaction. Two independent
        # phases bridged by `WITH count(*)`: first strip the property on
        # matching nodes, then match `belongs_to_set` edges to NodeSets
        # whose name is being removed and delete them. The bridge keeps
        # the phases sequenced (so phase 2 sees the post-SET graph) but
        # decouples their match sets — an edge to a stale NodeSet is
        # pruned even if the source node didn't carry the tag in its
        # property array. If phase 2 fails, the whole transaction rolls
        # back and the property is untouched — retry is safe.
        query = f"""
        MATCH (n: `{BASE_LABEL}`)
        WHERE any(tag IN $tags WHERE tag IN coalesce(n.belongs_to_set, []))
        {id_filter}
        SET n.belongs_to_set = [x IN n.belongs_to_set WHERE NOT x IN $tags]
        WITH count(*) AS _bridge
        MATCH (n: `{BASE_LABEL}`)-[r:belongs_to_set]->(ns:NodeSet)
        {node_scope_clause}
        {edge_scope_keyword} ns.name IN $tags
        DELETE r
        """
        params: dict[str, Any] = {"tags": list(tags)}
        if node_ids is not None:
            params["node_ids"] = [str(nid) for nid in node_ids]
        await self.query(query, params)
        return

    async def extract_node(self, node_id: str):
        """
        Retrieve a single node from the database by its ID.

        Parameters:
        -----------

            - node_id (str): The ID of the node to retrieve.

        Returns:
        --------

            The node represented as a dictionary, or None if it does not exist.
        """
        results = await self.extract_nodes([node_id])

        return results[0] if len(results) > 0 else None

    async def extract_nodes(self, node_ids: list[str]):
        """
        Retrieve multiple nodes from the database by their IDs.

        Parameters:
        -----------

            - node_ids (List[str]): A list of IDs for the nodes to retrieve.

        Returns:
        --------

            A list of nodes represented as dictionaries.
        """
        query = f"""
        UNWIND $node_ids AS id
        MATCH (node: `{BASE_LABEL}`{{id: id}})
        RETURN node"""

        params = {"node_ids": node_ids}

        results = await self.query(query, params)

        return [_strip_provenance(result["node"]) for result in results]

    async def update_chunk_index(self, chunk_indexes: dict) -> None:
        """Set ONLY the chunk_index property on the given chunk nodes.

        Neo4j stores real node properties, so the move is a genuine
        single-property SET — nothing else on the node is touched.
        """
        if not chunk_indexes:
            return
        query = f"""
        UNWIND $rows AS row
        MATCH (n: `{BASE_LABEL}`{{id: row.id}})
        SET n.chunk_index = row.chunk_index, n.updated_at = timestamp()
        """
        rows = [
            {"id": node_id, "chunk_index": chunk_index}
            for node_id, chunk_index in chunk_indexes.items()
        ]
        await self.query(query, {"rows": rows})

    async def delete_node(self, node_id: str):
        """
        Remove a node from the database identified by its ID.

        Parameters:
        -----------

            - node_id (str): The ID of the node to delete.

        Returns:
        --------

            The result of the query execution, typically indicating success or failure.
        """
        query = f"MATCH (node: `{BASE_LABEL}`{{id: $node_id}}) DETACH DELETE node"
        params = {"node_id": node_id}

        return await self.query(query, params)

    async def delete_nodes(self, node_ids: list[str]) -> None:
        """
        Delete multiple nodes from the database using their IDs.

        Parameters:
        -----------

            - node_ids (list[str]): A list of IDs of the nodes to delete.

        Returns:
        --------

            - None: None
        """
        query = f"""
        UNWIND $node_ids AS id
        MATCH (node: `{BASE_LABEL}`{{id: id}})
        DETACH DELETE node"""

        params = {"node_ids": node_ids}

        return await self.query(query, params)

    # ------------------------------------------------------------------
    # Graph provenance (COG-5522)
    #
    # The four provenance fields live in native list properties on the node /
    # relationship. attach/remove do a per-artifact read-modify-write under a
    # lock (delete/rollback is a maintenance path, not a hot path); lookups are
    # native list-membership scans. Every read normalizes a missing property
    # to []. Edges are addressed by (source id, target id, relationship type):
    # Neo4j stores the relationship name AS the type, so all provenance queries
    # match on ``type(r)``.
    # ------------------------------------------------------------------

    @staticmethod
    def _node_identity_row(node_id: str) -> dict:
        return {"id": node_id}

    @staticmethod
    def _edge_identity_row(edge: EdgeIdentity) -> dict:
        return {"s": edge.source_id, "t": edge.target_id, "rel": edge.relationship_name}

    @staticmethod
    def _indexed_fields_from_properties(properties: dict[str, Any]) -> list[str]:
        """Read ``metadata.index_fields`` from a node's stored properties.

        ``metadata`` is stored as a JSON string (serialize_properties JSON-encodes
        dict values), so it is parsed here before the index fields are read.
        """
        metadata = properties.get("metadata")
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except (json.JSONDecodeError, TypeError):
                metadata = {}
        if isinstance(metadata, dict):
            return list(metadata.get("index_fields") or [])
        return []

    @staticmethod
    def _datetime_to_ms(value: Any) -> int:
        """Epoch millis for the edge created_at filter (naive datetimes are UTC)."""
        if isinstance(value, datetime):
            aware = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
            return round(aware.timestamp() * 1000)
        return int(value)

    @staticmethod
    def _ms_to_datetime(value: Any) -> datetime | None:
        """Convert an edge's stored epoch-millis created_at to an aware UTC datetime."""
        if value is None:
            return None
        return datetime.fromtimestamp(int(value) / 1000, tz=timezone.utc)

    async def _read_node_provenance(
        self, node_ids: list[str]
    ) -> dict[str, tuple[list[str], list[str]]]:
        """Return ``{node_id: (source_ref_keys, source_run_refs)}`` for existing nodes."""
        rows = await self.query(
            f"""
            MATCH (n:`{BASE_LABEL}`) WHERE n.id IN $ids
            RETURN n.id AS id,
                   coalesce(n.source_ref_keys, []) AS keys,
                   coalesce(n.source_run_refs, []) AS run_refs
            """,
            {"ids": list(node_ids)},
        )
        return {row["id"]: (list(row["keys"]), list(row["run_refs"])) for row in rows}

    async def _write_node_provenance(self, batch: list[dict]) -> None:
        if not batch:
            return
        await self.query(
            f"""
            UNWIND $batch AS row
            MATCH (n:`{BASE_LABEL}`) WHERE n.id = row.id
            SET n.source_ref_keys = row.refs,
                n.source_dataset_ids = row.datasets,
                n.source_run_ids = row.runs,
                n.source_run_refs = row.run_refs
            """,
            {"batch": batch},
        )

    async def _read_edge_provenance(
        self, edges: list[EdgeIdentity]
    ) -> dict[EdgeIdentity, tuple[list[str], list[str]]]:
        """Return ``{edge: (source_ref_keys, source_run_refs)}`` for existing edges."""
        edge_params = [self._edge_identity_row(edge) for edge in edges]
        rows = await self.query(
            f"""
            UNWIND $edges AS e
            MATCH (a:`{BASE_LABEL}`)-[r]->(b:`{BASE_LABEL}`)
            WHERE a.id = e.s AND b.id = e.t AND type(r) = e.rel
            RETURN a.id AS s, b.id AS t, type(r) AS rel,
                   coalesce(r.source_ref_keys, []) AS keys,
                   coalesce(r.source_run_refs, []) AS run_refs
            """,
            {"edges": edge_params},
        )
        result: dict[EdgeIdentity, tuple[list[str], list[str]]] = {}
        for row in rows:
            edge = EdgeIdentity(
                source_id=row["s"], target_id=row["t"], relationship_name=row["rel"]
            )
            result[edge] = (list(row["keys"]), list(row["run_refs"]))
        return result

    async def _write_edge_provenance(self, batch: list[dict]) -> None:
        if not batch:
            return
        await self.query(
            f"""
            UNWIND $batch AS row
            MATCH (a:`{BASE_LABEL}`)-[r]->(b:`{BASE_LABEL}`)
            WHERE a.id = row.s AND b.id = row.t AND type(r) = row.rel
            SET r.source_ref_keys = row.refs,
                r.source_dataset_ids = row.datasets,
                r.source_run_ids = row.runs,
                r.source_run_refs = row.run_refs
            """,
            {"batch": batch},
        )

    async def _apply_source_ref_change(
        self,
        artifacts,
        read_provenance,
        write_provenance,
        identity_row,
        transition,
    ) -> None:
        """Read each artifact's provenance, apply a pure transition, write it back.

        Shared by attach/remove for both nodes and edges. The lock serializes the
        read-modify-write within one adapter instance so concurrent explicit
        attach/remove calls do not overwrite each other's provenance updates.
        """
        if not artifacts:
            return
        async with self._source_ref_change_lock:
            current = await read_provenance(artifacts)
            batch = []
            for identity, (keys, run_refs) in current.items():
                cols = transition(keys, run_refs)
                batch.append(
                    {
                        **identity_row(identity),
                        "refs": cols.source_ref_keys,
                        "datasets": cols.source_dataset_ids,
                        "runs": cols.source_run_ids,
                        "run_refs": cols.source_run_refs,
                    }
                )
            await write_provenance(batch)

    async def attach_node_source_refs(
        self,
        node_ids: list[str],
        source_ref_keys: list[str],
        pipeline_run_id: str | None = None,
    ) -> None:
        if not source_ref_keys:
            return
        add_keys = list(source_ref_keys)
        await self._apply_source_ref_change(
            node_ids,
            self._read_node_provenance,
            self._write_node_provenance,
            self._node_identity_row,
            lambda keys, run_refs: provenance_after_attach(
                keys, run_refs, add_keys, pipeline_run_id
            ),
        )

    async def attach_edge_source_refs(
        self,
        edges: list[EdgeIdentity],
        source_ref_keys: list[str],
        pipeline_run_id: str | None = None,
    ) -> None:
        if not source_ref_keys:
            return
        add_keys = list(source_ref_keys)
        await self._apply_source_ref_change(
            edges,
            self._read_edge_provenance,
            self._write_edge_provenance,
            self._edge_identity_row,
            lambda keys, run_refs: provenance_after_attach(
                keys, run_refs, add_keys, pipeline_run_id
            ),
        )

    async def remove_node_source_refs(
        self,
        node_ids: list[str],
        source_ref_keys: list[str],
    ) -> None:
        if not source_ref_keys:
            return
        remove_keys = list(source_ref_keys)
        await self._apply_source_ref_change(
            node_ids,
            self._read_node_provenance,
            self._write_node_provenance,
            self._node_identity_row,
            lambda keys, run_refs: provenance_after_remove(keys, run_refs, remove_keys),
        )

    async def remove_edge_source_refs(
        self,
        edges: list[EdgeIdentity],
        source_ref_keys: list[str],
    ) -> None:
        if not source_ref_keys:
            return
        remove_keys = list(source_ref_keys)
        await self._apply_source_ref_change(
            edges,
            self._read_edge_provenance,
            self._write_edge_provenance,
            self._edge_identity_row,
            lambda keys, run_refs: provenance_after_remove(keys, run_refs, remove_keys),
        )

    async def delete_edge_triples(self, edges: list[EdgeIdentity]) -> None:
        if not edges:
            return
        edge_params = [self._edge_identity_row(edge) for edge in edges]
        # DELETE r (not DETACH DELETE) removes only the matched relationships and
        # preserves the endpoint nodes.
        await self.query(
            f"""
            UNWIND $edges AS e
            MATCH (a:`{BASE_LABEL}`)-[r]->(b:`{BASE_LABEL}`)
            WHERE a.id = e.s AND b.id = e.t AND type(r) = e.rel
            DELETE r
            """,
            {"edges": edge_params},
        )

    async def get_node_delete_data(self, node_ids: list[str]) -> dict[str, NodeDeleteData]:
        if not node_ids:
            return {}
        rows = await self.query(
            f"""
            MATCH (n:`{BASE_LABEL}`) WHERE n.id IN $ids
            RETURN n.id AS id, properties(n) AS properties,
                   coalesce(n.source_ref_keys, []) AS srk,
                   coalesce(n.source_dataset_ids, []) AS sdi,
                   coalesce(n.source_run_ids, []) AS sri,
                   coalesce(n.source_run_refs, []) AS srr
            """,
            {"ids": list(node_ids)},
        )
        result: dict[str, NodeDeleteData] = {}
        for row in rows:
            properties = row["properties"] or {}
            result[row["id"]] = NodeDeleteData(
                node_id=row["id"],
                node_type=properties.get("type") or "",
                indexed_fields=self._indexed_fields_from_properties(properties),
                node_properties=_strip_provenance(properties),
                source_ref_keys=list(row["srk"]),
                source_dataset_ids=list(row["sdi"]),
                source_run_ids=list(row["sri"]),
                source_run_refs=list(row["srr"]),
            )
        return result

    async def get_edge_delete_data(
        self, edges: list[EdgeIdentity]
    ) -> dict[EdgeIdentity, EdgeDeleteData]:
        if not edges:
            return {}
        edge_params = [self._edge_identity_row(edge) for edge in edges]
        rows = await self.query(
            f"""
            UNWIND $edges AS e
            MATCH (a:`{BASE_LABEL}`)-[r]->(b:`{BASE_LABEL}`)
            WHERE a.id = e.s AND b.id = e.t AND type(r) = e.rel
            RETURN a.id AS s, b.id AS t, type(r) AS rel, properties(r) AS properties,
                   coalesce(r.source_ref_keys, []) AS srk,
                   coalesce(r.source_dataset_ids, []) AS sdi,
                   coalesce(r.source_run_ids, []) AS sri,
                   coalesce(r.source_run_refs, []) AS srr
            """,
            {"edges": edge_params},
        )
        # Lazy import: prepare_edges_for_storage lives in the modules layer, whose
        # package __init__ imports get_graph_engine -> this adapter. Importing it
        # at module load would create a cycle; at delete-time it is safe.
        from cognee.modules.graph.utils.prepare_edges_for_storage import get_edge_retrieval_text

        result: dict[EdgeIdentity, EdgeDeleteData] = {}
        for row in rows:
            edge = EdgeIdentity(
                source_id=row["s"], target_id=row["t"], relationship_name=row["rel"]
            )
            properties = row["properties"] or {}
            # Stored edge_text wins; fall back to relationship_name when absent.
            edge_text = get_edge_retrieval_text(properties.get("edge_text"), edge.relationship_name)
            result[edge] = EdgeDeleteData(
                edge=edge,
                edge_text=edge_text,
                edge_properties=_strip_provenance(properties),
                source_ref_keys=list(row["srk"]),
                source_dataset_ids=list(row["sdi"]),
                source_run_ids=list(row["sri"]),
                source_run_refs=list(row["srr"]),
            )
        return result

    async def find_nodes_by_source_ref(self, source_ref_key: str) -> list[str]:
        rows = await self.query(
            f"""
            MATCH (n:`{BASE_LABEL}`)
            WHERE $token IN coalesce(n.source_ref_keys, [])
            RETURN n.id AS id
            """,
            {"token": source_ref_key},
        )
        return [row["id"] for row in rows]

    async def find_edges_by_source_ref(self, source_ref_key: str) -> list[EdgeIdentity]:
        rows = await self.query(
            f"""
            MATCH (a:`{BASE_LABEL}`)-[r]->(b:`{BASE_LABEL}`)
            WHERE $token IN coalesce(r.source_ref_keys, [])
            RETURN a.id AS s, b.id AS t, type(r) AS rel
            """,
            {"token": source_ref_key},
        )
        return [
            EdgeIdentity(source_id=row["s"], target_id=row["t"], relationship_name=row["rel"])
            for row in rows
        ]

    async def find_node_source_refs_by_dataset(self, dataset_id: str) -> dict[str, list[str]]:
        rows = await self.query(
            f"""
            MATCH (n:`{BASE_LABEL}`)
            WHERE $token IN coalesce(n.source_dataset_ids, [])
            RETURN n.id AS id, coalesce(n.source_ref_keys, []) AS keys
            """,
            {"token": dataset_id},
        )
        result: dict[str, list[str]] = {}
        for row in rows:
            owned = [
                key
                for key in row["keys"]
                if str(get_dataset_id_from_source_ref_key(key)) == dataset_id
            ]
            if owned:
                result[row["id"]] = owned
        return result

    async def find_edge_source_refs_by_dataset(
        self, dataset_id: str
    ) -> dict[EdgeIdentity, list[str]]:
        rows = await self.query(
            f"""
            MATCH (a:`{BASE_LABEL}`)-[r]->(b:`{BASE_LABEL}`)
            WHERE $token IN coalesce(r.source_dataset_ids, [])
            RETURN a.id AS s, b.id AS t, type(r) AS rel, coalesce(r.source_ref_keys, []) AS keys
            """,
            {"token": dataset_id},
        )
        result: dict[EdgeIdentity, list[str]] = {}
        for row in rows:
            owned = [
                key
                for key in row["keys"]
                if str(get_dataset_id_from_source_ref_key(key)) == dataset_id
            ]
            if owned:
                edge = EdgeIdentity(
                    source_id=row["s"], target_id=row["t"], relationship_name=row["rel"]
                )
                result[edge] = owned
        return result

    @staticmethod
    def _data_source_ref_parameters(dataset_id: str, data_id: str) -> dict[str, str]:
        """What selects the keys of one dataset document: its v1 key and the start of
        its v2 chunk keys."""
        dataset, data = UUID(str(dataset_id)), UUID(str(data_id))
        return {
            "document_key": make_source_ref_key(dataset, data),
            "chunk_key_prefix": make_chunk_source_ref_key_prefix(dataset, data),
        }

    async def find_node_source_refs_by_data(
        self, dataset_id: str, data_id: str
    ) -> dict[str, list[str]]:
        """The source refs one dataset document owns on nodes. The database picks the
        nodes that carry one, so only those reach Python."""
        rows = await self.query(
            f"""
            MATCH (n:`{BASE_LABEL}`)
            WHERE any(
                key IN coalesce(n.source_ref_keys, [])
                WHERE key = $document_key OR key STARTS WITH $chunk_key_prefix
            )
            RETURN n.id AS id, n.source_ref_keys AS keys
            """,
            self._data_source_ref_parameters(dataset_id, data_id),
        )
        select = data_source_ref_key_selector(UUID(str(dataset_id)), UUID(str(data_id)))
        result: dict[str, list[str]] = {}
        for row in rows:
            owned = select(row["keys"])
            if owned:
                result[row["id"]] = owned
        return result

    async def find_edge_source_refs_by_data(
        self, dataset_id: str, data_id: str
    ) -> dict[EdgeIdentity, list[str]]:
        """The source refs one dataset document owns on edges; see the node lookup."""
        rows = await self.query(
            f"""
            MATCH (a:`{BASE_LABEL}`)-[r]->(b:`{BASE_LABEL}`)
            WHERE any(
                key IN coalesce(r.source_ref_keys, [])
                WHERE key = $document_key OR key STARTS WITH $chunk_key_prefix
            )
            RETURN a.id AS s, b.id AS t, type(r) AS rel, r.source_ref_keys AS keys
            """,
            self._data_source_ref_parameters(dataset_id, data_id),
        )
        select = data_source_ref_key_selector(UUID(str(dataset_id)), UUID(str(data_id)))
        result: dict[EdgeIdentity, list[str]] = {}
        for row in rows:
            owned = select(row["keys"])
            if owned:
                edge = EdgeIdentity(
                    source_id=row["s"], target_id=row["t"], relationship_name=row["rel"]
                )
                result[edge] = owned
        return result

    async def find_node_source_refs_by_pipeline_run(
        self, pipeline_run_id: str
    ) -> dict[str, list[str]]:
        rows = await self.query(
            f"""
            MATCH (n:`{BASE_LABEL}`)
            WHERE $token IN coalesce(n.source_run_ids, [])
            RETURN n.id AS id, coalesce(n.source_run_refs, []) AS run_refs
            """,
            {"token": pipeline_run_id},
        )
        result: dict[str, list[str]] = {}
        for row in rows:
            contributed = [
                get_source_ref_key_from_source_run_ref(ref)
                for ref in row["run_refs"]
                if str(get_pipeline_run_id_from_source_run_ref(ref)) == pipeline_run_id
            ]
            if contributed:
                result[row["id"]] = contributed
        return result

    async def find_edge_source_refs_by_pipeline_run(
        self, pipeline_run_id: str
    ) -> dict[EdgeIdentity, list[str]]:
        rows = await self.query(
            f"""
            MATCH (a:`{BASE_LABEL}`)-[r]->(b:`{BASE_LABEL}`)
            WHERE $token IN coalesce(r.source_run_ids, [])
            RETURN a.id AS s, b.id AS t, type(r) AS rel, coalesce(r.source_run_refs, []) AS run_refs
            """,
            {"token": pipeline_run_id},
        )
        result: dict[EdgeIdentity, list[str]] = {}
        for row in rows:
            contributed = [
                get_source_ref_key_from_source_run_ref(ref)
                for ref in row["run_refs"]
                if str(get_pipeline_run_id_from_source_run_ref(ref)) == pipeline_run_id
            ]
            if contributed:
                edge = EdgeIdentity(
                    source_id=row["s"], target_id=row["t"], relationship_name=row["rel"]
                )
                result[edge] = contributed
        return result

    async def set_graph_metadata(self, metadata: dict[str, str]) -> None:
        if not metadata:
            return
        # GraphMetadata carries no `__Node__` label so is_empty()/get_graph_data()
        # (both scoped to `__Node__`) never count the marker as data.
        for key, value in metadata.items():
            await self.query(
                "MERGE (m:GraphMetadata {key: $k}) SET m.value = $v",
                {"k": str(key), "v": str(value)},
            )

    async def get_graph_metadata(self) -> dict[str, str]:
        rows = await self.query("MATCH (m:GraphMetadata) RETURN m.key AS key, m.value AS value")
        return {row["key"]: row["value"] for row in rows}

    async def has_edge(self, from_node: UUID, to_node: UUID, edge_label: str) -> bool:
        """
        Check if an edge exists between two nodes with the specified IDs and edge label.

        Parameters:
        -----------

            - from_node (UUID): The ID of the node from which the edge originates.
            - to_node (UUID): The ID of the node to which the edge points.
            - edge_label (str): The label of the edge to check for existence.

        Returns:
        --------

            - bool: True if the edge exists, otherwise False.
        """
        query = f"""
            MATCH (from_node: `{BASE_LABEL}`)-[relationship: `{edge_label}`]->(to_node: `{BASE_LABEL}`)
            WHERE from_node.id = $from_node_id AND to_node.id = $to_node_id
            RETURN COUNT(relationship) > 0 AS edge_exists
        """

        params = {
            "from_node_id": str(from_node),
            "to_node_id": str(to_node),
        }

        results = await self.query(query, params)
        # The query is an aggregation and always returns exactly one row
        # ({"edge_exists": False} when absent); returning the raw result list made
        # every call truthy, so callers like cross_connect_entities'
        # `if not has_edge(...)` never saw a missing edge.
        return bool(results[0]["edge_exists"]) if results else False

    async def has_edges(self, edges):
        """
        Check if multiple edges exist based on provided edge criteria.

        Parameters:
        -----------

            - edges: A list of edge specifications to check for existence.

        Returns:
        --------

            The subset of the input edges that exist in the graph, as
            (from_node, to_node, relationship_name) tuples.
        """
        query = f"""
            UNWIND $edges AS edge
            MATCH (a:`{BASE_LABEL}`)-[r]->(b:`{BASE_LABEL}`)
            WHERE a.id = edge.from_node AND b.id = edge.to_node AND type(r) = edge.relationship_name
            RETURN edge.from_node AS from_node, edge.to_node AS to_node, edge.relationship_name AS relationship_name, count(r) > 0 AS edge_exists
        """

        try:
            params = {
                "edges": [
                    {
                        "from_node": str(edge[0]),
                        "to_node": str(edge[1]),
                        "relationship_name": edge[2],
                    }
                    for edge in edges
                ],
            }

            results = await self.query(query, params)
            return [
                (str(result["from_node"]), str(result["to_node"]), str(result["relationship_name"]))
                for result in results
                if result["edge_exists"]
            ]
        except Neo4jError:
            logger.exception("Neo4j query error")
            raise

    async def add_edge(
        self,
        from_node: UUID,
        to_node: UUID,
        relationship_name: str,
        edge_properties: dict[str, Any] | None = None,
    ):
        """
        Create a new edge between two nodes with specified properties.

        Parameters:
        -----------

            - from_node (UUID): The ID of the source node of the edge.
            - to_node (UUID): The ID of the target node of the edge.
            - relationship_name (str): The type/label of the edge to create.
            - edge_properties (Optional[Dict[str, Any]]): A dictionary of properties to assign
              to the edge. (default {})

        Returns:
        --------

            The result of the query execution, typically indicating the created edge.
        """
        if edge_properties is None:
            edge_properties = {}
        serialized_properties = self.serialize_properties(edge_properties)

        query = dedent(
            f"""\
            MATCH (from_node :`{BASE_LABEL}`{{id: $from_node}}),
                  (to_node :`{BASE_LABEL}`{{id: $to_node}})
            MERGE (from_node)-[r:`{relationship_name}`]->(to_node)
            WITH r, r.feedback_weight AS kept_feedback_weight
            SET r += $properties, r.updated_at = timestamp()
            SET r.feedback_weight = coalesce(kept_feedback_weight, r.feedback_weight)
            RETURN r
            """
        )

        params = {
            "from_node": str(from_node),
            "to_node": str(to_node),
            "relationship_name": relationship_name,
            "properties": serialized_properties,
        }

        return await self.query(query, params)

    def _flatten_edge_properties(self, properties: dict[str, Any]) -> dict[str, Any]:
        """
        Flatten edge properties to handle nested dictionaries like weights.

        Neo4j doesn't support nested dictionaries as property values, so we need to
        flatten the 'weights' dictionary into individual properties with prefixes.

        Args:
            properties: Dictionary of edge properties that may contain nested dicts

        Returns:
            Flattened properties dictionary suitable for Neo4j storage
        """
        flattened = {}

        for key, value in properties.items():
            if key == "weights" and isinstance(value, dict):
                # Flatten weights dictionary into individual properties
                for weight_name, weight_value in value.items():
                    flattened[f"weight_{weight_name}"] = weight_value
            elif isinstance(value, dict):
                # For other nested dictionaries, serialize as JSON string
                flattened[f"{key}_json"] = json.dumps(value, cls=JSONEncoder)
            elif isinstance(value, list):
                # For lists, serialize as JSON string
                flattened[f"{key}_json"] = json.dumps(value, cls=JSONEncoder)
            else:
                # Keep primitive types as-is
                flattened[key] = value

        return flattened

    async def add_edges(
        self,
        edges: list[tuple[str, str, str, dict[str, Any]]],
        source_ref_key: str | None = None,
        pipeline_run_id: str | None = None,
    ) -> None:
        """
        Add multiple edges between nodes in a single query.

        Parameters:
        -----------

            - edges (list[tuple[str, str, str, dict[str, Any]]]): A list of tuples where each
              tuple contains edge details to add.

        Returns:
        --------

            - None: None
        """
        # Properties are set explicitly after the merge so they apply on BOTH
        # create and match (a re-cognify updates the edge); apoc's 4th arg is
        # onCreate-only. created_at is stamped once (coalesce keeps the original
        # on match) so edge provenance retains the first write time.
        # When a source ref is supplied its provenance stamp is folded into the
        # same statement (atomic — no write-then-attach window).
        fold_clause = ""
        provenance_params: dict[str, Any] = {}
        if source_ref_key is not None:
            fold_clause = _provenance_fold_clause("rel")
            provenance_params = _provenance_fold_params(source_ref_key, pipeline_run_id)

        query = f"""
            UNWIND $edges AS edge
            MATCH (from_node: `{BASE_LABEL}`{{id: edge.from_node}})
            MATCH (to_node: `{BASE_LABEL}`{{id: edge.to_node}})
            CALL apoc.merge.relationship(
                from_node,
                edge.relationship_name,
                {{
                    source_node_id: edge.from_node,
                    target_node_id: edge.to_node
                }},
                {{}},
                to_node
            ) YIELD rel
            WITH rel, rel.feedback_weight AS kept_feedback_weight, edge
            SET rel += edge.properties,
                rel.updated_at = timestamp(),
                rel.created_at = coalesce(rel.created_at, timestamp())
            SET rel.feedback_weight = coalesce(kept_feedback_weight, rel.feedback_weight)
            {fold_clause}
            RETURN rel"""

        edges = [
            {
                "from_node": str(edge[0]),
                "to_node": str(edge[1]),
                "relationship_name": edge[2],
                "properties": self._flatten_edge_properties(
                    {
                        **(edge[3] if edge[3] else {}),
                        "source_node_id": str(edge[0]),
                        "target_node_id": str(edge[1]),
                    }
                ),
            }
            for edge in edges
        ]

        try:
            # Same serialization as add_nodes: folded refs vs attach/remove.
            async with (
                self._source_ref_change_lock if source_ref_key is not None else nullcontext()
            ):
                results = await self.query(query, {"edges": edges, **provenance_params})
            return results
        except Neo4jError:
            logger.exception("Neo4j query error")
            raise

    async def get_edges(self, node_id: str):
        """
        Retrieve all edges connected to a specified node.

        Parameters:
        -----------

            - node_id (str): The ID of the node for which edges are retrieved.

        Returns:
        --------

            A list of edges connecting to the specified node, represented as tuples of details.
        """
        query = f"""
        MATCH (n: `{BASE_LABEL}`{{id: $node_id}})-[r]-(m)
        RETURN n, r, m
        """

        results = await self.query(query, {"node_id": node_id})

        return [
            (result["n"]["id"], result["m"]["id"], {"relationship_name": result["r"][1]})
            for result in results
        ]

    async def get_disconnected_nodes(self) -> list[str]:
        """
        Find and return nodes that are not connected to any other nodes in the graph.

        Returns:
        --------

            - list[str]: A list of IDs of disconnected nodes.
        """
        # return await self.query(
        #     "MATCH (node) WHERE NOT (node)<-[:*]-() RETURN node.id as id",
        # )
        query = """
        // Step 1: Collect all nodes
        MATCH (n)
        WITH COLLECT(n) AS nodes

        // Step 2: Find all connected components
        WITH nodes
        CALL {
          WITH nodes
          UNWIND nodes AS startNode
          MATCH path = (startNode)-[*]-(connectedNode)
          WITH startNode, COLLECT(DISTINCT connectedNode) AS component
          RETURN component
        }

        // Step 3: Aggregate components
        WITH COLLECT(component) AS components

        // Step 4: Identify the largest connected component
        UNWIND components AS component
        WITH component
        ORDER BY SIZE(component) DESC
        LIMIT 1
        WITH component AS largestComponent

        // Step 5: Find nodes not in the largest connected component
        MATCH (n)
        WHERE NOT n IN largestComponent
        RETURN COLLECT(ID(n)) AS ids
        """

        results = await self.query(query)
        return results[0]["ids"] if len(results) > 0 else []

    async def get_predecessors(self, node_id: str, edge_label: str | None = None) -> list[str]:
        """
        Retrieve the predecessor nodes of a specified node based on an optional edge label.

        Parameters:
        -----------

            - node_id (str): The ID of the node whose predecessors are to be retrieved.
            - edge_label (str): Optional edge label to filter predecessors. (default None)

        Returns:
        --------

            - list[str]: A list of predecessor node IDs.
        """
        if edge_label is not None:
            query = f"""
            MATCH (node: `{BASE_LABEL}`)<-[r:`{edge_label}`]-(predecessor)
            WHERE node.id = $node_id
            RETURN predecessor
            """

            results = await self.query(
                query,
                {
                    "node_id": node_id,
                },
            )

            return [result["predecessor"] for result in results]
        else:
            query = f"""
            MATCH (node: `{BASE_LABEL}`)<-[r]-(predecessor)
            WHERE node.id = $node_id
            RETURN predecessor
            """

            results = await self.query(
                query,
                {
                    "node_id": node_id,
                },
            )

            return [result["predecessor"] for result in results]

    async def get_successors(self, node_id: str, edge_label: str | None = None) -> list[str]:
        """
        Retrieve the successor nodes of a specified node based on an optional edge label.

        Parameters:
        -----------

            - node_id (str): The ID of the node whose successors are to be retrieved.
            - edge_label (str): Optional edge label to filter successors. (default None)

        Returns:
        --------

            - list[str]: A list of successor node IDs.
        """
        if edge_label is not None:
            query = f"""
            MATCH (node: `{BASE_LABEL}`)-[r:`{edge_label}`]->(successor)
            WHERE node.id = $node_id
            RETURN successor
            """

            results = await self.query(
                query,
                {
                    "node_id": node_id,
                    "edge_label": edge_label,
                },
            )

            return [result["successor"] for result in results]
        else:
            query = f"""
            MATCH (node: `{BASE_LABEL}`)-[r]->(successor)
            WHERE node.id = $node_id
            RETURN successor
            """

            results = await self.query(
                query,
                {
                    "node_id": node_id,
                },
            )

            return [result["successor"] for result in results]

    async def get_neighbors(self, node_id: str) -> list[dict[str, Any]]:
        """
        Get all neighbors of a specified node, including all directly connected nodes.

        This method retrieves all neighboring nodes connected to a specified node and returns
        their properties as a list of dictionaries. It may return an empty list if no neighbors exist or an
        error occurs.

        Parameters:
        -----------

            - node_id (str): The ID of the node for which neighbors are retrieved.

        Returns:
        --------

            - List[Dict[str, Any]]: A list of neighboring nodes represented as dictionaries.
        """
        query = f"""
           MATCH (n: `{BASE_LABEL}` {{id: $node_id}})--(m: `{BASE_LABEL}`)
           RETURN DISTINCT properties(m) AS properties
           """
        try:
            result = await self.query(query, {"node_id": node_id})
            return [_strip_provenance(row["properties"]) for row in result] if result else []
        except Exception as exc:
            logger.error(f"Failed to get neighbors for node {node_id}: {exc}")
            raise

    async def get_node(self, node_id: str) -> dict[str, Any] | None:
        """
        Retrieve a single node based on its ID.

        Parameters:
        -----------

            - node_id (str): The ID of the node to retrieve.

        Returns:
        --------

            - Optional[Dict[str, Any]]: The requested node as a dictionary, or None if it does
              not exist.
        """
        query = f"""
        MATCH (node: `{BASE_LABEL}`{{id: $node_id}})
        RETURN node
        """
        results = await self.query(query, {"node_id": node_id})
        return _strip_provenance(results[0]["node"]) if results else None

    async def get_nodes(self, node_ids: list[str]) -> list[dict[str, Any]]:
        """
        Retrieve multiple nodes based on their IDs.

        Parameters:
        -----------

            - node_ids (List[str]): A list of node IDs to retrieve.

        Returns:
        --------

            - List[Dict[str, Any]]: A list of nodes represented as dictionaries.
        """
        query = f"""
        UNWIND $node_ids AS id
        MATCH (node:`{BASE_LABEL}` {{id: id}})
        RETURN node
        """
        results = await self.query(query, {"node_ids": node_ids})
        return [_strip_provenance(result["node"]) for result in results]

    async def get_node_ids_by_property(
        self, node_types: list[str], property_name: str, values: list[Any]
    ) -> list[str]:
        """Ids of typed nodes whose property is one of ``values``, filtered in Cypher."""
        if not node_types or not values:
            return []
        query = f"""
        MATCH (n:`{BASE_LABEL}`)
        WHERE n.type IN $types AND toStringOrNull(n[$property]) IN $values
        RETURN n.id AS id
        """
        params = {
            "types": list(node_types),
            "property": property_name,
            "values": [str(value) for value in values],
        }
        return [str(record["id"]) for record in await self.query(query, params)]

    async def get_outgoing_edge_keys(self, source_ids: list[str]) -> list[tuple[str, str, str]]:
        """Keys of the edges leaving ``source_ids``, each source matched by its id index."""
        if not source_ids:
            return []
        query = f"""
        UNWIND $ids AS source_id
        MATCH (n:`{BASE_LABEL}` {{id: source_id}})-[r]->(m:`{BASE_LABEL}`)
        RETURN n.id AS source, m.id AS target, type(r) AS relationship
        """
        records = await self.query(query, {"ids": [str(source_id) for source_id in source_ids]})
        return [(str(r["source"]), str(r["target"]), r["relationship"]) for r in records]

    def _build_node_feedback_items(
        self, node_feedback_weights: dict[str, float]
    ) -> list[dict[str, Any]]:
        """Build UNWIND items for node feedback weight updates."""
        return [
            {"node_id": node_id, "feedback_weight": float(weight)}
            for node_id, weight in node_feedback_weights.items()
            if isinstance(node_id, str) and node_id
        ]

    async def _execute_node_feedback_updates(self, items: list[dict[str, Any]]) -> set[str]:
        """Run node feedback weight UNWIND/SET; return set of updated node_ids."""
        if not items:
            return set()
        query = """
        UNWIND $items AS item
        MATCH (n:`__Node__` {id: item.node_id})
        SET n.feedback_weight = item.feedback_weight, n.updated_at = timestamp()
        RETURN n.id AS node_id
        """
        results = await self.query(query, {"items": items})
        return {str(r["node_id"]) for r in results if r.get("node_id") is not None}

    def _build_edge_feedback_items(
        self, edge_feedback_weights: dict[str, float]
    ) -> list[dict[str, Any]]:
        """Build UNWIND items for edge feedback weight updates."""
        return [
            {"edge_object_id": edge_object_id, "feedback_weight": float(weight)}
            for edge_object_id, weight in edge_feedback_weights.items()
            if isinstance(edge_object_id, str) and edge_object_id
        ]

    async def _execute_edge_feedback_updates(self, items: list[dict[str, Any]]) -> set[str]:
        """Run edge feedback weight UNWIND/SET; return set of updated edge_object_ids."""
        if not items:
            return set()
        query = """
        UNWIND $items AS item
        MATCH ()-[r]->()
        WHERE r.edge_object_id = item.edge_object_id
        SET r.feedback_weight = item.feedback_weight, r.updated_at = timestamp()
        RETURN r.edge_object_id AS edge_object_id
        """
        results = await self.query(query, {"items": items})
        return {str(r["edge_object_id"]) for r in results if r.get("edge_object_id") is not None}

    async def get_node_feedback_weights(self, node_ids: list[str]) -> dict[str, float]:
        """Return each node's `feedback_weight` property, defaulting to 0.5 when unset."""
        if not node_ids:
            return {}
        valid_node_ids = [nid for nid in node_ids if isinstance(nid, str) and nid]
        if not valid_node_ids:
            return {}
        query = """
        UNWIND $node_ids AS node_id
        MATCH (n:`__Node__` {id: node_id})
        RETURN n.id AS node_id, coalesce(n.feedback_weight, $default_weight) AS feedback_weight
        """
        results = await self.query(query, {"node_ids": valid_node_ids, "default_weight": 0.5})
        return {
            str(row["node_id"]): float(row["feedback_weight"])
            for row in results
            if row.get("node_id") is not None
        }

    async def set_node_feedback_weights(
        self, node_feedback_weights: dict[str, float]
    ) -> dict[str, bool]:
        """Persist `feedback_weight` per node; returns a map of node_id → updated bool."""
        if not node_feedback_weights:
            return {}
        node_ids = list(node_feedback_weights.keys())
        items = self._build_node_feedback_items(node_feedback_weights)
        if not items:
            return {nid: False for nid in node_ids}
        updated_ids = await self._execute_node_feedback_updates(items)
        return {nid: (nid in updated_ids) for nid in node_ids}

    async def get_edge_feedback_weights(self, edge_object_ids: list[str]) -> dict[str, float]:
        """Return each edge's `feedback_weight` property, defaulting to 0.5 when unset."""
        if not edge_object_ids:
            return {}
        valid_edge_ids = [eid for eid in edge_object_ids if isinstance(eid, str) and eid]
        if not valid_edge_ids:
            return {}
        query = """
        UNWIND $edge_object_ids AS edge_object_id
        MATCH ()-[r]->()
        WHERE r.edge_object_id = edge_object_id
        RETURN r.edge_object_id AS edge_object_id, coalesce(r.feedback_weight, $default_weight) AS feedback_weight
        """
        results = await self.query(
            query,
            {"edge_object_ids": valid_edge_ids, "default_weight": 0.5},
        )
        return {
            str(row["edge_object_id"]): float(row["feedback_weight"])
            for row in results
            if row.get("edge_object_id") is not None
        }

    async def set_edge_feedback_weights(
        self, edge_feedback_weights: dict[str, float]
    ) -> dict[str, bool]:
        """Persist `feedback_weight` per edge; returns a map of edge_object_id → updated bool."""
        if not edge_feedback_weights:
            return {}
        edge_ids = list(edge_feedback_weights.keys())
        items = self._build_edge_feedback_items(edge_feedback_weights)
        if not items:
            return {eid: False for eid in edge_ids}
        updated_ids = await self._execute_edge_feedback_updates(items)
        return {eid: (eid in updated_ids) for eid in edge_ids}

    async def get_connections(self, node_id: UUID) -> list:
        """
        Retrieve all connections (predecessors and successors) for a specified node.

        Parameters:
        -----------

            - node_id (UUID): The ID of the node for which connections are retrieved.

        Returns:
        --------

            - list: A list of connections represented as tuples of details.
        """
        # result.data() flattens a Relationship to (start_props, type, end_props)
        # and discards its properties, so they must be returned explicitly.
        predecessors_query = f"""
        MATCH (node:`{BASE_LABEL}`)<-[relation]-(neighbour)
        WHERE node.id = $node_id
        RETURN neighbour, relation, node, properties(relation) AS relation_properties
        """
        successors_query = f"""
        MATCH (node:`{BASE_LABEL}`)-[relation]->(neighbour)
        WHERE node.id = $node_id
        RETURN node, relation, neighbour, properties(relation) AS relation_properties
        """

        predecessors, successors = await asyncio.gather(
            self.query(predecessors_query, {"node_id": str(node_id)}),
            self.query(successors_query, {"node_id": str(node_id)}),
        )

        connections = []

        for record in predecessors:
            relation = record["relation"]
            edge = {"relationship_name": relation[1]}
            edge.update(record["relation_properties"] or {})
            connections.append(
                (
                    _strip_provenance(relation[0]),
                    edge,
                    _strip_provenance(relation[2]),
                )
            )

        for record in successors:
            relation = record["relation"]
            edge = {"relationship_name": relation[1]}
            edge.update(record["relation_properties"] or {})
            connections.append(
                (
                    _strip_provenance(relation[0]),
                    edge,
                    _strip_provenance(relation[2]),
                )
            )

        return connections

    async def remove_connection_to_predecessors_of(
        self, node_ids: list[str], edge_label: str
    ) -> None:
        """
        Remove connections (edges) to all predecessors of specified nodes based on edge label.

        Parameters:
        -----------

            - node_ids (list[str]): A list of IDs of nodes from which connections are to be
              removed.
            - edge_label (str): The label of the edges to remove.

        Returns:
        --------

            - None: None
        """
        # Not understanding
        query = f"""
        UNWIND $node_ids AS id
        MATCH (node:`{id}`)-[r:{edge_label}]->(predecessor)
        DELETE r;
        """

        params = {"node_ids": node_ids}

        return await self.query(query, params)

    async def remove_connection_to_successors_of(
        self, node_ids: list[str], edge_label: str
    ) -> None:
        """
        Remove connections (edges) to all successors of specified nodes based on edge label.

        Parameters:
        -----------

            - node_ids (list[str]): A list of IDs of nodes from which connections are to be
              removed.
            - edge_label (str): The label of the edges to remove.

        Returns:
        --------

            - None: None
        """
        # Not understanding
        query = f"""
        UNWIND $node_ids AS id
        MATCH (node:`{id}`)<-[r:{edge_label}]-(successor)
        DELETE r;
        """

        params = {"node_ids": node_ids}

        return await self.query(query, params)

    async def delete_graph(self):
        """
        Delete all nodes and edges from the graph database.

        Returns:
        --------

            The result of the query execution, typically indicating success or failure.
        """
        # query = """MATCH (node)
        #         DETACH DELETE node;"""

        # return await self.query(query)

        node_labels = await self.get_node_labels()

        for label in node_labels:
            query = f"""
            MATCH (node:`{label}`)
            DETACH DELETE node;
            """

            await self.query(query)

    def serialize_properties(self, properties=None):
        """
        Convert properties of a node or edge into a serializable format suitable for storage.

        Parameters:
        -----------

            - properties: A dictionary of properties to serialize, defaults to an empty
              dictionary. (default None)

        Returns:
        --------

            A dictionary with serialized property values.
        """
        if properties is None:
            properties = {}
        serialized_properties = {}

        for property_key, property_value in properties.items():
            if isinstance(property_value, UUID):
                serialized_properties[property_key] = str(property_value)
                continue

            if isinstance(property_value, dict):
                serialized_properties[property_key] = json.dumps(property_value, cls=JSONEncoder)
                continue

            serialized_properties[property_key] = property_value

        return serialized_properties

    async def get_entity_type_names(self, entity_ids: list[str]) -> dict[str, str]:
        """One-hop ``is_a`` lookup: entity id to its EntityType name."""
        if not entity_ids:
            return {}
        rows = await self.query(
            f"MATCH (n:`{BASE_LABEL}`)-[:is_a]->(t:`{BASE_LABEL}`) "
            "WHERE n.id IN $ids AND t.type = 'EntityType' "
            "RETURN n.id AS id, t.name AS name",
            {"ids": [str(entity_id) for entity_id in entity_ids]},
        )
        return {str(row["id"]): row["name"] for row in rows if row["name"]}

    async def get_top_degree_node_ids(self, top_k: int) -> list[str]:
        """Rank a bounded edge sample in the store; include isolated nodes."""
        from cognee.infrastructure.databases.graph.degree_seeds import cypher_degree_seeds

        return await cypher_degree_seeds(self, top_k, typed=False)

    async def get_graph_data(self):
        """
        Retrieve comprehensive data about nodes and relationships within the graph.

        Returns:
        --------

            A tuple containing two lists: nodes and edges with their properties.
        """
        import time

        start_time = time.time()

        try:
            # Retrieve nodes (scoped to `__Node__` so the GraphMetadata marker is
            # not returned as a data node — it has no `id` property either).
            query = (
                f"MATCH (n:`{BASE_LABEL}`) "
                "RETURN ID(n) AS id, labels(n) AS labels, properties(n) AS properties"
            )
            result = await self.query(query)

            nodes = []
            for record in result:
                properties = _strip_provenance(record["properties"])
                nodes.append(
                    (
                        properties["id"],
                        properties,
                    )
                )

            # Retrieve edges
            query = f"""
            MATCH (n:`{BASE_LABEL}`)-[r]->(m:`{BASE_LABEL}`)
            RETURN ID(n) AS source, ID(m) AS target, TYPE(r) AS type, properties(r) AS properties
            """
            result = await self.query(query)

            edges = []
            for record in result:
                properties = _strip_provenance(record["properties"])
                edges.append(
                    (
                        properties["source_node_id"],
                        properties["target_node_id"],
                        record["type"],
                        properties,
                    )
                )

            retrieval_time = time.time() - start_time
            logger.info(
                f"Retrieved {len(nodes)} nodes and {len(edges)} edges in {retrieval_time:.2f} seconds"
            )

            return (nodes, edges)

        except Exception as e:
            logger.error(f"Error during graph data retrieval: {e!s}")
            raise

    async def get_neighborhood(
        self,
        node_ids: list[str],
        depth: int = 1,
        edge_types: list[str] | None = None,
    ) -> tuple[list[tuple[str, dict[str, Any]]], list[tuple[str, str, str, dict[str, Any]]]]:
        """
        Get the k-hop neighborhood subgraph around a set of seed nodes.

        Returns all nodes and edges within `depth` hops of any seed node,
        in the same format as get_graph_data().

        Every node looked up by id carries the base label: the id index is on
        that label, and a match without it scans every node of the graph.
        """
        import time

        start_time = time.time()

        try:
            if not node_ids:
                logger.warning("No node IDs provided for neighborhood retrieval.")
                return [], []

            # Collect all node IDs within depth hops, then fetch nodes and edges
            if edge_types:
                path_query = f"""
                MATCH path = (seed:`{BASE_LABEL}`)-[*1..{depth}]-(neighbor)
                WHERE seed.id IN $node_ids
                  AND ALL(r IN relationships(path) WHERE TYPE(r) IN $edge_types)
                RETURN DISTINCT neighbor.id AS nid
                """
            else:
                path_query = f"""
                MATCH (seed:`{BASE_LABEL}`)-[*1..{depth}]-(neighbor)
                WHERE seed.id IN $node_ids
                RETURN DISTINCT neighbor.id AS nid
                """

            params = {"node_ids": node_ids}
            if edge_types:
                params["edge_types"] = edge_types

            result = await self.query(path_query, params)
            neighbor_ids = [record["nid"] for record in result if record.get("nid")]

            all_ids = list(set(node_ids) | set(neighbor_ids))

            # Step 2: Fetch all nodes
            nodes_query = f"""
            MATCH (n:`{BASE_LABEL}`)
            WHERE n.id IN $ids
            RETURN n.id AS id, properties(n) AS properties
            """
            nodes_result = await self.query(nodes_query, {"ids": all_ids})
            nodes = []
            for record in nodes_result:
                properties = _strip_provenance(record["properties"])
                nodes.append((properties["id"], properties))

            # Step 3: Fetch all edges between collected nodes
            edges_query = f"""
            MATCH (n:`{BASE_LABEL}`)-[r]->(m:`{BASE_LABEL}`)
            WHERE n.id IN $ids AND m.id IN $ids
            RETURN properties(r) AS properties, TYPE(r) AS type
            """
            edges_result = await self.query(edges_query, {"ids": all_ids})
            edges = []
            for record in edges_result:
                properties = _strip_provenance(record["properties"])
                edges.append(
                    (
                        properties["source_node_id"],
                        properties["target_node_id"],
                        record["type"],
                        properties,
                    )
                )

            retrieval_time = time.time() - start_time
            logger.info(
                f"Neighborhood retrieval ({depth}-hop): {len(nodes)} nodes and "
                f"{len(edges)} edges in {retrieval_time:.2f}s"
            )
            return (nodes, edges)

        except Exception as e:
            logger.error(f"Error during neighborhood retrieval: {e!s}")
            raise

    async def count_relations(self, node_ids: list[str], at_most: int) -> dict[str, int]:
        """Edges touching each node, from its id index, stopped at ``at_most``. See the
        interface."""
        if at_most < 0:
            raise ValueError("at_most must be >= 0")
        ids = list(dict.fromkeys(str(node_id) for node_id in node_ids))
        if not ids:
            return {}
        rows = await self.query(
            f"""
            UNWIND $ids AS wanted
            CALL {{
                WITH wanted
                MATCH (n:`{BASE_LABEL}` {{id: wanted}})-[r]-()
                WITH DISTINCT r LIMIT $at_most
                RETURN count(r) AS edges
            }}
            RETURN wanted, edges
            """,
            {"ids": ids, "at_most": at_most},
        )
        counts = {record["wanted"]: int(record["edges"]) for record in rows}
        return {node_id: counts.get(node_id, 0) for node_id in ids}

    async def get_edges_between(
        self, node_ids: list[str], other_ids: list[str]
    ) -> tuple[list[tuple[str, dict[str, Any]]], list[tuple[str, str, str, dict[str, Any]]]]:
        """Edges between the two sets, both ends found by the id index, and their ends.
        See the interface."""
        first = list(dict.fromkeys(str(node_id) for node_id in node_ids))
        second = list(dict.fromkeys(str(node_id) for node_id in other_ids))
        if not first or not second:
            return [], []
        edges_query = f"""
        MATCH (n:`{BASE_LABEL}`)-[r]->(m:`{BASE_LABEL}`)
        WHERE (n.id IN $first AND m.id IN $second) OR (n.id IN $second AND m.id IN $first)
        RETURN properties(r) AS properties, TYPE(r) AS type
        """
        found = {}
        for record in await self.query(edges_query, {"first": first, "second": second}):
            properties = _strip_provenance(record["properties"])
            edge = (
                properties["source_node_id"],
                properties["target_node_id"],
                record["type"],
                properties,
            )
            found[edge[:3]] = edge
        edges = list(found.values())
        ends = list(dict.fromkeys(end for edge in edges for end in edge[:2]))
        if not ends:
            return [], []
        nodes_result = await self.query(
            f"""
            MATCH (n:`{BASE_LABEL}`)
            WHERE n.id IN $ids
            RETURN n.id AS id, properties(n) AS properties
            """,
            {"ids": ends},
        )
        nodes = []
        for record in nodes_result:
            properties = _strip_provenance(record["properties"])
            nodes.append((properties["id"], properties))
        return nodes, edges

    async def get_id_filtered_graph_data(self, target_ids: list[str]):
        """
        Retrieve graph data filtered by specific node IDs, including their direct neighbors
        and only edges where one endpoint matches those IDs.

        Seeds are matched through the unique id index. Edges are fetched with their
        endpoint element ids only, then each endpoint's properties are fetched once.
        """
        import time

        start_time = time.time()

        try:
            if not target_ids:
                logger.warning("No target IDs provided for ID-filtered graph retrieval.")
                return [], []

            edge_query = f"""
            MATCH (s:`{BASE_LABEL}`)
            WHERE s.id IN $target_ids
            MATCH (s)-[r]-()
            WITH DISTINCT r
            RETURN
                elementId(startNode(r)) AS a_eid,
                elementId(endNode(r)) AS b_eid,
                type(r) AS type,
                properties(r) AS properties
            """

            edge_records = await self.query(edge_query, {"target_ids": target_ids})

            if not edge_records:
                return [], []

            node_eids = list({record[key] for record in edge_records for key in ("a_eid", "b_eid")})
            node_query = """
            MATCH (n)
            WHERE elementId(n) IN $node_eids
            RETURN elementId(n) AS eid, properties(n) AS properties
            """
            node_records = await self.query(node_query, {"node_eids": node_eids})

            props_by_eid = {
                record["eid"]: _strip_provenance(record["properties"]) for record in node_records
            }
            nodes_dict = {}
            edges = []

            for record in edge_records:
                n_props = props_by_eid.get(record["a_eid"])
                m_props = props_by_eid.get(record["b_eid"])
                # An endpoint can be deleted between the two queries.
                if n_props is None or m_props is None:
                    continue

                r_props = _strip_provenance(record["properties"])

                nodes_dict[n_props["id"]] = (n_props["id"], n_props)
                nodes_dict[m_props["id"]] = (m_props["id"], m_props)

                source_id = r_props.get("source_node_id", n_props["id"])
                target_id = r_props.get("target_node_id", m_props["id"])
                edges.append((source_id, target_id, record["type"], r_props))

            retrieval_time = time.time() - start_time
            logger.info(
                f"ID-filtered retrieval: {len(nodes_dict)} nodes and {len(edges)} edges in {retrieval_time:.2f}s"
            )

            return list(nodes_dict.values()), edges

        except Exception as e:
            logger.error(f"Error during ID-filtered graph data retrieval: {e!s}")
            raise

    async def get_nodeset_subgraph(
        self, node_type: type[Any], node_name: list[str], node_name_filter_operator: str = "OR"
    ) -> tuple[list[tuple[int, dict]], list[tuple[int, int, str, dict]]]:
        """
        Retrieve a subgraph based on specified node names and type, including their
        relationships.

        Parameters:
        -----------

            - node_type (Type[Any]): The type of nodes to include in the subgraph.
            - node_name (List[str]): A list of names for nodes to filter the subgraph.

        Returns:
        --------

            - Tuple[List[Tuple[int, dict]], List[Tuple[int, int, str, dict]]}: A tuple
              containing nodes and edges in the requested subgraph.
        """
        import time

        start_time = time.time()

        try:
            label = node_type.__name__

            if node_name_filter_operator == "OR":
                query = f"""
                UNWIND $names AS wantedName
                MATCH (n:`{label}`)
                WHERE n.name = wantedName
                WITH collect(DISTINCT n) AS primary
                UNWIND primary AS p
                OPTIONAL MATCH (p)--(nbr)
                WITH primary, collect(DISTINCT nbr) AS nbrs
                WITH primary + nbrs AS nodelist
                UNWIND nodelist AS node
                WITH collect(DISTINCT node) AS nodes
                MATCH (a)-[r]-(b)
                WHERE a IN nodes AND b IN nodes
                WITH nodes, collect(DISTINCT r) AS rels
                RETURN
                  [n IN nodes |
                     {{ id: n.id,
                        properties: properties(n) }}] AS rawNodes,
                  [r IN rels  |
                     {{ type: type(r),
                        properties: properties(r) }}] AS rawRels
                """
            else:
                query = f"""
                UNWIND $names AS wantedName
                MATCH (n:`{label}`)
                WHERE n.name = wantedName
                WITH collect(DISTINCT n) AS primary
                UNWIND primary AS p
                MATCH (p)--(nbr)
                WITH primary, nbr, COUNT(DISTINCT p) AS matched_count
                WHERE matched_count = size(primary)
                WITH primary, collect(DISTINCT nbr) AS nbrs
                WITH primary + nbrs AS nodelist
                UNWIND nodelist AS node
                WITH collect(DISTINCT node) AS nodes
                MATCH (a)-[r]-(b)
                WHERE a IN nodes AND b IN nodes
                WITH nodes, collect(DISTINCT r) AS rels
                RETURN
                  [n IN nodes | {{ id: n.id, properties: properties(n) }}] AS rawNodes,
                  [r IN rels  | {{ type: type(r), properties: properties(r) }}] AS rawRels
                """

            result = await self.query(query, {"names": node_name})

            if not result:
                return [], []

            raw_nodes = result[0]["rawNodes"]
            raw_rels = result[0]["rawRels"]

            # Process nodes
            nodes = []
            for n in raw_nodes:
                properties = _strip_provenance(n["properties"])
                nodes.append((properties["id"], properties))

            # Process edges
            edges = []
            for r in raw_rels:
                properties = _strip_provenance(r["properties"])
                edges.append(
                    (
                        properties["source_node_id"],
                        properties["target_node_id"],
                        r["type"],
                        properties,
                    )
                )

            retrieval_time = time.time() - start_time
            logger.info(
                f"Retrieved {len(nodes)} nodes and {len(edges)} edges for {node_type.__name__} in {retrieval_time:.2f} seconds"
            )

            return nodes, edges

        except Exception as e:
            logger.error(f"Error during nodeset subgraph retrieval: {e!s}")
            raise

    async def get_filtered_graph_data(self, attribute_filters, *, include_edges: bool = True):
        """
        Fetch nodes and edges filtered by specific attribute criteria.

        Parameters:
        -----------

            - attribute_filters: A list of dictionaries representing attributes and associated
              values for filtering.

        Returns:
        --------

            A tuple containing filtered nodes and edges based on the specified criteria.
        """
        where_clauses = []
        for attribute, values in attribute_filters[0].items():
            values_str = ", ".join(
                f"'{value}'" if isinstance(value, str) else str(value) for value in values
            )
            where_clauses.append(f"n.{attribute} IN [{values_str}]")

        where_clause = " AND ".join(where_clauses)

        query_nodes = f"""
        MATCH (n)
        WHERE {where_clause}
        RETURN n.id AS id, labels(n) AS labels, properties(n) AS properties
        """
        result_nodes = await self.query(query_nodes)

        nodes = [
            (
                record["id"],
                _strip_provenance(record["properties"]),
            )
            for record in result_nodes
        ]

        if not include_edges:
            return nodes, []

        query_edges = f"""
        MATCH (n)-[r]->(m)
        WHERE {where_clause} AND {where_clause.replace("n.", "m.")}
        RETURN n.id AS source, m.id AS target, TYPE(r) AS type, properties(r) AS properties
        """
        result_edges = await self.query(query_edges)

        edges = []
        for record in result_edges:
            properties = _strip_provenance(record["properties"] or {})
            edges.append(
                (
                    properties.get("source_node_id", record["source"]),
                    properties.get("target_node_id", record["target"]),
                    record["type"],
                    properties,
                )
            )

        return (nodes, edges)

    async def graph_exists(self, graph_name="myGraph"):
        """
        Check if a graph with a given name exists in the database.

        Parameters:
        -----------

            - graph_name: The name of the graph to check for existence, defaults to 'myGraph'.
              (default 'myGraph')

        Returns:
        --------

            True if the graph exists, otherwise False.
        """
        query = "CALL gds.graph.list() YIELD graphName RETURN collect(graphName) AS graphNames;"
        result = await self.query(query)
        graph_names = result[0]["graphNames"] if result else []
        return graph_name in graph_names

    async def get_node_labels(self):
        """
        Fetch all node labels from the database and return them.

        Returns:
        --------

            A list of node labels.
        """
        node_labels_query = "CALL db.labels()"
        node_labels_result = await self.query(node_labels_query)
        node_labels = [record["label"] for record in node_labels_result]

        return node_labels

    async def get_relationship_labels_string(self):
        """
        Fetch all relationship types from the database and return them as a formatted string.

        Returns:
        --------

            A formatted string of relationship types.
        """
        relationship_types_query = "CALL db.relationshipTypes() YIELD relationshipType RETURN collect(relationshipType) AS relationships;"
        relationship_types_result = await self.query(relationship_types_query)
        relationship_types = (
            relationship_types_result[0]["relationships"] if relationship_types_result else []
        )

        if not relationship_types:
            raise ValueError("No relationship types found in the database.")

        relationship_types_undirected_str = (
            "{"
            + ", ".join(f"{rel}" + ": {orientation: 'UNDIRECTED'}" for rel in relationship_types)
            + "}"
        )
        return relationship_types_undirected_str

    async def project_entire_graph(self, graph_name="myGraph"):
        """
        Project all node labels and relationship types into an in-memory graph using GDS.

        Parameters:
        -----------

            - graph_name: The name of the graph to project, defaults to 'myGraph'. (default
              'myGraph')
        """
        if await self.graph_exists(graph_name):
            return

        # Exclude the GraphMetadata marker label so its (edge-less) node is not
        # projected as a spurious isolated component in the GDS metrics.
        node_labels = [label for label in await self.get_node_labels() if label != "GraphMetadata"]
        relationship_types_undirected_str = await self.get_relationship_labels_string()

        query = f"""
        CALL gds.graph.project(
            '{graph_name}',
            ['{"', '".join(node_labels)}'],
            {relationship_types_undirected_str}
        ) YIELD graphName;
        """

        await self.query(query)

    async def drop_graph(self, graph_name="myGraph"):
        """
        Drop an existing graph from the database based on its name.

        Parameters:
        -----------

            - graph_name: The name of the graph to drop, defaults to 'myGraph'. (default
              'myGraph')
        """
        if await self.graph_exists(graph_name):
            drop_query = f"CALL gds.graph.drop('{graph_name}');"
            await self.query(drop_query)

    async def get_graph_counts(self) -> tuple[int, int]:
        """
        Count nodes and edges with aggregation queries.

        Counting in Cypher keeps memory constant; collecting the nodes or edges to take
        len() of them builds the whole graph inside one transaction and exhausts the
        transaction memory pool on large graphs (#4832).

        Returns:
        --------

            A ``(num_nodes, num_edges)`` tuple.
        """
        node_count = await self.query(f"MATCH (n:`{BASE_LABEL}`) RETURN count(n) AS count")
        edge_count = await self.query(
            f"MATCH (n:`{BASE_LABEL}`)-[r]->(m:`{BASE_LABEL}`) RETURN count(r) AS count"
        )
        num_nodes = node_count[0]["count"] if node_count else 0
        num_edges = edge_count[0]["count"] if edge_count else 0
        return num_nodes, num_edges

    async def get_graph_metrics(self, include_optional=False):
        """
        Retrieve metrics related to the graph such as number of nodes, edges, and connected
        components.

        Parameters:
        -----------

            - include_optional: Specify whether to include optional metrics; defaults to False.
              (default False)

        Returns:
        --------

            A dictionary containing graph metrics, both mandatory and optional based on the
            input flag.
        """

        num_nodes, num_edges = await self.get_graph_counts()
        graph_name = "myGraph"
        await self.drop_graph(graph_name)
        await self.project_entire_graph(graph_name)

        mandatory_metrics = {
            "num_nodes": num_nodes,
            "num_edges": num_edges,
            "mean_degree": (2 * num_edges) / num_nodes if num_nodes != 0 else None,
            "edge_density": num_edges / (num_nodes * (num_nodes - 1)) if num_nodes > 1 else 0,
            "num_connected_components": await get_num_connected_components(self, graph_name),
            "sizes_of_connected_components": await get_size_of_connected_components(
                self, graph_name
            ),
        }

        if include_optional:
            shortest_path_lengths = await get_shortest_path_lengths(self, graph_name)
            optional_metrics = {
                "num_selfloops": await count_self_loops(self),
                "diameter": max(shortest_path_lengths) if shortest_path_lengths else -1,
                "avg_shortest_path_length": sum(shortest_path_lengths) / len(shortest_path_lengths)
                if shortest_path_lengths
                else -1,
                "avg_clustering": await get_avg_clustering(self, graph_name),
            }
        else:
            optional_metrics = {
                "num_selfloops": -1,
                "diameter": -1,
                "avg_shortest_path_length": -1,
                "avg_clustering": -1,
            }

        return mandatory_metrics | optional_metrics

    async def get_document_subgraph(self, data_id: str):
        """
        Retrieve a subgraph related to a document identified by its content hash, including
        related entities and chunks.

        Parameters:
        -----------

            - content_hash (str): The hash identifying the document whose subgraph should be
              retrieved.

        Returns:
        --------

            The subgraph data as a dictionary, or None if not found.
        """
        query = """
        MATCH (doc)
        WHERE (doc:TextDocument OR doc:PdfDocument OR doc:UnstructuredDocument OR doc:AudioDocument or doc:ImageDocument)
        AND doc.id = $data_id

        OPTIONAL MATCH (doc)<-[:is_part_of]-(chunk:DocumentChunk)
        OPTIONAL MATCH (chunk)-[:contains]->(entity:Entity)
        WHERE NOT EXISTS {
            MATCH (entity)<-[:contains]-(otherChunk:DocumentChunk)-[:is_part_of]->(otherDoc)
            WHERE (otherDoc:TextDocument OR otherDoc:PdfDocument OR otherDoc:UnstructuredDocument OR otherDoc:AudioDocument or otherDoc:ImageDocument)
            AND otherDoc.id <> doc.id
        }
        OPTIONAL MATCH (chunk)<-[:made_from]-(made_node:TextSummary)
        OPTIONAL MATCH (entity)-[:is_a]->(type:EntityType)
        WHERE NOT EXISTS {
            MATCH (type)<-[:is_a]-(otherEntity:Entity)<-[:contains]-(otherChunk:DocumentChunk)-[:is_part_of]->(otherDoc)
            WHERE (otherDoc:TextDocument OR otherDoc:PdfDocument OR otherDoc:UnstructuredDocument OR otherDoc:AudioDocument or otherDoc:ImageDocument)
            AND otherDoc.id <> doc.id
        }

        RETURN
            collect(DISTINCT doc) as document,
            collect(DISTINCT chunk) as chunks,
            collect(DISTINCT entity) as orphan_entities,
            collect(DISTINCT made_node) as made_from_nodes,
            collect(DISTINCT type) as orphan_types
        """
        result = await self.query(query, {"data_id": data_id})
        return result[0] if result else None

    async def get_degree_one_nodes(self, node_type: str):
        """
        Fetch nodes of a specified type that have exactly one connection.

        Parameters:
        -----------

            - node_type (str): The type of nodes to retrieve, must be 'Entity' or 'EntityType'.

        Returns:
        --------

            A list of nodes with exactly one connection of the specified type.
        """
        if not node_type or node_type not in ["Entity", "EntityType"]:
            raise ValueError("node_type must be either 'Entity' or 'EntityType'")

        query = f"""
        MATCH (n:{node_type})
        WHERE COUNT {{ MATCH (n)--() }} = 1
        RETURN n
        """
        result = await self.query(query)
        return [record["n"] for record in result] if result else []

    async def get_timestamps_in_range(
        self, start: int | None, end: int | None
    ) -> list[dict[str, Any]]:
        """Timestamp nodes whose ``[time_at, time_until)`` overlaps ``[start, end)``."""
        conditions = ["n.type = 'Timestamp'"]
        params: dict[str, Any] = {}
        if end is not None:
            conditions.append("n.time_at < $window_end")
            params["window_end"] = int(end)
        if start is not None:
            conditions.append("coalesce(n.time_until, n.time_at + 1000) > $window_start")
            params["window_start"] = int(start)
        cypher = f"""
        MATCH (n:`{BASE_LABEL}`)
        WHERE {" AND ".join(conditions)}
        RETURN n.id AS id, n.timestamp_str AS timestamp_str, n.time_at AS time_at,
               coalesce(n.time_until, n.time_at + 1000) AS time_until
        ORDER BY time_at, id
        """
        rows = await self.query(cypher, params)
        return [
            {
                "id": row["id"],
                "type": "Timestamp",
                "timestamp_str": row["timestamp_str"],
                "time_at": row["time_at"],
                "time_until": row["time_until"],
            }
            for row in rows
        ]

    async def get_temporal_anchors(
        self,
        chunk_ids,
        entity_ids,
        start: int | None,
        end: int | None,
    ) -> dict[str, set[str]]:
        """Candidates attached to a Timestamp overlapping ``[start, end)``: directly,
        or (for chunks) through an entity they ``contains``. See the interface."""
        chunk_list = sorted({str(node_id) for node_id in chunk_ids})
        entity_list = sorted({str(node_id) for node_id in entity_ids})
        if not chunk_list and not entity_list:
            return temporal_anchors_from_rows([], [], [])
        conditions = ["t.type = 'Timestamp'"]
        params: dict[str, Any] = {}
        if end is not None:
            conditions.append("t.time_at < $window_end")
            params["window_end"] = int(end)
        if start is not None:
            conditions.append("coalesce(t.time_until, t.time_at + 1000) > $window_start")
            params["window_start"] = int(start)
        where = " AND ".join(conditions)
        direct_rows = await self.query(
            f"""
            MATCH (c:`{BASE_LABEL}`)-[]->(t:`{BASE_LABEL}`)
            WHERE c.id IN $candidate_ids AND {where}
            RETURN DISTINCT c.id AS candidate_id, t.id AS timestamp_id
            """,
            {**params, "candidate_ids": chunk_list + entity_list},
        )
        via_rows = []
        if chunk_list:
            via_rows = await self.query(
                f"""
                MATCH (c:`{BASE_LABEL}`)-[:contains]->(e:`{BASE_LABEL}`)-[]->(t:`{BASE_LABEL}`)
                WHERE c.id IN $chunk_ids AND e.type = 'Entity' AND {where}
                RETURN DISTINCT c.id AS chunk_id, e.id AS entity_id, t.id AS timestamp_id
                """,
                {**params, "chunk_ids": chunk_list},
            )
        return temporal_anchors_from_rows(
            [(row["candidate_id"], row["timestamp_id"]) for row in direct_rows],
            [(row["chunk_id"], row["entity_id"], row["timestamp_id"]) for row in via_rows],
            chunk_list,
        )

    async def get_triplets_batch(self, offset: int, limit: int) -> list[dict[str, Any]]:
        """
        Retrieve a batch of triplets (start_node, relationship, end_node) from the graph.

        Parameters:
        -----------
            - offset (int): Number of triplets to skip before returning results.
            - limit (int): Maximum number of triplets to return.

        Returns:
        --------
            - list[dict[str, Any]]: A list of triplets.
        """
        query = f"""
        MATCH (start_node:`{BASE_LABEL}`)-[relationship]->(end_node:`{BASE_LABEL}`)
        WITH start_node, relationship, end_node
        ORDER BY start_node.id, end_node.id, type(relationship)
        SKIP $offset LIMIT $limit
        RETURN start_node, properties(relationship) AS relationship_properties, end_node
        """
        results = await self.query(query, {"offset": offset, "limit": limit})

        return results
