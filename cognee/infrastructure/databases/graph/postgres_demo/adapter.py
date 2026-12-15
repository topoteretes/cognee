"""Postgres graph adapter using the ``kg_*`` tables (see ``tables``) over SQLAlchemy + asyncpg.

DEMO: Using Postgres as a graph store is currently a demo feature and is not
production-ready. Use it to demo keeping relational metadata, PGVector, and graph
state in a single Postgres service, but rely on a graph-native backend such as Kuzu or Neo4j
for production workloads.

Interested in further development or production use of Postgres as a graph database? Write to
us at social@cognee.ai to explore the options.
"""

import asyncio
import json
from collections.abc import AsyncIterator, Hashable, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, NamedTuple
from uuid import UUID

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from cognee.infrastructure.databases.exceptions import PostgresGraphPreviousLayoutError
from cognee.infrastructure.databases.graph import rebuilt_properties
from cognee.infrastructure.databases.graph.bounded_neighborhood import (
    DEFAULT_NEIGHBORHOOD_CHUNK_SIZE,
    unique_node_ids,
    validate_bounded_neighborhood_args,
)
from cognee.infrastructure.databases.graph.graph_db_interface import (
    GraphDBInterface,
    temporal_anchors_from_rows,
)
from cognee.infrastructure.databases.postgres.graph_helpers import (
    lock_graph_writes,
    provenance_fields,
    python_whitespace,
    resolve_engine_args,
)
from cognee.infrastructure.databases.provenance import (
    EdgeDeleteData,
    EdgeIdentity,
    NodeDeleteData,
)
from cognee.infrastructure.databases.provenance.source_ref_state import coerce_run_uuid
from cognee.infrastructure.databases.provenance.source_refs import (
    make_chunk_source_ref_key,
    make_source_ref_key,
    parse_source_ref_key,
)
from cognee.infrastructure.databases.relational import get_relational_config
from cognee.infrastructure.engine import DataPoint
from cognee.modules.engine.utils import generate_edge_object_id
from cognee.modules.storage.utils import JSONEncoder
from cognee.shared.logging_utils import get_logger

from .tables import _meta

logger = get_logger(__name__)

# ``graph_node`` is the previous layout's node table. ``kg_current_layout`` (no columns,
# no rows) marks a schema whose graph is in the current layout: ``initialize`` creates
# it where it finds no ``graph_node``, and the conversion creates it as it drops the
# previous tables. A process of an older release creates its tables again when it opens
# the dataset; with the mark there, those are known not to hold the dataset's graph.
_LAYOUT_TABLES = text("""
    SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname = current_schema() AND c.relname IN ('graph_node', 'kg_current_layout')
""")
_MARK_CURRENT_LAYOUT = text("CREATE TABLE IF NOT EXISTS kg_current_layout ()")


async def _require_schema(connection: AsyncConnection, schema: str) -> None:
    """Refuse a dataset schema that does not exist: its dataset handler creates it."""
    current = (await connection.execute(text("SELECT current_schema()"))).scalar()
    if current != schema:
        raise RuntimeError(
            f"The dataset schema {schema!r} does not exist in this database; "
            "its dataset handler creates it."
        )


class NodeType(NamedTuple):
    """One ``kg_node_type`` row: a node class as it was written, with its text field
    and its constant defaults."""

    id: int
    name: str
    text_field: str | None
    defaults: dict


# What a ``kg_node_type`` row is found by: the class name, its text field and the
# names of its defaulted fields.
ClassKey = tuple[str, str | None, frozenset[str]]


def class_key(name: str, text_field: str | None, defaults: dict) -> ClassKey:
    """The key of the class row a node is kept under.

    A node is rebuilt from its row's defaults, so its row must default exactly the
    fields the node was written with: a row with one more would give the node a
    property it never had. Nodes of one class name written with other fields (a
    changed class, another class of that name, a plain ``(id, properties)`` pair)
    therefore get rows of their own. The default values are not part of the key: a
    value that differs from its row's default is kept with the node.
    """
    return name, text_field, frozenset(defaults)


class NodeRecord(NamedTuple):
    """A stored node: its ``kg_node`` id, its class, the properties it was written with,
    and the node as the graph interface returns it."""

    id: int
    type: NodeType
    properties: dict
    node: dict


# The columns ``_node_record`` reads, for a ``kg_node`` aliased ``n`` joined to
# ``kg_stamp`` aliased ``s``.
NODE_COLUMNS = "n.id, n.uid, n.type, n.text, n.props, n.created_at, n.updated_at, s.stamps"
NODE_FROM = "kg_node n LEFT JOIN kg_stamp s ON s.id = n.stamp"


_SELECT_TYPES = text("SELECT id, name, text_field, defaults FROM kg_node_type")
_INSERT_TYPES = text("""
    INSERT INTO kg_node_type (name, text_field, defaults)
    VALUES (:name, :text_field, :defaults)
""").bindparams(bindparam("defaults", type_=JSONB))


def decode_json(value: Any) -> Any:
    """A JSONB value as Python: asyncpg hands jsonb columns over as text."""
    return json.loads(value) if isinstance(value, str) else value


# One branch of ``nearest_neighbors``' statement: a node's neighbours of one type, over
# its incoming and its outgoing edges, nearest the query vector first and cut to the
# limit. The edges subquery is written into every branch (a WITH clause shared by the
# branches is stored first, which was four times slower). Only nodes of the scored type
# reach the cast to uuid, so a neighbour of another type with an id that is no uuid
# cannot fail it. DISTINCT: a neighbour joined to the node by several edges is scored
# once per edge, and must take one place of the limit, not one per edge. The table and
# the cast type come from the vector adapter, never from a caller.
#
# OFFSET 0 keeps the join in a subquery that is planned before the limit is seen, so
# each neighbour is looked up by its id. With the limit directly on the join, Postgres
# can instead sort a whole vector table by distance and check every row against the
# node's neighbours. Measured for one statement, with the same rows returned: 522 ms
# without it and 285 ms with it on a hub with 19,000 chunk neighbours, 14.1 s and 1.9 s
# on a hub with 1 million relations (past ``_BOUNDED_READ_TIMEOUT_MS`` on a slower
# machine). The tables of a test are too small for the other plan, so no test holds
# this in place.
_NEAREST_NEIGHBORS_BRANCH = """
    (SELECT DISTINCT uid, distance FROM (
        SELECT n.uid, v.vector <=> CAST(:q{index} AS {cast_type}) AS distance
        FROM (
            SELECT e.source_id AS id FROM kg_edge e WHERE e.target_id = :node
            UNION ALL
            SELECT e.target_id FROM kg_edge e WHERE e.source_id = :node
        ) nb
        JOIN kg_node n ON n.id = nb.id AND n.type = ANY(:types{index})
        JOIN {table} v ON v.id = n.uid::uuid
        OFFSET 0
    ) near
    ORDER BY distance
    LIMIT :limit)
"""


def uid_list(ids: Iterable[Any]) -> list[str]:
    """The node ids as the adapter keeps them, in order and without repeats."""
    return list(dict.fromkeys(rebuilt_properties.node_key(value) for value in ids))


# Graph reads. They take no lock, select rows by integer id and return nodes and
# edges by uuid, rebuilt with ``rebuilt_properties``: a node as
# ``{"id", "name", "type", **properties}``, an edge as
# ``(source_id, target_id, relationship_name, properties)``.


def property_sql(key: str) -> str:
    """SQL for one property of a node ``n`` of class ``t`` (``kg_node_type``), as text.

    ``key`` is a SQL string: a literal or a bind parameter. The value comes from the
    text column, the stored properties or the class default, wherever the write put it:
    the text column holds the text field only when its value is a string.

    The write times and the source stamps are kept in columns of their own; a
    property whose name is known is read with ``named_property_sql``.
    """
    return (
        f"(CASE WHEN t.text_field = {key} AND n.text IS NOT NULL THEN n.text "
        f"WHEN n.props ? {key} THEN n.props->>{key} ELSE t.defaults->>{key} END)"
    )


def named_property_sql(name: str, key: str) -> str:
    """``property_sql`` for the property ``name``, wherever the write put it.

    ``key`` is the SQL for ``name``. A write time that is an integer is in its column,
    and the stamps of a stamped node are one ``kg_stamp`` row (``split_node``); what is
    read here is what ``stored_properties`` rebuilds.
    """
    stored = property_sql(key)
    if name in rebuilt_properties.WRITE_TIMES:
        return f"COALESCE(n.{name}::text, {stored})"
    if name in rebuilt_properties.SOURCE_STAMPS:
        position = rebuilt_properties.SOURCE_STAMPS.index(name)
        return (
            f"(CASE WHEN n.stamp IS NULL THEN {stored} ELSE "
            f"(SELECT s.stamps->>{position} FROM kg_stamp s WHERE s.id = n.stamp) END)"
        )
    return stored


def graph_node(record: NodeRecord) -> tuple[str, dict]:
    """A node as ``get_graph_data`` returns it: ``(id, {"name", "type", ...})``."""
    node = dict(record.node)
    return node.pop("id"), node


_EDGE_COLUMNS = "e.source_id, e.target_id, e.relationship_name, e.props, e.updated_at, e.rebuilt"
# A node's ``belongs_to_set`` as JSON: its own, or its class's default when the node
# was written with that value (which is then not kept with the node).
_BELONGS_TO_SET = (
    "(CASE WHEN n.props ? 'belongs_to_set' THEN n.props->'belongs_to_set' "
    "ELSE t.defaults->'belongs_to_set' END)"
)
_NAME = property_sql("'name'")
_TIMESTAMP_STR = property_sql("'timestamp_str'")
_TIMESTAMP_START = "((" + property_sql("'time_at'") + ")::bigint)"
_TIMESTAMP_END = (
    "COALESCE((" + property_sql("'time_until'") + f")::bigint, {_TIMESTAMP_START} + 1000)"
)

# One hop of the bounded traversal, over ``kg_node`` ids. Each frontier node is read
# for at most :max_nodes incident edges, and new neighbours come back round robin:
# every frontier node's first neighbour, then every second one, so one hub cannot
# take the budget. Reached ids are dropped by the caller.
_BOUNDED_HOP = text("""
    SELECT candidate.neighbor_id
      FROM unnest(CAST(:frontier AS int8[])) WITH ORDINALITY AS frontier(id, position)
     CROSS JOIN LATERAL (
           SELECT incident.neighbor_id, row_number() OVER () AS fan_out_rank
             FROM (
                   SELECT target_id AS neighbor_id FROM kg_edge WHERE source_id = frontier.id
                    UNION ALL
                   SELECT source_id FROM kg_edge WHERE target_id = frontier.id
                    LIMIT :max_nodes
                  ) incident
           ) candidate
     GROUP BY candidate.neighbor_id
     ORDER BY min(candidate.fan_out_rank), min(frontier.position), candidate.neighbor_id
     LIMIT :max_nodes
""")

# The edges a chunk completes: one end in :chunk and the other in :emitted, the
# members sent so far (the chunk's own members are among them).
_CHUNK_EDGES = text(f"""
    SELECT {_EDGE_COLUMNS} FROM kg_edge e
     WHERE (e.source_id = ANY(:chunk) AND e.target_id = ANY(:emitted))
        OR (e.target_id = ANY(:chunk) AND e.source_id = ANY(:emitted))
""")

# Bound the degree aggregate to twice this many endpoint rows from one edge sample.
_SEED_SAMPLE_ROWS = 200_000
# Caps one query of a graph view, so a pathological read fails instead of holding a
# pooled connection until the pool times out.
_BOUNDED_READ_TIMEOUT_MS = 15_000

_ALLOWED_FILTER_ATTRS = {"id", "name", "type"}


def _component_sizes(node_ids: list[int], edge_pairs: list[tuple[int, int]]) -> list[int]:
    """The sizes of undirected connected components, largest first."""
    neighbors: dict[int, set[int]] = {node_id: set() for node_id in node_ids}
    for source_id, target_id in edge_pairs:
        neighbors.setdefault(source_id, set()).add(target_id)
        neighbors.setdefault(target_id, set()).add(source_id)
    unseen = set(node_ids)
    sizes = []
    while unseen:
        pending = [unseen.pop()]
        size = 0
        while pending:
            node_id = pending.pop()
            size += 1
            new_neighbors = neighbors.get(node_id, set()) & unseen
            unseen.difference_update(new_neighbors)
            pending.extend(new_neighbors)
        sizes.append(size)
    return sorted(sizes, reverse=True)


# Node and edge writes. Every write is one transaction under the graph write lock
# (``_write_session``), so one writer at a time writes a graph. Inside it a write reads what is stored of
# its nodes, decides what changes, and writes only that.
#
# A stored node is rewritten only when the incoming one differs from it in something
# other than its write times, its source stamps and, for an ``Entity``, its
# ``description`` and ``relations``: a node many documents share keeps the stamps and
# the description it was first written with. An empty stored description (missing,
# null or ``""``) is still replaced by a real one. A rewrite stores the incoming node
# whole. ``replace=True`` skips the comparison, for callers that change such a
# property on purpose (an edited or merged description).
#
# The source refs given with a write are written in its transaction: one key for every
# row, or each row's own key (``supports_per_row_source_refs``), so no node or edge is
# ever stored without its owner.

SourceRefKeys = str | Mapping[Any, str] | None


def ref_pairs(
    source_ref_key: SourceRefKeys, row_ids: dict[Hashable, int], normalize
) -> list[tuple[int, str]]:
    """(row id, ref key) of the written rows: one key for every row, or each row's own.

    A mapping's keys are row keys as the caller has them; ``normalize`` turns one into
    the adapter's key of ``row_ids``. A written row the mapping does not name is refused.
    """
    if source_ref_key is None:
        return []
    if isinstance(source_ref_key, str):
        return [(row_id, source_ref_key) for row_id in row_ids.values()]
    keys = {normalize(row): key for row, key in source_ref_key.items()}
    unnamed = [row for row in row_ids if row not in keys]
    if unnamed:
        raise ValueError(f"No source ref key was given for {unnamed[:10]}")
    return [(row_id, keys[row]) for row, row_id in row_ids.items()]


# Properties ``improve()`` learns on an element that a DataPoint only ever carries
# the default of: a write of an element that is already stored keeps the stored
# values, the way LadybugAdapter's ``_with_learned`` keeps them.
LEARNED_NODE_PROPERTIES = ("feedback_weight", "truth_alignment", "truth_epoch")
LEARNED_EDGE_PROPERTIES = ("feedback_weight",)


def _edge_row_key(edge: tuple) -> tuple[str, str, Any]:
    """An edge's (source, target, relationship) as the adapter keys it."""
    source_id, target_id, relationship_name = edge
    return (
        rebuilt_properties.node_key(source_id),
        rebuilt_properties.node_key(target_id),
        rebuilt_properties.to_json(str(relationship_name)),
    )


@dataclass
class _Incoming:
    """A node to write, before its class's stored defaults are applied."""

    properties: dict
    type_name: str
    text_field: str | None
    defaults: dict

    @property
    def class_key(self) -> ClassKey:
        return class_key(self.type_name, self.text_field, self.defaults)


def _prepare_nodes(nodes: list) -> dict[str, _Incoming]:
    """The nodes of one write by id, the last of a repeated id winning.

    A node's defaults are those of the fields it carries: a default of a field it
    was written without would be rebuilt on read as a property it never had.
    """
    prepared: dict[str, _Incoming] = {}
    for node in nodes:
        properties = rebuilt_properties.node_properties(node)
        uid = rebuilt_properties.node_key(properties.get("id"))
        defaults = rebuilt_properties.class_defaults(node)
        prepared[uid] = _Incoming(
            properties=properties,
            type_name=str(properties.get("type", "")),
            text_field=rebuilt_properties.text_field_of(properties),
            defaults={key: value for key, value in defaults.items() if key in properties},
        )
    return prepared


def _is_empty_description(value: Any) -> bool:
    return value is None or value == ""


@dataclass
class _NodePlan:
    """What one write does to one node."""

    uid: str
    row: rebuilt_properties.StoredNode
    node_type: NodeType
    record: NodeRecord | None
    rewrite: bool


_INSERT_NODES = text("""
    INSERT INTO kg_node (uid, type, text, props, stamp, created_at, updated_at)
    SELECT u, t, x, CAST(p AS jsonb), s, c, m
    FROM unnest(
        CAST(:uids AS text[]), CAST(:types AS int4[]), CAST(:texts AS text[]),
        CAST(:props AS text[]), CAST(:stamps AS int4[]), CAST(:created AS int8[]),
        CAST(:updated AS int8[])
    ) AS w(u, t, x, p, s, c, m)
    RETURNING id, uid
""")
_UPDATE_NODES = text("""
    UPDATE kg_node n SET
        type = w.t, text = w.x, props = CAST(w.p AS jsonb), stamp = w.s,
        created_at = w.c, updated_at = w.m
    FROM unnest(
        CAST(:ids AS int8[]), CAST(:types AS int4[]), CAST(:texts AS text[]),
        CAST(:props AS text[]), CAST(:stamps AS int4[]), CAST(:created AS int8[]),
        CAST(:updated AS int8[])
    ) AS w(id, t, x, p, s, c, m)
    WHERE n.id = w.id
""")
# The ids of the given stamp arrays, inserting the new ones. Only one write runs at a
# time, so a stamp is either inserted here (and returned by the insert) or found.
_STAMP_IDS = text("""
    WITH wanted AS (
        SELECT DISTINCT CAST(s AS jsonb) AS stamps FROM unnest(CAST(:stamps AS text[])) AS s
    ), inserted AS (
        INSERT INTO kg_stamp (stamps) SELECT stamps FROM wanted
        ON CONFLICT (stamps) DO NOTHING RETURNING id, stamps
    )
    SELECT id, stamps FROM inserted
    UNION ALL
    SELECT k.id, k.stamps FROM kg_stamp k JOIN wanted w ON k.stamps = w.stamps
""")


def _insert_refs(table: str, row_column: str):
    """One statement that attaches each (row, source) pair, inserting the source rows
    and the run row that are new; a ref a row already has keeps its run. As for stamps,
    a source or run row is either inserted here or found. New source rows are numbered
    in the order their keys first come, so a node's refs read back in the order given."""
    return text(f"""
        WITH pairs AS (
            SELECT * FROM unnest(
                CAST(:rows AS int8[]), CAST(:datasets AS uuid[]),
                CAST(:documents AS uuid[]), CAST(:chunks AS uuid[])
            ) WITH ORDINALITY AS w(row_id, d, x, c, ord)
        ), keys AS (
            SELECT d, x, c, min(ord) AS ord FROM pairs GROUP BY d, x, c
        ), inserted_sources AS (
            INSERT INTO kg_source (dataset_id, data_id, chunk_id)
            SELECT d, x, c FROM keys ORDER BY ord
            ON CONFLICT DO NOTHING RETURNING id, dataset_id, data_id, chunk_id
        ), sources AS (
            SELECT id, dataset_id, data_id, chunk_id FROM inserted_sources
            UNION ALL
            SELECT s.id, s.dataset_id, s.data_id, s.chunk_id FROM keys
            JOIN kg_source s
              ON s.dataset_id = keys.d AND s.data_id = keys.x
             AND s.chunk_id IS NOT DISTINCT FROM keys.c
        ), inserted_run AS (
            INSERT INTO kg_run (pipeline_run_id)
            SELECT CAST(:run AS uuid) WHERE CAST(:run AS uuid) IS NOT NULL
            ON CONFLICT DO NOTHING RETURNING id
        ), run AS (
            SELECT id FROM inserted_run
            UNION ALL
            SELECT id FROM kg_run WHERE pipeline_run_id = CAST(:run AS uuid)
        )
        INSERT INTO {table} ({row_column}, source, run)
        SELECT DISTINCT pairs.row_id, sources.id, (SELECT id FROM run)
        FROM pairs JOIN sources
          ON sources.dataset_id = pairs.d AND sources.data_id = pairs.x
         AND sources.chunk_id IS NOT DISTINCT FROM pairs.c
        ON CONFLICT DO NOTHING
    """)


_INSERT_NODE_REFS = _insert_refs("kg_node_ref", "node_id")
_INSERT_EDGE_REFS = _insert_refs("kg_edge_ref", "edge_id")
# Writes the edges and returns the id of every one of them: the inserted and rewritten
# ones from the insert, the ones left as they were from the rows stored before it.
_UPSERT_EDGES = text("""
    WITH w AS (
        SELECT * FROM unnest(
            CAST(:sources AS int8[]), CAST(:targets AS int8[]), CAST(:names AS text[]),
            CAST(:props AS text[]), CAST(:updated AS timestamptz[]), CAST(:rebuilt AS int2[])
        ) AS w(s, t, r, p, m, b)
    ), written AS (
        INSERT INTO kg_edge (source_id, target_id, relationship_name, props, updated_at, rebuilt)
        SELECT s, t, r, CAST(p AS jsonb), m, b FROM w
        ON CONFLICT (source_id, target_id, relationship_name) DO UPDATE
            SET props = EXCLUDED.props, updated_at = EXCLUDED.updated_at,
                rebuilt = EXCLUDED.rebuilt
            WHERE (kg_edge.props, kg_edge.rebuilt)
                  IS DISTINCT FROM (EXCLUDED.props, EXCLUDED.rebuilt)
        RETURNING id, source_id, target_id, relationship_name
    )
    SELECT id, source_id AS source, target_id AS target, relationship_name AS name FROM written
    UNION
    SELECT e.id, e.source_id, e.target_id, e.relationship_name
    FROM w JOIN kg_edge e ON e.source_id = w.s AND e.target_id = w.t AND e.relationship_name = w.r
""")
_SELECT_EDGE_IDS = text("""
    SELECT e.id, w.s AS source, w.t AS target, w.r AS name FROM unnest(
        CAST(:sources AS int8[]), CAST(:targets AS int8[]), CAST(:names AS text[])
    ) AS w(s, t, r)
    JOIN kg_edge e ON e.source_id = w.s AND e.target_id = w.t AND e.relationship_name = w.r
""")
_SELECT_EDGE_PROPS = text("""
    SELECT w.s AS source, w.t AS target, w.r AS name, e.props FROM unnest(
        CAST(:sources AS int8[]), CAST(:targets AS int8[]), CAST(:names AS text[])
    ) AS w(s, t, r)
    JOIN kg_edge e ON e.source_id = w.s AND e.target_id = w.t AND e.relationship_name = w.r
""")
# The source, run and stamp rows that nothing uses any more, among the given ones.
_DELETE_UNUSED_SOURCES = text("""
    DELETE FROM kg_source s WHERE s.id = ANY(:sources)
      AND NOT EXISTS (SELECT 1 FROM kg_node_ref r WHERE r.source = s.id)
      AND NOT EXISTS (SELECT 1 FROM kg_edge_ref r WHERE r.source = s.id)
""")
_DELETE_UNUSED_RUNS = text("""
    DELETE FROM kg_run run WHERE run.id = ANY(:runs)
      AND NOT EXISTS (SELECT 1 FROM kg_node_ref r WHERE r.run = run.id)
      AND NOT EXISTS (SELECT 1 FROM kg_edge_ref r WHERE r.run = run.id)
""")
_DELETE_UNUSED_STAMPS = text("""
    DELETE FROM kg_stamp s WHERE s.id = ANY(:stamps)
      AND NOT EXISTS (SELECT 1 FROM kg_node n WHERE n.stamp = s.id)
""")


def _json_text(value: dict | None) -> str | None:
    return None if value is None else json.dumps(value)


# Graph provenance: which source refs own a node or an edge. A ref is one row of three integers (node or edge, ``kg_source``, ``kg_run``); a key
# is rebuilt from its ``kg_source`` row. A ref a node or edge already has keeps the
# run that first attached it, so rolling back a run removes only the refs it added.

_SOURCE_COLUMNS = "s.dataset_id, s.data_id, s.chunk_id, run.pipeline_run_id"
_NODE_REFS = f"""
    SELECT n.uid, {_SOURCE_COLUMNS}
    FROM kg_node_ref r JOIN kg_node n ON n.id = r.node_id
    JOIN kg_source s ON s.id = r.source LEFT JOIN kg_run run ON run.id = r.run
    WHERE {{where}} ORDER BY r.node_id, s.id
"""
_EDGE_REFS = f"""
    SELECT su.uid AS source_uid, tu.uid AS target_uid, e.relationship_name, {_SOURCE_COLUMNS}
    FROM kg_edge_ref r JOIN kg_edge e ON e.id = r.edge_id
    JOIN kg_node su ON su.id = e.source_id JOIN kg_node tu ON tu.id = e.target_id
    JOIN kg_source s ON s.id = r.source LEFT JOIN kg_run run ON run.id = r.run
    WHERE {{where}} ORDER BY r.edge_id, s.id
"""
_BY_SOURCE = (
    "s.dataset_id = :dataset AND s.data_id = :document AND s.chunk_id IS NOT DISTINCT FROM :chunk"
)
_BY_DATASET = "s.dataset_id = :dataset"
_BY_DOCUMENT = "s.dataset_id = :dataset AND s.data_id = :document"
_BY_RUN = "run.pipeline_run_id = :run"

# The name of an edge's target ``tn`` of class ``tt``, as ``interface_node`` gives it.
_NAME_OF_TARGET = (
    "COALESCE(CASE WHEN tt.text_field = 'name' THEN tn.text WHEN tn.props ? 'name' "
    "THEN tn.props->>'name' ELSE tt.defaults->>'name' END, '')"
)

# Ids of the source rows of given keys, without creating any.
_EXISTING_SOURCES = text("""
    SELECT s.id FROM unnest(
        CAST(:datasets AS uuid[]), CAST(:documents AS uuid[]), CAST(:chunks AS uuid[])
    ) AS w(d, x, c)
    JOIN kg_source s
      ON s.dataset_id = w.d AND s.data_id = w.x AND s.chunk_id IS NOT DISTINCT FROM w.c
""")


def _key(row) -> str:
    """The source ref key of a ``kg_source`` row."""
    if row.chunk_id is None:
        return make_source_ref_key(row.dataset_id, row.data_id)
    return make_chunk_source_ref_key(row.dataset_id, row.data_id, row.chunk_id)


def _key_parameters(source_ref_key: str) -> dict[str, Any]:
    ref = parse_source_ref_key(source_ref_key)
    return {"dataset": ref.dataset_id, "document": ref.data_id, "chunk": ref.chunk_id}


def _edge(row) -> EdgeIdentity:
    return EdgeIdentity(
        source_id=str(row.source_uid),
        target_id=str(row.target_uid),
        relationship_name=row.relationship_name,
    )


class PostgresDemoAdapter(GraphDBInterface):
    """Reference graph adapter using one node table and one directed-edge table."""

    supports_cypher_queries = False

    # Chunk-level incremental updates: get_connections yields the true edge
    # endpoints, provenance lives in-graph, and update_chunk_index below is the
    # narrow single-property move the incremental path requires.
    supports_incremental_chunk_updates = True

    # A write takes one source ref key per row and stores the rows and their refs in
    # one transaction (``add_nodes``, ``add_edges``).
    supports_per_row_source_refs = True

    # A node's nearest neighbours are read by joining its edges to the vector tables of
    # this database (``nearest_neighbors``).
    supports_nearest_neighbors = True

    def __init__(self, connection_string: str, schema: str = "") -> None:
        """Build the engine; the relational settings (``POOL_ARGS``) size its pool.

        With ``schema`` set (one schema per dataset in a shared database) the
        connection's ``search_path`` is the dataset schema only (``pg_catalog`` is
        always searched for built-ins). Every table lives in the dataset schema and is
        created there before any statement reads it, so nothing resolves to ``public``.
        """
        self.db_uri = connection_string
        self.schema = schema or ""

        relational_config = get_relational_config()
        connect_args: dict = dict(relational_config.database_connect_args or {})
        if self.schema:
            server_settings = dict(connect_args.get("server_settings") or {})
            server_settings["search_path"] = self.schema
            connect_args["server_settings"] = server_settings

        self.engine = create_async_engine(
            self.db_uri,
            json_serializer=lambda obj: json.dumps(obj, cls=JSONEncoder),
            connect_args=connect_args,
            **resolve_engine_args(relational_config.pool_args),
        )
        self.sessionmaker = async_sessionmaker(bind=self.engine, expire_on_commit=False)
        self._write_gate: asyncio.Lock | None = None
        self._write_gate_loop = None
        self._init_lock: asyncio.Lock | None = None
        self._init_lock_loop = None
        self._initialized = False
        self._layout_is_current = False

    def _loop_lock(self, attribute: str) -> asyncio.Lock:
        """A lock for the running loop: the adapter is cached and can outlive a loop."""
        loop = asyncio.get_running_loop()
        if getattr(self, f"{attribute}_loop") is not loop:
            setattr(self, attribute, asyncio.Lock())
            setattr(self, f"{attribute}_loop", loop)
        return getattr(self, attribute)

    @asynccontextmanager
    async def _write_session(self) -> AsyncIterator[AsyncSession]:
        """One graph-write transaction, under the graph write lock.

        The process-local gate puts waiting writers in front of the connection pool
        instead of behind it, so they do not hold connections while the advisory
        lock orders them; the lock is what orders writes across processes.
        """
        await self.initialize()
        async with self._loop_lock("_write_gate"), self.sessionmaker() as session:
            await self._require_current_layout(session)
            await lock_graph_writes(session)
            yield session

    async def close(self) -> None:
        """Dispose the connection pool. Called when the engine cache evicts the adapter."""
        await self.engine.dispose(close=True)
        self._initialized = False

    async def _types(self, session: AsyncSession) -> dict:
        """The class rows of this graph, read once per session:
        ``{"by_id": ..., "by_key": ...}`` (``class_key``).

        Not kept across sessions: a dataset emptied by its handler gets its tables (and
        new class ids) again while an adapter of the old ones may still be cached.
        """
        types = session.info.get("kg_types")
        if types is None:
            types = {"by_id": {}, "by_key": {}}
            for type_id, name, text_field, defaults in await session.execute(_SELECT_TYPES):
                node_type = NodeType(type_id, name, text_field, decode_json(defaults))
                types["by_id"][type_id] = node_type
                types["by_key"][class_key(name, text_field, node_type.defaults)] = node_type
            session.info["kg_types"] = types
        return types

    async def _node_type(self, session: AsyncSession, type_id: int) -> NodeType:
        """The class of a ``kg_node.type`` id.

        A session reads the classes once, but each statement sees what was committed
        before it: a node read later can be of a class another writer added since, so
        the classes are read again for an id they do not have yet.
        """
        types = await self._types(session)
        if type_id not in types["by_id"]:
            session.info.pop("kg_types")
            types = await self._types(session)
        return types["by_id"][type_id]

    async def _register_types(
        self, session: AsyncSession, classes: dict[ClassKey, dict]
    ) -> dict[ClassKey, NodeType]:
        """The class rows of ``classes`` (``class_key`` -> defaults), inserted when new.

        Called in a write transaction, under the graph write lock. A row is never
        changed, so a node is always split and rebuilt with the same text field and
        defaults; a class written with other fields gets another row (``class_key``).
        """
        known = (await self._types(session))["by_key"]
        missing = [key for key in classes if key not in known]
        if missing:
            await session.execute(
                _INSERT_TYPES,
                [
                    {"name": key[0], "text_field": key[1], "defaults": classes[key]}
                    for key in missing
                ],
            )
            session.info.pop("kg_types")
            known = (await self._types(session))["by_key"]
        return {key: known[key] for key in classes}

    async def _node_record(self, session: AsyncSession, row) -> NodeRecord:
        """A row of ``NODE_COLUMNS`` as a ``NodeRecord``."""
        node_type = await self._node_type(session, row.type)
        stamps = decode_json(row.stamps)
        properties = rebuilt_properties.stored_properties(
            row.uid,
            node_type.name,
            node_type.text_field,
            node_type.defaults,
            row.text,
            decode_json(row.props),
            row.created_at,
            row.updated_at,
            tuple(stamps) if stamps is not None else None,
        )
        return NodeRecord(
            row.id, node_type, properties, rebuilt_properties.interface_node(properties)
        )

    async def _node_records(
        self, session: AsyncSession, where: str, params: dict, *, bindparams=()
    ) -> list[NodeRecord]:
        """The nodes ``where`` selects (over ``kg_node n``), rebuilt."""
        statement = text(f"SELECT {NODE_COLUMNS} FROM {NODE_FROM} WHERE {where}")
        if bindparams:
            statement = statement.bindparams(*bindparams)
        rows = (await session.execute(statement, params)).all()
        return [await self._node_record(session, row) for row in rows]

    async def _nodes_by_uid(self, session: AsyncSession, uids: list[str]) -> dict[str, NodeRecord]:
        """The stored nodes of ``uids``, keyed by uid; missing ids are left out."""
        if not uids:
            return {}
        records = await self._node_records(session, "n.uid = ANY(:uids)", {"uids": uids})
        return {record.node["id"]: record for record in records}

    async def _nodes_by_id(self, session: AsyncSession, ids: list[int]) -> dict[int, NodeRecord]:
        """The stored nodes of ``kg_node`` ids, keyed by id."""
        if not ids:
            return {}
        records = await self._node_records(session, "n.id = ANY(:ids)", {"ids": list(ids)})
        return {record.id: record for record in records}

    async def initialize(self) -> None:
        """Create the graph tables when absent (``tables``), once per adapter."""
        if self._initialized:
            return
        async with self._loop_lock("_init_lock"):
            if self._initialized:
                return
            async with self.engine.begin() as connection:
                if self.schema:
                    await _require_schema(connection, self.schema)
                await connection.run_sync(_meta.create_all, checkfirst=True)
                # Neither the previous layout's tables nor the mark: a schema this adapter
                # is the first to open.
                if not (await connection.execute(_LAYOUT_TABLES)).scalars().all():
                    await connection.execute(_MARK_CURRENT_LAYOUT)
            self._initialized = True

    async def _require_current_layout(self, session: AsyncSession) -> None:
        """Raise ``PostgresGraphPreviousLayoutError`` when the schema holds the previous
        graph tables and is not marked as being in the current layout.

        Such a dataset is converted by a data migration; until then it is refused rather
        than served half from one layout and half from the other. Only the answer
        "current" is kept, so a database converted while this adapter is alive is served
        from then on.

        A marked schema that holds the previous tables too is served: a process of an
        older release created them after the conversion. What that process writes stays
        in those tables, which this release does not read, so it is logged.
        """
        if self._layout_is_current:
            return
        found = (await session.execute(_LAYOUT_TABLES)).scalars().all()
        if "graph_node" in found:
            if "kg_current_layout" not in found:
                raise PostgresGraphPreviousLayoutError()
            logger.warning(
                "The graph of schema %r is in the current layout, and the schema also holds "
                "tables of the previous layout (graph_node and the rest): a process of an "
                "older cognee release created them. This release does not read them, so "
                "what that process writes is not in the graph. Stop every process of an "
                "older release.",
                self.schema or "public",
            )
        self._layout_is_current = True

    @asynccontextmanager
    async def _read_session(self) -> AsyncIterator[AsyncSession]:
        """A session that takes no lock and writes nothing."""
        await self.initialize()
        async with self.sessionmaker() as session:
            await self._require_current_layout(session)
            yield session

    async def query(self, query: str, params: dict | None = None) -> list[Any]:
        """Reject raw Cypher; callers must use the typed graph methods."""
        raise NotImplementedError(
            "The Postgres graph backend does not support raw Cypher queries. "
            "Use a Cypher-capable graph backend (Neo4j, Ladybug) for raw query support, "
            "or use the typed adapter methods (add_nodes, get_neighbors, etc.)."
        )

    async def is_empty(self) -> bool:
        """Whether the graph holds no node."""
        async with self._read_session() as session:
            return not (
                await session.execute(text("SELECT EXISTS (SELECT 1 FROM kg_node)"))
            ).scalar()

    async def add_node(self, node: DataPoint | str, properties: dict | None = None) -> None:
        """Add one node, given either a DataPoint or a node id with properties."""
        if isinstance(node, str):
            await self.add_nodes([(node, properties or {})])
        else:
            await self.add_nodes([node])

    async def add_nodes(
        self,
        nodes: list,
        source_ref_key: SourceRefKeys = None,
        pipeline_run_id: str | None = None,
        *,
        replace: bool = False,
    ) -> None:
        """Add nodes with their source refs (one key, or node id -> key); see the module."""
        incoming = _prepare_nodes(nodes)
        if not incoming:
            return
        async with self._write_session() as session:
            types = await self._register_types(
                session, {node.class_key: node.defaults for node in incoming.values()}
            )
            await self._write_node_batch(
                session, incoming, types, replace, source_ref_key, pipeline_run_id
            )
            await session.commit()

    async def _write_node_batch(
        self,
        session: AsyncSession,
        incoming: dict[str, _Incoming],
        types: dict[ClassKey, NodeType],
        replace: bool,
        source_ref_key: SourceRefKeys,
        pipeline_run_id: str | None,
        keep_learned: bool = True,
    ) -> None:
        """Plan and write one node batch with its refs."""
        plans = await self._plan_node_batch(session, incoming, types, replace, keep_learned)
        node_ids = await self._apply_node_plans(session, plans)
        pairs = ref_pairs(source_ref_key, node_ids, rebuilt_properties.node_key)
        await self._attach_refs(session, "node", pairs, pipeline_run_id)

    async def _plan_node_batch(
        self,
        session: AsyncSession,
        incoming: dict[str, _Incoming],
        types: dict[ClassKey, NodeType],
        replace: bool,
        keep_learned: bool,
    ) -> list["_NodePlan"]:
        """What a write of ``incoming`` does to each node. Only reads.

        A stored node keeps its learned properties, also when ``replace`` stores the
        rest of the incoming node whole. ``keep_learned=False`` is for the writes that
        set them.
        """
        stored = await self._nodes_by_uid(session, list(incoming))
        plans = []
        for uid, node in incoming.items():
            node_type = types[node.class_key]
            record = stored.get(uid)
            properties = node.properties
            if record is not None and keep_learned:
                learned = {
                    key: record.properties[key]
                    for key in LEARNED_NODE_PROPERTIES
                    if key in record.properties
                }
                if learned:
                    properties = {**properties, **learned}
            row = rebuilt_properties.split_node(
                properties, node_type.text_field, node_type.defaults
            )
            plans.append(
                _NodePlan(
                    uid=uid,
                    row=row,
                    node_type=node_type,
                    record=record,
                    rewrite=record is None or replace or self._differs(record, properties),
                )
            )
        return plans

    def _differs(self, record: NodeRecord, incoming: dict) -> bool:
        """Whether a stored node is rewritten by a write of the properties ``incoming``;
        see the module.

        The two are compared whole, as written and as read back, not as they are kept:
        they can be of two class rows, which keep the same node differently.
        """
        stored = rebuilt_properties.split_node(record.properties, None, {})
        new = rebuilt_properties.split_node(incoming, None, {})
        if rebuilt_properties.node_content(stored) != rebuilt_properties.node_content(new):
            return True
        return (
            new.type_name == rebuilt_properties.ENTITY_TYPE
            and _is_empty_description((stored.props or {}).get("description"))
            and not _is_empty_description((new.props or {}).get("description"))
        )

    async def _stamp_ids(self, session: AsyncSession, stamps: set[tuple]) -> dict[tuple, int]:
        """The ``kg_stamp`` ids of the given stamp tuples, inserting the new ones.

        Resolved in the write transaction that uses them, under the graph write lock;
        a stamp row is removed only under it too, once no node uses it
        (``_delete_unused_lookups``, ``delete_graph``).
        """
        if not stamps:
            return {}
        keys = [json.dumps(list(stamp)) for stamp in sorted(stamps, key=str)]
        rows = await session.execute(_STAMP_IDS, {"stamps": keys})
        return {tuple(decode_json(row.stamps)): row.id for row in rows}

    async def _apply_node_plans(
        self, session: AsyncSession, plans: list[_NodePlan]
    ) -> dict[str, int]:
        """Write the planned rows; returns every planned node's ``kg_node`` id."""
        stamp_ids = await self._stamp_ids(
            session, {plan.row.stamps for plan in plans if plan.rewrite and plan.row.stamps}
        )

        def columns(selected: list[_NodePlan]) -> dict:
            return {
                "types": [plan.node_type.id for plan in selected],
                "texts": [plan.row.text for plan in selected],
                "props": [_json_text(plan.row.props) for plan in selected],
                "stamps": [stamp_ids.get(plan.row.stamps) for plan in selected],
                "created": [plan.row.created_at for plan in selected],
                "updated": [plan.row.updated_at for plan in selected],
            }

        node_ids = {plan.uid: plan.record.id for plan in plans if plan.record is not None}
        new = [plan for plan in plans if plan.record is None]
        if new:
            result = await session.execute(
                _INSERT_NODES, {"uids": [plan.uid for plan in new], **columns(new)}
            )
            node_ids.update({row.uid: row.id for row in result})

        rewritten = [plan for plan in plans if plan.record is not None and plan.rewrite]
        if rewritten:
            await session.execute(
                _UPDATE_NODES,
                {"ids": [plan.record.id for plan in rewritten], **columns(rewritten)},
            )
        return node_ids

    async def _attach_refs(
        self,
        session: AsyncSession,
        kind: str,
        pairs: list[tuple[int, str]],
        pipeline_run_id: str | None,
    ) -> None:
        """Attach each (node or edge id, ref key) pair, in one statement.

        The source and run rows the refs name are resolved in it, under the graph write
        lock: the only removal of those rows (``_delete_unused_lookups``) runs under it
        too, so an id is never used after its row could have gone.
        """
        if not pairs:
            return
        refs = list(dict.fromkeys((row_id, parse_source_ref_key(key)) for row_id, key in pairs))
        await session.execute(
            _INSERT_NODE_REFS if kind == "node" else _INSERT_EDGE_REFS,
            {
                "rows": [row_id for row_id, _ in refs],
                "datasets": [ref.dataset_id for _, ref in refs],
                "documents": [ref.data_id for _, ref in refs],
                "chunks": [ref.chunk_id for _, ref in refs],
                "run": None if pipeline_run_id is None else coerce_run_uuid(pipeline_run_id),
            },
        )

    async def _delete_unused_lookups(
        self,
        session: AsyncSession,
        sources: Iterable[int],
        runs: Iterable[int | None],
        stamps: Iterable[int | None] = (),
    ) -> None:
        """Remove the given source, run and stamp rows that nothing uses any more.

        Called in the write transaction that removed their last users, under the graph
        write lock, as every lookup id is resolved under it.
        """
        for statement, key, ids in (
            (_DELETE_UNUSED_SOURCES, "sources", sources),
            (_DELETE_UNUSED_RUNS, "runs", runs),
            (_DELETE_UNUSED_STAMPS, "stamps", stamps),
        ):
            ids = sorted({row_id for row_id in ids if row_id is not None})
            if ids:
                await session.execute(statement, {key: ids})

    async def update_chunk_index(self, chunk_indexes: dict) -> None:
        """Set only ``chunk_index`` on the given chunk nodes; missing ids are skipped."""
        if not chunk_indexes:
            return
        uids = [rebuilt_properties.node_key(node_id) for node_id in chunk_indexes]
        async with self._write_session() as session:
            await session.execute(
                text("""
                    UPDATE kg_node n
                    SET props = jsonb_set(COALESCE(n.props, '{}'::jsonb), '{chunk_index}',
                                          to_jsonb(w.i), true)
                    FROM unnest(CAST(:uids AS text[]), CAST(:indexes AS int4[])) AS w(u, i)
                    WHERE n.uid = w.u
                """),
                {"uids": uids, "indexes": [int(index) for index in chunk_indexes.values()]},
            )
            await session.commit()

    async def update_node(self, node_id: str, values: dict[str, Any]) -> bool:
        """Merge ``values`` into a stored node's properties; False when there is no such node.

        Every field not named in ``values`` stays as it is.
        """
        uid = rebuilt_properties.node_key(node_id)
        async with self._write_session() as session:
            record = (await self._nodes_by_uid(session, [uid])).get(uid)
            if record is None:
                return False
            merged = {**record.properties, **rebuilt_properties.to_json(values)}
            # Kept under the class row it has: the merged values are split by its defaults.
            node = _Incoming(merged, record.type.name, record.type.text_field, record.type.defaults)
            await self._write_node_batch(
                session,
                {uid: node},
                {node.class_key: record.type},
                replace=True,
                source_ref_key=None,
                pipeline_run_id=None,
                keep_learned=False,
            )
            await session.commit()
        return True

    async def get_node_feedback_weights(self, node_ids: list[str]) -> dict[str, float]:
        """The stored ``feedback_weight`` of each given node that exists."""
        valid_node_ids = [
            node_id for node_id in node_ids or [] if isinstance(node_id, str) and node_id
        ]
        if not valid_node_ids:
            return {}
        result: dict[str, float] = {}
        for node in await self.get_nodes(valid_node_ids):
            node_id = node.get("id")
            if not isinstance(node_id, str):
                continue
            try:
                result[node_id] = float(node.get("feedback_weight", 0.5))
            except (TypeError, ValueError):
                result[node_id] = 0.5
        return result

    async def _patch_nodes(self, patches: dict[str, dict]) -> dict[str, bool]:
        """Merge each patch into its node's properties, in one transaction.

        A call moves all of its nodes or none, so a retry after a failed write
        does not move a weight twice. Returns per-id success: False for a node
        that is not stored.
        """
        by_uid = {
            rebuilt_properties.node_key(node_id): (node_id, values)
            for node_id, values in patches.items()
        }
        if not by_uid:
            return {}
        async with self._write_session() as session:
            records = await self._nodes_by_uid(session, list(by_uid))
            incoming: dict[str, _Incoming] = {}
            types: dict[ClassKey, NodeType] = {}
            for uid, record in records.items():
                values = rebuilt_properties.to_json(by_uid[uid][1])
                node = _Incoming(
                    {**record.properties, **values},
                    record.type.name,
                    record.type.text_field,
                    record.type.defaults,
                )
                incoming[uid] = node
                types[node.class_key] = record.type
            if incoming:
                await self._write_node_batch(
                    session,
                    incoming,
                    types,
                    replace=True,
                    source_ref_key=None,
                    pipeline_run_id=None,
                    keep_learned=False,
                )
            await session.commit()
        return {node_id: uid in records for uid, (node_id, _) in by_uid.items()}

    async def set_node_feedback_weights(
        self, node_feedback_weights: dict[str, float]
    ) -> dict[str, bool]:
        """Merge a ``feedback_weight`` into each given node's properties."""
        patches = {
            node_id: {"feedback_weight": float(weight)}
            for node_id, weight in (node_feedback_weights or {}).items()
            if isinstance(node_id, str) and node_id
        }
        found = await self._patch_nodes(patches)
        return {node_id: found.get(node_id, False) for node_id in (node_feedback_weights or {})}

    async def get_node_truth_state(self, node_ids: list[str]) -> dict[str, dict[str, Any]]:
        """The ``truth_alignment`` and ``truth_epoch`` of each given node that exists."""
        valid_node_ids = [
            node_id for node_id in node_ids or [] if isinstance(node_id, str) and node_id
        ]
        if not valid_node_ids:
            return {}
        result: dict[str, dict[str, Any]] = {}
        for node in await self.get_nodes(valid_node_ids):
            node_id = node.get("id")
            if not isinstance(node_id, str):
                continue
            value = node.get("truth_alignment", [])
            alignment = list(value) if isinstance(value, (list, tuple)) else []
            epoch = node.get("truth_epoch")
            try:
                truth_epoch = int(epoch) if epoch is not None else None
            except (TypeError, ValueError):
                truth_epoch = None
            result[node_id] = {"truth_alignment": alignment, "truth_epoch": truth_epoch}
        return result

    async def set_node_truth_state(
        self, node_truth_state: dict[str, dict[str, Any]]
    ) -> dict[str, bool]:
        """Merge ``truth_alignment`` and ``truth_epoch`` into each given node."""
        patches = {}
        for node_id, state in (node_truth_state or {}).items():
            if not isinstance(node_id, str) or not node_id or not isinstance(state, dict):
                continue
            values: dict[str, Any] = {"truth_alignment": list(state.get("truth_alignment") or [])}
            if state.get("truth_epoch") is not None:
                values["truth_epoch"] = int(state["truth_epoch"])
            patches[node_id] = values
        found = await self._patch_nodes(patches)
        return {node_id: found.get(node_id, False) for node_id in (node_truth_state or {})}

    async def _edges_by_object_ids(
        self, session: AsyncSession, edge_object_ids: set[str]
    ) -> dict[str, tuple[str, str, str, dict]]:
        """The edges whose ``edge_object_id`` is in the set, keyed by that id.

        ``edge_object_id`` is stored in ``props`` on every write (and by the
        ``postgres_graph_edge_object_ids`` migration for the edges written before), so
        the match is a filtered read: only the requested edges come back.
        """
        edges = await self._edges_where(
            session,
            "e.props->>'edge_object_id' = ANY(:ids)",
            {"ids": list(edge_object_ids)},
        )
        return {
            object_id: edge
            for edge in edges
            if isinstance(object_id := edge[3].get("edge_object_id"), str)
            and object_id in edge_object_ids
        }

    async def get_edge_feedback_weights(self, edge_object_ids: list[str]) -> dict[str, float]:
        """The stored ``feedback_weight`` of each edge of the given edge_object_ids."""
        requested = {eid for eid in edge_object_ids or [] if isinstance(eid, str) and eid}
        if not requested:
            return {}
        async with self._read_session() as session:
            edges = await self._edges_by_object_ids(session, requested)
        result: dict[str, float] = {}
        for object_id, (_, _, _, properties) in edges.items():
            try:
                result[object_id] = float(properties.get("feedback_weight", 0.5))
            except (TypeError, ValueError):
                result[object_id] = 0.5
        return result

    async def set_edge_feedback_weights(
        self, edge_feedback_weights: dict[str, float]
    ) -> dict[str, bool]:
        """Rewrite each edge of the given edge_object_ids with its new ``feedback_weight``."""
        requested = {eid for eid in edge_feedback_weights or {} if isinstance(eid, str) and eid}
        if not requested:
            return {eid: False for eid in (edge_feedback_weights or {})}
        async with self._write_session() as session:
            edges = await self._edges_by_object_ids(session, requested)
            rows: dict[tuple[str, str, str], dict] = {}
            for object_id, (source_id, target_id, relationship_name, properties) in edges.items():
                updated = dict(properties)
                updated["feedback_weight"] = float(edge_feedback_weights[object_id])
                rows[_edge_row_key((source_id, target_id, relationship_name))] = updated
            if rows:
                await self._write_edges(session, rows, None, None, keep_learned=False)
                await session.commit()
        return {eid: eid in edges for eid in edge_feedback_weights}

    async def delete_node(self, node_id: str) -> None:
        """Delete one node. Delegates to delete_nodes."""
        await self.delete_nodes([node_id])

    async def delete_nodes(self, node_ids: list[str]) -> None:
        """Delete nodes; their edges and refs go with them."""
        uids = uid_list(node_ids)
        if not uids:
            return
        async with self._write_session() as session:
            refs = (
                await session.execute(
                    text("""
                        SELECT r.source, r.run FROM kg_node_ref r JOIN kg_node n ON n.id = r.node_id
                        WHERE n.uid = ANY(:uids)
                        UNION
                        SELECT r.source, r.run FROM kg_edge_ref r JOIN kg_edge e ON e.id = r.edge_id
                        JOIN kg_node n ON n.id IN (e.source_id, e.target_id)
                        WHERE n.uid = ANY(:uids)
                    """),
                    {"uids": uids},
                )
            ).all()
            stamps = (
                await session.execute(
                    text("DELETE FROM kg_node WHERE uid = ANY(:uids) RETURNING stamp"),
                    {"uids": uids},
                )
            ).scalars()
            await self._delete_unused_lookups(
                session, [ref.source for ref in refs], [ref.run for ref in refs], list(stamps)
            )
            await session.commit()

    async def get_node(self, node_id: str) -> dict[str, Any] | None:
        """One node, or None when it does not exist."""
        nodes = await self.get_nodes([node_id])
        return nodes[0] if nodes else None

    async def has_node(self, node_id: str) -> bool:
        """Whether a node with that id exists."""
        uids = uid_list([node_id])
        if not uids:
            return False
        async with self._read_session() as session:
            result = await session.execute(
                text("SELECT EXISTS (SELECT 1 FROM kg_node WHERE uid = :uid)"), {"uid": uids[0]}
            )
            return bool(result.scalar())

    async def _edge_tuples(
        self, session: AsyncSession, rows, known: dict[int, NodeRecord] | None = None
    ) -> list[tuple[str, str, str, dict]]:
        """Rows of ``_EDGE_COLUMNS`` as edges; their ends are read unless ``known`` has them.

        Reads take no lock, and the ends are read by a later statement than the edges: an
        end deleted in between is not found, and its edge, which went with it, is left out.
        """
        known = {} if known is None else known
        missing = {row.source_id for row in rows} | {row.target_id for row in rows}
        missing -= set(known)
        known.update(await self._nodes_by_id(session, list(missing)))
        edges = []
        for row in rows:
            if row.source_id not in known or row.target_id not in known:
                continue
            source, target = known[row.source_id].node, known[row.target_id].node
            properties = rebuilt_properties.build_edge(
                source,
                target,
                row.relationship_name,
                decode_json(row.props),
                row.updated_at,
                row.rebuilt,
            )
            edges.append((source["id"], target["id"], row.relationship_name, properties))
        return edges

    async def _edges_where(
        self, session: AsyncSession, where: str, params: dict, known=None
    ) -> list[tuple[str, str, str, dict]]:
        rows = (
            await session.execute(
                text(f"SELECT {_EDGE_COLUMNS} FROM kg_edge e WHERE {where}"), params
            )
        ).all()
        return await self._edge_tuples(session, rows, known)

    async def _incident(self, node_id: str) -> tuple[dict[int, NodeRecord], list[tuple]]:
        """Every edge touching a node, with the records of their ends."""
        uids = uid_list([node_id])
        if not uids:
            return {}, []
        async with self._read_session() as session:
            known: dict[int, NodeRecord] = {}
            edges = await self._edges_where(
                session,
                "e.source_id = (SELECT id FROM kg_node WHERE uid = :uid) "
                "OR e.target_id = (SELECT id FROM kg_node WHERE uid = :uid)",
                {"uid": uids[0]},
                known,
            )
        return {record.node["id"]: record for record in known.values()}, edges

    async def get_nodes(self, node_ids: list[str]) -> list[dict[str, Any]]:
        """The nodes of the given ids, omitting ids that do not exist."""
        async with self._read_session() as session:
            records = await self._nodes_by_uid(session, uid_list(node_ids))
        return [record.node for record in records.values()]

    async def get_timestamps_in_range(self, start: int | None, end: int | None) -> list[dict]:
        """Timestamp nodes whose ``[time_at, time_until)`` overlaps ``[start, end)``."""
        conditions, params = self._timestamp_window(start, end)
        async with self._read_session() as session:
            rows = await session.execute(
                text(f"""
                    SELECT n.uid, {_TIMESTAMP_STR} AS timestamp_str,
                           {_TIMESTAMP_START} AS time_at, {_TIMESTAMP_END} AS time_until
                    FROM kg_node n JOIN kg_node_type t ON t.id = n.type
                    WHERE {" AND ".join(conditions)} ORDER BY time_at, n.uid
                """),
                params,
            )
            return [
                {
                    "id": row.uid,
                    "type": "Timestamp",
                    "timestamp_str": row.timestamp_str,
                    "time_at": row.time_at,
                    "time_until": row.time_until,
                }
                for row in rows
            ]

    @staticmethod
    def _timestamp_window(start: int | None, end: int | None) -> tuple[list[str], dict]:
        """Conditions on a Timestamp node ``n`` of class ``t`` for the window ``[start, end)``."""
        conditions, params = ["t.name = 'Timestamp'"], {}
        if end is not None:
            conditions.append(f"{_TIMESTAMP_START} < :window_end")
            params["window_end"] = int(end)
        if start is not None:
            conditions.append(f"{_TIMESTAMP_END} > :window_start")
            params["window_start"] = int(start)
        return conditions, params

    async def get_temporal_anchors(
        self, chunk_ids, entity_ids, start: int | None, end: int | None
    ) -> dict[str, set[str]]:
        """Candidates attached to a Timestamp overlapping ``[start, end)``: directly, or
        (for chunks) through an entity they ``contains``. See the interface."""
        chunk_list = sorted({str(node_id) for node_id in chunk_ids})
        entity_list = sorted({str(node_id) for node_id in entity_ids})
        if not chunk_list and not entity_list:
            return temporal_anchors_from_rows([], [], [])
        conditions, params = self._timestamp_window(start, end)
        where = " AND ".join(conditions)
        async with self._read_session() as session:
            direct = await session.execute(
                text(f"""
                    SELECT DISTINCT c.uid AS candidate, n.uid AS stamp
                    FROM kg_node c JOIN kg_edge e ON e.source_id = c.id
                    JOIN kg_node n ON n.id = e.target_id JOIN kg_node_type t ON t.id = n.type
                    WHERE c.uid = ANY(:candidates) AND {where}
                """),
                {**params, "candidates": uid_list(chunk_list + entity_list)},
            )
            direct_rows = [(str(row.candidate), str(row.stamp)) for row in direct]
            via_rows = []
            if chunk_list:
                via = await session.execute(
                    text(f"""
                        SELECT DISTINCT c.uid AS chunk, en.uid AS entity, n.uid AS stamp
                        FROM kg_node c JOIN kg_edge e1 ON e1.source_id = c.id
                        JOIN kg_node en ON en.id = e1.target_id
                        JOIN kg_node_type et ON et.id = en.type
                        JOIN kg_edge e2 ON e2.source_id = en.id
                        JOIN kg_node n ON n.id = e2.target_id JOIN kg_node_type t ON t.id = n.type
                        WHERE c.uid = ANY(:chunks) AND e1.relationship_name = 'contains'
                          AND et.name = 'Entity' AND {where}
                    """),
                    {**params, "chunks": uid_list(chunk_list)},
                )
                via_rows = [(str(row.chunk), str(row.entity), str(row.stamp)) for row in via]
        return temporal_anchors_from_rows(direct_rows, via_rows, chunk_list)

    async def add_edge(
        self,
        source_id: str,
        target_id: str,
        relationship_name: str,
        properties: dict[str, Any] | None = None,
    ) -> None:
        """Add one directed edge. Delegates to add_edges."""
        await self.add_edges(
            [(str(source_id), str(target_id), relationship_name, properties or {})]
        )

    async def add_edges(
        self,
        edges: list,
        source_ref_key: SourceRefKeys = None,
        pipeline_run_id: str | None = None,
    ) -> None:
        """Add or replace edges with their source refs (one key, or (source, target,
        relationship) -> key), in one transaction.

        A stored edge is rewritten only when its kept properties change, so it keeps
        the ``updated_at`` of the write that last changed it. Both ends must exist.
        """
        rows: dict[tuple[str, str, str], dict] = {}
        for source_id, target_id, relationship_name, *rest in edges:
            rows[_edge_row_key((source_id, target_id, relationship_name))] = (
                rest[0] if rest and rest[0] else {}
            )
        if not rows:
            return
        async with self._write_session() as session:
            await self._write_edges(session, rows, source_ref_key, pipeline_run_id)
            await session.commit()

    async def _edge_props(
        self, session: AsyncSession, identities: Iterable[tuple[int, int, str]]
    ) -> dict[tuple[int, int, str], dict | None]:
        """The stored ``props`` of the given edges, keyed by (source, target, name) ids."""
        keys = list(identities)
        if not keys:
            return {}
        rows = await session.execute(
            _SELECT_EDGE_PROPS,
            {
                "sources": [key[0] for key in keys],
                "targets": [key[1] for key in keys],
                "names": [key[2] for key in keys],
            },
        )
        return {(row.source, row.target, row.name): decode_json(row.props) for row in rows}

    async def _write_edges(
        self,
        session: AsyncSession,
        rows: dict[tuple[str, str, str], dict],
        source_ref_key: SourceRefKeys,
        pipeline_run_id: str | None,
        keep_learned: bool = True,
    ) -> None:
        ends = await self._nodes_by_uid(
            session, list({uid for identity in rows for uid in identity[:2]})
        )
        missing = sorted({str(uid) for identity in rows for uid in identity[:2] if uid not in ends})
        if missing:
            raise ValueError(f"Edges refer to nodes that are not stored: {missing[:10]}")

        identities: dict[tuple[int, int, str], tuple[str, str, str]] = {}
        for source_uid, target_uid, relationship_name in rows:
            source, target = ends[source_uid], ends[target_uid]
            identities[(source.id, target.id, relationship_name)] = (
                source_uid,
                target_uid,
                relationship_name,
            )
        stored_props = await self._edge_props(session, identities) if keep_learned else {}

        columns: dict[str, list] = {
            "sources": [],
            "targets": [],
            "names": [],
            "props": [],
            "updated": [],
            "rebuilt": [],
        }
        for (source_uid, target_uid, relationship_name), properties in sorted(
            rows.items(), key=lambda item: tuple(map(str, item[0]))
        ):
            source, target = ends[source_uid], ends[target_uid]
            kept_props = stored_props.get((source.id, target.id, relationship_name)) or {}
            learned = {key: kept_props[key] for key in LEARNED_EDGE_PROPERTIES if key in kept_props}
            if learned:
                properties = {**properties, **learned}
            stored = rebuilt_properties.split_edge(
                source.node, target.node, relationship_name, properties
            )
            kept = dict(stored.props or {})
            # Kept even when it was rebuilt as the generated id, so an object-id
            # lookup can find the edge in SQL. An edge written without one is read
            # back without one.
            if "edge_object_id" in (properties or {}):
                kept["edge_object_id"] = properties["edge_object_id"]
            columns["sources"].append(source.id)
            columns["targets"].append(target.id)
            columns["names"].append(relationship_name)
            columns["props"].append(_json_text(kept))
            columns["updated"].append(stored.updated_at)
            columns["rebuilt"].append(stored.rebuilt)
        written = await session.execute(_UPSERT_EDGES, columns)
        if source_ref_key is None:
            return
        edge_ids = {identities[(row.source, row.target, row.name)]: row.id for row in written}
        pairs = ref_pairs(source_ref_key, edge_ids, _edge_row_key)
        await self._attach_refs(session, "edge", pairs, pipeline_run_id)

    async def has_edge(self, source_id: str, target_id: str, relationship_name: str) -> bool:
        """Whether one directed edge exists."""
        return bool(await self.has_edges([(source_id, target_id, relationship_name)]))

    async def has_edges(self, edges: list) -> list[tuple[str, str, str]]:
        """The requested directed edges that exist."""
        wanted = {}
        for source_id, target_id, relationship_name, *_ in edges:
            ends = uid_list([source_id, target_id])
            if len(ends) == 2 or (len(ends) == 1 and str(source_id) == str(target_id)):
                identity = (ends[0], ends[-1], str(relationship_name))
                wanted[identity] = (str(source_id), str(target_id), str(relationship_name))
        if not wanted:
            return []
        async with self._read_session() as session:
            rows = await session.execute(
                text("""
                    SELECT w.source, w.target, w.relationship
                    FROM unnest(CAST(:sources AS text[]), CAST(:targets AS text[]),
                                CAST(:names AS text[])) AS w(source, target, relationship)
                    JOIN kg_node s ON s.uid = w.source
                    JOIN kg_node g ON g.uid = w.target
                    JOIN kg_edge e ON e.source_id = s.id AND e.target_id = g.id
                                  AND e.relationship_name = w.relationship
                """),
                {
                    "sources": [identity[0] for identity in wanted],
                    "targets": [identity[1] for identity in wanted],
                    "names": [identity[2] for identity in wanted],
                },
            )
            found = {(row.source, row.target, row.relationship) for row in rows}
        return [edge for identity, edge in wanted.items() if identity in found]

    async def get_edges(self, node_id: str) -> list[tuple[dict, str, dict]]:
        """Every edge touching a node, as (source node, relationship, target node)."""
        nodes, edges = await self._incident(node_id)
        return [
            (nodes[source].node, relationship, nodes[target].node)
            for source, target, relationship, _ in edges
        ]

    async def get_neighbors(self, node_id: str) -> list[dict]:
        """The distinct neighbours of a node, the node itself for a self-loop."""
        nodes, edges = await self._incident(node_id)
        requested = str(node_id)
        neighbors: dict[str, dict] = {}
        for source, target, _, _ in edges:
            neighbor = target if source == requested else source
            neighbors[neighbor] = nodes[neighbor].node
        return list(neighbors.values())

    async def get_connections(self, node_id: str) -> list[tuple[dict, dict, dict]]:
        """Every edge touching a node, as (source node, edge properties, target node)."""
        nodes, edges = await self._incident(str(node_id))
        return [
            (
                nodes[source].node,
                {"relationship_name": relationship, **properties},
                nodes[target].node,
            )
            for source, target, relationship, properties in edges
        ]

    async def get_entity_type_names(self, entity_ids: list[str]) -> dict[str, str]:
        """One-hop ``is_a`` lookup: entity id to its EntityType name."""
        uids = uid_list(entity_ids)
        if not uids:
            return {}
        async with self._read_session() as session:
            rows = await session.execute(
                text(f"""
                    SELECT s.uid, {_NAME} AS name
                    FROM kg_node s JOIN kg_edge e ON e.source_id = s.id
                    JOIN kg_node n ON n.id = e.target_id JOIN kg_node_type t ON t.id = n.type
                    WHERE s.uid = ANY(:uids) AND e.relationship_name = 'is_a'
                      AND t.name = 'EntityType'
                """),
                {"uids": uids},
            )
            return {str(row.uid): row.name for row in rows if row.name}

    async def get_top_degree_node_ids(self, top_k: int) -> list[str]:
        """Approximate degree seeds from one bounded edge sample.

        The sample is a physical prefix of the edges, not a random one, so it can miss
        recent hubs: bounded approximate degree, as the interface allows. When the
        sample cannot fill ``top_k``, other nodes (isolated ones included) fill it.
        """
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        async with self._read_session() as session:
            result = await session.execute(
                text("""
                    WITH sampled AS MATERIALIZED (
                        SELECT source_id, target_id FROM kg_edge LIMIT :sample
                    )
                    SELECT n.uid FROM (
                        SELECT node_id, count(*) AS degree FROM (
                            SELECT target_id AS node_id FROM sampled
                            UNION ALL SELECT source_id FROM sampled
                        ) ends GROUP BY node_id
                    ) degrees JOIN kg_node n ON n.id = degrees.node_id
                    ORDER BY degrees.degree DESC, n.uid LIMIT :top_k
                """),
                {"sample": _SEED_SAMPLE_ROWS, "top_k": top_k},
            )
            seeds = [str(uid) for uid in result.scalars()]
            if len(seeds) < top_k:
                result = await session.execute(
                    text("SELECT uid FROM kg_node WHERE NOT (uid = ANY(:seeds)) LIMIT :remaining"),
                    {"seeds": seeds, "remaining": top_k - len(seeds)},
                )
                seeds += [str(uid) for uid in result.scalars()]
            return seeds

    async def get_graph_data(self) -> tuple[list[tuple[str, dict]], list[tuple]]:
        """Every node and every edge."""
        async with self._read_session() as session:
            records = await self._node_records(session, "true", {})
            if not records:
                return [], []
            known = {record.id: record for record in records}
            edges = await self._edges_where(session, "true", {}, known)
        return [graph_node(record) for record in records], edges

    async def get_node_ids_by_property(
        self, node_types: list[str], property_name: str, values: list[Any]
    ) -> list[str]:
        """Ids of typed nodes whose property, as text, is one of ``values``; filtered in SQL."""
        if not node_types or not values:
            return []
        async with self._read_session() as session:
            result = await session.execute(
                text(f"""
                    SELECT n.uid FROM kg_node n JOIN kg_node_type t ON t.id = n.type
                    WHERE t.name = ANY(:types)
                      AND {named_property_sql(property_name, ":property")} = ANY(:values)
                """),
                {
                    "types": list(node_types),
                    "property": property_name,
                    "values": [str(value) for value in values],
                },
            )
            return [str(uid) for uid in result.scalars()]

    async def get_outgoing_edge_keys(self, source_ids: list[str]) -> list[tuple[str, str, str]]:
        """``(source, target, relationship)`` of every edge leaving ``source_ids``."""
        uids = uid_list(source_ids)
        if not uids:
            return []
        async with self._read_session() as session:
            result = await session.execute(
                text("""
                    SELECT s.uid AS source, g.uid AS target, e.relationship_name
                    FROM kg_node s JOIN kg_edge e ON e.source_id = s.id
                    JOIN kg_node g ON g.id = e.target_id
                    WHERE s.uid = ANY(:uids)
                """),
                {"uids": uids},
            )
            return [(str(row.source), str(row.target), row.relationship_name) for row in result]

    async def get_id_filtered_graph_data(self, target_ids: list[str]) -> tuple[list, list]:
        """The edges touching ``target_ids`` and all their end nodes."""
        uids = uid_list(target_ids)
        if not uids:
            return [], []
        async with self._read_session() as session:
            known: dict[int, NodeRecord] = {}
            edges = await self._edges_where(
                session,
                "e.source_id IN (SELECT id FROM kg_node WHERE uid = ANY(:uids)) "
                "OR e.target_id IN (SELECT id FROM kg_node WHERE uid = ANY(:uids))",
                {"uids": uids},
                known,
            )
        if not edges:
            return [], []
        return [graph_node(record) for record in known.values()], edges

    async def get_filtered_graph_data(
        self, attribute_filters: list[dict[str, list]], *, include_edges: bool = True
    ) -> tuple[list, list]:
        """The nodes matching every filter on ``id``, ``name`` or ``type``, and their edges."""
        conditions, params = [], {}
        for filter_dict in attribute_filters:
            for attribute, filter_values in filter_dict.items():
                if attribute not in _ALLOWED_FILTER_ATTRS:
                    raise ValueError(f"Invalid filter attribute: {attribute!r}")
                parameter = f"values_{len(params)}"
                params[parameter] = [str(value) for value in filter_values]
                column = {
                    "id": "n.uid::text",
                    "type": "t.name",
                    "name": f"COALESCE({_NAME}, '')",
                }[attribute]
                conditions.append(f"{column} = ANY(:{parameter})")
        if not conditions and include_edges:
            return await self.get_graph_data()
        where = " AND ".join(conditions) or "true"
        async with self._read_session() as session:
            records = await self._node_records(
                session,
                f"n.id IN (SELECT n.id FROM kg_node n JOIN kg_node_type t ON t.id = n.type "
                f"WHERE {where})",
                params,
            )
            nodes = [graph_node(record) for record in records]
            if not include_edges:
                return nodes, []
            known = {record.id: record for record in records}
            edges = await self._edges_where(
                session,
                "e.source_id = ANY(:ids) AND e.target_id = ANY(:ids)",
                {"ids": list(known)},
                known,
            )
        return nodes, edges

    async def get_nodeset_subgraph(
        self, node_type: type[Any], node_name: list[str], node_name_filter_operator: str = "OR"
    ) -> tuple[list, list]:
        """The nodes of ``node_type`` named in ``node_name`` and their qualifying neighbours."""
        if node_name_filter_operator not in {"OR", "AND"}:
            raise ValueError("node_name_filter_operator must be 'OR' or 'AND'")
        if not node_name:
            return [], []
        async with self._read_session() as session:
            primary = set(
                (
                    await session.execute(
                        text(f"""
                            SELECT n.id FROM kg_node n JOIN kg_node_type t ON t.id = n.type
                            WHERE t.name = :type AND {_NAME} = ANY(:names)
                        """),
                        {"type": node_type.__name__, "names": [str(name) for name in node_name]},
                    )
                ).scalars()
            )
            if not primary:
                return [], []
            pairs = (
                await session.execute(
                    text(
                        "SELECT source_id, target_id FROM kg_edge "
                        "WHERE source_id = ANY(:ids) OR target_id = ANY(:ids)"
                    ),
                    {"ids": list(primary)},
                )
            ).all()
            connected: dict[int, set[int]] = {}
            for source_id, target_id in pairs:
                if source_id in primary:
                    connected.setdefault(target_id, set()).add(source_id)
                if target_id in primary:
                    connected.setdefault(source_id, set()).add(target_id)
            if node_name_filter_operator == "OR":
                neighbors = set(connected)
            else:
                neighbors = {node for node, links in connected.items() if links >= primary}
            subgraph = list(primary | neighbors)
            known = await self._nodes_by_id(session, subgraph)
            edges = await self._edges_where(
                session,
                "e.source_id = ANY(:ids) AND e.target_id = ANY(:ids)",
                {"ids": subgraph},
                known,
            )
        return [graph_node(record) for record in known.values()], edges

    async def get_graph_counts(self) -> tuple[int, int]:
        """Node and edge counts."""
        async with self._read_session() as session:
            nodes = (await session.execute(text("SELECT count(*) FROM kg_node"))).scalar()
            edges = (await session.execute(text("SELECT count(*) FROM kg_edge"))).scalar()
        return nodes or 0, edges or 0

    async def get_graph_metrics(self, include_optional: bool = False) -> dict[str, Any]:
        """The supported graph metrics, computed over node and edge ids."""
        async with self._read_session() as session:
            node_ids = list((await session.execute(text("SELECT id FROM kg_node"))).scalars())
            edge_pairs = [
                (row.source_id, row.target_id)
                for row in await session.execute(text("SELECT source_id, target_id FROM kg_edge"))
            ]
        num_nodes, num_edges = len(node_ids), len(edge_pairs)
        component_sizes = _component_sizes(node_ids, edge_pairs)
        return {
            "num_nodes": num_nodes,
            "num_edges": num_edges,
            "mean_degree": (2 * num_edges) / num_nodes if num_nodes else None,
            "edge_density": num_edges / (num_nodes * (num_nodes - 1)) if num_nodes > 1 else 0,
            "num_connected_components": len(component_sizes),
            "sizes_of_connected_components": component_sizes,
            "num_selfloops": sum(source == target for source, target in edge_pairs)
            if include_optional
            else -1,
            "diameter": -1,
            "avg_shortest_path_length": -1,
            "avg_clustering": -1,
        }

    async def get_neighborhood(
        self, node_ids: list[str], depth: int = 1, edge_types: list[str] | None = None
    ) -> tuple[list, list]:
        """Walk incident edges breadth-first and return the induced subgraph."""
        if depth < 0:
            raise ValueError("depth must be non-negative")
        uids = uid_list(node_ids)
        if not uids:
            return [], []
        filtered = "AND relationship_name = ANY(:edge_types)" if edge_types else ""
        async with self._read_session() as session:
            reached = set(
                (
                    await session.execute(
                        text("SELECT id FROM kg_node WHERE uid = ANY(:uids)"), {"uids": uids}
                    )
                ).scalars()
            )
            frontier = set(reached)
            for _ in range(depth):
                if not frontier:
                    break
                params: dict[str, Any] = {"ids": list(frontier)}
                if edge_types:
                    params["edge_types"] = [str(edge_type) for edge_type in edge_types]
                rows = await session.execute(
                    text(
                        "SELECT source_id, target_id FROM kg_edge "
                        f"WHERE (source_id = ANY(:ids) OR target_id = ANY(:ids)) {filtered}"
                    ),
                    params,
                )
                frontier = {end for row in rows for end in (row.source_id, row.target_id)} - reached
                reached |= frontier
            known = await self._nodes_by_id(session, list(reached))
            edges = await self._edges_where(
                session,
                "e.source_id = ANY(:ids) AND e.target_id = ANY(:ids)",
                {"ids": list(reached)},
                known,
            )
        return [graph_node(record) for record in known.values()], edges

    async def count_relations(self, node_ids: list[str], at_most: int) -> dict[str, int]:
        """Edges touching each node, up to ``at_most``: each direction is read from its
        index and stops at ``at_most`` rows. See the interface."""
        if at_most < 0:
            raise ValueError("at_most must be >= 0")
        uids = uid_list(node_ids)
        if not uids:
            return {}
        async with self._read_session() as session:
            rows = await session.execute(
                text("""
                    SELECT n.uid,
                      (SELECT count(*) FROM (SELECT 1 FROM kg_edge e WHERE e.source_id = n.id
                         LIMIT :at_most) outgoing)
                    + (SELECT count(*) FROM (SELECT 1 FROM kg_edge e WHERE e.target_id = n.id
                         AND e.source_id <> n.id LIMIT :at_most) incoming) AS edges
                    FROM kg_node n WHERE n.uid = ANY(:uids)
                """),
                {"uids": uids, "at_most": at_most},
            )
            counts = {row.uid: min(int(row.edges), at_most) for row in rows}
        return {uid: counts.get(uid, 0) for uid in uids}

    async def get_edges_between(
        self, node_ids: list[str], other_ids: list[str]
    ) -> tuple[list, list]:
        """Edges between the two sets, each direction one lookup of the (source, target)
        index from both sets, and their ends. See the interface."""
        first, second = uid_list(node_ids), uid_list(other_ids)
        if not first or not second:
            return [], []
        async with self._read_session() as session:
            rows = await session.execute(
                text("SELECT uid, id FROM kg_node WHERE uid = ANY(:uids)"),
                {"uids": list(dict.fromkeys(first + second))},
            )
            ids = {row.uid: row.id for row in rows}
            one = [ids[uid] for uid in first if uid in ids]
            other = [ids[uid] for uid in second if uid in ids]
            known: dict[int, NodeRecord] = {}
            edges = []
            for sources, targets in ((one, other), (other, one)):
                edges += await self._edges_where(
                    session,
                    "e.source_id = ANY(:sources) AND e.target_id = ANY(:targets)",
                    {"sources": sources, "targets": targets},
                    known,
                )
        # An edge with both ends in both sets is found in both directions.
        unique = list({(edge[0], edge[1], edge[2]): edge for edge in edges}.values())
        return [graph_node(record) for record in known.values()], unique

    async def nearest_neighbors(
        self,
        node_ids: list[str],
        tables_by_type: dict[str, tuple[str, str, Sequence[float]]],
        limit: int,
    ) -> list[str]:
        """The ids of each node's neighbours nearest a query vector: up to ``limit`` of
        each type in ``tables_by_type``, nearest first for each node, without repeats.

        ``tables_by_type`` gives, for a node type name, the vector table its nodes are
        scored from, the SQL type of that table's vector column and the query vector
        (``PGVectorAdapter.scoring_tables``); the tables are in this database. A
        neighbour of another type, or without a stored vector, is not returned.

        The limit is per type, so the neighbours of one type cannot take the places of
        another's: every chunk that mentions an entity is near a question about it, and
        together they would leave no place for the entities it is related to.

        One statement per node joins the node's edges to the stored vectors, so the
        read follows the node's own edges and not the whole collection. A neighbour
        counts once toward ``limit``, however many edges join it to the node.
        """
        uids = uid_list(node_ids)
        if not uids or not tables_by_type:
            return []
        async with self._bounded_read_session() as session:
            known_types = (await self._types(session))["by_id"].values()
            branches = []
            params: dict[str, Any] = {"limit": limit}
            for index, (type_name, (table, cast_type, vector)) in enumerate(
                sorted(tables_by_type.items())
            ):
                # A class name can have several rows (``class_key``); a name with none
                # is a type this graph holds no node of.
                type_ids = [
                    node_type.id for node_type in known_types if node_type.name == type_name
                ]
                if not type_ids:
                    continue
                branches.append(
                    _NEAREST_NEIGHBORS_BRANCH.format(index=index, table=table, cast_type=cast_type)
                )
                params[f"types{index}"] = type_ids
                # Bound as text, so the vector is parsed once per statement.
                params[f"q{index}"] = "[" + ",".join(str(float(value)) for value in vector) + "]"
            if not branches:
                return []
            # Nested loops only: the join then looks up the node's neighbours one by one
            # through the indexes, where a hash or merge join reads every stored vector.
            await session.execute(text("SET LOCAL enable_hashjoin = off"))
            await session.execute(text("SET LOCAL enable_mergejoin = off"))
            if self.schema:
                # pgvector's types and operators are in public, which a pinned
                # connection's search path leaves out.
                quoted = '"' + self.schema.replace('"', '""') + '"'
                await session.execute(
                    text("SELECT set_config('search_path', :path, true)"),
                    {"path": f"{quoted}, public"},
                )
            rows = await session.execute(
                text("SELECT uid, id FROM kg_node WHERE uid = ANY(:uids)"), {"uids": uids}
            )
            ids = {row.uid: row.id for row in rows}
            # Each type is cut to the limit on its own, then the types are ordered
            # together.
            statement = text(
                "SELECT uid FROM (" + " UNION ALL ".join(branches) + ") scored ORDER BY distance"
            )
            nearest = []
            # One statement per node: the planner needs the node id as a known value.
            for uid in uids:
                if uid not in ids:
                    continue
                rows = await session.execute(statement, {**params, "node": ids[uid]})
                nearest.extend(row.uid for row in rows)
        return list(dict.fromkeys(nearest))

    @asynccontextmanager
    async def _bounded_read_session(self) -> AsyncIterator[AsyncSession]:
        """A read session for ``iter_bounded_neighborhood``.

        Custom plans are forced because these queries bind id arrays, whose size a
        generic plan does not know. Both settings end with the transaction.
        """
        async with self._read_session() as session:
            await session.execute(text("SET LOCAL plan_cache_mode = force_custom_plan"))
            await session.execute(text(f"SET LOCAL statement_timeout = {_BOUNDED_READ_TIMEOUT_MS}"))
            yield session

    async def iter_bounded_neighborhood(
        self,
        node_ids: list[str],
        depth: int,
        max_nodes: int,
        chunk_size: int = DEFAULT_NEIGHBORHOOD_CHUNK_SIZE,
        property_keys: list[str] | None = None,
    ) -> AsyncIterator[tuple[list, list]]:
        """Bounded breadth-first read in SQL, then node content one chunk at a time.

        Membership is ids only, one query per hop, stopping once ``max_nodes`` ids
        are held. Each chunk then reads its nodes and the edges from them to the
        nodes already handed out, in its own short session.
        """
        validate_bounded_neighborhood_args(depth, max_nodes, chunk_size)
        seeds = uid_list(unique_node_ids(node_ids))
        if not seeds:
            return
        async with self._bounded_read_session() as session:
            members = await self._select_bounded_members(session, seeds, depth, max_nodes)

        emitted: dict[int, NodeRecord] = {}
        for start in range(0, len(members), chunk_size):
            chunk_ids = members[start : start + chunk_size]
            async with self._bounded_read_session() as session:
                records = await self._nodes_by_id(session, chunk_ids)
                if not records:
                    continue
                found = [node_id for node_id in chunk_ids if node_id in records]
                emitted.update(records)
                rows = (
                    await session.execute(_CHUNK_EDGES, {"chunk": found, "emitted": list(emitted)})
                ).all()
                edges = await self._edge_tuples(session, rows, emitted)
            nodes = []
            for node_id in found:
                node_key, properties = graph_node(records[node_id])
                if property_keys is not None:
                    properties = {
                        key: value
                        for key, value in properties.items()
                        if key in ("name", "type") or key in property_keys
                    }
                nodes.append((node_key, properties))
            yield nodes, edges

    async def _select_bounded_members(
        self, session: AsyncSession, seeds: list[str], depth: int, max_nodes: int
    ) -> list[int]:
        """Member ids in order: existing seeds, then each hop round robin."""
        rows = await session.execute(
            text("SELECT uid, id FROM kg_node WHERE uid = ANY(:uids)"), {"uids": seeds}
        )
        ids = {row.uid: row.id for row in rows}
        members = [ids[uid] for uid in seeds if uid in ids][:max_nodes]
        reached = set(members)
        frontier = members
        for _ in range(depth):
            remaining = max_nodes - len(members)
            if not frontier or remaining < 1:
                break
            result = await session.execute(
                _BOUNDED_HOP, {"frontier": frontier, "max_nodes": max_nodes}
            )
            frontier = [row[0] for row in result.all() if row[0] not in reached][:remaining]
            reached.update(frontier)
            members.extend(frontier)
        return members

    async def delete_graph(self) -> None:
        """Delete every node and edge."""
        async with self._write_session() as session:
            await session.execute(text("DELETE FROM kg_node"))
            await session.execute(text("DELETE FROM kg_source"))
            await session.execute(text("DELETE FROM kg_run"))
            await session.execute(text("DELETE FROM kg_stamp"))
            await session.commit()

    async def _node_refs(self, where: str, params: dict) -> dict[str, list[tuple[str, Any]]]:
        """node id -> [(key, run)] of the refs ``where`` selects."""
        async with self._read_session() as session:
            rows = await session.execute(text(_NODE_REFS.format(where=where)), params)
            refs: dict[str, list[tuple[str, Any]]] = {}
            for row in rows:
                refs.setdefault(str(row.uid), []).append((_key(row), row.pipeline_run_id))
        return refs

    async def _edge_refs(
        self, where: str, params: dict
    ) -> dict[EdgeIdentity, list[tuple[str, Any]]]:
        """edge -> [(key, run)] of the refs ``where`` selects."""
        async with self._read_session() as session:
            rows = await session.execute(text(_EDGE_REFS.format(where=where)), params)
            refs: dict[EdgeIdentity, list[tuple[str, Any]]] = {}
            for row in rows:
                refs.setdefault(_edge(row), []).append((_key(row), row.pipeline_run_id))
        return refs

    @staticmethod
    def _keys(refs: dict) -> dict:
        return {artifact: [key for key, _ in pairs] for artifact, pairs in refs.items()}

    async def attach_node_source_refs(
        self, node_ids: list[str], source_ref_keys: list[str], pipeline_run_id: str | None = None
    ) -> None:
        """Attach every key to every node that exists; a node that does not is skipped."""
        if not source_ref_keys:
            return
        uids = uid_list(node_ids)
        async with self._write_session() as session:
            ids = (
                await session.execute(
                    text("SELECT id FROM kg_node WHERE uid = ANY(:uids)"), {"uids": uids}
                )
            ).scalars()
            pairs = [(row_id, key) for row_id in ids for key in source_ref_keys]
            await self._attach_refs(session, "node", pairs, pipeline_run_id)
            await session.commit()

    async def attach_edge_source_refs(
        self,
        edges: list[EdgeIdentity],
        source_ref_keys: list[str],
        pipeline_run_id: str | None = None,
    ) -> None:
        """Attach every key to every edge that exists; an edge that does not is skipped."""
        if not source_ref_keys or not edges:
            return
        async with self._write_session() as session:
            edge_ids = await self._edge_ids(session, edges)
            pairs = [(row_id, key) for row_id in edge_ids for key in source_ref_keys]
            await self._attach_refs(session, "edge", pairs, pipeline_run_id)
            await session.commit()

    async def _edge_ids(self, session: AsyncSession, edges: list[EdgeIdentity]) -> list[int]:
        """The ``kg_edge`` ids of the given edges that exist."""
        identities = await self._edge_identity_columns(session, edges)
        if not identities["sources"]:
            return []
        return [row.id for row in await session.execute(_SELECT_EDGE_IDS, identities)]

    async def _existing_source_ids(self, session: AsyncSession, keys: list[str]) -> list[int]:
        parsed = [parse_source_ref_key(key) for key in dict.fromkeys(keys)]
        rows = await session.execute(
            _EXISTING_SOURCES,
            {
                "datasets": [ref.dataset_id for ref in parsed],
                "documents": [ref.data_id for ref in parsed],
                "chunks": [ref.chunk_id for ref in parsed],
            },
        )
        return list(rows.scalars())

    async def remove_node_source_refs(
        self, node_ids: list[str], source_ref_keys: list[str]
    ) -> None:
        """Remove the given refs from the given nodes; the nodes stay."""
        if not source_ref_keys:
            return
        async with self._write_session() as session:
            sources = await self._existing_source_ids(session, source_ref_keys)
            runs = (
                await session.execute(
                    text("""
                        DELETE FROM kg_node_ref r USING kg_node n
                        WHERE n.id = r.node_id AND n.uid = ANY(:uids) AND r.source = ANY(:sources)
                        RETURNING r.run
                    """),
                    {"uids": uid_list(node_ids), "sources": sources},
                )
            ).scalars()
            await self._delete_unused_lookups(session, sources, list(runs))
            await session.commit()

    async def remove_edge_source_refs(
        self, edges: list[EdgeIdentity], source_ref_keys: list[str]
    ) -> None:
        """Remove the given refs from the given edges; the edges stay."""
        if not source_ref_keys or not edges:
            return
        async with self._write_session() as session:
            sources = await self._existing_source_ids(session, source_ref_keys)
            edge_ids = await self._edge_ids(session, edges)
            runs = (
                await session.execute(
                    text(
                        "DELETE FROM kg_edge_ref WHERE edge_id = ANY(:ids) "
                        "AND source = ANY(:sources) RETURNING run"
                    ),
                    {"ids": edge_ids, "sources": sources},
                )
            ).scalars()
            await self._delete_unused_lookups(session, sources, list(runs))
            await session.commit()

    async def delete_edge_triples(self, edges: list[EdgeIdentity]) -> None:
        """Delete edges by (source, target, relationship); the end nodes stay."""
        if not edges:
            return
        async with self._write_session() as session:
            identities = await self._edge_identity_columns(session, edges)
            if not identities["sources"]:
                return
            edge_ids = [row.id for row in await session.execute(_SELECT_EDGE_IDS, identities)]
            refs = (
                await session.execute(
                    text("SELECT DISTINCT source, run FROM kg_edge_ref WHERE edge_id = ANY(:ids)"),
                    {"ids": edge_ids},
                )
            ).all()
            await session.execute(
                text("DELETE FROM kg_edge WHERE id = ANY(:ids)"), {"ids": edge_ids}
            )
            await self._delete_unused_lookups(
                session, [ref.source for ref in refs], [ref.run for ref in refs]
            )
            await session.commit()

    async def _edge_identity_columns(
        self, session: AsyncSession, edges: Iterable[EdgeIdentity]
    ) -> dict[str, list]:
        """``kg_node`` ids of edge identities whose ends are stored, as three columns."""
        identities = {
            (str(edge.source_id), str(edge.target_id), str(edge.relationship_name))
            for edge in edges
        }
        ends = await self._nodes_by_uid(
            session, uid_list(uid for identity in identities for uid in identity[:2])
        )
        ids = {str(uid): record.id for uid, record in ends.items()}
        columns: dict[str, list] = {"sources": [], "targets": [], "names": []}
        for source_id, target_id, relationship_name in sorted(identities):
            if source_id in ids and target_id in ids:
                columns["sources"].append(ids[source_id])
                columns["targets"].append(ids[target_id])
                columns["names"].append(relationship_name)
        return columns

    async def get_node_delete_data(self, node_ids: list[str]) -> dict[str, NodeDeleteData]:
        uids = uid_list(node_ids)
        if not uids:
            return {}
        async with self._read_session() as session:
            records = await self._nodes_by_uid(session, uids)
        refs = await self._node_refs("n.uid = ANY(:uids)", {"uids": uids})
        data = {}
        for uid, record in records.items():
            pairs = refs.get(str(uid), [])
            provenance = provenance_fields([key for key, _ in pairs], [run for _, run in pairs])
            data[str(uid)] = NodeDeleteData(
                node_id=str(uid),
                node_type=record.type.name,
                indexed_fields=rebuilt_properties.index_fields_of(record.properties),
                node_properties=record.node,
                source_ref_keys=provenance.source_ref_keys,
                source_dataset_ids=provenance.source_dataset_ids,
                source_run_ids=provenance.source_run_ids,
                source_run_refs=provenance.source_run_refs,
            )
        return data

    async def get_edge_delete_data(
        self, edges: list[EdgeIdentity]
    ) -> dict[EdgeIdentity, EdgeDeleteData]:
        # Imported here: the modules layer's package imports lead back to this adapter.
        from cognee.modules.graph.utils.prepare_edges_for_storage import get_edge_retrieval_text

        if not edges:
            return {}
        async with self._read_session() as session:
            identities = await self._edge_identity_columns(session, edges)
            if not identities["sources"]:
                return {}
            rows = (
                await session.execute(
                    text("""
                        SELECT e.id, e.source_id, e.target_id, e.relationship_name, e.props,
                               e.updated_at, e.rebuilt
                        FROM unnest(CAST(:sources AS int8[]), CAST(:targets AS int8[]),
                                    CAST(:names AS text[])) AS w(s, t, r)
                        JOIN kg_edge e ON e.source_id = w.s AND e.target_id = w.t
                                      AND e.relationship_name = w.r
                    """),
                    identities,
                )
            ).all()
            built = await self._edge_tuples(session, rows)
        edge_ids = [row.id for row in rows]
        refs = await self._edge_refs("e.id = ANY(:ids)", {"ids": edge_ids})
        data = {}
        for source, target, relationship_name, properties in built:
            edge = EdgeIdentity(source, target, relationship_name)
            pairs = refs.get(edge, [])
            provenance = provenance_fields([key for key, _ in pairs], [run for _, run in pairs])
            data[edge] = EdgeDeleteData(
                edge=edge,
                edge_text=get_edge_retrieval_text(properties.get("edge_text"), relationship_name),
                edge_properties=properties,
                source_ref_keys=provenance.source_ref_keys,
                source_dataset_ids=provenance.source_dataset_ids,
                source_run_ids=provenance.source_run_ids,
                source_run_refs=provenance.source_run_refs,
            )
        return data

    async def find_nodes_by_source_ref(self, source_ref_key: str) -> list[str]:
        return list(await self._node_refs(_BY_SOURCE, _key_parameters(source_ref_key)))

    async def find_edges_by_source_ref(self, source_ref_key: str) -> list[EdgeIdentity]:
        return list(await self._edge_refs(_BY_SOURCE, _key_parameters(source_ref_key)))

    async def find_node_source_refs_by_dataset(self, dataset_id: str) -> dict[str, list[str]]:
        return self._keys(await self._node_refs(_BY_DATASET, {"dataset": UUID(str(dataset_id))}))

    async def find_edge_source_refs_by_dataset(
        self, dataset_id: str
    ) -> dict[EdgeIdentity, list[str]]:
        return self._keys(await self._edge_refs(_BY_DATASET, {"dataset": UUID(str(dataset_id))}))

    async def find_node_source_refs_by_data(
        self, dataset_id: str, data_id: str
    ) -> dict[str, list[str]]:
        """The refs one dataset document owns on nodes (its document key and its chunk
        keys), found through the source rows of that document."""
        params = {"dataset": UUID(str(dataset_id)), "document": UUID(str(data_id))}
        return self._keys(await self._node_refs(_BY_DOCUMENT, params))

    async def find_edge_source_refs_by_data(
        self, dataset_id: str, data_id: str
    ) -> dict[EdgeIdentity, list[str]]:
        """The refs one dataset document owns on edges; see the node lookup."""
        params = {"dataset": UUID(str(dataset_id)), "document": UUID(str(data_id))}
        return self._keys(await self._edge_refs(_BY_DOCUMENT, params))

    async def find_edge_texts_in_use(self, edge_texts: list[str]) -> set[str]:
        """Which of ``edge_texts`` a stored edge still has as its retrieval text.

        ``get_edge_retrieval_text`` decides, on the edges the query returns. The
        query narrows exactly: an edge with a stored text is returned when that text
        (after a chunk's prefix) is asked for, one without a text when its
        relationship name is, and one whose text is the template
        ``<source> <relationship> <target>.`` when its relationship phrase occurs in
        an asked text. An edge text that is not a string has no SQL form, so every
        such edge is returned.
        """
        from cognee.modules.graph.utils.prepare_edges_for_storage import get_edge_retrieval_text

        wanted = set(edge_texts)
        if not wanted:
            return set()
        stored_text = (
            f"CASE WHEN e.rebuilt & {rebuilt_properties.CONTAINS_PREFIX_REMOVED} <> 0 "
            f"THEN 'Document chunk mentions ' || {_NAME_OF_TARGET} || ': ' "
            "|| (e.props->>'edge_text') ELSE e.props->>'edge_text' END"
        )
        phrase = (
            "COALESCE(NULLIF(replace(btrim(e.relationship_name, :whitespace), '_', ' '), ''), "
            "'related to')"
        )
        async with self._read_session() as session:
            is_utf8 = (
                await session.execute(
                    text(
                        "SELECT pg_encoding_to_char(encoding) = 'UTF8' FROM pg_database "
                        "WHERE datname = current_database()"
                    )
                )
            ).scalar()
            # In a single-byte encoding ``btrim`` works on bytes and the characters
            # ``str.strip()`` removes cannot all be sent, so every edge is read.
            narrowing = "" if is_utf8 else "OR true"
            rows = (
                await session.execute(
                    text(f"""
                        SELECT e.source_id, e.target_id, e.relationship_name, e.props,
                               e.updated_at, e.rebuilt
                        FROM kg_edge e
                        JOIN kg_node tn ON tn.id = e.target_id
                        JOIN kg_node_type tt ON tt.id = tn.type
                        WHERE btrim({stored_text}, :whitespace) = ANY(:texts)
                           OR (
                               e.rebuilt & {rebuilt_properties.TEMPLATE_TEXT} = 0
                               AND COALESCE(NULLIF(btrim(e.props->>'edge_text', :whitespace), ''),
                                            btrim(e.relationship_name, :whitespace)) = ANY(:texts)
                           )
                           OR (
                               e.rebuilt & {rebuilt_properties.TEMPLATE_TEXT} <> 0
                               AND EXISTS (
                                   SELECT 1 FROM unnest(CAST(:texts AS text[])) AS asked(text)
                                   WHERE strpos(asked.text, ' ' || {phrase} || ' ') > 0
                               )
                           )
                           OR jsonb_typeof(e.props->'edge_text') NOT IN ('string', 'null')
                           {narrowing}
                    """),
                    {
                        "texts": sorted(wanted),
                        "whitespace": python_whitespace() if is_utf8 else " ",
                    },
                )
            ).all()
            edges = await self._edge_tuples(session, rows)
        in_use = set()
        for _, _, relationship_name, properties in edges:
            edge_text = get_edge_retrieval_text(properties.get("edge_text"), relationship_name)
            if edge_text in wanted:
                in_use.add(edge_text)
        return in_use

    async def find_node_source_refs_by_pipeline_run(
        self, pipeline_run_id: str
    ) -> dict[str, list[str]]:
        return self._keys(await self._node_refs(_BY_RUN, {"run": UUID(str(pipeline_run_id))}))

    async def find_edge_source_refs_by_pipeline_run(
        self, pipeline_run_id: str
    ) -> dict[EdgeIdentity, list[str]]:
        return self._keys(await self._edge_refs(_BY_RUN, {"run": UUID(str(pipeline_run_id))}))

    async def set_graph_metadata(self, metadata: dict[str, str]) -> None:
        """Upsert graph-level metadata keys."""
        if not metadata:
            return
        rows = [{"key": str(key), "value": str(value)} for key, value in sorted(metadata.items())]
        async with self._write_session() as session:
            await session.execute(
                text("""
                    INSERT INTO kg_metadata (key, value) VALUES (:key, :value)
                    ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
                """),
                rows,
            )
            await session.commit()

    async def get_graph_metadata(self) -> dict[str, str]:
        """Every graph-level metadata key and value."""
        async with self._read_session() as session:
            rows = await session.execute(text("SELECT key, value FROM kg_metadata"))
            return {row.key: row.value for row in rows}

    async def remove_belongs_to_set_tags(
        self, tags: list[str], node_ids: list[str] | None = None
    ) -> None:
        """Strip ``tags`` from each node's ``belongs_to_set`` list; ``node_ids`` scopes it."""
        if not tags or (node_ids is not None and not node_ids):
            return
        scope = "" if node_ids is None else "AND n.uid = ANY(:uids)"
        params: dict[str, Any] = {"tags": list(tags)}
        if node_ids is not None:
            params["uids"] = uid_list(node_ids)
        async with self._write_session() as session:
            await session.execute(
                text(f"""
                    UPDATE kg_node n
                       SET props = jsonb_set(COALESCE(n.props, '{{}}'::jsonb), '{{belongs_to_set}}',
                        (SELECT COALESCE(jsonb_agg(tag), '[]'::jsonb)
                           FROM jsonb_array_elements({_BELONGS_TO_SET}) AS tag
                          WHERE NOT (tag #>> '{{}}' = ANY(:tags))))
                      FROM kg_node_type t
                     WHERE t.id = n.type AND jsonb_typeof({_BELONGS_TO_SET}) = 'array'
                       AND {_BELONGS_TO_SET} ?| CAST(:tags AS text[]) {scope}
                """),
                params,
            )
            await session.commit()

    async def get_triplets_batch(self, offset: int, limit: int) -> list[dict[str, Any]]:
        """One page of source-edge-target triplets, in edge identity order."""
        if offset < 0:
            raise ValueError(f"Offset must be non-negative, got {offset}")
        if limit < 0:
            raise ValueError(f"Limit must be non-negative, got {limit}")
        async with self._read_session() as session:
            rows = (
                await session.execute(
                    text(f"""
                        SELECT {_EDGE_COLUMNS} FROM kg_edge e
                        JOIN kg_node s ON s.id = e.source_id JOIN kg_node g ON g.id = e.target_id
                        ORDER BY s.uid, g.uid, e.relationship_name OFFSET :offset LIMIT :limit
                    """),
                    {"offset": offset, "limit": limit},
                )
            ).all()
            known: dict[int, NodeRecord] = {}
            edges = await self._edge_tuples(session, rows, known)
        by_uid = {record.node["id"]: record.node for record in known.values()}
        return [
            {
                "start_node": by_uid[source],
                "relationship_properties": {"relationship_name": relationship, **properties},
                "end_node": by_uid[target],
            }
            for source, target, relationship, properties in edges
        ]
