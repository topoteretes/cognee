"""Convert a Postgres graph from the previous graph tables to the ``kg_*`` tables.

The previous layout kept a Postgres graph in ``graph_node``, ``graph_edge``, two
source-ref tables and ``graph_metadata``. ``PostgresDemoAdapter``
(``databases/graph/postgres_demo``) keeps the same data in the ``kg_*`` tables: one
row per node, edges between integer ids, source refs of three integers, and lookups
for classes, stamps, sources and runs. This migration builds the new tables next to
the old ones and drops the old ones last.

What it converts: the graph tables of the schema the graph engine's connection
resolves (``current_schema()``: the dataset's own schema with the shared handlers,
``public`` otherwise), when ``graph_node`` is there. Vectors are not touched: pgvector
keeps its own tables, also when they are in the same schema; their indexes become
1-bit through ``pgvector_bit_indexes`` and the edge-text collection is removed by
``remove_edge_text_vectors``.

How a node and an edge are stored. The adapter can rebuild some properties
instead of storing them. The SQL here applies only the parts that it can decide
exactly without the Python classes, so every read returns what the previous
layout returned:

* a node: its class's text field moves to ``text``, integer write times to
  ``created_at``/``updated_at``, and the five source stamps to a ``kg_stamp`` row
  when all five are present, each a string or null, and one is not null. Class
  defaults are not computed (they come from the live classes), so the classes
  this migration registers have none and keep every property in ``props``.
* an edge: the copies of its ends and of its relationship name, the default
  feedback weight, the "Document chunk mentions <name>: " prefix of a chunk's
  ``contains`` text and an ``updated_at`` of the usual form are rebuilt on read.
  The edge id and template edge texts are kept as stored (rebuilding them needs
  Python).
* source refs: one ``kg_source`` row per document or chunk ref, one ``kg_run``
  row per run. The per-write stamps and descriptions on node ref rows are
  dropped: nothing reads them.

How it runs, sized for a large dataset on a small server. All copying is
``INSERT ... SELECT`` inside Postgres in batches of ``_BATCH_ROWS`` rows of the
table being read, walking its primary key, each batch in its own transaction;
only batch bounds, counts and collection names reach this process. Each batch
records how far its step got in ``kg_conversion`` in the same transaction, so a
run that stops continues where it stopped. The lookup indexes are built once, after
the copy. The last transaction compares the
row counts of old and new and drops every old table with ``kg_conversion``. Until
that commit nothing of the old layout is changed, and ``PostgresDemoAdapter`` refuses
the schema while ``graph_node`` exists (``PostgresGraphPreviousLayoutError``), so a dataset
whose conversion stopped or failed keeps its old tables complete and is converted
by the next run.

Only a dataset ``PostgresDemoAdapter`` serves is converted
(``MigrationContext.graph_is_postgres_demo``): a graph adapter another package
registers for the provider may keep tables of these names, and they stay as they are.

The runner holds its cross-process migration lock around the chain, but a process of
an older release may still write to the previous tables while they are copied. Such a
write is caught before anything is dropped: the last transaction takes the previous
layout's graph write lock and an exclusive lock on every table it drops (so no write is
in flight or can start until it ends), and counts, in the same scan as each table's
rows, the row versions written by a transaction that had not committed when the
conversion started: one that was running then, or a later one. Transactions that
committed before the start do not count, however long another transaction has been
open on the server. Any such row version, or a count that differs, means the copy
cannot be trusted: nothing is dropped, the new tables are emptied and the next run
copies again.

The last transaction also marks the schema as converted (``kg_current_layout``, the
mark ``PostgresDemoAdapter`` reads). A process of an older release that opens the
dataset afterwards creates its tables again, empty: with the mark there, the adapter
serves the converted graph and this migration leaves the schema alone. What such a
process writes stays in its own tables.

There is no way back: a downgrade would have to rebuild properties only Python
rebuilds, so the entry has no ``down``. The SQL is a frozen snapshot: nothing is
imported from the adapter.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from cognee.modules.migrations.migration import MigrationContext
from cognee.shared.logging_utils import get_logger

logger = get_logger("migration.postgres_graph_kg_tables")

# Rows of the table being read per transaction.
_BATCH_ROWS = 5000
# Progress is logged once per this many batches, and at the end of every step.
_LOG_EVERY_BATCHES = 100

_OLD_GRAPH_TABLES = (
    "graph_edge_source_ref",
    "graph_node_source_ref",
    "graph_edge",
    "graph_node",
    "graph_metadata",
)
_SOURCE_STAMPS = (
    "source_pipeline",
    "source_task",
    "source_node_set",
    "source_user",
    "source_content_hash",
)
# The advisory lock every graph write of the previous layout takes for its transaction.
_FROZEN_GRAPH_WRITE_LOCK_KEY = 5522063

# The adapter's tables as they were when this migration was written. Its lookup
# indexes are created after the copy (``_LOOKUP_INDEXES``); the unique ones are
# needed by the copy's ``ON CONFLICT`` and are created with the tables.
_TABLES = (
    """CREATE TABLE IF NOT EXISTS kg_node_type (
        id int4 GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        name text NOT NULL, text_field text, defaults jsonb NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS kg_stamp (
        id int4 GENERATED ALWAYS AS IDENTITY PRIMARY KEY, stamps jsonb NOT NULL UNIQUE)""",
    """CREATE TABLE IF NOT EXISTS kg_run (
        id int4 GENERATED ALWAYS AS IDENTITY PRIMARY KEY, pipeline_run_id uuid NOT NULL UNIQUE)""",
    """CREATE TABLE IF NOT EXISTS kg_source (
        id int4 GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        dataset_id uuid NOT NULL, data_id uuid NOT NULL, chunk_id uuid)""",
    """CREATE TABLE IF NOT EXISTS kg_node (
        id int8 GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        uid text NOT NULL UNIQUE, type int4 NOT NULL REFERENCES kg_node_type,
        text text, props jsonb, stamp int4 REFERENCES kg_stamp,
        created_at int8, updated_at int8)""",
    """CREATE TABLE IF NOT EXISTS kg_edge (
        id int8 GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        source_id int8 NOT NULL REFERENCES kg_node ON DELETE CASCADE,
        target_id int8 NOT NULL REFERENCES kg_node ON DELETE CASCADE,
        relationship_name text NOT NULL, props jsonb, updated_at timestamptz(0),
        rebuilt int2 NOT NULL DEFAULT 0, UNIQUE (source_id, target_id, relationship_name))""",
    """CREATE TABLE IF NOT EXISTS kg_node_ref (
        node_id int8 NOT NULL REFERENCES kg_node ON DELETE CASCADE,
        source int4 NOT NULL REFERENCES kg_source, run int4 REFERENCES kg_run,
        PRIMARY KEY (node_id, source))""",
    """CREATE TABLE IF NOT EXISTS kg_edge_ref (
        edge_id int8 NOT NULL REFERENCES kg_edge ON DELETE CASCADE,
        source int4 NOT NULL REFERENCES kg_source, run int4 REFERENCES kg_run,
        PRIMARY KEY (edge_id, source))""",
    "CREATE TABLE IF NOT EXISTS kg_metadata (key text PRIMARY KEY, value text NOT NULL)",
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS kg_source_document_idx "
        "ON kg_source (dataset_id, data_id) WHERE chunk_id IS NULL"
    ),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS kg_source_chunk_idx "
        "ON kg_source (dataset_id, data_id, chunk_id) WHERE chunk_id IS NOT NULL"
    ),
    # Rows of the previous tables the new ones cannot hold, kept as they were stored.
    """CREATE TABLE IF NOT EXISTS kg_conversion_left_out (
        source text NOT NULL, reason text NOT NULL, row jsonb NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS kg_conversion (
        step text PRIMARY KEY, last_key text[], done boolean NOT NULL DEFAULT false)""",
)
# The tables that hold data; at the start of a conversion they must be empty.
_DATA_TABLES = (
    "kg_node",
    "kg_edge",
    "kg_node_ref",
    "kg_edge_ref",
    "kg_node_type",
    "kg_metadata",
)
_LOOKUP_INDEXES = (
    ("kg_node_type_idx", "kg_node (type)"),
    ("kg_node_stamp_idx", "kg_node (stamp)"),
    ("kg_edge_target_idx", "kg_edge (target_id)"),
    ("kg_node_ref_source_idx", "kg_node_ref (source)"),
    ("kg_node_ref_run_idx", "kg_node_ref (run)"),
    ("kg_edge_ref_source_idx", "kg_edge_ref (source)"),
    ("kg_edge_ref_run_idx", "kg_edge_ref (run)"),
)

# The adapter's mark of a schema whose graph is in the current layout.
_MARK_CURRENT_LAYOUT = "CREATE TABLE IF NOT EXISTS kg_current_layout ()"

_HAS_TABLE = """
    SELECT EXISTS (
        SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = current_schema() AND c.relname = :name
    )
"""


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


@dataclass(frozen=True)
class _Walk:
    """A table read in primary-key order, one batch at a time."""

    table: str
    key: tuple[str, ...]


_NODES = _Walk("graph_node", ("id",))
_EDGES = _Walk("graph_edge", ("source_id", "target_id", "relationship_name"))
_NODE_REFS = _Walk("graph_node_source_ref", ("node_id", "source_ref_key"))
_EDGE_REFS = _Walk(
    "graph_edge_source_ref", ("source_id", "target_id", "relationship_name", "source_ref_key")
)


def _row(alias: str, columns: tuple[str, ...]) -> str:
    return "(" + ", ".join(f"{alias}.{column}" for column in columns) + ")"


def _parameters(prefix: str, count: int) -> str:
    return "(" + ", ".join(f":{prefix}{index}" for index in range(count)) + ")"


def _bind(prefix: str, values: tuple | list) -> dict:
    return {f"{prefix}{index}": value for index, value in enumerate(values)}


def _batch_range(alias: str, walk: _Walk, after: list | None) -> str:
    """The rows of one batch: past the previous batch's last key, up to this one's."""
    row = _row(alias, walk.key)
    upper = f"{row} <= {_parameters('upper', len(walk.key))}"
    if after is None:
        return upper
    return f"{row} > {_parameters('after', len(walk.key))} AND {upper}"


def _batch(walk: _Walk, alias: str, after: list | None, columns: str = "*") -> str:
    """One batch of ``walk.table`` as a subquery named ``alias``.

    The range holds at most ``:batch_rows`` rows, since its upper bound is the key that
    many rows past ``after``. The ``LIMIT`` says so to the planner, which cannot estimate
    a range over a row of columns: without it, it expects a large share of the table
    and joins the batch to whole-table scans, which every batch then pays again.
    """
    order = ", ".join(f"{alias}.{column}" for column in walk.key)
    return (
        f"(SELECT {columns} FROM {walk.table} {alias} WHERE {_batch_range(alias, walk, after)} "
        f"ORDER BY {order} LIMIT :batch_rows) AS {alias}"
    )


def _next_bound(walk: _Walk, after: list | None) -> str:
    """The last key of the next batch, as text; no row when the table is done."""
    key = ", ".join(walk.key)
    where = "" if after is None else f"WHERE ({key}) > {_parameters('after', len(walk.key))}"
    return f"""
        SELECT {", ".join(f"{column}::text" for column in walk.key)}
        FROM (SELECT {key} FROM {walk.table} {where} ORDER BY {key} LIMIT :batch_rows) AS batch
        ORDER BY {", ".join(f"{column} DESC" for column in walk.key)}
        LIMIT 1
    """


# --- nodes -------------------------------------------------------------------------


# Whether a property holds an integer, as ``rebuilt_properties`` moves a write time.
def _is_integer(column: str) -> str:
    return (
        f"(jsonb_typeof(g.properties -> '{column}') = 'number' "
        f"AND (g.properties ->> '{column}') ~ '^-?[0-9]{{1,18}}$')"
    )


_STAMP_KEYS = "ARRAY[" + ", ".join(f"'{stamp}'" for stamp in _SOURCE_STAMPS) + "]"
# A node's stamps go to a ``kg_stamp`` row when all five are there, each a string or
# null, and one is not null; otherwise they stay in its properties as they are.
# Stamps longer than a ``kg_stamp`` unique-index entry can hold stay in the node's
# properties instead, which the adapter reads back the same way.
_STAMP_SIZE = (
    "octet_length(("
    + " || ".join(f"COALESCE(g.properties ->> '{stamp}', '')" for stamp in _SOURCE_STAMPS)
    + ")) <= 2000"
)
_STAMPED = (
    f"(g.properties ?& {_STAMP_KEYS} AND "
    + " AND ".join(
        f"jsonb_typeof(g.properties -> '{stamp}') IN ('string', 'null')" for stamp in _SOURCE_STAMPS
    )
    + " AND NOT ("
    + " AND ".join(f"jsonb_typeof(g.properties -> '{stamp}') = 'null'" for stamp in _SOURCE_STAMPS)
    + ") AND "
    + _STAMP_SIZE
    + ")"
)
_STAMP_ARRAY = (
    "jsonb_build_array(" + ", ".join(f"g.properties -> '{stamp}'" for stamp in _SOURCE_STAMPS) + ")"
)
# The class's text field, when it moves to ``kg_node.text``: ``name`` is a column of
# its own in the old layout and always text; any other field when it holds a string.
_TEXT_MOVES = "(t.text_field <> 'name' AND jsonb_typeof(g.properties -> t.text_field) = 'string')"
_NODE_TEXT = (
    f"CASE WHEN t.text_field = 'name' THEN g.name "
    f"WHEN {_TEXT_MOVES} THEN g.properties ->> t.text_field END"
)
_NODE_PROPS = f"""
    NULLIF(
        (g.properties - (
            array_remove(ARRAY[
                CASE WHEN {_TEXT_MOVES} THEN t.text_field END,
                CASE WHEN {_is_integer("created_at")} THEN 'created_at' END,
                CASE WHEN {_is_integer("updated_at")} THEN 'updated_at' END
            ], NULL)
            || CASE WHEN {_STAMPED} THEN {_STAMP_KEYS} ELSE ARRAY[]::text[] END
        ))
        || CASE WHEN t.text_field = 'name' THEN '{{}}'::jsonb
                ELSE jsonb_build_object('name', g.name) END,
        '{{}}'::jsonb
    )
"""
# A node the new tables can hold: it has a class, and properties that are an object.
_NODE_HELD = "(g.type IS NOT NULL AND jsonb_typeof(g.properties) = 'object')"
_NODE_LEFT_OUT_REASON = (
    "CASE WHEN g.type IS NULL THEN 'node without a type' "
    "WHEN jsonb_typeof(COALESCE(g.properties, '{}'::jsonb)) <> 'object' "
    "THEN 'node whose properties are not a JSON object' END"
)
# One row per class name, with no defaults: a converted node keeps every property it
# has. Run once (``once``), into tables the conversion made, so the nodes can be joined
# to their row by name.
_INSERT_TYPES = """
    INSERT INTO kg_node_type (name, text_field, defaults)
    SELECT DISTINCT ON (g.type) g.type,
           CASE WHEN jsonb_typeof(g.properties -> 'metadata' -> 'index_fields' -> 0) = 'string'
                THEN g.properties -> 'metadata' -> 'index_fields' ->> 0 END,
           '{}'::jsonb
    FROM graph_node g
    WHERE g.type IS NOT NULL
    ORDER BY g.type, g.id
"""


def _node_batch(after: list | None) -> str:
    """One batch of ``graph_node`` rows, a missing properties object read as ``{}``."""
    return _batch(
        _NODES,
        "g",
        after,
        "g.id, g.name, g.type, COALESCE(g.properties, '{}'::jsonb) AS properties",
    )


def _insert_stamps(after: list | None) -> str:
    return f"""
        INSERT INTO kg_stamp (stamps)
        SELECT DISTINCT {_STAMP_ARRAY} FROM {_node_batch(after)}
        WHERE {_NODE_HELD} AND {_STAMPED}
        ON CONFLICT (stamps) DO NOTHING
    """


def _left_out(source: str, batch: str, alias: str, reason: str) -> str:
    """Keep the rows of a batch that ``reason`` (NULL for a row that is copied) names."""
    return f"""
        INSERT INTO kg_conversion_left_out (source, reason, row)
        SELECT {_literal(source)}, reason, to_jsonb(b) - 'reason'
        FROM (SELECT {alias}.*, {reason} AS reason FROM {batch}) AS b
        WHERE reason IS NOT NULL
    """


def _leave_out_nodes(after: list | None) -> str:
    return _left_out("graph_node", _batch(_NODES, "g", after), "g", _NODE_LEFT_OUT_REASON)


def _insert_nodes(after: list | None) -> str:
    return f"""
        INSERT INTO kg_node (uid, type, text, props, stamp, created_at, updated_at)
        SELECT g.id, t.id, {_NODE_TEXT}, {_NODE_PROPS}, st.id,
               CASE WHEN {_is_integer("created_at")} THEN (g.properties ->> 'created_at')::int8 END,
               CASE WHEN {_is_integer("updated_at")} THEN (g.properties ->> 'updated_at')::int8 END
        FROM {_node_batch(after)}
        JOIN kg_node_type t ON t.name = g.type
        LEFT JOIN kg_stamp st ON {_STAMPED} AND st.stamps = {_STAMP_ARRAY}
        WHERE {_NODE_HELD}
        ORDER BY g.id
        ON CONFLICT (uid) DO NOTHING
    """


# --- edges -------------------------------------------------------------------------

_EDGE_TIME_PATTERN = "^[1-9][0-9]{3}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01]) ([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]$"
_EDGE_TIME_TEXT = "(e.properties ->> 'updated_at')"
# An ``updated_at`` in the form ``rebuilt_properties`` rebuilds (``%Y-%m-%d %H:%M:%S``,
# UTC) and a real date, as a time; otherwise NULL and the property stays.
_EDGE_TIME = f"""
    CASE WHEN jsonb_typeof(e.properties -> 'updated_at') = 'string'
              AND {_EDGE_TIME_TEXT} ~ '{_EDGE_TIME_PATTERN}' THEN
        CASE WHEN substr({_EDGE_TIME_TEXT}, 9, 2)::int <= extract(day FROM (
                 make_date(substr({_EDGE_TIME_TEXT}, 1, 4)::int, substr({_EDGE_TIME_TEXT}, 6, 2)::int, 1)
                 + interval '1 month' - interval '1 day'))
             THEN make_timestamptz(
                 substr({_EDGE_TIME_TEXT}, 1, 4)::int, substr({_EDGE_TIME_TEXT}, 6, 2)::int,
                 substr({_EDGE_TIME_TEXT}, 9, 2)::int, substr({_EDGE_TIME_TEXT}, 12, 2)::int,
                 substr({_EDGE_TIME_TEXT}, 15, 2)::int, substr({_EDGE_TIME_TEXT}, 18, 2)::int,
                 'UTC')
        END
    END
"""
# The target's name as the previous layout had it: the class's text when its text field
# is ``name``, else the ``name`` property the nodes step wrote from the old column.
_TARGET_NAME = "(CASE WHEN tt.text_field = 'name' THEN tn.text ELSE tn.props ->> 'name' END)"
_CONTAINS_PREFIX = f"('Document chunk mentions ' || {_TARGET_NAME} || ': ')"
_PREFIX_REMOVED = f"""
    (st.name = 'DocumentChunk' AND e.relationship_name = 'contains'
     AND jsonb_typeof(e.properties -> 'edge_text') = 'string'
     AND left(e.properties ->> 'edge_text', length({_CONTAINS_PREFIX})) = {_CONTAINS_PREFIX})
"""
# The ``rebuilt_properties`` bits of ``kg_edge.rebuilt`` this migration sets: a property
# equal to what the edge's columns give, the default feedback weight, the removed prefix.
_REBUILT = {
    "source_node_id": (1, "e.properties -> 'source_node_id' = to_jsonb(e.source_id)"),
    "target_node_id": (2, "e.properties -> 'target_node_id' = to_jsonb(e.target_id)"),
    "relationship_name": (
        4,
        "e.properties -> 'relationship_name' = to_jsonb(e.relationship_name)",
    ),
    "feedback_weight": (16, "e.properties -> 'feedback_weight' = '0.5'::jsonb"),
}
_PREFIX_REMOVED_BIT = 64


_EDGE_LEFT_OUT_REASON = (
    "CASE WHEN NOT EXISTS (SELECT 1 FROM kg_node n WHERE n.uid = e.source_id) "
    "THEN 'edge whose source node is missing' "
    "WHEN NOT EXISTS (SELECT 1 FROM kg_node n WHERE n.uid = e.target_id) "
    "THEN 'edge whose target node is missing' "
    "WHEN jsonb_typeof(COALESCE(e.properties, '{}'::jsonb)) <> 'object' "
    "THEN 'edge whose properties are not a JSON object' END"
)


def _leave_out_edges(after: list | None) -> str:
    """Edges the new tables cannot hold: an end that was not copied (the previous
    layout's foreign keys were missing, or the node was left out), or properties that
    are not an object."""
    return _left_out("graph_edge", _batch(_EDGES, "e", after), "e", _EDGE_LEFT_OUT_REASON)


def _insert_edges(after: list | None) -> str:
    removed = ", ".join(
        f"CASE WHEN {condition} THEN '{key}' END" for key, (_, condition) in _REBUILT.items()
    )
    bits = " | ".join(
        f"CASE WHEN {condition} THEN {bit} ELSE 0 END" for bit, condition in _REBUILT.values()
    )
    edge_columns = (
        "e.source_id, e.target_id, e.relationship_name, "
        "COALESCE(e.properties, '{}'::jsonb) AS properties"
    )
    return f"""
        INSERT INTO kg_edge (source_id, target_id, relationship_name, props, updated_at, rebuilt)
        SELECT sn.id, tn.id, e.relationship_name,
               NULLIF(
                   CASE WHEN {_PREFIX_REMOVED}
                        THEN jsonb_set(stripped, '{{edge_text}}', to_jsonb(
                            substr(e.properties ->> 'edge_text', length({_CONTAINS_PREFIX}) + 1)))
                        ELSE stripped END,
                   '{{}}'::jsonb),
               edge_time,
               ({bits} | CASE WHEN {_PREFIX_REMOVED} THEN {_PREFIX_REMOVED_BIT} ELSE 0 END)::int2
        FROM {_batch(_EDGES, "e", after, edge_columns)}
        JOIN kg_node sn ON sn.uid = e.source_id
        JOIN kg_node tn ON tn.uid = e.target_id
        JOIN kg_node_type st ON st.id = sn.type
        JOIN kg_node_type tt ON tt.id = tn.type
        CROSS JOIN LATERAL (SELECT {_EDGE_TIME} AS edge_time) AS edge_time
        CROSS JOIN LATERAL (
            SELECT e.properties
                   - array_remove(ARRAY[{removed},
                         CASE WHEN edge_time IS NOT NULL THEN 'updated_at' END], NULL)
                   AS stripped
        ) AS kept
        WHERE jsonb_typeof(e.properties) = 'object'
        ORDER BY e.source_id, e.target_id, e.relationship_name
        ON CONFLICT DO NOTHING
    """


# --- source refs ---------------------------------------------------------------------

# The key formats are frozen: what every release stored (``make_source_ref_key`` and
# ``make_chunk_source_ref_key`` write canonical lower-case uuids; the adapter parsed
# every key it attached, so it never stored another form):
#   source_ref:v1:<dataset id>:<data id>
#   source_ref:v2:<dataset id>:<data id>:<chunk id>
# A key or run of another form cannot become a ``kg_source`` / ``kg_run`` row and is
# left out with its row.
_UUID_TEXT = "[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_KEY_OK = (
    f"(r.source_ref_key ~ '^source_ref:v1:{_UUID_TEXT}:{_UUID_TEXT}$' "
    f"OR r.source_ref_key ~ '^source_ref:v2:{_UUID_TEXT}:{_UUID_TEXT}:{_UUID_TEXT}$')"
)
# A run id of either case (the adapter wrote ``str(UUID)``; Postgres reads both).
_RUN_OK = f"(r.pipeline_run_id IS NULL OR r.pipeline_run_id ~* '^{_UUID_TEXT}$')"
# How a ref finds its owner in the new tables, and the reason when it has none.
_REF_OWNERS = {
    "graph_node_source_ref": (
        "LEFT JOIN kg_node n ON n.uid = b.node_id",
        "n.id",
        "source row whose node is missing",
    ),
    "graph_edge_source_ref": (
        (
            "LEFT JOIN LATERAL (SELECT ke.id FROM kg_node sn "
            "JOIN kg_node tn ON tn.uid = b.target_id "
            "JOIN kg_edge ke ON ke.source_id = sn.id AND ke.target_id = tn.id "
            "AND ke.relationship_name = b.relationship_name "
            "WHERE sn.uid = b.source_id) AS ke ON true"
        ),
        "ke.id",
        "source row whose edge is missing",
    ),
}


def _parsed_refs(walk: _Walk, after: list | None) -> str:
    """The batch's refs whose key and run the new tables can hold, the key taken apart."""
    owner = ", ".join(f"r.{column}" for column in walk.key[:-1])
    return f"""
        SELECT {owner}, r.position,
               split_part(r.source_ref_key, ':', 3)::uuid AS dataset_id,
               split_part(r.source_ref_key, ':', 4)::uuid AS data_id,
               CASE WHEN r.source_ref_key LIKE 'source_ref:v2:%'
                    THEN split_part(r.source_ref_key, ':', 5)::uuid END AS chunk_id,
               r.pipeline_run_id::uuid AS run
        FROM {_batch(walk, "r", after)}
        WHERE {_KEY_OK} AND {_RUN_OK}
    """


def _insert_refs(walk: _Walk, after: list | None) -> list[str]:
    """The statements of one batch of refs: its sources, its runs, then in one statement
    its ref rows and the rows left out (one owner lookup serves both)."""
    parsed = _parsed_refs(walk, after)
    owner_join, owner_id, missing_reason = _REF_OWNERS[walk.table]
    target = (
        "kg_node_ref (node_id, source, run)"
        if walk is _NODE_REFS
        else "kg_edge_ref (edge_id, source, run)"
    )
    # Document refs and chunk refs are joined to their own unique index.
    refs = " UNION ALL ".join(
        f"""
        SELECT p.owner, s.id AS source, kr.id AS run, p.position
        FROM p
        JOIN kg_source s ON s.dataset_id = p.dataset_id AND s.data_id = p.data_id
             AND {condition}
        LEFT JOIN kg_run kr ON kr.pipeline_run_id = p.run
        """
        for condition in (
            "p.chunk_id IS NULL AND s.chunk_id IS NULL",
            "s.chunk_id = p.chunk_id",
        )
    )
    checked = f"""
        SELECT r.*, {_KEY_OK} AS key_ok, {_RUN_OK} AS run_ok FROM {_batch(walk, "r", after)}
    """
    return [
        f"""
        WITH p AS ({parsed})
        INSERT INTO kg_source (dataset_id, data_id, chunk_id)
        SELECT DISTINCT dataset_id, data_id, chunk_id FROM p
        ON CONFLICT DO NOTHING
        """,
        f"""
        WITH p AS ({parsed})
        INSERT INTO kg_run (pipeline_run_id)
        SELECT DISTINCT run FROM p WHERE run IS NOT NULL
        ON CONFLICT DO NOTHING
        """,
        f"""
        WITH b AS MATERIALIZED ({checked}),
        o AS MATERIALIZED (SELECT b.*, {owner_id} AS owner FROM b {owner_join}),
        kept AS (
            INSERT INTO kg_conversion_left_out (source, reason, row)
            SELECT {_literal(walk.table)},
                   CASE WHEN NOT o.key_ok THEN 'source ref key of no known format'
                        WHEN NOT o.run_ok THEN 'source row whose run id is not a uuid'
                        ELSE '{missing_reason}' END,
                   to_jsonb(o) - 'key_ok' - 'run_ok' - 'owner'
            FROM o WHERE NOT (o.key_ok AND o.run_ok) OR o.owner IS NULL
        ),
        p AS MATERIALIZED (
            SELECT o.owner, o.position,
                   split_part(o.source_ref_key, ':', 3)::uuid AS dataset_id,
                   split_part(o.source_ref_key, ':', 4)::uuid AS data_id,
                   CASE WHEN o.source_ref_key LIKE 'source_ref:v2:%'
                        THEN split_part(o.source_ref_key, ':', 5)::uuid END AS chunk_id,
                   o.pipeline_run_id::uuid AS run
            FROM o WHERE o.key_ok AND o.run_ok AND o.owner IS NOT NULL
        )
        INSERT INTO {target}
        SELECT owner, source, run FROM ({refs}) AS ref
        ORDER BY owner, position
        ON CONFLICT DO NOTHING
        """,
    ]


# --- running -----------------------------------------------------------------------


class _Conversion:
    """The conversion of one schema, and its recorded progress."""

    def __init__(self, engine: AsyncEngine, schema: str) -> None:
        self.engine = engine
        self.schema = schema

    @asynccontextmanager
    async def transaction(self):
        """A transaction in the converted schema."""
        async with self.engine.begin() as connection:
            await connection.execute(
                text("SELECT set_config('search_path', :path, true)"),
                {"path": _quote(self.schema)},
            )
            yield connection

    @staticmethod
    async def progress(connection: AsyncConnection, step: str) -> tuple[list | None, bool]:
        """(last key, done) recorded for a step; (None, False) when it has not started."""
        row = (
            await connection.execute(
                text("SELECT last_key, done FROM kg_conversion WHERE step = :step"),
                {"step": step},
            )
        ).first()
        return (None, False) if row is None else (row.last_key, row.done)

    @staticmethod
    async def record(
        connection: AsyncConnection, step: str, last_key: list | None, done: bool
    ) -> None:
        await connection.execute(
            text("""
                INSERT INTO kg_conversion (step, last_key, done)
                VALUES (:step, CAST(:last_key AS text[]), :done)
                ON CONFLICT (step) DO UPDATE SET last_key = EXCLUDED.last_key, done = EXCLUDED.done
            """),
            {"step": step, "last_key": last_key, "done": done},
        )

    async def once(self, step: str, statement: str, parameters: dict | None = None) -> None:
        """Run one statement as a step of its own, unless it is already done."""
        async with self.transaction() as connection:
            if (await self.progress(connection, step))[1]:
                return
            await connection.execute(text(statement), parameters or {})
            await self.record(connection, step, None, True)

    async def walk(self, step: str, walk: _Walk, statements_for, check=None) -> None:
        """Run ``statements_for(after)`` once per batch of ``walk``.

        Each batch is one transaction, which also records the batch's last key, so a
        stopped run continues after the last batch it committed.
        """
        async with self.transaction() as connection:
            after, done = await self.progress(connection, step)
        batches = 0
        while not done:
            async with self.transaction() as connection:
                # A batch commits with its progress row, so a commit lost in a crash only
                # repeats that batch: it need not wait for its WAL to reach the disk.
                await connection.execute(text("SET LOCAL synchronous_commit = off"))
                bound = (
                    await connection.execute(
                        text(_next_bound(walk, after)),
                        {"batch_rows": _BATCH_ROWS, **_bind("after", after or ())},
                    )
                ).first()
                if bound is None:
                    await self.record(connection, step, after, True)
                    done = True
                    continue
                parameters = {
                    "batch_rows": _BATCH_ROWS,
                    **_bind("after", after or ()),
                    **_bind("upper", tuple(bound)),
                }
                if check is not None:
                    await check(connection, after, parameters)
                for statement in statements_for(after):
                    await connection.execute(text(statement), parameters)
                after = list(bound)
                await self.record(connection, step, after, False)
            batches += 1
            if batches % _LOG_EVERY_BATCHES == 0:
                logger.info("%s, %s: %d batches done in this run", self.schema, step, batches)
        logger.info("%s, %s: finished (%d batches in this run)", self.schema, step, batches)


async def _has_table(connection: AsyncConnection, name: str) -> bool:
    return bool((await connection.execute(text(_HAS_TABLE), {"name": name})).scalar())


async def _start(conversion: _Conversion) -> None:
    """Create the new tables, or find the progress of an earlier run.

    A first run finds the data tables empty (``PostgresDemoAdapter`` refuses every
    write to a schema in the previous layout); rows there without a recorded conversion are of
    unknown origin, and nothing is mixed with them.
    """
    async with conversion.transaction() as connection:
        resuming = await _has_table(connection, "kg_conversion")
        for statement in _TABLES:
            await connection.execute(text(statement))
        if resuming:
            return
        for table in _DATA_TABLES:
            if (await connection.execute(text(f"SELECT EXISTS (SELECT 1 FROM {table})"))).scalar():
                raise RuntimeError(
                    f"Cannot convert schema {conversion.schema!r}: {table} already holds rows "
                    "and no conversion of it was started. Nothing was changed."
                )
        # The copy runs without the lookup indexes; they are built once after it.
        for name, _ in _LOOKUP_INDEXES:
            await connection.execute(text(f"DROP INDEX IF EXISTS {name}"))
        # The foreign keys are checked once, over whole tables, when they are added back
        # after the copy (``_restore_foreign_keys``), not once for every copied row.
        await connection.execute(text(_SAVE_FOREIGN_KEYS))
        for table, name in (await connection.execute(text(_SAVED_FOREIGN_KEYS))).all():
            await connection.execute(text(f"ALTER TABLE {table} DROP CONSTRAINT {_quote(name)}"))
        # The last transaction tells the row versions written by a transaction that had
        # not committed here from the ones the copy read.
        await connection.execute(text(_NOTE_START))


# The transactions that had not committed when the conversion starts, from its snapshot:
# the first id not yet given out, then every id still running (the low 32 bits, as row
# versions carry them). A row version of the previous tables that the copy may not have
# read was written by one of those running transactions or by a later one. A snapshot
# lists top-level transactions only, which is enough: no release's writer of the
# previous tables opens a savepoint.
_NOTE_START = """
    INSERT INTO kg_conversion (step, last_key, done)
    SELECT 'started',
           ARRAY[(pg_snapshot_xmax(s)::text::bigint % 4294967296)::text]
           || ARRAY(SELECT (running::text::bigint % 4294967296)::text
                    FROM pg_snapshot_xip(s) AS running),
           true
    FROM pg_current_snapshot() AS s
"""
# The foreign keys of the new tables, saved as (table, name, definition) before they
# are dropped for the copy.
_SAVE_FOREIGN_KEYS = """
    INSERT INTO kg_conversion (step, last_key, done)
    SELECT 'foreign key ' || t.relname || ' ' || c.conname,
           ARRAY[t.relname::text, c.conname::text, pg_get_constraintdef(c.oid)], true
    FROM pg_constraint c JOIN pg_class t ON t.oid = c.conrelid
    JOIN pg_namespace n ON n.oid = t.relnamespace
    WHERE n.nspname = current_schema() AND c.contype = 'f' AND t.relname LIKE 'kg\\_%'
"""
_SAVED_FOREIGN_KEYS = (
    "SELECT last_key[1], last_key[2] FROM kg_conversion WHERE step LIKE 'foreign key %' "
    "ORDER BY step"
)
_MISSING_FOREIGN_KEYS = """
    SELECT k.last_key[1], k.last_key[2], k.last_key[3] FROM kg_conversion k
    WHERE k.step LIKE 'foreign key %' AND NOT EXISTS (
        SELECT 1 FROM pg_constraint c JOIN pg_class t ON t.oid = c.conrelid
        JOIN pg_namespace n ON n.oid = t.relnamespace
        WHERE n.nspname = current_schema() AND t.relname = k.last_key[1]
          AND c.conname = k.last_key[2])
    ORDER BY k.step
"""
_TRUNCATE = (
    "TRUNCATE kg_edge_ref, kg_node_ref, kg_edge, kg_node, kg_node_type, kg_stamp, kg_run, "
    "kg_source, kg_metadata, kg_conversion_left_out"
)


async def _restore_foreign_keys(conversion: _Conversion) -> None:
    """Add back each foreign key dropped for the copy, each in its own transaction.

    Adding one checks every row of its table in one pass: a copied row that names a
    missing row fails the conversion here, before anything is dropped.
    """
    async with conversion.transaction() as connection:
        missing = (await connection.execute(text(_MISSING_FOREIGN_KEYS))).all()
    for table, name, definition in missing:
        async with conversion.transaction() as connection:
            await connection.execute(
                text(f"ALTER TABLE {table} ADD CONSTRAINT {_quote(name)} {definition}")
            )
        logger.info("%s: added %s", conversion.schema, name)


async def _build_indexes(conversion: _Conversion) -> None:
    """The lookup indexes, each in its own transaction; one an earlier run built is
    skipped (``IF NOT EXISTS``)."""
    for name, on in _LOOKUP_INDEXES:
        async with conversion.transaction() as connection:
            await connection.execute(text(f"CREATE INDEX IF NOT EXISTS {name} ON {on}"))
        logger.info("%s: built %s", conversion.schema, name)


async def _count(connection: AsyncConnection, statement: str) -> int:
    return int((await connection.execute(text(statement))).scalar())


async def _old_count(
    connection: AsyncConnection, table: str, started: list[str]
) -> tuple[int, int]:
    """Rows of a previous table, and how many of them a transaction that had not
    committed at the start wrote.

    An insert or an update leaves such a row version; a delete changes the count.
    One scan for both. ``started`` is what ``_NOTE_START`` kept: the first id not yet
    given out at the start, then the ids running then. A row version counts when its
    ``xmin`` is one of the running ids, or lies from the first id not given out up to
    now. ``age`` is the distance back from now, modulo 2^32 as a signed number, so the
    lower bound keeps out a row whose raw ``xmin`` (a frozen row keeps it) is more than
    2^31 transactions old, whose age is negative. A frozen row whose raw ``xmin`` is
    a whole wraparound old can count by chance; that run is refused, and the next
    run's ids are different ones.
    """
    row = (
        await connection.execute(
            text(
                "SELECT count(*), count(*) FILTER (WHERE age(xmin) BETWEEN 0 "
                "AND age(CAST(CAST(:next AS text) AS xid)) "
                "OR CAST(xmin AS text) = ANY(CAST(:running AS text[]))) "
                f"FROM {table}"
            ),
            {"next": started[0], "running": started[1:]},
        )
    ).one()
    return int(row[0]), int(row[1])


async def _count_left_out(connection: AsyncConnection, old: str) -> int:
    """The rows of a previous table left out."""
    return int(
        (
            await connection.execute(
                text("SELECT count(*) FROM kg_conversion_left_out WHERE source = :source"),
                {"source": old},
            )
        ).scalar()
    )


class _WrittenDuringConversion(RuntimeError):
    """The previous tables changed while they were copied: the copy cannot be trusted."""


async def _counts(connection: AsyncConnection) -> list[tuple[str, str, str]]:
    """(what, the previous table, count of the new rows) for every converted table."""
    pairs = []
    for old, new, name in (
        ("graph_node", "kg_node", "nodes"),
        ("graph_edge", "kg_edge", "edges"),
        ("graph_node_source_ref", "kg_node_ref", "node source refs"),
        ("graph_edge_source_ref", "kg_edge_ref", "edge source refs"),
        ("graph_metadata", "kg_metadata", "graph metadata"),
    ):
        if await _has_table(connection, old):
            pairs.append((name, old, f"SELECT count(*) FROM {new}"))
    return pairs


async def _finish(conversion: _Conversion) -> None:
    """Check the copy against the previous tables and drop them, in one transaction.

    The transaction first takes the graph write lock and an exclusive lock on every
    table it drops, so no write to them is in flight or can start before it ends. It
    then counts each previous table and, in the same scan, the row versions written by
    a transaction that had not committed at the conversion's start. Any such row
    version, or a count that differs from the
    new rows', means something wrote to the previous tables while they were copied:
    nothing is dropped, the new tables are emptied and the next run copies again.
    """
    try:
        async with conversion.transaction() as connection:
            await connection.execute(
                text("SELECT pg_advisory_xact_lock(:key)"), {"key": _FROZEN_GRAPH_WRITE_LOCK_KEY}
            )
            dropped = [t for t in _OLD_GRAPH_TABLES if await _has_table(connection, t)]
            await connection.execute(
                text(f"LOCK TABLE {', '.join(map(_quote, dropped))} IN ACCESS EXCLUSIVE MODE")
            )
            started = (
                await connection.execute(
                    text("SELECT last_key FROM kg_conversion WHERE step = 'started'")
                )
            ).scalar()
            counted, problems = [], []
            for name, old, new in await _counts(connection):
                old_count, newer = await _old_count(connection, old, started)
                new_count = await _count(connection, new) + await _count_left_out(connection, old)
                counted.append(f"{name} {old_count}")
                if newer:
                    problems.append(f"{name}: {newer} row(s) written during the conversion")
                if old_count != new_count:
                    problems.append(f"{name}: {old_count} before, {new_count} copied or left out")
            if problems:
                raise _WrittenDuringConversion("; ".join(problems))
            left_out = (
                await connection.execute(
                    text(
                        "SELECT source, reason, count(*) FROM kg_conversion_left_out "
                        "GROUP BY source, reason ORDER BY source, reason"
                    )
                )
            ).all()
            for table in dropped:
                await connection.execute(text(f"DROP TABLE {_quote(table)}"))
            await connection.execute(text("DROP TABLE kg_conversion"))
            await connection.execute(text(_MARK_CURRENT_LAYOUT))
            if not left_out:
                await connection.execute(text("DROP TABLE kg_conversion_left_out"))
    except _WrittenDuringConversion as error:
        async with conversion.transaction() as connection:
            await connection.execute(text(_TRUNCATE))
            await connection.execute(text("DROP TABLE kg_conversion"))
        raise RuntimeError(
            f"The previous tables of schema {conversion.schema!r} do not match what was "
            f"copied ({error}): another process wrote to them during the conversion, or "
            "rows are missing. Nothing was dropped; the new tables were emptied and the "
            "next run copies again."
        ) from error
    logger.info("Converted schema %r: %s.", conversion.schema, ", ".join(counted))
    # Per kind, the rows the new tables could not hold (kept, not lost).
    for source, reason, count in left_out:
        logger.warning(
            "Schema %r: %d row(s) of %s were left out (%s): the new tables cannot hold them. "
            "They are kept, as stored, in kg_conversion_left_out.",
            conversion.schema,
            count,
            source,
            reason,
        )


async def _convert(conversion: _Conversion) -> None:
    """Every step in order; each one skips what an earlier run recorded as done."""
    await _start(conversion)
    await conversion.once("node types", _INSERT_TYPES)
    await conversion.walk(
        "nodes",
        _NODES,
        lambda after: [_leave_out_nodes(after), _insert_stamps(after), _insert_nodes(after)],
    )
    await conversion.walk(
        "edges", _EDGES, lambda after: [_leave_out_edges(after), _insert_edges(after)]
    )
    async with conversion.transaction() as connection:
        ref_walks = [w for w in (_NODE_REFS, _EDGE_REFS) if await _has_table(connection, w.table)]
        has_metadata = await _has_table(connection, "graph_metadata")
    for ref_walk in ref_walks:
        await conversion.walk(
            ref_walk.table,
            ref_walk,
            lambda after, ref_walk=ref_walk: _insert_refs(ref_walk, after),
        )
    if has_metadata:
        await conversion.once(
            "graph metadata",
            "INSERT INTO kg_metadata (key, value) SELECT key, value FROM graph_metadata "
            "ON CONFLICT (key) DO NOTHING",
        )
    await _restore_foreign_keys(conversion)
    await _build_indexes(conversion)
    await _finish(conversion)


def _postgres_engine(engine_owner) -> AsyncEngine | None:
    """The SQLAlchemy engine of an adapter whose store is a Postgres database, else None."""
    engine = getattr(engine_owner, "engine", None)
    if getattr(getattr(engine, "dialect", None), "name", None) != "postgresql":
        return None
    return engine


async def convert_schema(engine: AsyncEngine) -> None:
    """Convert the previous graph tables in the engine's current schema, when
    ``graph_node`` is there and the schema is not marked as converted; otherwise a no-op."""
    async with engine.connect() as connection:
        schema = (await connection.execute(text("SELECT current_schema()"))).scalar()
        if schema is None or not await _has_table(connection, "graph_node"):
            return
        if await _has_table(connection, "kg_current_layout"):
            logger.warning(
                "Schema %r is in the current layout and also holds tables of the previous "
                "one, which a process of an older release created: they are left as they are.",
                schema,
            )
            return
    logger.info("Converting the graph of schema %r to the kg_* tables.", schema)
    await _convert(_Conversion(engine, schema))


async def migrate(context: MigrationContext) -> None:
    engine = _postgres_engine(context.graph_engine)
    if engine is None:
        return
    if not context.graph_is_postgres_demo:
        # Another graph adapter serves this dataset; tables of these names are its own.
        async with engine.connect() as connection:
            if await _has_table(connection, "graph_node"):
                logger.info(
                    "Dataset %s is served by the graph adapter %s, not PostgresDemoAdapter: "
                    "its tables are left as they are.",
                    context.dataset_id,
                    context.graph_engine.__class__.__name__,
                )
        return
    await convert_schema(engine)
