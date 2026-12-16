"""Schema definitions for the Postgres graph adapter.

One row per node holds its text and its other properties; edges, source refs and
lookups refer to nodes by integer id, and every uuid is stored once:

``kg_node_type``  one row per node class as it was written: its name, its text field,
                  its constant defaults (a class name written with other fields has
                  a row for each set of them)
``kg_stamp``      one row per distinct set of source stamps: the array of the five
                  ``source_*`` values (pipeline, task, node set, user, content hash)
``kg_run``        one row per pipeline run that attached a source ref
                  (a run and a stamp row go once nothing uses them)
``kg_source``     one row per source ref: dataset, document and, for a chunk ref, chunk
``kg_node``       one row per node
``kg_edge``       one row per edge, between two ``kg_node`` ids; ``rebuilt`` names
                  the properties it was written with that are rebuilt on read
``kg_node_ref``   one row per (node, source ref): three integers
``kg_edge_ref``   one row per (edge, source ref): three integers
``kg_metadata``   graph-level key/value markers

``kg_current_layout`` is not among them: the adapter creates it, without columns or
rows, to mark a schema whose graph is in this layout (``adapter._LAYOUT_TABLES``).

The names do not clash with the tables of the previous layout (``graph_node`` and the
rest, in ``previous_layout.tables`` with a metadata of their own) or with pgvector
collections, which are named ``<Class>_<field>``: a database can hold the graph and the
vectors of a dataset, and the previous tables while it is converted.
"""

from sqlalchemy import (
    BigInteger,
    Column,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    SmallInteger,
    Table,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP, UUID

_meta = MetaData()

_node_type_table = Table(
    "kg_node_type",
    _meta,
    Column("id", Integer, Identity(always=True), primary_key=True),
    Column("name", Text, nullable=False),
    Column("text_field", Text),
    Column("defaults", JSONB, nullable=False),
)

_stamp_table = Table(
    "kg_stamp",
    _meta,
    Column("id", Integer, Identity(always=True), primary_key=True),
    Column("stamps", JSONB, nullable=False, unique=True),
)

_run_table = Table(
    "kg_run",
    _meta,
    Column("id", Integer, Identity(always=True), primary_key=True),
    Column("pipeline_run_id", UUID, nullable=False, unique=True),
)

_source_table = Table(
    "kg_source",
    _meta,
    Column("id", Integer, Identity(always=True), primary_key=True),
    Column("dataset_id", UUID, nullable=False),
    Column("data_id", UUID, nullable=False),
    Column("chunk_id", UUID),
)

_node_table = Table(
    "kg_node",
    _meta,
    Column("id", BigInteger, Identity(always=True), primary_key=True),
    Column("uid", Text, nullable=False, unique=True),
    Column("type", Integer, ForeignKey("kg_node_type.id"), nullable=False),
    Column("text", Text),
    Column("props", JSONB),
    Column("stamp", Integer, ForeignKey("kg_stamp.id")),
    Column("created_at", BigInteger),
    Column("updated_at", BigInteger),
)

_edge_table = Table(
    "kg_edge",
    _meta,
    Column("id", BigInteger, Identity(always=True), primary_key=True),
    Column("source_id", BigInteger, ForeignKey("kg_node.id", ondelete="CASCADE"), nullable=False),
    Column("target_id", BigInteger, ForeignKey("kg_node.id", ondelete="CASCADE"), nullable=False),
    Column("relationship_name", Text, nullable=False),
    Column("props", JSONB),
    Column("updated_at", TIMESTAMP(timezone=True, precision=0)),
    Column("rebuilt", SmallInteger, nullable=False, server_default=text("0")),
    # One edge per (source, target, relationship name), which edge writes upsert on.
    UniqueConstraint("source_id", "target_id", "relationship_name"),
)


def _ref_table(name: str, row_column: str, row_table: str) -> Table:
    """A ref table: one row per (node or edge, source ref), with the run that attached it."""
    return Table(
        name,
        _meta,
        Column(
            row_column,
            BigInteger,
            ForeignKey(f"{row_table}.id", ondelete="CASCADE"),
            primary_key=True,
            nullable=False,
        ),
        Column("source", Integer, ForeignKey("kg_source.id"), primary_key=True, nullable=False),
        Column("run", Integer, ForeignKey("kg_run.id")),
    )


_node_ref_table = _ref_table("kg_node_ref", "node_id", "kg_node")
_edge_ref_table = _ref_table("kg_edge_ref", "edge_id", "kg_edge")

_metadata_table = Table(
    "kg_metadata",
    _meta,
    Column("key", Text, primary_key=True),
    Column("value", Text, nullable=False),
)

# One source row per document ref and one per chunk ref: a document ref has no chunk,
# and a unique index treats every NULL as distinct.
Index(
    "kg_source_document_idx",
    _source_table.c.dataset_id,
    _source_table.c.data_id,
    unique=True,
    postgresql_where=_source_table.c.chunk_id.is_(None),
)
Index(
    "kg_source_chunk_idx",
    _source_table.c.dataset_id,
    _source_table.c.data_id,
    _source_table.c.chunk_id,
    unique=True,
    postgresql_where=_source_table.c.chunk_id.isnot(None),
)
Index("kg_node_type_idx", _node_table.c.type)
# Which nodes use a stamp, so a forget can remove the stamps it left unused.
Index("kg_node_stamp_idx", _node_table.c.stamp)
Index("kg_edge_target_idx", _edge_table.c.target_id)
# Feedback writes find an edge by its object id. A graph created before this index
# gets it from the ``postgres_graph_edge_object_ids`` migration.
Index("kg_edge_object_id_idx", _edge_table.c.props["edge_object_id"].astext)
Index("kg_node_ref_source_idx", _node_ref_table.c.source)
Index("kg_node_ref_run_idx", _node_ref_table.c.run)
Index("kg_edge_ref_source_idx", _edge_ref_table.c.source)
Index("kg_edge_ref_run_idx", _edge_ref_table.c.run)
