"""Store every Postgres graph edge's object id, and index it.

``PostgresDemoAdapter`` finds the edges of a feedback write by their
``edge_object_id`` (``get_/set_edge_feedback_weights``) with a filter on
``props->>'edge_object_id'``. It used to leave that id out of ``props`` whenever it
equalled the id generated from the edge's ends and relationship name, and marked it
in ``rebuilt`` to be computed on read. Such an edge is read back with its id, so
feedback names it, but the filter does not find it. This migration writes the id
into ``props`` of every such edge and builds the index the filter uses.

The id is a uuid5, which Postgres cannot compute without an extension, so it is
computed here: the edges that lack it are read one batch of ``_BATCH_ROWS`` at a
time, walking the primary key, and each batch is written in its own transaction.
An edge written without an id (its ``rebuilt`` does not mark one) stays without,
and one stored with an id of its own keeps it. A run that stops is repeated from
the start by the next run and skips the edges already written. The index is built
once, after the last batch.

It acts on every graph engine whose ``engine`` is a Postgres one and whose
``kg_edge`` is found through the connection's search path (so a graph in a dataset
schema is found too). Any other graph is left alone. The id derivation and the SQL
are a frozen snapshot, like every migration: nothing is imported from the adapter.

``downgrade`` drops the index and removes the ids this migration and the adapter
wrote next to a ``rebuilt`` mark, which is how the previous release kept them.

The runner holds its cross-process migration lock around every upgrade and
downgrade, so this takes no lock of its own.
"""

from __future__ import annotations

from uuid import NAMESPACE_OID, uuid5

from sqlalchemy import text

from cognee.modules.migrations.migration import MigrationContext
from cognee.modules.migrations.versions.postgres_graph_source_ref_tables import (
    _postgres_engine,
    _schema_of,
)
from cognee.shared.logging_utils import get_logger

logger = get_logger("migration.postgres_graph_edge_object_ids")

# kg_edge rows handled per transaction.
_BATCH_ROWS = 5000
# Progress is logged once per this many batches, and at the end.
_LOG_EVERY_BATCHES = 100

_INDEX = "kg_edge_object_id_idx"
# The bit of ``kg_edge.rebuilt`` that marks an edge written with the generated id.
_REBUILT_EDGE_OBJECT_ID = 8

# The next batch of marked edges past ``:after`` whose id is (``IS NULL``) or is not
# (``IS NOT NULL``) in ``props``, with the uids of their ends.
_NEXT_EDGES = """
    SELECT e.id, s.uid AS source, t.uid AS target, e.relationship_name
      FROM {schema}.kg_edge AS e
      JOIN {schema}.kg_node AS s ON s.id = e.source_id
      JOIN {schema}.kg_node AS t ON t.id = e.target_id
     WHERE e.id > :after
       AND (e.rebuilt & {bit}) <> 0
       AND e.props ->> 'edge_object_id' {stored}
     ORDER BY e.id
     LIMIT :batch_rows
"""
_STORE_IDS = """
    UPDATE {schema}.kg_edge AS e
       SET props = COALESCE(e.props, '{{}}'::jsonb)
                   || jsonb_build_object('edge_object_id', w.object_id)
      FROM unnest(CAST(:ids AS int8[]), CAST(:object_ids AS text[])) AS w(id, object_id)
     WHERE e.id = w.id
"""
_REMOVE_IDS = """
    UPDATE {schema}.kg_edge AS e
       SET props = NULLIF(e.props - 'edge_object_id', '{{}}'::jsonb)
     WHERE e.id = ANY(CAST(:ids AS int8[]))
"""


def _frozen_edge_object_id(source_uid: str, target_uid: str, relationship_name: str) -> str:
    """The id ``generate_edge_object_id`` gave an edge when this migration shipped."""
    identifier = (source_uid + relationship_name + target_uid).lower()
    return str(uuid5(NAMESPACE_OID, identifier.replace(" ", "_").replace("'", "")))


async def _run_in_batches(connection, schema: str, stored: str, write) -> None:
    """Call ``write(rows)`` for each batch of marked edges, each in its own transaction."""
    select = text(_NEXT_EDGES.format(schema=schema, bit=_REBUILT_EDGE_OBJECT_ID, stored=stored))
    after = 0
    batches = edges = 0
    while True:
        rows = (await connection.execute(select, {"after": after, "batch_rows": _BATCH_ROWS})).all()
        if not rows:
            break
        await write(rows)
        await connection.commit()
        after = rows[-1].id
        batches += 1
        edges += len(rows)
        if batches % _LOG_EVERY_BATCHES == 0:
            logger.info("kg_edge: %d batches done, %d edges written so far", batches, edges)
    await connection.commit()
    logger.info("kg_edge: finished, %d batches, %d edges written", batches, edges)


async def migrate(context: MigrationContext) -> None:
    engine = _postgres_engine(context.graph_engine)
    if engine is None:
        return
    async with engine.connect() as connection:
        schema = await _schema_of(connection, "kg_edge")
        if schema is None:
            return

        async def store_ids(rows) -> None:
            await connection.execute(
                text(_STORE_IDS.format(schema=schema)),
                {
                    "ids": [row.id for row in rows],
                    "object_ids": [
                        _frozen_edge_object_id(row.source, row.target, row.relationship_name)
                        for row in rows
                    ],
                },
            )

        await _run_in_batches(connection, schema, "IS NULL", store_ids)
        await connection.execute(
            text(
                f"CREATE INDEX IF NOT EXISTS {_INDEX} "
                f"ON {schema}.kg_edge ((props ->> 'edge_object_id'))"
            )
        )
        await connection.commit()


async def downgrade(context: MigrationContext) -> None:
    engine = _postgres_engine(context.graph_engine)
    if engine is None:
        return
    async with engine.connect() as connection:
        schema = await _schema_of(connection, "kg_edge")
        if schema is None:
            return
        await connection.execute(text(f"DROP INDEX IF EXISTS {schema}.{_INDEX}"))
        await connection.commit()

        async def remove_ids(rows) -> None:
            await connection.execute(
                text(_REMOVE_IDS.format(schema=schema)), {"ids": [row.id for row in rows]}
            )

        await _run_in_batches(connection, schema, "IS NOT NULL", remove_ids)
