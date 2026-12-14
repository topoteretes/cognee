"""Give every pgvector collection the 1-bit index and drop its full-precision one.

A pgvector collection is now searched through a 1-bit HNSW index over the sign of
every number (``binary_quantize``): a search takes three times the wanted hits from
it and orders them by the exact distance of the stored vectors. New collections get
that index from ``PGVectorAdapter.create_collection``. Collections created earlier
have the full-precision index ``pgvector_hnsw_indexes`` built (``<table>_vector_hnsw``),
which no search uses any more and which takes about as much space as the vectors.
This builds the 1-bit index of each such collection and then drops the old one, in
one transaction per collection, so a collection always has one of the two.

It applies to every pgvector store, whatever the graph store is; for every other
vector backend this is a no-op. Tables are found in ``current_schema()``.

The old index is dropped only once the 1-bit one exists and is valid. A build that
fails (a ``statement_timeout``, a full disk) fails the migration: that transaction
rolls back, so the collection keeps its old index, and the runner records the error
and runs the entry again on the next run. A search that runs before the 1-bit index
of its collection exists (before this entry has run, or while it builds that index)
is still correct but reads the whole table: the indexed search orders by the 1-bit
distance, which no other index serves. The build is serial (a parallel one needs a shared memory segment that a container's
default /dev/shm cannot hold) and within the server's ``maintenance_work_mem``, which
it does not raise; it blocks writes to that collection (not reads) while it runs.

``downgrade`` builds the full-precision index again, as the earlier adapter built it,
and drops the 1-bit one. The DDL is a frozen snapshot.
"""

from __future__ import annotations

import hashlib

from sqlalchemy import text

from cognee.modules.migrations.migration import MigrationContext
from cognee.shared.logging_utils import get_logger

logger = get_logger("migration.pgvector_bit_indexes")

_FROZEN_MAX_IDENTIFIER_BYTES = 63
_FROZEN_HNSW_M = 8
_FROZEN_HNSW_EF_CONSTRUCTION = 64
_FROZEN_VECTOR_MAX_DIMENSIONS = 2000
_FROZEN_HALFVEC_MAX_DIMENSIONS = 4000

# Collection tables in the current schema: a ``vector`` column of pgvector's ``vector``
# or ``halfvec`` type, that type's name and its declared width (-1 when undeclared).
# A partitioned collection is its parent table, whose index covers its partitions.
_COLLECTIONS_SQL = """
SELECT c.relname, t.typname, a.atttypmod
FROM pg_attribute a
JOIN pg_class c ON c.oid = a.attrelid
JOIN pg_namespace n ON n.oid = c.relnamespace
JOIN pg_type t ON t.oid = a.atttypid
WHERE n.nspname = current_schema()
  AND c.relkind IN ('r', 'p')
  AND NOT c.relispartition
  AND a.attname = 'vector'
  AND t.typname IN ('vector', 'halfvec')
  AND NOT a.attisdropped
ORDER BY c.relname
"""
_SERIAL_BUILD_SQL = "SET LOCAL max_parallel_maintenance_workers = 0"
# Whether an index of that name is in the schema and valid; NULL when there is none.
_INDEX_IS_VALID_SQL = """
SELECT i.indisvalid FROM pg_index i
JOIN pg_class c ON c.oid = i.indexrelid
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = current_schema() AND c.relname = :name
"""


def _frozen_index_name(table_name: str, suffix: str) -> str:
    """``<table>_<suffix>``, hashed past Postgres's identifier length."""
    name = f"{table_name}_{suffix}"
    if len(name.encode()) <= _FROZEN_MAX_IDENTIFIER_BYTES:
        return name
    digest = hashlib.sha1(table_name.encode()).hexdigest()[:12]
    prefix = table_name.encode()[:40].decode(errors="ignore")
    short_suffix = suffix.removeprefix("vector_")
    return f"{prefix}_{digest}_{short_suffix}"


def _bit_index_name(table_name: str) -> str:
    return _frozen_index_name(table_name, "vector_bit_hnsw")


def _full_index_name(table_name: str) -> str:
    return _frozen_index_name(table_name, "vector_hnsw")


def _bit_index_statement(table_name: str, dimensions: int) -> str:
    return (
        f'CREATE INDEX IF NOT EXISTS "{_bit_index_name(table_name)}" '
        f'ON "{table_name}" USING hnsw ((binary_quantize(vector)::bit({dimensions})) '
        f"bit_hamming_ops) WITH (m = {_FROZEN_HNSW_M}, "
        f"ef_construction = {_FROZEN_HNSW_EF_CONSTRUCTION})"
    )


def _full_index_statement(table_name: str, column_type: str, dimensions: int) -> str | None:
    """The full-precision index the earlier adapter built, or None where it built none."""
    if column_type == "vector" and dimensions <= _FROZEN_VECTOR_MAX_DIMENSIONS:
        indexed_type = "vector"
    elif dimensions <= _FROZEN_HALFVEC_MAX_DIMENSIONS:
        indexed_type = "halfvec"
    else:
        return None
    indexed = "vector" if indexed_type == column_type else f"(vector::halfvec({dimensions}))"
    return (
        f'CREATE INDEX IF NOT EXISTS "{_full_index_name(table_name)}" '
        f'ON "{table_name}" USING hnsw ({indexed} {indexed_type}_cosine_ops) '
        f"WITH (m = {_FROZEN_HNSW_M}, ef_construction = {_FROZEN_HNSW_EF_CONSTRUCTION})"
    )


def _is_pgvector(vector_engine) -> bool:
    # Engines arrive wrapped in the cache's proxy, which spoofs ``__class__``.
    return vector_engine.__class__.__name__ == "PGVectorAdapter"


async def _collections(engine) -> list[tuple[str, str, int]]:
    async with engine.connect() as connection:
        return [tuple(row) for row in (await connection.execute(text(_COLLECTIONS_SQL))).all()]


async def migrate(context: MigrationContext) -> None:
    if not _is_pgvector(context.vector_engine):
        return
    engine = context.vector_engine.engine
    for table_name, _column_type, dimensions in await _collections(engine):
        if dimensions <= 0:
            continue
        bit_index = _bit_index_name(table_name)
        async with engine.begin() as connection:
            await connection.execute(text(_SERIAL_BUILD_SQL))
            # An index left invalid (by a build interrupted elsewhere) is built again.
            if (
                await connection.execute(text(_INDEX_IS_VALID_SQL), {"name": bit_index})
            ).scalar() is False:
                await connection.execute(text(f'DROP INDEX "{bit_index}"'))
            await connection.execute(text(_bit_index_statement(table_name, dimensions)))
            if not (
                await connection.execute(text(_INDEX_IS_VALID_SQL), {"name": bit_index})
            ).scalar():
                raise RuntimeError(f"The 1-bit index {bit_index} of {table_name} is not valid.")
            await connection.execute(text(f'DROP INDEX IF EXISTS "{_full_index_name(table_name)}"'))
        logger.info("%s: 1-bit index built, full-precision index dropped.", table_name)


async def downgrade(context: MigrationContext) -> None:
    if not _is_pgvector(context.vector_engine):
        return
    engine = context.vector_engine.engine
    for table_name, column_type, dimensions in await _collections(engine):
        async with engine.begin() as connection:
            statement = (
                _full_index_statement(table_name, column_type, dimensions)
                if dimensions > 0
                else None
            )
            if statement is not None:
                await connection.execute(text(_SERIAL_BUILD_SQL))
                await connection.execute(text(statement))
            await connection.execute(text(f'DROP INDEX IF EXISTS "{_bit_index_name(table_name)}"'))
