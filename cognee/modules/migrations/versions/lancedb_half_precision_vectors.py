"""Store the vectors of every LanceDB collection at half precision.

New collections store ``float16`` vectors (``LanceDBAdapter``). Collections written by
earlier releases hold ``float32``, twice the size, and a write of half-precision rows into
them would not match their schema. This rewrites each such table at half precision
(``LanceDBAdapter.rewrite_vector_precision``): the rows are staged at the new
precision and counted before commit. If another writer has committed since the
source version, the overwrite fails and the next run starts from the latest
version. Compaction eventually prunes earlier versions.

A table already at half precision is left alone, so a run against a migrated or an empty
store reads one schema per table. Only the LanceDB backend is affected; for every other
vector backend this is a no-op. The downgrade stores the vectors at single precision
again (the values keep the half-precision rounding).
"""

from __future__ import annotations

from cognee.modules.migrations.migration import MigrationContext
from cognee.shared.logging_utils import get_logger

logger = get_logger("migration.lancedb_half_precision_vectors")

_FROZEN_UP_VALUE_TYPE = "float16"
_FROZEN_DOWN_VALUE_TYPE = "float32"


def _is_lancedb(vector_engine) -> bool:
    from cognee.infrastructure.databases.vector.lancedb.LanceDBAdapter import LanceDBAdapter

    return isinstance(vector_engine, LanceDBAdapter)


async def _rewrite_all(vector_engine, value_type: str) -> None:
    connection = await vector_engine.get_connection()
    for collection_name in await connection.table_names():
        stats = await vector_engine.rewrite_vector_precision(collection_name, value_type)
        if stats["rewritten"]:
            logger.info(
                "Stored the %d vectors of %s as %s", stats["rows"], collection_name, value_type
            )


async def migrate(context: MigrationContext) -> None:
    if _is_lancedb(context.vector_engine):
        await _rewrite_all(context.vector_engine, _FROZEN_UP_VALUE_TYPE)


async def downgrade(context: MigrationContext) -> None:
    if _is_lancedb(context.vector_engine):
        await _rewrite_all(context.vector_engine, _FROZEN_DOWN_VALUE_TYPE)
