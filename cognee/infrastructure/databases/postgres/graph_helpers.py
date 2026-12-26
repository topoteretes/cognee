"""What the Postgres graph stores share: the write lock, pool sizing, provenance fields,
whitespace."""

import functools
import sys

from sqlalchemy import NullPool, text
from sqlalchemy.ext.asyncio import AsyncSession

from cognee.infrastructure.databases.provenance.source_ref_state import (
    ProvenanceColumns,
    coerce_run_uuid,
    derive_dataset_ids,
    derive_run_ids,
)
from cognee.infrastructure.databases.provenance.source_refs import make_source_run_ref
from cognee.infrastructure.databases.relational.sqlalchemy.SqlAlchemyAdapter import (
    DEFAULT_POOL_TIMEOUT,
)

# Every graph write takes this one advisory lock first, so two write transactions
# on one database never overlap. Row locks alone are not enough: concurrent batches
# inserting the same node wait on each other's unique index entry, and a cascading
# delete waits on rows in a different order, which Postgres reports as a deadlock.
# An xact-level advisory lock is released on commit and on rollback, so there is no
# unlock path to forget. Reads never take it.
GRAPH_WRITE_LOCK_KEY = 5522063


async def lock_graph_writes(session: AsyncSession) -> None:
    """Serialize graph writes for the rest of this transaction."""
    await session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": GRAPH_WRITE_LOCK_KEY})


_DEFAULT_POOL_ARGS = {
    "pool_size": 2,
    "max_overflow": 10,  # 12-connection ceiling, PER DATASET
    "pool_pre_ping": True,
    "pool_recycle": 280,
    "pool_timeout": DEFAULT_POOL_TIMEOUT,
}


def resolve_engine_args(configured_pool_args) -> dict:
    """Turn the configured POOL_ARGS into create_async_engine kwargs.

    Defaults mirror PGVectorAdapter._ACCESS_CONTROL_DEFAULT_POOL_ARGS (2/10),
    NOT SqlAlchemyAdapter's 5/35. Like PGVector's, a graph engine is created per
    dataset — the engine-cache key includes graph_database_schema — so its
    ceiling is multiplied by dataset count, not paid once. dict() handles the
    config's tuple-of-pairs form (relational/config.py stores POOL_ARGS as
    tuple(sorted(parsed.items()))).
    """
    pool_args = dict(configured_pool_args or {})
    if str(pool_args.get("poolclass", "")).lower() == "nullpool":
        return {"poolclass": NullPool}
    pool_args.pop("poolclass", None)
    for key, value in _DEFAULT_POOL_ARGS.items():
        pool_args.setdefault(key, value)
    return pool_args


@functools.cache
def python_whitespace() -> str:
    """Every character ``str.strip()`` removes, for ``btrim`` to remove the same.

    ``get_edge_retrieval_text`` strips with ``str.strip()``; Postgres's own notion
    of whitespace is narrower and depends on the database locale.
    """
    return "".join(
        character for character in map(chr, range(sys.maxunicode + 1)) if character.isspace()
    )


def provenance_fields(
    source_ref_keys: list[str] | None, pipeline_run_ids: list | None
) -> ProvenanceColumns:
    """The four provenance fields of a node or edge, built from its source-ref rows.

    Both lists come from the rows in one order (None when there are no rows). Only
    a row with a run id has a source run ref.
    """
    keys = list(source_ref_keys or [])
    run_refs = [
        make_source_run_ref(coerce_run_uuid(run), key)
        for key, run in zip(keys, pipeline_run_ids or [])
        if run is not None
    ]
    return ProvenanceColumns(keys, derive_dataset_ids(keys), derive_run_ids(run_refs), run_refs)
