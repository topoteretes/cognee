"""Delete edge-evidence rows that cite chunks the graph no longer holds.

Before CLO-2078 an incremental update deleted retired chunk nodes and kept their
``provenance_edge_evidence`` rows. Conflict review cites the chunks those rows name,
so it wrote edges to missing nodes and failed. The update now deletes the rows with
the chunks; this removes the rows earlier releases left.

A chunk counts as present when a by-id graph read returns it. That read raises when
the graph fails, so a failing store stops the upgrade instead of reading as empty and
deleting every row. Rows of other databases are not touched: in access-control mode
only the context's dataset is read, and a global run skips the datasets that have
their own graph (a ``dataset_database`` row), whose chunks the shared graph never
holds; their own run covers them. Reverting restores nothing: the rows cited
nodes that are gone, and the previous release reads the table without them.
"""

from uuid import UUID

from sqlalchemy import Uuid, column, delete, exists, select, table

from cognee.modules.migrations.migration import MigrationContext
from cognee.shared.logging_utils import get_logger

logger = get_logger("migration.drop_stale_chunk_evidence")

_FROZEN_BATCH_SIZE = 500
_frozen_evidence = table(
    "provenance_edge_evidence",
    column("dataset_id", Uuid),
    column("chunk_id", Uuid),
)
_frozen_dataset_database = table("dataset_database", column("dataset_id", Uuid))


def _scoped(statement, dataset_id: UUID | None):
    if dataset_id is None:
        # Only the datasets whose chunks live in the shared graph this run reads.
        return statement.where(
            ~exists().where(_frozen_dataset_database.c.dataset_id == _frozen_evidence.c.dataset_id)
        )
    return statement.where(_frozen_evidence.c.dataset_id == dataset_id)


async def _present_chunk_ids(graph_engine, chunk_ids: list[str]) -> set[str]:
    nodes, _ = await graph_engine.get_filtered_graph_data([{"id": chunk_ids}], include_edges=False)
    return {str(node_id) for node_id, _ in nodes}


async def migrate(context: MigrationContext) -> None:
    from cognee.infrastructure.databases.relational import get_relational_engine

    engine = get_relational_engine()
    # Read, then close: the graph is checked outside any relational transaction, so
    # no connection sits idle in one for the length of the graph reads.
    async with engine.get_async_session() as session:
        cited = (
            await session.execute(
                _scoped(
                    select(_frozen_evidence.c.dataset_id, _frozen_evidence.c.chunk_id).distinct(),
                    context.dataset_id,
                )
            )
        ).all()

    chunk_ids = sorted({str(chunk_id) for _, chunk_id in cited})
    present: set[str] = set()
    for start in range(0, len(chunk_ids), _FROZEN_BATCH_SIZE):
        present |= await _present_chunk_ids(
            context.graph_engine, chunk_ids[start : start + _FROZEN_BATCH_SIZE]
        )

    missing_by_dataset: dict[UUID, list[UUID]] = {}
    for dataset_id, chunk_id in cited:
        if str(chunk_id) not in present:
            missing_by_dataset.setdefault(dataset_id, []).append(chunk_id)
    # Deleted per dataset, so each delete scans one dataset's rows of
    # ix_prov_evidence_source, not the whole table, also when one run covers every dataset.
    deleted_rows = 0
    async with engine.get_async_session() as session:
        for dataset_id, missing in missing_by_dataset.items():
            for start in range(0, len(missing), _FROZEN_BATCH_SIZE):
                result = await session.execute(
                    delete(_frozen_evidence).where(
                        _frozen_evidence.c.dataset_id == dataset_id,
                        _frozen_evidence.c.chunk_id.in_(
                            missing[start : start + _FROZEN_BATCH_SIZE]
                        ),
                    )
                )
                deleted_rows += result.rowcount
        await session.commit()

    logger.info(
        "Deleted %d edge-evidence rows citing chunks no longer in the graph (%s)",
        deleted_rows,
        f"dataset {context.dataset_id}" if context.dataset_id else "all datasets",
    )


async def downgrade(context: MigrationContext) -> None:
    """Nothing to restore: the deleted rows cited chunks the graph no longer holds."""
