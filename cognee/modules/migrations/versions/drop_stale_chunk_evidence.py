"""Delete edge-evidence rows that cite chunks the graph no longer holds.

Before CLO-2078 an incremental update deleted retired chunk nodes and kept their
``provenance_edge_evidence`` rows. Conflict review cites the chunks those rows name,
so it wrote edges to missing nodes and failed. The update now deletes the rows with
the chunks; this removes the rows earlier releases left.

A chunk counts as present when a by-id graph read returns it. That read raises when
the graph fails, so a failing store stops the upgrade instead of reading as empty and
deleting every row. Rows of other databases are not touched: in access-control mode
only the context's dataset is read. Reverting restores nothing: the rows cited
nodes that are gone, and the previous release reads the table without them.
"""

from uuid import UUID

from sqlalchemy import Uuid, column, delete, select, table

from cognee.modules.migrations.migration import MigrationContext
from cognee.shared.logging_utils import get_logger

logger = get_logger("migration.drop_stale_chunk_evidence")

_FROZEN_BATCH_SIZE = 500
_frozen_evidence = table(
    "provenance_edge_evidence",
    column("dataset_id", Uuid),
    column("chunk_id", Uuid),
)


def _scoped(statement, dataset_id: UUID | None):
    if dataset_id is None:
        return statement
    return statement.where(_frozen_evidence.c.dataset_id == dataset_id)


async def _present_chunk_ids(graph_engine, chunk_ids: list[str]) -> set[str]:
    nodes, _ = await graph_engine.get_filtered_graph_data([{"id": chunk_ids}], include_edges=False)
    return {str(node_id) for node_id, _ in nodes}


async def migrate(context: MigrationContext) -> None:
    from cognee.infrastructure.databases.relational import get_relational_engine

    engine = get_relational_engine()
    async with engine.get_async_session() as session:
        cited = (
            await session.execute(
                _scoped(select(_frozen_evidence.c.chunk_id).distinct(), context.dataset_id)
            )
        ).scalars()
        cited = sorted(str(chunk_id) for chunk_id in cited)

        missing: list[UUID] = []
        for start in range(0, len(cited), _FROZEN_BATCH_SIZE):
            batch = cited[start : start + _FROZEN_BATCH_SIZE]
            present = await _present_chunk_ids(context.graph_engine, batch)
            missing.extend(UUID(chunk_id) for chunk_id in batch if chunk_id not in present)

        for start in range(0, len(missing), _FROZEN_BATCH_SIZE):
            batch = missing[start : start + _FROZEN_BATCH_SIZE]
            await session.execute(
                _scoped(
                    delete(_frozen_evidence).where(_frozen_evidence.c.chunk_id.in_(batch)),
                    context.dataset_id,
                )
            )
        await session.commit()

    if missing:
        logger.info(
            "Deleted the edge evidence of %d chunks no longer in the graph (dataset %s)",
            len(missing),
            context.dataset_id,
        )


async def downgrade(context: MigrationContext) -> None:
    """Nothing to restore: the deleted rows cited chunks the graph no longer holds."""
