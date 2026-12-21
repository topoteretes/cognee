"""Lifecycle of edge-evidence rows: they follow the graph they describe.

Ingestion only appends to ``provenance_edge_evidence``; this module is the one
writer that removes or rewrites rows. A failed run's rollback keeps the
documents the run completed (``cognee/modules/cognify/rollback.py``), and
``keep_completed_items_evidence`` keeps their evidence readable with them, inside
the rollback's own transaction.

The deletes raise. Conflict review cites the chunks the rows name and refuses one
the graph no longer holds, so a row left behind for a kept ``Data`` row (a memory-only
forget, an incremental edit, a dlt re-emission) would fail every later review.
Lookups inner-join ``Data``, so only a caller that has already deleted the ``Data``
row may treat a failed sweep as harmless.
"""

from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncSession

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.data.methods.get_existing_data_ids import id_batches

from .models import ProvenanceEdgeEvidence


def evidence_delete_statement(dataset_id: UUID, data_id: UUID | None = None):
    statement = delete(ProvenanceEdgeEvidence).where(
        ProvenanceEdgeEvidence.dataset_id == dataset_id
    )
    if data_id is not None:
        statement = statement.where(ProvenanceEdgeEvidence.data_id == data_id)
    return statement


async def delete_edge_evidence(dataset_id: UUID, data_id: UUID | None = None) -> int:
    """Remove the evidence rows of a dataset, or of one document in it."""
    async with get_relational_engine().get_async_session() as session:
        result = await session.execute(evidence_delete_statement(dataset_id, data_id))
        await session.commit()
        return result.rowcount or 0


async def delete_documents_evidence(dataset_id: UUID, data_ids: list[UUID]) -> None:
    """Remove the evidence rows of several documents of a dataset in one commit."""
    statement = evidence_delete_statement(dataset_id)
    async with get_relational_engine().get_async_session() as session:
        for batch in id_batches(data_ids):
            await session.execute(statement.where(ProvenanceEdgeEvidence.data_id.in_(batch)))
        await session.commit()


async def delete_chunk_evidence(dataset_id: UUID, data_id: UUID, chunk_ids: list[UUID]) -> None:
    """Remove only the retired chunks' evidence, including support for shared edges."""
    statement = evidence_delete_statement(dataset_id, data_id)
    async with get_relational_engine().get_async_session() as session:
        for batch in id_batches(chunk_ids):
            await session.execute(statement.where(ProvenanceEdgeEvidence.chunk_id.in_(batch)))
        await session.commit()


async def keep_completed_items_evidence(
    session: AsyncSession, dataset_id: UUID, pipeline_run_id: UUID, data_ids: set[UUID]
) -> int:
    """Keep the evidence of the documents a failed run completed readable.

    Lookups count a row only when its run has a completed record, so rows of an
    errored run are hidden. The rollback keeps the documents that run completed
    (stamped, and reported completed by the run), and the next cognify skips
    them, so nothing would ever write their evidence again. Their rows are
    detached from the run (``pipeline_run_id`` cleared, the form a row written
    outside a run has) and observed now, as a completed run's rows are observed
    at its completion, so conflict review sees them as new since its last
    review. Runs in the caller's session and does not commit: the rollback
    commits it with the stamp reset, so a failure fails the rollback instead of
    hiding the kept documents' evidence for good.
    """
    if not data_ids:
        return 0
    result = await session.execute(
        update(ProvenanceEdgeEvidence)
        .where(
            ProvenanceEdgeEvidence.dataset_id == dataset_id,
            ProvenanceEdgeEvidence.pipeline_run_id == pipeline_run_id,
            ProvenanceEdgeEvidence.data_id.in_(list(data_ids)),
        )
        .values(pipeline_run_id=None, created_at=datetime.now(timezone.utc))
    )
    return result.rowcount or 0
