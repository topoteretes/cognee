"""Receiving a forget tombstone (RUNTIME.md 3.4), against the store."""

from dataclasses import dataclass, field
from uuid import UUID, uuid4

from sqlalchemy import select

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.migration.omp import OMPMemory, OMPTombstone
from cognee.modules.migration.receipt import RecordOutcome

from .erasure import empty_revision
from .models import MemoryRevision, MemoryTombstone


@dataclass
class ReceivedTombstone:
    outcome: RecordOutcome
    # Data rows holding forgotten content: erase, then ``confirm_erased``.
    # A revision whose landing was interrupted may name a row that never existed.
    data_ids: list[UUID] = field(default_factory=list)


async def receive_tombstone(
    dataset_id: UUID,
    tombstone: OMPTombstone,
    *,
    default_origin: str,
    can_delete: bool,
) -> ReceivedTombstone:
    """Store a tombstone and empty the revisions it covers.

    Without ``can_delete`` nothing is stored: ``rejected: forbidden``. A
    tombstone already held is ``unchanged``, any other is ``accepted``, also
    when the dataset holds nothing of the memory: it then keeps the memory
    from arriving later.

    - Without ``rev`` the identifier is retired. Every held revision is
      emptied; one that names no Data row is dropped at once, the others when
      their erasure is confirmed.
    - With ``rev`` that revision is emptied and keeps its place in the graph;
      a head stays a head, so no earlier revision becomes current again.

    The tombstone is written in the same transaction and before any content
    is erased, so a failed write leaves the content as it was.

    A tombstone must not carry the forgotten content (SPEC.md 3.3.4): fields
    of the record that are memory fields (``body``, ``title``, ``tags``,
    ``links`` and the rest) are not stored, and neither is a ``checksum``
    without ``rev``.
    """
    origin = tombstone.origin or default_origin
    record = RecordOutcome(
        kind="tombstone",
        origin=origin,
        identifier=tombstone.identifier,
        rev=tombstone.rev,
        outcome="accepted",
    )
    if not can_delete:
        record.outcome, record.reason = "rejected", "forbidden"
        return ReceivedTombstone(record)

    engine = get_relational_engine()
    async with engine.get_async_session() as session:
        same_rev = (
            MemoryTombstone.rev.is_(None)
            if tombstone.rev is None
            else MemoryTombstone.rev == tombstone.rev
        )
        held = await session.scalar(
            select(MemoryTombstone.id)
            .where(
                MemoryTombstone.dataset_id == dataset_id,
                MemoryTombstone.origin == origin,
                MemoryTombstone.identifier == tombstone.identifier,
                same_rev,
            )
            .limit(1)
        )
        if held is None:
            session.add(
                MemoryTombstone(
                    id=uuid4(),
                    dataset_id=dataset_id,
                    origin=origin,
                    identifier=tombstone.identifier,
                    rev=tombstone.rev,
                    checksum=tombstone.checksum if tombstone.rev is not None else None,
                    forgotten_at=tombstone.forgotten_at,
                    reason=tombstone.reason,
                    provenance=tombstone.to_wire().get("provenance"),
                    extensions={
                        key: value
                        for key, value in (tombstone.model_extra or {}).items()
                        if key not in OMPMemory.model_fields
                    }
                    or None,
                )
            )
        else:
            record.outcome = "unchanged"

        covered = select(MemoryRevision).where(
            MemoryRevision.dataset_id == dataset_id,
            MemoryRevision.origin == origin,
            MemoryRevision.identifier == tombstone.identifier,
        )
        if tombstone.rev is not None:
            covered = covered.where(MemoryRevision.rev == tombstone.rev)
        data_ids: list[UUID] = []
        for revision in await session.scalars(covered):
            empty_revision(revision)
            if revision.data_id is not None:
                data_ids.append(revision.data_id)
            elif tombstone.rev is None:
                await session.delete(revision)
        await session.commit()
    return ReceivedTombstone(record, data_ids)
