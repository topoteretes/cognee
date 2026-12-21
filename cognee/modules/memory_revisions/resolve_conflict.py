from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import UUID, uuid4

from sqlalchemy import select

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.infrastructure.locks import dataset_lock
from cognee.modules.data.models import Data
from cognee.modules.migration.omp import OMPContributor

from .identity import child_envelope, local_rev, timestamp
from .models import MemoryRevision


@dataclass
class ResolvedConflict:
    rev: str  # the resolution revision, now the sole head
    # Data rows of the heads that lost: erase, then ``confirm_erased``.
    superseded_data_ids: list[UUID] = field(default_factory=list)


async def resolve_conflict(
    dataset_id: UUID,
    origin: str,
    identifier: str,
    keep_rev: str,
    resolver: OMPContributor,
) -> ResolvedConflict:
    """Close a conflict with a resolution revision that supersedes every head.

    The resolution has the content of the head ``keep_rev`` and takes over its
    Data row; ``resolver`` is added to its provenance, so a peer learns who
    chose. Raises ``ValueError`` when the memory has fewer than two heads,
    ``keep_rev`` is not a head with content, or a head has not landed.
    """
    engine = get_relational_engine()
    async with dataset_lock(dataset_id), engine.get_async_session() as session:
        heads = list(
            await session.scalars(
                select(MemoryRevision).where(
                    MemoryRevision.dataset_id == dataset_id,
                    MemoryRevision.origin == origin,
                    MemoryRevision.identifier == identifier,
                    MemoryRevision.is_head.is_(True),
                )
            )
        )
        if len(heads) < 2:
            raise ValueError(f"Memory {identifier!r} of {origin!r} has no conflict.")
        if not all(head.landed for head in heads):
            raise ValueError(f"A head of memory {identifier!r} has not landed.")
        kept = next((head for head in heads if head.rev == keep_rev), None)
        if kept is None or kept.emptied:
            raise ValueError(f"{keep_rev!r} is not a head with content of {identifier!r}.")
        created_at = await session.scalar(
            select(Data.created_at).where(Data.dataset_id == dataset_id, Data.id == kept.data_id)
        )
        if created_at is None:
            raise ValueError(f"Head {keep_rev!r} has no Data row {kept.data_id}.")

        parents = [kept.rev, *sorted(head.rev for head in heads if head is not kept)]
        resolution = MemoryRevision(
            id=uuid4(),
            dataset_id=dataset_id,
            origin=origin,
            identifier=identifier,
            rev=local_rev(identifier, parents, kept.fingerprint),
            parents=parents,
            data_id=kept.data_id,
            is_head=True,
            emptied=False,
            landed=True,
            fingerprint=kept.fingerprint,
            envelope=child_envelope(
                kept.envelope,
                identifier,
                timestamp(created_at),
                timestamp(datetime.now(timezone.utc)),
                resolver.to_wire(),
            ),
            consent=kept.consent,
            risk=kept.risk,
        )
        for head in heads:
            head.is_head = False
        kept.data_id = None
        # The kept head gives up its data id before the resolution takes it.
        await session.flush()
        session.add(resolution)
        await session.commit()
    return ResolvedConflict(
        rev=resolution.rev,
        superseded_data_ids=[head.data_id for head in heads if head.data_id is not None],
    )
