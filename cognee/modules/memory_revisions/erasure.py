"""Revision rows whose content is being erased.

A revision that was superseded by a received one, lost a conflict or was
covered by a tombstone keeps its ``data_id`` until the Data row is gone. The
caller that erases the Data row confirms it here; ``sync_local_revisions``
does the same for rows an interrupted caller left behind.
"""

from collections.abc import Iterable
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.data.models import Data

from .models import MemoryRevision, MemoryTombstone


def empty_revision(revision: MemoryRevision) -> None:
    """Erase what a revision row holds of its content. Its place in the graph stays."""
    revision.emptied = True
    revision.envelope = None
    revision.minted_access = None
    revision.fingerprint = None
    revision.checksum = None
    revision.consent = None
    revision.risk = None


def awaits_erasure(revision: MemoryRevision) -> bool:
    """True when the revision still names a Data row that must be erased."""
    return revision.data_id is not None and (revision.emptied or not revision.is_head)


async def settle_erased(
    session: AsyncSession, dataset_id: UUID, revisions: Iterable[MemoryRevision]
) -> None:
    """Record that the Data rows of ``revisions`` are gone.

    A revision of a retired identifier (a tombstone without ``rev``) is
    dropped; any other keeps its row without a ``data_id``.
    """
    revisions = list(revisions)
    if not revisions:
        return
    retired = {
        (origin, identifier)
        for origin, identifier in await session.execute(
            select(MemoryTombstone.origin, MemoryTombstone.identifier).where(
                MemoryTombstone.dataset_id == dataset_id,
                MemoryTombstone.rev.is_(None),
                MemoryTombstone.identifier.in_({revision.identifier for revision in revisions}),
            )
        )
    }
    for revision in revisions:
        if (revision.origin, revision.identifier) in retired:
            await session.delete(revision)
        else:
            revision.data_id = None


async def confirm_erased(dataset_id: UUID, data_ids: Iterable[UUID]) -> None:
    """Record that the caller erased these Data rows of superseded or emptied revisions.

    Raises ``ValueError`` when one of the rows still exists.
    """
    data_ids = list(data_ids)
    if not data_ids:
        return
    engine = get_relational_engine()
    async with engine.get_async_session() as session:
        remaining = (
            await session.scalars(
                select(Data.id).where(Data.dataset_id == dataset_id, Data.id.in_(data_ids))
            )
        ).all()
        if remaining:
            raise ValueError(f"Data rows {sorted(map(str, remaining))} still exist.")
        revisions = await session.scalars(
            select(MemoryRevision).where(
                MemoryRevision.dataset_id == dataset_id, MemoryRevision.data_id.in_(data_ids)
            )
        )
        await settle_erased(
            session, dataset_id, [revision for revision in revisions if awaits_erasure(revision)]
        )
        await session.commit()
