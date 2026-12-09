from uuid import UUID

from sqlalchemy import delete, select

from cognee.infrastructure.databases.relational import get_relational_engine

from .models import MemoryRevision, MemoryTombstone


async def list_heads(dataset_id: UUID) -> list[MemoryRevision]:
    """Every head of every memory of the dataset.

    Includes emptied heads and heads whose Data row has not landed; the
    ``emptied`` and ``landed`` flags say so.
    """
    engine = get_relational_engine()
    async with engine.get_async_session() as session:
        heads = await session.scalars(
            select(MemoryRevision)
            .where(MemoryRevision.dataset_id == dataset_id, MemoryRevision.is_head.is_(True))
            .order_by(MemoryRevision.origin, MemoryRevision.identifier, MemoryRevision.rev)
        )
        return list(heads)


async def list_memory_revisions(
    dataset_ids: list[UUID], origin: str, identifier: str
) -> list[MemoryRevision]:
    """Every revision the given datasets hold of one memory."""
    engine = get_relational_engine()
    async with engine.get_async_session() as session:
        revisions = await session.scalars(
            select(MemoryRevision)
            .where(
                MemoryRevision.dataset_id.in_(dataset_ids),
                MemoryRevision.origin == origin,
                MemoryRevision.identifier == identifier,
            )
            .order_by(MemoryRevision.dataset_id, MemoryRevision.rev)
        )
        return list(revisions)


async def list_tombstones(dataset_id: UUID) -> list[MemoryTombstone]:
    """Every tombstone the dataset holds."""
    engine = get_relational_engine()
    async with engine.get_async_session() as session:
        tombstones = await session.scalars(
            select(MemoryTombstone)
            .where(MemoryTombstone.dataset_id == dataset_id)
            .order_by(MemoryTombstone.origin, MemoryTombstone.identifier, MemoryTombstone.rev)
        )
        return list(tombstones)


async def list_lineage(
    dataset_id: UUID,
) -> dict[tuple[str, str], dict[str, tuple[list[str], list[str] | None]]]:
    """The revision graph of every memory of the dataset.

    Per ``(origin, identifier)``: each held rev with its parents and the
    ``ancestors`` it was received with (None for a revision this store minted).
    """
    engine = get_relational_engine()
    async with engine.get_async_session() as session:
        rows = await session.execute(
            select(
                MemoryRevision.origin,
                MemoryRevision.identifier,
                MemoryRevision.rev,
                MemoryRevision.parents,
                MemoryRevision.ancestors,
            ).where(MemoryRevision.dataset_id == dataset_id)
        )
        lineage: dict[tuple[str, str], dict[str, tuple[list[str], list[str] | None]]] = {}
        for origin, identifier, rev, parents, ancestors in rows:
            lineage.setdefault((origin, identifier), {})[rev] = (parents, ancestors)
        return lineage


async def delete_dataset_revisions(dataset_id: UUID) -> None:
    """Drop the revision rows of a deleted dataset. Its tombstones stay."""
    engine = get_relational_engine()
    async with engine.get_async_session() as session:
        await session.execute(delete(MemoryRevision).where(MemoryRevision.dataset_id == dataset_id))
        await session.commit()


async def landed_head_data_ids(dataset_id: UUID) -> dict[tuple[str, str, str], UUID]:
    """The Data row of every head that holds content, by ``(origin, identifier, rev)``.

    A head that was emptied, or whose body has not landed, holds none.
    """
    engine = get_relational_engine()
    async with engine.get_async_session() as session:
        rows = await session.execute(
            select(
                MemoryRevision.origin,
                MemoryRevision.identifier,
                MemoryRevision.rev,
                MemoryRevision.data_id,
            ).where(
                MemoryRevision.dataset_id == dataset_id,
                MemoryRevision.is_head.is_(True),
                MemoryRevision.landed.is_(True),
                MemoryRevision.emptied.is_(False),
                MemoryRevision.data_id.is_not(None),
            )
        )
        return {(origin, identifier, rev): data_id for origin, identifier, rev, data_id in rows}
