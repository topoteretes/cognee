"""Withdrawal records: kept as received, sent on with every export.

A withdrawal says a memory left a shared space of the store that wrote it
(RUNTIME.md 5.2 rule 4). An imported memory is served only in the dataset it
landed in, so a withdrawal has nothing to stop here: it is never executed, and
never as a forget. It is stored so the next export carries it to stores where
it does apply.
"""

import hashlib
import json
from typing import Any
from uuid import NAMESPACE_OID, UUID, uuid5

from sqlalchemy import select

from cognee.infrastructure.databases.relational import get_relational_engine

from .models import MemoryWithdrawal


def _withdrawal_id(dataset_id: UUID, record: dict[str, Any]) -> UUID:
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode("utf-8")).hexdigest()
    return uuid5(NAMESPACE_OID, f"omp-withdrawal:{dataset_id}:{digest}")


async def store_withdrawals(dataset_id: UUID, records: list[dict[str, Any]]) -> int:
    """Keep withdrawal records for the dataset; return how many were new.

    Each record is stored exactly as given. One already held is not stored a
    second time.
    """
    by_id = {_withdrawal_id(dataset_id, record): record for record in records}
    if not by_id:
        return 0
    engine = get_relational_engine()
    async with engine.get_async_session() as session:
        held = set(
            await session.scalars(
                select(MemoryWithdrawal.id).where(MemoryWithdrawal.id.in_(list(by_id)))
            )
        )
        new = [
            MemoryWithdrawal(id=withdrawal_id, dataset_id=dataset_id, record=record)
            for withdrawal_id, record in by_id.items()
            if withdrawal_id not in held
        ]
        session.add_all(new)
        await session.commit()
        return len(new)


async def list_withdrawals(dataset_id: UUID) -> list[dict[str, Any]]:
    """Every withdrawal record the dataset holds, as received."""
    engine = get_relational_engine()
    async with engine.get_async_session() as session:
        records = await session.scalars(
            select(MemoryWithdrawal.record)
            .where(MemoryWithdrawal.dataset_id == dataset_id)
            .order_by(MemoryWithdrawal.id)
        )
        return list(records)
