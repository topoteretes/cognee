"""Root-overlap exclusion for folder sources (FR-0032).

Roots never overlap within one dataset. The check and the insert are
serialized per dataset: ``locked_dataset`` holds an in-process per-dataset
lock (plus a ``SELECT ... FOR UPDATE`` on the dataset row where the backend
supports row locks) across the whole check-and-insert, so two concurrent
creates in one API process cannot both pass (the team stack runs one
worker, FR-0032 E5). Holding the lock only for the check would still race:
the insert is an await away, and a second create could check in between.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

from sqlalchemy import select

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.data.models import Dataset
from cognee.modules.integrations.local_folder.service import (
    SourceConflictError,
    find_source_by_dataset_and_root,
    roots_overlap,
)

_locks: dict[UUID, asyncio.Lock] = {}


def _lock_for(dataset_id: UUID) -> asyncio.Lock:
    return _locks.setdefault(dataset_id, asyncio.Lock())


@asynccontextmanager
async def locked_dataset(dataset_id: UUID) -> AsyncIterator[None]:
    """Serialize source creation per dataset across check and insert."""
    async with _lock_for(dataset_id):
        async with get_relational_engine().get_async_session() as session:
            if session.bind is not None and session.bind.dialect.name == "postgresql":
                await session.execute(
                    select(Dataset.id).where(Dataset.id == dataset_id).with_for_update()
                )
                # The row lock lives on this session's transaction; keep the
                # session open for the critical section by holding it here.
                yield
                return
        yield


async def check_overlap_unlocked(dataset_id: UUID, root_path: Path) -> None:
    """The overlap check itself; callers must hold ``locked_dataset``."""
    existing = await find_source_by_dataset_and_root(dataset_id)
    for other in existing:
        other_root_raw = (other.provider_metadata or {}).get("root_uri")
        if not other_root_raw:
            continue
        from cognee.modules.integrations.local_folder.service import _resolve_root_input

        other_root = _resolve_root_input(str(other_root_raw))
        if roots_overlap(root_path, other_root):
            raise SourceConflictError("Root overlaps an existing folder source in this dataset.")


async def check_and_lock_overlap(dataset_id: UUID, root_path: Path) -> None:
    async with locked_dataset(dataset_id):
        await check_overlap_unlocked(dataset_id, root_path)
