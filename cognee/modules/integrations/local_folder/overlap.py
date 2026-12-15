"""Root-overlap exclusion for folder sources (FR-0032).

Roots never overlap within one dataset. The check and the insert are
serialized per dataset: ``SELECT ... FOR UPDATE`` on the dataset row where
the backend supports row locks, plus an in-process per-dataset lock, so two
concurrent creates in one API process cannot both pass (the team stack runs
one worker, FR-0032 E5).
"""

import asyncio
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


async def check_and_lock_overlap(dataset_id: UUID, root_path: Path) -> None:
    async with _lock_for(dataset_id):
        async with get_relational_engine().get_async_session() as session:
            if session.bind is not None and session.bind.dialect.name == "postgresql":
                await session.execute(
                    select(Dataset.id).where(Dataset.id == dataset_id).with_for_update()
                )
        existing = await find_source_by_dataset_and_root(dataset_id)
        for other in existing:
            other_root_raw = (other.provider_metadata or {}).get("root_uri")
            if not other_root_raw:
                continue
            from cognee.modules.integrations.local_folder.service import _resolve_root_input

            other_root = _resolve_root_input(str(other_root_raw))
            if roots_overlap(root_path, other_root):
                raise SourceConflictError(
                    "Root overlaps an existing folder source in this dataset."
                )
