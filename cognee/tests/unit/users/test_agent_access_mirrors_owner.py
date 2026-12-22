"""An agent made with cognee.agents.create gets its owner's access to each dataset.

Read where the owner reads, write only where the owner writes. Runs against a real
database, so the grants and the owner's resulting access are what the permission
tables say.
"""

import asyncio
import os
import pathlib
from uuid import UUID, uuid4

import pytest

import cognee

_SYSTEM_ROOT = str(
    pathlib.Path(
        os.path.join(
            pathlib.Path(__file__).parent.parent.parent,
            ".cognee_system/test_agent_access_mirrors_owner",
        )
    ).resolve()
)


@pytest.fixture(autouse=True, scope="module")
def _isolated_db():
    """Point cognee at a database of its own so these rows never touch dev data."""
    from cognee.infrastructure.databases.relational.create_relational_engine import (
        create_relational_engine,
    )

    cognee.config.system_root_directory(_SYSTEM_ROOT)
    create_relational_engine.cache_clear()

    async def _run():
        import cognee.modules.users.models
        from cognee.infrastructure.databases.relational import get_relational_engine

        await get_relational_engine().create_database()

    asyncio.run(_run())
    create_relational_engine.cache_clear()


async def _user():
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.users.methods import get_user
    from cognee.modules.users.models import User

    user_id = uuid4()
    async with get_relational_engine().get_async_session() as session:
        session.add(
            User(
                id=user_id,
                email=f"{user_id}@example.com",
                hashed_password="x",
                is_active=True,
                is_superuser=False,
                is_verified=True,
            )
        )
        await session.commit()
    return await get_user(user_id)


async def _dataset_of(owner, *, shared_with=None, shared_permissions=()):
    """A dataset ``owner`` holds every permission on, optionally shared with another user."""
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models.Dataset import Dataset
    from cognee.modules.users.permissions.methods import give_permission_on_dataset

    dataset_id = uuid4()
    async with get_relational_engine().get_async_session() as session:
        session.add(Dataset(id=dataset_id, name=f"d-{dataset_id}", owner_id=owner.id))
        await session.commit()
    for permission in ("read", "write", "delete", "share"):
        await give_permission_on_dataset(owner, dataset_id, permission)
    for permission in shared_permissions:
        await give_permission_on_dataset(shared_with, dataset_id, permission)
    return dataset_id


async def _holds(principal_id, permission, dataset_id) -> bool:
    from cognee.modules.users.exceptions import PermissionDeniedError
    from cognee.modules.users.permissions.methods import get_specific_user_permission_datasets

    try:
        await get_specific_user_permission_datasets(principal_id, permission, [dataset_id])
        return True
    except PermissionDeniedError:
        return False


@pytest.mark.asyncio
async def test_agent_gets_read_and_write_on_a_dataset_its_owner_writes():
    owner = await _user()
    dataset_id = await _dataset_of(owner)

    created = await cognee.agents.create(f"rw-{uuid4()}", datasets=[dataset_id], user=owner)
    agent_id = UUID(created["agent_id"])

    assert await _holds(agent_id, "read", dataset_id)
    assert await _holds(agent_id, "write", dataset_id)


@pytest.mark.asyncio
async def test_agent_gets_read_only_on_a_dataset_its_owner_only_reads():
    owner = await _user()
    reader = await _user()
    dataset_id = await _dataset_of(owner, shared_with=reader, shared_permissions=("read",))

    created = await cognee.agents.create(f"ro-{uuid4()}", datasets=[dataset_id], user=reader)
    agent_id = UUID(created["agent_id"])

    assert await _holds(agent_id, "read", dataset_id)
    assert not await _holds(agent_id, "write", dataset_id)
    # The reader reaches what their agents reach, so their own access is unchanged too.
    assert await _holds(reader.id, "read", dataset_id)
    assert not await _holds(reader.id, "write", dataset_id)
