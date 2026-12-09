"""A revoked grant raises the dataset's ``acl_version`` (plan unit 9)."""

import sys
from types import SimpleNamespace
from uuid import uuid4

import pytest
import pytest_asyncio

import cognee  # registers every relational model
from cognee.infrastructure.databases.relational import Base
from cognee.infrastructure.databases.relational.create_relational_engine import (
    create_relational_engine,
)
from cognee.modules.data.models import Dataset
from cognee.modules.users.models import ACL, Permission
from cognee.modules.users.permissions.methods import give_permission_on_dataset
from cognee.modules.users.permissions.methods.revoke_permission_on_dataset import (
    revoke_permission_on_dataset,
)
from cognee.modules.users.tenants.methods.revoke_tenant_access import revoke_tenant_access

pytestmark = pytest.mark.asyncio

# The package re-exports each function under its module's name.
METHODS = "cognee.modules.users.permissions.methods"


@pytest_asyncio.fixture
async def engine(tmp_path, monkeypatch):
    engine = create_relational_engine(
        db_path=str(tmp_path),
        db_name="acl_version_test.db",
        db_host="",
        db_port="",
        db_username="",
        db_password="",
        db_provider="sqlite",
    )
    async with engine.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    for name in ("give_permission_on_dataset", "revoke_permission_on_dataset"):
        monkeypatch.setattr(
            sys.modules[f"{METHODS}.{name}"], "get_relational_engine", lambda: engine
        )
    yield engine
    await engine.engine.dispose()


async def _add_dataset(engine, tenant_id=None):
    dataset_id = uuid4()
    async with engine.get_async_session() as session:
        session.add(Dataset(id=dataset_id, name="notes", owner_id=uuid4(), tenant_id=tenant_id))
        await session.commit()
    return dataset_id


async def _acl_version(engine, dataset_id) -> int:
    async with engine.get_async_session() as session:
        return (await session.get(Dataset, dataset_id)).acl_version


async def test_revoke_raises_the_version_and_a_grant_does_not(engine):
    dataset_id, other_dataset_id = await _add_dataset(engine), await _add_dataset(engine)
    principal = SimpleNamespace(id=uuid4())

    await give_permission_on_dataset(principal, dataset_id, "read")
    await give_permission_on_dataset(principal, dataset_id, "write")
    assert await _acl_version(engine, dataset_id) == 0

    await revoke_permission_on_dataset(principal, dataset_id, "read")
    assert await _acl_version(engine, dataset_id) == 1

    await revoke_permission_on_dataset(principal, dataset_id, "write")
    assert await _acl_version(engine, dataset_id) == 2
    assert await _acl_version(engine, other_dataset_id) == 0


async def test_revoking_a_grant_that_is_not_held_changes_nothing(engine):
    dataset_id = await _add_dataset(engine)
    await give_permission_on_dataset(SimpleNamespace(id=uuid4()), dataset_id, "read")

    await revoke_permission_on_dataset(SimpleNamespace(id=uuid4()), dataset_id, "read")

    assert await _acl_version(engine, dataset_id) == 0


async def test_losing_tenant_access_raises_the_version_of_the_datasets_it_reached(engine):
    tenant_id, user_id = uuid4(), uuid4()
    granted = await _add_dataset(engine, tenant_id)
    not_granted = await _add_dataset(engine, tenant_id)
    elsewhere = await _add_dataset(engine, uuid4())
    async with engine.get_async_session() as session:
        permissions = [Permission(id=uuid4(), name=name) for name in ("read", "write")]
        session.add_all(permissions)
        session.add_all(
            ACL(principal_id=user_id, permission_id=permission.id, dataset_id=dataset_id)
            for dataset_id in (granted, elsewhere)
            for permission in permissions
        )
        await session.commit()

    async with engine.get_async_session() as session:
        await revoke_tenant_access(session, user_id, tenant_id)
        await session.commit()

    # Once per dataset, however many of its grants went.
    assert await _acl_version(engine, granted) == 1
    assert await _acl_version(engine, not_granted) == 0
    assert await _acl_version(engine, elsewhere) == 0
