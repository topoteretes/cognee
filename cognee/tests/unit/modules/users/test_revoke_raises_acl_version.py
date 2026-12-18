"""Every change to a dataset's ACL rows, a grant or a deletion, raises its ``acl_version``."""

import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import pytest_asyncio

import cognee  # registers every relational model
import cognee.modules.integrations.models  # sync policies are deleted with a user
from cognee.infrastructure.databases.relational import Base
from cognee.infrastructure.databases.relational.create_relational_engine import (
    create_relational_engine,
)
from cognee.modules.data.exceptions.exceptions import DatasetNotFoundError
from cognee.modules.data.models import Dataset
from cognee.modules.users.methods.delete_user import delete_user
from cognee.modules.users.models import ACL, Permission, Role, User
from cognee.modules.users.permissions.methods import give_permission_on_dataset
from cognee.modules.users.permissions.methods.get_dataset_grants import (
    DatasetGrants,
    get_dataset_grants,
)
from cognee.modules.users.permissions.methods.revoke_permission_on_dataset import (
    revoke_permission_on_dataset,
)
from cognee.modules.users.roles.methods.delete_role import delete_role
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
    for name in (
        "give_permission_on_dataset",
        "revoke_permission_on_dataset",
        "get_dataset_grants",
    ):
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


async def test_a_grant_and_a_revoke_each_raise_the_version(engine):
    dataset_id, other_dataset_id = await _add_dataset(engine), await _add_dataset(engine)
    principal = SimpleNamespace(id=uuid4())

    await give_permission_on_dataset(principal, dataset_id, "read")
    await give_permission_on_dataset(principal, dataset_id, "write")
    assert await _acl_version(engine, dataset_id) == 2

    await revoke_permission_on_dataset(principal, dataset_id, "read")
    assert await _acl_version(engine, dataset_id) == 3

    await revoke_permission_on_dataset(principal, dataset_id, "write")
    assert await _acl_version(engine, dataset_id) == 4
    assert await _acl_version(engine, other_dataset_id) == 0


async def test_revoking_a_grant_that_is_not_held_changes_nothing(engine):
    dataset_id = await _add_dataset(engine)
    await give_permission_on_dataset(SimpleNamespace(id=uuid4()), dataset_id, "read")

    await revoke_permission_on_dataset(SimpleNamespace(id=uuid4()), dataset_id, "read")

    assert await _acl_version(engine, dataset_id) == 1


async def test_granting_a_permission_already_held_changes_nothing(engine):
    dataset_id = await _add_dataset(engine)
    principal = SimpleNamespace(id=uuid4())
    await give_permission_on_dataset(principal, dataset_id, "read")

    await give_permission_on_dataset(principal, dataset_id, "read")

    assert await _acl_version(engine, dataset_id) == 1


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


async def test_deleting_a_role_that_holds_grants_raises_the_version(engine, monkeypatch):
    role_module = sys.modules["cognee.modules.users.roles.methods.delete_role"]
    monkeypatch.setattr(role_module, "get_relational_engine", lambda: engine)
    monkeypatch.setattr(role_module, "has_user_management_permission", AsyncMock())
    granted, untouched = await _add_dataset(engine), await _add_dataset(engine)
    role = Role(id=uuid4(), name="reviewers", tenant_id=uuid4())
    permission = Permission(id=uuid4(), name="read")
    async with engine.get_async_session() as session:
        session.add_all([role, permission])
        session.add(ACL(principal_id=role.id, permission_id=permission.id, dataset_id=granted))
        await session.commit()

    await delete_role(role.id, owner_id=uuid4())

    assert await _acl_version(engine, granted) == 1
    assert await _acl_version(engine, untouched) == 0


async def test_deleting_a_user_who_holds_grants_raises_the_version(engine, monkeypatch):
    user_module = sys.modules["cognee.modules.users.methods.delete_user"]
    monkeypatch.setattr(user_module, "get_relational_engine", lambda: engine)
    granted, untouched = await _add_dataset(engine), await _add_dataset(engine)
    user = User(id=uuid4(), email="leaver@example.com", hashed_password="unused")
    permission = Permission(id=uuid4(), name="read")
    async with engine.get_async_session() as session:
        session.add_all([user, permission])
        session.add(ACL(principal_id=user.id, permission_id=permission.id, dataset_id=granted))
        await session.commit()

    await delete_user(user.email)

    assert await _acl_version(engine, granted) == 1
    assert await _acl_version(engine, untouched) == 0


async def test_the_grant_list_is_read_with_its_version(engine):
    dataset_id = await _add_dataset(engine)
    assert await get_dataset_grants(dataset_id) == DatasetGrants(version=0, grants=[])
    user = User(id=uuid4(), email="reader@example.com", hashed_password="unused")
    async with engine.get_async_session() as session:
        session.add(user)
        await session.commit()

    await give_permission_on_dataset(user, dataset_id, "read")

    assert await get_dataset_grants(dataset_id) == DatasetGrants(
        version=1, grants=[(f"user:{user.id}", "read")]
    )
    with pytest.raises(DatasetNotFoundError):
        await get_dataset_grants(uuid4())
