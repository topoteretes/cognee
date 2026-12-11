"""The space a dataset is, and its grants as principal names.

Pure tests: the relational engine and the owner lookup are faked.
"""

import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest

import cognee.modules.users.permissions.methods
from cognee.infrastructure.databases.exceptions import EntityNotFoundError
from cognee.modules.users.permissions.methods import DatasetSpace, get_dataset_space
from cognee.modules.users.permissions.methods.get_dataset_grants import principal_name

# The package re-exports each function under its module's name, so the modules
# are reached through sys.modules for patching.
grants_module = sys.modules["cognee.modules.users.permissions.methods.get_dataset_grants"]
space_module = sys.modules["cognee.modules.users.permissions.methods.get_dataset_space"]

ROLE, TENANT, OTHER_USER = f"team:{uuid4()}", f"org:{uuid4()}", f"user:{uuid4()}"


def patch_space(monkeypatch, grants, parent_user_id=None):
    dataset = SimpleNamespace(id=uuid4(), owner_id=uuid4())

    async def fake_get_user(user_id):
        assert user_id == dataset.owner_id
        return SimpleNamespace(id=user_id, parent_user_id=parent_user_id)

    async def fake_get_dataset_grants(dataset_id):
        assert dataset_id == dataset.id
        return grants

    monkeypatch.setattr(space_module, "get_user", fake_get_user)
    monkeypatch.setattr(space_module, "get_dataset_grants", fake_get_dataset_grants)
    return dataset


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "grants, parent_user_id, kind",
    [
        ([], None, "user"),
        ([(OTHER_USER, "read")], None, "user"),  # shared with a person: still a user space
        ([], uuid4(), "agent"),
        ([(ROLE, "read")], None, "team"),
        ([(ROLE, "read")], uuid4(), "team"),  # a reader wider than the owner decides
        ([(ROLE, "read"), (TENANT, "read")], None, "org"),
        ([(TENANT, "write"), (ROLE, "share")], None, "user"),  # only read widens a space
        ([(TENANT, "write"), (ROLE, "read")], None, "team"),
    ],
)
async def test_kind_is_the_widest_reader(monkeypatch, grants, parent_user_id, kind):
    dataset = patch_space(monkeypatch, grants, parent_user_id)
    owner_kind = "agent" if parent_user_id else "user"

    assert await get_dataset_space(dataset) == DatasetSpace(
        name=f"{kind}:{dataset.id}", kind=kind, owner=f"{owner_kind}:{dataset.owner_id}"
    )


@pytest.mark.asyncio
async def test_a_dataset_whose_owner_account_is_gone_is_still_a_space(monkeypatch):
    dataset = patch_space(monkeypatch, [(ROLE, "read")])

    async def owner_is_gone(user_id):
        raise EntityNotFoundError(message=f"Could not find user: {user_id}")

    monkeypatch.setattr(space_module, "get_user", owner_is_gone)

    assert await get_dataset_space(dataset) == DatasetSpace(
        name=f"team:{dataset.id}", kind="team", owner=f"user:{dataset.owner_id}"
    )


def test_principal_names():
    principal_id = uuid4()
    assert principal_name("user", principal_id) == f"user:{principal_id}"
    assert principal_name("user", principal_id, is_agent=True) == f"agent:{principal_id}"
    assert principal_name("role", principal_id) == f"team:{principal_id}"
    assert principal_name("tenant", principal_id) == f"org:{principal_id}"
    with pytest.raises(KeyError):
        principal_name("principal", principal_id)


@pytest.mark.asyncio
async def test_grants_name_principals_by_id(monkeypatch):
    user_id, agent_id, role_id, tenant_id = uuid4(), uuid4(), uuid4(), uuid4()
    rows = [
        (tenant_id, "tenant", None, "read"),
        (role_id, "role", None, "write"),
        (agent_id, "user", user_id, "read"),
        (user_id, "user", None, "share"),
    ]

    @asynccontextmanager
    async def get_async_session():
        async def execute(statement):
            return SimpleNamespace(all=lambda: rows)

        yield SimpleNamespace(execute=execute)

    monkeypatch.setattr(
        grants_module,
        "get_relational_engine",
        lambda: SimpleNamespace(get_async_session=get_async_session),
    )

    assert await grants_module.get_dataset_grants(uuid4()) == sorted(
        [
            (f"org:{tenant_id}", "read"),
            (f"team:{role_id}", "write"),
            (f"agent:{agent_id}", "read"),
            (f"user:{user_id}", "share"),
        ]
    )
