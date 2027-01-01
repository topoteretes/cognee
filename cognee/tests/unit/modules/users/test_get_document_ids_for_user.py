from importlib import import_module
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cognee.infrastructure.databases.exceptions import EntityNotFoundError

PACKAGE = "cognee.modules.users.permissions.methods"
target = import_module(f"{PACKAGE}.get_document_ids_for_user")
specific = import_module(f"{PACKAGE}.get_specific_user_permission_datasets")
all_datasets = import_module(f"{PACKAGE}.get_all_user_permission_datasets")


async def _value(value):
    return value


class _User:
    def __init__(self):
        self.id, self.tenant_id = uuid4(), uuid4()
        self.tenant = SimpleNamespace(id=self.tenant_id)
        self.role = SimpleNamespace(id=uuid4())

    @property
    def awaitable_attrs(self):
        return _AwaitableAttrs(self)


class _AwaitableAttrs:
    """Create each coroutine only when it is accessed, so none is left unawaited."""

    def __init__(self, user):
        self._user = user

    @property
    def tenants(self):
        return _value([self._user.tenant])

    @property
    def roles(self):
        return _value([self._user.role])


def _dataset(tenant_id):
    return SimpleNamespace(id=uuid4(), tenant_id=tenant_id)


@pytest.fixture
def user(monkeypatch):
    return_user = _User()

    async def get_user(user_id):
        if user_id != return_user.id:
            raise EntityNotFoundError(message="Could not find user")
        return return_user

    async def get_user_agents(_user_id):
        return []

    async def get_dataset_data(dataset_id):
        return [SimpleNamespace(id=f"doc-{dataset_id}")]

    monkeypatch.setattr(specific, "get_user", get_user)
    monkeypatch.setattr(all_datasets, "get_user_agents", get_user_agents)
    monkeypatch.setattr(target, "get_dataset_data", get_dataset_data)
    return return_user


def _grant(monkeypatch, grants):
    async def get_principal_datasets(principal, _permission_type):
        return grants.get(principal.id, [])

    monkeypatch.setattr(all_datasets, "get_principal_datasets", get_principal_datasets)


@pytest.mark.asyncio
@pytest.mark.parametrize("principal", ["user", "role", "tenant"])
async def test_includes_direct_and_inherited_grants(monkeypatch, user, principal):
    dataset = _dataset(user.tenant_id)
    principal_id = {"user": user.id, "role": user.role.id, "tenant": user.tenant.id}[principal]
    _grant(monkeypatch, {principal_id: [dataset]})

    assert await target.get_document_ids_for_user(user.id) == [f"doc-{dataset.id}"]


@pytest.mark.asyncio
async def test_excludes_grants_from_another_tenant(monkeypatch, user):
    _grant(monkeypatch, {user.id: [_dataset(uuid4())]})

    assert await target.get_document_ids_for_user(user.id) == []


@pytest.mark.asyncio
async def test_dataset_ids_only_narrow_readable_datasets(monkeypatch, user):
    first, second = _dataset(user.tenant_id), _dataset(user.tenant_id)
    _grant(monkeypatch, {user.id: [first, second]})

    result = await target.get_document_ids_for_user(user.id, [second.id, uuid4()])

    assert result == [f"doc-{second.id}"]
    assert await target.get_document_ids_for_user(user.id, []) == []


@pytest.mark.asyncio
async def test_unknown_user_gets_no_documents(user):
    assert await target.get_document_ids_for_user(uuid4()) == []
