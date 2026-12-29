"""Tests for GET /activity/export/{dataset_id}."""

import importlib
from contextlib import asynccontextmanager
from types import SimpleNamespace
from urllib.parse import quote
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

router_module = importlib.import_module("cognee.api.v1.activity.routers.get_activity_router")


class _FakeScalarResult:
    def __init__(self, items):
        self._items = items

    def scalar_one_or_none(self):
        return self._items[0] if self._items else None

    def scalars(self):
        return self

    def all(self):
        return list(self._items)


class _FakeSession:
    def __init__(self, dataset):
        self._dataset = dataset
        self._calls = 0

    async def execute(self, _stmt):
        self._calls += 1
        if self._calls == 1:
            return _FakeScalarResult([self._dataset])
        return _FakeScalarResult([])


class _FakeEngine:
    def __init__(self, dataset):
        self._dataset = dataset

    @asynccontextmanager
    async def get_async_session(self):
        yield _FakeSession(self._dataset)


def _make_client(monkeypatch, dataset_name: str):
    dataset_id = uuid4()
    dataset = SimpleNamespace(id=dataset_id, name=dataset_name)
    user = SimpleNamespace(id=uuid4(), email="alice@example.com")

    async def _permitted(_user_id, _perm, dataset_ids):
        return [SimpleNamespace(id=dataset_ids[0])]

    async def _graph_data(_dataset_id, _user):
        return {"nodes": [], "edges": []}

    from cognee.infrastructure.databases import relational as relational_module
    from cognee.modules.graph import methods as graph_methods

    monkeypatch.setattr(router_module, "get_specific_user_permission_datasets", _permitted)
    monkeypatch.setattr(relational_module, "get_relational_engine", lambda: _FakeEngine(dataset))
    monkeypatch.setattr(graph_methods, "get_formatted_graph_data", _graph_data)

    app = FastAPI()
    app.include_router(router_module.get_activity_router(), prefix="/activity")
    app.dependency_overrides[router_module.get_authenticated_user] = lambda: user
    return TestClient(app), dataset_id


def test_export_dataset_markdown_non_ascii_dataset_name(monkeypatch):
    client, dataset_id = _make_client(monkeypatch, "研究")

    response = client.get(f"/activity/export/{dataset_id}")

    assert response.status_code == 200
    expected_filename = quote("研究-memory-export.md", safe="")
    assert response.headers["content-disposition"] == (
        f"attachment; filename*=UTF-8''{expected_filename}"
    )
    assert "# Dataset: 研究" in response.text


def test_export_dataset_markdown_ascii_dataset_name(monkeypatch):
    client, dataset_id = _make_client(monkeypatch, "my_dataset")

    response = client.get(f"/activity/export/{dataset_id}")

    assert response.status_code == 200
    assert response.headers["content-disposition"] == (
        'attachment; filename="my_dataset-memory-export.md"'
    )
    assert "# Dataset: my_dataset" in response.text


def test_export_dataset_markdown_quoted_ascii_name_uses_rfc5987(monkeypatch):
    # check_dataset_name allows quotes. A raw filename="a"b-..." header is malformed;
    # quote(safe="") must send filename* so a later "encode only non-ASCII" change cannot regress.
    client, dataset_id = _make_client(monkeypatch, 'a"b')

    response = client.get(f"/activity/export/{dataset_id}")

    assert response.status_code == 200
    expected_filename = quote('a"b-memory-export.md', safe="")
    assert response.headers["content-disposition"] == (
        f"attachment; filename*=UTF-8''{expected_filename}"
    )
    assert '# Dataset: a"b' in response.text
