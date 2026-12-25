"""Regression test: `DELETE /v1/datasets` requires an explicit dataset target.

The collection DELETE route used to delete EVERY dataset of the user: it took
no dataset argument, so ``DELETE /api/v1/datasets?dataset=<name>`` silently
deleted all datasets the user owned (the parameter was ignored) and a bare
``DELETE /api/v1/datasets`` was a delete-all. The route now requires an
explicit target, answers 400 without deleting anything when the target is
absent or empty, and deletes only the dataset the target names.
"""

import importlib
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee import datasets as datasets_sdk
from cognee.modules.users.methods import get_authenticated_user

router_module = importlib.import_module("cognee.api.v1.datasets.routers.get_datasets_router")


@pytest.fixture(scope="module")
def test_client():
    from cognee.api.v1.datasets.routers.get_datasets_router import get_datasets_router

    app = FastAPI()
    app.include_router(get_datasets_router(), prefix="/api/v1/datasets")
    with TestClient(app) as c:
        yield c


@pytest.fixture
def client(test_client, monkeypatch):

    async def override_get_authenticated_user():
        return SimpleNamespace(
            id=str(uuid.uuid4()),
            email="default@example.com",
            is_active=True,
            tenant_id=str(uuid.uuid4()),
        )

    test_client.app.dependency_overrides[get_authenticated_user] = override_get_authenticated_user

    # Keep the deletion surface observable: both SDK entry points become
    # AsyncMocks, so a test can assert the route deleted exactly nothing.
    monkeypatch.setattr(datasets_sdk, "empty_dataset", AsyncMock(return_value=None))
    monkeypatch.setattr(datasets_sdk, "delete_all", AsyncMock(return_value=None))
    monkeypatch.setattr(router_module, "send_telemetry", lambda *args, **kwargs: None)

    yield test_client

    test_client.app.dependency_overrides.pop(get_authenticated_user, None)


def _delete_calls():
    # Every SDK entry point that can delete datasets counts, so the refusal
    # tests fail if ANY deletion runs (not just the targeted path).
    return datasets_sdk.empty_dataset.call_args_list + datasets_sdk.delete_all.call_args_list


def test_delete_without_target_is_refused_and_deletes_nothing(client):
    response = client.delete("/api/v1/datasets")

    assert response.status_code == 400
    assert "dataset" in response.json()["detail"]
    assert len(_delete_calls()) == 0


def test_delete_with_empty_target_is_refused_and_deletes_nothing(client):
    response = client.delete("/api/v1/datasets", params={"dataset": ""})

    assert response.status_code == 400
    assert len(_delete_calls()) == 0


def test_delete_with_blank_target_is_refused_and_deletes_nothing(client):
    response = client.delete("/api/v1/datasets", params={"dataset": "   "})

    assert response.status_code == 400
    assert len(_delete_calls()) == 0


def test_delete_with_named_target_deletes_only_that_dataset(client, monkeypatch):
    dataset_id = uuid.uuid4()
    by_name = AsyncMock(return_value=[SimpleNamespace(id=dataset_id, name="review_probe")])
    monkeypatch.setattr(router_module, "get_datasets_by_name", by_name)

    response = client.delete("/api/v1/datasets", params={"dataset": "review_probe"})

    assert response.status_code == 200
    assert by_name.call_args[0][0] == ["review_probe"]
    assert len(_delete_calls()) == 1
    assert _delete_calls()[0].args[0] == dataset_id


def test_delete_with_uuid_target_skips_the_name_lookup(client, monkeypatch):
    dataset_id = uuid.uuid4()
    by_name = AsyncMock(return_value=[])
    monkeypatch.setattr(router_module, "get_datasets_by_name", by_name)

    response = client.delete("/api/v1/datasets", params={"dataset": str(dataset_id)})

    assert response.status_code == 200
    assert not by_name.called
    assert len(_delete_calls()) == 1
    assert _delete_calls()[0].args[0] == dataset_id


def test_delete_with_unknown_name_is_404_and_deletes_nothing(client, monkeypatch):
    monkeypatch.setattr(router_module, "get_datasets_by_name", AsyncMock(return_value=[]))

    response = client.delete("/api/v1/datasets", params={"dataset": "missing_dataset"})

    assert response.status_code == 404
    assert len(_delete_calls()) == 0
