"""Tests for the POST /v1/forget endpoint with memory_only flag.

Covers:
- memory_only is passed through to the forget() function
- Validation error when memory_only=True without dataset
"""

import importlib
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from cognee.api.client import app
from cognee.modules.users.methods import get_authenticated_user

forget_pkg = importlib.import_module("cognee.api.v1.forget")


@pytest.fixture(scope="session")
def test_client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def mock_default_user():
    return SimpleNamespace(
        id=str(uuid.uuid4()),
        email="test@example.com",
        is_active=True,
        tenant_id=str(uuid.uuid4()),
    )


@pytest.fixture
def client(test_client, mock_default_user):
    async def override_get_authenticated_user():
        return mock_default_user

    app.dependency_overrides[get_authenticated_user] = override_get_authenticated_user
    yield test_client
    app.dependency_overrides.pop(get_authenticated_user, None)


def test_forget_endpoint_passes_memory_only_flag(client, mock_default_user):
    """POST /v1/forget with memory_only=True passes the flag to forget()."""
    dataset_id = str(uuid.uuid4())
    expected_result = {
        "dataset_id": dataset_id,
        "data_records_reset": 3,
        "status": "success",
    }

    with patch.object(forget_pkg, "forget", new_callable=AsyncMock) as mock_forget:
        mock_forget.return_value = expected_result

        response = client.post(
            "/api/v1/forget",
            json={"dataset_id": dataset_id, "memory_only": True},
        )

        assert response.status_code == 200
        assert response.json() == expected_result

        mock_forget.assert_awaited_once()
        call_kwargs = mock_forget.call_args.kwargs
        assert call_kwargs["memory_only"] is True
        assert call_kwargs["dataset_id"] == uuid.UUID(dataset_id)


def test_forget_endpoint_passes_clean_history_flag(client):
    """POST /v1/forget with cleanHistory=true passes clean_history=True to forget()."""
    dataset_id = str(uuid.uuid4())
    data_id = str(uuid.uuid4())

    with patch.object(forget_pkg, "forget", new_callable=AsyncMock) as mock_forget:
        mock_forget.return_value = {"status": "success", "history_cleaned": True}

        response = client.post(
            "/api/v1/forget",
            json={"datasetId": dataset_id, "dataId": data_id, "cleanHistory": True},
        )

        assert response.status_code == 200
        call_kwargs = mock_forget.call_args.kwargs
        assert call_kwargs["clean_history"] is True
        assert call_kwargs["data_id"] == uuid.UUID(data_id)


def test_forget_endpoint_clean_history_defaults_to_false(client):
    with patch.object(forget_pkg, "forget", new_callable=AsyncMock) as mock_forget:
        mock_forget.return_value = {"status": "success"}

        client.post("/api/v1/forget", json={"dataset_id": str(uuid.uuid4())})

        assert mock_forget.call_args.kwargs["clean_history"] is False


def test_forget_endpoint_memory_only_defaults_to_false(client):
    """POST /v1/forget without memory_only should default to False."""
    with patch.object(forget_pkg, "forget", new_callable=AsyncMock) as mock_forget:
        mock_forget.return_value = {"status": "success", "datasets_removed": 0}

        response = client.post(
            "/api/v1/forget",
            json={"everything": True},
        )

        assert response.status_code == 200
        call_kwargs = mock_forget.call_args.kwargs
        assert call_kwargs["memory_only"] is False


def test_forget_endpoint_memory_only_with_data_id(client):
    """POST /v1/forget with memory_only + dataset + data_id passes all params."""
    dataset_id = str(uuid.uuid4())
    data_id = str(uuid.uuid4())

    with patch.object(forget_pkg, "forget", new_callable=AsyncMock) as mock_forget:
        mock_forget.return_value = {
            "data_id": data_id,
            "dataset_id": dataset_id,
            "status": "success",
        }

        response = client.post(
            "/api/v1/forget",
            json={"dataset_id": dataset_id, "data_id": data_id, "memory_only": True},
        )

        assert response.status_code == 200
        call_kwargs = mock_forget.call_args.kwargs
        assert call_kwargs["memory_only"] is True
        assert call_kwargs["data_id"] == uuid.UUID(data_id)
        assert call_kwargs["dataset_id"] == uuid.UUID(dataset_id)


def test_forget_endpoint_names_an_invalid_reason(client):
    """An unknown reason is a 422 that names the reason, not the dataset arguments."""
    response = client.post(
        "/api/v1/forget",
        json={"datasetId": str(uuid.uuid4()), "dataId": str(uuid.uuid4()), "reason": "tidying"},
    )

    assert response.status_code == 422
    assert "reason" in response.json()["error"]
