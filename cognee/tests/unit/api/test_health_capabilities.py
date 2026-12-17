"""The health endpoint lists what a client may rely on (capabilities)."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.api.v1.health import HealthStatus, health_checker
from cognee.api.v1.health.routers.get_health_router import get_health_router
from cognee.modules.improve.config import get_improve_config


@pytest.fixture
def client(monkeypatch):
    class Healthy:
        status = HealthStatus.HEALTHY
        version = "test"

    async def healthy(detailed=False):
        return Healthy()

    monkeypatch.setattr(health_checker, "get_health_status", healthy)
    app = FastAPI()
    app.include_router(get_health_router(), prefix="/health")
    get_improve_config.cache_clear()
    yield TestClient(app)
    get_improve_config.cache_clear()


def test_coding_distillation_is_listed_only_when_the_server_runs_it(client, monkeypatch):
    """A plugin joining a server it did not start reads the distillation mode here."""
    monkeypatch.delenv("DISTILLATION_MODE", raising=False)
    get_improve_config.cache_clear()
    assert "coding_distillation_v1" not in client.get("/health").json()["capabilities"]

    monkeypatch.setenv("DISTILLATION_MODE", "coding")
    get_improve_config.cache_clear()
    capabilities = client.get("/health").json()["capabilities"]
    assert "coding_distillation_v1" in capabilities
    assert {"session_summary_v1", "context_usage_v1"} <= set(capabilities)
