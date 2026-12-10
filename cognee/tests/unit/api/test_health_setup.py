from types import SimpleNamespace

import pytest

from cognee.api.v1.health import setup as health_setup
from cognee.api.v1.health.routers import get_setup_health_router
from cognee.api.v1.health.setup import (
    _embedding_config_info,
    _endpoint_type,
    _llm_config_info,
    _remediation_for,
    _safe_error,
)
from cognee.modules.operations.scrub_error import scrub_error_message


def test_endpoint_type_redacts_host_details():
    assert _endpoint_type(None) == "default"
    assert _endpoint_type("http://localhost:8000") == "local"
    assert _endpoint_type("https://my-azure-endpoint.openai.azure.com") == "azure"
    assert _endpoint_type("https://api.openai.com/v1") == "custom_http"
    assert _endpoint_type("custom") == "configured"


def test_safe_error_does_not_require_secret_input():
    err = Exception("connection failed")
    msg = _safe_error(err)
    assert isinstance(msg, str)
    assert "connection" in msg.lower() or msg


def test_remediation_mentions_next_step():
    assert "LLM_PROVIDER" in _remediation_for("llm_provider", "timeout")
    assert "dimension" in _remediation_for("embedding_service", "vector size mismatch").lower()


def test_setup_router_registers_literal_end_to_end_before_component():
    paths = [route.path for route in get_setup_health_router().routes]
    assert paths.index("/test/end-to-end") < paths.index("/test/{component}")


def test_scrub_error_message_redacts_connection_url_password():
    scrubbed = scrub_error_message(
        "connect postgresql://admin:s3cr3t@db.internal:5432/cognee failed"
    )
    assert "s3cr3t" not in scrubbed
    assert "[secret]" in scrubbed


@pytest.mark.asyncio
async def test_llm_config_is_invalid_when_keyed_provider_has_no_key(monkeypatch):
    fake_config = SimpleNamespace(
        llm_provider="openai",
        llm_model="gpt-test",
        llm_api_key="",
        llm_endpoint=None,
        llm_instructor_mode="json_schema_mode",
    )
    monkeypatch.setattr(health_setup, "get_llm_config", lambda: fake_config)
    monkeypatch.setattr(
        health_setup, "resolve_structured_output_framework", lambda config: "instructor"
    )

    info, _ = await _llm_config_info()

    assert info.config.valid is False
    assert "API key is not set" in info.config.details


@pytest.mark.asyncio
async def test_embedding_reports_resolved_dimension_not_raw_config(monkeypatch):
    # Raw config says 3072 (OpenAI default), but the engine resolves a local
    # fastembed model at 1024 when no key is configured.
    fake_config = SimpleNamespace(
        embedding_api_key="",
        embedding_endpoint=None,
        embedding_dimensions=3072,
    )
    monkeypatch.setattr(health_setup, "get_embedding_context_config", lambda: fake_config)
    monkeypatch.setattr(health_setup, "get_llm_context_config", lambda: SimpleNamespace())
    monkeypatch.setattr(
        health_setup,
        "resolve_embedding_defaults",
        lambda config, llm_config: ("fastembed", "pplx-embed", 1024),
    )

    info, _ = await _embedding_config_info()

    assert info.provider == "fastembed"
    assert info.vector_dimension == 1024
    assert info.config.valid is True
