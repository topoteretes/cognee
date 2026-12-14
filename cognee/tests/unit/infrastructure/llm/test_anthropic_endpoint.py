import pytest

pytest.importorskip("anthropic")

from cognee.context_global_variables import llm_config as llm_config_ctx
from cognee.infrastructure.llm.config import LLMConfig
from cognee.infrastructure.llm.structured_output_framework.litellm_instructor.llm.anthropic.adapter import (
    AnthropicAdapter,
)
from cognee.infrastructure.llm.structured_output_framework.litellm_instructor.llm.get_llm_client import (
    _get_llm_client_cached,
    get_llm_client,
)


def _anthropic_config(endpoint):
    return LLMConfig(
        llm_provider="anthropic",
        llm_model="claude-sonnet-4-5",
        llm_api_key="test-key",
        llm_endpoint=endpoint,
        llm_max_completion_tokens=1024,
    )


def _build_client(monkeypatch, endpoint):
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    _get_llm_client_cached.cache_clear()
    token = llm_config_ctx.set(_anthropic_config(endpoint))
    try:
        return get_llm_client()
    finally:
        llm_config_ctx.reset(token)
        _get_llm_client_cached.cache_clear()


def test_llm_endpoint_is_used_as_anthropic_base_url(monkeypatch):
    captured = {}
    real = AnthropicAdapter.__init__.__globals__["anthropic"].AsyncAnthropic

    def spy(**kwargs):
        captured.update(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(AnthropicAdapter.__init__.__globals__["anthropic"], "AsyncAnthropic", spy)
    client = _build_client(monkeypatch, "https://gateway.example.test")

    assert isinstance(client, AnthropicAdapter)
    assert captured["base_url"] == "https://gateway.example.test"
    assert client.endpoint == "https://gateway.example.test"


def test_blank_endpoint_keeps_anthropic_default(monkeypatch):
    captured = {}
    real = AnthropicAdapter.__init__.__globals__["anthropic"].AsyncAnthropic

    def spy(**kwargs):
        captured.update(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(AnthropicAdapter.__init__.__globals__["anthropic"], "AsyncAnthropic", spy)
    _build_client(monkeypatch, "")

    assert captured.get("base_url") is None
