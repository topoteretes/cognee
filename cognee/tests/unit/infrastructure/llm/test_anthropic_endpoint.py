from unittest.mock import AsyncMock, patch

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


@pytest.mark.parametrize(
    ("endpoint", "expected_url"),
    [("https://gateway.example.test", "https://gateway.example.test"), ("", None)],
)
def test_anthropic_base_url(monkeypatch, endpoint, expected_url):
    with (
        patch("anthropic.DefaultAsyncHttpxClient"),
        patch("anthropic.AsyncAnthropic") as sdk_client,
    ):
        sdk_client.return_value.messages.create = AsyncMock()
        client = _build_client(monkeypatch, endpoint)

    assert isinstance(client, AnthropicAdapter)
    assert sdk_client.call_args.kwargs["base_url"] == expected_url
    assert client.endpoint == endpoint
