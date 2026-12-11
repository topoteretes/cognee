"""Embedding timeouts must be reported as 504, not as a 422 configuration error.

The telemetry report in #7072 counts recall/search failures where a slow provider
surfaced as ``EmbeddingException`` (422). A caller cannot tell that apart from a
bad endpoint or model, so it changes settings instead of backing off. Each engine
now raises the shared ``EmbeddingTimeoutError`` (504); configuration failures keep
the existing 422 and cancellation keeps propagating.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import litellm
import openai
import pytest
from tenacity import stop_after_attempt

from cognee.infrastructure.databases.exceptions import (
    EmbeddingException,
    EmbeddingTimeoutError,
)
from cognee.infrastructure.databases.vector.embeddings.LiteLLMEmbeddingEngine import (
    LiteLLMEmbeddingEngine,
)
from cognee.infrastructure.databases.vector.embeddings.OllamaEmbeddingEngine import (
    OllamaEmbeddingEngine,
)
from cognee.infrastructure.databases.vector.embeddings.OpenAICompatibleEmbeddingEngine import (
    OpenAICompatibleEmbeddingEngine,
)


def _without_retries(engine):
    """Collapse the tenacity ladder so one simulated timeout is the whole call."""
    engine._embed_request = engine._embed_request.retry_with(stop=stop_after_attempt(1)).__get__(
        engine
    )
    return engine


@pytest.mark.asyncio
async def test_litellm_timeout_is_reported_as_504(monkeypatch):
    monkeypatch.setenv("MOCK_EMBEDDING", "false")

    async def _timeout(**_kwargs):
        raise asyncio.TimeoutError()

    monkeypatch.setattr(litellm, "aembedding", _timeout)
    engine = _without_retries(LiteLLMEmbeddingEngine(dimensions=4))

    with pytest.raises(EmbeddingTimeoutError) as info:
        await engine.embed_text(["hello"])

    assert info.value.status_code == 504


@pytest.mark.asyncio
async def test_litellm_cancellation_still_propagates(monkeypatch):
    monkeypatch.setenv("MOCK_EMBEDDING", "false")

    async def _cancel(**_kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(litellm, "aembedding", _cancel)
    engine = _without_retries(LiteLLMEmbeddingEngine(dimensions=4))

    with pytest.raises(asyncio.CancelledError):
        await engine.embed_text(["hello"])


@pytest.mark.asyncio
async def test_litellm_provider_timeout_is_reported_as_504(monkeypatch):
    """litellm raises its own Timeout for a provider-level deadline, not asyncio's."""
    monkeypatch.setenv("MOCK_EMBEDDING", "false")

    async def _timeout(**_kwargs):
        raise litellm.exceptions.Timeout(
            message="provider timed out", llm_provider="openai", model="test-model"
        )

    monkeypatch.setattr(litellm, "aembedding", _timeout)
    engine = _without_retries(LiteLLMEmbeddingEngine(dimensions=4))

    with pytest.raises(EmbeddingTimeoutError) as info:
        await engine.embed_text(["hello"])

    assert info.value.status_code == 504


@pytest.mark.asyncio
async def test_litellm_httpx_read_timeout_is_reported_as_504(monkeypatch):
    monkeypatch.setenv("MOCK_EMBEDDING", "false")

    async def _timeout(**_kwargs):
        raise httpx.ReadTimeout("read timed out")

    monkeypatch.setattr(litellm, "aembedding", _timeout)
    engine = _without_retries(LiteLLMEmbeddingEngine(dimensions=4))

    with pytest.raises(EmbeddingTimeoutError) as info:
        await engine.embed_text(["hello"])

    assert info.value.status_code == 504


@pytest.mark.asyncio
async def test_openai_compatible_provider_timeout_is_reported_as_504(monkeypatch):
    monkeypatch.setenv("MOCK_EMBEDDING", "false")
    engine = _without_retries(
        OpenAICompatibleEmbeddingEngine(
            model="test-model",
            dimensions=4,
            endpoint="http://localhost:1",
            api_key="test-key",
        )
    )
    engine._client = MagicMock()
    engine._client.embeddings.create = AsyncMock(
        side_effect=openai.APITimeoutError(request=httpx.Request("POST", "http://localhost:1"))
    )

    with pytest.raises(EmbeddingTimeoutError) as info:
        await engine.embed_text(["hello"])

    assert info.value.status_code == 504


@pytest.mark.asyncio
async def test_openai_compatible_timeout_is_reported_as_504(monkeypatch):
    monkeypatch.setenv("MOCK_EMBEDDING", "false")
    engine = _without_retries(
        OpenAICompatibleEmbeddingEngine(
            model="test-model",
            dimensions=4,
            endpoint="http://localhost:1",
            api_key="test-key",
        )
    )
    engine._client = MagicMock()
    engine._client.embeddings.create = AsyncMock(side_effect=asyncio.TimeoutError())

    with pytest.raises(EmbeddingTimeoutError) as info:
        await engine.embed_text(["hello"])

    assert info.value.status_code == 504


@pytest.mark.asyncio
async def test_ollama_timeout_is_reported_as_504():
    with patch.object(OllamaEmbeddingEngine, "get_tokenizer", return_value=MagicMock()):
        engine = OllamaEmbeddingEngine(model="test-model", dimensions=4, max_completion_tokens=1024)
    engine._get_embeddings = AsyncMock(side_effect=asyncio.TimeoutError())

    with pytest.raises(EmbeddingTimeoutError) as info:
        await engine.embed_text(["hello"])

    assert info.value.status_code == 504


def test_timeout_is_504_while_other_embedding_errors_stay_422():
    assert EmbeddingTimeoutError().status_code == 504
    assert EmbeddingException().status_code == 422
