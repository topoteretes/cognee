"""The LiteLLM and OpenAI-compatible engines give one embedding attempt the same total deadline."""

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from cognee.infrastructure.databases.vector.embeddings.LiteLLMEmbeddingEngine import (
    LiteLLMEmbeddingEngine,
)
from cognee.infrastructure.databases.vector.embeddings.OpenAICompatibleEmbeddingEngine import (
    OpenAICompatibleEmbeddingEngine,
)

# The deadline covers the time a request waits client-side for a free connection.
ATTEMPT_DEADLINE_SECONDS = 600.0


class _WordTokenizer:
    model_input_limit = None
    special_tokens = 0

    def count_tokens(self, text):
        return len(text.split())


@pytest.fixture
def deadlines(monkeypatch):
    """The timeouts handed to ``asyncio.wait_for`` during the test."""
    seen = []
    real_wait_for = asyncio.wait_for

    async def recording_wait_for(awaitable, timeout):
        seen.append(timeout)
        return await real_wait_for(awaitable, timeout)

    monkeypatch.setattr(asyncio, "wait_for", recording_wait_for)
    return seen


@pytest.mark.asyncio
async def test_litellm_attempt_deadline(deadlines):
    async def fake_aembedding(*, input, **kwargs):
        return SimpleNamespace(
            data=[{"embedding": [1.0, 0.0]} for _ in input],
            usage=SimpleNamespace(prompt_tokens=1),
        )

    with patch.object(LiteLLMEmbeddingEngine, "get_tokenizer", return_value=_WordTokenizer()):
        engine = LiteLLMEmbeddingEngine(model="test-model", dimensions=2)
    with patch("litellm.aembedding", side_effect=fake_aembedding):
        await engine.embed_text(["a"])

    assert deadlines == [ATTEMPT_DEADLINE_SECONDS]


@pytest.mark.asyncio
async def test_openai_compatible_attempt_deadline(deadlines):
    async def fake_create(*, input, **kwargs):
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[1.0, 0.0]) for _ in input],
            usage=SimpleNamespace(prompt_tokens=1),
        )

    with patch.object(
        OpenAICompatibleEmbeddingEngine, "get_tokenizer", return_value=_WordTokenizer()
    ):
        engine = OpenAICompatibleEmbeddingEngine(
            model="test-model", dimensions=2, endpoint="http://localhost:1/v1", api_key="x"
        )
    engine._client.embeddings.create = fake_create
    await engine.embed_text(["a"])

    assert deadlines == [ATTEMPT_DEADLINE_SECONDS]
