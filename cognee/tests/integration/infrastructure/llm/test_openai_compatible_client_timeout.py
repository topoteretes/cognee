"""Check Cognee's timeout configuration against the installed OpenAI SDK."""

import openai
import pytest

from cognee.infrastructure.databases.vector.embeddings.OpenAICompatibleEmbeddingEngine import (
    OpenAICompatibleEmbeddingEngine,
)
from cognee.infrastructure.databases.vector.embeddings.retry_config import (
    EMBEDDING_POOL_TIMEOUT_SECONDS,
)


@pytest.mark.asyncio
async def test_openai_compatible_client_uses_sdk_timeout(monkeypatch):
    """Client construction must accept the I/O timeout and preserve the separate pool wait."""
    monkeypatch.setenv("EMBEDDING_ATTEMPT_TIMEOUT", "12.5")
    monkeypatch.setattr(OpenAICompatibleEmbeddingEngine, "get_tokenizer", lambda self: None)
    engine = OpenAICompatibleEmbeddingEngine(
        model="test-model",
        endpoint="http://localhost:8099",
        api_key="test-key",
        max_completion_tokens=1024,
    )
    async with engine._client as client:
        assert isinstance(client.timeout, openai.Timeout)
        assert client.timeout.connect == client.timeout.read == client.timeout.write == 12.5
        assert client.timeout.pool == EMBEDDING_POOL_TIMEOUT_SECONDS
