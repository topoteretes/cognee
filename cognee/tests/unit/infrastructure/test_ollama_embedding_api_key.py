"""Tests for API key forwarding in OllamaEmbeddingEngine."""

from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import httpx
import pytest
from typing_extensions import Self

from cognee.context_global_variables import embedding_config as embedding_config_ctx
from cognee.context_global_variables import llm_config as llm_config_ctx
from cognee.infrastructure.databases.vector.embeddings.config import EmbeddingConfig
from cognee.infrastructure.databases.vector.embeddings.get_embedding_engine import (
    create_embedding_engine,
    get_embedding_engine,
)
from cognee.infrastructure.databases.vector.embeddings.OllamaEmbeddingEngine import (
    OllamaEmbeddingEngine,
)
from cognee.infrastructure.llm.config import LLMConfig


class _FakeAiohttpResponse:
    def __init__(self, payload: dict):
        self._payload = payload

    async def json(self) -> dict:
        return self._payload

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info) -> bool:
        return False


def _build_ollama_engine(
    monkeypatch,
    *,
    embedding_api_key: str | None,
    llm_api_key: str | None,
    llm_provider: str = "openai",
) -> OllamaEmbeddingEngine:
    monkeypatch.setenv("MOCK_EMBEDDING", "false")
    create_embedding_engine.cache_clear()

    emb_cfg = EmbeddingConfig(
        _env_file=None,
        embedding_provider="ollama",
        embedding_model="nomic-embed-text",
        embedding_dimensions=2,
        embedding_endpoint="http://localhost:11434/api/embed",
        embedding_api_key=embedding_api_key,
    )
    llm_cfg = LLMConfig(
        _env_file=None,
        llm_provider=llm_provider,
        llm_model="gpt-4o-mini",
        llm_api_key=llm_api_key,
        llm_endpoint="",
    )

    emb_token = embedding_config_ctx.set(emb_cfg)
    llm_token = llm_config_ctx.set(llm_cfg)
    try:
        with patch.object(OllamaEmbeddingEngine, "get_tokenizer", return_value=MagicMock()):
            engine = get_embedding_engine()
    finally:
        embedding_config_ctx.reset(emb_token)
        llm_config_ctx.reset(llm_token)
        create_embedding_engine.cache_clear()

    assert isinstance(engine, OllamaEmbeddingEngine)
    return engine


async def _capture_headers(engine: OllamaEmbeddingEngine) -> tuple[dict, dict]:
    embed_headers: dict = {}

    def _fake_aiohttp_post(self, url, *, headers=None, **kwargs):
        embed_headers.update(headers or {})
        return _FakeAiohttpResponse({"embeddings": [[0.1, 0.2]], "prompt_eval_count": 2})

    show_response = MagicMock()
    show_response.json.return_value = {"model_info": {"nomic.context_length": 8192}}
    fake_httpx_post = AsyncMock(return_value=show_response)

    with (
        patch.object(aiohttp.ClientSession, "post", _fake_aiohttp_post),
        patch.object(httpx.AsyncClient, "post", fake_httpx_post),
    ):
        await engine.embed_text(["hello"])
        limit = await engine.input_limit()

    assert limit == 8192
    show_headers = fake_httpx_post.call_args.kwargs["headers"]
    return embed_headers, show_headers


@pytest.mark.asyncio
async def test_embedding_api_key_overrides_llm_api_key_for_ollama(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "env-llm-key")
    engine = _build_ollama_engine(
        monkeypatch,
        embedding_api_key="ollama-embed-key",
        llm_api_key="openai-llm-key",
    )

    embed_headers, show_headers = await _capture_headers(engine)

    assert engine.api_key == "ollama-embed-key"
    assert embed_headers == {"Authorization": "Bearer ollama-embed-key"}
    assert show_headers == {"Authorization": "Bearer ollama-embed-key"}


@pytest.mark.asyncio
async def test_llm_api_key_is_reused_when_embedding_api_key_is_unset(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    engine = _build_ollama_engine(
        monkeypatch,
        embedding_api_key=None,
        llm_api_key="shared-llm-key",
    )

    embed_headers, show_headers = await _capture_headers(engine)

    assert engine.api_key == "shared-llm-key"
    assert embed_headers == {"Authorization": "Bearer shared-llm-key"}
    assert show_headers == {"Authorization": "Bearer shared-llm-key"}


@pytest.mark.asyncio
async def test_blank_api_keys_omit_authorization_header(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "stale-env-key")
    engine = _build_ollama_engine(
        monkeypatch,
        embedding_api_key="",
        llm_api_key="",
    )

    embed_headers, show_headers = await _capture_headers(engine)

    assert engine.api_key is None
    assert embed_headers == {}
    assert show_headers == {}
