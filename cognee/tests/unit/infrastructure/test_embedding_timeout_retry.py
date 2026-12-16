"""An embedding can wait for a connection longer than it can wait for a response."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import litellm
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer as LocalServer
from tenacity import stop_after_attempt, wait_none

from cognee.exceptions.remediation import find_remediation
from cognee.infrastructure.databases.exceptions import EmbeddingException
from cognee.infrastructure.databases.vector.embeddings import retry_config
from cognee.infrastructure.databases.vector.embeddings.LiteLLMEmbeddingEngine import (
    LiteLLMEmbeddingEngine,
)
from cognee.infrastructure.databases.vector.embeddings.OpenAICompatibleEmbeddingEngine import (
    OpenAICompatibleEmbeddingEngine,
)
from cognee.infrastructure.databases.vector.embeddings.retry_config import (
    get_embedding_http_timeout,
)

READ_TIMEOUT = 0.4


@pytest.fixture(autouse=True)
def local_endpoint(monkeypatch):
    monkeypatch.setenv("MOCK_EMBEDDING", "false")
    monkeypatch.setenv("EMBEDDING_ATTEMPT_TIMEOUT", str(READ_TIMEOUT))
    monkeypatch.setenv("AUTO_RATE_LIMIT", "false")


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "invalid", ""])
def test_invalid_attempt_timeout_is_rejected(value, monkeypatch):
    monkeypatch.setenv("EMBEDDING_ATTEMPT_TIMEOUT", value)
    with pytest.raises(ValueError, match="EMBEDDING_ATTEMPT_TIMEOUT"):
        get_embedding_http_timeout()


def test_a_slow_endpoint_can_extend_its_read_timeout_without_changing_the_pool(monkeypatch):
    monkeypatch.setenv("EMBEDDING_ATTEMPT_TIMEOUT", "180")
    timeout = get_embedding_http_timeout()
    assert timeout.read == 180
    assert timeout.pool == 600


def test_the_timeout_error_names_the_setting_and_its_value(monkeypatch):
    monkeypatch.setenv("EMBEDDING_ATTEMPT_TIMEOUT", "45")
    message = retry_config.embedding_timeout_message(get_embedding_http_timeout())
    assert "EMBEDDING_ATTEMPT_TIMEOUT=45s" in message
    assert "600s" in message
    assert find_remediation(message) is not None


def _vectors():
    return web.json_response(
        {
            "object": "list",
            "model": "text-embedding-3-small",
            "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 0.0]}],
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        }
    )


@asynccontextmanager
async def _engine(engine_type, handler, provider="openai"):
    app = web.Application()
    app.router.add_post("/{path:.*}", handler)
    async with LocalServer(app) as server:
        options = {}
        if engine_type is LiteLLMEmbeddingEngine:
            options = {
                "provider": provider,
                "api_version": "2024-02-01" if provider == "azure" else None,
            }
        tokenizer = SimpleNamespace(count_tokens=lambda text: 1)
        with patch.object(engine_type, "get_tokenizer", return_value=tokenizer):
            engine = engine_type(
                model=f"{provider}/text-embedding-3-small",
                dimensions=2,
                endpoint=str(server.make_url("/v1")),
                api_key="local-test",
                **options,
            )
        try:
            yield engine
        finally:
            if engine_type is OpenAICompatibleEmbeddingEngine:
                await engine._client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine_type", [LiteLLMEmbeddingEngine, OpenAICompatibleEmbeddingEngine])
async def test_hung_response_retries_on_a_new_connection(engine_type):
    peers = []
    disconnected = asyncio.Event()
    retries = []

    async def embed(request):
        await request.read()
        peers.append(request.transport.get_extra_info("peername"))
        if len(peers) == 1:
            try:
                await asyncio.Event().wait()
            finally:
                disconnected.set()
        return _vectors()

    async with _engine(engine_type, embed) as engine:
        engine._embed_request = engine._embed_request.retry_with(
            wait=wait_none(), before_sleep=retries.append
        ).__get__(engine)
        result = await asyncio.wait_for(engine.embed_text(["hello"]), timeout=5)
        await asyncio.wait_for(disconnected.wait(), timeout=1)
        assert result == [[1.0, 0.0]]
        assert len(retries) == 1
        assert len(peers) == 2
        assert peers[0] != peers[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("engine_type", [LiteLLMEmbeddingEngine, OpenAICompatibleEmbeddingEngine])
async def test_waiting_for_a_free_connection_does_not_consume_the_read_timeout(
    engine_type, monkeypatch
):
    received = []

    async def embed(request):
        received.append((await request.json())["input"])
        return _vectors()

    async with _engine(engine_type, embed) as engine:
        started = asyncio.Event()

        async def sending(request):
            started.set()

        async with httpx.AsyncClient(limits=httpx.Limits(max_connections=1)) as client:
            # Keep the first response open so the second request has to wait in the pool.
            if engine_type is LiteLLMEmbeddingEngine:
                monkeypatch.setattr(litellm, "aclient_session", client)
            else:
                original = engine._client
                engine._client = original.with_options(http_client=client)
                await original.close()
            engine._embed_request = engine._embed_request.retry_with(
                stop=stop_after_attempt(1)
            ).__get__(engine)
            async with client.stream(
                "POST", f"{engine.endpoint}/embeddings", json={"input": ["first"]}
            ) as first:
                first.raise_for_status()
                client.event_hooks["request"].append(sending)
                pending = asyncio.create_task(engine.embed_text(["second"]))
                try:
                    await asyncio.wait_for(started.wait(), timeout=2)
                    done, _ = await asyncio.wait({pending}, timeout=2 * READ_TIMEOUT)
                    assert not done
                    assert received == [["first"]]
                finally:
                    await first.aclose()
                    result = await asyncio.wait_for(pending, timeout=5)
            assert result == [[1.0, 0.0]]
            assert received == [["first"], ["second"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "azure"])
async def test_one_litellm_attempt_makes_one_http_request_on_500(provider):
    requests = []

    async def fail(request):
        requests.append(request.path)
        return web.json_response(
            {"error": {"message": "temporary server failure", "type": "server_error"}}, status=500
        )

    async with _engine(LiteLLMEmbeddingEngine, fail, provider) as engine:
        engine._embed_request = engine._embed_request.retry_with(
            stop=stop_after_attempt(1)
        ).__get__(engine)
        with pytest.raises(EmbeddingException):
            await asyncio.wait_for(engine.embed_text(["hello"]), timeout=10)
        assert len(requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("engine_type", [LiteLLMEmbeddingEngine, OpenAICompatibleEmbeddingEngine])
async def test_a_request_sent_late_from_the_pool_keeps_its_read_timeout(engine_type, monkeypatch):
    # Pool wait plus response time exceed the pool timeout; nothing may cancel the sent request.
    pool_timeout = 1.0
    monkeypatch.setattr(retry_config, "EMBEDDING_POOL_TIMEOUT_SECONDS", pool_timeout)

    async def embed(request):
        if (await request.json())["input"] == ["second"]:
            await asyncio.sleep(READ_TIMEOUT * 0.9)
        return _vectors()

    async with (
        _engine(engine_type, embed) as engine,
        httpx.AsyncClient(limits=httpx.Limits(max_connections=1)) as client,
    ):
        if engine_type is LiteLLMEmbeddingEngine:
            monkeypatch.setattr(litellm, "aclient_session", client)
        else:
            original = engine._client
            engine._client = original.with_options(http_client=client)
            await original.close()
        engine._embed_request = engine._embed_request.retry_with(
            stop=stop_after_attempt(1)
        ).__get__(engine)
        async with client.stream(
            "POST", f"{engine.endpoint}/embeddings", json={"input": ["first"]}
        ) as first:
            first.raise_for_status()
            pending = asyncio.create_task(engine.embed_text(["second"]))
            await asyncio.sleep(pool_timeout * 0.9)
        result = await asyncio.wait_for(pending, timeout=5)
        assert result == [[1.0, 0.0]]
