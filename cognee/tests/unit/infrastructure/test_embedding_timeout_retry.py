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
from litellm.llms.custom_httpx import http_handler as litellm_http_handler
from openai import _base_client as openai_base_client
from tenacity import stop_after_attempt, wait_none

from cognee.exceptions.remediation import find_remediation
from cognee.infrastructure.databases.exceptions import EmbeddingException
from cognee.infrastructure.databases.vector.embeddings import retry_config
from cognee.infrastructure.databases.vector.embeddings.config import get_embedding_config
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


@asynccontextmanager
async def _silent_server():
    """Accept connections and never read from them."""
    writers = []

    async def accept(_reader, writer):
        writers.append(writer)

    server = await asyncio.start_server(accept, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        for writer in writers:
            writer.close()
        server.close()
        await server.wait_closed()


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


@pytest.mark.asyncio
async def test_a_stalled_upload_ends_at_the_attempt_deadline(monkeypatch):
    # aiohttp has no write timeout and starts its read timer after the body is sent.
    monkeypatch.setattr(retry_config, "EMBEDDING_POOL_TIMEOUT_SECONDS", 1.0)
    async with _silent_server() as endpoint:
        tokenizer = SimpleNamespace(count_tokens=lambda text: 1)
        with patch.object(LiteLLMEmbeddingEngine, "get_tokenizer", return_value=tokenizer):
            engine = LiteLLMEmbeddingEngine(
                model="openai/text-embedding-3-small",
                dimensions=2,
                endpoint=endpoint,
                api_key="local-test",
                provider="openai",
            )
        engine._embed_request = engine._embed_request.retry_with(
            stop=stop_after_attempt(1)
        ).__get__(engine)
        # Larger than the socket buffers, so the upload blocks.
        with pytest.raises(EmbeddingException, match="timed out"):
            await asyncio.wait_for(engine.embed_text(["x" * 32_000_000]), timeout=10)


@pytest.mark.asyncio
@pytest.mark.parametrize("engine_type", [LiteLLMEmbeddingEngine, OpenAICompatibleEmbeddingEngine])
async def test_more_requests_than_the_client_pool_all_succeed(engine_type, monkeypatch):
    # The engines' own clients (LiteLLM's aiohttp transport, AsyncOpenAI's httpx pool), uncapped,
    # so requests past the connection limit queue in the pool. The limit is lowered from
    # 500 and 1000 to stay under a local accept backlog (128 on macOS).
    pool_size = 20
    service_time = 1.0
    monkeypatch.setenv("EMBEDDING_ATTEMPT_TIMEOUT", str(service_time * 1.5))
    monkeypatch.setenv("EMBEDDING_MAX_CONCURRENT_REQUESTS", "0")
    monkeypatch.setattr(retry_config, "EMBEDDING_POOL_TIMEOUT_SECONDS", service_time * 1.6)
    monkeypatch.setattr(litellm_http_handler, "AIOHTTP_CONNECTOR_LIMIT_PER_HOST", pool_size)
    monkeypatch.setattr(
        openai_base_client,
        "DEFAULT_CONNECTION_LIMITS",
        httpx.Limits(max_connections=pool_size, max_keepalive_connections=pool_size),
    )
    get_embedding_config.cache_clear()
    litellm.in_memory_llm_clients_cache.flush_cache()
    in_flight = peak = 0

    async def embed(request):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(service_time)
        in_flight -= 1
        return _vectors()

    try:
        async with _engine(engine_type, embed) as engine:
            engine._embed_request = engine._embed_request.retry_with(
                stop=stop_after_attempt(1)
            ).__get__(engine)
            results = await asyncio.gather(
                *(engine.embed_text([f"text {i}"]) for i in range(pool_size + 5)),
                return_exceptions=True,
            )
    finally:
        get_embedding_config.cache_clear()
        litellm.in_memory_llm_clients_cache.flush_cache()
    failures = [result for result in results if isinstance(result, BaseException)]
    assert failures == []
    assert peak == pool_size
