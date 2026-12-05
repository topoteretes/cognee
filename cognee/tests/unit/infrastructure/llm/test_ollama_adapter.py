"""OllamaAPIAdapter uses a native async client — it must not block the event loop.

The adapter wraps an async ``AsyncOpenAI`` client (``instructor.from_openai``), so its
``async def`` methods ``await`` the client directly. (The previous implementation wrapped a
*synchronous* client and offloaded the blocking call via ``asyncio.to_thread``; with the
async client that offload is gone and the call must be awaited natively.)
"""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pydantic import BaseModel

from cognee.infrastructure.llm.structured_output_framework.litellm_instructor.llm.ollama.adapter import (
    OllamaAPIAdapter,
)

_MODULE = (
    "cognee.infrastructure.llm.structured_output_framework.litellm_instructor.llm.ollama.adapter"
)


class _Resp(BaseModel):
    value: str


@asynccontextmanager
async def _null_rate_limiter():
    yield


def _native_client(content: str):
    response = Mock()
    response.raise_for_status = Mock()
    response.json = Mock(return_value={"message": {"content": content}})
    client = Mock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    client.post = AsyncMock(return_value=response)
    return client


@pytest.mark.parametrize(
    ("configured_model", "expected_model"),
    [
        ("llama3.1:8b", "llama3.1:8b"),
        ("ollama/llama3.1:8b", "llama3.1:8b"),
    ],
)
def test_adapter_uses_bare_ollama_model_name(configured_model, expected_model):
    adapter = OllamaAPIAdapter(
        endpoint="http://localhost:11434/v1",
        api_key="ollama",
        model=configured_model,
        name="ollama",
        max_completion_tokens=128,
    )

    assert adapter.model == expected_model


@pytest.mark.asyncio
async def test_acreate_structured_output_awaits_async_client():
    adapter = OllamaAPIAdapter(
        endpoint="http://localhost:11434/v1",
        api_key="ollama",
        model="llama3",
        name="ollama",
        max_completion_tokens=128,
    )

    sentinel = _Resp(value="ok")
    # Structured output goes through the instructor-wrapped async ``aclient`` and
    # is awaited natively, so the mock must be awaitable.
    adapter.aclient = Mock()
    adapter.aclient.chat.completions.create = AsyncMock(return_value=sentinel)

    with (
        patch(f"{_MODULE}.llm_rate_limiter_context_manager", _null_rate_limiter),
        patch(f"{_MODULE}.asyncio.to_thread", wraps=asyncio.to_thread) as to_thread_spy,
    ):
        result = await adapter.acreate_structured_output("hello", "system prompt", _Resp)

    # The async client is awaited directly...
    adapter.aclient.chat.completions.create.assert_awaited_once()
    # ...not offloaded to a worker thread, and its result is returned unchanged.
    assert not to_thread_spy.called, "structured call must be awaited natively, not offloaded"
    assert result is sentinel
    _, kwargs = adapter.aclient.chat.completions.create.call_args
    assert "extra_body" not in kwargs


@pytest.mark.asyncio
async def test_acreate_structured_output_uses_native_ollama_num_ctx():
    adapter = OllamaAPIAdapter(
        endpoint="http://localhost:11434/v1",
        api_key="ollama",
        model="llama3",
        name="ollama",
        max_completion_tokens=128,
        ollama_num_ctx=4096,
        llm_args={"temperature": 0.2, "max_tokens": 128},
    )
    native_client = _native_client('{"value": "ok"}')

    with (
        patch(f"{_MODULE}.llm_rate_limiter_context_manager", _null_rate_limiter),
        patch(f"{_MODULE}.AsyncClient", return_value=native_client) as async_client_cls,
    ):
        result = await adapter.acreate_structured_output("hello", "system prompt", _Resp)

    async_client_cls.assert_called_once_with(timeout=adapter.client.timeout)
    native_client.post.assert_awaited_once()
    args, kwargs = native_client.post.call_args
    assert args[0] == "http://localhost:11434/api/chat"
    assert kwargs["json"]["options"] == {
        "num_ctx": 4096,
        "temperature": 0.2,
        "num_predict": 128,
    }
    assert kwargs["json"]["format"] == _Resp.model_json_schema()
    assert kwargs["json"]["stream"] is False
    assert result == _Resp(value="ok")


@pytest.mark.asyncio
async def test_acreate_structured_output_native_forwards_extra_llm_args_and_timeout():
    adapter = OllamaAPIAdapter(
        endpoint="http://localhost:11434/v1",
        api_key="ollama",
        model="llama3",
        name="ollama",
        max_completion_tokens=128,
        ollama_num_ctx=4096,
        llm_args={
            "frequency_penalty": 0.5,
            "presence_penalty": 0.25,
            "timeout": 30.0,
            "keep_alive": "5m",
        },
    )
    native_client = _native_client('{"value": "ok"}')

    with (
        patch(f"{_MODULE}.llm_rate_limiter_context_manager", _null_rate_limiter),
        patch(f"{_MODULE}.AsyncClient", return_value=native_client) as async_client_cls,
    ):
        result = await adapter.acreate_structured_output("hello", "system prompt", _Resp)

    async_client_cls.assert_called_once_with(timeout=30.0)
    native_client.post.assert_awaited_once()
    _, kwargs = native_client.post.call_args
    assert kwargs["json"]["keep_alive"] == "5m"
    assert kwargs["json"]["options"] == {
        "num_ctx": 4096,
        "frequency_penalty": 0.5,
        "presence_penalty": 0.25,
    }
    assert result == _Resp(value="ok")


@pytest.mark.asyncio
async def test_acreate_structured_output_str_response_uses_native_ollama_num_ctx():
    adapter = OllamaAPIAdapter(
        endpoint="http://localhost:11434/v1",
        api_key="ollama",
        model="llama3",
        name="ollama",
        max_completion_tokens=128,
        ollama_num_ctx=4096,
    )
    native_client = _native_client("plain string response")

    with (
        patch(f"{_MODULE}.llm_rate_limiter_context_manager", _null_rate_limiter),
        patch(f"{_MODULE}.AsyncClient", return_value=native_client),
    ):
        result = await adapter.acreate_structured_output("hello", "system prompt", str)

    native_client.post.assert_awaited_once()
    _, kwargs = native_client.post.call_args
    assert kwargs["json"]["options"] == {"num_ctx": 4096}
    assert "format" not in kwargs["json"]
    assert result == "plain string response"
