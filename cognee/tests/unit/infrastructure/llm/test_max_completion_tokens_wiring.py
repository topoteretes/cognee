"""The configured LLM_MAX_COMPLETION_TOKENS must reach the request.

BedrockAdapter, OllamaAPIAdapter and LlamaCppAPIAdapter stored ``max_completion_tokens``
in ``__init__`` but never put it on the outgoing request, so the provider default
applied instead of the configured cap.
"""

import json
import sys
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from instructor import Mode
from openai.types.chat import ChatCompletion
from pydantic import BaseModel
from tenacity import stop_after_attempt

from cognee.infrastructure.llm.structured_output_framework.litellm_instructor.llm.bedrock.adapter import (
    BedrockAdapter,
)
from cognee.infrastructure.llm.structured_output_framework.litellm_instructor.llm.llama_cpp.adapter import (
    LlamaCppAPIAdapter,
)
from cognee.infrastructure.llm.structured_output_framework.litellm_instructor.llm.ollama.adapter import (
    OllamaAPIAdapter,
)

_LLM = "cognee.infrastructure.llm.structured_output_framework.litellm_instructor.llm"


class _Resp(BaseModel):
    value: str


@asynccontextmanager
async def _null_rate_limiter():
    yield


def test_bedrock_request_includes_max_completion_tokens():
    adapter = BedrockAdapter(
        model="bedrock/anthropic.claude-3-sonnet",
        api_key="key",
        max_completion_tokens=777,
    )

    params = adapter._create_bedrock_request("hello", "system prompt", _Resp)

    assert params["max_completion_tokens"] == 777


def test_bedrock_llm_args_override_max_completion_tokens():
    adapter = BedrockAdapter(
        model="bedrock/anthropic.claude-3-sonnet",
        api_key="key",
        max_completion_tokens=777,
        llm_args={"max_completion_tokens": 55},
    )

    params = adapter._create_bedrock_request("hello", "system prompt", _Resp)

    assert params["max_completion_tokens"] == 55


@pytest.mark.asyncio
@pytest.mark.parametrize("response_model", [_Resp, str])
async def test_ollama_request_includes_max_tokens(response_model):
    adapter = OllamaAPIAdapter(
        endpoint="http://localhost:11434/v1",
        api_key="ollama",
        model="llama3",
        name="ollama",
        max_completion_tokens=321,
    )
    create = AsyncMock(return_value=Mock(choices=[Mock(message=Mock(content="ok"))]))
    adapter.aclient = Mock()
    adapter.aclient.chat.completions.create = create
    adapter.client = Mock()
    adapter.client.chat.completions.create = create

    with patch(f"{_LLM}.ollama.adapter.llm_rate_limiter_context_manager", _null_rate_limiter):
        await adapter.acreate_structured_output("hello", "system prompt", response_model)

    assert create.await_args.kwargs["max_tokens"] == 321


@pytest.mark.asyncio
async def test_llama_cpp_server_request_includes_max_tokens():
    adapter = LlamaCppAPIAdapter(
        name="llama_cpp",
        max_completion_tokens=654,
        endpoint="http://localhost:8080/v1",
        api_key="key",
        model="local",
    )
    create = AsyncMock(return_value=_Resp(value="ok"))
    adapter.aclient = Mock()
    adapter.aclient.chat.completions.create = create

    with patch(f"{_LLM}.llama_cpp.adapter.llm_rate_limiter_context_manager", _null_rate_limiter):
        await adapter.acreate_structured_output("hello", "system prompt", _Resp)

    assert create.await_args.kwargs["max_tokens"] == 654


@pytest.mark.asyncio
async def test_llama_cpp_llm_args_override_max_tokens():
    adapter = LlamaCppAPIAdapter(
        name="llama_cpp",
        max_completion_tokens=654,
        endpoint="http://localhost:8080/v1",
        api_key="key",
        model="local",
        llm_args={"max_tokens": 9},
    )
    create = AsyncMock(return_value=_Resp(value="ok"))
    adapter.aclient = Mock()
    adapter.aclient.chat.completions.create = create

    with patch(f"{_LLM}.llama_cpp.adapter.llm_rate_limiter_context_manager", _null_rate_limiter):
        await adapter.acreate_structured_output("hello", "system prompt", _Resp)

    assert create.await_args.kwargs["max_tokens"] == 9


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("llm_args", "call_kwargs", "expected"),
    [
        ({}, {}, 128),
        ({"max_completion_tokens": 32}, {}, 32),
        ({"max_tokens": 32}, {}, 32),
        ({"max_completion_tokens": 64}, {"max_tokens": 32}, 32),
    ],
)
async def test_bedrock_converse_sends_effective_token_limit(llm_args, call_kwargs, expected):
    adapter = BedrockAdapter(
        model="bedrock/converse/anthropic.claude-3-sonnet-20240229-v1:0",
        instructor_mode=Mode.JSON.value,
        max_completion_tokens=128,
        llm_args={
            "aws_access_key_id": "test-key",
            "aws_secret_access_key": "test-secret",
            "aws_region_name": "us-east-1",
            **llm_args,
        },
    )

    requests = []

    async def send(_, request, **kwargs):
        requests.append(request)
        return httpx.Response(
            200,
            request=request,
            json={
                "output": {
                    "message": {"role": "assistant", "content": [{"text": '{"value":"ok"}'}]}
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        )

    with (
        patch.object(httpx.AsyncClient, "send", send),
        patch(f"{_LLM}.bedrock.adapter.llm_rate_limiter_context_manager", _null_rate_limiter),
    ):
        create = adapter.acreate_structured_output.retry_with(stop=stop_after_attempt(1))
        result = await create(adapter, "hello", "system prompt", _Resp, **call_kwargs)

    assert result.value == "ok"
    (request,) = requests
    assert request.method == "POST"
    assert request.url.path.endswith("/converse")
    assert json.loads(request.content)["inferenceConfig"]["maxTokens"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("overrides", "expected"), [({}, 654), ({"max_tokens": 9}, 9)])
async def test_llama_cpp_local_request_sends_effective_token_limit(
    monkeypatch, overrides, expected
):
    completion = ChatCompletion(
        id="local",
        model="local",
        created=0,
        object="chat.completion",
        choices=[
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": '{"value":"ok"}'},
            }
        ],
    )
    create = Mock(return_value=completion)
    llama = Mock(create_chat_completion_openai_v1=create)
    monkeypatch.setitem(sys.modules, "llama_cpp", Mock(Llama=Mock(return_value=llama)))
    adapter = LlamaCppAPIAdapter(
        model_path="test.gguf", instructor_mode=Mode.JSON.value, max_completion_tokens=654
    )

    with patch(f"{_LLM}.llama_cpp.adapter.llm_rate_limiter_context_manager", _null_rate_limiter):
        generate = adapter.acreate_structured_output.retry_with(stop=stop_after_attempt(1))
        result = await generate(adapter, "hello", "system prompt", _Resp, **overrides)

    assert result.value == "ok"
    create.assert_called_once()
    assert create.call_args.kwargs["max_tokens"] == expected
