"""The LLM connection test against a local server: a longer limit and one attempt.

A local server (Ollama, llama.cpp, LM Studio) may load the model before it answers
its first request, and Ollama cancels a load whose client gave up, so the test
waits longer there. Under the shared retry policy that longer wait would hold
every failure back for the retry floor, so the test also makes a single attempt.
Hosted providers keep the short limit and the retries.
"""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from tenacity import retry, wait_fixed

import cognee.infrastructure.llm.config
import cognee.infrastructure.llm.utils
from cognee.infrastructure.llm.LLMGateway import LLMGateway
from cognee.infrastructure.llm.retry_config import (
    llm_retry_condition,
    llm_retry_stop_condition,
    should_retry_llm_exception,
    single_attempt,
)

# By name: the llm package re-exports functions of both modules.
llm_config_module = sys.modules["cognee.infrastructure.llm.config"]
llm_utils = sys.modules["cognee.infrastructure.llm.utils"]

LOCAL_PROVIDERS = [
    ("ollama", "llama3.1:8b"),
    ("llama_cpp", "some-model"),
    ("custom", "lm_studio/qwen2.5-7b-instruct"),
]
HOSTED_PROVIDER = ("openai", "openai/gpt-5-mini")


@pytest.fixture
def provider(monkeypatch):
    """Point the connection test at a provider without building a real config."""

    def configure(llm_provider, llm_model):
        monkeypatch.setattr(
            llm_config_module,
            "get_llm_context_config",
            lambda: SimpleNamespace(llm_provider=llm_provider, llm_model=llm_model),
        )

    return configure


@pytest.fixture
def gateway(monkeypatch):
    """Replace the gateway call with ``answer`` under the shared retry policy."""

    def install(answer):
        attempts = []

        @retry(
            stop=llm_retry_stop_condition,
            wait=wait_fixed(0.01),
            retry=llm_retry_condition,
            reraise=True,
        )
        async def call(text_input, system_prompt, response_model, **kwargs):
            attempts.append(text_input)
            return await answer()

        monkeypatch.setattr(LLMGateway, "acreate_structured_output", staticmethod(call))
        return attempts

    return install


async def refused():
    raise ConnectionRefusedError("Connect call failed ('127.0.0.1', 11434)")


def after(seconds):
    async def answer():
        await asyncio.sleep(seconds)
        return "test"

    return answer


@pytest.mark.asyncio
@pytest.mark.parametrize(("llm_provider", "llm_model"), LOCAL_PROVIDERS)
async def test_a_local_server_failure_is_raised_at_once(provider, gateway, llm_provider, llm_model):
    provider(llm_provider, llm_model)
    attempts = gateway(refused)

    with pytest.raises(ConnectionRefusedError):
        await llm_utils.test_llm_connection()

    assert len(attempts) == 1


@pytest.mark.asyncio
async def test_a_hosted_provider_failure_is_still_retried(provider, gateway, monkeypatch):
    provider(*HOSTED_PROVIDER)
    monkeypatch.setattr(llm_utils, "CONNECTION_TEST_TIMEOUT_SECONDS", 0.2)
    attempts = gateway(refused)

    with pytest.raises(TimeoutError, match="timed out after 0.2s"):
        await llm_utils.test_llm_connection()

    assert len(attempts) > 1


@pytest.mark.asyncio
async def test_a_local_server_may_answer_after_the_hosted_limit(provider, gateway, monkeypatch):
    provider("ollama", "llama3.1:8b")
    monkeypatch.setattr(llm_utils, "CONNECTION_TEST_TIMEOUT_SECONDS", 0.05)
    attempts = gateway(after(0.3))

    await llm_utils.test_llm_connection()

    assert len(attempts) == 1


@pytest.mark.asyncio
async def test_a_hosted_provider_keeps_the_short_limit(provider, gateway, monkeypatch):
    provider(*HOSTED_PROVIDER)
    monkeypatch.setattr(llm_utils, "CONNECTION_TEST_TIMEOUT_SECONDS", 0.05)
    gateway(after(0.3))

    with pytest.raises(TimeoutError, match="timed out after 0.05s"):
        await llm_utils.test_llm_connection()


@pytest.mark.asyncio
async def test_a_local_server_that_never_answers_times_out_at_the_local_limit(
    provider, gateway, monkeypatch
):
    provider("ollama", "llama3.1:8b")
    monkeypatch.setattr(llm_utils, "LOCAL_CONNECTION_TEST_TIMEOUT_SECONDS", 0.05)
    gateway(after(5))

    with pytest.raises(TimeoutError, match="timed out after 0.05s"):
        await llm_utils.test_llm_connection()


def test_single_attempt_ends_with_its_block():
    error = ConnectionRefusedError("refused")

    assert should_retry_llm_exception(error) is True
    with single_attempt():
        assert should_retry_llm_exception(error) is False
    assert should_retry_llm_exception(error) is True


@pytest.mark.asyncio
async def test_single_attempt_does_not_reach_other_tasks():
    """A pipeline call that runs next to a connection test keeps its retries."""
    inside, leave = asyncio.Event(), asyncio.Event()

    async def connection_test():
        with single_attempt():
            inside.set()
            await leave.wait()

    task = asyncio.create_task(connection_test())
    await inside.wait()

    assert should_retry_llm_exception(ConnectionRefusedError("refused")) is True

    leave.set()
    await task


@pytest.mark.asyncio
async def test_single_attempt_reaches_the_retry_of_the_default_adapter():
    from cognee.infrastructure.llm.structured_output_framework.litellm_native.native_adapter import (
        NativeLiteLLMAdapter,
    )

    adapter = NativeLiteLLMAdapter(
        api_key="test-key", model="ollama/llama3.1:8b", max_completion_tokens=4096
    )
    provider_call = AsyncMock(side_effect=ConnectionRefusedError("refused"))

    with (
        patch("litellm.acompletion", provider_call),
        single_attempt(),
        pytest.raises(ConnectionRefusedError),
    ):
        await adapter.acreate_structured_output("test", "Answer with test", str)

    assert provider_call.call_count == 1
