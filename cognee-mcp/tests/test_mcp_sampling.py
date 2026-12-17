"""LLM_PROVIDER=mcp-sampling through a real FastMCP request (SDK-1802).

The MCP SDK 2.x removed the per-request context core read to find the host
session, so the pinned cognee cannot find it and every completion raises
MCPSamplingUnavailableError. Core now reads FastMCP's request context. CI
installs cognee from the checkout, so the expectation follows the installed core.

Sampling needs a connection on which the server can send requests to the
client, so the client here uses the older protocol revision ("legacy").
"""

import inspect
import os

import pytest
from fastmcp import Client, FastMCP
from pydantic import BaseModel


class _Person(BaseModel):
    name: str
    age: int


@pytest.fixture
def restored_environment():
    """Put the process environment back after the test.

    The adapter imports litellm, which loads a ``.env`` file it finds into the
    process environment; ``COGNEE_ALLOWED_LOCAL_FILE_ROOTS`` from a developer's
    ``.env`` would then change how later tests treat local paths.
    """
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def _installed_cognee_finds_the_session_through_fastmcp() -> bool:
    """Whether the installed cognee has the SDK-1802 session lookup.

    Read from the lookup's own source: the fixed version imports FastMCP's
    request context, the released 1.6.13 one the removed SDK ``request_ctx``.
    """
    from cognee.infrastructure.llm.structured_output_framework.litellm_instructor.llm.mcp_sampling import (
        session_context,
    )

    return "fastmcp" in inspect.getsource(session_context.get_sampling_session)


@pytest.mark.xfail(
    not _installed_cognee_finds_the_session_through_fastmcp(),
    strict=True,
    reason=(
        "The installed cognee lacks core's FastMCP session lookup (SDK-1802). "
        "Remove this marker when cognee-mcp pins a release with that lookup."
    ),
)
@pytest.mark.asyncio
async def test_a_tool_can_complete_through_the_hosts_model(restored_environment):
    from cognee.infrastructure.llm.structured_output_framework.litellm_instructor.llm.mcp_sampling.adapter import (
        MCPSamplingAdapter,
    )

    server = FastMCP("sampling-test")

    @server.tool
    async def extract(text: str) -> str:
        adapter = MCPSamplingAdapter(model="host-default", max_completion_tokens=64)
        person = await adapter.acreate_structured_output(
            text_input=text, system_prompt="Extract the person.", response_model=_Person
        )
        return f"{person.name}:{person.age}"

    async def host_model(messages, params, context):
        return '{"name": "Ada", "age": 36}'

    async with Client(server, sampling_handler=host_model, mode="legacy") as client:
        result = await client.call_tool("extract", {"text": "Ada Lovelace, 36"})

    assert result.content[0].text == "Ada:36"
