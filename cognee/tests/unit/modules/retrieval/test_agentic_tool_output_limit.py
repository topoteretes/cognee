import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from cognee.modules.engine.models.node_set import NodeSet
from cognee.modules.retrieval import agentic_retriever
from cognee.modules.retrieval.agentic_retriever import AgenticRetriever, AgentStep, ToolCall
from cognee.modules.tools.builtin import memory_search

execute_tool_module = importlib.import_module("cognee.modules.tools.execute_tool")

TOOL_OUTPUT = "x" * (agentic_retriever.MAX_TOOL_OUTPUT_CHARS + 500)


async def _context_after_one_tool_call(**retriever_kwargs) -> str:
    """Run one tool call that returns TOOL_OUTPUT; return the context the agent reads next."""
    retriever = AgenticRetriever(
        user=SimpleNamespace(id=None), dataset_id=uuid4(), **retriever_kwargs
    )
    steps = [
        AgentStep(tool_call=ToolCall(tool_name="read_table", arguments={})),
        AgentStep(final_answer="done"),
    ]
    with (
        patch.object(agentic_retriever, "generate_completion", AsyncMock(side_effect=steps)) as llm,
        patch.object(retriever, "_run_tool_safely", AsyncMock(return_value=TOOL_OUTPUT)),
        patch.object(retriever, "_maybe_active_context_block", AsyncMock(return_value=("", []))),
        patch.object(retriever, "_get_session_history", AsyncMock(return_value="")),
    ):
        assert await retriever._run_tool_loop("q", "", ["read_table"]) == "done"
    return llm.await_args_list[1].kwargs["context"]


@pytest.mark.asyncio
async def test_tool_output_is_cut_at_the_default_limit():
    context = await _context_after_one_tool_call()

    assert context.count("x") == agentic_retriever.MAX_TOOL_OUTPUT_CHARS
    assert context.endswith("... [truncated]")


@pytest.mark.asyncio
async def test_max_tool_output_chars_raises_the_limit():
    context = await _context_after_one_tool_call(max_tool_output_chars=len(TOOL_OUTPUT))

    assert context.endswith(TOOL_OUTPUT)


@pytest.mark.asyncio
async def test_zero_max_tool_output_chars_reads_the_whole_result():
    context = await _context_after_one_tool_call(max_tool_output_chars=0)

    assert context.endswith(TOOL_OUTPUT)


@pytest.mark.parametrize("limit", [-1, None, 1.5, "8000", True])
def test_max_tool_output_chars_must_be_a_non_negative_integer(limit):
    with pytest.raises(ValueError, match="max_tool_output_chars must be a non-negative integer"):
        AgenticRetriever(
            user=SimpleNamespace(id=None), dataset_id=uuid4(), max_tool_output_chars=limit
        )


@pytest.mark.asyncio
async def test_memory_search_tool_keeps_the_node_name_scope():
    dataset_id = uuid4()
    retriever = AgenticRetriever(
        user=SimpleNamespace(id=uuid4()),
        dataset_id=dataset_id,
        node_type=NodeSet,
        node_name=["project_a"],
        node_name_filter_operator="AND",
    )
    steps = [
        AgentStep(
            tool_call=ToolCall(
                tool_name="memory_search",
                arguments={"query": "budget", "node_name": ["project_b"]},
            )
        ),
        AgentStep(final_answer="done"),
    ]
    search = AsyncMock(return_value=[])
    with (
        patch.object(agentic_retriever, "generate_completion", AsyncMock(side_effect=steps)),
        patch.object(retriever, "_maybe_active_context_block", AsyncMock(return_value=("", []))),
        patch.object(retriever, "_get_session_history", AsyncMock(return_value="")),
        patch.object(
            execute_tool_module,
            "get_authorized_existing_datasets",
            AsyncMock(return_value=[SimpleNamespace(id=dataset_id)]),
        ),
        patch.object(memory_search, "brute_force_triplet_search", search),
    ):
        await retriever._run_tool_loop("q", "", ["memory_search"])

    search.assert_awaited_once_with(
        "budget",
        top_k=5,
        node_type=NodeSet,
        node_name=["project_a"],
        node_name_filter_operator="AND",
    )
