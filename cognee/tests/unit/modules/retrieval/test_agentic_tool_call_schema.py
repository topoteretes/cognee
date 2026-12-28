import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import jsonschema
import pytest
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from pydantic import ValidationError

from cognee.modules.retrieval import agentic_retriever
from cognee.modules.retrieval.agentic_retriever import AgenticRetriever, AgentStep, ToolCall


def _find_empty_closed_object_schemas(node, path="$"):
    """Find object schemas with additionalProperties=False and no properties."""
    found = []
    if isinstance(node, dict):
        if (
            node.get("type") == "object"
            and node.get("additionalProperties") is False
            and not node.get("properties")
        ):
            found.append(path)
        for key, value in node.items():
            found.extend(_find_empty_closed_object_schemas(value, f"{path}.{key}"))
    elif isinstance(node, list):
        for idx, value in enumerate(node):
            found.extend(_find_empty_closed_object_schemas(value, f"{path}[{idx}]"))
    return found


def test_agent_step_schema_survives_anthropic_strict_filter():
    raw_schema = AgentStep.model_json_schema()
    filtered = AnthropicConfig.filter_anthropic_output_schema(raw_schema)

    assert _find_empty_closed_object_schemas(filtered) == []

    payload = {
        "thought": "Search memory for archive sheets.",
        "tool_call": {
            "tool_name": "memory_search",
            "arguments_json": json.dumps({"query": "map archive checks", "top_k": 5}),
        },
        "final_answer": None,
    }
    jsonschema.validate(instance=payload, schema=filtered)

    step = AgentStep.model_validate_json(json.dumps(payload))
    assert step.tool_call is not None
    assert step.tool_call.tool_name == "memory_search"
    assert step.tool_call.arguments == {"query": "map archive checks", "top_k": 5}


def test_tool_call_accepts_arguments_json_defaults_and_legacy_dict():
    from_json = ToolCall(
        tool_name="memory_search",
        arguments_json='{"query": "archive checks", "top_k": 3}',
    )
    assert from_json.arguments == {"query": "archive checks", "top_k": 3}

    from_dict = ToolCall(tool_name="memory_search", arguments={"query": "legacy"})
    assert from_dict.arguments == {"query": "legacy"}
    assert json.loads(from_dict.arguments_json) == {"query": "legacy"}

    from_legacy_wire = AgentStep.model_validate_json(
        json.dumps(
            {
                "thought": "legacy payload",
                "tool_call": {"tool_name": "memory_search", "arguments": {"query": "old"}},
                "final_answer": None,
            }
        )
    )
    assert from_legacy_wire.tool_call is not None
    assert from_legacy_wire.tool_call.arguments == {"query": "old"}

    assert ToolCall(tool_name="noop").arguments == {}
    assert ToolCall(tool_name="noop", arguments_json="   ").arguments == {}
    assert ToolCall(tool_name="noop", arguments=None).arguments == {}


@pytest.mark.parametrize("bad_json", ["{not json", "[1, 2]", '"a string"', "42"])
def test_tool_call_rejects_invalid_or_non_object_arguments_json(bad_json):
    with pytest.raises(ValidationError):
        ToolCall(tool_name="memory_search", arguments_json=bad_json)


def test_tool_call_dual_keys_accepts_matching_and_rejects_conflicting():
    matching = ToolCall(
        tool_name="memory_search",
        arguments_json='{"query": "same", "top_k": 3}',
        arguments={"top_k": 3, "query": "same"},
    )
    assert matching.arguments == {"query": "same", "top_k": 3}

    from_none_json = ToolCall(
        tool_name="memory_search",
        arguments_json=None,
        arguments={"query": "fallback"},
    )
    assert from_none_json.arguments == {"query": "fallback"}

    with pytest.raises(ValidationError, match="Conflicting values"):
        ToolCall(
            tool_name="memory_search",
            arguments_json='{"query": "new"}',
            arguments={"query": "old"},
        )

    with pytest.raises(ValidationError, match="Conflicting values"):
        ToolCall(
            tool_name="memory_search",
            arguments_json="{}",
            arguments={"query": "old"},
        )


@pytest.mark.asyncio
async def test_run_tool_loop_passes_decoded_arguments_to_execute_tool_and_trace():
    retriever = AgenticRetriever(user=SimpleNamespace(id=None), dataset_id=uuid4())
    step1 = AgentStep.model_validate_json(
        json.dumps(
            {
                "thought": "Search memory",
                "tool_call": {
                    "tool_name": "memory_search",
                    "arguments_json": json.dumps({"query": "map archive checks", "top_k": 4}),
                },
                "final_answer": None,
            }
        )
    )
    step2 = AgentStep(final_answer="Found sheet 12.")
    trace = []

    with (
        patch.object(
            agentic_retriever, "generate_completion", AsyncMock(side_effect=[step1, step2])
        ),
        patch.object(
            agentic_retriever, "execute_tool", AsyncMock(return_value="sheet 12")
        ) as exec_mock,
        patch.object(retriever, "_maybe_active_context_block", AsyncMock(return_value=("", []))),
        patch.object(retriever, "_get_session_history", AsyncMock(return_value="")),
    ):
        answer = await retriever._run_tool_loop(
            "List archive sheets", "", ["memory_search"], tool_trace=trace
        )

    assert answer == "Found sheet 12."
    exec_mock.assert_awaited_once()
    assert exec_mock.await_args.kwargs["args"] == {"query": "map archive checks", "top_k": 4}
    assert len(trace) == 1
    assert trace[0].tool_input == {"query": "map archive checks", "top_k": 4}
