"""MistralAdapter.acreate_structured_output returns the model instructor parsed.

With ``response_model`` set, instructor validates the answer and returns an instance of
that model, not the raw completion. The adapter used to read ``.choices`` off that
instance, so every structured call on this path raised ``AttributeError``.
"""

import importlib
import sys
from types import ModuleType
from unittest.mock import Mock

import litellm
import pytest
from pydantic import BaseModel

ADAPTER_MODULE = (
    "cognee.infrastructure.llm.structured_output_framework.litellm_instructor.llm.mistral.adapter"
)


class Person(BaseModel):
    name: str


def _import_adapter_module(monkeypatch):
    # The Mistral SDK client is only used for transcription in this adapter.
    try:
        importlib.import_module("mistralai")
    except ImportError:
        stub = ModuleType("mistralai")
        stub.Mistral = type("Mistral", (), {"__init__": lambda self, **kwargs: None})
        monkeypatch.setitem(sys.modules, "mistralai", stub)
        monkeypatch.delitem(sys.modules, ADAPTER_MODULE, raising=False)
    return importlib.import_module(ADAPTER_MODULE)


@pytest.mark.asyncio
@pytest.mark.parametrize("instructor_mode", [None, "mistral_tools", "mistral_structured_outputs"])
async def test_structured_output_returns_the_parsed_model(monkeypatch, instructor_mode):
    adapter_module = _import_adapter_module(monkeypatch)
    monkeypatch.setattr(adapter_module, "Mistral", Mock())

    async def fake_acompletion(**kwargs):
        if instructor_mode == "mistral_structured_outputs":
            assert kwargs["response_format"]["type"] == "json_schema"
            return litellm.ModelResponse(
                choices=[{"message": {"role": "assistant", "content": '{"name": "Ada"}'}}]
            )
        # What a Mistral tool call comes back as through litellm.
        return litellm.ModelResponse(
            choices=[
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "Person", "arguments": '{"name": "Ada"}'},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    adapter = adapter_module.MistralAdapter(
        api_key="test-key",
        model="mistral/mistral-large-latest",
        max_completion_tokens=1024,
        instructor_mode=instructor_mode,
    )

    result = await adapter.acreate_structured_output(
        text_input="Ada wrote the first program.",
        system_prompt="Extract the person.",
        response_model=Person,
    )

    # instructor answers with its own subclass of the response model.
    assert isinstance(result, Person)
    assert result.name == "Ada"
