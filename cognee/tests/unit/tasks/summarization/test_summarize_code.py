"""Unit coverage for the code-summary task, without an LLM call."""

import importlib
from unittest.mock import AsyncMock, patch

import pytest

from cognee.shared.CodeGraphEntities import CodeFile
from cognee.tasks.summarization.models import CodeSummary

summarize_code_module = importlib.import_module("cognee.tasks.summarization.summarize_code")


def _code_file():
    return CodeFile(
        name="example.py",
        file_path="/repo/example.py",
        source_code="def answer():\n    return 42\n",
    )


@pytest.mark.asyncio
async def test_summarize_code_yields_the_file_and_its_summary():
    code_file = _code_file()
    summary = AsyncMock(return_value="Returns the answer to everything.")

    with patch.object(summarize_code_module, "extract_code_summary", summary):
        output = [item async for item in summarize_code_module.summarize_code([code_file])]

    assert output[0] is code_file
    assert isinstance(output[1], CodeSummary)
    assert output[1].text == "Returns the answer to everything."
    assert output[1].summarizes == code_file
    summary.assert_awaited_once_with(code_file.source_code)
