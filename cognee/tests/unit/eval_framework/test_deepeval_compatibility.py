"""Exercise the real optional engine in a clean process, without LLM requests.

The adapter unit tests replace DeepEval modules at collection time. A subprocess
ensures a dependency upgrade is checked against the installed library as well.
"""

import importlib.util
import os
import subprocess
import sys
import textwrap

import pytest


@pytest.mark.skipif(
    importlib.util.find_spec("deepeval") is None, reason="DeepEval extra not installed"
)
def test_real_deepeval_adapter_import_and_deterministic_metrics():
    code = textwrap.dedent(
        """
        import asyncio
        from cognee.eval_framework.evaluation.deep_eval_adapter import DeepEvalAdapter

        adapter = DeepEvalAdapter()
        results = asyncio.run(adapter.evaluate_answers(
            [{"question": "What is 2 + 2?", "answer": "4", "golden_answer": "4"}],
            ["EM", "f1"],
        ))
        assert results[0]["metrics"]["EM"]["score"] == 1.0
        assert results[0]["metrics"]["f1"]["score"] == 1.0
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={
            **os.environ,
            "OPENAI_API_KEY": "test-key-no-requests",
            "DEEPEVAL_TELEMETRY_OPT_OUT": "YES",
            "TELEMETRY_DISABLED": "1",
            "COGNEE_SKIP_CONNECTION_TEST": "true",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
