"""Ask the learning-value judge whether coding turns are worth learning from, and check it.

The judge answers one question with one small LLM call: do these turns contain something
worth turning into a durable lesson? `improve()` is expensive, so a client can run it only
when the judge says `learn`. The probability is the model's own estimate (self-reported):
evaluate it on your sessions before trusting a threshold.

Requires: LLM_API_KEY. Set LLM_JUDGE_MODEL to route the judge to a smaller model.

Judge two hand-built turns (nothing is read from or written to a session):
    uv run python examples/guides/learning_value_judge.py

Evaluate the judge against what distillation stored for your sessions in a dataset
(DISTILLATION_MODE=coding sessions that improve() already processed; writes nothing):
    uv run python examples/guides/learning_value_judge.py evaluate DATASET [--turn-by-turn]
"""

import asyncio
import sys

from cognee.infrastructure.databases.cache.models import SessionAgentTraceEntry
from cognee.infrastructure.session.coding_turns import Turn
from cognee.modules.session_distillation import evaluate_learning_judge
from cognee.modules.session_distillation.learning_judge import judge_turns
from cognee.modules.session_distillation.learning_judge_evaluation import render_evaluation


def trace(trace_id: str, tool: str, params: dict, status: str = "success", error: str = ""):
    return SessionAgentTraceEntry(
        trace_id=trace_id,
        origin_function=tool,
        status=status,
        method_params=params,
        error_message=error,
    )


TURNS = [
    Turn(
        qa_id="turn-1",
        request="Run the unit tests for the inventory package.",
        final_answer=(
            "The tests need the dev extra: plain `pytest` fails on the missing "
            "`freezegun` import, `uv run --extra dev pytest tests/inventory` passes (41 tests)."
        ),
        qa_context={"cwd": "/work/shop"},
        start=None,
        end=None,
        traces=[
            trace(
                "t1",
                "Bash",
                {"command": "pytest tests/inventory"},
                status="error",
                error="ModuleNotFoundError: No module named 'freezegun'",
            ),
            trace("t2", "Read", {"file_path": "/work/shop/pyproject.toml"}),
            trace("t3", "Bash", {"command": "uv run --extra dev pytest tests/inventory"}),
        ],
    ),
    Turn(
        qa_id="turn-2",
        request="Thanks. What does HTTP 204 mean again?",
        final_answer="204 No Content: the request succeeded and the response has no body.",
        qa_context={"cwd": "/work/shop"},
        start=None,
        end=None,
    ),
]


async def judge_examples():
    for turns in ([TURNS[0]], [TURNS[1]]):
        # The judgement alone: no dataset, session, watermark or record is involved.
        # cognee.session.judge_learning_value(session_id, dataset) judges a stored session.
        judgement = await judge_turns("demo-session", "demo-dataset", turns)
        print(f"request: {turns[0].request}")
        print(
            f"  decision={judgement.decision} probability={judgement.probability} "
            f"(threshold {judgement.threshold}, model {judgement.model})"
        )
        print(f"  kinds={judgement.kinds} reason={judgement.reason}")
        print(f"  signals={judgement.signals.model_dump()}")


async def evaluate(dataset: str, turn_by_turn: bool):
    report = await evaluate_learning_judge(dataset, turn_by_turn=turn_by_turn)
    print(render_evaluation(report))


if __name__ == "__main__":
    if sys.argv[1:2] == ["evaluate"]:
        asyncio.run(evaluate(sys.argv[2], "--turn-by-turn" in sys.argv[3:]))
    else:
        asyncio.run(judge_examples())
