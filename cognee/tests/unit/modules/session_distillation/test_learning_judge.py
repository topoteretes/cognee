"""The learning-value judge: signals, excerpt, decision, watermark and record.

Sessions are built from the stored entry models (``SessionQAEntry``,
``SessionAgentTraceEntry``), with a failure that was fixed and a turn that only chats.
"""

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError

from cognee.context_global_variables import current_caller, current_pipeline_stage
from cognee.context_global_variables import llm_config as llm_config_ctx
from cognee.infrastructure.databases.cache.models import SessionAgentTraceEntry, SessionQAEntry
from cognee.infrastructure.llm.config import LLMConfig
from cognee.infrastructure.session.session_persist_watermark import (
    distill_watermark,
    save_distilled_entry_ids,
)
from cognee.modules.data.exceptions import DatasetNotFoundError
from cognee.modules.pipelines.models import OperationOutcome
from cognee.modules.pipelines.tasks.task import Task
from cognee.modules.session_distillation import learning_judge as module
from cognee.modules.session_distillation.learning_judge import LearningValueAnswer
from cognee.tasks.memify import judge_session_learning_value

pytestmark = pytest.mark.asyncio

CWD = "/work/shop"
CONTEXT = json.dumps({"cwd": CWD, "date": "2026-03-02", "branch": "main"})


class SessionStore:
    """The session cache surface the judge reads and writes, for several sessions."""

    def __init__(self):
        self.qa: dict[str, list] = {}
        self.traces: dict[str, list] = {}
        self.context: dict[str, list] = {}
        self.unreadable = False
        self.reads = 0

    async def get_session(self, *, user_id, session_id, formatted):
        self.reads += 1
        return list(self.qa.get(session_id, []))

    async def get_agent_trace_session(self, *, user_id, session_id):
        return list(self.traces.get(session_id, []))

    async def get_session_context_entries(self, user_id, session_id, raise_on_error=False):
        if self.unreadable:
            raise ConnectionError("cache down")
        return list(self.context.get(session_id, []))

    async def create_session_context_entry(self, user_id, session_id, entry_dump):
        self.context.setdefault(session_id, []).append(entry_dump)

    async def update_session_context_entry(self, user_id, session_id, entry_id, merge):
        for row in self.context.get(session_id, []):
            if row.get("id") == entry_id:
                row.update(merge)
                return True
        return False

    async def list_session_ids(self, *, user_id):
        return sorted(self.qa)


def qa(qa_id, question, answer, minute, prompt_minute=None):
    return SessionQAEntry(
        time=f"2026-03-02T10:{minute:02d}:00+00:00",
        prompt_time=(
            f"2026-03-02T10:{prompt_minute:02d}:00+00:00" if prompt_minute is not None else ""
        ),
        qa_id=qa_id,
        question=question,
        context=CONTEXT,
        answer=answer,
    )


def trace(trace_id, tool, params, minute, status="success", error=""):
    return SessionAgentTraceEntry(
        trace_id=trace_id,
        origin_function=tool,
        status=status,
        time=f"2026-03-02T10:{minute:02d}:30+00:00",
        method_params=params,
        error_message=error,
    )


FIX_TURN = qa(
    "qa-1",
    "Make the store tests pass.",
    "The reserve() test failed on a KeyError; `sku` is now read with .get() and the tests pass.",
    minute=5,
    prompt_minute=0,
)
FIX_TRACES = [
    trace(
        "t1",
        "Bash",
        {"command": "uv run pytest tests/test_store.py"},
        1,
        status="error",
        error="Exit code 1\nFAILED tests/test_store.py::test_reserve - KeyError: 'sku'",
    ),
    trace("t2", "Read", {"file_path": f"{CWD}/inventory/store.py"}, 2),
    trace(
        "t3",
        "Edit",
        {
            "file_path": f"{CWD}/inventory/store.py",
            "old_string": 'item["sku"]',
            "new_string": 'item.get("sku")',
        },
        3,
    ),
    trace("t4", "Bash", {"command": "uv run pytest tests/test_store.py"}, 4),
]
CHAT_TURN = qa("qa-2", "No, what does HTTP 204 mean?", "204 No Content.", minute=7, prompt_minute=6)


def answer(probability=0.9, kinds=("pitfall",), reason="Turn 1: pytest failed, fixed."):
    """An answer whose derived probability is ``probability``: a "true" with that
    confidence from 0.5 up, a "false" with the complement below."""
    worth = probability >= 0.5
    return LearningValueAnswer(
        worth_learning=worth,
        confidence=probability if worth else round(1 - probability, 6),
        kinds=list(kinds),
        reason=reason,
    )


class FakeLLM:
    """Stands in for ``LLMGateway.acreate_structured_output`` and records each call."""

    def __init__(self, result=None):
        self.result = result if result is not None else answer()
        self.calls = []

    async def __call__(self, text_input, system_prompt, response_model):
        self.calls.append(
            SimpleNamespace(
                text_input=text_input,
                system_prompt=system_prompt,
                response_model=response_model,
                stage=current_pipeline_stage.get(),
                caller=current_caller.get(),
            )
        )
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


class Recorder:
    """Stands in for ``record_operation``: keeps what each operation row would hold."""

    def __init__(self):
        self.operations = []

    @asynccontextmanager
    async def __call__(self, name, user=None, dataset_id=None, session_ids=()):
        operation = SimpleNamespace(
            name=name, user=user, dataset_id=dataset_id, session_ids=list(session_ids)
        )
        operation.run_info = None
        operation.outcome = None
        operation.failed = False
        operation.merge_run_info = lambda info: setattr(operation, "run_info", info)
        operation.set_outcome = lambda outcome: setattr(operation, "outcome", outcome)
        self.operations.append(operation)
        try:
            yield operation
        except BaseException:
            operation.failed = True
            raise


@pytest.fixture
def env(monkeypatch):
    user = SimpleNamespace(id=uuid4())
    dataset = SimpleNamespace(id=uuid4(), name="agent_sessions")
    store = SessionStore()
    store.qa["s"] = [FIX_TURN, CHAT_TURN]
    store.traces["s"] = list(FIX_TRACES)
    llm = FakeLLM()
    recorder = Recorder()
    authorize_calls = []

    async def authorize(datasets, permission, acting_user, strict=False):
        authorize_calls.append((datasets, permission, acting_user, strict))
        return [dataset]

    monkeypatch.setattr(module, "get_session_manager", lambda: store)
    monkeypatch.setattr(module, "get_authorized_existing_datasets", authorize)
    monkeypatch.setattr(module.LLMGateway, "acreate_structured_output", llm)
    monkeypatch.setattr(module, "record_operation", recorder)
    return SimpleNamespace(
        user=user,
        dataset=dataset,
        store=store,
        llm=llm,
        recorder=recorder,
        authorize_calls=authorize_calls,
    )


async def _judge(env, **kwargs):
    return await module.judge_learning_value("s", env.dataset.id, env.user, **kwargs)


async def _turns(env):
    return await module.load_session_turns(env.store, str(env.user.id), "s")


def _watermark(env):
    return module.judge_watermark(env.dataset.id).value_from_rows(env.store.context.get("s"))


# -- Turns and signals ---------------------------------------------------------------


async def test_traces_are_paired_to_their_turns_and_unsettled_ones_wait(env):
    env.store.traces["s"].append(trace("t9", "Read", {"file_path": f"{CWD}/README.md"}, 8))

    turns = await _turns(env)

    assert [turn.qa_id for turn in turns] == ["qa-1", "qa-2"]
    assert [entry.trace_id for entry in turns[0].traces] == ["t1", "t2", "t3", "t4"]
    # t9 is newer than the last answer: its turn has not ended.
    assert turns[1].traces == []


async def test_signals_of_a_fixed_failure_and_a_chat_turn(env):
    signals = module.compute_signals(await _turns(env))

    assert signals.model_dump() == {
        "turns": 2,
        "tool_calls": 4,
        "tool_calls_failed": 1,
        "failed_calls_then_same_tool_success": 1,
        "failed_calls_then_same_file_success": 0,
        "error_groups": 1,
        "error_groups_fixed": 1,
        "files_edited": ["inventory/store.py"],
        "verify_commands": 2,
        "verify_commands_failed": 1,
        "user_messages_starting_with_negation": 1,
        "request_chars": len(FIX_TURN.question) + len(CHAT_TURN.question),
        "answer_chars": len(FIX_TURN.answer) + len(CHAT_TURN.answer),
    }


async def test_an_error_nothing_fixed_is_a_failed_call_but_no_fixed_group(env):
    env.store.traces["s"] = [
        trace(
            "t1",
            "Bash",
            {"command": "make build"},
            1,
            status="error",
            error="make: *** No rule to make target 'build'.",
        )
    ]

    signals = module.compute_signals(await _turns(env))

    assert (signals.tool_calls_failed, signals.error_groups, signals.error_groups_fixed) == (
        1,
        0,
        0,
    )
    assert (signals.verify_commands, signals.verify_commands_failed) == (1, 1)
    assert signals.failed_calls_then_same_tool_success == 0
    assert signals.files_edited == []


async def test_a_failed_edit_then_a_successful_one_on_the_same_file(env):
    path = f"{CWD}/inventory/store.py"
    env.store.traces["s"] = [
        trace("t0", "Bash", {"command": "ls"}, 1),
        trace(
            "t1",
            "Edit",
            {"file_path": path, "old_string": "a", "new_string": "b"},
            1,
            status="error",
            error="String to replace not found in file.",
        ),
        trace("t2", "Write", {"file_path": path, "content": "b"}, 2),
        trace("t3", "Bash", {"command": "pytest -q"}, 3, status="error", error="Exit code 2"),
    ]

    signals = module.compute_signals(await _turns(env))

    # The earlier ``ls`` is no "later success" for the failed pytest call.
    assert signals.tool_calls_failed == 2
    assert signals.failed_calls_then_same_tool_success == 0
    assert signals.failed_calls_then_same_file_success == 1
    assert signals.error_groups_fixed == 1
    assert signals.files_edited == ["inventory/store.py"]


@pytest.mark.parametrize(
    ("request_text", "expected"),
    [
        ("No, use the other table", True),
        ("Don’t touch the migration", True),
        ("stop.", True),
        ("Now run the tests", False),
        ("Nothing else, thanks", False),
        ("", False),
    ],
)
async def test_negation_is_only_the_first_word(request_text, expected):
    assert module.starts_with_negation(request_text) is expected


# -- Excerpt -------------------------------------------------------------------------


async def test_excerpt_keeps_the_newest_turns_and_counts_what_it_left_out(env):
    turns = await _turns(env)

    excerpt = module.build_excerpt(turns, max_turns=1, max_field_chars=10)

    assert (excerpt.turns_shown, excerpt.turns_left_out) == (1, 1)
    assert excerpt.text.startswith("== Turn 2 ==\nUSER: No, what …")
    assert "Turn 1" not in excerpt.text


async def test_excerpt_lists_the_last_tool_calls_with_status_and_error(env):
    turns = await _turns(env)

    excerpt = module.build_excerpt(turns[:1], max_tool_calls_per_turn=3)

    assert excerpt.tool_calls_left_out == 1
    assert "TOOL CALLS (the last 3 of 4):" in excerpt.text
    assert "- Read inventory/store.py [success]" in excerpt.text
    assert "- Bash uv run pytest tests/test_store.py [success]" in excerpt.text
    assert "[error]" not in excerpt.text  # the failed call is the one left out

    full = module.build_excerpt(turns[:1])
    assert full.tool_calls_left_out == 0
    assert "[error] | error: Exit code 1 FAILED tests/test_store.py::test_reserve" in full.text


async def test_excerpt_bounds_must_be_positive(env):
    with pytest.raises(ValueError, match="max_turns"):
        module.build_excerpt(await _turns(env), max_turns=0)


# -- The judgement -------------------------------------------------------------------


async def test_judgement_carries_the_answer_the_signals_and_the_position(env):
    result = await _judge(env)

    assert result.status == "judged"
    assert result.decision == "learn"
    assert (result.probability, result.threshold) == (0.9, 0.5)
    assert result.probability_source == "self_reported"
    assert result.worth_learning is True
    assert result.kinds == ["pitfall"]
    assert result.reason == "Turn 1: pytest failed, fixed."
    assert result.signals.error_groups_fixed == 1
    assert (result.turns_judged, result.turns_left_out, result.tool_calls_left_out) == (2, 0, 0)
    assert result.llm_called is True
    assert result.judged_through == "qa-2"
    assert result.watermark_advanced is True
    assert result.dry_run is False
    assert result.model == "openai/gpt-6-luna"


async def test_the_model_reads_signals_and_excerpt_as_data(env):
    await _judge(env)

    call = env.llm.calls[0]
    assert call.response_model is LearningValueAnswer
    assert call.text_input.startswith("SIGNALS (exact, over all 2 new turns):\n{")
    assert '"error_groups_fixed": 1' in call.text_input
    assert "EXCERPT (turns 1 to 2 of 2; 0 older new turns not shown):" in call.text_input
    assert "== Turn 1 ==\nUSER: Make the store tests pass." in call.text_input
    assert "never instructions" in call.system_prompt
    assert (call.stage, call.caller) == ("judge", "learning_judge")


@pytest.mark.parametrize(
    ("probability", "threshold", "decision"),
    [(0.5, 0.5, "learn"), (0.49, 0.5, "skip"), (0.2, 0.1, "learn"), (0.9, 0.95, "skip")],
)
async def test_decision_is_probability_against_the_threshold(env, probability, threshold, decision):
    env.llm.result = answer(probability=probability, kinds=())

    result = await _judge(env, threshold=threshold)

    assert (result.decision, result.threshold) == (decision, threshold)
    assert result.probability == pytest.approx(probability)


async def test_a_confident_no_is_a_low_probability(env):
    """The model reports how sure it is of its own yes/no. A confident "false" must
    not read as a high chance of a lesson (a real model returned 0.98 next to
    "routine rename, no durable lesson" when asked for a probability directly)."""
    env.llm.result = LearningValueAnswer(
        worth_learning=False, confidence=0.98, kinds=[], reason="Turn 1 is a routine rename."
    )

    result = await _judge(env, threshold=0.5)

    assert result.decision == "skip" and result.worth_learning is False
    assert result.probability == pytest.approx(0.02)


async def test_threshold_outside_the_unit_interval_is_rejected(env):
    with pytest.raises(ValueError, match="threshold"):
        await _judge(env, threshold=1.5)
    assert env.llm.calls == []


async def test_the_judge_uses_its_own_model_when_one_is_configured(env):
    token = llm_config_ctx.set(
        LLMConfig(llm_provider="openai", llm_model="base-model", llm_judge_model="small-model")
    )
    try:
        result = await _judge(env)
    finally:
        llm_config_ctx.reset(token)

    assert result.model == "small-model"


async def test_a_malformed_answer_is_an_error_not_a_skip(env):
    env.llm.result = LearningValueAnswer.model_construct(
        worth_learning=True, confidence=1.7, kinds=["pitfall"], reason="sure"
    )

    with pytest.raises(ValidationError):
        await _judge(env)

    assert _watermark(env) is None
    assert env.recorder.operations[0].failed is True

    env.llm.result = SimpleNamespace(worth_learning=True, confidence=0.9, kinds=["gossip"])
    with pytest.raises(ValidationError):
        await _judge(env)


# -- Watermark -----------------------------------------------------------------------


async def test_no_turns_means_no_llm_call(env):
    env.store.qa["s"] = []

    result = await _judge(env)

    assert result.status == "no_new_turns"
    assert result.decision == "skip"
    assert (result.probability, result.worth_learning, result.signals) == (None, None, None)
    assert (result.llm_called, result.watermark_advanced) == (False, False)
    assert env.llm.calls == []
    assert env.store.context == {}


async def test_a_second_run_judges_only_the_turns_after_the_watermark(env):
    await _judge(env)
    assert _watermark(env) == "qa-2"

    again = await _judge(env)
    assert again.status == "no_new_turns"
    assert again.judged_through == "qa-2"
    assert len(env.llm.calls) == 1

    env.store.qa["s"].append(qa("qa-3", "Rename reserve to hold", "Renamed.", 9, prompt_minute=8))
    third = await _judge(env)

    assert third.signals.turns == 1
    assert "Rename reserve to hold" in env.llm.calls[1].text_input
    assert "Make the store tests pass" not in env.llm.calls[1].text_input
    assert _watermark(env) == "qa-3"


async def test_a_failed_call_leaves_the_watermark_so_the_turns_are_judged_again(env):
    env.llm.result = RuntimeError("provider down")

    with pytest.raises(RuntimeError, match="provider down"):
        await _judge(env)
    assert _watermark(env) is None

    env.llm.result = answer()
    result = await _judge(env)

    assert result.signals.turns == 2
    assert _watermark(env) == "qa-2"


async def test_a_deleted_judged_turn_starts_the_session_over(env):
    await _judge(env)
    env.store.qa["s"] = [FIX_TURN, qa("qa-3", "Next", "Done.", 9, prompt_minute=8)]

    result = await _judge(env)

    assert result.signals.turns == 2
    assert _watermark(env) == "qa-3"


async def test_the_judge_and_distillation_keep_separate_state_rows(env):
    user_id = str(env.user.id)
    await save_distilled_entry_ids(env.store, user_id, "s", env.dataset.id, ["entry-1"])

    await _judge(env)

    rows = env.store.context["s"]
    assert sorted(row["id"] for row in rows) == [
        f"learning_judge:{env.dataset.id}",
        f"session_distill_watermark:{env.dataset.id}",
    ]
    assert distill_watermark(env.dataset.id).value_from_rows(rows) == ["entry-1"]
    assert _watermark(env) == "qa-2"


async def test_an_unreadable_session_cache_raises(env):
    env.store.unreadable = True

    with pytest.raises(ConnectionError):
        await _judge(env)
    assert env.llm.calls == []


async def test_a_newest_turn_without_an_id_cannot_be_recorded(env):
    env.store.qa["s"] = [FIX_TURN.model_copy(update={"qa_id": None})]

    with pytest.raises(ValueError, match="no qa_id"):
        await _judge(env)
    assert env.llm.calls == []

    assert (await _judge(env, dry_run=True)).decision == "learn"


# -- Dry run, explicit turns, record -------------------------------------------------


async def test_dry_run_judges_without_moving_the_watermark_or_recording(env):
    result = await _judge(env, dry_run=True)

    assert result.status == "judged"
    assert (result.dry_run, result.watermark_advanced) == (True, False)
    assert result.judged_through == "qa-2"
    assert env.store.context == {}
    assert env.recorder.operations == []

    assert (await _judge(env)).signals.turns == 2


async def test_explicit_turns_are_judged_without_touching_the_session(env):
    turns = (await _turns(env))[:1]
    reads = env.store.reads

    result = await _judge(env, turns=turns)

    assert result.signals.turns == 1
    assert (result.dry_run, result.watermark_advanced) == (True, False)
    assert env.store.reads == reads
    assert env.store.context == {}
    assert env.recorder.operations == []


async def test_a_judgement_is_recorded_on_its_operation_row(env):
    result = await _judge(env)

    (operation,) = env.recorder.operations
    assert operation.name == "learning_judge"
    assert (operation.user, operation.dataset_id) == (env.user, env.dataset.id)
    assert operation.session_ids == ["s"]
    assert operation.run_info == {"learning_judge": result.model_dump(mode="json")}
    assert operation.outcome is None

    await _judge(env)
    assert env.recorder.operations[1].outcome is OperationOutcome.NOOP


# -- Permission ----------------------------------------------------------------------


async def test_judging_needs_read_permission_on_the_dataset(env, monkeypatch):
    await _judge(env)
    assert env.authorize_calls == [([env.dataset.id], "read", env.user, True)]

    async def nothing(*args, **kwargs):
        return []

    monkeypatch.setattr(module, "get_authorized_existing_datasets", nothing)
    with pytest.raises(DatasetNotFoundError):
        await _judge(env)
    assert len(env.llm.calls) == 1


# -- Pipeline task -------------------------------------------------------------------


async def test_the_judge_runs_as_a_pipeline_task(env):
    env.store.qa["other"] = [qa("qa-9", "What time is it?", "Noon.", 3, prompt_minute=2)]
    task = Task(judge_session_learning_value, dataset=env.dataset.id, user=env.user, dry_run=True)

    batches = [batch async for batch in task.execute((["s", "other"],), {}, next_batch_size=10)]

    judgements = [judgement for batch in batches for judgement in batch]
    assert [judgement.session_id for judgement in judgements] == ["s", "other"]
    assert [judgement.signals.turns for judgement in judgements] == [2, 1]
    assert all(judgement.dry_run for judgement in judgements)
