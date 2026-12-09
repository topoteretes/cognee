"""Unit tests for a coding distillation run under the quality gate (SDK-2023): the
gate's prompts, the lesson's turn ids, stamps and gate status, and the run report."""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from cognee.infrastructure.llm.prompts import read_query_prompt
from cognee.infrastructure.session.session_context_models import SessionContextEntry
from cognee.modules.session_distillation import distill as distill_module
from cognee.modules.session_distillation.distill import (
    CURATOR_PROMPT_FILE,
    WRITER_PROMPT_FILE,
    accept_proposed_lessons,
    build_writer_input,
    distillation_prompt_file,
    lesson_metadata,
    lesson_qa_ids,
)
from cognee.modules.session_distillation.lesson_gate import (
    GATE_PASSED,
    REASON_COPIED_FROM_MARKDOWN,
    REASON_NAMES_NOTHING,
    REASON_STARTS_WITH_LABEL,
    GateCheck,
    starts_with_label,
)
from cognee.modules.session_distillation.models import (
    CODING_WRITER_STYLE_LINE,
    GATE_WRITER_STYLE_LINE,
    CodingProposedLesson,
    CodingWrittenLesson,
)

USER = SimpleNamespace(id=uuid4())
DATASET = SimpleNamespace(id=uuid4(), name="repo", owner_id=USER.id)
SCOPE = distill_module.SessionDistillationScope(session_id="s-1", user=USER, dataset=DATASET)
STAMP = {
    "kind": "symbol",
    "id": "1",
    "name": "queue.send_batch",
    "file": "queue.py",
    "body_hash": "h",
}
COPIED = "Keep Python names in `snake_case` and class names in `PascalCase`."


def _entry(entry_id, qa_ids=()):
    return SessionContextEntry(
        id=entry_id,
        section="success_patterns",
        context_profile="agent",
        content=f"candidate {entry_id}",
        confidence=0.9,
        created_at="2026-12-01T10:00:00+00:00",
        source_qa_ids=list(qa_ids),
    )


QA_ROWS = [
    {"qa_id": "q1", "question": "a", "answer": "b", "time": "2026-12-01T08:00:00", "context": ""},
    {"qa_id": "q2", "question": "c", "answer": "d", "time": "2026-12-01T09:00:00", "context": ""},
    {"qa_id": "q3", "question": "e", "answer": "f", "time": "2026-12-01T10:00:00", "context": ""},
]


class _FakeGate:
    def __init__(self):
        self.checked = []

    async def check_statement(self, statement, *, has_source, from_markdown=False):
        self.checked.append((statement, has_source))
        if starts_with_label(statement):
            return GateCheck(REASON_STARTS_WITH_LABEL)
        if statement == COPIED:
            return GateCheck(REASON_COPIED_FROM_MARKDOWN)
        if "`" not in statement:
            return GateCheck(REASON_NAMES_NOTHING)
        return GateCheck(None, [STAMP])


def _patch_writer(monkeypatch, decisions):
    """The writer returns ``decisions[working statement]``; the searches find nothing."""
    prompts = []

    async def fake_llm(*, text_input, system_prompt, response_model):
        prompts.append(system_prompt)
        statement = text_input.split("PROPOSED LESSON:\n", 1)[1].split("\n\n", 1)[0]
        return decisions[statement]

    async def fake_search(*args, **kwargs):
        return []

    class FakeContext:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *args):
            return False

    async def fake_engine():
        return object()

    monkeypatch.setattr(distill_module.LLMGateway, "acreate_structured_output", fake_llm)
    monkeypatch.setattr(distill_module, "search_payload_texts", fake_search)
    monkeypatch.setattr(distill_module, "get_vector_engine_async", fake_engine)
    monkeypatch.setattr(
        distill_module, "set_database_global_context_variables", lambda *args: FakeContext()
    )
    return prompts


def test_the_gate_reads_its_own_copy_of_the_curator_and_writer_prompts():
    for name in (CURATOR_PROMPT_FILE, WRITER_PROMPT_FILE):
        plain = distillation_prompt_file(name, True)
        gated = distillation_prompt_file(name, True, gate=True)
        assert gated == plain.replace("_system.txt", "_gate_system.txt")
        assert read_query_prompt(gated) and read_query_prompt(gated) != read_query_prompt(plain)
    curator = read_query_prompt(distillation_prompt_file(CURATOR_PROMPT_FILE, True, gate=True))
    assert "FACTS, NOT STEPS" not in curator and "INSTRUCTIONS" in curator
    writer = read_query_prompt(distillation_prompt_file(WRITER_PROMPT_FILE, True, gate=True))
    assert "not_an_instruction" in writer and "no_reason_or_situation" in writer
    # The current path keeps its prompt.
    assert "FACTS, NOT STEPS" in read_query_prompt(
        distillation_prompt_file(CURATOR_PROMPT_FILE, True)
    )


def test_the_writer_input_ends_with_the_style_of_its_path():
    lesson = CodingProposedLesson(working_statement="x")
    assert build_writer_input(lesson, [], [], [], coding=True).endswith(CODING_WRITER_STYLE_LINE)
    assert build_writer_input(lesson, [], [], [], coding=True, gate=True).endswith(
        GATE_WRITER_STYLE_LINE
    )


def test_a_lessons_turns_are_all_the_turns_of_its_members_oldest_first():
    members = [_entry("c1", ["q3", "q1"]), _entry("c2", ["q1"])]
    assert lesson_qa_ids(members, QA_ROWS) == ["q1", "q3"]
    # A member that names no turn was learned in the newest one.
    assert lesson_qa_ids([_entry("c3")], QA_ROWS) == ["q3"]
    assert lesson_qa_ids([], []) == []


@pytest.mark.asyncio
async def test_under_the_gate_a_run_stores_what_passes_and_reports_each_rejection(monkeypatch):
    """SDK-2023, acceptance criteria 1 and 2: no lesson that starts with a label, no
    sentence copied from CLAUDE.md, and "verify database credentials" is rejected with
    its reason."""
    good = "Call `send_batch` in queue.py once per upload, because it retries on its own."
    labelled = "Solution: call `send_batch` once."
    generic = "verify database credentials"
    fact = "`send_batch` lives in queue.py."
    proposed = [
        CodingProposedLesson(working_statement=statement, member_entry_ids=["c1"])
        for statement in (good, labelled, COPIED, generic, fact)
    ]
    accept = {
        statement: CodingWrittenLesson(accept=True, statement=statement, lesson_type="convention")
        for statement in (good, labelled, COPIED, generic)
    }
    decisions = {
        **accept,
        fact: CodingWrittenLesson(
            accept=False, reason="not_an_instruction", lesson_type="location"
        ),
    }
    prompts = _patch_writer(monkeypatch, decisions)
    gate = _FakeGate()
    rejected = []

    accepted, failed_calls = await accept_proposed_lessons(
        SCOPE,
        proposed,
        [_entry("c1", ["q1", "q2"])],
        coding=True,
        qa_rows=QA_ROWS,
        gate=gate,
        rejected=rejected,
    )

    assert failed_calls == 0
    assert [lesson.statement for lesson in accepted] == [good]
    assert accepted[0].gate_checked and accepted[0].stamps == [STAMP]
    assert accepted[0].qa_ids == ["q1", "q2"]
    assert rejected == [
        {"statement": labelled, "reason": REASON_STARTS_WITH_LABEL},
        {"statement": COPIED, "reason": REASON_COPIED_FROM_MARKDOWN},
        {"statement": generic, "reason": REASON_NAMES_NOTHING},
        {"statement": fact, "reason": "not_an_instruction"},
    ]
    # Every accepted lesson has the session and its turns as its source; the one the
    # writer rejected never reaches the first part.
    assert gate.checked == [(statement, True) for statement in (good, labelled, COPIED, generic)]
    gate_writer = read_query_prompt(distillation_prompt_file(WRITER_PROMPT_FILE, True, gate=True))
    assert set(prompts) == {gate_writer}

    metadata = lesson_metadata(accepted[0], SCOPE, {}, None, ["repo:shop"])
    assert metadata["qa_ids"] == ["q1", "q2"]
    assert metadata["gate_status"] == GATE_PASSED and metadata["stamps"] == [STAMP]


@pytest.mark.asyncio
async def test_without_a_gate_a_run_is_as_before_and_its_lessons_are_unjudged(monkeypatch):
    labelled = "Solution: call `send_batch` once."
    decisions = {
        labelled: CodingWrittenLesson(accept=True, statement=labelled, lesson_type="convention")
    }
    prompts = _patch_writer(monkeypatch, decisions)
    rejected = []

    accepted, _failed = await accept_proposed_lessons(
        SCOPE,
        [CodingProposedLesson(working_statement=labelled, member_entry_ids=["c1"])],
        [_entry("c1", ["q2"])],
        coding=True,
        qa_rows=QA_ROWS,
        rejected=rejected,
    )

    assert [lesson.statement for lesson in accepted] == [labelled] and rejected == []
    assert set(prompts) == {read_query_prompt(distillation_prompt_file(WRITER_PROMPT_FILE, True))}
    metadata = lesson_metadata(accepted[0], SCOPE, {}, None, [])
    assert metadata["qa_ids"] == ["q2"]
    assert "gate_status" not in metadata and "stamps" not in metadata


@pytest.mark.asyncio
async def test_distill_session_opens_the_gate_for_the_checkout_and_reports_the_lessons(monkeypatch):
    entries = [_entry("c1", ["q1"])]
    opened, seen = [], {}
    gate = _FakeGate()

    async def fake_open(checkout):
        opened.append(checkout)
        return gate if checkout else None

    async def fake_scope(**kwargs):
        return SCOPE

    async def fake_entries(scope):
        return entries

    async def fake_undistilled(scope, context_entries):
        return entries

    async def fake_rows(scope, new_entries):
        return QA_ROWS

    async def fake_propose(qa_rows, context_entries, *, coding=False, gate=False):
        seen["propose_gate"] = gate
        return distill_module.CuratorRun(
            proposed=[CodingProposedLesson(working_statement="x")],
            failed_batches=0,
            curated_entry_ids={"c1"},
        )

    async def fake_accept(
        scope, proposed, context_entries, *, coding=False, qa_rows=None, gate=None, rejected=None
    ):
        seen["accept_gate"] = gate
        rejected.append(
            {"statement": "verify database credentials", "reason": REASON_NAMES_NOTHING}
        )
        return [CodingWrittenLesson(accept=True, statement="Use `x`.")], 0

    async def fake_publish(scope, accepted, *, coding=False, stored=None):
        stored.append({"data_id": "d-1", "statement": "Use `x`.", "lesson_type": "other"})
        return ["doc"]

    async def fake_watermark(scope, context_entries):
        return None

    monkeypatch.setattr(distill_module, "coding_distillation_enabled", lambda: True)
    monkeypatch.setattr(distill_module, "open_gate", fake_open)
    monkeypatch.setattr(distill_module, "resolve_distillation_scope", fake_scope)
    monkeypatch.setattr(distill_module, "load_distillable_context_entries", fake_entries)
    monkeypatch.setattr(distill_module, "select_undistilled_entries", fake_undistilled)
    monkeypatch.setattr(distill_module, "load_turn_qa_rows", fake_rows)
    monkeypatch.setattr(distill_module, "propose_lessons", fake_propose)
    monkeypatch.setattr(distill_module, "accept_proposed_lessons", fake_accept)
    monkeypatch.setattr(distill_module, "publish_distilled_lessons", fake_publish)
    monkeypatch.setattr(distill_module, "advance_distillation_watermark", fake_watermark)

    result = await distill_module.distill_session(
        "s-1", dataset="repo", user=USER, checkout="/work/shop"
    )

    assert opened == ["/work/shop"]
    assert seen == {"propose_gate": True, "accept_gate": gate}
    assert result.stored == [{"data_id": "d-1", "statement": "Use `x`.", "lesson_type": "other"}]
    assert result.rejected == [
        {"statement": "verify database credentials", "reason": REASON_NAMES_NOTHING}
    ]

    await distill_module.distill_session("s-1", dataset="repo", user=USER)
    assert opened == ["/work/shop", None]
    assert seen == {"propose_gate": False, "accept_gate": None}
