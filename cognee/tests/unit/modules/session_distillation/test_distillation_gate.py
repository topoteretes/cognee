"""Unit tests for a coding distillation run under the quality gate (SDK-2023): the
gate's prompts, the lesson's turn ids, stamps and gate status, and the run report."""

from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cognee.infrastructure.llm.prompts import read_query_prompt
from cognee.infrastructure.session.session_context_models import SessionContextEntry
from cognee.modules.session_distillation import distill as distill_module
from cognee.modules.session_distillation import lesson_gate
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
    REASON_NO_REASON_OR_SITUATION,
    REASON_NO_SOURCE,
    REASON_STARTS_WITH_LABEL,
    LessonGate,
    build_markdown_index,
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


def _gate(monkeypatch) -> LessonGate:
    """A real gate over a ``CLAUDE.md`` that holds ``COPIED``. Only enola's lookups
    are faked: it finds the function ``send_batch`` and no file."""

    async def fake_symbols(root, names, files):
        return [STAMP for name in names if name == "send_batch"]

    async def fake_files(root, files):
        return []

    monkeypatch.setattr(lesson_gate, "stamp_symbols", fake_symbols)
    monkeypatch.setattr(lesson_gate, "stamp_files", fake_files)
    return LessonGate(
        root=Path("/repo"),
        markdown_index=build_markdown_index({"CLAUDE.md": f"# Project rules\n\n- {COPIED}\n"}),
        known_words=frozenset({"pytest"}),
        command_words=frozenset({"pytest"}),
    )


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
    # A member that names no turn has no recorded source: the newest turn of the
    # session is not put in its place.
    assert lesson_qa_ids([_entry("c3")], QA_ROWS) == []
    assert lesson_qa_ids([_entry("c1", ["q2"]), _entry("c3")], QA_ROWS) == ["q2"]
    # A turn that left the session is not a source either.
    assert lesson_qa_ids([_entry("c4", ["gone"])], QA_ROWS) == []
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
    gate = _gate(monkeypatch)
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
async def test_a_lesson_whose_entries_name_no_turn_is_rejected_for_having_no_source(monkeypatch):
    """SDK-2023: a lesson has a recorded source. The newest turn of the session is not
    taken for the source of an entry that names none."""
    good = "Call `send_batch` in queue.py once per upload, because it retries on its own."
    decisions = {good: CodingWrittenLesson(accept=True, statement=good, lesson_type="convention")}
    _patch_writer(monkeypatch, decisions)
    rejected = []

    accepted, _failed = await accept_proposed_lessons(
        SCOPE,
        [CodingProposedLesson(working_statement=good, member_entry_ids=["c1"])],
        [_entry("c1")],
        coding=True,
        qa_rows=QA_ROWS,
        gate=_gate(monkeypatch),
        rejected=rejected,
    )

    assert accepted == []
    assert rejected == [{"statement": good, "reason": REASON_NO_SOURCE}]


@pytest.mark.asyncio
@pytest.mark.parametrize("judged_reason", [None, REASON_NO_REASON_OR_SITUATION])
async def test_a_keyed_statement_the_writer_did_not_write_is_judged_before_it_passes(
    monkeypatch, judged_reason
):
    """The writer calls a keyed update known, and the curator's working statement is
    kept under its key. The writer never judged that statement, so under the gate the
    LLM judge does, and it is stored as passed only when the judge passes it."""
    working = "Run `pytest` before pushing, because the baseline is 12 passed."
    proposal = CodingProposedLesson(
        working_statement=working, member_entry_ids=["c1"], state_key="test-baseline"
    )
    decisions = {
        working: CodingWrittenLesson(accept=False, reason="already_known", lesson_type="state")
    }
    _patch_writer(monkeypatch, decisions)
    judged = []

    async def fake_judge(statement):
        judged.append(statement)
        return judged_reason

    monkeypatch.setattr(distill_module, "judge_statement", fake_judge)
    rejected = []

    accepted, _failed = await accept_proposed_lessons(
        SCOPE,
        [proposal],
        [_entry("c1", ["q1"])],
        coding=True,
        qa_rows=QA_ROWS,
        gate=_gate(monkeypatch),
        rejected=rejected,
    )

    assert judged == [working]
    if judged_reason is None:
        assert [lesson.statement for lesson in accepted] == [working] and rejected == []
        assert lesson_metadata(accepted[0], SCOPE, {}, None, [])["gate_status"] == GATE_PASSED
    else:
        assert accepted == []
        assert rejected == [{"statement": working, "reason": REASON_NO_REASON_OR_SITUATION}]


@pytest.mark.asyncio
async def test_a_statement_the_writer_wrote_is_not_judged_a_second_time(monkeypatch):
    good = "Call `send_batch` in queue.py once per upload, because it retries on its own."
    decisions = {good: CodingWrittenLesson(accept=True, statement=good, lesson_type="convention")}
    _patch_writer(monkeypatch, decisions)

    async def no_judge(statement):
        raise AssertionError("the writer call already judged this statement")

    monkeypatch.setattr(distill_module, "judge_statement", no_judge)

    accepted, _failed = await accept_proposed_lessons(
        SCOPE,
        [CodingProposedLesson(working_statement=good, member_entry_ids=["c1"])],
        [_entry("c1", ["q1"])],
        coding=True,
        qa_rows=QA_ROWS,
        gate=_gate(monkeypatch),
        rejected=[],
    )
    assert [lesson.statement for lesson in accepted] == [good]


@pytest.mark.asyncio
async def test_distill_session_holds_the_run_to_the_gate_it_is_given_and_reports_the_lessons(
    monkeypatch,
):
    entries = [_entry("c1", ["q1"])]
    seen = {}
    gate = _gate(monkeypatch)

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
        if rejected is not None:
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
    monkeypatch.setattr(distill_module, "resolve_distillation_scope", fake_scope)
    monkeypatch.setattr(distill_module, "load_distillable_context_entries", fake_entries)
    monkeypatch.setattr(distill_module, "select_undistilled_entries", fake_undistilled)
    monkeypatch.setattr(distill_module, "load_turn_qa_rows", fake_rows)
    monkeypatch.setattr(distill_module, "propose_lessons", fake_propose)
    monkeypatch.setattr(distill_module, "accept_proposed_lessons", fake_accept)
    monkeypatch.setattr(distill_module, "publish_distilled_lessons", fake_publish)
    monkeypatch.setattr(distill_module, "advance_distillation_watermark", fake_watermark)

    result = await distill_module.distill_session("s-1", dataset="repo", user=USER, gate=gate)

    assert seen == {"propose_gate": True, "accept_gate": gate}
    assert result.stored == [{"data_id": "d-1", "statement": "Use `x`.", "lesson_type": "other"}]
    assert result.rejected == [
        {"statement": "verify database credentials", "reason": REASON_NAMES_NOTHING}
    ]

    await distill_module.distill_session("s-1", dataset="repo", user=USER)
    assert seen == {"propose_gate": False, "accept_gate": None}

    # Outside coding distillation a gate is not used.
    monkeypatch.setattr(distill_module, "coding_distillation_enabled", lambda: False)
    await distill_module.distill_session("s-1", dataset="repo", user=USER, gate=gate)
    assert seen == {"propose_gate": False, "accept_gate": None}
