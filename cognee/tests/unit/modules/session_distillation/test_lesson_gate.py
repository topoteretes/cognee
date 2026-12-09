"""Unit tests for the quality gate of coding lessons (SDK-2023).

The plain-code tests of the gate's first part are run on their own and through
``LessonGate.check_statement`` with enola's lookups faked; the second part is run with
the LLM call faked. The gate against the real enola binary is in ``test_lesson_stamps``.
"""

import pytest

from cognee.modules.session_distillation import lesson_gate
from cognee.modules.session_distillation.lesson_gate import (
    COPY_OVERLAP_LIMIT,
    REASON_COPIED_FROM_MARKDOWN,
    REASON_NAMES_NOTHING,
    REASON_NO_REASON_OR_SITUATION,
    REASON_NO_SOURCE,
    REASON_NOT_AN_INSTRUCTION,
    REASON_NOT_ONE_SENTENCE,
    REASON_STARTS_WITH_LABEL,
    GateJudgement,
    LessonGate,
    copy_overlap,
    is_one_sentence,
    judge_statement,
    named_things,
    starts_with_label,
    word_pairs,
)

CLAUDE_MD = (
    "# Project rules\n\n"
    "- Keep Python names in `snake_case` and class names in `PascalCase`.\n"
    "- Place tests under `cognee/tests/` and mark async tests with `pytest.mark.asyncio`.\n"
)


def _gate(monkeypatch, found_symbols=(), found_files=()):
    """A gate over ``CLAUDE_MD`` whose enola finds only the named symbols and files."""

    async def fake_symbols(checkout, names, files):
        return [
            {"kind": "symbol", "id": name, "name": name, "file": "queue.py", "body_hash": "h"}
            for name in names
            if name in found_symbols
        ]

    async def fake_files(checkout, files):
        return [
            {"kind": "file", "file": file, "content_hash": "c"}
            for file in files
            if file in found_files
        ]

    monkeypatch.setattr(lesson_gate, "stamp_symbols", fake_symbols)
    monkeypatch.setattr(lesson_gate, "stamp_files", fake_files)
    return LessonGate(
        checkout="/repo",
        markdown={"CLAUDE.md": CLAUDE_MD},
        markdown_pairs=frozenset(word_pairs(CLAUDE_MD)),
    )


# -- Plain-code tests -------------------------------------------------------------


def test_one_sentence_ignores_the_dots_of_file_names_and_code_spans():
    assert is_one_sentence("Run `uv run pytest tests/a.py` before a commit to queue.py.")
    assert is_one_sentence(
        "Keep `cognee.shared.logging_utils` as the only logger, because it is shared."
    )
    assert not is_one_sentence("Keep `send_batch` small. It is called for every item.")


def test_a_label_is_one_capitalised_word_and_a_colon_at_the_start():
    assert starts_with_label("Solution: call `send_batch` once.")
    assert starts_with_label("Issue: `send_batch` retries forever.")
    assert not starts_with_label("Call `send_batch` once: it retries on its own.")
    assert not starts_with_label("Before a commit, run `ruff check`.")


def test_copy_overlap_separates_copies_from_lessons_learned_elsewhere():
    pairs = frozenset(word_pairs(CLAUDE_MD))
    copied = "Keep Python names in `snake_case` and class names in `PascalCase`."
    reworded = "Name Python functions in `snake_case` and class names in `PascalCase`."
    learned = "Call `send_batch` in queue.py once per upload, because it retries on its own."
    assert copy_overlap(copied, pairs) == 1.0
    assert copy_overlap(reworded, pairs) >= COPY_OVERLAP_LIMIT
    assert copy_overlap(learned, pairs) < COPY_OVERLAP_LIMIT
    assert copy_overlap("", pairs) == 0.0


def test_named_things_sorts_files_code_names_and_the_rest():
    named = named_things(
        "Run `uv run pytest` with `ENV=test` before changing `send_batch` in queue.py "
        "or WrittenLesson, because MAX_BATCH_SIZE is read at import."
    )
    assert named.files == ("queue.py",)
    assert named.symbols == ("send_batch", "WrittenLesson")
    assert named.others == ("uv run pytest", "ENV=test", "MAX_BATCH_SIZE")
    assert named_things("verify database credentials") == lesson_gate.NamedThings((), (), ())


# -- First part through the gate --------------------------------------------------


@pytest.mark.asyncio
async def test_a_lesson_that_names_found_code_passes_with_its_stamps(monkeypatch):
    gate = _gate(monkeypatch, found_symbols={"send_batch"}, found_files={"queue.py"})
    check = await gate.check_statement(
        "Call `send_batch` in queue.py once per upload, because it retries on its own.",
        has_source=True,
    )
    assert check.reason is None
    assert [stamp["kind"] for stamp in check.stamps] == ["symbol", "file"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "statement, has_source, reason",
    [
        ("Keep `send_batch` small. It is called often.", True, REASON_NOT_ONE_SENTENCE),
        ("Solution: call `send_batch` once.", True, REASON_STARTS_WITH_LABEL),
        ("Issue: `send_batch` retries forever.", True, REASON_STARTS_WITH_LABEL),
        ("Call `send_batch` once, because it retries on its own.", False, REASON_NO_SOURCE),
        (
            "Keep Python names in `snake_case` and class names in `PascalCase`.",
            True,
            REASON_COPIED_FROM_MARKDOWN,
        ),
        ("verify database credentials", True, REASON_NAMES_NOTHING),
    ],
)
async def test_each_plain_test_rejects_with_its_reason(monkeypatch, statement, has_source, reason):
    gate = _gate(monkeypatch, found_symbols={"send_batch"})
    check = await gate.check_statement(statement, has_source=has_source)
    assert check.reason == reason
    assert check.stamps == []


@pytest.mark.asyncio
async def test_a_name_enola_does_not_find_is_ignored_unless_nothing_is_left(monkeypatch):
    gate = _gate(monkeypatch, found_symbols={"send_batch"})
    both = await gate.check_statement(
        "Call `send_batch` instead of `old_sender`, because the old one drops items.",
        has_source=True,
    )
    assert both.reason is None and [stamp["name"] for stamp in both.stamps] == ["send_batch"]

    command_only = await gate.check_statement(
        "Run the plugin tests with `ENV=test`, because they read the test database from it.",
        has_source=True,
    )
    assert command_only.reason is None and command_only.stamps == []

    nothing_left = await gate.check_statement(
        "Call `old_sender` once, because it retries on its own.", has_source=True
    )
    assert nothing_left.reason == REASON_NAMES_NOTHING


@pytest.mark.asyncio
async def test_the_copy_test_does_not_apply_to_a_lesson_written_from_the_markdown(monkeypatch):
    gate = _gate(monkeypatch)
    statement = (
        "Keep Python names in `snake_case` before `ruff check .` runs, as CI rejects others."
    )
    assert copy_overlap(statement, gate.markdown_pairs) >= COPY_OVERLAP_LIMIT
    session = await gate.check_statement(statement, has_source=True)
    first = await gate.check_statement(statement, has_source=True, from_markdown=True)
    assert session.reason == REASON_COPIED_FROM_MARKDOWN
    assert first.reason is None


# -- Second part ------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "judgement, reason",
    [
        (GateJudgement(is_instruction=True, has_reason_or_situation=True), None),
        (
            GateJudgement(is_instruction=False, has_reason_or_situation=True),
            REASON_NOT_AN_INSTRUCTION,
        ),
        (
            GateJudgement(is_instruction=True, has_reason_or_situation=False),
            REASON_NO_REASON_OR_SITUATION,
        ),
    ],
)
async def test_the_judge_call_maps_its_two_answers_to_a_reason(monkeypatch, judgement, reason):
    seen = {}

    async def fake(*, text_input, system_prompt, response_model):
        seen.update(text_input=text_input, system_prompt=system_prompt, model=response_model)
        return judgement

    monkeypatch.setattr(lesson_gate.LLMGateway, "acreate_structured_output", fake)
    assert await judge_statement("Call `send_batch` once.") == reason
    assert seen["text_input"] == "Call `send_batch` once."
    assert seen["system_prompt"] and seen["model"] is GateJudgement


@pytest.mark.asyncio
async def test_no_gate_without_a_checkout_or_when_enola_cannot_read_it(monkeypatch):
    assert await lesson_gate.open_gate(None) is None

    async def unavailable(checkout, tool, arguments):
        raise lesson_gate.enola_serve.EnolaUnavailableError("no local paths")

    monkeypatch.setattr(lesson_gate.enola_serve, "call_tool", unavailable)
    assert await lesson_gate.open_gate("/repo") is None
