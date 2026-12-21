"""Unit tests for the quality gate of coding lessons (SDK-2023).

The plain-code tests of the gate's first part are run on their own and through
``LessonGate.check_statement`` with enola's lookups faked; the second part is run with
the LLM call faked. The gate against the real enola binary is in ``test_lesson_stamps``.
"""

import itertools
import random
from pathlib import Path

import pytest

from cognee.modules.session_distillation import lesson_gate
from cognee.modules.session_distillation.lesson_gate import (
    COPY_WINDOW_LIMIT,
    REASON_COPIED_FROM_MARKDOWN,
    REASON_NAMES_NOTHING,
    REASON_NO_REASON_OR_SITUATION,
    REASON_NO_SOURCE,
    REASON_NOT_AN_INSTRUCTION,
    REASON_NOT_ONE_SENTENCE,
    REASON_STARTS_WITH_LABEL,
    GateJudgement,
    LessonGate,
    build_markdown_index,
    copy_window_score,
    has_long_quote,
    instruction_texts,
    is_copied,
    is_one_sentence,
    judge_statement,
    named_things,
    project_words,
    restates_instructions,
    starts_with_label,
)

CLAUDE_MD = (
    "# Project rules\n\n"
    "- Keep Python names in `snake_case` and class names in `PascalCase`.\n"
    "- Place tests under `cognee/tests/` and mark async tests with `pytest.mark.asyncio`.\n"
)


def _gate(
    monkeypatch,
    found_symbols=(),
    found_files=(),
    known_words=(),
    command_words=(),
    markdown=None,
):
    """A gate over ``CLAUDE_MD`` whose enola finds only the named symbols and files,
    and whose project writes only the given words. ``LessonGate`` itself is real."""

    async def fake_symbols(root, names, files):
        return [
            {"kind": "symbol", "id": name, "name": name, "file": "queue.py", "body_hash": "h"}
            for name in names
            if name in found_symbols
        ]

    async def fake_files(root, files):
        return [
            {"kind": "file", "file": file, "content_hash": "c"}
            for file in files
            if file in found_files
        ]

    monkeypatch.setattr(lesson_gate, "stamp_symbols", fake_symbols)
    monkeypatch.setattr(lesson_gate, "stamp_files", fake_files)
    return LessonGate(
        root=Path("/repo"),
        markdown_index=build_markdown_index(markdown or {"CLAUDE.md": CLAUDE_MD}),
        known_words=frozenset(known_words),
        command_words=frozenset(command_words),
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


def test_the_copy_test_separates_copies_from_lessons_learned_elsewhere():
    index = build_markdown_index({"CLAUDE.md": CLAUDE_MD})
    copied = "Keep Python names in `snake_case` and class names in `PascalCase`."
    reworded = "Always keep Python names in `snake_case`, and class names in `PascalCase` too."
    learned = "Call `send_batch` in queue.py once per upload, because it retries on its own."
    assert copy_window_score(copied, index) == 1.0
    assert copy_window_score(reworded, index) >= COPY_WINDOW_LIMIT
    assert copy_window_score(learned, index) < COPY_WINDOW_LIMIT
    assert copy_window_score("", index) == 0.0
    assert is_copied(copied, index) and is_copied(reworded, index)
    assert not is_copied(learned, index)


def test_a_long_quote_is_a_copy_but_a_long_command_in_a_code_span_is_not():
    index = build_markdown_index(
        {"README.md": "Run uv run pytest cognee tests unit modules improve before every push.\n"}
    )
    quoted = (
        "Because the gate changed, run uv run pytest cognee tests unit modules as the "
        "stage tests and the lesson tests and the router tests all depend on it together."
    )
    command = (
        "Because the gate changed, run `uv run pytest cognee/tests/unit/modules/improve` "
        "as the stage tests and the lesson tests and the router tests depend on it."
    )
    assert has_long_quote(quoted, index)
    assert not has_long_quote(command, index)


# A corpus as READMEs are: stop words, the words every project's READMEs share, and
# many words of its own. It holds most pairs of neighbouring common words ("in the",
# "run the"), which is what made the earlier word-pair measure reject every lesson of a
# repository with many READMEs.
_STOP_WORDS = ["the", "a", "in", "of", "to", "and", "for", "with", "is", "on", "it", "this", "that"]
_COMMON_WORDS = [
    "project",
    "run",
    "tests",
    "before",
    "push",
    "because",
    "code",
    "file",
    "function",
    "call",
    "use",
    "when",
    "not",
    "from",
    "should",
    "must",
    "always",
    "never",
    "change",
    "add",
    "remove",
    "update",
    "check",
    "build",
    "install",
    "config",
    "setting",
    "default",
    "value",
    "error",
    "log",
    "test",
    "module",
    "package",
    "import",
    "path",
    "folder",
    "data",
    "database",
    "server",
    "client",
    "request",
    "response",
    "user",
    "session",
    "memory",
    "graph",
    "vector",
    "store",
    "read",
    "write",
    "load",
    "save",
    "start",
    "stop",
    "first",
    "then",
    "after",
    "each",
    "every",
    "one",
    "new",
    "old",
    "local",
    "remote",
    "branch",
    "commit",
    "merge",
    "review",
    "fix",
    "fail",
    "pass",
    "skip",
    "keep",
    "make",
    "sure",
    "need",
    "only",
]

_ORIGINAL_LESSONS = [
    "Run the tests before you push, because the server store fails on an old config.",
    "Keep the default value of the session setting, since every client reads it at start.",
    "Check the log of the graph store when a request fails after a merge of the branch.",
    "Never change the database path in a test module, because each test must use a new folder.",
    "Add the new module to the package import first, then update the config and run the build.",
    "Use the local vector store for tests, because the remote one needs a user and a server.",
    "Make sure the memory graph is saved before you stop the server, or the data is not kept.",
]


def _large_markdown_corpus(files: int = 120, words_per_file: int = 600) -> dict[str, str]:
    drawn = random.Random(2023)
    shared = [*_COMMON_WORDS, *(f"shared{number}" for number in range(400))]

    def word() -> str:
        kind = drawn.random()
        if kind < 0.40:
            return drawn.choice(_STOP_WORDS)
        if kind < 0.60:
            return drawn.choice(shared)
        return f"term{drawn.randrange(3000)}"

    corpus = {}
    for number in range(files):
        paragraphs = [
            " ".join(word() for _ in range(60)) + "." for _ in range(words_per_file // 60)
        ]
        corpus[f"pkg{number}/README.md"] = "\n\n".join(paragraphs)
    return corpus


def test_original_lessons_pass_the_copy_test_however_much_markdown_the_checkout_holds():
    corpus = _large_markdown_corpus()
    index = build_markdown_index(corpus)
    # The earlier measure, for comparison: the share of the lesson's neighbouring word
    # pairs the corpus holds. It rejected at 0.20, and every lesson is far above it.
    pairs = set()
    for text in corpus.values():
        words = lesson_gate.all_words(text)
        pairs.update(itertools.pairwise(words))
    for lesson in _ORIGINAL_LESSONS:
        words = lesson_gate.all_words(lesson)
        lesson_pairs = set(itertools.pairwise(words))
        assert len(lesson_pairs & pairs) / len(lesson_pairs) >= 0.20
        assert not is_copied(lesson, index), lesson


def test_copies_and_light_edits_are_caught_in_a_large_markdown_corpus():
    corpus = _large_markdown_corpus()
    index = build_markdown_index(corpus)
    for text in list(corpus.values())[:20]:
        sentence = text.split("\n\n")[3].rstrip(".")
        copied = " ".join(sentence.split()[5:30])
        edited = copied.split()
        edited[2::6] = ["really"] * len(edited[2::6])
        assert is_copied(copied, index)
        assert is_copied(" ".join(edited), index)


def test_named_things_sorts_files_code_names_phrases_and_the_rest():
    named = named_things(
        "Run `uv run pytest` with `ENV=test` before changing `send_batch` in queue.py "
        "or WrittenLesson, because MAX_BATCH_SIZE is read at import and `--strict` is set."
    )
    assert named.files == ("queue.py",)
    assert named.symbols == ("send_batch",)
    assert named.bare_symbols == ("WrittenLesson",)
    assert named.phrases == ("uv run pytest",)
    assert named.others == ("ENV=test", "--strict", "MAX_BATCH_SIZE")
    assert named_things("verify database credentials") == lesson_gate.NamedThings(
        (), (), (), (), ()
    )


def test_project_words_read_code_config_and_ci_files_but_no_markdown(tmp_path):
    (tmp_path / "queue.py").write_text("def send_batch(items):\n    return DEBUG\n")
    (tmp_path / "pyproject.toml").write_text("[tool.pytest.ini_options]\naddopts = '-q'\n")
    (tmp_path / "README.md").write_text("Call old_sender for every upload.\n")
    (tmp_path / ".env").write_text("SECRET_TOKEN=abc\n")
    (tmp_path / ".env.template").write_text("PORT=8000\n")
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / ".github" / "workflows" / "ci.yml").write_text("run: ruff check .\n")
    (tmp_path / ".venv" / "lib").mkdir(parents=True)
    (tmp_path / ".venv" / "lib" / "vendored.py").write_text("def vendored_helper(): ...\n")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "release.sh").write_text("make release\n")

    known, commands = project_words(tmp_path)

    assert {"send_batch", "DEBUG", "pytest", "PORT", "ruff", "make"} <= known
    # Markdown, the environment file and skipped folders are not read.
    assert not {"old_sender", "SECRET_TOKEN", "vendored_helper"} & known
    # Command words come from the files that say what the project runs.
    assert {"pytest", "ruff", "make"} <= commands
    assert "send_batch" not in commands and "PORT" not in commands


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
@pytest.mark.parametrize(
    "statement, reason",
    [
        # A tool and a short setting the project's own files write.
        ("Run `pytest` before pushing, because CI runs the same suite.", None),
        ("Leave `DEBUG` off in the server, because it logs every request body.", None),
        ("Import the logger from `cognee.shared.logging_utils`, because it is shared.", None),
        # A command: its first word is one the project's command files write.
        ("Run `uv run pytest` before pushing, because CI runs the same suite.", None),
        # A command the project never mentions still counts with a flag or a path.
        ("Run `bandit -r src` before a release, because it finds unsafe calls.", None),
        ("Run `sometool src/app` before a release, because it checks the routes.", None),
        # Plain words in backticks name nothing.
        (
            "Always `double check` the database credentials, because a typo fails late.",
            REASON_NAMES_NOTHING,
        ),
        # A function that was deleted: enola does not find it and no file writes it.
        ("Call `old_sender` once, because it retries on its own.", REASON_NAMES_NOTHING),
        # A CamelCase product name outside backticks is no code name.
        (
            "Open the pull request on GitHub first, because reviewers read it there.",
            REASON_NAMES_NOTHING,
        ),
    ],
)
async def test_a_name_counts_when_the_project_writes_it(monkeypatch, statement, reason):
    gate = _gate(
        monkeypatch,
        known_words={"pytest", "DEBUG", "uv", "cognee", "shared", "logging_utils", "GitHub"},
        command_words={"pytest", "uv"},
    )
    check = await gate.check_statement(statement, has_source=True)
    assert check.reason == reason
    assert check.stamps == []


@pytest.mark.asyncio
async def test_the_copy_test_does_not_apply_to_a_lesson_written_from_the_markdown(monkeypatch):
    gate = _gate(monkeypatch, known_words={"snake_case"})
    statement = "Keep Python names in `snake_case` and class names in `PascalCase`."
    assert is_copied(statement, gate.markdown_index)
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
async def test_no_gate_without_a_checkout_or_when_enola_cannot_read_it(monkeypatch, tmp_path):
    assert await lesson_gate.open_gate(None) is None

    async def unavailable(root):
        raise lesson_gate.enola_serve.EnolaUnavailableError("enola did not start")

    monkeypatch.setattr(lesson_gate.enola_serve, "local_file_paths_accepted", lambda: True)
    monkeypatch.setattr(lesson_gate.enola_serve, "ensure_index_current", unavailable)
    assert await lesson_gate.open_gate(str(tmp_path)) is None


@pytest.mark.asyncio
async def test_an_open_gate_waits_for_a_current_index_and_reads_the_checkout(monkeypatch, tmp_path):
    (tmp_path / "queue.py").write_text("def send_batch(items):\n    return items\n")
    (tmp_path / "README.md").write_text("Keep every upload in one batch of the queue.\n")
    waited_for = []

    async def current(root):
        waited_for.append(root)

    monkeypatch.setattr(lesson_gate.enola_serve, "local_file_paths_accepted", lambda: True)
    monkeypatch.setattr(lesson_gate.enola_serve, "get_cognee_internal_roots", lambda: ())
    monkeypatch.setattr(lesson_gate.enola_serve, "ensure_index_current", current)

    gate = await lesson_gate.open_gate(str(tmp_path))

    assert waited_for == [gate.root] and gate.root == tmp_path.resolve()
    assert "send_batch" in gate.known_words
    assert is_copied("Keep every upload in one batch of the queue.", gate.markdown_index)


@pytest.mark.asyncio
async def test_a_recorded_path_opens_the_gate_where_caller_paths_are_refused(monkeypatch, tmp_path):
    """The path of a ``code_repo`` row was checked when the repository was added."""

    async def current(root):
        return None

    monkeypatch.setattr(lesson_gate.enola_serve, "local_file_paths_accepted", lambda: False)
    monkeypatch.setattr(lesson_gate.enola_serve, "ensure_index_current", current)

    assert await lesson_gate.open_gate(str(tmp_path)) is None
    assert (await lesson_gate.open_gate(str(tmp_path), recorded=True)).root == tmp_path.resolve()


# -- The instruction files of a checkout -----------------------------------------------


def test_instruction_texts_are_the_agent_files_of_the_root_and_what_they_import(tmp_path):
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    (repo / "CLAUDE.md").write_text(
        "@AGENTS.md\n\nRead @docs/rules.md first, not `@docs/spans.md`.\n"
        "```\n@docs/blocks.md\n```\n@../outside.md @docs/missing.md\n",
        encoding="utf-8",
    )
    (repo / "AGENTS.md").write_text("Keep  names in\n`snake_case`.\n", encoding="utf-8")
    (repo / "docs" / "rules.md").write_text("Run `ruff` first. @more.md\n", encoding="utf-8")
    (repo / "docs" / "more.md").write_text("Sign off every commit.\n", encoding="utf-8")
    (repo / "docs" / "spans.md").write_text("Never read.\n", encoding="utf-8")
    (repo / "docs" / "blocks.md").write_text("Never read either.\n", encoding="utf-8")
    (repo / "README.md").write_text("A README is no instruction file.\n", encoding="utf-8")
    (tmp_path / "outside.md").write_text("Outside the checkout.\n", encoding="utf-8")
    (repo / "CLAUDE.local.md").symlink_to(tmp_path / "outside.md")

    texts = instruction_texts(repo)

    assert sorted(texts) == [
        (
            "@AGENTS.md Read @docs/rules.md first, not `@docs/spans.md`. "
            "``` @docs/blocks.md ``` @../outside.md @docs/missing.md"
        ),
        "Keep names in `snake_case`.",
        "Run `ruff` first. @more.md",
        "Sign off every commit.",
    ]


def test_a_statement_restates_the_instructions_only_word_for_word():
    texts = ["# Rules Keep names in `snake_case`. Sign off every commit."]

    assert restates_instructions("Keep names in `snake_case`.", texts)
    assert restates_instructions(" Keep names\n in  `snake_case`. Sign off every commit.", texts)
    assert not restates_instructions("Keep the names in `snake_case`.", texts)
    assert not restates_instructions("  ", texts)
    assert not restates_instructions("Keep names in `snake_case`.", [])


@pytest.mark.asyncio
async def test_the_gate_fails_the_passages_of_an_instruction_file_a_session_restated(monkeypatch):
    """With a checkout, none of the three measured passages is stored: two are not one
    sentence and the third is a copy. They are stored only on a run without a gate."""
    from cognee.tests.unit.modules.session_distillation.test_lessons_read import (
        AGENTS_MD,
        RESTATED,
    )

    gate = _gate(monkeypatch, markdown={"AGENTS.md": AGENTS_MD})

    reasons = [
        (await gate.check_statement(statement, has_source=True)).reason for statement in RESTATED
    ]

    assert reasons == [
        REASON_NOT_ONE_SENTENCE,
        REASON_NOT_ONE_SENTENCE,
        REASON_COPIED_FROM_MARKDOWN,
    ]
    assert all(is_copied(statement, gate.markdown_index) for statement in RESTATED)
