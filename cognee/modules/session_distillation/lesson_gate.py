"""The quality gate of coding lessons: what a lesson must meet to be stored or returned.

The gate has two parts. The first is plain code (``check_statement``): the lesson is
one sentence, does not start with a label such as "Solution:", has a recorded source,
is not copied from the project's Markdown files, and names at least one file,
function, command, test or setting. The second is judged by an LLM: the sentence is
an instruction and gives a reason or the situation it applies to. For a lesson of a
session the writer call judges it (``WrittenLesson.reason``); for a lesson that is
already written, ``judge_statement`` does.

The gate needs the checkout of the project. enola confirms the files and functions a
lesson names, the Markdown files are read from the checkout for the copy test, and
the words of its code, configuration and script files say which other names (a tool,
a setting) the project knows. ``open_gate`` returns None when enola cannot read the
checkout, and the caller then runs without a gate. Opening a gate reads the whole
checkout, so one run opens it once and uses it for every lesson.

One test needs neither enola nor an LLM, and the lessons request runs it on every
answer (``lessons.read_lessons``): whether a statement stands word for word in the
checkout's instruction files (``instruction_texts``, ``restates_instructions``). A
lesson stored on a run without a checkout was never put through the copy test above,
and an agent already has those files as its instructions.
"""

import asyncio
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from cognee.infrastructure.llm.LLMGateway import LLMGateway
from cognee.infrastructure.llm.prompts import read_query_prompt
from cognee.modules.retrieval.utils.stop_words import DEFAULT_STOP_WORDS
from cognee.shared.logging_utils import get_logger
from cognee.tasks.code_graph import enola_serve

from .lesson_stamps import stamp_files, stamp_symbols
from .lesson_store import mentioned_files

logger = get_logger("session_distillation.lesson_gate")

GATE_PASSED = "passed"
GATE_FAILED = "failed"
GATE_UNJUDGED = "unjudged"

REASON_NOT_ONE_SENTENCE = "not_one_sentence"
REASON_STARTS_WITH_LABEL = "starts_with_label"
REASON_NO_SOURCE = "no_source"
REASON_COPIED_FROM_MARKDOWN = "copied_from_markdown"
REASON_NAMES_NOTHING = "names_nothing"
REASON_NOT_AN_INSTRUCTION = "not_an_instruction"
REASON_NO_REASON_OR_SITUATION = "no_reason_or_situation"

# The copy test. A lesson is a copy when a stretch of one Markdown file holds this
# share of its words, by weight (``copy_window_score``), or when it repeats this many
# words in a row from one file. Measured on this repository (73 Markdown files): 15
# lessons learned elsewhere score 0.16 to 0.38, 60 of 60 sentences copied from a file
# are caught, and 55 of 60 with every fifth word replaced.
COPY_WINDOW_LIMIT = 0.60
COPY_QUOTE_WORDS = 7
# The stretch of a file a lesson is compared with is twice the lesson's own length in
# words, and at least this long.
MIN_COPY_WINDOW_WORDS = 10

JUDGE_PROMPT_FILE = "coding/lesson_gate_judge_system.txt"
AGENT_FILE_NAMES = ("CLAUDE.md", "AGENTS.md")
MARKDOWN_SUFFIXES = (".md", ".markdown", ".mdx")
# The files a coding agent loads as its instructions from the root of a checkout.
INSTRUCTION_FILES = ("CLAUDE.md", ".claude/CLAUDE.md", "CLAUDE.local.md", "AGENTS.md")

# The hidden folders and files whose words the gate still reads: CI files and the
# templates of the environment file. ``.env`` itself is never read.
CI_FOLDERS = frozenset({".github", ".circleci", ".gitlab"})
HIDDEN_PROJECT_FILES = frozenset({".gitlab-ci.yml", ".env.template", ".env.example"})
CONFIG_SUFFIXES = frozenset(
    {".toml", ".json", ".yaml", ".yml", ".cfg", ".ini", ".conf", ".mk", ".sh", ".bash", ".zsh"}
)
# The files that say which commands a project runs.
COMMAND_FILE_NAMES = frozenset({"pyproject.toml", "package.json", "Makefile", "makefile"})
SHELL_SUFFIXES = frozenset({".sh", ".bash", ".zsh"})

_CODE_SPAN_RE = re.compile(r"`([^`]+)`")
# An import in an instruction file: ``@AGENTS.md``. Code blocks and code spans hold none.
_IMPORT_RE = re.compile(r"(?:^|\s)@([^\s`]+)")
_CODE_RE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)
_SENTENCE_END_RE = re.compile(r"[.!?]+[\"')\]]*\s+(?=[A-Z\"'(\[`])")
_LABEL_RE = re.compile(r"^\s*[A-Z][A-Za-z]*:\s")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_NAME_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PARAGRAPH_BREAK_RE = re.compile(r"\n\s*\n")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
_SETTING_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b|\b[A-Z][A-Z0-9_]*=\S+")
_FLAG_RE = re.compile(r"(?:^|\s)--?[A-Za-z]")
# Code-like words outside code spans: snake_case, CamelCase and a call such as run().
_BARE_SYMBOL_RE = re.compile(
    r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b"
    r"|\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+\b"
    r"|\b[A-Za-z_][A-Za-z0-9_.]*(?=\(\))"
)


# -- Plain-code tests ----------------------------------------------------------------


def is_one_sentence(statement: str) -> bool:
    """Whether the statement is one sentence; code spans and file names do not end one."""
    text = _CODE_SPAN_RE.sub("code", statement)
    for file in mentioned_files(text):
        text = text.replace(file, "file")
    return not _SENTENCE_END_RE.search(text.strip())


def starts_with_label(statement: str) -> bool:
    """Whether the statement opens with one capitalised word and a colon ("Solution:")."""
    return bool(_LABEL_RE.match(statement))


def all_words(text: str) -> list[str]:
    """The words of a text in order, lower-cased, without punctuation."""
    return _WORD_RE.findall(text.lower())


def content_words(text: str) -> list[str]:
    """``all_words`` without the stop words, which every text shares."""
    return [word for word in all_words(text) if word not in DEFAULT_STOP_WORDS]


@dataclass(frozen=True, slots=True)
class MarkdownIndex:
    """What the copy test needs of the project's Markdown files.

    ``positions`` holds, for each content word, where it stands: ``(file number,
    position among the file's content words)``. ``weights`` is the weight of each
    word, lower the more paragraphs hold it, so a word that is everywhere (the
    project's name) counts little; ``unknown_weight`` is the weight of a word no file
    holds. ``quotes`` are the runs of ``COPY_QUOTE_WORDS`` words of every file.
    """

    positions: dict[str, list[tuple[int, int]]]
    weights: dict[str, float]
    unknown_weight: float
    quotes: frozenset[str]


def build_markdown_index(markdown: dict[str, str]) -> MarkdownIndex:
    """The index of the Markdown files (path to text) for the copy test."""
    positions: dict[str, list[tuple[int, int]]] = {}
    quotes: set[str] = set()
    paragraphs_with: Counter[str] = Counter()
    paragraph_count = 0
    for file_number, text in enumerate(markdown.values()):
        for position, word in enumerate(content_words(text)):
            positions.setdefault(word, []).append((file_number, position))
        words = all_words(text)
        for start in range(len(words) - COPY_QUOTE_WORDS + 1):
            quotes.add(" ".join(words[start : start + COPY_QUOTE_WORDS]))
        for paragraph in _PARAGRAPH_BREAK_RE.split(text):
            paragraph_words = set(content_words(paragraph))
            if paragraph_words:
                paragraph_count += 1
                paragraphs_with.update(paragraph_words)
    return MarkdownIndex(
        positions=positions,
        weights={
            word: math.log((paragraph_count + 1) / (count + 1)) + 1
            for word, count in paragraphs_with.items()
        },
        unknown_weight=math.log(paragraph_count + 1) + 1,
        quotes=frozenset(quotes),
    )


def copy_window_score(statement: str, index: MarkdownIndex) -> float:
    """How much of the statement one stretch of a Markdown file holds, from 0 to 1.

    The stretch is twice as long as the statement (at least
    ``MIN_COPY_WINDOW_WORDS`` words). The score is the weight of the statement's
    words the best stretch holds, divided by the weight of all its words.
    """
    words = content_words(statement)
    distinct = set(words)
    if not distinct:
        return 0.0
    weight = {word: index.weights.get(word, index.unknown_weight) for word in distinct}
    window = max(MIN_COPY_WINDOW_WORDS, 2 * len(words))
    hits = sorted(
        (file_number, position, word)
        for word in distinct
        for file_number, position in index.positions.get(word, ())
    )
    best = 0.0
    held: Counter[str] = Counter()
    held_weight = 0.0
    start = 0
    for file_number, position, word in hits:
        # Drop the hits that are in another file or too far back for this stretch.
        while hits[start][0] != file_number or position - hits[start][1] >= window:
            dropped = hits[start][2]
            held[dropped] -= 1
            if not held[dropped]:
                held_weight -= weight[dropped]
            start += 1
        if not held[word]:
            held_weight += weight[word]
        held[word] += 1
        best = max(best, held_weight)
    return best / sum(weight.values())


def has_long_quote(statement: str, index: MarkdownIndex) -> bool:
    """Whether the statement repeats ``COPY_QUOTE_WORDS`` words in a row from one
    Markdown file. Code spans are left out: a lesson may name a long command."""
    for prose in _CODE_SPAN_RE.split(statement)[::2]:
        words = all_words(prose)
        for start in range(len(words) - COPY_QUOTE_WORDS + 1):
            if " ".join(words[start : start + COPY_QUOTE_WORDS]) in index.quotes:
                return True
    return False


def is_copied(statement: str, index: MarkdownIndex) -> bool:
    """The copy test: either of its two measures marks the statement as a copy."""
    return has_long_quote(statement, index) or (
        copy_window_score(statement, index) >= COPY_WINDOW_LIMIT
    )


def instruction_texts(root: Path) -> list[str]:
    """The text of the files a coding agent loads as the instructions of a checkout.

    ``INSTRUCTION_FILES`` of the checkout's root and the files they import
    (``@AGENTS.md``, also from an imported file; a relative path counts from the
    importing file), each with its whitespace collapsed. Only files inside the
    checkout are read, so an import or a symlink that leaves it holds nothing, and
    neither does a file that cannot be read. Reads files: call it off the event loop.
    """
    root = Path(os.path.realpath(root))
    waiting = [root / name for name in INSTRUCTION_FILES]
    seen: set[Path] = set()
    texts: list[str] = []
    while waiting:
        path = Path(os.path.realpath(waiting.pop()))
        if path in seen or not path.is_relative_to(root):
            continue
        seen.add(path)
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        texts.append(" ".join(text.split()))
        for target in _IMPORT_RE.findall(_CODE_RE.sub(" ", text)):
            waiting.append(path.parent / target.rstrip(".,;:!?)"))
    return texts


def restates_instructions(statement: str, texts: list[str]) -> bool:
    """Whether one of the instruction texts (``instruction_texts``) holds the
    statement word for word, whitespace aside."""
    statement = " ".join(statement.split())
    return bool(statement) and any(statement in text for text in texts)


@dataclass(frozen=True, slots=True)
class NamedThings:
    """What a statement names.

    ``files``, ``symbols`` and ``bare_symbols`` are looked up with enola. ``symbols``
    are the names in code spans and ``bare_symbols`` the code-like words outside
    them. ``phrases`` are the code spans with a space (a command with arguments, or
    plain words in backticks). ``others`` are named by their form alone: a setting,
    a flag, a path or a test id.
    """

    files: tuple[str, ...]
    symbols: tuple[str, ...]
    bare_symbols: tuple[str, ...]
    phrases: tuple[str, ...]
    others: tuple[str, ...]


def named_things(statement: str) -> NamedThings:
    """The files, code names, commands, tests and settings a statement names."""
    files = mentioned_files(statement)
    symbols: list[str] = []
    phrases: list[str] = []
    others: list[str] = []
    for span in _CODE_SPAN_RE.findall(statement):
        span = span.strip()
        name = span.removesuffix("()")
        if span in files:
            continue
        if _SETTING_RE.fullmatch(span):
            others.append(span)
        elif " " in span:
            phrases.append(span)
        elif not _IDENTIFIER_RE.match(name):
            # A test id, a flag or a folder.
            others.append(span)
        elif name not in symbols:
            symbols.append(name)
    outside_spans = _CODE_SPAN_RE.sub(" ", statement)
    for file in files:
        outside_spans = outside_spans.replace(file, " ")
    others.extend(_SETTING_RE.findall(outside_spans))
    bare_symbols: list[str] = []
    for name in _BARE_SYMBOL_RE.findall(_SETTING_RE.sub(" ", outside_spans)):
        if name not in symbols and name not in bare_symbols:
            bare_symbols.append(name)
    return NamedThings(
        tuple(files), tuple(symbols), tuple(bare_symbols), tuple(phrases), tuple(others)
    )


# -- The gate of one run --------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GateCheck:
    """The first part's verdict on one statement: ``reason`` is None when it passed,
    and ``stamps`` are the stamps of the files and functions enola found."""

    reason: str | None
    stamps: list[dict] = field(default_factory=list)


def project_markdown_files(checkout: Path) -> list[Path]:
    """The Markdown files of a project that hold its written guidance: ``CLAUDE.md``,
    ``AGENTS.md`` and every README, at any depth, in path order."""
    from cognee.tasks.code_graph.code_repo import walk_repo_files

    files, _skipped = walk_repo_files(checkout)
    return [
        path
        for path in files
        if path.suffix.lower() in MARKDOWN_SUFFIXES
        and (path.name in AGENT_FILE_NAMES or path.stem.upper().startswith("README"))
    ]


def read_markdown(checkout: Path, files: list[Path]) -> dict[str, str]:
    """The text of each file by its path inside the checkout."""
    return {
        str(path.relative_to(checkout)): path.read_text(encoding="utf-8", errors="replace")
        for path in files
    }


def _is_command_file(path: Path, checkout: Path) -> bool:
    return (
        path.name in COMMAND_FILE_NAMES
        or path.name.startswith("Dockerfile")
        or path.name == ".gitlab-ci.yml"
        or path.suffix in SHELL_SUFFIXES
        or path.relative_to(checkout).parts[0] in CI_FOLDERS
    )


def project_words(checkout: Path) -> tuple[frozenset[str], frozenset[str]]:
    """The names the project itself writes, as ``(known words, command words)``.

    The known words are every word of the checkout's code, configuration, script and
    CI files; Markdown is left out, because a name that only a README still mentions
    is not in the project any more. The command words are the words of the files
    that say which commands the project runs: ``pyproject.toml``, ``package.json``,
    ``Makefile``, Dockerfiles, shell scripts and CI files.
    """
    from cognee.infrastructure.loaders.core.code_loader import SUPPORTED_CODE_EXTENSIONS
    from cognee.tasks.code_graph.code_repo import PROJECT_MANIFEST_FILES, walk_repo_files

    files, _skipped = walk_repo_files(checkout, CI_FOLDERS | HIDDEN_PROJECT_FILES)
    known: set[str] = set()
    commands: set[str] = set()
    for path in files:
        is_command_file = _is_command_file(path, checkout)
        if not (
            is_command_file
            or path.suffix.lstrip(".").lower() in SUPPORTED_CODE_EXTENSIONS
            or path.suffix.lower() in CONFIG_SUFFIXES
            or path.name in PROJECT_MANIFEST_FILES
            or path.name in HIDDEN_PROJECT_FILES
        ):
            continue
        words = set(_NAME_WORD_RE.findall(path.read_text(encoding="utf-8", errors="ignore")))
        known |= words
        if is_command_file:
            commands |= words
    return frozenset(known), frozenset(commands)


@dataclass(frozen=True, slots=True)
class LessonGate:
    """The gate of one run: a checkout enola can read, the index of the project's
    Markdown files and the names the project writes (``project_words``)."""

    root: Path
    markdown_index: MarkdownIndex
    known_words: frozenset[str]
    command_words: frozenset[str]

    def knows_name(self, name: str) -> bool:
        """Whether every part of a name enola did not find is a word of the project."""
        return all(part in self.known_words for part in name.split("."))

    def is_command(self, phrase: str) -> bool:
        """Whether a code span with spaces is a command: its first word is one the
        project's command files write, or it holds a flag or a path."""
        first_word = _NAME_WORD_RE.match(phrase.split()[0])
        return (
            (first_word is not None and first_word.group() in self.command_words)
            or bool(_FLAG_RE.search(phrase))
            or "/" in phrase
            or bool(mentioned_files(phrase))
        )

    async def check_statement(
        self, statement: str, *, has_source: bool, from_markdown: bool = False
    ) -> GateCheck:
        """The first part of the gate for one statement.

        ``from_markdown`` is for a lesson written from the Markdown files themselves
        (a first lesson): the copy test does not apply to it.
        """
        if not is_one_sentence(statement):
            return GateCheck(REASON_NOT_ONE_SENTENCE)
        if starts_with_label(statement):
            return GateCheck(REASON_STARTS_WITH_LABEL)
        if not has_source:
            return GateCheck(REASON_NO_SOURCE)
        if not from_markdown and is_copied(statement, self.markdown_index):
            return GateCheck(REASON_COPIED_FROM_MARKDOWN)
        named = named_things(statement)
        files = list(named.files)
        stamps = [
            *await stamp_symbols(self.root, [*named.symbols, *named.bare_symbols], files),
            *await stamp_files(self.root, files),
        ]
        # A file or function enola does not find gets no stamp. The lesson still
        # names something when a name in backticks is a word of the project (a tool,
        # a setting), or a phrase in backticks is a command.
        if (
            stamps
            or named.others
            or any(self.knows_name(name) for name in named.symbols)
            or any(self.is_command(phrase) for phrase in named.phrases)
        ):
            return GateCheck(None, stamps)
        return GateCheck(REASON_NAMES_NOTHING)


def read_gate(root: Path) -> LessonGate:
    """The gate of a checkout enola can read. Reads the checkout's files."""
    markdown = read_markdown(root, project_markdown_files(root))
    known_words, command_words = project_words(root)
    return LessonGate(
        root=root,
        markdown_index=build_markdown_index(markdown),
        known_words=known_words,
        command_words=command_words,
    )


async def open_gate(checkout: str | None, *, recorded: bool = False) -> LessonGate | None:
    """The gate for a checkout, or None when there is none or enola cannot read it.

    ``checkout`` is a path a caller named, and the server must accept it
    (``enola_serve.resolve_checkout_path``). ``recorded`` is for a path cognee
    recorded itself, the ``code_repo`` row of a repository that was added
    (``enola_serve.recorded_checkout_path``); never set it for a path from a request.

    The first call for a checkout loads it into enola, which takes several seconds
    for a large repository. Every call waits until enola's index is built from the
    files as the call finds them, so a function added a moment ago is known to the gate.
    """
    if not checkout:
        return None
    try:
        root = (
            enola_serve.recorded_checkout_path(checkout)
            if recorded
            else enola_serve.resolve_checkout_path(checkout)
        )
        await enola_serve.ensure_index_current(root)
    except enola_serve.EnolaUnavailableError as error:
        logger.info("Lesson gate is off, enola is not available for %s: %s", checkout, error)
        return None
    return await asyncio.to_thread(read_gate, root)


# -- Second part, for a lesson that is already written --------------------------------


class GateJudgement(BaseModel):
    """The second part's verdict on one written statement."""

    is_instruction: bool = Field(
        description="True when the sentence tells the reader what to do or not to do."
    )
    has_reason_or_situation: bool = Field(
        description=(
            "True when the sentence gives a reason for the instruction or the "
            "situation it applies to."
        )
    )


async def judge_statement(statement: str) -> str | None:
    """The second part of the gate for one written statement: None when it passed,
    else the reason. Raises when the LLM call fails."""
    judgement = await LLMGateway.acreate_structured_output(
        text_input=statement,
        system_prompt=read_query_prompt(JUDGE_PROMPT_FILE),
        response_model=GateJudgement,
    )
    if not judgement.is_instruction:
        return REASON_NOT_AN_INSTRUCTION
    if not judgement.has_reason_or_situation:
        return REASON_NO_REASON_OR_SITUATION
    return None
