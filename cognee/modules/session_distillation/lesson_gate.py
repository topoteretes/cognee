"""The quality gate of coding lessons: what a lesson must meet to be stored or returned.

The gate has two parts. The first is plain code (``check_statement``): the lesson is
one sentence, does not start with a label such as "Solution:", has a recorded source,
is not copied from the project's Markdown files, and names at least one file,
function, command, test or setting. The second is judged by an LLM: the sentence is
an instruction and gives a reason or the situation it applies to. For a lesson of a
session the writer call judges it (``WrittenLesson.reason``); for a lesson that is
already written, ``judge_statement`` does.

The gate needs the checkout of the project: enola confirms the files and functions a
lesson names, and the Markdown files are read from the checkout. ``open_gate`` returns
None when enola cannot read the checkout, and the caller then runs without a gate.
"""

import asyncio
import re
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

from pydantic import BaseModel, Field

from cognee.infrastructure.llm.LLMGateway import LLMGateway
from cognee.infrastructure.llm.prompts import read_query_prompt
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

# A lesson is a copy when this share of its neighbouring word pairs is in the
# project's Markdown files. Measured on this repository's files: copied sentences
# scored 1.00, reworded ones 0.25 to 0.44, lessons learned elsewhere 0.00 to 0.12.
COPY_OVERLAP_LIMIT = 0.20

JUDGE_PROMPT_FILE = "coding/lesson_gate_judge_system.txt"
AGENT_FILE_NAMES = ("CLAUDE.md", "AGENTS.md")
MARKDOWN_SUFFIXES = (".md", ".markdown", ".mdx")

_CODE_SPAN_RE = re.compile(r"`([^`]+)`")
_SENTENCE_END_RE = re.compile(r"[.!?]+[\"')\]]*\s+(?=[A-Z\"'(\[`])")
_LABEL_RE = re.compile(r"^\s*[A-Z][A-Za-z]*:\s")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
_SETTING_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b|\b[A-Z][A-Z0-9_]*=\S+")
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


def word_pairs(text: str) -> set[tuple[str, str]]:
    """The neighbouring word pairs of a text, lower-cased, without punctuation."""
    words = _WORD_RE.findall(text.lower())
    return set(pairwise(words))


def copy_overlap(statement: str, markdown_pairs: frozenset) -> float:
    """The share of the statement's word pairs that the Markdown files also hold."""
    pairs = word_pairs(statement)
    return len(pairs & markdown_pairs) / len(pairs) if pairs else 0.0


@dataclass(frozen=True, slots=True)
class NamedThings:
    """What a statement names: ``files`` and ``symbols`` are checked with enola,
    ``others`` (commands, tests, settings, paths) are named by their form alone."""

    files: tuple[str, ...]
    symbols: tuple[str, ...]
    others: tuple[str, ...]


def named_things(statement: str) -> NamedThings:
    """The files, code names, commands, tests and settings a statement names."""
    files = mentioned_files(statement)
    symbols: list[str] = []
    others: list[str] = []
    for span in _CODE_SPAN_RE.findall(statement):
        span = span.strip()
        name = span.removesuffix("()")
        if span in files:
            continue
        if _SETTING_RE.fullmatch(span) or not _IDENTIFIER_RE.match(name):
            # A command, a test id, a setting, a flag or a folder.
            others.append(span)
        elif name not in symbols:
            symbols.append(name)
    outside_spans = _CODE_SPAN_RE.sub(" ", statement)
    for file in files:
        outside_spans = outside_spans.replace(file, " ")
    others.extend(_SETTING_RE.findall(outside_spans))
    for name in _BARE_SYMBOL_RE.findall(_SETTING_RE.sub(" ", outside_spans)):
        if name not in symbols:
            symbols.append(name)
    return NamedThings(tuple(files), tuple(symbols), tuple(others))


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
    from cognee.tasks.code_graph.code_repo import partition_repo_files

    _covered, documents, _skipped = partition_repo_files(checkout)
    return [
        path
        for path in documents
        if path.suffix.lower() in MARKDOWN_SUFFIXES
        and (path.name in AGENT_FILE_NAMES or path.stem.upper().startswith("README"))
    ]


def _read_markdown(checkout: Path) -> dict[str, str]:
    return {
        str(path.relative_to(checkout)): path.read_text(encoding="utf-8", errors="replace")
        for path in project_markdown_files(checkout)
    }


@dataclass(frozen=True, slots=True)
class LessonGate:
    """The gate of one run: a checkout enola can read, and the project's Markdown."""

    checkout: str
    markdown: dict[str, str]
    markdown_pairs: frozenset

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
        if not from_markdown and copy_overlap(statement, self.markdown_pairs) >= COPY_OVERLAP_LIMIT:
            return GateCheck(REASON_COPIED_FROM_MARKDOWN)
        named = named_things(statement)
        stamps = [
            *await stamp_symbols(self.checkout, list(named.symbols), list(named.files)),
            *await stamp_files(self.checkout, list(named.files)),
        ]
        # A file or function enola does not find is ignored; the lesson fails only
        # when nothing it names is left.
        if not stamps and not named.others:
            return GateCheck(REASON_NAMES_NOTHING)
        return GateCheck(None, stamps)


async def open_gate(checkout: str | None) -> LessonGate | None:
    """The gate for a checkout, or None when there is none or enola cannot read it.

    The first call for a checkout loads it into enola, which takes several seconds
    for a large repository.
    """
    if not checkout:
        return None
    try:
        answer = await enola_serve.call_tool(checkout, "snapshot_receipt", {})
    except enola_serve.EnolaUnavailableError as error:
        logger.info("Lesson gate is off, enola is not available for %s: %s", checkout, error)
        return None
    if answer["is_error"]:
        logger.info("Lesson gate is off, enola has no index of %s: %s", checkout, answer["text"])
        return None
    root = enola_serve.resolve_checkout_path(checkout)
    markdown = await asyncio.to_thread(_read_markdown, root)
    pairs = frozenset().union(*(word_pairs(text) for text in markdown.values()))
    return LessonGate(checkout=checkout, markdown=markdown, markdown_pairs=pairs)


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
