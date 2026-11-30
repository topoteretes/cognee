"""The one model step of the memory-file import: which offered candidates a statement
is about, what type of lesson it is, and whether it is a lesson at all.

Statements are judged in batches of ``JUDGE_STATEMENTS_PER_CALL``, one structured call
per batch. The answer is held to what was asked: a candidate id or an unknown name
that was not offered under that statement is discarded, a statement judged not about
the codebase keeps no judged anchor, and an answer that leaves a statement out fails the import
(``MemoryFileJudgementError``), before anything is written.

With the model off (``deterministic_lesson_type``) a statement is typed by its wording
and keeps only the anchors the research accepted.
"""

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field

from cognee.infrastructure.llm.LLMGateway import LLMGateway
from cognee.infrastructure.llm.prompts import read_query_prompt
from cognee.modules.session_distillation.models import LessonType
from cognee.shared.async_utils import gather_with_concurrency_limit

from .anchors import Candidate, StatementResearch
from .split import Statement

JUDGE_PROMPT_FILE = "coding/memory_file_judgement_system.txt"
JUDGE_STATEMENTS_PER_CALL = 20
JUDGE_CONCURRENCY = 5
# What the model is shown of a statement's context block and of a candidate's doc text.
MAX_JUDGE_CONTEXT_CHARS = 600
MAX_JUDGE_DOC_CHARS = 200

_EVIDENCE_LABELS = {
    "explicit_path": "ambiguous name",
    "explicit_symbol": "ambiguous name",
    "searched": "search",
    "scope": "section heading",
}

_PITFALL = re.compile(
    r"\b(beware|careful|gotcha|pitfall|watch out|breaks?|fails?|failing|flaky|hangs?|"
    r"crash(?:es)?|workaround|silently)\b",
    re.IGNORECASE,
)
_CONSTRAINT = re.compile(
    r"\b(must|never|always|do not|don't|cannot|can't|only|required?|forbidden|not allowed|"
    r"at most|at least|no more than)\b",
    re.IGNORECASE,
)
_LOCATION = re.compile(
    r"\b(lives? in|located|is in|are in|defined in|found (?:in|under)|kept (?:in|under)|"
    r"contains?|holds?)\b",
    re.IGNORECASE,
)


class MemoryFileJudgementError(RuntimeError):
    """The model's answer did not cover every statement it was asked about."""


class StatementJudgement(BaseModel):
    """The judgement of one numbered statement."""

    number: int = Field(description="The statement's number, as given.")
    usable: bool = Field(description="Whether the statement is a lesson at all.")
    about_codebase: bool = Field(description="Whether it is about this repository's code.")
    lesson_type: LessonType = "other"
    anchors: list[str] = Field(
        default_factory=list,
        description="Ids of the candidates offered under this statement that it is about.",
    )
    missing_names: list[str] = Field(
        default_factory=list,
        description="Of the UNKNOWN NAMES listed under this statement, those it uses as the "
        "name of code of this repository.",
    )


class MemoryFileJudgement(BaseModel):
    """One entry per statement of the batch."""

    statements: list[StatementJudgement] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Judged:
    """What the import keeps of a judgement: ``chosen`` are offered candidates only."""

    usable: bool
    about_codebase: bool | None  # None: not judged (the model step was off)
    lesson_type: LessonType
    chosen: list[Candidate]
    missing_names: tuple[str, ...] = ()


def deterministic_lesson_type(sentence: str, names_a_place: bool) -> LessonType:
    """A statement's type by its wording, for an import without the model.

    ``constraint`` when it says must, never, always, only, do not and the like;
    else ``pitfall`` when it speaks of something breaking, failing or a workaround;
    else ``location`` when it names a file, module or symbol of the graph
    (``names_a_place``) and says where something lives; else ``convention``, which is
    what a line of a memory file is when nothing says otherwise.
    """
    if _CONSTRAINT.search(sentence):
        return "constraint"
    if _PITFALL.search(sentence):
        return "pitfall"
    if names_a_place and _LOCATION.search(sentence):
        return "location"
    return "convention"


def _candidate_line(ref: str, candidate: Candidate) -> str:
    kind = f"{candidate.kind} {candidate.symbol_kind}" if candidate.symbol_kind else candidate.kind
    line = (
        f"  {ref} | {kind} | {candidate.name} | {candidate.file} | "
        f"found by: {_EVIDENCE_LABELS[candidate.evidence]}"
    )
    if candidate.doc:
        line += f" | doc: {' '.join(candidate.doc.split())[:MAX_JUDGE_DOC_CHARS]}"
    return line


def judge_input(batch: list[tuple[Statement, StatementResearch]], repo: str | None) -> str:
    """The text of one judge call: the numbered statements with their candidates."""
    blocks = [f"REPOSITORY: {repo}" if repo else "REPOSITORY: (no code graph was given)"]
    for number, (statement, research) in enumerate(batch, start=1):
        section = " > ".join(statement.section) or "(none)"
        lines = [
            f"[{number}] FILE: {statement.file} | SECTION: {section}",
            f"STATEMENT: {statement.sentence}",
        ]
        if statement.context:
            lines.append(f"CONTEXT:\n{statement.context[:MAX_JUDGE_CONTEXT_CHARS]}")
        if research.accepted:
            lines.append("ANCHORS: " + ", ".join(f"{c.name} ({c.kind})" for c in research.accepted))
        if research.unknown:
            lines.append("UNKNOWN NAMES: " + ", ".join(research.unknown))
        lines.append("CANDIDATES:" if research.offered else "CANDIDATES: (none)")
        lines.extend(
            _candidate_line(f"c{position}", candidate)
            for position, candidate in enumerate(research.offered, start=1)
        )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def validated(
    batch: list[tuple[Statement, StatementResearch]], answer: MemoryFileJudgement
) -> list[Judged]:
    """The answer held to the batch: one judgement per statement, offered candidates only."""
    by_number = {}
    for judgement in answer.statements:
        by_number.setdefault(judgement.number, judgement)
    judged = []
    for number, (statement, research) in enumerate(batch, start=1):
        judgement = by_number.get(number)
        if judgement is None:
            raise MemoryFileJudgementError(
                f"The model judged {len(by_number)} of {len(batch)} statements and left out "
                f"{statement.file}:{statement.lines[0]}; nothing was imported. Run the import again."
            )
        offered = {
            f"c{position}": candidate
            for position, candidate in enumerate(research.offered, start=1)
        }
        chosen = []
        if judgement.usable and judgement.about_codebase:
            for ref in dict.fromkeys(judgement.anchors):
                if ref in offered:
                    chosen.append(offered[ref])
        judged.append(
            Judged(
                usable=judgement.usable,
                about_codebase=judgement.about_codebase,
                lesson_type=judgement.lesson_type,
                chosen=chosen,
                missing_names=tuple(
                    name
                    for name in dict.fromkeys(judgement.missing_names)
                    if name in research.unknown
                ),
            )
        )
    return judged


async def judge_statements(
    items: list[tuple[Statement, StatementResearch]], repo: str | None
) -> tuple[list[Judged], int]:
    """Judge every item, in order; returns the judgements and the number of model calls."""
    system_prompt = read_query_prompt(JUDGE_PROMPT_FILE)
    if not system_prompt:
        raise FileNotFoundError(f"Memory-file judgement prompt not found: {JUDGE_PROMPT_FILE}")
    batches = [
        items[start : start + JUDGE_STATEMENTS_PER_CALL]
        for start in range(0, len(items), JUDGE_STATEMENTS_PER_CALL)
    ]

    async def judge(batch: list[tuple[Statement, StatementResearch]]) -> list[Judged]:
        answer = await LLMGateway.acreate_structured_output(
            text_input=judge_input(batch, repo),
            system_prompt=system_prompt,
            response_model=MemoryFileJudgement,
        )
        return validated(batch, answer)

    results = await gather_with_concurrency_limit(
        [lambda batch=batch: judge(batch) for batch in batches], JUDGE_CONCURRENCY
    )
    return [judged for batch in results for judged in batch], len(batches)
