"""Request and report models of the memory-file import."""

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

LessonStatus = Literal["stored", "replaced", "relocated", "unchanged"]


class MemoryFile(BaseModel):
    """One memory file as the caller read it."""

    path: str = Field(description="Path relative to the repository root, e.g. `CLAUDE.md`.")
    content: str = Field(description="The file's text.")


class SourceReport(BaseModel):
    """One place a lesson's statement stands: the file, its 1-based inclusive line
    range and the headings above it."""

    file: str
    lines: tuple[int, int]
    section: list[str] = Field(default_factory=list)


class AnchorReport(BaseModel):
    """One anchor of a lesson and how it was found.

    ``kind`` is ``symbol``, ``module``, ``file`` or ``scope``. ``evidence`` is
    ``explicit_path``, ``explicit_symbol``, ``searched`` or ``scope``; ``matched`` the
    text that produced it. ``ambiguous`` marks a name several symbols carry, chosen by
    the model. ``stamp`` is ``stamped`` when the lesson's ``symbols`` hold a stamp of
    it, else ``none`` (a file, module or scope has no stamp).
    """

    kind: str
    name: str
    file: str
    evidence: str
    matched: str
    ambiguous: bool = False
    stamp: Literal["stamped", "none"] = "none"


class LessonReport(BaseModel):
    """One lesson of the import's files as it is stored after the import.

    ``status``: ``stored`` (new row), ``replaced`` (the same statement with another
    wording detail, context or anchoring basis: deleted and stored again), ``relocated``
    (only where it stands changed: the row's metadata was updated, nothing re-embedded)
    or ``unchanged``. ``symbols`` are the stamps, as the CODE ``locate`` operation
    takes them. ``unresolved`` are explicit references the code graph does not hold;
    ``ambiguous`` names several symbols carry of which none was chosen.
    """

    id: UUID
    status: LessonStatus
    lesson_type: str
    statement: str
    sources: list[SourceReport]
    files: list[str] = Field(default_factory=list)
    anchors: list[AnchorReport] = Field(default_factory=list)
    symbols: list[dict[str, Any]] = Field(default_factory=list)
    unresolved: list[dict[str, str]] = Field(default_factory=list)
    ambiguous: list[dict[str, Any]] = Field(default_factory=list)


class DroppedReport(BaseModel):
    """A block of a file that became no lesson. ``reason``: ``import``, ``link_only``,
    ``fragment``, ``code_block``, ``table`` (the split) or ``not_a_lesson`` (the model)."""

    lines: tuple[int, int]
    text: str
    reason: str


class RemovedReport(BaseModel):
    """A lesson the import deleted: its statement is in none of its files any more."""

    id: UUID
    statement: str
    sources: list[SourceReport]


class FileReport(BaseModel):
    """What the import did with one file.

    ``found`` counts the file's statements: ``stored + replaced + relocated + unchanged
    + duplicates`` plus the ``dropped`` entries with reason ``not_a_lesson``.
    ``duplicates`` are statements another statement of the import already says (the
    lesson lists both places). ``removed`` counts lessons that stood in this file
    before and no longer do. ``dropped`` also lists the blocks the split left out.
    """

    path: str
    found: int = 0
    stored: int = 0
    replaced: int = 0
    relocated: int = 0
    unchanged: int = 0
    duplicates: int = 0
    removed: int = 0
    dropped: list[DroppedReport] = Field(default_factory=list)


class ImportTotals(BaseModel):
    """Sums over the files, and over the lessons: ``lessons`` in the report,
    ``stamped_lessons`` with at least one stamp, ``stamps``, ``unresolved`` references,
    and ``removed`` lessons deleted from the dataset."""

    files: int = 0
    found: int = 0
    stored: int = 0
    replaced: int = 0
    relocated: int = 0
    unchanged: int = 0
    duplicates: int = 0
    dropped: int = 0
    removed: int = 0
    lessons: int = 0
    stamped_lessons: int = 0
    stamps: int = 0
    unresolved: int = 0


class MemoryFilesImportResult(BaseModel):
    """The report of one ``import_memory_files`` call.

    ``stamped`` is false when no code dataset was given: the lessons are stored without
    anchors or stamps. ``llm_enabled`` repeats the request; ``llm_calls`` is how many
    judge calls ran (0 when nothing new or changed needed judging).
    """

    dataset_id: UUID
    project_node_sets: list[str]
    code_dataset_id: UUID | None = None
    repo: str | None = None
    stamped: bool
    llm_enabled: bool
    llm_calls: int = 0
    files: list[FileReport]
    lessons: list[LessonReport]
    removed: list[RemovedReport] = Field(default_factory=list)
    totals: ImportTotals
