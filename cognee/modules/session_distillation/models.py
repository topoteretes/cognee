"""Data models and tunables for session distillation.

Distillation turns a finished session's distillable context entries into standalone lesson
documents in the knowledge graph. The flow:

    select -> batch (qa + candidates) -> curate per batch -> judge + write per lesson -> persist

Curator calls run in parallel by batch; judge/write calls run in parallel by lesson.
"""

from typing import Literal

from pydantic import BaseModel, Field, PrivateAttr

from cognee.infrastructure.session.session_context_models import GATE_CONFIDENCE

# -- Tunables ----------------------------------------------------------------

# Gate: a context entry is distillable when its NET helpfulness is
# non-negative and its confidence clears the threshold
# (``distill.is_entry_distillable``) — deliberately looser than the
# never-rated-harmful rule serving and preferences use
# (``is_context_entry_usable``). The threshold is the session layer's
# GATE_CONFIDENCE; the local name is kept for its importers.
MIN_GATE_CONFIDENCE = GATE_CONFIDENCE

# Batching: pack capped timeline blocks into coarse batches. Six worst-case QA
# blocks plus separators stays below the budget, so the batching logic can stay simple.
BATCH_CHAR_BUDGET = 16_000
CURATOR_BLOCKS_PER_BATCH = 6
# A run curates every new gated entry unless ``IMPROVE_DISTILL_MAX_BATCHES_PER_RUN``
# caps it; entries past a cap are sealed by the watermark, not carried over.
MAX_QA_QUESTION_CHARS = 1_200
MAX_QA_ANSWER_CHARS = 1_200
MAX_CANDIDATE_CHARS = 280
MAX_QA_FEEDBACK_CHARS = 200  # explicit feedback text appended to a QA block

# Bounded concurrency for the two parallel fan-outs.
CURATOR_CONCURRENCY = 5
WRITER_CONCURRENCY = 5

# Per-lesson search limits.
NOVELTY_LESSONS_PER_LESSON = 5  # similar previously-persisted lessons, for already_known
GLOSSARY_ENTITIES_PER_LESSON = 20  # existing entity names, for verbatim anchoring


# -- Curator output (one call per batch) -------------------------------------


class ProposedLesson(BaseModel):
    """One durable lesson the curator proposes from a session batch."""

    working_statement: str = Field(
        description="One standalone sentence capturing the durable learning."
    )
    member_entry_ids: list[str] = Field(
        default_factory=list,
        description="Ids of the candidate memories this lesson draws from (may be empty).",
    )


class CuratorBatchOutput(BaseModel):
    """Proposed lessons from one curator batch call."""

    lessons: list[ProposedLesson] = Field(default_factory=list)


# -- Coding distillation (DISTILLATION_MODE=coding, SDK-1335) ----------------
#
# Subclasses rather than optional fields on the base models: the base schema is
# what the default-mode LLM calls send, and it must not change with the mode.

LessonType = Literal["location", "pitfall", "convention", "constraint", "change", "state", "other"]
LESSON_TYPES = ("location", "pitfall", "convention", "constraint", "change", "state", "other")
TEST_BASELINE_STATE_KEY = "test-baseline"
FOOTPRINT_STATE_KEY_PREFIX = "footprint:"
PITFALL_STATE_KEY_PREFIX = "pitfall:"
# The writer's compact style, appended to its input in coding mode.
CODING_WRITER_STYLE_LINE = (
    "STYLE: compact — statement at most 25 words, one sentence (or 'problem → working form' "
    "for a pitfall), name the file/symbol/command, no explanation of how it was learned"
)
# The writer's style under the quality gate (``lesson_gate``).
GATE_WRITER_STYLE_LINE = (
    "STYLE: one sentence of at most 30 words, an instruction with its reason or the situation "
    "it applies to, name the file/symbol/command, no label at the start, no explanation of "
    "how it was learned"
)


class CodingProposedLesson(ProposedLesson):
    """A proposed lesson that may carry a state key (``test-baseline``, ``footprint:<feature>``)."""

    state_key: str = Field(
        default="",
        description=(
            "Only for a current-state lesson: 'test-baseline' or 'footprint:<feature>'. "
            "Empty otherwise."
        ),
    )


class CodingCuratorBatchOutput(BaseModel):
    """Proposed coding lessons from one curator batch call."""

    lessons: list[CodingProposedLesson] = Field(default_factory=list)


class DuplicateProposalGroups(BaseModel):
    """The proposals of one run that state the same fact, by their numbers in the input."""

    groups: list[list[int]] = Field(
        default_factory=list,
        description=(
            "Each group lists the numbers of lessons that are duplicates of each other "
            "(two or more). Lessons without a duplicate are left out."
        ),
    )


# -- Writer/rejecter output (one call per proposed lesson) -------------------


class WrittenLesson(BaseModel):
    """A per-lesson decision: accept (and write it) or reject (with a reason)."""

    accept: bool = Field(description="True to persist this lesson, False to drop it.")
    reason: Literal["already_known", "not_durable", "unsupported"] | None = Field(
        default=None,
        description="Why the lesson was rejected, when accept is False.",
    )
    statement: str = Field(
        default="",
        description="Standalone, entity-anchored prose for the lesson, when accepted.",
    )
    entities: list[str] = Field(
        default_factory=list,
        description="Glossary entity names used in the statement.",
    )
    why_learned: str = Field(
        default="",
        description="One sentence naming the situation it was learned in.",
    )


class CodingWrittenLesson(WrittenLesson):
    """A written coding lesson: typed, and keyed when it is a state or a pitfall.

    ``turn_context`` is the context JSON of the turn the lesson was learned in (the
    plugin's ``date``, ``end_commit``, ``branch``, ...) and ``qa_ids`` are the ids of
    all its turns, oldest first; both are attached after the writer call. Under the
    quality gate (``lesson_gate``) the first part's verdict is attached too:
    ``gate_reason`` when it failed, else ``stamps``. All are private attributes, so
    the LLM schema does not carry them.
    """

    _turn_context: dict = PrivateAttr(default_factory=dict)
    _qa_ids: list = PrivateAttr(default_factory=list)
    _gate_checked: bool = PrivateAttr(default=False)
    _gate_reason: str | None = PrivateAttr(default=None)
    _stamps: list = PrivateAttr(default_factory=list)

    @property
    def turn_context(self) -> dict:
        return self._turn_context

    @property
    def qa_ids(self) -> list[str]:
        return self._qa_ids

    @property
    def gate_checked(self) -> bool:
        return self._gate_checked

    @property
    def gate_reason(self) -> str | None:
        return self._gate_reason

    @property
    def stamps(self) -> list[dict]:
        return self._stamps

    def with_turn_context(
        self, context: dict, qa_ids: list[str] | None = None
    ) -> "CodingWrittenLesson":
        lesson = self.model_copy()
        lesson._turn_context = dict(context)
        lesson._qa_ids = list(qa_ids or [])
        return lesson

    def with_gate_check(self, reason: str | None, stamps: list[dict]) -> "CodingWrittenLesson":
        lesson = self.model_copy()
        lesson._gate_checked = True
        lesson._gate_reason = reason
        lesson._stamps = list(stamps)
        return lesson

    # The base reasons plus the two the second part of the quality gate judges; the
    # writer is told about them only by the gate's prompt.
    reason: (
        Literal[
            "already_known",
            "not_durable",
            "unsupported",
            "not_an_instruction",
            "no_reason_or_situation",
        ]
        | None
    ) = Field(
        default=None,
        description="Why the lesson was rejected, when accept is False.",
    )

    lesson_type: LessonType = Field(
        default="other",
        description=(
            "What the lesson is: location, pitfall, convention, constraint, change, state or other."
        ),
    )
    state_key: str = Field(
        default="",
        description=(
            "Only for lesson_type 'state': 'test-baseline' or 'footprint:<feature>'. "
            "Empty for every other type."
        ),
    )


# -- Result ------------------------------------------------------------------


class DistillationResult(BaseModel):
    """Outcome of one distill_session call."""

    session_id: str
    dataset_id: str | None = None
    status: Literal[
        "completed",
        "no_gated_entries",
        "no_new_entries",
        "no_proposed_lessons",
        "no_accepted_lessons",
    ]
    documents: list[str] = Field(default_factory=list)
    # New gated entries sealed without curation because the run was capped.
    uncurated_entries: int = 0
    # Coding mode: the lessons the run stored (``{"data_id", "statement",
    # "lesson_type"}``) and the ones it rejected (``{"statement", "reason"}``).
    stored: list[dict] = Field(default_factory=list)
    rejected: list[dict] = Field(default_factory=list)
