"""Configuration owned by the improve loop itself (plan Part 5.9).

``ImproveConfig`` holds only the knobs the loop owns. Shared knobs stay with
their owners and are read where they live: ``caching`` / ``auto_feedback``
belong to the cache layer, ``default_feedback_influence`` and ``personalization_enabled`` to
``base_config``. Re-declaring one of those here is the drift this package
removes.

Environment variables (prefix ``IMPROVE_``)::

    IMPROVE_AUTO_ENABLED=true          # auto-improve after remember()
    IMPROVE_DEBOUNCE_ENTRIES=1         # run only after N new session entries
    IMPROVE_DEBOUNCE_SECONDS=0         # ... or after T seconds
    IMPROVE_STAGES_DISABLED=a,b        # csv of stage names to skip
    IMPROVE_FEEDBACK_ALPHA=0.1         # learning rate for feedback weights, (0, 1]
    IMPROVE_REVIEW_CONFLICTS=true      # review source facts and dated conflicts
    IMPROVE_REVIEW_INPUT_TOKENS=32000  # tokens one conflict-review call may send
    IMPROVE_REVIEW_EVIDENCE_ROWS_PER_BATCH=1000  # evidence rows one conflict review batch reads
    IMPROVE_REVIEW_CONCURRENT_BATCHES=1  # conflict review batches whose LLM calls wait together

    IMPROVE_GLOBAL_CONTEXT_INDEX=true  # build the global context index (dataset routing reads it)
    IMPROVE_INDEX_DOCUMENTS_PER_PAGE=50  # documents one read of the index build covers
    IMPROVE_INDEX_ROWS_PER_WRITE=100   # index nodes or routing rows one write of it holds
    IMPROVE_EFFECTIVE_DATE_KEY=effective_date  # document metadata source-date key
    IMPROVE_TRACE_WINDOW_STEPS=0       # agent trace steps per persisted document; 0 = all pending
    IMPROVE_TRACE_WINDOWS_PER_RUN=0    # max agent trace documents per run; 0 = drain
    IMPROVE_DISTILL_MAX_BATCHES_PER_RUN=0  # curator batches per distill run; 0 = uncapped
    DISTILLATION_MODE=coding           # unset (default) or ``coding``; no IMPROVE_ prefix
"""

from functools import lru_cache
from typing import Annotated, Any, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    with_config,
)
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from typing_extensions import TypedDict

from cognee.shared.distillation import DistillationMode, validate_distillation_mode
from cognee.shared.logging_utils import get_logger

from .constants import DEFAULT_FEEDBACK_ALPHA

logger = get_logger("improve")


_BatchSize = Annotated[int, Field(ge=1)]


@with_config(ConfigDict(extra="forbid", strict=True))
class ReviewConflictsConfig(TypedDict, total=False):
    """How much conflict review reads and runs at once, as ``improve(review_conflicts_config=...)``.

    A missing key takes its ``IMPROVE_REVIEW_*`` setting. The defaults are 1,000
    evidence rows per batch and one concurrent batch. Larger values are allowed.
    Each subject keeps all of its facts, even when it exceeds the batch size.
    """

    # Evidence rows the entities of one batch may be named by together, so about how
    # many facts one read holds. An entity named by more rows is a batch alone,
    # because a conflict is judged with all of its subject's facts in view. Larger
    # batches make fewer reads and put more subjects before the LLM at once.
    evidence_rows_per_batch: _BatchSize
    # Batches in flight at once: their reads and LLM calls wait together, their
    # writes stay one at a time, and a batch that shares a fact with an earlier one
    # still runs after it, so the result is that of 1. Each batch in flight holds
    # its own facts in memory.
    concurrent_batches: _BatchSize


_REVIEW_CONFLICTS_CONFIG = TypeAdapter(ReviewConflictsConfig)


def validate_review_conflicts_config(
    config: ReviewConflictsConfig | None,
) -> ReviewConflictsConfig:
    """The call's own options; an unknown key or a value that is not an int >= 1 raises."""
    return _REVIEW_CONFLICTS_CONFIG.validate_python({} if config is None else config)


class ReviewBatchOptions(BaseModel):
    """Batch size and concurrency fixed for a local review, including the run's defaults."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    evidence_rows_per_batch: _BatchSize
    concurrent_batches: _BatchSize


class ImproveConfig(BaseSettings):
    """Settings for the self-improvement loop (env prefix ``IMPROVE_``)."""

    auto_enabled: bool = True
    # The defaults for improve(review_conflicts=None) and
    # improve(build_global_context_index=None); an explicit argument wins.
    review_conflicts: bool = True
    # Tokens one conflict-review call may spend on its prompt: the system prompt, the
    # response schema and the subjects' sections. A model litellm lists a window for
    # lowers it to that window (``get_llm_input_ceiling``). A model litellm does not
    # list has only the completion ceiling standing in for a window, and a value the
    # deployment set itself is not lowered to that stand-in: it is the operator's
    # statement about the model they run, and it still applies to the whole prompt.
    # The default fits a fact-rich entity in one call; the 8_000 this replaced left a
    # model litellm does not list with ~2_000 usable tokens, so sections were
    # truncated and the answer still cited what the model had not seen.
    review_input_tokens: int = 32_000
    # On: the stage is LLM-free and watermark-gated, and dataset routing is
    # only as complete as this index. Off, routing still runs, but an
    # unindexed dataset is searched only when the routed ones retrieve
    # nothing (or when no dataset is indexed at all).
    global_context_index: bool = True
    # The index build reads and writes in steps. These are the defaults of
    # improve(global_context_index_config=...), described on GlobalContextIndexConfig.
    # The root written again after a document deletion uses them too.
    index_documents_per_page: int = Field(default=50, ge=1)
    index_rows_per_write: int = Field(default=100, ge=1)
    effective_date_key: str = "effective_date"
    # Conflict review reads, reviews and writes its entities in batches. These are the
    # defaults of improve(review_conflicts_config=...), described on
    # ReviewConflictsConfig: how large a batch is, and how many are in flight at once.
    review_evidence_rows_per_batch: int = Field(default=1_000, ge=1)
    review_concurrent_batches: int = Field(default=1, ge=1)
    # Debounce for automatic improves (plan item B6). The defaults mean "no
    # debounce": every trigger runs, exactly as today. With debounce_seconds
    # set and debounce_entries left at this default 1 — which fires on every
    # call — the entry trigger steps aside, so a seconds-only configuration
    # is time-only rather than a silent no-op (set entries >= 2 to combine).
    debounce_entries: int = 1
    debounce_seconds: float = 0.0
    # Stage names (see ``registry.DEFAULT_STAGES``) to skip with reason
    # ``disabled_by_config``. Read as a comma-separated string.
    stages_disabled: Annotated[list[str], NoDecode] = []
    feedback_alpha: float = DEFAULT_FEEDBACK_ALPHA
    # Agent trace persistence cognifies a session's whole pending backlog as one
    # document (chunking bounds the LLM calls, not the document). A value caps
    # the steps per document; the rest follows in later passes of the same run.
    trace_window_steps: int = 0
    # Windows one persist_agent_traces run may cognify. 0 (the default) drains
    # the backlog in one run; with a cap, the rest waits for the next improve().
    trace_windows_per_run: int = 0
    # Session distillation curates every new gated entry of a session per run.
    # A cap curates only the most relevant entries that fit in this many curator
    # batches and seals the rest uncurated; 0 means no cap.
    distill_max_batches_per_run: int = 0
    # ``coding`` switches agent-trace extraction and session distillation to the
    # coding-agent path (SDK-1335): nothing is extracted while traces arrive,
    # improve() extracts one unit of work at a time with tool inputs and the
    # final answer, and lessons are typed documents with a ``State-Key``. Unset,
    # every prompt, input and document is the one the default path has always
    # produced. Read from the bare ``DISTILLATION_MODE``, without the prefix.
    distillation_mode: Literal["", "coding"] = Field(
        default="",
        validation_alias=AliasChoices("DISTILLATION_MODE", "distillation_mode"),
    )

    model_config = SettingsConfigDict(env_prefix="IMPROVE_", extra="ignore")

    def review_batch_options(self, options: ReviewConflictsConfig) -> ReviewBatchOptions:
        """Fill missing keys of the validated overrides from this run's settings."""
        # Both the caller's overrides and the settings have already been validated.
        return ReviewBatchOptions.model_construct(
            evidence_rows_per_batch=options.get(
                "evidence_rows_per_batch", self.review_evidence_rows_per_batch
            ),
            concurrent_batches=options.get("concurrent_batches", self.review_concurrent_batches),
        )

    @property
    def coding_distillation(self) -> bool:
        return self.distillation_mode == "coding"

    @property
    def review_input_tokens_explicit(self) -> bool:
        """True when the deployment set IMPROVE_REVIEW_INPUT_TOKENS; False for the default.

        The default is a guess at a fact-rich call, so it stays below whatever ceiling
        the model implies. A value the deployment chose is a decision about its own
        model, and only a window litellm lists a measurement for may lower it.
        """
        return "review_input_tokens" in self.model_fields_set

    @field_validator("distillation_mode", mode="before")
    @classmethod
    def _normalize_mode(cls, value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip().lower()

    @field_validator("stages_disabled", mode="before")
    @classmethod
    def _parse_csv(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return [str(part).strip() for part in value if str(part).strip()]

    @field_validator("feedback_alpha")
    @classmethod
    def _alpha_in_unit_interval(cls, value: float) -> float:
        if value <= 0 or value > 1:
            raise ValueError("feedback_alpha must be in range (0, 1]")
        return value

    @field_validator("review_input_tokens")
    @classmethod
    def _review_input_tokens_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("review_input_tokens must be > 0")
        return value

    @field_validator("trace_window_steps")
    @classmethod
    def _window_steps_non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("trace_window_steps must be >= 0 (0 = all pending steps)")
        return value

    @field_validator("trace_windows_per_run")
    @classmethod
    def _windows_non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("trace_windows_per_run must be >= 0 (0 = drain the backlog)")
        return value

    @field_validator("debounce_entries")
    @classmethod
    def _entries_non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("debounce_entries must be >= 0")
        return value

    @field_validator("distill_max_batches_per_run")
    @classmethod
    def _cap_non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("distill_max_batches_per_run must be >= 0 (0 = uncapped)")
        return value

    @field_validator("debounce_seconds")
    @classmethod
    def _seconds_non_negative(cls, value: float) -> float:
        if value < 0:
            raise ValueError("debounce_seconds must be >= 0")
        return value


def coding_distillation_enabled(distillation_mode: DistillationMode | None = None) -> bool:
    """Use the caller's mode when supplied, otherwise the cached process default."""
    if distillation_mode is None:
        return get_improve_config().coding_distillation
    validate_distillation_mode(distillation_mode)
    return distillation_mode == "coding"


@lru_cache
def get_improve_config() -> ImproveConfig:
    """The env-built config, validated against the real stage registry.

    Stage names are checked HERE, not in ``ImproveConfig`` itself: the model
    must stay constructible with arbitrary names for non-default stage sets
    (tests, custom registries), but an env typo must fail at the first read
    with the valid names in the message — the API server touches this at
    startup so a bad ``IMPROVE_STAGES_DISABLED`` fails the boot, not every
    later request.
    """
    config = ImproveConfig()
    from .registry import DEFAULT_STAGES, REMOVED_STAGE_NAMES, validate_stages_disabled

    validate_stages_disabled(config.stages_disabled, DEFAULT_STAGES)
    # Warned here, behind the cache, so it fires once per process and not on
    # every improve() run, which re-validates.
    removed = sorted(set(config.stages_disabled) & REMOVED_STAGE_NAMES)
    if removed:
        logger.warning("IMPROVE_STAGES_DISABLED names removed stage(s) %s; ignoring them", removed)
    return config


@with_config(ConfigDict(extra="forbid", strict=True))
class GlobalContextIndexConfig(TypedDict, total=False):
    """How much one step of the index build holds, as ``improve(global_context_index_config=...)``.

    A key left out takes its ``IMPROVE_INDEX_*`` setting. Both trade memory for speed and
    neither changes the index that is stored.
    """

    # Documents one read covers: their chunks, the entities those mention and the edges
    # between them are in memory together. A document is never split, so one very large
    # document is still one page. Larger pages make fewer graph reads.
    documents_per_page: Annotated[int, Field(ge=1)]
    # Index nodes one write embeds and stores, and routing rows one step compares or
    # copies. A write holds the vector of every row it was given. Larger writes make
    # fewer store commits.
    rows_per_write: Annotated[int, Field(ge=1)]


_GLOBAL_CONTEXT_INDEX_CONFIG = TypeAdapter(GlobalContextIndexConfig)


def validate_global_context_index_config(
    config: GlobalContextIndexConfig | None,
) -> GlobalContextIndexConfig:
    """The call's own options; an unknown key or a value that is not an int >= 1 raises."""
    return _GLOBAL_CONTEXT_INDEX_CONFIG.validate_python({} if config is None else config)
