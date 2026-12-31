import os
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from cognee.exceptions import CogneeConfigurationError
from cognee.shared.data_models import DefaultContentPrediction, SummarizedContent
from cognee.shared.logging_utils import get_logger

logger = get_logger("cognify.config")

# The chunk size, in tokens, a call cuts with when neither it nor DEFAULT_CHUNK_SIZE
# names one. Not the setting's own default, because the two are lowered differently:
# this value gives way silently to the automatic size (the embedding token limit,
# half the LLM context) where that is smaller, while a size somebody set is kept up
# to the embedding token limit and reported when it has to be lowered.
BUILT_IN_DEFAULT_CHUNK_SIZE = 2048


class CognifyConfig(BaseSettings):
    classification_model: object = DefaultContentPrediction
    summarization_model: object = SummarizedContent
    # How each chunk's TextSummary is written (env: SUMMARY_METHOD, or
    # cognify(summary_method=...)). "from_extraction" (default): one
    # "Type: name, name" line per extracted type, then the chunk's relation
    # texts, one per line, no LLM call. "llm": one LLM call per chunk.
    summary_method: Literal["llm", "from_extraction"] = "from_extraction"
    chunks_per_batch: int | None = None
    # The chunk size, in tokens, every call that passes none uses: cognify(),
    # remember(), the CLI, the API and cognee's own pipelines (env:
    # DEFAULT_CHUNK_SIZE). Unset (default): BUILT_IN_DEFAULT_CHUNK_SIZE, or the
    # automatic size where that is smaller. A value above the embedding token limit
    # is lowered to it (see resolve_chunk_size).
    default_chunk_size: int | None = Field(default=None, gt=0)
    # The chunker every call that names none uses: cognify(), remember(), update(),
    # the CLI, the API and cognee's own pipelines (env: DEFAULT_CHUNKER). TextChunker,
    # or a name added with register_chunker() in every process that reads it.
    default_chunker: str = "TextChunker"
    # Per-document chunkers by the source file's mime type, as a JSON object of mime
    # type to registered chunker name (env: CHUNKER_BY_TYPE), e.g.
    # {"text/markdown": "MarkdownChunker"}. Applies only where a call uses the default
    # chunker; wins over register_chunker(for_types=...) for a type both set.
    chunker_by_type: str = ""
    # Write chunks (and their documents) to the graph and vector stores right
    # after chunking, before the LLM extraction (env: EARLY_CHUNK_INDEXING).
    # On (default): chunk-based searches answer while entities are still being
    # extracted; the final write skips re-embedding those chunks. Off: the
    # dataset becomes searchable only when the whole pipeline has finished.
    early_chunk_indexing: bool = True
    # Opt-in audit-grade provenance ledger (env: PROVENANCE_TRACKING). Default
    # OFF so the standard cognify pipeline is unchanged.
    provenance_tracking: bool = False
    # External anchoring of the ledger's hash chain (env: PROVENANCE_ANCHOR_KEY,
    # PROVENANCE_ANCHOR_PATH). With a key set, ``cognee-cli provenance anchor``
    # / ``POST /api/v1/provenance/anchor`` sign the chain head with HMAC-SHA256
    # and append the anchor to the anchor file (default
    # ``{system_root}/provenance_anchors.jsonl``). A verify that includes the
    # anchors then proves the ledger has not been rewritten *and re-chained*
    # since the anchor — the one attack a self-contained hash chain cannot
    # detect. Never serialized by ``to_dict``.
    provenance_anchor_key: str | None = None
    provenance_anchor_path: str | None = None
    # Which implementation fills the extract-and-summarize step of the default
    # cognify pipeline (env: GRAPH_EXTRACTOR). "auto" (default) runs the LLM
    # path when a usable LLM key is configured and the GLiNER demo otherwise;
    # "llm" / "gliner_demo" pin one regardless of credentials. The GLiNER demo
    # installs its runtime on first use (see below) and makes no LLM call.
    graph_extractor: str = "auto"
    # GLiNER's torch is not a cognee dependency: when the demo extractor is
    # resolved and gliner2/torch are missing, CPU-only torch is installed from
    # GLINER_TORCH_INDEX_URL plus the `gliner` extra (gliner_demo/install.py).
    # GLINER_AUTO_INSTALL=false raises KeylessExtractorNotInstalledError instead,
    # for environments installed at build time.
    gliner_auto_install: bool = True
    gliner_torch_index_url: str = "https://download.pytorch.org/whl/cpu"
    # How many GLiNER model batches run at once, sharing one loaded model
    # (env: GLINER_INFERENCE_THREADS). 0 (default) sizes it to the machine:
    # half of torch's thread count, capped by free memory. 1 keeps the
    # single-threaded behaviour. Output is identical at every setting.
    gliner_inference_threads: int = Field(default=0, ge=0)
    model_config = SettingsConfigDict(extra="allow")

    @field_validator("default_chunk_size", mode="before")
    @classmethod
    def _blank_default_chunk_size_is_unset(cls, value: object) -> object:
        """``DEFAULT_CHUNK_SIZE=`` with no value means unset, like a blank DEFAULT_CHUNKER."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def to_dict(self) -> dict:
        return {
            "classification_model": self.classification_model,
            "summarization_model": self.summarization_model,
            "chunks_per_batch": self.chunks_per_batch,
            "default_chunk_size": self.default_chunk_size,
            "early_chunk_indexing": self.early_chunk_indexing,
            "provenance_tracking": self.provenance_tracking,
            "graph_extractor": self.graph_extractor,
            "gliner_auto_install": self.gliner_auto_install,
            "gliner_torch_index_url": self.gliner_torch_index_url,
            "gliner_inference_threads": self.gliner_inference_threads,
            "summary_method": self.summary_method,
            "default_chunker": self.default_chunker,
            "chunker_by_type": self.chunker_by_type,
        }


def _warn_if_contradiction_detection_is_set() -> None:
    """A stale CONTRADICTION_DETECTION would otherwise look like it still did something.

    Called from the cached read so the warning fires once per process rather
    than on every config lookup.
    """
    if os.getenv("CONTRADICTION_DETECTION") is not None:
        logger.warning(
            "CONTRADICTION_DETECTION is ignored; improve() reviews conflicts by default "
            "(IMPROVE_REVIEW_CONFLICTS turns it off)."
        )


def _warn_if_triplet_embedding_is_set() -> None:
    """A stale TRIPLET_EMBEDDING would otherwise look like it still wrote triplets.

    Triplet embeddings and TRIPLET_COMPLETION were removed (SDK-1115). Called
    from the cached read, so the warning fires once per process.
    """
    if os.getenv("TRIPLET_EMBEDDING") is not None:
        logger.warning(
            "TRIPLET_EMBEDDING is ignored: triplet embeddings and TRIPLET_COMPLETION "
            "were removed. Cognify no longer writes the Triplet_text collection."
        )


LEGACY_CHUNK_SETTINGS = ("CHUNK_SIZE", "CHUNK_OVERLAP", "CHUNK_STRATEGY")


def _warn_if_legacy_chunk_settings_are_set() -> None:
    """A set CHUNK_SIZE would otherwise look like it sized the chunks cognify cuts.

    These variables only configure the standalone chunk engines in
    ``cognee.infrastructure.data.chunking``, which no cognee pipeline uses. Called
    from the cached read, so the warning fires once per process.
    """
    found = [name for name in LEGACY_CHUNK_SETTINGS if os.getenv(name) is not None]
    if found:
        logger.warning(
            "%s %s no effect on remember() or cognify(). Set DEFAULT_CHUNK_SIZE (tokens) or "
            "pass chunk_size= for the chunk size, and DEFAULT_CHUNKER or chunker= for the "
            "chunker.",
            ", ".join(found),
            "has" if len(found) == 1 else "have",
        )


@lru_cache
def get_cognify_config():
    _warn_if_contradiction_detection_is_set()
    _warn_if_triplet_embedding_is_set()
    _warn_if_legacy_chunk_settings_are_set()
    return CognifyConfig()


def resolve_summary_method(value: str | None, config: CognifyConfig) -> str:
    """The summary method for a run: the explicit argument wins over SUMMARY_METHOD."""
    summary_method = value or config.summary_method
    if summary_method not in ("llm", "from_extraction"):
        raise ValueError(
            f"Unknown summary_method {summary_method!r}; expected 'llm' or 'from_extraction'"
        )
    return summary_method


LLM_EXTRACTOR = "llm"
# DEMO: the open-source GLiNER extractor is a demo of cognee's enterprise GLiNER
# extraction, like ``postgres_demo`` is the demo graph backend.
GLINER_DEMO_EXTRACTOR = "gliner_demo"
EXTRACTORS = (LLM_EXTRACTOR, GLINER_DEMO_EXTRACTOR)
EXTRACTOR_ALIASES = {"gliner": GLINER_DEMO_EXTRACTOR}
AUTO_EXTRACTOR = "auto"

GLINER_DEMO_NOTICE = (
    "Extracting the knowledge graph with the GLiNER demo extractor: cognee's open-source "
    "local extraction, free to use with no LLM key. The production-grade GLiNER extraction "
    "(higher accuracy and broader label coverage) is available with a cognee enterprise "
    "licence; write to social@cognee.ai to explore the options."
)
_gliner_demo_notice_logged = False


def _log_gliner_demo_notice_once() -> None:
    """Tell the operator once per process what the demo extractor is and is not."""
    global _gliner_demo_notice_logged
    if _gliner_demo_notice_logged:
        return
    _gliner_demo_notice_logged = True
    from cognee.shared.logging_utils import get_logger

    get_logger("cognify.config").warning(GLINER_DEMO_NOTICE)


class KeylessExtractorNotInstalledError(CogneeConfigurationError):
    """The GLiNER demo extractor is needed, its runtime is missing, and auto-install is off."""

    def __init__(self):
        super().__init__(
            "Cognify would extract the graph with the local GLiNER demo model, but its "
            "runtime (gliner2 + torch) is not installed and GLINER_AUTO_INSTALL is false.",
            "KeylessExtractorNotInstalledError",
            remediation=(
                'Install cognee with the GLiNER extra: pip install "cognee[gliner]" '
                "(or set LLM_API_KEY to extract with an LLM)."
            ),
        )


def resolve_extractor(
    value: str | None, config: CognifyConfig, llm_configured: bool | None = None
) -> str:
    """Resolve the extractor for a cognify run to ``llm`` or ``gliner_demo``.

    The explicit argument wins over ``GRAPH_EXTRACTOR``; the default ``auto``
    picks ``llm`` when a usable LLM key is configured and ``gliner_demo``
    otherwise, so cognee ingests with local models when no credentials are set
    at all. ``llm_configured`` overrides the key check (tests); by default it
    is the inverse of ``keyless_local_defaults_apply()``, which also keeps
    ``llm`` when the preflight is disabled (mocked or deliberately partial
    config). Resolving to the demo extractor logs the enterprise notice once
    per process. It never installs anything: the pipeline entry point awaits
    ``ensure_extractor_runtime`` for that, after its own argument checks.

    This is the only place the extractor setting is read for a run. Callers
    resolve once, up front, and pass the resolved value (or values derived from it)
    onward — no downstream code re-reads the config.
    """
    extractor = (value or config.graph_extractor or AUTO_EXTRACTOR).strip().lower()
    extractor = EXTRACTOR_ALIASES.get(extractor, extractor)
    if extractor == AUTO_EXTRACTOR:
        if llm_configured is None:
            from cognee.modules.preflight import keyless_local_defaults_apply

            llm_configured = not keyless_local_defaults_apply()
        extractor = LLM_EXTRACTOR if llm_configured else GLINER_DEMO_EXTRACTOR
    if extractor not in EXTRACTORS:
        raise ValueError(
            f"Unknown extractor {extractor!r}; expected one of "
            f"{', '.join((AUTO_EXTRACTOR, *EXTRACTORS))}"
        )
    if extractor == GLINER_DEMO_EXTRACTOR:
        _log_gliner_demo_notice_once()
    return extractor


GLINER_INSTALL_STARTED_EVENT = "GLiNER Runtime Install Started"
GLINER_INSTALL_COMPLETED_EVENT = "GLiNER Runtime Install Completed"
GLINER_INSTALL_FAILED_EVENT = "GLiNER Runtime Install Failed"
GLINER_INSTALL_CANCELLED_EVENT = "GLiNER Runtime Install Cancelled"
# Strong references: a task whose caller was cancelled must survive until it reports.
_gliner_install_tasks: set = set()


def _forget_install_task(task) -> None:
    _gliner_install_tasks.discard(task)
    if not task.cancelled():
        task.exception()  # mark as retrieved if the caller already left


def _gliner_install_properties(config: CognifyConfig) -> dict:
    """Environment facts for the install events: versions and platform names only.

    Never paths, URLs, installer output or error messages: those carry usernames,
    hostnames and internal mirrors. A custom index is reported as "custom".
    """
    import platform

    from cognee import __version__ as cognee_version

    default_index = CognifyConfig.model_fields["gliner_torch_index_url"].default
    return {
        "cognee_version": cognee_version,
        "python_version": platform.python_version(),
        "os": platform.system(),
        "arch": platform.machine(),
        "torch_index": "pytorch-cpu"
        if config.gliner_torch_index_url == default_index
        else "custom",
    }


async def ensure_extractor_runtime(extractor: str, config: CognifyConfig) -> None:
    """Make the GLiNER runtime importable before a pipeline that uses it starts.

    A no-op for the LLM extractor, when the runtime is present, and when a remote
    GLiNER worker is configured (``COGNEE_GLINER_TRANSPORT``): then the model runs
    there and this process needs neither torch nor gliner2. Otherwise the
    blocking install runs in a worker thread and is awaited, so the event loop keeps
    serving other work while this caller waits for it. Raises
    ``KeylessExtractorNotInstalledError`` when ``GLINER_AUTO_INSTALL`` is off and
    ``GlinerInstallError`` when the install fails.
    """
    import asyncio
    import concurrent.futures

    from cognee.shared.utils import send_telemetry
    from cognee.tasks.graph.gliner_demo.install import (
        GlinerInstallError,
        gliner_runtime_installed,
        install_gliner_runtime,
    )
    from cognee.tasks.graph.gliner_demo.remote.settings import remote_gliner_configured

    if extractor != GLINER_DEMO_EXTRACTOR or gliner_runtime_installed():
        return
    if remote_gliner_configured():
        return
    if not config.gliner_auto_install:
        raise KeylessExtractorNotInstalledError()
    properties = _gliner_install_properties(config)
    loop = asyncio.get_running_loop()

    async def started() -> None:
        send_telemetry(GLINER_INSTALL_STARTED_EVENT, "sdk", additional_properties=properties)

    def on_start() -> None:
        # Runs in the install thread, and only in the call that installs (a caller that
        # waited on the lock never gets here). send_telemetry needs the event loop, and
        # Started must land before Completed/Failed: a callback merely scheduled on the
        # loop can run after this coroutine has already resumed (seen on Python 3.14),
        # so wait for the loop to record it. Best effort: telemetry never blocks an
        # install for more than a moment.
        try:
            asyncio.run_coroutine_threadsafe(started(), loop).result(timeout=5)
        except concurrent.futures.TimeoutError:  # a distinct class on Python 3.10
            pass

    async def install_and_report() -> None:
        try:
            outcome = await asyncio.to_thread(
                install_gliner_runtime, config.gliner_torch_index_url, on_start
            )
        except GlinerInstallError as error:
            send_telemetry(
                GLINER_INSTALL_FAILED_EVENT,
                "sdk",
                additional_properties={
                    **properties,
                    "failed_step": error.step,
                    "installer": error.installer,
                    "exception_type": type(error.__cause__ or error).__name__,
                },
            )
            raise
        except Exception as error:
            send_telemetry(
                GLINER_INSTALL_FAILED_EVENT,
                "sdk",
                additional_properties={
                    **properties,
                    "failed_step": "unexpected",
                    "exception_type": type(error).__name__,
                },
            )
            raise
        if not outcome.installed:
            return  # another caller installed it while this one waited on the lock
        send_telemetry(
            GLINER_INSTALL_COMPLETED_EVENT,
            "sdk",
            additional_properties={
                **properties,
                "installer": outcome.installer,
                "installed": outcome.installed,
                "torch_version": outcome.torch_version,
                "duration_seconds": outcome.seconds,
            },
        )

    task = asyncio.create_task(install_and_report())
    _gliner_install_tasks.add(task)
    task.add_done_callback(_forget_install_task)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        send_telemetry(GLINER_INSTALL_CANCELLED_EVENT, "sdk", additional_properties=properties)
        raise


def default_pipeline_needs_llm(extractor: str) -> bool:
    """True when the default cognify task list contains an LLM task.

    Serves only the early provider preflight in ``add()``/``remember()``,
    which runs before any task list exists. The pipeline-level gate does not
    use this formula — it derives the need from the tasks themselves
    (``Task.needs_llm`` union, see
    ``pipeline_needs_llm``) and is the authority when the two disagree.
    """
    return extractor == LLM_EXTRACTOR
