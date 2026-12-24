import asyncio
import hashlib
import os
import time
import warnings
from contextlib import nullcontext
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any, Literal, Union
from uuid import UUID

from fastapi import UploadFile

try:
    from typing import Unpack
except ImportError:
    from typing_extensions import Unpack

from typing_extensions import TypedDict

if TYPE_CHECKING:
    from cognee.modules.cognify.estimator import DryRunEstimate
    from cognee.modules.data.models import Dataset
    from cognee.modules.improve import ImproveResult
    from cognee.modules.migration.receipt import ImportReceipt
    from cognee.tasks.presort.models import PresortReport

from cognee.infrastructure.background_tasks import register_background_task
from cognee.memory import (
    FeedbackEntry,
    MemoryEntry,
    QAEntry,
    SkillRunEntry,
    TraceEntry,
)
from cognee.memory.entries import MEMORY_ENTRY_TYPES
from cognee.modules.migration.sources.base import MemorySource
from cognee.modules.observability import (
    COGNEE_DATA_ITEM_COUNT,
    COGNEE_DATA_SIZE_BYTES,
    COGNEE_DATASET_NAME,
    COGNEE_OPERATION_MODE,
    COGNEE_SESSION_ID,
    OtelStatusCode,
    new_span,
)
from cognee.modules.operations import record_operation
from cognee.modules.pipelines.exceptions import AfterRunHookError
from cognee.modules.pipelines.layers.resolve_authorized_user_dataset import (
    resolve_authorized_user_dataset,
)
from cognee.modules.pipelines.layers.resolve_authorized_user_datasets import (
    resolve_authorized_user_datasets,
)
from cognee.modules.pipelines.operations.reserve_pipeline_run import (
    ReservedPipelineRun,
    fail_unstarted_runs,
    reserve_pipeline_run,
)
from cognee.modules.pipelines.utils import iter_ingestion_entries
from cognee.shared.distillation import DistillationMode, validate_distillation_mode
from cognee.shared.logging_utils import get_logger
from cognee.shared.pipeline_names import ADD_PIPELINE_NAME, COGNIFY_PIPELINE_NAME
from cognee.shared.session_id import normalize_session_id
from cognee.tasks.code_graph.config import (
    CodeGraphConfig,
    add_codegraph_options,
    apply_branch_argument,
    cognify_codegraph_options,
    validate_codegraph_config,
)
from cognee.tasks.ingestion.data_item import DataItem
from cognee.tasks.ingestion.save_data_item_to_storage import (
    local_file_paths_accepted,
    require_server_path_access,
)
from cognee.tasks.ingestion.screen_server_paths import screen_server_paths

logger = get_logger("remember")

# Strong refs for fire-and-forget background remember tasks. The event loop only
# keeps a weak reference to a task, and the API router drops the RememberResult
# (the sole other holder of the task) after serializing it — without anchoring
# here the gc can collect an in-flight task before it completes, silently
# aborting the background add+cognify run or session bridge (#4312). Tasks
# remove themselves on done.
_BACKGROUND_REMEMBER_TASKS: set[asyncio.Task] = set()


def _anchor_background_task(task: asyncio.Task) -> asyncio.Task:
    """Anchor a background task here and in the process-wide registry.

    The module-level set keeps the task alive (#4312); the registry in
    ``cognee.infrastructure.background_tasks`` is what
    ``cognee.wait_for_background_tasks()`` and the API shutdown drain await.
    """
    _BACKGROUND_REMEMBER_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_REMEMBER_TASKS.discard)
    return register_background_task(task)


def _improve_error_text(improve_result: "ImproveResult") -> str | None:
    """Summarise what went wrong inside a finished ``ImproveResult``, if anything.

    A fatal-stage error is carried on ``result.error``; a non-fatal stage
    failure lives on that stage only. Either way the remember itself
    succeeded, so the text goes to ``RememberResult.improve_error`` and never
    flips the remember's status.
    """
    if improve_result is None:
        return None
    if getattr(improve_result, "error", None):
        return str(improve_result.error)
    errored = [
        f"{stage.stage}: {stage.error or 'errored'}"
        for stage in getattr(improve_result, "stages", []) or []
        if getattr(stage, "status", None) == "errored"
    ]
    return "; ".join(errored) if errored else None


async def _auto_improve_gate(
    self_improvement: bool,
    user,
    dataset_id,
    session_id: str | None = None,
    session_ids: list[str] | None = None,
) -> tuple[bool, str | None]:
    """Whether the automatic improve runs, and why the host skipped it if it did.

    IMPROVE_AUTO_ENABLED=false is the kill switch for automatic improves on
    every path; an explicit self_improvement=True does not override it.
    Fail-open on a bad IMPROVE_* value: this reads ImproveConfig, whose
    validation raises on e.g. IMPROVE_FEEDBACK_ALPHA=0 — an improve-only knob
    must never block ingestion, so the automatic improve is skipped instead.
    Explicit improve() calls stay fail-loud on the same error.
    """
    from cognee.api.v1.remember.auto_improve_debounce import auto_improve_enabled

    try:
        auto_improve = bool(self_improvement) and auto_improve_enabled()
    except Exception as config_error:
        logger.warning(
            "remember: invalid IMPROVE_* configuration, skipping automatic improve "
            "(ingestion continues): %s",
            config_error,
            exc_info=True,
        )
        auto_improve = False
    if self_improvement and not auto_improve:
        logger.debug("remember: automatic improve disabled or unavailable")
    if not auto_improve:
        return False, None

    # Host admission: the application embedding cognee may decline the
    # automatic improve before it starts (a tenant with no LLM budget left
    # would only fail at the first LLM call). The data is stored either way;
    # the reason is reported on the result. The helper is fail-open and never
    # raises.
    from cognee.modules.improve.admission import auto_improve_skip_reason

    skipped = await auto_improve_skip_reason(
        user=user,
        dataset_id=dataset_id,
        session_id=session_id,
        session_ids=[session_id] if session_id else list(session_ids or []),
    )
    if skipped:
        logger.info("remember: automatic improve skipped by the host admission check (%s)", skipped)
        return False, skipped
    return True, None


async def _run_auto_improve(
    result,
    dataset,
    user,
    session_ids: list[str] | None = None,
    *,
    distillation_mode: DistillationMode | None = None,
) -> None:
    """Run the automatic improve after a cognify and record its outcome on ``result``.

    The data is stored and cognified; a failed improve is reported on the
    result, never as a failed remember (A5).
    """
    from cognee.api.v1.improve import improve

    logger.info("remember: running self-improvement on dataset '%s'", dataset)
    improve_kwargs = {"dataset": dataset, "user": user}
    if session_ids:
        improve_kwargs["session_ids"] = session_ids
    if distillation_mode is not None:
        improve_kwargs["distillation_mode"] = distillation_mode
    try:
        result.improve = await improve(**improve_kwargs)
        result.improve_error = _improve_error_text(result.improve)
    except Exception as exc:
        result.improve_error = str(exc)
        logger.warning("remember: self-improvement raised (non-fatal): %s", exc, exc_info=True)
    else:
        if result.improve_error:
            logger.warning(
                "remember: self-improvement reported errors (non-fatal): %s", result.improve_error
            )


class RememberKwargs(TypedDict, total=False):
    """Power-user overrides for remember(). Most users never need these.

    On the add+cognify path each option goes to ``add()``, ``cognify()``, or
    both (``_ADD_ONLY`` / ``_COGNIFY_ONLY`` / ``_SHARED``), so callers tune
    those steps without calling them directly. Skills and code options are
    read only by their ``content_type`` routes (``index_vectors`` also by
    ``MemorySource`` imports). Presort options are read only by the presort
    routes and raise ``TypeError`` on the add+cognify path.
    """

    graph_model: Any
    extractor: Literal["llm", "gliner_demo", "gliner"]
    summary_method: Literal["llm", "from_extraction"]
    node_set: list[str]
    preferred_loaders: dict[str, dict[str, Any]] | list[str | dict[str, dict[str, Any]]]
    incremental_loading: bool
    data_cache: bool
    data_per_batch: int
    chunks_per_batch: int
    user: object
    vector_db_config: dict
    graph_db_config: dict
    # "code" is a deprecated spelling of
    # codegraph_config={"treat_as_repository": True, "include_documents": False}.
    content_type: Literal["skills", "code"]
    skill_improvement: dict[str, Any]
    # Options for code repositories, handed to add() and cognify().
    codegraph_config: CodeGraphConfig
    # content_type="code" only: its spellings of the codegraph_config keys of the
    # same name. index_vectors also has its cogx-archive meaning.
    index_vectors: bool
    repo_credentials: str
    # Deprecated alias of codegraph_config["branch"] (FutureWarning). Forwarded to
    # add() as itself on the plain path; the key everywhere else.
    branch: str
    skills_text: str
    skill_name: str
    # DLT options: grouped in dlt_config (preferred), or the four bare spellings
    # below kept for compatibility — see cognee.tasks.ingestion.dlt_config.
    dlt_config: dict
    primary_key: str
    write_disposition: str
    query: str
    max_rows_per_table: int
    llm_config: Any
    embedding_config: Any
    # May run this call's data items in other processes; see cognify().
    data_item_executor: Any
    # presort options — consumed only by dry_run="presort" (analyze) and by
    # remember(report) (apply); rejected on normal remember paths.
    include_subdirectories: bool
    use_llm: bool
    detect_pii: bool
    check_existing: bool
    relationship_spec: Any
    dataset_prefix: str
    max_sample_bytes: int
    apply_groups: list[str]
    skip_duplicates: bool
    exclude_pii: bool
    node_set_extra: list[str]
    auto_apply: bool
    apply_graph: bool
    graph_dataset: str


# Kwarg routing: which RememberKwargs go to add(), cognify(), or both.
# Kept in sync with RememberKwargs above and the add()/cognify() signatures.
_ADD_ONLY = frozenset(
    {
        "node_set",
        "preferred_loaders",
        "importance_weight",
        "dlt_config",
        "primary_key",
        "write_disposition",
        "query",
        "max_rows_per_table",
        # The deprecated alias, forwarded as itself on the plain path only: add()
        # treats a local directory differently for it. Goes with the alias.
        "branch",
    }
)
_COGNIFY_ONLY = frozenset(
    {
        "graph_model",
        "extractor",
        "summary_method",
        "early_chunk_indexing",
        "chunks_per_batch",
        "config",
        "data_item_executor",
    }
)
_SHARED = frozenset(
    {
        "user",
        "vector_db_config",
        "graph_db_config",
        "incremental_loading",
        "data_cache",
        "data_per_batch",
        "run_in_background",
        "llm_config",
        "embedding_config",
        # add() reads include_documents, repo_credentials, branch and treat_as_repository.
        # cognify() reads index_vectors, batch_size and extract_first_lessons.
        "codegraph_config",
    }
)

# What content_type="code" means, as the codegraph_config it is a spelling of:
# every item a repository spec, its README and docs left out.
CODE_CONTENT_TYPE_CODEGRAPH_CONFIG = {"treat_as_repository": True, "include_documents": False}
CODE_CONTENT_TYPE_DEPRECATION_MESSAGE = (
    'remember(content_type="code") is deprecated: pass '
    f"codegraph_config={CODE_CONTENT_TYPE_CODEGRAPH_CONFIG} instead (index_vectors and "
    "repo_credentials are keys of the same dict). The call behaves the same."
)
# The result item kind of a repository built from a declared spec.
CODE_REPOSITORY_ITEM_KIND = "code_repository"


def _code_content_type_config(
    codegraph_config: CodeGraphConfig, index_vectors, repo_credentials
) -> CodeGraphConfig:
    """The ``codegraph_config`` a ``content_type="code"`` call stands for.

    ``index_vectors`` and ``repo_credentials`` are that call's own keywords. A
    key the caller also set in ``codegraph_config`` to another value raises, so
    neither spelling silently wins.
    """
    legacy: dict[str, Any] = dict(CODE_CONTENT_TYPE_CODEGRAPH_CONFIG)
    if index_vectors is not None:
        legacy["index_vectors"] = bool(index_vectors)
    if repo_credentials is not None:
        legacy["repo_credentials"] = repo_credentials
    conflicting = [
        key for key, value in legacy.items() if codegraph_config.get(key, value) != value
    ]
    if conflicting:
        raise ValueError(
            f"remember(): {', '.join(conflicting)} given both by content_type='code' and in "
            "codegraph_config with different values. Pass codegraph_config alone."
        )
    return validate_codegraph_config({**legacy, **codegraph_config})


async def _remember_repositories(
    result: "RememberResult",
    specs: list,
    *,
    dataset_name,
    dataset_id,
    codegraph_config: CodeGraphConfig,
    add_kwargs: dict,
    cognify_kwargs: dict,
    isolate_failures: bool,
    add_runs: list[ReservedPipelineRun],
    cognify_run: ReservedPipelineRun,
) -> None:
    """Add each declared repository, then build the ones stored in one pipeline run.

    ``add_runs`` (one per spec, in order) and ``cognify_run`` are the runs
    ``remember()`` reserved before it answered: each add and the build continue
    theirs. A run that is never reached (a repository that failed before its add
    ran, a build with nothing stored) is closed here as not started, so none is
    left showing as in progress.

    What ``codegraph_config={"treat_as_repository": True}`` runs (and so
    ``content_type="code"``): ``add()`` stores each repository's manifest row,
    then one ``cognify(data=...)`` builds exactly the rows those adds
    returned, so the repositories of the call are extracted together and the
    edges between them arrive with this run. With ``isolate_failures`` (a
    background run, or ``raise_on_error=False``) a repository that cannot be
    cloned or stored becomes an errored item naming it and the rest are still
    built; a build that fails is one run, so it fails every repository in it.
    Otherwise every spec is checked before the first add, so a caller mistake
    (an entry that is neither a path nor a git URL, say) stores nothing, and the
    first failure raises.

    Each repository is one item of ``result.items``: ``kind``, ``source`` (its
    credential-free URL or path), then ``id`` (the Data row, for
    ``forget(data_id=...)``), ``path`` and ``pipeline_run_id`` as they become
    known, and ``status="errored"`` / ``error`` when it failed. An item that
    errored after its row was stored still carries the ``id``.
    """
    from cognee.api.v1.add import add
    from cognee.api.v1.cognify import cognify
    from cognee.modules.data.methods import get_dataset_data
    from cognee.modules.integrations.sync_progress import report_sync_progress
    from cognee.modules.pipelines.models.PipelineRunInfo import get_errored_run_info
    from cognee.tasks.code_graph.cluster import code_repo_path
    from cognee.tasks.code_graph.code_repo import (
        check_declared_repositories,
        is_code_repo_sourced,
        split_repository_spec,
    )
    from cognee.tasks.code_graph.resolve_repo import CodeRepositoryError, redact_repo_spec

    if not isolate_failures:
        check_declared_repositories(specs, branch=codegraph_config.get("branch"))

    # A code-only add makes no LLM or embedding call, so it must not demand a key;
    # with index_vectors the code facts are embedded, so the checks stay on.
    code_only = codegraph_config.get("include_documents", True) is False
    skip_connection_test = code_only and not codegraph_config.get("index_vectors", False)

    def fail(item: dict, error: BaseException) -> None:
        item["status"] = "errored"
        item["error"] = str(error)

    await report_sync_progress(
        phase="processing", completed=0, total=len(specs), unit="repositories"
    )
    stored: list[dict] = []
    data_ids: list = []
    for position, spec in enumerate(specs, start=1):
        # Redacted: a spec may carry a token in its userinfo, which must not reach
        # results or logs. The item exists before the add, so a failure after the
        # repository's row was stored still reports that row's id.
        item: dict[str, Any] = {
            "kind": CODE_REPOSITORY_ITEM_KIND,
            "source": redact_repo_spec(split_repository_spec(spec)[0]),
        }
        result.items.append(item)
        try:
            added = await add(
                data=spec,
                dataset_name=dataset_name,
                dataset_id=dataset_id,
                skip_connection_test=skip_connection_test,
                reserved_run=add_runs[position - 1],
                **add_kwargs,
            )
            # With RAISE_INCREMENTAL_LOADING_ERRORS=false a failed ingest returns
            # an errored run instead of raising.
            errored = get_errored_run_info(added)
            if errored is not None:
                raise CodeRepositoryError(
                    message="Could not store the code repository: "
                    f"{errored.error_message or errored.error_class or 'ingestion failed'}"
                )
            added_ids = list(added.data_ids or [])
            repository = next(
                (
                    row
                    for row in await get_dataset_data(added.dataset_id, data_ids=added_ids)
                    if is_code_repo_sourced(row)
                ),
                None,
            )
            if repository is None:
                # cognify(data=[]) is refused, and no row means nothing to build.
                raise CodeRepositoryError(message="The code repository was added but not stored.")
            item["id"] = str(repository.id)
            repo_path = code_repo_path(repository)
            if repo_path is not None:
                item["path"] = str(repo_path)
            stored.append(item)
            data_ids.extend(added_ids)
        except Exception as error:
            if not isolate_failures:
                raise
            # Specs can embed URL credentials: never log spec-derived values.
            logger.exception("Code repository %d of %d could not be added", position, len(specs))
            fail(item, error)
            await fail_unstarted_runs([add_runs[position - 1]], error)
        await report_sync_progress(
            phase="processing",
            completed=position,
            total=len(specs),
            unit="repositories",
            counts={"failed": len(result.items) - len(stored)},
        )

    after_run_hook_error: AfterRunHookError | None = None
    if stored:
        try:
            try:
                run = await cognify(
                    datasets=[dataset_id],
                    data=data_ids,
                    run_in_background=False,
                    reserved_run=cognify_run,
                    **cognify_kwargs,
                )
            except AfterRunHookError as error:
                # The repositories are built; only the step after their run failed.
                after_run_hook_error = error
                run = error.run_info
            run_info = next(iter(run.values()), None) if isinstance(run, dict) else run
            if after_run_hook_error is not None:
                result.after_run_error = getattr(run_info, "after_run_error", None) or str(
                    after_run_hook_error
                )
            run_id = getattr(run_info, "pipeline_run_id", None)
            if run_id is not None:
                result.pipeline_run_id = str(run_id)
                for item in stored:
                    item["pipeline_run_id"] = str(run_id)
        except Exception as error:
            if not isolate_failures:
                raise
            logger.exception("The build of %d code repositories failed", len(stored))
            for item in stored:
                fail(item, error)
            await fail_unstarted_runs([cognify_run], error)
    else:
        await fail_unstarted_runs(
            [cognify_run],
            CodeRepositoryError(message="No code repository was stored, so none was built."),
        )

    errored_items = [entry for entry in result.items if entry.get("status") == "errored"]
    result.items_processed = len(result.items) - len(errored_items)
    await report_sync_progress(
        phase="processing",
        completed=len(specs),
        total=len(specs),
        unit="repositories",
        counts={"processed": result.items_processed, "failed": len(errored_items)},
    )
    if errored_items:
        result.status = "errored"
        result.error = "; ".join(f"{entry['source']}: {entry['error']}" for entry in errored_items)
    else:
        result.status = "completed"
    result.elapsed_seconds = time.monotonic() - result._started_at
    if after_run_hook_error is not None and not isolate_failures:
        raise after_run_hook_error


PRESORT_FOLDERS_ENV = "PRESORT_FOLDERS_ENABLED"


def _should_auto_presort(data, dataset_name, dataset_id, session_id, kwargs) -> bool:
    """Whether a remember() input should be presorted automatically.

    Requires an explicit opt-in through PRESORT_FOLDERS_ENABLED=true. Only
    plain local directories targeting the default dataset without a session
    or content_type qualify. Code projects, paths outside the allowed local
    roots, and remote-connected sessions keep the classic behavior.
    """
    if os.environ.get(PRESORT_FOLDERS_ENV, "false").strip().lower() not in ("true", "1", "yes"):
        return False
    if (
        session_id is not None
        or dataset_id is not None
        or kwargs.get("content_type")
        # The caller has said how to read the input; presorting it into per-file
        # items would undo that.
        or kwargs.get("codegraph_config")
    ):
        return False
    if not local_file_paths_accepted():
        return False  # a server path: add() decides it without a lookup

    from cognee.modules.data.constants import DEFAULT_DATASET_NAME

    if dataset_name != DEFAULT_DATASET_NAME:
        return False
    if not isinstance(data, (str, Path)):
        return False
    text = str(data)
    if text.startswith(("s3://", "http://", "https://", "file://")):
        return False
    from cognee.modules.presort.local_paths import resolve_presort_path

    try:
        path = resolve_presort_path(text, must_exist=True)
        if not path.is_dir():
            return False
    except (OSError, ValueError):
        return False

    from cognee.tasks.code_graph.code_repo import detect_code_project

    if detect_code_project(path):
        return False  # repo directories keep the code-graph route

    from cognee.api.v1.serve.state import get_remote_client

    return get_remote_client() is None  # presort scans the local filesystem only


def _maybe_presort_report(data) -> "PresortReport | None":
    """Detect a presort report passed as remember()'s `data` argument.

    Recognized shapes: a PresortReport object, a dict carrying the
    ``presort_report`` marker, or a path to a saved ``*.presort.json`` file.
    Plain strings/paths without that exact suffix are never treated as reports,
    so ordinary .json ingestion is unaffected.
    """
    from cognee.modules.presort import REPORT_FILE_SUFFIX
    from cognee.tasks.presort.models import PresortReport, looks_like_presort_report

    if looks_like_presort_report(data):
        return PresortReport.from_json(data) if isinstance(data, dict) else data
    if (
        isinstance(data, (str, Path))
        and str(data).endswith(REPORT_FILE_SUFFIX)
        and local_file_paths_accepted()  # else a server path, decided by add() unread
    ):
        from cognee.modules.presort.local_paths import resolve_presort_path

        candidate = resolve_presort_path(data)
        if candidate.is_file():
            return PresortReport.from_json(candidate)
    return None


def _estimate_data_size(data) -> int:
    """Estimate the byte size of input data."""
    if isinstance(data, str):
        return len(data.encode("utf-8", errors="replace"))
    if isinstance(data, bytes):
        return len(data)
    if isinstance(data, list):
        return sum(_estimate_data_size(item) for item in data)
    if hasattr(data, "seek") and hasattr(data, "tell"):
        pos = data.tell()
        data.seek(0, 2)
        size = data.tell()
        data.seek(pos)
        return size
    return 0


def _data_to_text(data) -> str:
    """Convert ingested data to its full text representation."""
    if isinstance(data, str):
        return data
    if isinstance(data, list):
        parts = []
        for item in data:
            if isinstance(item, str):
                parts.append(item)
            elif hasattr(item, "name"):
                parts.append(f"[file: {item.name}]")
            else:
                parts.append(f"[{type(item).__name__}]")
        return "\n\n".join(parts)
    if hasattr(data, "name"):
        return f"[file: {data.name}]"
    return f"[{type(data).__name__}]"


_SESSION_PLACEHOLDER_PREFIXES = ("[UploadFile]", "[file:", "[BinaryIO", "[SpooledTemporaryFile")


async def _add_to_session(
    session_id: str,
    data,
    user,
    node_set: list[str] | None = None,
    dataset_id: UUID | None = None,
):
    """Add a Q&A entry to the session cache.

    ``dataset_id`` is the session's dataset, resolved from its binding by
    ``_resolve_entry_dataset`` exactly as for a typed entry. Before anything is
    written the session is bound to it (an unbound session is bound here, so the
    first plain-text write binds it, like any other write). The write then runs
    inside that dataset's database context, so the entry's Q&A vector lands in
    the dataset's vector store, where a search turn writes and reads it; written
    outside the context it would land in the global store and never be found.
    With backend access control on, entering the context takes a dataset queue
    slot (``DATASET_QUEUE_MAX_CONCURRENT``) and provisions the dataset's
    databases on first use, so a session write waits behind busy datasets like a
    search turn does, and fails when those databases cannot be bound.

    Sessions store chat-shaped content (prompts, assistant answers,
    Q&A turns). File-upload data coerces to placeholder strings like
    ``[UploadFile]`` / ``[file: name]`` — those are useless in the
    session cache and pollute recall results, so they're skipped.

    ``node_set`` is the call-level ``remember(..., node_set=[...])``: it pins the
    session's node set before the entry is written, exactly as the field on a
    typed entry does, and raises ``SessionNodeSetConflictError`` when the
    session already carries a different set. It is validated first, by the same
    rule as the field, so an invalid value fails even when nothing is written.
    """
    from cognee.context_global_variables import set_database_global_context_variables
    from cognee.infrastructure.session.get_session_manager import get_session_manager
    from cognee.infrastructure.session.session_node_set import (
        normalize_node_set,
        pin_session_node_set,
    )

    node_set = normalize_node_set(node_set)
    sm = get_session_manager()
    if not sm.is_available:
        logger.warning("remember: session cache not available (enable CACHING=true)")
        return

    user_id = str(user.id) if user and hasattr(user, "id") else None
    if not user_id:
        return

    text = _data_to_text(data)
    stripped = text.strip()
    if not stripped:
        return
    matched_prefix = next(
        (prefix for prefix in _SESSION_PLACEHOLDER_PREFIXES if stripped.startswith(prefix)), None
    )
    if matched_prefix is not None:
        # Log only the constant prefix — the payload itself must never reach the logs.
        logger.debug(
            "remember: skipping session write for placeholder-only payload (%s…)",
            matched_prefix,
        )
        return

    if dataset_id is not None:
        await _bind_session_dataset(
            session_id=session_id, user_id=user.id, dataset_id=dataset_id, was_bound=False
        )

    database_context = (
        set_database_global_context_variables(dataset_id, user.id)
        if dataset_id is not None
        else nullcontext()
    )
    async with database_context:
        # Built inside the context: the manager binds to the dataset it finds there.
        sm = get_session_manager()
        if node_set:
            await pin_session_node_set(sm, user_id, session_id, node_set)

        await sm.add_qa(
            user_id=user_id,
            session_id=session_id,
            question="",
            context="",
            answer=text,
        )
        logger.info("remember: added entry to session '%s'", session_id)


def _entry_with_node_set(entry: "MemoryEntry", node_set) -> "MemoryEntry":
    """Apply the call-level ``node_set`` kwarg to a typed entry.

    The field on the entry and the kwarg are two spellings of one thing, and
    both go through ``normalize_node_set``: the kwarg fills an empty field,
    agrees with an equal one, and is an error against a different one or on an
    entry type that cannot carry a node set. An empty kwarg means "no node set"
    and changes nothing. The filled entry is rebuilt through validation, never
    copied around it, so the field's rule always runs.
    """
    from cognee.infrastructure.session.session_node_set import normalize_node_set

    requested = normalize_node_set(node_set)
    if not requested:
        return entry
    if not isinstance(entry, (QAEntry, TraceEntry)):
        raise TypeError(
            f"node_set is not supported for {type(entry).__name__}; only QAEntry and "
            "TraceEntry carry a session node_set"
        )
    if not entry.node_set:
        return type(entry).model_validate({**entry.model_dump(), "node_set": requested})
    if entry.node_set != requested:
        raise ValueError(
            f"node_set given twice with different values: entry.node_set={entry.node_set}, "
            f"node_set={requested}; pass one of them"
        )
    return entry


async def _session_improve_due(session_id: str, user) -> bool:
    """Apply the auto-improve debounce (B6) and advance its watermark when firing.

    Reads ``IMPROVE_DEBOUNCE_ENTRIES`` / ``IMPROVE_DEBOUNCE_SECONDS`` through
    ``get_improve_config()``. State lives in the session cache as an internal
    context row (``auto_improve_debounce``). Fail-open: no user, no cache, or a
    failed read all fire the improve, which is today's behaviour.
    """
    from cognee.api.v1.remember.auto_improve_debounce import (
        debounce_active,
        mark_auto_improve_fired,
        should_auto_improve,
    )

    if not debounce_active():
        return True

    user_id = str(user.id) if user is not None and hasattr(user, "id") else None
    if not user_id:
        return True

    from cognee.infrastructure.session.get_session_manager import get_session_manager

    sm = get_session_manager()
    if not sm.is_available:
        return True

    decision = await should_auto_improve(sm, user_id, session_id)
    if not decision.due:
        logger.debug(
            "remember: session improve debounced (%d new entries, %s s since last)",
            decision.new_entries,
            "n/a" if decision.elapsed_seconds is None else f"{decision.elapsed_seconds:.0f}",
        )
        return False

    await mark_auto_improve_fired(sm, user_id, session_id, qa_count=decision.qa_count or None)
    return True


async def _remember_entry(
    entry,
    *,
    dataset_name: str,
    dataset_id: UUID | None = None,
    session_id: str | None,
    user,
    skill_improvement: dict[str, Any] | None = None,
) -> "RememberResult":
    """Top-level dispatcher for typed MemoryEntry payloads.

    Routes to the remote HTTP client when ``cognee.serve(url=...)`` is
    active, otherwise runs the SessionManager call in-process.
    """
    from cognee.api.v1.serve.state import get_remote_client

    client = get_remote_client()
    if client is not None:
        payload = await client.remember_entry(
            entry,
            dataset_name=dataset_name,
            dataset_id=dataset_id,
            session_id=session_id,
            skill_improvement=skill_improvement,
        )
        # Reconstruct a RememberResult from the server's response
        result = RememberResult(
            status=payload.get("status", "session_stored"),
            dataset_name=payload.get("dataset_name", dataset_name),
            dataset_id=payload.get("dataset_id"),
            session_ids=payload.get("session_ids"),
            pipeline_run_id=payload.get("pipeline_run_id"),
        )
        result.entry_type = payload.get("entry_type")
        result.entry_id = payload.get("entry_id")
        result.elapsed_seconds = payload.get("elapsed_seconds")
        result.items_processed = payload.get("items_processed", 0)
        result.items = payload.get("items", []) or []
        result.content_hash = payload.get("content_hash")
        result.raw_result = payload
        if payload.get("error"):
            result.error = payload["error"]
        result._attach_improve_payload(payload)
        return result

    return await _dispatch_session_entry(
        entry,
        dataset_name=dataset_name,
        dataset_id=dataset_id,
        session_id=session_id,
        user=user,
        skill_improvement=skill_improvement,
    )


def _dataset_uuid(dataset_id) -> UUID | None:
    """``dataset_id`` as a UUID: RememberResult.dataset_id is a str; accept it back as
    the UUID it names, so it compares equal to a session's binding."""
    if dataset_id is None or isinstance(dataset_id, UUID):
        return dataset_id
    try:
        return UUID(str(dataset_id))
    except ValueError:
        raise ValueError(f"dataset_id must be a dataset UUID, got {dataset_id!r}") from None


async def _resolve_entry_dataset(
    *, session_id: str, dataset_name: str, dataset_id: UUID | None, user
) -> tuple[Any, "Dataset", bool]:
    """Pick the writable dataset a typed entry in ``session_id`` targets.

    The session's binding decides the target dataset; only an unbound session
    addressed by name may create one. A bound or explicit id is checked only,
    so a refused entry leaves no dataset behind. The flag is True when the
    session was already bound, which is then always to the returned dataset.
    """
    from cognee.modules.session_lifecycle.metrics import get_session_row

    row = await get_session_row(session_id=session_id, user_id=user.id)
    bound_dataset_id = row.dataset_id if row is not None else None

    if dataset_id is not None and bound_dataset_id not in (None, dataset_id):
        raise ValueError(
            f"Session {session_id!r} is bound to dataset {bound_dataset_id}, not {dataset_id}"
        )

    target_dataset_id = dataset_id or bound_dataset_id
    if target_dataset_id is None:
        user, datasets = await resolve_authorized_user_datasets(dataset_name, user)
        return user, datasets[0], False

    from cognee.modules.data.methods import get_authorized_dataset

    # A missing dataset is refused exactly like a forbidden one, for an explicit
    # id and for a session's binding alike: a caller who lost access must not
    # learn from the answer whether the dataset still exists.
    dataset = await get_authorized_dataset(user, target_dataset_id, "write")
    # get_authorized_dataset raises for an id the user cannot write, never returns None.
    assert dataset is not None

    from cognee.modules.data.constants import DEFAULT_DATASET_NAME

    # An explicit id takes precedence over the name and already matched the binding.
    if (
        dataset_id is None
        and bound_dataset_id is not None
        and dataset_name not in (DEFAULT_DATASET_NAME, dataset.name)
    ):
        raise ValueError(
            f"Session {session_id!r} is bound to dataset {dataset.name!r}, not {dataset_name!r}"
        )
    return user, dataset, bound_dataset_id is not None


async def _bind_session_dataset(
    *, session_id: str, user_id: UUID, dataset_id: UUID, was_bound: bool
) -> None:
    """Bind ``session_id`` to ``dataset_id`` (or keep its binding) before a session write.

    Every write bumps the session's activity; the atomic upsert binds an unbound
    session and preserves an existing binding. For a session that was unbound,
    the row is re-read: a concurrent writer may have bound it to another dataset
    first, and this write's vectors would then land in a store the session never
    reads.
    """
    from cognee.modules.session_lifecycle.metrics import (
        ensure_and_touch_session,
        get_session_row,
    )

    await ensure_and_touch_session(session_id=session_id, user_id=user_id, dataset_id=dataset_id)
    if not was_bound:
        row = await get_session_row(session_id=session_id, user_id=user_id)
        if row is None or row.dataset_id != dataset_id:
            raise ValueError("Session is already bound to another dataset or cannot be bound")


async def _dispatch_session_entry(
    entry: "MemoryEntry",
    *,
    dataset_name: str,
    dataset_id: UUID | None = None,
    session_id: str | None,
    user,
    skill_improvement: dict[str, Any] | None = None,
) -> "RememberResult":
    """Route a typed memory entry to the right SessionManager method.

    Session-backed entries require a session_id. SkillRunEntry is
    graph-backed and may be recorded without a session_id. Returns a
    RememberResult with entry_id/entry_type fields populated so callers
    can chain writes.

    A session is bound to one dataset by its first write (``remember`` or a
    ``recall`` that records activity). Later entries target that dataset:
    ``dataset_name`` only creates-or-resolves a dataset for a session that is
    not bound yet. On a bound session an explicit ``dataset_id`` that disagrees
    with the binding is rejected, and so is a ``dataset_name`` other than the
    default when no ``dataset_id`` is given (an id takes precedence over the
    name); the ``"main_dataset"`` default is accepted because it cannot be told
    apart from no name at all.
    """
    dataset_id = _dataset_uuid(dataset_id)

    from cognee.modules.engine.operations.setup import setup

    await setup()

    if user is None:
        from cognee.modules.users.methods import get_default_user

        user = await get_default_user()

    if isinstance(entry, SkillRunEntry):
        from cognee.modules.tools.skill_runs import remember_skill_run_entry

        if session_id:
            # A run recorded in a session follows the session's dataset binding.
            user, dataset, _ = await _resolve_entry_dataset(
                session_id=session_id, dataset_name=dataset_name, dataset_id=dataset_id, user=user
            )
            dataset_id = dataset.id

        run, dataset = await remember_skill_run_entry(
            entry,
            dataset_name=dataset_name,
            dataset_id=dataset_id,
            session_id=session_id,
            user=user,
        )

        result = RememberResult(
            status="completed",
            dataset_name=dataset.name,
            dataset_id=str(dataset.id),
            session_ids=[session_id] if session_id else None,
        )
        result.elapsed_seconds = time.monotonic() - result._started_at
        result.entry_type = entry.type
        result.entry_id = run.run_id
        result.items_processed = 1
        result.items = [
            {
                "kind": "skill_run",
                "run_id": run.run_id,
                "selected_skill_id": run.selected_skill_id,
                "selected_skill_name": run.selected_skill_name,
                "success_score": run.success_score,
            }
        ]
        if skill_improvement is not None:
            from cognee.modules.memify.skill_improvement import improve_skill_from_config

            config = dict(skill_improvement)
            config.setdefault("skill_name", run.selected_skill_name or entry.selected_skill_id)
            proposal = await improve_skill_from_config(config, dataset=dataset, user=user)
            if proposal is not None:
                result.items.append(
                    {
                        "kind": "skill_improvement_proposal",
                        "proposal_id": proposal.proposal_id,
                        "skill_name": proposal.skill_name,
                        "status": proposal.status,
                    }
                )
        return result

    from cognee.infrastructure.session.get_session_manager import get_session_manager

    if not session_id:
        raise ValueError(
            f"session_id is required for typed memory entries (got {type(entry).__name__})"
        )

    user_id = str(user.id) if user and hasattr(user, "id") else None
    if not user_id:
        raise ValueError("Could not resolve user for session entry")

    if not get_session_manager().is_available:
        raise RuntimeError("Session cache unavailable — set CACHING=true to enable session memory")

    # Resolve write access before caching any content.
    user, dataset, was_bound = await _resolve_entry_dataset(
        session_id=session_id, dataset_name=dataset_name, dataset_id=dataset_id, user=user
    )
    from cognee.context_global_variables import set_database_global_context_variables

    await _bind_session_dataset(
        session_id=session_id, user_id=user.id, dataset_id=dataset.id, was_bound=was_bound
    )

    # The entry's vectors go to the dataset's vector store, where the search
    # turns of this session write and read them.
    async with set_database_global_context_variables(dataset.id, user.id):
        # Built inside the context: the manager binds to the dataset it finds there.
        sm = get_session_manager()
        if isinstance(entry, (QAEntry, TraceEntry)) and entry.node_set:
            from cognee.infrastructure.session.session_node_set import pin_session_node_set

            # Pins the session's node_set before anything is written, or raises
            # SessionNodeSetConflictError (HTTP 409) when the session already carries a
            # different set.
            await pin_session_node_set(sm, user_id, session_id, entry.node_set)

        result = RememberResult(
            status="session_stored",
            dataset_name=dataset.name,
            dataset_id=str(dataset.id),
            session_ids=[session_id],
        )
        result.elapsed_seconds = time.monotonic() - result._started_at
        result.entry_type = entry.type

        if isinstance(entry, QAEntry):
            qa_id = await sm.add_qa(
                user_id=user_id,
                session_id=session_id,
                question=entry.question,
                context=entry.context,
                answer=entry.answer,
                feedback_text=entry.feedback_text,
                feedback_score=entry.feedback_score,
                used_graph_element_ids=entry.used_graph_element_ids,
                time=entry.time,
                prompt_time=entry.prompt_time,
            )
            result.entry_id = qa_id
            if qa_id is None:
                result.status = "errored"
                result.error = "SessionManager.add_qa returned None"
            return result

        if isinstance(entry, TraceEntry):
            trace_id = await sm.add_agent_trace_step(
                user_id=user_id,
                session_id=session_id,
                origin_function=entry.origin_function,
                status=entry.status,
                generate_feedback_with_llm=entry.generate_feedback_with_llm,
                distillation_mode=entry.distillation_mode,
                memory_query=entry.memory_query,
                memory_context=entry.memory_context,
                method_params=entry.method_params,
                method_return_value=entry.method_return_value,
                error_message=entry.error_message,
                time=entry.time,
            )
            result.entry_id = trace_id
            if trace_id is None:
                result.status = "errored"
                result.error = "SessionManager.add_agent_trace_step returned None"
            return result

        if isinstance(entry, FeedbackEntry):
            ok = await sm.add_feedback(
                user_id=user_id,
                session_id=session_id,
                qa_id=entry.qa_id,
                feedback_text=entry.feedback_text,
                feedback_score=entry.feedback_score,
            )
            result.entry_id = entry.qa_id
            if not ok:
                result.status = "errored"
                result.error = f"add_feedback: QA {entry.qa_id} not found in session {session_id}"
            return result

    raise TypeError(f"Unsupported memory entry type: {type(entry).__name__}")


class RememberResult:
    """Promise-like result from ``remember()``.

    Can be printed for a quick summary, awaited to block until the
    pipeline finishes (background mode), or inspected via attributes.

    Attributes:
        status: ``"running"``, ``"completed"``, ``"errored"``,
                or ``"session_stored"``.
        dataset_name: Target dataset.
        dataset_id: Dataset UUID (str) when available.
        session_id: Session ID (session-only mode).
        pipeline_run_id: Pipeline run UUID (str) when available. An add + cognify
            remember sets it, to its cognify run, before any work starts, so a
            background result carries it at once.
        error: Error message if the pipeline failed.
        elapsed_seconds: Wall-clock time from start to completion.
        content_hash: Content hash of the processed data (first item).
        items_processed: Number of data items processed in this run. Dataset-wide
            incremental cognify counts pending rows only; re-remembering fully
            processed content returns 0.
        items: List of dicts with per-item info (name, content_hash,
            token_count) for each data item in the pipeline run. Already-completed
            rows excluded by incremental cognify are absent; a no-op returns [].
        raw_result: The original cognify() return value (dict of
            dataset_id -> PipelineRunInfo) for advanced inspection.
        improve: The ``ImproveResult`` of the automatic ``improve()`` that
            followed the remember (``self_improvement=True``), one entry per
            stage with its status. ``None`` when no improve ran — because it
            was turned off, debounced, declined by the host (see
            ``improve_skipped``), or is still running in the background.
        improve_error: Why the automatic improve failed, when it did. The
            remember itself succeeded in that case: ``status`` stays
            ``"completed"`` / ``"session_stored"`` and only this field is set.
        after_run_error: Why the step after the completed cognify run failed
            (``AfterRunHookError``: the vector store compaction or the document
            structure pass), when it did. The data is stored and cognified and the
            automatic improve still runs. A blocking remember then raises the
            error; with ``raise_on_error=False`` or in the background it is only
            reported here and ``status`` stays ``"completed"``. The step runs
            again on the dataset's next cognify.
        improve_skipped: Why the automatic improve was not started, when the
            host application's admission check declined it
            (``cognee.modules.improve.register_auto_improve_admission``): a
            short machine-readable reason such as ``"insufficient_credits"``.
            The data was stored as usual and ``improve`` stays ``None``; a
            later improve covers what this one would have. ``None`` otherwise.
        receipt: The ``ImportReceipt`` of an Open Memory Protocol import
            (``remember(OMPSource(...))``): one outcome per tombstone and
            memory of the payload. ``None`` for every other call.

    Example::

        result = await cognee.remember("Einstein was born in Ulm.")
        print(result)
        # RememberResult(status='completed', dataset='main_dataset',
        #                items=1, elapsed=4.2s)

        result.content_hash   # 'a1b2c3...'
        result.items          # [{'name': '...', 'content_hash': '...', ...}]

        # Background mode:
        result = await cognee.remember("data", run_in_background=True)
        print(result.done)   # False
        await result          # blocks until done
        print(result)        # status='completed'
    """

    def __init__(
        self,
        *,
        status: str,
        dataset_name: str,
        dataset_id: str | None = None,
        session_ids: list[str] | None = None,
        pipeline_run_id: str | None = None,
    ):
        self.status = status
        self.dataset_name = dataset_name
        self.dataset_id = dataset_id
        self.session_ids: list[str] | None = session_ids
        self.pipeline_run_id = pipeline_run_id
        self.error: str | None = None
        self.raw_result: dict | None = None
        self.elapsed_seconds: float | None = None
        self.content_hash: str | None = None
        self.items_processed: int = 0
        self.items: list[dict] = []
        # Populated when the call dispatched a typed MemoryEntry.
        # entry_type is one of "qa", "trace", "feedback", or
        # "skill_run"; entry_id is the qa_id / trace_id / run_id
        # returned by the storage backend.
        self.entry_type: str | None = None
        self.entry_id: str | None = None
        # The automatic improve() that followed this remember, if one ran
        # (A5). An improve failure never flips `status`; it lands here.
        self.improve: ImproveResult | None = None
        self.improve_error: str | None = None
        # A failed step after the completed cognify; never flips `status` either.
        self.after_run_error: str | None = None
        # The reason a host admission check gave for not starting it at all.
        self.improve_skipped: str | None = None
        self.receipt: ImportReceipt | None = None
        self._task: asyncio.Task | None = None
        self._started_at: float = time.monotonic()

    @property
    def session_id(self) -> str | None:
        """The session ID when exactly one session is involved, else None."""
        if self.session_ids and len(self.session_ids) == 1:
            return self.session_ids[0]
        return None

    def __repr__(self):
        parts = [f"status={self.status!r}", f"dataset={self.dataset_name!r}"]
        if self.session_ids:
            if len(self.session_ids) == 1:
                parts.append(f"session_id={self.session_ids[0]!r}")
            else:
                parts.append(f"session_ids={self.session_ids!r}")
        if self.dataset_id:
            parts.append(f"dataset_id={self.dataset_id!r}")
        if self.pipeline_run_id:
            parts.append(f"pipeline_run_id={self.pipeline_run_id!r}")
        if self.items_processed:
            parts.append(f"items={self.items_processed}")
        if self.content_hash:
            parts.append(f"content_hash={self.content_hash!r}")
        if self.elapsed_seconds is not None:
            parts.append(f"elapsed={self.elapsed_seconds:.1f}s")
        if self.error:
            parts.append(f"error={self.error!r}")
        if self.improve is not None:
            parts.append(f"improve={getattr(self.improve, 'status', None)!r}")
        if self.improve_error:
            parts.append(f"improve_error={self.improve_error!r}")
        if self.after_run_error:
            parts.append(f"after_run_error={self.after_run_error!r}")
        if self.improve_skipped:
            parts.append(f"improve_skipped={self.improve_skipped!r}")
        return f"RememberResult({', '.join(parts)})"

    def __str__(self):
        return repr(self)

    def to_dict(self) -> dict:
        """Serialize to a plain dict suitable for JSON API responses."""
        d = {
            "status": self.status,
            "dataset_name": self.dataset_name,
            "dataset_id": self.dataset_id,
            "pipeline_run_id": self.pipeline_run_id,
            "items_processed": self.items_processed,
            "elapsed_seconds": self.elapsed_seconds,
        }
        if self.session_ids:
            d["session_ids"] = self.session_ids
        if self.content_hash:
            d["content_hash"] = self.content_hash
        if self.items:
            d["items"] = self.items
        if self.entry_type:
            d["entry_type"] = self.entry_type
        if self.entry_id:
            d["entry_id"] = self.entry_id
        if self.error:
            d["error"] = self.error
        if self.improve is not None:
            dump = getattr(self.improve, "model_dump", None)
            d["improve"] = dump(mode="json") if callable(dump) else self.improve
        if self.improve_error:
            d["improve_error"] = self.improve_error
        if self.after_run_error:
            d["after_run_error"] = self.after_run_error
        if self.improve_skipped:
            d["improve_skipped"] = self.improve_skipped
        return d

    def _attach_improve_payload(self, payload: dict) -> None:
        """Rebuild ``improve`` / ``improve_error`` / ``after_run_error`` / ``improve_skipped``
        from a server's JSON."""
        if not isinstance(payload, dict):
            return
        improve_payload = payload.get("improve")
        if isinstance(improve_payload, dict) and "stages" in improve_payload:
            try:
                from cognee.modules.improve import ImproveResult

                self.improve = ImproveResult.model_validate(improve_payload)
            except Exception as exc:  # malformed or newer-schema payload: keep the raw dict
                logger.debug("remember: could not parse improve payload (%s)", exc, exc_info=True)
                self.improve = improve_payload  # type: ignore[assignment]
        if payload.get("improve_error"):
            self.improve_error = str(payload["improve_error"])
        if payload.get("after_run_error"):
            self.after_run_error = str(payload["after_run_error"])
        if payload.get("improve_skipped"):
            self.improve_skipped = str(payload["improve_skipped"])

    def __bool__(self):
        """True if status is completed or session_stored."""
        return self.status in ("completed", "session_stored")

    def __await__(self):
        return self._await_impl().__await__()

    async def _await_impl(self):
        """Await the background task if running, then return self.

        The background coroutine handles its own exceptions and writes
        them to ``self.error`` / ``self.status``, so this method never
        re-raises — it just waits for the task to finish.
        """
        if self._task is not None and not self._task.done():
            await asyncio.shield(self._task)
        return self

    @property
    def done(self) -> bool:
        """True if the pipeline has finished (success or failure).

        For session-stored results (no pipeline runs), always True.
        For blocking results (no background task), reflects status.
        For background results, delegates to the asyncio.Task.
        """
        if self._task is not None:
            return self._task.done()
        return self.status != "running"

    def _resolve(self, cognify_result):
        """Extract fields from the cognify() return value.

        Called once when the pipeline finishes. Sets status, dataset_id,
        pipeline_run_id, elapsed_seconds, item info, and stores the raw
        result.
        """
        self.raw_result = cognify_result
        self.elapsed_seconds = time.monotonic() - self._started_at

        if not cognify_result or not isinstance(cognify_result, dict):
            self.status = "completed"
            return

        # cognify returns {dataset_id: PipelineRunInfo}
        # remember() always processes a single dataset, so take the first.
        ds_id, run_info = next(iter(cognify_result.items()))
        self.dataset_id = str(ds_id)
        # A dataset_id-only call leaves dataset_name at its default; the
        # pipeline result knows the real name, so prefer it.
        run_dataset_name = getattr(run_info, "dataset_name", None)
        if run_dataset_name:
            self.dataset_name = run_dataset_name

        if hasattr(run_info, "status"):
            self.status = "errored" if run_info.status == "PipelineRunErrored" else "completed"
            self.after_run_error = getattr(run_info, "after_run_error", None)
            if hasattr(run_info, "pipeline_run_id"):
                self.pipeline_run_id = str(run_info.pipeline_run_id)
        else:
            self.status = "completed"

        # Extract per-item details from the payload (list of Data objects)
        payload = getattr(run_info, "payload", None)
        if payload and isinstance(payload, list):
            for data_item in payload:
                item_info = {}
                if hasattr(data_item, "id"):
                    item_info["id"] = str(data_item.id)
                if hasattr(data_item, "name"):
                    item_info["name"] = data_item.name
                if hasattr(data_item, "content_hash"):
                    item_info["content_hash"] = data_item.content_hash
                if hasattr(data_item, "token_count"):
                    item_info["token_count"] = data_item.token_count
                if hasattr(data_item, "mime_type"):
                    item_info["mime_type"] = data_item.mime_type
                if hasattr(data_item, "data_size"):
                    item_info["data_size"] = data_item.data_size
                if item_info:
                    self.items.append(item_info)

            self.items_processed = len(self.items)
            if self.items and self.items[0].get("content_hash"):
                self.content_hash = self.items[0]["content_hash"]
        else:
            # PipelineRunCompleted carries no `payload` — per-item results live
            # in data_ingestion_info as {"run_info": ..., "data_id": ...} dicts.
            ingestion_info = getattr(run_info, "data_ingestion_info", None)
            if ingestion_info and isinstance(ingestion_info, list):
                processed = 0
                for status, entry_data_ids in iter_ingestion_entries(ingestion_info):
                    if status == "PipelineRunErrored":
                        continue
                    processed += 1
                    self.items.extend({"id": str(data_id)} for data_id in entry_data_ids)
                self.items_processed = processed

    def _fail(self, exc: BaseException):
        """Mark the result as failed with an error message and elapsed time."""
        self.status = "errored"
        self.error = str(exc)
        self.elapsed_seconds = time.monotonic() - self._started_at


async def remember(
    data: Union[
        str,
        list[str],
        UploadFile,
        list[UploadFile],
        DataItem,
        list[DataItem],
        "MemoryEntry",
        MemorySource,
        "PresortReport",
        dict,
    ],
    dataset_name: str = "main_dataset",
    *,
    dataset_id: UUID | None = None,
    session_id: str | None = None,
    chunk_size: int | None = None,
    chunker: Any | None = None,
    custom_prompt: str | None = None,
    run_in_background: bool = False,
    self_improvement: bool = True,
    distillation_mode: DistillationMode | None = None,
    session_ids: list[str] | None = None,
    dry_run: bool | Literal["presort"] = False,
    raise_on_error: bool = True,
    **kwargs: Unpack[RememberKwargs],
) -> Union["RememberResult", "DryRunEstimate", "PresortReport", dict]:
    """Store data in memory with one call; ``recall()`` is the matching read side.

    ``remember()`` is the primary write entrypoint. It combines the low-level
    steps a caller would otherwise sequence by hand, so one call leaves the data
    searchable. It picks one of two modes depending on whether ``session_id`` is
    provided:

    **Without session_id (permanent memory):** runs ``add()`` (loading,
    storage, dataset creation and permission checks), then ``cognify()``
    (chunking, graph extraction, embedding), then ``improve()`` when
    ``self_improvement`` is True (the default). The result is a knowledge
    graph and vector index that ``recall()`` / ``search()`` can query. The
    target is exactly one dataset, created on first use. To cognify several
    datasets at once, or to rebuild memory over data that is already
    stored, call ``cognify()`` directly.

    **With session_id (session memory):** stores the text as a turn in the
    session cache, for conversational or agent memory that should be
    available right away without waiting for graph extraction. The session
    is bound to one dataset by its first write, so later writes and the
    session's searches use that dataset's stores. When ``self_improvement``
    is True, ``improve()`` then bridges the session into the permanent
    graph in the background. The call returns immediately; await the
    result to wait for that bridge. ``IMPROVE_DEBOUNCE_ENTRIES`` /
    ``IMPROVE_DEBOUNCE_SECONDS`` hold the bridge back until enough new
    entries or enough time has accumulated. Session memory needs the
    session cache (``CACHING=true``): without it, plain text is skipped
    with a logged warning and typed session entries raise ``RuntimeError``.

    ``IMPROVE_AUTO_ENABLED=false`` turns automatic improves off in both
    modes (see ``ImproveConfig``).

    Other inputs take dedicated routes from the same entrypoint: typed
    ``MemoryEntry`` objects (Q&A turns, agent trace steps, feedback, skill
    runs) are written straight to the session or graph without add/cognify;
    a ``MemorySource`` imports records from another memory system; a
    ``PresortReport`` ingests its proposed dataset groups;
    ``content_type="skills"`` builds skill nodes.
    While ``cognee.serve(url=...)`` is active, typed entries and ordinary
    remember calls are sent to that instance; ``MemorySource`` imports and
    dry runs raise ``ValueError`` instead. Options the remote request would
    drop (``extractor``, ``summary_method``, ``early_chunk_indexing``,
    ``session_ids``) raise ``ValueError`` too; ``codegraph_config``, its branch
    included, is sent.

    Args:
        data: The data to store: text, file paths, URLs, ``DataItem``s, typed memory
            entries, or FastAPI ``UploadFile`` objects as ``POST /api/v1/remember`` hands
            them in. Plain open file objects (``open(path, "rb")``, ``BytesIO``) are
            not accepted: pass the file's path instead.
        dataset_name: Target dataset. Defaults to ``"main_dataset"``.
        dataset_id: UUID of an existing dataset to target directly. Takes
            precedence over ``dataset_name``. Typed ``MemoryEntry`` payloads
            accept it too and require it for shared datasets; write access is
            checked before anything is cached, and the session is bound to
            that dataset. Not supported for ``MemorySource`` imports, which are
            dataset-name based.
        session_id: Optional session ID. When set to a non-blank id, stores data in
            the session cache instead of the permanent graph. An empty or blank value
            means no session, the same as ``None``; surrounding spaces are removed. A
            value that is not a string raises ``CogneeValidationError``.
        chunk_size: Max tokens per chunk. *None* uses DEFAULT_CHUNK_SIZE when it is
            set, else 2048, or less where the models take less.
        chunker: Text chunking strategy. None uses the chunker DEFAULT_CHUNKER
                 names (TextChunker when unset).
        custom_prompt: Custom prompt for entity extraction.
        run_in_background: If *True*, run as a background task. The add and the cognify
            run are recorded as started before this call answers, so the dataset's
            status shows them in progress at once and ``pipeline_run_id`` is set.
        self_improvement: If *True* (default), automatically runs
            ``improve()`` after cognify to enrich the graph. The outcome lands on
            ``RememberResult.improve`` / ``.improve_error``; a failed
            improve never marks the remember itself as errored.
            ``IMPROVE_AUTO_ENABLED=false`` overrides this to off, and a
            host admission check can decline a single run before it starts
            (``cognee.modules.improve.register_auto_improve_admission``;
            the reason lands on ``RememberResult.improve_skipped``).
        distillation_mode: Choose ``"coding"`` or ``"default"`` for any automatic
            ``improve()`` triggered by this call. Omit to use the host's
            ``DISTILLATION_MODE``. This does not enable automatic improvement
            or set a mode for future calls. For trace capture, set the mode
            on the ``TraceEntry`` itself.
        session_ids: Session IDs handed to that ``improve()`` call so
            their Q&A, agent traces and distilled lessons are bridged
            into the permanent graph in the same run. Only used when
            ``self_improvement=True``.
        dry_run: If *True*, return a stage-level estimate of LLM token usage
            and rough cost without ingesting data or making LLM calls. Only
            supported for permanent add+cognify inputs in local mode. The
            estimate excludes the LLM calls ``improve()`` makes when
            ``self_improvement=True``.
            If ``"presort"``, treat ``data`` as a folder path and return a
            ``PresortReport`` instead of ingesting: junk filtering, duplicate
            clusters, version candidates, potential personal data, per-file
            already-in-cognee status, and proposed dataset groupings.
            Deterministic by default; pass ``use_llm=True`` for LLM
            classification, deeper PII detection, and semantic grouping.
            Apply the report by passing it back: ``remember(report)`` (also
            accepts the saved ``*.presort.json`` path) ingests each proposed
            group into its dataset with ``incremental_loading=True``, honoring
            the report's ``skip_duplicates`` / ``exclude_pii`` /
            ``apply_groups`` settings (overridable via kwargs).
            Pass ``auto_apply=True`` to do both in one call: the report is
            produced (and persisted) and its groups are ingested immediately;
            the returned report carries the ingest outcomes on
            ``report.apply_results`` ({dataset_name: RememberResult}).
            Folder presort is opt-in. Set ``PRESORT_FOLDERS_ENABLED=true`` to
            automatically scan and apply plain folders targeting the default
            dataset without a session/content_type. Code-project directories
            keep the repo route. The environment flag defaults to false.
            Without a configured LLM, presort degrades instead of failing: the
            deterministic scan runs, ``use_llm`` is downgraded, and apply
            stages files with ``add()`` only — each raised as a warning.
        content_type: Set to ``"skills"`` to explicitly ingest SKILL.md
            files as dataset-scoped Skill nodes; ``remember()`` does not
            auto-detect skill paths. ``"code"`` is deprecated: it is a spelling
            of ``codegraph_config={"treat_as_repository": True,
            "include_documents": False}`` (its ``index_vectors=`` and
            ``repo_credentials=`` keywords are keys of that dict), raises a
            ``FutureWarning`` naming it, and behaves the same.
        codegraph_config: Options for the code repositories of this call (see
            ``CodeGraphConfig``), handed to both ``add()`` and ``cognify()``.
            ``index_vectors`` also embeds the code facts, ``repo_credentials``
            clones private repository URLs, ``branch`` clones that branch of the
            repository URLs instead of the remote's default (also with
            ``content_type="code"``; refused for a local path and with
            ``session_id``), and ``include_documents=False``
            skips ingesting the README and docs as ordinary documents.
            Independently, ``extract_first_lessons=True`` asks the host's LLM
            to write lessons from local repository guidance files after indexing.
            This is off by default, even with ``DISTILLATION_MODE=coding``.
            ``treat_as_repository=True`` takes ``data`` as a repository path or
            git URL (or a list of them), also where ``add()`` detects none: an
            ssh remote, a Bitbucket or self-hosted forge URL without ``.git``,
            a source tree with no build manifest. Each such repository is then
            added on its own and the ones stored are built together in one
            pipeline run, which links them to each other. With
            ``run_in_background=True`` or ``raise_on_error=False`` one that
            cannot be cloned or stored is reported on its result item and the
            rest are still built; a build that fails is reported on every
            repository in it. Each is one Data row and one result item
            (``kind="code_repository"``, ``source``, and its ``id`` for
            ``forget(data_id=...)`` once stored, also when it then errored); a
            background result's ``items`` fill in as its repositories run.
            Without their documents the run needs no LLM key and no automatic
            ``improve()`` follows. Not supported with ``session_id``,
            ``content_type``, ``dry_run`` or typed entries. While connected to a
            remote instance the options are sent to it, and declared
            repositories travel as specs the server clones or reads itself.
        skill_improvement: Internal skill-improvement control dict used with
            ``SkillRunEntry`` or ``content_type="skills"``. ``apply=True``
            requires an existing ``proposal_id``.
        raise_on_error: If *True* (default), a blocking permanent remember raises
            when the cognify run fails, and when the step after a completed run
            fails (``AfterRunHookError``, raised only after the automatic
            improve has run). If *False*, the failure is reported on the result
            (``status="errored"`` / ``after_run_error``) instead. With *False*, a
            call that declares its repositories (``codegraph_config``
            ``treat_as_repository``) records a repository that could not be
            added on its result item and builds the rest. Background runs
            always report failures on the result.
        **kwargs: Additional options -- see ``RememberKwargs``. On the
            add+cognify path each option is forwarded to ``add()``,
            ``cognify()``, or both, and an option outside that routing raises
            ``TypeError``. ``branch`` is deprecated: pass
            ``codegraph_config={"branch": ...}``. It still works, with a
            ``FutureWarning``, and acts exactly as that key, except that in-process
            a local directory not declared as a repository is read from its current
            checkout with a warning, as before; passing both raises.

    Returns:
        RememberResult, DryRunEstimate, PresortReport, or dict: a promise-like
        ``RememberResult`` for normal runs; a token/cost estimate when
        ``dry_run=True``; a ``PresortReport`` when ``dry_run="presort"``; and
        ``{dataset_name: RememberResult}`` when a presort report is applied.
        Print a ``RememberResult`` for a summary, await it to block until
        background processing finishes, or inspect ``.status``,
        ``.dataset_id``, ``.items`` (ids of this run's items, usable with
        ``forget(data_id=...)``), ``.improve``, etc. Dataset-wide incremental
        processing omits already-completed content: re-remembering it can return
        ``items == []`` and ``items_processed == 0`` on a successful run. Retain
        earlier item ids or query the dataset when addressing existing content.
        Background start payloads and progress totals also cover pending rows only.

    Example::

        result = await cognee.remember("Einstein was born in Ulm.")
        print(result)
        # RememberResult(status='completed', dataset='main_dataset', elapsed=4.2s)

        # Background mode:
        result = await cognee.remember("data", run_in_background=True)
        print(result)        # status='running'
        await result          # blocks until done
        print(result)        # status='completed'

        # Access raw pipeline result:
        result.raw_result    # {dataset_id: PipelineRunInfo}
    """
    from cognee import __version__ as cognee_version
    from cognee.api.v1.cognify.cognify import drop_deprecated_temporal_cognify
    from cognee.shared.graph_model_utils import resolve_graph_model
    from cognee.shared.utils import send_telemetry

    validate_distillation_mode(distillation_mode)
    # Before any branch reads it: a blank session id is no session.
    session_id = normalize_session_id(session_id)
    drop_deprecated_temporal_cognify(kwargs)
    if kwargs.get("content_type") == "code":
        warnings.warn(CODE_CONTENT_TYPE_DEPRECATION_MESSAGE, FutureWarning, stacklevel=2)
    if kwargs.get("codegraph_config") is not None and (
        dry_run or isinstance(data, (MemorySource, *MEMORY_ENTRY_TYPES))
    ):
        # None of these reaches add() and cognify(), the only readers of the options.
        raise ValueError(
            "codegraph_config is supported only for permanent ingestion: not with dry_run, "
            "memory entries or MemorySource imports."
        )
    # A graph_model schema is checked here, before add() stores anything: in background
    # mode add() and cognify() run after this call returns. cognify() still receives the
    # caller's graph_model as given and builds its own class from it. A typed MemoryEntry
    # never reaches cognify(), so its graph_model is not read and not checked.
    if not isinstance(data, MEMORY_ENTRY_TYPES):
        graph_model_class = resolve_graph_model(kwargs.get("graph_model"))

    # Migration dispatch: a MemorySource streams COGX records from an external
    # memory system (Mem0, Zep/Graphiti, Letta, a COGX archive, ...). The
    # migration loader routes them through add/cognify or direct graph storage
    # depending on the source's fidelity mode.
    if isinstance(data, MemorySource):
        if dry_run:
            raise ValueError("dry_run is not supported for MemorySource imports.")
        if dataset_id is not None:
            raise ValueError(
                "dataset_id is not supported for MemorySource imports; use dataset_name."
            )

        from cognee.api.v1.serve.state import get_remote_client
        from cognee.modules.migration.import_source import import_memory_source

        if get_remote_client() is not None:
            raise ValueError(
                "remember() cannot import a MemorySource while connected to a remote "
                "Cognee instance — the import would write to the local graph, not the "
                "remote one. Call cognee.disconnect() first to import locally, or use "
                "cognee.push() to upload the data to the remote instance."
            )

        if session_id is not None:
            raise ValueError(
                "session_id is not applicable to MemorySource imports; imported "
                "records are stored in the permanent graph, not a session cache."
            )

        with new_span("cognee.api.remember.import") as span:
            span.set_attribute(COGNEE_DATASET_NAME, dataset_name)
            span.set_attribute(COGNEE_OPERATION_MODE, data.mode)
            span.set_attribute("cognee.source_system", data.source_system)
            send_telemetry(
                "cognee.remember.import",
                kwargs.get("user", "sdk"),
                additional_properties={
                    "source_system": data.source_system,
                    "mode": data.mode,
                    "dataset_name": dataset_name,
                    "run_in_background": run_in_background,
                    "cognee_version": cognee_version,
                },
            )
            # index_vectors=False imports the archive's graph without touching
            # the vector/embedding stack (same kwarg the code route uses), so a
            # bundled archive restores with no API key. Vector-independent
            # search (CHUNKS_LEXICAL) still works over such an import.
            graph_only = not kwargs.pop("index_vectors", True)
            return await import_memory_source(
                data,
                dataset_name=dataset_name,
                run_in_background=run_in_background,
                chunk_size=chunk_size,
                chunker=chunker,
                custom_prompt=custom_prompt,
                self_improvement=self_improvement,
                distillation_mode=distillation_mode,
                graph_only=graph_only,
                **kwargs,
            )

    # Typed MemoryEntry dispatch: trace steps, rich QA, feedback, and
    # explicit skill-run scores. These short-circuit the add+cognify path.
    if isinstance(data, MEMORY_ENTRY_TYPES):
        if dry_run:
            raise ValueError("dry_run is supported for add+cognify remember inputs only.")
        if kwargs.get("node_set") is not None:
            data = _entry_with_node_set(data, kwargs["node_set"])
        return await _remember_entry(
            data,
            dataset_name=dataset_name,
            dataset_id=dataset_id,
            session_id=session_id,
            user=kwargs.get("user"),
            skill_improvement=kwargs.get("skill_improvement"),
        )

    # Presort apply: a PresortReport passed as `data` (object, marker dict, or
    # a saved *.presort.json path) ingests the report's proposed groups — the
    # connected second phase of remember(path, dry_run="presort").
    presort_report = _maybe_presort_report(data)
    if presort_report is not None:
        if dry_run:
            raise ValueError("dry_run is not applicable when applying a presort report.")
        if session_id is not None:
            raise ValueError(
                "session_id is not applicable when applying a presort report; presorted "
                "files are ingested into the permanent graph."
            )

        from cognee.modules.presort import apply_presort

        with new_span("cognee.api.remember.presort_apply") as span:
            span.set_attribute(COGNEE_OPERATION_MODE, "presort_apply")
            send_telemetry(
                "cognee.remember.presort_apply",
                kwargs.get("user", "sdk"),
                additional_properties={
                    "groups": len(presort_report.groups),
                    "files": len(presort_report.files),
                    "run_in_background": run_in_background,
                    "cognee_version": cognee_version,
                },
            )
            return await apply_presort(
                presort_report,
                groups=kwargs.get("apply_groups"),
                skip_duplicates=kwargs.get("skip_duplicates"),
                exclude_pii=kwargs.get("exclude_pii"),
                node_set_extra=kwargs.get("node_set_extra"),
                apply_graph=kwargs.get("apply_graph", False),
                graph_dataset=kwargs.get("graph_dataset"),
                user=kwargs.get("user"),
                run_in_background=run_in_background,
                self_improvement=self_improvement,
                distillation_mode=distillation_mode,
                chunk_size=chunk_size,
                chunker=chunker,
                custom_prompt=custom_prompt,
                session_ids=session_ids,
                raise_on_error=raise_on_error,
                **{
                    key: value
                    for key, value in kwargs.items()
                    if key in (_ADD_ONLY | _COGNIFY_ONLY | _SHARED) - {"user", "run_in_background"}
                },
            )

    # Automatic presort requires an explicit environment opt-in.
    if dry_run is False and _should_auto_presort(
        data, dataset_name, dataset_id, session_id, kwargs
    ):
        logger.info("remember: presorting folder input (PRESORT_FOLDERS_ENABLED is enabled)")
        dry_run = "presort"
        kwargs.setdefault("auto_apply", True)

    # Presort analyze: scan a folder and return a PresortReport instead of
    # ingesting — duplicates, version candidates, potential personal data,
    # already-in-cognee status, and proposed dataset groupings.
    if dry_run == "presort":
        if session_id is not None:
            raise ValueError("dry_run='presort' is not applicable to session memory.")
        if kwargs.get("content_type"):
            raise ValueError("dry_run='presort' is supported for folder inputs only.")

        from cognee.api.v1.serve.state import get_remote_client

        if get_remote_client() is not None:
            raise ValueError(
                "dry_run='presort' scans the local filesystem and is not supported while "
                "connected to a remote Cognee instance. Call cognee.disconnect() first."
            )
        # A presort scans a server folder: the same gate as any server path.
        require_server_path_access()

        from cognee.modules.presort import run_presort

        with new_span("cognee.api.remember.presort") as span:
            span.set_attribute(COGNEE_OPERATION_MODE, "presort")
            send_telemetry(
                "cognee.remember.presort",
                kwargs.get("user", "sdk"),
                additional_properties={
                    "use_llm": bool(kwargs.get("use_llm", False)),
                    "cognee_version": cognee_version,
                },
            )
            report = await run_presort(
                data,
                include_subdirectories=kwargs.get("include_subdirectories", True),
                use_llm=kwargs.get("use_llm", False),
                detect_pii=kwargs.get("detect_pii", True),
                check_existing=kwargs.get("check_existing", True),
                relationship_spec=kwargs.get("relationship_spec"),
                dataset_prefix=kwargs.get("dataset_prefix", ""),
                max_sample_bytes=kwargs.get("max_sample_bytes", 65536),
                user=kwargs.get("user"),
            )
            if not kwargs.get("auto_apply", False):
                return report

            # auto_apply: ingest the proposed groups immediately, in the same
            # call. The report was already persisted, so the analyze result is
            # never lost; ingest outcomes ride back on report.apply_results.
            from cognee.modules.presort import apply_presort

            report.apply_results = await apply_presort(
                report,
                groups=kwargs.get("apply_groups"),
                skip_duplicates=kwargs.get("skip_duplicates"),
                exclude_pii=kwargs.get("exclude_pii"),
                node_set_extra=kwargs.get("node_set_extra"),
                apply_graph=kwargs.get("apply_graph", False),
                graph_dataset=kwargs.get("graph_dataset"),
                user=kwargs.get("user"),
                run_in_background=run_in_background,
                self_improvement=self_improvement,
                distillation_mode=distillation_mode,
                chunk_size=chunk_size,
                chunker=chunker,
                custom_prompt=custom_prompt,
                session_ids=session_ids,
                raise_on_error=raise_on_error,
                **{
                    key: value
                    for key, value in kwargs.items()
                    if key in (_ADD_ONLY | _COGNIFY_ONLY | _SHARED) - {"user", "run_in_background"}
                },
            )
            return report

    if dry_run:
        if session_id is not None:
            raise ValueError("dry_run is supported for permanent add+cognify remember inputs only.")
        if kwargs.get("content_type"):
            raise ValueError("dry_run is supported for standard add+cognify remember inputs only.")

        from cognee.modules.cognify.config import (
            GLINER_DEMO_EXTRACTOR,
            get_cognify_config,
            resolve_extractor,
            resolve_summary_method,
        )

        if (
            resolve_extractor(kwargs.get("extractor"), get_cognify_config())
            == GLINER_DEMO_EXTRACTOR
        ):
            raise ValueError(
                "dry_run estimates the LLM extraction pipeline only; it has no cost model "
                "for the gliner_demo extractor."
            )

        from cognee.api.v1.serve.state import get_remote_client

        if get_remote_client() is not None:
            raise ValueError(
                "dry_run is not supported while connected to a remote Cognee instance. "
                "Call cognee.disconnect() to estimate locally."
            )

        from cognee.infrastructure.llm import resolve_chunk_size
        from cognee.modules.chunking.chunker_registry import resolve_chunker
        from cognee.modules.cognify.estimator import estimate_remember_dry_run

        return await estimate_remember_dry_run(
            data,
            chunker=resolve_chunker(chunker),
            chunk_size=await resolve_chunk_size(chunk_size),
            graph_model=graph_model_class,
            custom_prompt=custom_prompt,
            summary_method=resolve_summary_method(
                kwargs.get("summary_method"), get_cognify_config()
            ),
        )

    if session_id is not None and kwargs.get("extractor") is not None:
        raise ValueError("extractor is not supported when session_id is provided.")
    if session_id is not None and kwargs.get("summary_method") is not None:
        raise ValueError("summary_method is not supported when session_id is provided.")
    codegraph_config = kwargs.get("codegraph_config")
    if session_id is not None and (
        kwargs.get("branch") is not None
        or (isinstance(codegraph_config, dict) and codegraph_config.get("branch") is not None)
    ):
        # The session path never calls add(), so the branch would be dropped silently.
        raise ValueError("branch is not supported when session_id is provided.")
    if session_id is not None and kwargs.get("data_item_executor") is not None:
        # The session path runs no pipeline over data items.
        raise ValueError("data_item_executor is not supported when session_id is provided.")

    data_size = _estimate_data_size(data)
    item_count = len(data) if isinstance(data, list) else 1
    mode = "session" if session_id else "permanent"

    with new_span("cognee.api.remember") as span:
        span.set_attribute(COGNEE_DATASET_NAME, dataset_name)
        span.set_attribute(COGNEE_OPERATION_MODE, mode)
        span.set_attribute(COGNEE_DATA_SIZE_BYTES, data_size)
        span.set_attribute(COGNEE_DATA_ITEM_COUNT, item_count)
        if session_id:
            span.set_attribute(COGNEE_SESSION_ID, session_id)

        send_telemetry(
            "cognee.remember",
            kwargs.get("user", "sdk"),
            additional_properties={
                "mode": mode,
                "dataset_name": dataset_name,
                "dataset_id": str(dataset_id) if dataset_id else "",
                "data_size_bytes": data_size,
                "item_count": item_count,
                # Session ids are caller-chosen and can carry user data; only a
                # fingerprint leaves the process (A6) — hashed centrally by
                # send_telemetry (TELEMETRY_SANITIZED_PROPERTIES), the same
                # rule every other event's session_id goes through.
                "session_id": session_id or "",
                "session_ids": ",".join(session_ids or []),
                "self_improvement": self_improvement,
                "run_in_background": run_in_background,
                "cognee_version": cognee_version,
            },
        )

        return await _remember_inner(
            data,
            dataset_name,
            dataset_id=dataset_id,
            session_id=session_id,
            chunk_size=chunk_size,
            chunker=chunker,
            custom_prompt=custom_prompt,
            run_in_background=run_in_background,
            self_improvement=self_improvement,
            distillation_mode=distillation_mode,
            session_ids=session_ids,
            span=span,
            raise_on_error=raise_on_error,
            **kwargs,
        )


def _skill_materialize_root(dataset_id: UUID) -> Path:
    """Stable on-disk base for materialized skills, per dataset.

    Inline text and uploaded SKILL.md files are staged here so that
    ``skill.source_dir`` (which feeds ``_scoped_skill_id``) is deterministic
    across re-ingests. A fresh random tempdir would mint a new skill id on every
    call and duplicate the Skill node in the graph. The system temp dir is always
    an allowed skill source root (see ``_configured_skill_source_roots``).
    """
    import tempfile
    from pathlib import Path as _Path

    key = hashlib.sha256(str(dataset_id).encode("utf-8")).hexdigest()[:16]
    return _Path(tempfile.gettempdir()) / f"cognee-skills-{key}"


def _materialize_inline_skill(skills_text, skill_name, materialize_root):
    """Write inline SKILL.md markdown into a deterministic ``<slug>/SKILL.md`` folder.

    The no-code companion to the file-upload skills path: callers can pass the
    SKILL.md body as a string (e.g. from an n8n field) instead of uploading a
    file. The parser derives the skill name from the parent directory, so the
    file is nested under ``<slug>/`` under the given materialization root.
    Returns the materialization root.
    """
    from pathlib import Path as _Path

    slug = _Path((skill_name or "skill").strip() or "skill").name
    skill_dir = _Path(materialize_root) / slug
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        skills_text if isinstance(skills_text, str) else str(skills_text),
        encoding="utf-8",
    )
    return _Path(materialize_root)


async def _remember_inner(
    data,
    dataset_name,
    *,
    dataset_id=None,
    session_id,
    chunk_size,
    chunker,
    custom_prompt,
    run_in_background,
    self_improvement,
    session_ids,
    span,
    distillation_mode: DistillationMode | None = None,
    raise_on_error: bool = True,
    **kwargs,
) -> "RememberResult":
    from cognee.api.v1.serve.state import get_remote_client

    # Before any config or database access: a mistyped option fails here, not
    # after add() stored the data.
    codegraph_config = validate_codegraph_config(kwargs.pop("codegraph_config", None))

    client = get_remote_client()
    # The deprecated branch argument becomes the key on the paths that never hand
    # plain data to add(). The plain path forwards it to add() as itself (_ADD_ONLY).
    if "branch" in kwargs and (
        client is not None
        or kwargs.get("content_type") == "code"
        or codegraph_config.get("treat_as_repository")
    ):
        codegraph_config = apply_branch_argument(codegraph_config, kwargs.pop("branch"))
    if client is not None:
        if kwargs.get("extractor") is not None:
            # client.remember() whitelists its form fields and would silently
            # drop the extractor choice, so an explicit one has to raise.
            raise ValueError(
                "extractor is not supported while connected to a remote Cognee "
                "instance. Call cognee.disconnect() to choose the extractor locally."
            )
        if kwargs.get("summary_method") is not None:
            # Same as extractor: client.remember() would drop it.
            raise ValueError(
                "summary_method is not supported while connected to a remote Cognee "
                "instance. Call cognee.disconnect() to choose the summary method locally."
            )
        if kwargs.get("early_chunk_indexing") is not None:
            # Same as extractor: the remote runs its own setting, and
            # client.remember() would drop this one, as cognify() refuses it.
            raise ValueError(
                "early_chunk_indexing is not supported while connected to a remote Cognee "
                "instance. Call cognee.disconnect() to choose it locally."
            )
        if kwargs.get("data_item_executor") is not None:
            # Same as extractor: an executor is an object of this process, and
            # client.remember() would drop it.
            raise ValueError(
                "data_item_executor is not supported while connected to a remote Cognee "
                "instance. Call cognee.disconnect() to run the pipeline locally."
            )
        if session_ids:
            # Same discipline as extractor: POST /remember carries no
            # session_ids field, so forwarding would silently drop them.
            raise ValueError(
                "session_ids is not supported while connected to a remote Cognee "
                "instance. Call cognee.disconnect(), or call improve() with the "
                "session ids after the remote remember finishes."
            )
        if kwargs.get("content_type") == "code" and kwargs.get("repo_credentials") is not None:
            # content_type "code" goes as itself, but client.remember() sends no
            # repo_credentials field: the token rides in codegraph_config, where
            # the server reads it, checked against the config as it is locally.
            token = _code_content_type_config(
                codegraph_config, None, kwargs.pop("repo_credentials")
            )["repo_credentials"]
            codegraph_config = {**codegraph_config, "repo_credentials": token}
        span.set_attribute(COGNEE_OPERATION_MODE, "cloud")
        if distillation_mode is not None:
            kwargs["distillation_mode"] = distillation_mode
        return await client.remember(
            data,
            dataset_name,
            dataset_id=dataset_id,
            session_id=session_id,
            chunk_size=chunk_size,
            custom_prompt=custom_prompt,
            run_in_background=run_in_background,
            self_improvement=self_improvement,
            # Only what the remote would do differently: the client refuses a
            # server that predates the field, which a config restating the
            # defaults must not trip. content_type "code" goes as itself and is
            # read as its config there.
            codegraph_config={
                **add_codegraph_options(codegraph_config),
                **cognify_codegraph_options(codegraph_config),
            },
            **kwargs,
        )

    # Fail loudly on inconsistent LLM/embedding provider config before any DB
    # or ingestion work — otherwise the mismatch surfaces minutes later as an
    # opaque auth error mid-cognify. Cheap (no network), once per process.
    # needs_llm comes from the same resolution cognify() will make for this
    # call, so the gate and the pipeline it guards cannot disagree.
    from cognee.modules.cognify.config import (
        default_pipeline_needs_llm,
        get_cognify_config,
        resolve_extractor,
        resolve_summary_method,
    )
    from cognee.modules.preflight import validate_provider_config

    if kwargs.get("content_type") == "code":
        # A deprecated spelling of codegraph_config (SDK-793): the call takes the
        # path of a caller that passed the config itself.
        if session_id is not None:
            raise ValueError(
                "session_id is not applicable to content_type='code'; code graphs are "
                "stored in the permanent graph, not a session cache."
            )
        kwargs.pop("content_type")
        codegraph_config = _code_content_type_config(
            codegraph_config,
            kwargs.pop("index_vectors", None),
            kwargs.pop("repo_credentials", None),
        )
    if codegraph_config and (session_id or kwargs.get("content_type")):
        # Only add() and cognify() read it: the session cache and the skills
        # route would drop it silently.
        raise ValueError(
            "codegraph_config is supported only for permanent ingestion, not with "
            "session_id or content_type."
        )
    declared_repositories = bool(codegraph_config.get("treat_as_repository"))
    code_only = declared_repositories and codegraph_config.get("include_documents") is False

    if code_only:
        # Declared repositories without their documents run enola only: no LLM and
        # no graph extractor, so none is resolved. Keyless installs without gliner2
        # would otherwise fail the extractor gate for a pipeline that never uses it.
        validate_provider_config(needs_llm=False)
    else:
        cognify_config = get_cognify_config()
        # Like the extractor below, a misspelled summary_method raises before
        # add() stores anything, not in cognify() after it.
        resolve_summary_method(kwargs.get("summary_method"), cognify_config)
        validate_provider_config(
            needs_llm=default_pipeline_needs_llm(
                resolve_extractor(kwargs.get("extractor"), cognify_config)
            )
        )

    # Run vector migrations lazily on the first local SDK call.
    # This ensures stale LanceDB schemas are migrated before any
    # writes, even when the API server was never started. Scoped to the
    # dataset this call targets (dataset_id override, else dataset_name). A
    # plain session write targets the session's bound dataset, known only once
    # the binding is resolved, so it takes the gate there instead.
    from cognee.modules.migrations.startup import run_migrations_and_block

    session_write = bool(session_id) and not kwargs.get("content_type")
    if not session_write:
        await run_migrations_and_block(dataset_id or dataset_name, kwargs.get("user"))

    # Normalize "" to None — HTML forms and Swagger UI submit untouched
    # optional fields as empty strings.
    content_type = kwargs.pop("content_type", None) or None
    skill_improvement = kwargs.pop("skill_improvement", None)
    # Pop skills-only kwargs so they don't reach the add()/cognify() kwarg router,
    # which rejects unknown keys. The router always forwards these (as None for a
    # normal remember), so they must be consumed here regardless of content_type.
    skills_text = kwargs.pop("skills_text", None)
    skill_name = kwargs.pop("skill_name", None)
    # content_type="code" consumed its own above; anywhere else they are refused.
    index_vectors = kwargs.pop("index_vectors", None)
    repo_credentials = kwargs.pop("repo_credentials", None)

    def _requested_node_set(default: str) -> str:
        requested_node_set = kwargs.get("node_set") or [default]
        if isinstance(requested_node_set, str):
            return requested_node_set
        if requested_node_set:
            return requested_node_set[0]
        return default

    if content_type not in (None, "skills"):
        raise ValueError("Unsupported remember content_type. Supported values: 'skills', 'code'.")
    if skill_improvement is not None and content_type != "skills":
        raise ValueError(
            "skill_improvement is supported only for SkillRunEntry or content_type='skills'."
        )
    if index_vectors is not None:
        raise ValueError(
            "index_vectors is supported only for content_type='code'; pass "
            "codegraph_config={'index_vectors': ...} instead."
        )
    if repo_credentials is not None:
        raise ValueError(
            "repo_credentials is supported only for content_type='code'; pass "
            "codegraph_config={'repo_credentials': ...} instead."
        )
    if declared_repositories:
        from cognee.tasks.code_graph.code_repo import (
            refuse_branch_for_local_specs,
            require_access_for_declared_repositories,
            split_repository_spec,
        )
        from cognee.tasks.code_graph.resolve_repo import is_remote_repo

        # Each spec plain, or in a DataItem carrying the label, external_metadata
        # and node_set for that repository.
        repo_specs = data if isinstance(data, list) else [data]
        bare_specs = [split_repository_spec(spec)[0] for spec in repo_specs]
        if not bare_specs or not all(isinstance(spec, (str, Path)) for spec in bare_specs):
            raise ValueError(
                "codegraph_config treat_as_repository (content_type='code') expects a "
                "repository path or git URL (or a list of them, each plain or in a "
                "DataItem) as data."
            )

        # Before the dataset is resolved below, so a refused local path creates none.
        require_access_for_declared_repositories(bare_specs)
        # Here, not only in _remember_repositories: that check is skipped when
        # failures are isolated (the HTTP route, background runs).
        refuse_branch_for_local_specs(bare_specs, codegraph_config.get("branch"))

        # Before any clone starts, and before run_in_background hands the clones to a
        # task: a refusal there would reach only the log, not the caller. ssh remotes
        # are not URLs to the check every other input takes below.
        if any(is_remote_repo(spec) for spec in bare_specs):
            from cognee.tasks.code_graph.resolve_repo import CodeRepositoryError
            from cognee.tasks.web_scraper.ssrf_protection import (
                SSRFProtectionError,
                require_http_requests_allowed,
            )

            try:
                require_http_requests_allowed()
            except SSRFProtectionError as error:
                raise CodeRepositoryError(
                    message=error.message, status_code=error.status_code
                ) from error

    if content_type == "skills":
        import shutil
        from pathlib import Path as _Path

        from cognee.context_global_variables import set_database_global_context_variables
        from cognee.modules.engine.operations.setup import setup
        from cognee.modules.tools import add_skills

        await setup()

        user = kwargs.get("user")
        dataset_ref = dataset_id or dataset_name
        user, authorized_datasets = await resolve_authorized_user_datasets(dataset_ref, user)
        dataset = authorized_datasets[0]

        skills_node_set = _requested_node_set("skills")
        owner_id = getattr(dataset, "owner_id", None) or getattr(user, "id", None)
        if owner_id is None:
            raise ValueError("Skill ingestion requires a dataset owner or user.")

        # HTTP callers (CloudClient + Swagger) deliver SKILL.md content as
        # UploadFile/file-like objects, not paths. add_skills reads paths from
        # the local filesystem, so materialize the uploads into a stable
        # per-dataset temp dir before handing off. Local SDK callers continue to
        # pass a path.
        skill_source: Any = data
        normalized_uploads: list = []
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, (str, _Path)) and hasattr(item, "read"):
                    normalized_uploads.append(item)
        elif data is not None and not isinstance(data, (str, _Path)) and hasattr(data, "read"):
            normalized_uploads.append(data)

        # A deterministic root keeps skill.source_dir (and therefore the
        # _scoped_skill_id uuid5) stable across re-ingests, so re-ingesting an
        # edited SKILL.md upserts the existing Skill node instead of creating a
        # duplicate.
        materialize_root: _Path | None = None
        if normalized_uploads or skills_text:
            root = _skill_materialize_root(dataset.id)
            materialize_root = root

            if normalized_uploads:
                # Resolve only the parent so a symlink at the dataset folder is checked too.
                base = root.parent.resolve() / root.name
                # A rejected batch must not leave files for the next upload to ingest.
                destinations = []
                for upload in normalized_uploads:
                    rel_name = (
                        getattr(upload, "filename", None)
                        or getattr(upload, "name", None)
                        or "SKILL.md"
                    )
                    # Recognize both separators and Windows drive prefixes on every host.
                    rel = PureWindowsPath(rel_name)
                    if rel.anchor or not rel.parts or ".." in rel.parts or ":" in str(rel):
                        raise ValueError("Invalid skill filename")
                    dest = base.joinpath(*rel.parts).resolve()
                    if base not in dest.parents:
                        raise ValueError("Invalid skill filename")
                    destinations.append((upload, dest))

                for upload, dest in destinations:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    # UploadFile.read() is async; plain file-like .read() is sync.
                    read_result = upload.read()
                    payload = (
                        await read_result if hasattr(read_result, "__await__") else read_result
                    )
                    if isinstance(payload, str):
                        payload = payload.encode("utf-8")
                    dest.write_bytes(payload or b"")
                skill_files = list(root.rglob("SKILL.md"))
                if skill_files:
                    skill_source = root
                else:
                    raw_files = [path for path in root.rglob("*") if path.is_file()]
                    if raw_files:
                        canonical_root = root / "__canonical_skills__"
                        for index, raw_file in enumerate(raw_files):
                            target_dir = canonical_root / f"skill-{index:04d}"
                            target_dir.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(raw_file, target_dir / "SKILL.md")
                        skill_source = canonical_root
                    else:
                        skill_source = root
            else:
                # No-code path: inline SKILL.md markdown supplied as a string
                # instead of an uploaded file. Reuses the same add_skills
                # pipeline as the upload path.
                skill_source = _materialize_inline_skill(skills_text, skill_name, root)

        try:
            async with set_database_global_context_variables(dataset.id, owner_id):
                skills = await add_skills(
                    skill_source,
                    node_set=skills_node_set,
                    user=user,
                    dataset=dataset,
                )
        finally:
            if materialize_root is not None:
                shutil.rmtree(materialize_root, ignore_errors=True)
        result = RememberResult(
            status="completed",
            dataset_name=dataset.name,
            dataset_id=str(dataset.id),
            session_ids=None,
        )
        result.elapsed_seconds = time.monotonic() - result._started_at
        result.items_processed = len(skills)
        result.items = [
            {"name": s.name, "kind": "skill", "declared_tools": s.declared_tools} for s in skills
        ]
        if skill_improvement is not None:
            from cognee.modules.memify.skill_improvement import improve_skill_from_config

            proposal = await improve_skill_from_config(
                skill_improvement, dataset=dataset, user=user
            )
            if proposal is not None:
                result.items.append(
                    {
                        "kind": "skill_improvement_proposal",
                        "proposal_id": proposal.proposal_id,
                        "skill_name": proposal.skill_name,
                        "status": proposal.status,
                    }
                )
        return result

    from cognee.api.v1.add import add
    from cognee.api.v1.cognify import cognify

    # Route kwargs to add(), cognify(), or both
    remaining = dict(kwargs)
    add_kwargs = {}
    cognify_kwargs = {}
    shared_kwargs = {}

    for key in list(remaining):
        if key in _SHARED:
            shared_kwargs[key] = remaining.pop(key)
        elif key in _ADD_ONLY:
            add_kwargs[key] = remaining.pop(key)
        elif key in _COGNIFY_ONLY:
            cognify_kwargs[key] = remaining.pop(key)

    if remaining:
        raise TypeError(f"Unexpected keyword arguments: {', '.join(remaining)}")

    if codegraph_config:
        shared_kwargs["codegraph_config"] = codegraph_config

    if not session_id and not declared_repositories:
        # Permanent memory: decide caller strings before anything is written, so a
        # refused path leaves no dataset or operation record behind. add() screens
        # again; a screened item passes through unchanged. Session memory stores
        # text and never reads a path, and declared repository specs took their
        # own gate above (an ssh remote is not a server path).
        data = screen_server_paths(data)

    # Ensure database is initialized (same as add() does internally).
    # Must run before get_default_user() which queries the DB.
    from cognee.modules.engine.operations.setup import setup

    await setup()

    async with record_operation("remember") as operation_context:
        # Resolve user early so we can use it for session init
        user = shared_kwargs.get("user")
        if user is None:
            from cognee.modules.users.methods import get_default_user

            user = await get_default_user()
            shared_kwargs["user"] = user
        operation_context.set_user(user)

        # Build the result object — starts as "running"
        if session_id and (dataset_id or dataset_name):
            # A session write targets the session's dataset, by the same rule as a
            # typed entry: a bound session keeps its dataset (a disagreeing
            # dataset_id or non-default dataset_name is refused), an unbound one
            # resolves or creates dataset_name. The session's search turns read
            # its Q&A vectors from that dataset's store only.
            user, session_dataset, _ = await _resolve_entry_dataset(
                session_id=session_id,
                dataset_name=dataset_name,
                dataset_id=_dataset_uuid(dataset_id),
                user=user,
            )
            dataset_id, dataset_name = session_dataset.id, session_dataset.name
        elif declared_repositories:
            # By id or by name, before the run starts: the result names the dataset
            # a dataset_id-only call wrote to, and an id that does not exist or is
            # not writable raises here, not inside a background task.
            user, repository_datasets = await resolve_authorized_user_datasets(
                dataset_id or dataset_name, user
            )
            dataset_id, dataset_name = repository_datasets[0].id, repository_datasets[0].name
        elif not dataset_id and dataset_name:
            # Create dataset if it doesn't exist
            user, dataset_id = await resolve_authorized_user_datasets(dataset_name, user)
            dataset_id = dataset_id[0].id if dataset_id else None

        if session_write:
            # The migration gate, deferred from above: block on the dataset the
            # session write actually targets, before anything is written to it.
            await run_migrations_and_block(dataset_id, user)

        if dataset_id:
            operation_context.set_dataset(dataset_id)

        # Asked before the session debounce below is consulted: a bridge that
        # never starts must not spend the debounce window.
        auto_improve, improve_skipped = await _auto_improve_gate(
            self_improvement, user, dataset_id, session_id or None, session_ids
        )

        # Session memory: store in session cache, then optionally bridge to graph
        if session_id:
            operation_context.set_session_ids([session_id])
            await _add_to_session(
                session_id, data, user, node_set=add_kwargs.get("node_set"), dataset_id=dataset_id
            )
            result = RememberResult(
                status="session_stored",
                dataset_name=dataset_name,
                dataset_id=str(dataset_id) if dataset_id else None,
                session_ids=[session_id],
            )
            result.elapsed_seconds = time.monotonic() - result._started_at
            result.improve_skipped = improve_skipped

            # Debounce (B6): bridge only after enough new entries or enough time
            # since the last automatic improve for this session. The default
            # thresholds (1 entry, 0 seconds) fire every time and read nothing.
            bridge = auto_improve
            if bridge:
                bridge = await _session_improve_due(session_id, user)
            operation_context.set_background(bridge)

            # Bridge session data to permanent graph in the background
            if bridge:
                from cognee.api.v1.improve import improve

                async def _session_improve():
                    from cognee.modules.operations import ORIGIN_BACKGROUND, operation_origin_scope

                    try:
                        # System-initiated continuation, not a direct user call:
                        # its records carry origin="background".
                        with operation_origin_scope(ORIGIN_BACKGROUND):
                            result.improve = await improve(
                                dataset=dataset_id,
                                session_ids=[session_id],
                                user=user,
                                distillation_mode=distillation_mode,
                            )
                        result.improve_error = _improve_error_text(result.improve)
                        if result.improve_error:
                            logger.warning(
                                "remember: session improve reported errors (non-fatal): %s",
                                result.improve_error,
                            )
                        else:
                            logger.info(
                                "remember: session '%s' bridged to permanent graph", session_id
                            )
                    except Exception as exc:
                        # The session write already succeeded; the failed bridge is
                        # recorded, never promoted to the remember's status.
                        result.improve_error = str(exc)
                        logger.warning(
                            "remember: session improve failed (non-fatal): %s", exc, exc_info=True
                        )

                result._task = _anchor_background_task(asyncio.create_task(_session_improve()))

            return result

        from cognee.tasks.web_scraper.ssrf_protection import require_http_requests_allowed_for

        # Before the run starts: add() checks too, but with run_in_background it runs
        # inside the background task, where a refusal would never reach the caller.
        require_http_requests_allowed_for(data)

        # Before add() too: a DEFAULT_CHUNKER that names no registered chunker must
        # not leave a stored document that cognify() then refuses to cut.
        from cognee.modules.chunking.chunker_registry import resolve_chunker

        chunker = resolve_chunker(chunker)

        if run_in_background:
            # Background runs must not depend on caller/request-scoped stream lifetimes.
            # Materialize stream-like inputs into owned in-memory buffers up front,
            # and before the runs are reserved: nothing that can fail comes after.
            from cognee.tasks.ingestion.utils import materialize_stream_for_background

            data = await materialize_stream_for_background(data)

        # The add and the cognify run are recorded as started here, before either
        # pipeline is reached: both run inside the task below, which in the
        # background starts after this call has answered, and until each had written
        # its own start a status poll showed the dataset's previous runs as its
        # state. The rows are written for the dataset, so a dataset_id the caller
        # passed is write-checked first, as add() checks it, behind the same
        # migration gate as add()'s and cognify()'s first write. add(), cognify()
        # and improve() are still handed the dataset as the caller named it; a
        # reserved run refuses a pipeline over any other dataset.
        from cognee.modules.migrations.startup import run_migrations_and_block

        await run_migrations_and_block(dataset_id or dataset_name, user)
        _, dataset = await resolve_authorized_user_dataset(
            dataset_name=dataset_name, dataset_id=dataset_id, user=user
        )
        # Declared repositories are added one call per repository, so each gets an
        # add run of its own; the build that follows is one cognify run.
        add_count = len(repo_specs) if declared_repositories else 1
        reserved_runs: list[ReservedPipelineRun] = []
        try:
            for pipeline_name in [ADD_PIPELINE_NAME] * add_count + [COGNIFY_PIPELINE_NAME]:
                reserved_runs.append(await reserve_pipeline_run(pipeline_name, dataset.id, user))
        except BaseException as error:
            await fail_unstarted_runs(reserved_runs, error)
            raise
        *add_runs, cognify_run = reserved_runs

        result = RememberResult(
            status="running",
            dataset_name=dataset_name,
            dataset_id=str(dataset.id),
            session_ids=session_ids,
        )
        result.improve_skipped = improve_skipped
        # The cognify run is the one callers follow; its id is known from here on.
        result.pipeline_run_id = str(cognify_run.pipeline_run_id)

        if declared_repositories:
            from cognee import __version__ as cognee_version
            from cognee.shared.utils import send_telemetry

            send_telemetry(
                "cognee.remember.code_graph",
                user,
                additional_properties={
                    "dataset_name": dataset_name,
                    "repository_count": len(repo_specs),
                    "index_vectors": bool(codegraph_config.get("index_vectors")),
                    "run_in_background": run_in_background,
                    "cognee_version": cognee_version,
                },
            )

        async def _run_repositories():
            await _remember_repositories(
                result,
                repo_specs,
                dataset_name=dataset_name,
                dataset_id=dataset_id,
                codegraph_config=codegraph_config,
                add_kwargs={**shared_kwargs, **add_kwargs},
                cognify_kwargs={
                    "chunker": chunker,
                    "chunk_size": chunk_size,
                    "custom_prompt": custom_prompt,
                    **shared_kwargs,
                    **cognify_kwargs,
                },
                # A background run has nowhere to raise, and raise_on_error=False
                # asks for failures on the result: either way one failing
                # repository must not stop the rest.
                isolate_failures=run_in_background or not raise_on_error,
                add_runs=add_runs,
                cognify_run=cognify_run,
            )
            # Declared repositories without their documents store no chunks,
            # entities or sessions, so the improve stages have nothing to enrich.
            if auto_improve and not code_only:
                await _run_auto_improve(
                    result,
                    dataset_id or dataset_name,
                    user,
                    session_ids,
                    distillation_mode=distillation_mode,
                )

        # Permanent memory: add + cognify (+ optional improve)
        async def _run():
            if declared_repositories:
                await _run_repositories()
                return
            await add(
                data=data,
                dataset_name=dataset_name,
                dataset_id=dataset_id,
                reserved_run=add_runs[0],
                **shared_kwargs,
                **add_kwargs,
            )

            datasets_arg = [dataset_name] if dataset_id is None else [dataset_id]

            after_run_hook_error: AfterRunHookError | None = None
            try:
                cognify_result = await cognify(
                    datasets=datasets_arg,
                    chunker=chunker,
                    chunk_size=chunk_size,
                    custom_prompt=custom_prompt,
                    run_in_background=False,
                    # Loud-by-default: a failed build raises CognifyFailedError
                    # (typed, classified, with a remedy) out of blocking remember()
                    # instead of returning a silently "errored" result nobody
                    # inspects. In background remember() a raise has nowhere to go
                    # and would skip _resolve(), losing pipeline_run_id/dataset_id/
                    # raw_result — so take the errored-run-info path there and let
                    # _resolve() record the failure on the result.
                    raise_on_error=raise_on_error and not run_in_background,
                    reserved_run=cognify_run,
                    **shared_kwargs,
                    **cognify_kwargs,
                )
            except AfterRunHookError as error:
                # The data is stored and cognified; only the step after the run
                # failed. The run is resolved and improve still runs, then the
                # error is raised. _resolve reads the reason off the run
                # (``after_run_error``), as it does when raise_on_error=False
                # returned it instead of raising.
                after_run_hook_error = error
                cognify_result = error.run_info

            result._resolve(cognify_result)

            if auto_improve:
                await _run_auto_improve(
                    result,
                    dataset_id or dataset_name,
                    user,
                    session_ids,
                    distillation_mode=distillation_mode,
                )

            if after_run_hook_error is not None:
                raise after_run_hook_error

        async def _run_reserved():
            """``_run``, closing with its failure whichever reserved run it never reached
            (a failed add() leaves the cognify run unstarted)."""
            try:
                await _run()
            except BaseException as error:
                await fail_unstarted_runs(reserved_runs, error)
                raise

        if session_ids:
            operation_context.set_session_ids(session_ids)

        if run_in_background:
            # outcome="succeeded" on this row means "accepted and started"
            # (SDK-399: background launches record the launch, not the work).
            operation_context.set_background(True)

            async def _remember_background():
                try:
                    await _run_reserved()
                except Exception as exc:
                    result._fail(exc)
                    logger.exception("Background remember failed")

            result._task = _anchor_background_task(asyncio.create_task(_remember_background()))
            return result

        # Blocking mode
        operation_context.set_background(False)
        try:
            await _run_reserved()
        except Exception as exc:
            result._fail(exc)
            raise

        return result
