import asyncio
import warnings
from functools import partial
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel

from cognee.exceptions import CogneeValidationError
from cognee.infrastructure.databases.vector.compact_vector_store import compact_vector_store
from cognee.infrastructure.databases.vector.embeddings.config import EmbeddingConfig
from cognee.infrastructure.engine import DataPoint
from cognee.infrastructure.llm import resolve_chunk_size
from cognee.infrastructure.llm.config import LLMConfig
from cognee.modules.chunking.chunker_registry import resolve_chunker
from cognee.modules.chunking.TextChunker import TextChunker
from cognee.modules.cognify.chunking_tasks import build_chunking_tasks, resolve_chunks_per_batch
from cognee.modules.cognify.config import (
    GLINER_DEMO_EXTRACTOR,
    ensure_extractor_runtime,
    get_cognify_config,
    resolve_extractor,
    resolve_summary_method,
)
from cognee.modules.cognify.memory_pipelines import run_memory_pipelines
from cognee.modules.cognify.rollback import cognify_rollback_handler
from cognee.modules.cognify.routing import CODE_ROUTES, CognifyRoute, cognify_route_for
from cognee.modules.data.models import Data
from cognee.modules.observability import (
    COGNEE_PIPELINE_NAME,
    COGNEE_RESULT_SUMMARY,
    MEMORY_OPERATION,
    MEMORY_SYSTEM,
    increment_graph_edges,
    increment_graph_nodes,
    new_span,
    record_operation_duration,
)
from cognee.modules.ontology.get_default_ontology_resolver import (
    get_configured_authoritative_sources,
    get_configured_ontology_mode,
    get_configured_ontology_resolver,
)
from cognee.modules.ontology.ontology_config import Config
from cognee.modules.ontology.ontology_env_config import get_ontology_env_config
from cognee.modules.pipelines.exceptions import AfterRunHookError
from cognee.modules.pipelines.execution import DataItemExecutor, register_task_resolver_factory
from cognee.modules.pipelines.layers.pipeline_execution_mode import get_pipeline_executor
from cognee.modules.pipelines.operations.reserve_pipeline_run import ReservedPipelineRun
from cognee.modules.pipelines.tasks.task import Task, pipeline_needs_llm
from cognee.modules.users.models import User
from cognee.shared.data_models import KnowledgeGraph
from cognee.shared.logging_utils import get_logger
from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME
from cognee.tasks.code_graph.code_files import get_code_file_tasks
from cognee.tasks.code_graph.code_repo import get_code_repo_tasks
from cognee.tasks.code_graph.config import (
    DEFAULT_CODE_GRAPH_BATCH_SIZE,
    CodeGraphConfig,
    cognify_codegraph_options,
    validate_codegraph_config,
)
from cognee.tasks.documents import (
    classify_documents,
    extract_chunks_from_documents,
)
from cognee.tasks.graph.extract_graph_and_summarize import extract_graph_and_summarize
from cognee.tasks.ingestion.document_structure import reconcile_document_structure
from cognee.tasks.storage import add_data_points, find_indexed_chunks, index_chunks_for_search

logger = get_logger("cognify")

TEMPORAL_COGNIFY_DEPRECATED = (
    "temporal_cognify is deprecated and ignored, and will be removed in the next release: "
    "cognee 1.6.2 was the last release in which temporal_cognify=True built the event "
    "graph; since 1.6.3 the flag has no effect. cognify() now extracts dates as Timestamp nodes by default, and SearchType.TEMPORAL "
    "reranks by them. Drop the argument. A dataset built with temporal_cognify=True holds "
    "Event nodes that current code no longer indexes: TEMPORAL search ignores them, graph "
    "completion no longer searches their names, and the next triplet enrichment re-embeds "
    "their triplets without the event name. Rebuild such a dataset with "
    "forget(dataset=..., memory_only=True) and then cognify()."
)


def drop_deprecated_temporal_cognify(kwargs: dict) -> None:
    """Strip the deprecated ``temporal_cognify`` flag from ``kwargs`` with a warning.

    The event pipeline it switched to is gone, so any value runs the default pipeline.
    Unknown cognify kwargs are forwarded into the extraction LLM call, so the flag
    must never travel on. The warning is also logged: when the caller runs
    ``asyncio.run(cognify(...))`` directly, Python attributes the warning to asyncio and
    the default filters hide it.
    """
    if "temporal_cognify" not in kwargs:
        return
    kwargs.pop("temporal_cognify")
    warnings.warn(TEMPORAL_COGNIFY_DEPRECATED, DeprecationWarning, stacklevel=3)
    logger.warning(TEMPORAL_COGNIFY_DEPRECATED)


def _wrap_cognify_exception(error: BaseException, datasets) -> "Exception":
    """Wrap a run-level pipeline exception in a typed CognifyFailedError.

    CognifyFailedError instances pass through unchanged so double-wrapping
    can't happen.
    """
    from cognee.modules.operations import scrub_error_message
    from cognee.modules.pipelines.exceptions import CognifyFailedError

    if isinstance(error, CognifyFailedError):
        return error
    return CognifyFailedError(
        dataset_name=str(datasets) if datasets else None,
        error_class=type(error).__name__,
        error_message=scrub_error_message(error),
        # On this path raise_on_error=False re-raises the original exception —
        # there is no errored run info to hand back.
        hint="Pass raise_on_error=False to get the original exception instead.",
    )


def raise_if_cognify_errored(result) -> None:
    """Raise ``CognifyFailedError`` if any dataset's foreground run errored.

    ``result`` is the blocking executor's ``{dataset_id: PipelineRunInfo}``
    mapping (or a bare run info when no dataset id was present). The first
    errored run wins — a day-0 user has exactly one dataset, and for batch
    users the exception names the dataset so the rest can be retried.
    """
    from cognee.modules.pipelines.exceptions import CognifyFailedError
    from cognee.modules.pipelines.models.PipelineRunInfo import PipelineRunErrored

    if isinstance(result, PipelineRunErrored):
        run_infos = [result]
    elif isinstance(result, dict):
        run_infos = [info for info in result.values() if isinstance(info, PipelineRunErrored)]
    else:
        return

    for run_info in run_infos:
        raise CognifyFailedError(
            dataset_name=getattr(run_info, "dataset_name", None),
            error_class=getattr(run_info, "error_class", None),
            error_message=getattr(run_info, "error_message", None)
            or str(getattr(run_info, "payload", "") or ""),
        )


def _as_dataset_list(datasets) -> list:
    """``datasets`` as the list of names or ids it denotes (a bare name or id is one)."""
    return [datasets] if isinstance(datasets, (str, UUID)) else datasets


async def _apply_pending_revisions(
    dataset,
    user: User,
    *,
    data,
    graph_model: type[BaseModel],
    custom_prompt: str | None,
    chunker,
    extractor: str,
    vector_db_config: dict | None,
    graph_db_config: dict | None,
    llm_config: LLMConfig | None,
    embedding_config: EmbeddingConfig | None,
    failures: dict[UUID, list[Exception]],
) -> None:
    """Build the revisions that wait for the dataset's dlt documents.

    A connector document keeps its id when its record is edited: the sync marks it with the
    revision that waits in dlt staging and stores nothing (``pending_document_revisions``).
    Here each such document gets that revision, as ``update()`` would give it. Where that
    is possible only the chunks the edit touched are replaced, and the revision before
    stays searchable until they are. Otherwise (the chunk-level update declines, or the
    row names other node sets, which it does not reconcile) the document's memory is
    dropped and its content replaced, so the run that follows finds it pending and
    extracts it: until that run has built it, the document is not searchable. With
    ``data`` only the selected documents are considered.

    The run's ``llm_config`` and ``embedding_config`` apply here as they do to the run's
    tasks: the chunk-level update extracts and embeds the new chunks itself.

    Runs as the cognify run's ``before_selection``: under the dataset lock, so no other
    run processes a document meanwhile. A sync marks documents before it takes that lock,
    so one may mark a document while its revision is built here: the mark it leaves is
    kept (``publish_document_revision``). A document whose revision cannot be built keeps
    its mark, and the next cognify tries again. One such document must not stop the run
    for the others, so its error is logged and collected in ``failures``, by dataset, and
    reported on the dataset's run once it is over (``_report_revision_failures``). So are
    a row that left staging, which only another sync of its source can bring back, and
    the documents of a user who may not delete from the dataset: building a revision
    replaces a document's graph, and the rest of the run needs no such permission.
    """
    from cognee.context_global_variables import set_database_global_context_variables
    from cognee.modules.data.methods import get_authorized_dataset
    from cognee.modules.data.methods.get_selected_dataset_data import get_selected_dataset_data
    from cognee.modules.users.exceptions import PermissionDeniedError
    from cognee.tasks.ingestion.exceptions.exceptions import DLTIngestionError
    from cognee.tasks.ingestion.pending_document_revisions import (
        blank_built_revision,
        pending_document_revisions,
        publish_document_revision,
    )

    selected = None
    if data is not None:
        await get_selected_dataset_data(dataset.id, data)
        selected = [item.id if isinstance(item, Data) else item for item in data]
    pending = await pending_document_revisions(dataset, selected)
    if not pending:
        return
    if await get_authorized_dataset(user, dataset.id, "delete") is None:
        denied = PermissionDeniedError(
            message=(
                f"{len(pending)} document(s) of dataset {dataset.id} were edited in their "
                "source. Building the new revision replaces their graph, which needs delete "
                "permission on the dataset."
            )
        )
        logger.warning("Dataset %r: %s", dataset.name, denied)
        failures.setdefault(dataset.id, []).extend([denied] * len(pending))
        return
    async with set_database_global_context_variables(
        dataset.id, dataset.owner_id, llm_config=llm_config, embedding_config=embedding_config
    ):
        for revision in pending:
            if revision.item is None:
                logger.warning(
                    "Dataset %r: the staged row that waits for document %s cannot be read; "
                    "the document keeps its revision until its source is synced again.",
                    dataset.name,
                    revision.data_id,
                )
                failures.setdefault(dataset.id, []).append(
                    DLTIngestionError(
                        message=(
                            f"The staged row that waits for document {revision.data_id} "
                            "cannot be read. Sync its source again."
                        )
                    )
                )
                continue
            try:
                await _build_revision(
                    revision,
                    dataset,
                    user,
                    graph_model=graph_model,
                    custom_prompt=custom_prompt,
                    chunker=chunker,
                    extractor=extractor,
                    vector_db_config=vector_db_config,
                    graph_db_config=graph_db_config,
                )
                nothing_waits = await publish_document_revision(
                    revision.data_id, dataset.id, revision.item, revision.marked
                )
            except Exception as error:
                failures.setdefault(dataset.id, []).append(error)
                logger.exception(
                    "Dataset %r: the new revision of document %s could not be built; it "
                    "stays pending and the next cognify tries again.",
                    dataset.name,
                    revision.data_id,
                )
                continue
            if not nothing_waits:
                # A newer revision waits, and is built from the same staged row.
                continue
            try:
                await blank_built_revision(dataset, revision)
            except Exception:
                # The revision is built and published: only its staged text is still there.
                logger.exception(
                    "Dataset %r: document %s holds its new revision, but the staged text it "
                    "was built from could not be removed.",
                    dataset.name,
                    revision.data_id,
                )


async def _build_revision(
    revision,
    dataset,
    user: User,
    *,
    graph_model: type[BaseModel],
    custom_prompt: str | None,
    chunker,
    extractor: str,
    vector_db_config: dict | None,
    graph_db_config: dict | None,
) -> None:
    """Give a document the revision that waits for it (``_apply_pending_revisions``)."""
    from cognee.api.v1.update.incremental import IncrementalUpdateNotPossible, incremental_update
    from cognee.api.v1.update.update import replace_document_content

    node_set = None
    if revision.node_set_changed:
        # The chunk-level update does not reconcile node sets, and for a row whose text
        # is the same it would report nothing to do. The rebuild takes the row's node
        # sets as the document's: an empty list clears them.
        node_set = list(revision.item.node_set or [])
        reason = "the row names other node sets"
    else:
        try:
            await incremental_update(
                data_id=revision.data_id,
                data=revision.item,
                dataset_id=dataset.id,
                user=user,
                graph_model=graph_model,
                custom_prompt=custom_prompt,
                chunker=chunker,
                extractor=extractor,
            )
            return
        except IncrementalUpdateNotPossible as refusal:
            reason = str(refusal)
    logger.info(
        "Dataset %r: document %s is rebuilt whole from its new revision (%s).",
        dataset.name,
        revision.data_id,
        reason,
    )
    await replace_document_content(
        revision.data_id,
        revision.item,
        dataset.id,
        user,
        node_set=node_set,
        vector_db_config=vector_db_config,
        graph_db_config=graph_db_config,
    )


def _report_revision_failures(result, failures: dict[UUID, list[Exception]]) -> None:
    """Write the revisions that could not be built onto each dataset's run
    (``pending_revision_error``)."""
    from cognee.modules.operations import scrub_error_message
    from cognee.modules.pipelines.models.PipelineRunInfo import PipelineRunInfo

    if not isinstance(result, dict):
        return
    for dataset_id, errors in failures.items():
        run_info = result.get(dataset_id)
        if isinstance(run_info, PipelineRunInfo):
            first = errors[0]
            run_info.pending_revision_error = (
                f"{len(errors)} edited document(s) keep their earlier revision; first error: "
                f"{type(first).__name__}: {scrub_error_message(first)}"
            )


async def _runs_reporting_revisions(failures: dict[UUID, list[Exception]], **cognify_params):
    """``run_memory_pipelines``, with the revisions that could not be built
    (``_apply_pending_revisions``) reported on each dataset's run as it ends.

    On the event itself, which a foreground cognify returns and the subscribers of a
    background one receive, and on the run's stored record (``run_info``), which is what
    is left of a background run once it is over. A failed revision does not fail the
    run: everything else of it is built and stored.
    """
    from contextlib import aclosing

    from cognee.modules.pipelines.models.PipelineRunInfo import (
        PipelineRunAlreadyCompleted,
        PipelineRunCompleted,
        PipelineRunErrored,
    )

    ended = (PipelineRunCompleted, PipelineRunAlreadyCompleted, PipelineRunErrored)
    runs = run_memory_pipelines(**cognify_params)
    async with aclosing(runs):
        async for run_info in runs:
            if isinstance(run_info, ended) and failures.get(run_info.dataset_id):
                _report_revision_failures({run_info.dataset_id: run_info}, failures)
                try:
                    await _store_revision_report(
                        run_info.pipeline_run_id, run_info.pending_revision_error
                    )
                except Exception:
                    # Reporting never changes what became of the run.
                    logger.exception("The failed revisions could not be stored on the run")
            yield run_info


async def _store_revision_report(pipeline_run_id: UUID, report: str) -> None:
    """Keep ``report`` on the newest record of a run, as ``pending_revision_error``."""
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.pipelines.models import PipelineRun

    async with get_relational_engine().get_async_session() as session:
        record = (
            await session.execute(
                select(PipelineRun)
                .where(PipelineRun.pipeline_run_id == pipeline_run_id)
                .order_by(PipelineRun.created_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if record is not None:
            record.run_info = {**(record.run_info or {}), "pending_revision_error": report}
            await session.commit()


async def _after_items_ran() -> None:
    """The cognify run's step after its items: the tree document sources describe, then the
    values of DLT table sources that no row holds any more. Both read what the run wrote."""
    from cognee.tasks.ingestion.dlt_unheld_values import remove_unheld_dlt_values

    await reconcile_document_structure()
    await remove_unheld_dlt_values()


def _pending_items_are_code_only(items, dataset_id, incremental_loading) -> bool:
    """Classify exactly the rows selected under the dataset lock, without another read."""
    from cognee.modules.pipelines.models.DataItemStatus import is_item_stamped

    for item in items:
        if incremental_loading and is_item_stamped(item, COGNIFY_PIPELINE_NAME, dataset_id):
            continue
        if cognify_route_for(item) not in CODE_ROUTES:
            return False
    return True


PORTABLE_COGNIFY_RESOLVER = "cognify"
PORTABLE_INDEXING_RESOLVER = "cognify_indexing"
# The routes the cognify run's rebuilt resolver knows: a file, and a DLT source
# (each source is one item, so a dataset of many is shared out like its files).
COGNIFY_PORTABLE_ROUTES = frozenset({CognifyRoute.STANDARD, CognifyRoute.DLT_SOURCE})


class CognifyTaskResolver:
    """Maps a data item to the task list its kind requires.

    DLT-source manifests run the deterministic DLT list, code files the code
    graph lists, everything else the standard list. Every route is wired
    explicitly: an unmapped route raises ``KeyError`` instead of silently
    running the standard LLM list on data that was routed away from it.

    Both runs of a ``cognify()`` call have one: the cognify run, and the indexing
    run before it (``get_indexing_tasks``), whose list is empty for every route
    but the standard one.

    ``portable`` is ``(factory name, JSON arguments)`` when another process can
    rebuild this resolver (see ``cognee.modules.pipelines.execution``), else
    ``None``. What that process rebuilds knows ``portable_routes`` only: the
    standard route, and for the cognify run the DLT route too (see
    ``build_portable_cognify_task_resolver`` and
    ``build_portable_indexing_task_resolver``). ``stays_because`` says why
    another process cannot rebuild it, for the log of a run that stays.
    """

    def __init__(
        self,
        tasks_by_route: dict[CognifyRoute, list[Task]],
        portable_args: dict | None = None,
        portable_name: str = PORTABLE_COGNIFY_RESOLVER,
        portable_routes: frozenset[CognifyRoute] = frozenset({CognifyRoute.STANDARD}),
        stays_because: str | None = None,
    ):
        self.tasks_by_route = tasks_by_route
        self.portable = (portable_name, portable_args) if portable_args is not None else None
        self.portable_routes = portable_routes
        self.stays_because = stays_because

    def __call__(self, data_item) -> list[Task]:
        return self.tasks_by_route[cognify_route_for(data_item)]

    def portable_item(self, data_item) -> bool:
        """Whether the resolver another process rebuilds has this item's route."""
        return cognify_route_for(data_item) in self.portable_routes


def check_gliner_demo_arguments(graph_model: BaseModel, custom_prompt: str | None, kwargs) -> None:
    """Refuse what ``extractor='gliner_demo'`` cannot honour.

    Apart from the task list, so a run that builds none (a code-only run without
    the GLiNER runtime) still refuses them.
    """
    if graph_model is not KnowledgeGraph:
        raise ValueError(
            "extractor='gliner_demo' builds the generic KnowledgeGraph; "
            "a custom graph_model is only supported by the 'llm' extractor."
        )
    if custom_prompt:
        logger.warning("custom_prompt is ignored when extractor='gliner_demo'.")
    if kwargs:
        raise ValueError(
            f"Unsupported arguments for extractor='gliner_demo': {', '.join(sorted(kwargs))}"
        )


async def build_standard_cognify_tasks(
    *,
    user: User | None,
    graph_model: BaseModel,
    chunker,
    chunk_size: int | None,
    config: Config,
    custom_prompt: str | None,
    chunks_per_batch: int | None,
    chunk_attachment: Literal["direct", "all"] | None,
    summary_method: str,
    early_chunk_indexing: bool | None,
    extractor: str,
    **kwargs,
) -> list[Task]:
    """The cognify pipeline's task list for the standard route.

    The one place this list is built, so ``cognify()`` and a process that runs
    some of its data items build the same one. ``extractor`` and
    ``summary_method`` are already resolved; ``config`` carries the resolved
    ontology resolver.
    """
    if extractor == GLINER_DEMO_EXTRACTOR:
        check_gliner_demo_arguments(graph_model, custom_prompt, kwargs)

        from cognee.tasks.graph.gliner_demo.tasks import get_gliner_demo_tasks

        return await get_gliner_demo_tasks(
            chunker=chunker,
            chunk_size=chunk_size,
            chunks_per_batch=chunks_per_batch,
            config=config,
            chunk_attachment=chunk_attachment,
            track_provenance=get_cognify_config().provenance_tracking,
            early_chunk_indexing=early_chunk_indexing,
        )

    return await get_default_tasks(
        user=user,
        graph_model=graph_model,
        chunker=chunker,
        chunk_size=chunk_size,
        config=config,
        custom_prompt=custom_prompt,
        chunks_per_batch=chunks_per_batch,
        chunk_attachment=chunk_attachment,
        summary_method=summary_method,
        early_chunk_indexing=early_chunk_indexing,
        **kwargs,
    )


def resolved_ontology_config(
    config: Config | None, ontology_file_path: str | None = None
) -> Config:
    """The ontology configuration the task lists are built with: the caller's,
    else the one the environment configures."""
    return {
        "ontology_config": {
            "ontology_resolver": get_configured_ontology_resolver(
                config, ontology_file_path=ontology_file_path
            ),
            "ontology_mode": get_configured_ontology_mode(config),
            "authoritative_sources": get_configured_authoritative_sources(config),
        }
    }


def graph_model_schema_for_workers(graph_model: BaseModel) -> tuple[bool, dict | None]:
    """``(whether another process can build this graph model, the schema it
    builds it from)``; the schema is ``None`` for the default ``KnowledgeGraph``.

    A custom model can go when it was itself built from a JSON schema
    (``graph_schema_to_graph_model``, as for a model that arrived over the API):
    its schema then builds the same classes again. A class written in Python
    does not come back from its schema as the class it was (a field with a
    default comes back optional, and a class name the builder rewrites does not
    come back at all), so a run given one keeps its items in its own process.
    Nor does a schema that names a class it does not define.
    """
    if graph_model is KnowledgeGraph:
        return True, None
    from cognee.shared.graph_model_utils import (
        GENERATED_GRAPH_MODELS_MODULE,
        graph_model_to_graph_schema,
    )

    if getattr(graph_model, "__module__", None) != GENERATED_GRAPH_MODELS_MODULE:
        return False, None
    schema = graph_model_to_graph_schema(graph_model)
    defined = {f"#/$defs/{name}" for name in schema.get("$defs", {})}

    def defines_what_it_names(node) -> bool:
        if isinstance(node, dict):
            if "$ref" in node and node["$ref"] not in defined:
                return False
            return all(defines_what_it_names(value) for value in node.values())
        if isinstance(node, list):
            return all(defines_what_it_names(value) for value in node)
        return True

    return (True, schema) if defines_what_it_names(schema) else (False, None)


async def build_portable_cognify_task_resolver(
    *,
    user: User,
    chunk_size: int,
    chunks_per_batch: int,
    custom_prompt: str | None,
    summary_method: str,
    early_chunk_indexing: bool,
    extractor: str,
    graph_model_schema: dict | None,
    chunk_attachment: Literal["direct", "all"] | None,
    dlt_chunks_per_batch: int,
) -> CognifyTaskResolver:
    """Rebuild, in another process, the resolver a portable ``cognify()`` call built.

    The arguments are that call's ``portable_args``, already resolved by it.
    Everything they do not carry is the default a portable call had
    (``TextChunker``, the ontology the environment configures).

    The standard and the DLT route are rebuilt (``COGNIFY_PORTABLE_ROUTES``), so
    only their items may be sent to another process (``cognify_route_for``); any
    other item raises ``KeyError`` there. The code routes stay with the process
    that owns the run: a code repository is a directory on its disk.
    """
    await ensure_extractor_runtime(extractor, get_cognify_config())
    graph_model = KnowledgeGraph
    if graph_model_schema is not None:
        from cognee.shared.graph_model_utils import graph_schema_to_graph_model

        graph_model = graph_schema_to_graph_model(graph_model_schema)
    config = resolved_ontology_config(None)
    return CognifyTaskResolver(
        {
            CognifyRoute.STANDARD: await build_standard_cognify_tasks(
                user=user,
                graph_model=graph_model,
                chunker=TextChunker,
                chunk_size=chunk_size,
                config=config,
                custom_prompt=custom_prompt,
                chunks_per_batch=chunks_per_batch,
                chunk_attachment=chunk_attachment,
                summary_method=summary_method,
                early_chunk_indexing=early_chunk_indexing,
                extractor=extractor,
            ),
            CognifyRoute.DLT_SOURCE: await get_dlt_tasks(
                chunk_size=chunk_size, chunks_per_batch=dlt_chunks_per_batch, config=config
            ),
        }
    )


async def build_portable_indexing_task_resolver(
    *, user: User, chunk_size: int, chunks_per_batch: int
) -> CognifyTaskResolver:
    """Rebuild, in another process, the indexing run's resolver of a portable
    ``cognify()`` call.

    The arguments are the chunking that call resolved, so this process cuts and
    stores the chunks the cognify run will look for. Like the cognify run's
    rebuilt resolver it knows the standard route only: the indexing run has no
    work for any other.
    """
    return CognifyTaskResolver(
        {
            CognifyRoute.STANDARD: await get_indexing_tasks(
                chunker=TextChunker, chunk_size=chunk_size, chunks_per_batch=chunks_per_batch
            )
        }
    )


register_task_resolver_factory(PORTABLE_COGNIFY_RESOLVER, build_portable_cognify_task_resolver)
register_task_resolver_factory(PORTABLE_INDEXING_RESOLVER, build_portable_indexing_task_resolver)


async def cognify(
    datasets: str | list[str] | list[UUID] | None = None,
    user: User = None,
    graph_model: type[BaseModel] | dict[str, Any] | None = KnowledgeGraph,
    chunker=None,
    chunk_size: int | None = None,
    chunks_per_batch: int | None = None,
    config: Config = None,
    vector_db_config: dict | None = None,
    graph_db_config: dict | None = None,
    run_in_background: bool = False,
    incremental_loading: bool = True,
    custom_prompt: str | None = None,
    data_per_batch: int = 20,
    llm_config: LLMConfig | None = None,
    embedding_config: EmbeddingConfig | None = None,
    data_cache: bool = True,
    dry_run: bool = False,
    raise_on_error: bool = True,
    chunk_attachment: Literal["direct", "all"] | None = None,
    extractor: Literal["llm", "gliner_demo", "gliner"] | None = None,
    ontology_file_path: str | None = None,
    codegraph_config: CodeGraphConfig | None = None,
    summary_method: Literal["llm", "from_extraction"] | None = None,
    early_chunk_indexing: bool | None = None,
    data_item_executor: DataItemExecutor | None = None,
    data: list[Data | UUID] | None = None,
    reserved_run: ReservedPipelineRun | None = None,
    **kwargs,
):
    """
    Transform ingested data into a structured knowledge graph.

    This is the step between ``cognee.add()`` and ``cognee.search()``: it chunks the
    documents of each dataset, extracts entities and relationships into the graph
    database, and embeds chunks, nodes and summaries into the vector database, so the
    chunk, graph-completion and summary search types have something to answer from.
    Each data item is routed to the task list its kind needs (text documents, DLT
    sources, code files and repositories), and every route runs under the same dataset
    permissions, per-dataset database context, incremental skipping and error reporting.

    Prerequisites:
        - **LLM_API_KEY**: Needed by the ``llm`` extractor. With the default
          ``GRAPH_EXTRACTOR=auto`` and no usable key, cognify extracts the graph and
          summaries with the local GLiNER demo model instead (see ``extractor``)
        - **Data Added**: Must have data previously added via `cognee.add()`
        - **Vector Database**: Must be accessible for embeddings storage
        - **Graph Database**: Must be accessible for relationship storage

    Input Requirements:
        - **Datasets**: Must contain data previously added via `cognee.add()`
        - **Content Types**: Works with any text-extractable content including:
            * Natural language documents
            * Structured data (CSV, JSON)
            * Code repositories
            * Academic papers and technical documentation
            * Mixed multimedia content (with text extraction)

    Processing Pipeline:
        Two pipeline runs per dataset, in order, so the data is searchable before its
        entities are extracted (``early_chunk_indexing=False`` leaves out the first):

        ``indexing_pipeline``: chunk search, no LLM call
        1. **Document Classification**: Identifies document types and structures
        2. **Text Chunking**: Breaks content into semantically meaningful segments
        3. **Chunk Indexing**: Stores and embeds the chunks; ``CHUNKS``,
           ``CHUNKS_LEXICAL``, ``RAG_COMPLETION`` and ``HYBRID_COMPLETION`` answer.

        ``cognify_pipeline``: the knowledge graph
        4. **Entity Extraction**: Identifies key concepts, people, places, organizations
        5. **Relationship Detection**: Discovers connections between entities
        6. **Graph Construction**: Builds semantic knowledge graph with embeddings
        7. **Content Summarization**: Creates text summaries for navigation

        Each milestone is logged, and ``cognee.datasets.get_memory_status()`` and
        ``GET /api/v1/datasets/status/memory`` report the memory state: what answers
        now, and what improves next.

    Graph Model Customization:
        The `graph_model` parameter allows custom knowledge structures:
        - **Default**: General-purpose KnowledgeGraph for any domain
        - **Custom Models**: Domain-specific schemas (e.g., scientific papers, code analysis)
        - **Ontology Integration**: Use `ontology_file_path` for predefined vocabularies

    Args:
        datasets: Dataset name(s) or dataset uuid to process. Each dataset gets its own run.
            - Single dataset: "my_dataset"
            - Multiple datasets: ["docs", "research", "reports"]
            - None: Process every dataset the user may write to
        user: User context for authentication and data access. Uses default if None.
        config: Ontology configuration (resolver, mode, authoritative sources) used during
                extraction and graph integration. None uses the ontology the environment
                configures. ``ontology_file_path``, when given, supplies the resolver
                instead of either.
        graph_model: Pydantic model defining the knowledge graph structure.
                    Defaults to KnowledgeGraph for general-purpose processing (None too).
                    Also accepts the model as a JSON schema dict, the form
                    ``POST /cognify`` takes and ``graph_model_to_graph_schema``
                    produces; it is built into a class before anything runs, and a
                    schema that cannot be built raises a ``CogneeValidationError``.
        chunker: Text chunking strategy (TextChunker, LangchainChunker).
                - TextChunker: Paragraph-based chunking (default, most reliable)
                - LangchainChunker: Recursive character splitting with overlap
                Determines how documents are segmented for processing. None uses the
                chunker DEFAULT_CHUNKER names (TextChunker when unset).
        ontology_file_path: Optional path, or comma-separated paths, to the ontology
                    used for both extraction schema planning and graph integration.
        chunk_size: Maximum tokens per chunk. None uses DEFAULT_CHUNK_SIZE when it is
                   set, else 2048, or less where the models take less:
                   min(embedding token limit, llm_max_completion_tokens // 2). A value
                   above what the embedding model accepts is lowered to that limit with a warning.
                   Smaller chunks = more granular but potentially fragmented knowledge.
        chunks_per_batch: Number of chunks to be processed in a single batch in Cognify tasks.
        vector_db_config: Custom vector database configuration for embeddings storage.
        graph_db_config: Custom graph database configuration for relationship storage.
        run_in_background: If True, starts processing asynchronously and returns immediately.
                          If False, waits for completion before returning.
                          Use each run's pipeline_run_id from the return value to monitor
                          progress. A failure after a run has started lands on its run
                          record instead of raising; setup failures (e.g. no write
                          permission on a named dataset) still raise. With datasets=None
                          and no dataset the user may write to, it returns an empty dict.
        incremental_loading: Skip data items this pipeline already completed in the dataset,
                          so re-running cognify after ``add()`` processes only new or changed
                          items. ``data_cache`` has the same effect: items are reprocessed
                          only when both are False.
        data_per_batch: How many data items run concurrently in this process.
        llm_config: LLM settings for this run only, applied inside each dataset's database
                          context instead of the process-wide configuration.
        embedding_config: Embedding settings for this run only, applied like ``llm_config``.
        data_cache: See ``incremental_loading``.
        raise_on_error: True (default) makes a failed foreground run raise
                          ``CognifyFailedError`` naming the dataset and error, and a failed
                          step after a completed run raise ``AfterRunHookError``. False
                          returns errored runs as ``PipelineRunErrored`` and the after-run
                          failure as ``after_run_error``, and re-raises run-level exceptions
                          unwrapped. Typed cognee API errors (e.g. no write permission on
                          a named dataset) raise unchanged either way.
        custom_prompt: Optional custom prompt string to use for entity extraction and graph generation.
                      If provided, this prompt will be used instead of the default prompts for
                      knowledge graph extraction. The prompt should guide the LLM on how to
                      extract entities and relationships from the text content.
        dry_run: If True, return a stage-level estimate of LLM token usage and rough cost
                 without making LLM calls or writing graph results. The estimate covers all
                 data in the selected dataset(s); an incremental run may process fewer items.
        chunk_attachment: How widely each chunk links into the graph extracted from it.
                 Accepts "direct", "all", or None; omitting it is the same as "direct".
                 - "direct": the chunk links to the extracted root, or - if that root is a
                   transparent container - to the children that replaced it. Today's behaviour.
                 - "all": the chunk links once to every stored node reachable from that root,
                   so any entity is one hop from its source chunk.
                 Requires a custom DataPoint graph_model; passing it with KnowledgeGraph
                 raises, since that path already attaches every extracted entity to its chunk.
                 Applies to standard-routed items only, exactly like graph_model - DLT-source
                 manifests and code files run their own task lists and ignore both.
                 Orthogonal to metadata["transparent"], which is a property of the model.
                 SDK-only: not exposed over the REST API. Raises while connected to a
                 remote instance; permitted with dry_run=True.
                 Cost of "all": one stored edge per reachable node, so a model yielding N
                 nodes per chunk means roughly N extra edges per chunk (edges are not embedded).
        extractor: Which implementation fills the extract-and-summarize step of the
                 standard pipeline. Accepts "llm", "gliner_demo" ("gliner" is an
                 alias for it), or None; the
                 explicit argument wins over the GRAPH_EXTRACTOR setting and None
                 resolves to that setting ("auto" by default: "llm" with a usable
                 LLM key, "gliner_demo" without). "gliner_demo" builds the graph and
                 the chunk summaries with the local GLiNER demo model (requires the
                 `gliner` extra) — a demo of cognee's enterprise GLiNER extraction, no LLM call for
                 extraction or summaries; embeddings still run. It produces the
                 generic KnowledgeGraph, so a custom graph_model raises. Raises with
                 dry_run=True or while connected to a remote instance — neither path
                 can honour it yet.
        codegraph_config: Options for the code files and code repositories this
                 run builds (CODE and CODE_REPO routes), as a ``CodeGraphConfig``.
                 cognify() reads ``batch_size``: nodes per snapshot batch and per
                 graph write (default 2000). A larger value holds more of the
                 snapshot in memory at once and makes fewer writes. It also reads
                 ``index_vectors`` (default False): True embeds the code facts the
                 run writes, so completion search types can reach the code;
                 SearchType.CODE reads the graph and needs none. Only facts that
                 are new or changed in the run are written: a repository or code
                 file that is already built and unchanged gets no vectors by
                 turning this on later, and a changed one gets them for its
                 changed facts only. Set it on the run that first builds the code.
                 ``extract_first_lessons=True`` starts a background job that uses
                 the host's LLM to extract lessons from local repository guidance
                 files. It defaults to False regardless of ``DISTILLATION_MODE``.
                 The keys ``add()`` reads are accepted and ignored, so one dict
                 serves both calls. Remote calls send non-default options.
        summary_method: How the standard pipeline writes each chunk's summary. "llm"
                 makes one LLM call per chunk; "from_extraction" joins the chunk's
                 extracted types and relation texts with no LLM call, and a chunk
                 with no relations gets no summary. The explicit argument wins over
                 the SUMMARY_METHOD setting ("from_extraction" by default). Raises while
                 connected to a remote instance.
        early_chunk_indexing: Whether to run the indexing pipeline before the cognify
                 pipeline: a separate ``indexing_pipeline`` run per dataset that
                 chunks the documents and stores + embeds the chunks (no LLM call),
                 so chunk-based searches answer while entities are still being
                 extracted. The cognify run then finds those chunks in the vector
                 store and does not embed them again. False skips that run, and the
                 chunks become searchable only when extraction finishes. The explicit
                 argument wins over the EARLY_CHUNK_INDEXING setting (on by default).
                 Raises while connected to a remote instance.
        data_item_executor: An executor that may run this call's data items in other
                 processes (see ``cognee.modules.pipelines.execution``), for this
                 call only. It comes before an executor registered for the process
                 (``set_data_item_executor``); without either, every item runs in
                 this process. Each process applies ``data_per_batch`` to the items
                 it runs, so more of the call's items run at a time than in one
                 process. Raises while connected to a remote instance.
        data: Data rows of one dataset, or their ids, to process instead of every row
                 in it. ``add()`` returns the ids as ``data_ingestion_info[...]["data_id"]``.
                 Pass that dataset alone in `datasets`. A row selected more than once is
                 processed once, and incremental loading still skips rows that are already
                 processed. An id that names no row of the dataset raises
                 ``CogneeValidationError``. An empty list raises. Raises with dry_run=True
                 or while connected to a remote instance. The provider checks follow
                 the selected rows: a selection of code files and code repositories
                 only runs no LLM or embedding connection test (the embedding test
                 stays with ``codegraph_config`` ``index_vectors``) and, with the
                 ``gliner_demo`` extractor, installs no runtime.
                 Code repositories of one dataset are extracted together: a run over
                 some of them rebuilds up to five others with them, so the links
                 between them stay current. With more than five others it builds
                 only its own and, once they are built, marks the rest as pending;
                 the links between repositories are then refreshed by the next
                 cognify() of the whole dataset.
        reserved_run: A cognify run recorded as started before this call
                 (``reserve_pipeline_run``), which the dataset's cognify run continues
                 instead of starting its own, under the same run id and ownership lock.
                 ``remember()`` reserves it so the dataset's status shows the run from the
                 moment it answers. Pass that run's dataset alone in `datasets`. Raises
                 with dry_run=True or while connected to a remote instance, which run no
                 pipeline here.
        **kwargs: Extra arguments forwarded to the extraction step of the standard route
                 (the ``llm`` extractor); ``extractor="gliner_demo"`` rejects any.

    Returns:
        Union[dict, PipelineRunInfo, DryRunEstimate]:
            - **Blocking mode**: Dictionary mapping dataset_id -> the cognify run's final
              PipelineRunInfo with:
                * ``status`` (``PipelineRunCompleted`` or ``PipelineRunErrored``),
                  ``pipeline_run_id``, ``dataset_id`` and ``dataset_name``
                * ``data_ingestion_info``: one entry per data item the run covered, and
                  ``data_ids`` lists their ids. Without ``data``, an incremental run
                  covers only the rows not yet processed, so a fully processed dataset
                  returns empty lists. Rows passed in ``data`` that were already
                  processed are listed as ``PipelineRunAlreadyCompleted``
                * ``error_class`` and ``error_message`` on an errored run
                  (with ``raise_on_error=False``)
                * ``after_run_error`` on a completed run whose step after the run
                  (document structure pass, vector store compaction) failed; with
                  ``raise_on_error=True`` (default) that raises ``AfterRunHookError``
                * ``pending_revision_error`` when documents edited in their dlt source
                  could not be given their new revision (they keep the one before and
                  the next cognify tries again). It is never raised: the rest of the
                  run is built and stored. A background run keeps it on the run's
                  stored record
            - **Background mode**: Dictionary mapping dataset_id -> the cognify run's
              started info
                * Use pipeline_run_id to monitor status; while the indexing run works,
                  its subscriber receives progress with current_stage "indexing_pipeline"
                * Check the memory state via the dataset status APIs
            - **dry_run=True**: a ``DryRunEstimate``; nothing is extracted or written.

    Next Steps:
        After successful cognify processing, use search functions to query the knowledge:

        ```python
        import cognee
        from cognee import SearchType

        # Process your data into knowledge graph
        await cognee.cognify()

        # Query for insights using different search types:

        # 1. Natural language completion with graph context
        insights = await cognee.search(
            "What are the main themes?",
            query_type=SearchType.GRAPH_COMPLETION
        )

        # 2. Get entity relationships and connections
        relationships = await cognee.search(
            "connections between concepts",
            query_type=SearchType.GRAPH_COMPLETION
        )

        # 3. Find relevant document chunks
        chunks = await cognee.search(
            "specific topic",
            query_type=SearchType.CHUNKS
        )
        ```

    Advanced Usage:
        ```python
        # Custom domain model for scientific papers
        class ScientificPaper(DataPoint):
            title: str
            authors: List[str]
            methodology: str
            findings: List[str]

        await cognee.cognify(
            datasets=["research_papers"],
            graph_model=ScientificPaper,
            ontology_file_path="scientific_ontology.owl"
        )

        # Background processing for large datasets
        run_infos = await cognee.cognify(
            datasets=["large_corpus"],
            run_in_background=True
        )
        # Check status later with each run's pipeline_run_id:
        # [info.pipeline_run_id for info in run_infos.values()]
        ```


    Environment Variables:
        - LLM_API_KEY: API key for your LLM provider. When unset (and no embedding
          settings are configured), cognify extracts with the local GLiNER demo model
          and embeds with the local fastembed model instead (GRAPH_EXTRACTOR=auto).

        Optional (same as add function):
        - LLM_PROVIDER, LLM_MODEL, VECTOR_DB_PROVIDER, GRAPH_DATABASE_PROVIDER
        - LLM_RATE_LIMIT_ENABLED: Enable rate limiting (default: False)
        - LLM_RATE_LIMIT_REQUESTS: Max requests per interval (default: 60)
    """
    # Removed options, handled before anything else because cognify() forwards
    # unknown kwargs into the extraction LLM call, where a deleted parameter
    # name would be silently swallowed.
    if "functional_relationships" in kwargs:
        raise TypeError(
            "cognify() no longer accepts functional_relationships; "
            "improve() reviews conflicts by default"
        )
    drop_deprecated_temporal_cognify(kwargs)

    codegraph = validate_codegraph_config(codegraph_config)
    code_graph_batch_size = codegraph.get("batch_size", DEFAULT_CODE_GRAPH_BATCH_SIZE)
    index_vectors = codegraph.get("index_vectors", False)

    # Imported here: graph_model_utils -> llm_graph_model -> cognee.tasks.graph, which
    # imports back into this package at module load.
    from cognee.shared.graph_model_utils import resolve_graph_model

    # A schema dict becomes a class here, before any check or run. The caller's own
    # form is kept in graph_model: a remote instance is sent what the caller gave.
    graph_model_class = resolve_graph_model(graph_model)

    if data is not None:
        if isinstance(datasets, (str, UUID)):
            datasets = [datasets]
        if datasets is None or len(datasets) != 1:
            raise ValueError("data requires exactly one dataset in datasets.")
        if not data:
            raise ValueError("data must contain at least one Data row.")
        if dry_run:
            raise ValueError("dry_run estimates whole datasets; it does not accept data.")

    if reserved_run is not None and dry_run:
        raise ValueError("dry_run runs no pipeline; it cannot continue a reserved run.")

    cognify_config = get_cognify_config()
    # The extractor decision is made once, here, before any branch. Branches
    # that cannot honour it raise below instead of silently running something
    # other than what the caller selected.
    resolved_extractor = resolve_extractor(extractor, cognify_config)
    resolved_summary_method = resolve_summary_method(summary_method, cognify_config)

    if dry_run and resolved_extractor == GLINER_DEMO_EXTRACTOR:
        raise ValueError(
            "dry_run estimates the LLM extraction pipeline only; it has no cost model "
            "for the gliner_demo extractor."
        )

    if chunk_attachment is not None:
        # cognify() forwards unknown kwargs into the LLM call, which also takes
        # **kwargs, so an unusable value here has to raise rather than vanish.
        if chunk_attachment not in ("direct", "all"):
            raise ValueError(
                f"Invalid chunk_attachment {chunk_attachment!r}; expected 'direct', 'all', or None."
            )
        if not issubclass(graph_model_class, DataPoint):
            raise ValueError(
                "chunk_attachment requires a custom DataPoint graph_model; "
                f"{graph_model_class.__name__!r} is not a DataPoint subclass."
            )

    # Route to remote instance if connected via serve()
    from cognee.api.v1.serve.state import get_remote_client

    client = get_remote_client()
    if client is not None:
        if data is not None:
            raise ValueError(
                "data is not supported while connected to a remote Cognee instance. "
                "Call cognee.disconnect() to process selected data locally."
            )
        if reserved_run is not None:
            raise ValueError(
                "reserved_run is not supported while connected to a remote Cognee instance: "
                "the remote runs the pipeline and records its own run."
            )
        if chunk_attachment is not None:
            raise ValueError(
                "chunk_attachment is not supported while connected to a remote Cognee "
                "instance. Call cognee.disconnect() to use it locally."
            )
        if dry_run:
            raise ValueError(
                "dry_run is not supported while connected to a remote Cognee instance. "
                "Call cognee.disconnect() to estimate against local data."
            )
        if extractor is not None:
            # client.cognify() has no extractor field yet; the remote would
            # silently run its own default, so an explicit choice has to raise.
            raise ValueError(
                "extractor is not supported while connected to a remote Cognee "
                "instance. Call cognee.disconnect() to choose the extractor locally."
            )
        if summary_method is not None:
            # Same as extractor: client.cognify() has no summary_method field.
            raise ValueError(
                "summary_method is not supported while connected to a remote Cognee "
                "instance. Call cognee.disconnect() to choose the summary method locally."
            )
        if early_chunk_indexing is not None:
            # Same again: the remote runs its own EARLY_CHUNK_INDEXING setting.
            raise ValueError(
                "early_chunk_indexing is not supported while connected to a remote Cognee "
                "instance. Call cognee.disconnect() to choose it locally."
            )
        if ontology_file_path is not None:
            # POST /cognify takes no ontology path, and the file is on this
            # machine, not the server's: forwarding would silently drop it.
            raise ValueError(
                "ontology_file_path is not supported while connected to a remote Cognee "
                "instance. Call cognee.disconnect() to use the ontology locally."
            )
        if data_item_executor is not None:
            # An executor is an object of this process: POST /cognify cannot
            # carry it, and where the remote runs its items is the remote's.
            raise ValueError(
                "data_item_executor is not supported while connected to a remote Cognee "
                "instance. Call cognee.disconnect() to run the pipeline locally."
            )
        return await client.cognify(
            datasets,
            chunk_size=chunk_size,
            chunks_per_batch=chunks_per_batch,
            custom_prompt=custom_prompt,
            run_in_background=run_in_background,
            graph_model=graph_model,
            # Only what cognify would do differently: the client refuses a server
            # that predates the field, which a config restating the defaults (or
            # holding only add()'s keys) must not trip. A clone token stays here.
            codegraph_config=cognify_codegraph_options(codegraph) or None,
        )

    chunker = resolve_chunker(chunker)

    import time as _time

    _cognify_start_ns = _time.monotonic_ns()

    with new_span("memory.process") as span:
        span.set_attribute(MEMORY_SYSTEM, "cognee")
        span.set_attribute(MEMORY_OPERATION, "process")
        span.set_attribute(COGNEE_PIPELINE_NAME, "cognify")
        if datasets is not None:
            span.set_attribute("cognee.cognify.datasets", str(datasets))

        from cognee.modules.migrations.startup import run_migrations_and_block

        await run_migrations_and_block(datasets, user)

        # Whether the caller passed its own ontology configuration decides if
        # another process can rebuild this call's tasks (see portable_args below).
        caller_config = config
        config = resolved_ontology_config(config, ontology_file_path)

        if dry_run:
            from cognee.modules.cognify.estimator import estimate_cognify_dry_run

            return await estimate_cognify_dry_run(
                datasets,
                user=user,
                graph_model=graph_model_class,
                chunker=chunker,
                chunk_size=await resolve_chunk_size(chunk_size),
                custom_prompt=custom_prompt,
                summary_method=resolved_summary_method,
            )

        # Runtime installation can take minutes (torch). Complete it before
        # entering a dataset lock so writes and other runs are not held up.
        # The locked callback revalidates with installation disabled: a document
        # added after this scan fails clearly instead of installing under the lock.
        # Only the GLiNER extractor has a runtime to install, so the LLM extractor
        # reads neither the datasets nor their rows here.
        runtime_ensured = False
        if resolved_extractor == GLINER_DEMO_EXTRACTOR:
            from cognee.modules.data.methods import (
                get_authorized_existing_datasets,
                get_dataset_data,
                get_selected_dataset_data,
            )
            from cognee.modules.users.methods import get_default_user

            preflight_user = user if user is not None else await get_default_user()
            requested = _as_dataset_list(datasets)
            preflight_datasets = await get_authorized_existing_datasets(
                requested, "write", preflight_user
            )
            for dataset in preflight_datasets:
                # A selection decides for its own rows: a pending document outside it
                # must not install the runtime for a run that will not process it.
                items = (
                    await get_selected_dataset_data(dataset.id, data)
                    if data is not None
                    else await get_dataset_data(dataset.id)
                )
                if not _pending_items_are_code_only(items, dataset.id, incremental_loading):
                    await ensure_extractor_runtime(resolved_extractor, cognify_config)
                    runtime_ensured = True
                    break

        async def build_standard_tasks():
            return await build_standard_cognify_tasks(
                user=user,
                graph_model=graph_model_class,
                chunker=chunker,
                chunk_size=chunk_size,
                config=config,
                custom_prompt=custom_prompt,
                chunks_per_batch=chunks_per_batch,
                chunk_attachment=chunk_attachment,
                summary_method=resolved_summary_method,
                early_chunk_indexing=early_chunk_indexing,
                extractor=resolved_extractor,
                **kwargs,
            )

        gliner_tasks_deferred = False
        if resolved_extractor == GLINER_DEMO_EXTRACTOR and not runtime_ensured:
            from cognee.tasks.graph.gliner_demo.install import gliner_runtime_installed

            gliner_tasks_deferred = not gliner_runtime_installed()

        if gliner_tasks_deferred:
            # Building the GLiNER tasks imports gliner2, which a code-only run must not
            # need. Without the runtime the list stays empty and prepare_cognify_run
            # fills it under the dataset lock, once a row that needs it has appeared.
            check_gliner_demo_arguments(graph_model_class, custom_prompt, kwargs)
            standard_tasks = []
        else:
            standard_tasks = await build_standard_tasks()

        # One task list per route, each wired explicitly (see CognifyTaskResolver).
        tasks_by_route = {
            CognifyRoute.STANDARD: standard_tasks,
            CognifyRoute.DLT_SOURCE: await get_dlt_tasks(
                chunk_size=chunk_size, chunks_per_batch=chunks_per_batch, config=config
            ),
            CognifyRoute.CODE: get_code_file_tasks(
                batch_size=code_graph_batch_size, index_vectors=index_vectors
            ),
            CognifyRoute.CODE_REPO: get_code_repo_tasks(
                batch_size=code_graph_batch_size,
                index_vectors=index_vectors,
                extract_first_lessons=codegraph.get("extract_first_lessons", False),
            ),
        }

        # By calling get pipeline executor we get a function that will have the run_pipeline run in the background or a function that we will need to wait for
        pipeline_executor_func = get_pipeline_executor(run_in_background=run_in_background)

        # The indexing pipeline runs first, as its own run per dataset, unless
        # early chunk indexing is off. Only standard-routed items go through
        # it: DLT manifests write their row chunks in one LLM-free pass anyway
        # and the code routes produce no text chunks, so those items resolve to
        # an empty list and the indexing run leaves them out.
        use_indexing = (
            early_chunk_indexing
            if early_chunk_indexing is not None
            else cognify_config.early_chunk_indexing
        )

        # Another process can rebuild a task list only from JSON, and shares
        # this one's environment but none of its memory or local files. So a
        # run is not portable, and its items always run in this process, when
        # the call passes a custom chunker (a class) or per-call vector or
        # graph database configuration (context variables of this process).
        # That is all the indexing run depends on; the cognify run has more
        # below. Why a run stays is kept for its log (see portable_spec).
        portable_chunking = None
        chunking_stays_because = None
        if chunker is not TextChunker:
            chunking_stays_because = "the call passes a chunker of its own"
        elif vector_db_config is not None or graph_db_config is not None:
            chunking_stays_because = "the call passes a vector or graph database configuration"
        else:
            # Resolved here, not sent as given: a setting changed in this
            # process only (cognee.config) must not make another process cut
            # different chunks than this one would.
            portable_chunking = {
                "chunk_size": await resolve_chunk_size(chunk_size),
                "chunks_per_batch": resolve_chunks_per_batch(chunks_per_batch),
            }

        resolve_indexing_tasks = None
        if use_indexing:
            resolve_indexing_tasks = CognifyTaskResolver(
                {
                    CognifyRoute.STANDARD: await get_indexing_tasks(
                        chunker=chunker, chunk_size=chunk_size, chunks_per_batch=chunks_per_batch
                    ),
                    CognifyRoute.DLT_SOURCE: [],
                    CognifyRoute.CODE: [],
                    CognifyRoute.CODE_REPO: [],
                },
                portable_chunking,
                PORTABLE_INDEXING_RESOLVER,
                stays_because=chunking_stays_because,
            )

        # The cognify run is not portable either when the call passes its own
        # ontology config (an object), an ontology file (a path on this
        # machine), extra extraction kwargs, or a graph model another process
        # cannot build (see graph_model_schema_for_workers).
        portable_args = None
        stays_because = chunking_stays_because
        if stays_because is not None:
            pass
        elif caller_config is not None:
            stays_because = "the call passes an ontology configuration of its own"
        elif ontology_file_path is not None:
            stays_because = "the call passes an ontology file"
        elif kwargs:
            stays_because = (
                f"the call passes extraction arguments of its own ({', '.join(sorted(kwargs))})"
            )
        else:
            model_travels, graph_model_schema = graph_model_schema_for_workers(graph_model_class)
            if model_travels:
                portable_args = {
                    **portable_chunking,
                    "custom_prompt": custom_prompt,
                    "summary_method": resolved_summary_method,
                    "early_chunk_indexing": use_indexing,
                    "extractor": resolved_extractor,
                    "graph_model_schema": graph_model_schema,
                    "chunk_attachment": chunk_attachment,
                    "dlt_chunks_per_batch": resolve_dlt_chunks_per_batch(chunks_per_batch),
                }
            else:
                stays_because = (
                    "another process cannot build its graph model (a class written in Python, "
                    "or a schema that names a class it does not define)"
                )
        resolve_cognify_tasks = CognifyTaskResolver(
            tasks_by_route,
            portable_args,
            portable_routes=COGNIFY_PORTABLE_ROUTES,
            stays_because=stays_because,
        )

        async def prepare_cognify_run(items, dataset):
            # For the GLiNER extractor and for a run over selected data. run_pipeline
            # invokes this under its dataset lock, with the same rows it will process,
            # revalidating the earlier GLiNER preflight scan.
            from cognee.modules.pipelines.layers.setup_and_check_environment import (
                setup_and_check_environment,
            )

            code_only = _pending_items_are_code_only(items, dataset.id, incremental_loading)
            if not code_only:
                await ensure_extractor_runtime(
                    resolved_extractor,
                    cognify_config.model_copy(update={"gliner_auto_install": False}),
                )
                if gliner_tasks_deferred and not standard_tasks:
                    # The runtime became importable after the tasks were built empty.
                    # The routes hold this very list, so filling it is enough.
                    standard_tasks.extend(await build_standard_tasks())
            # run_pipeline derives needs_llm itself for a task list, but this call
            # passes a resolver — so use the union over every wired route: the
            # tasks that can actually run are the authority on whether the LLM
            # connection probe is needed.
            needs_llm = not code_only and pipeline_needs_llm(
                task for route_tasks in tasks_by_route.values() for task in route_tasks
            )
            await setup_and_check_environment(
                vector_db_config,
                graph_db_config,
                # index_vectors embeds the code facts, so its embedding probe stays.
                skip_connection_test=code_only and not index_vectors,
                needs_llm=needs_llm,
            )

        if resolved_extractor == GLINER_DEMO_EXTRACTOR or data is not None:
            # A run whose pending items all take the code routes runs enola only: it never
            # calls the graph extractor or the LLM, and the embeddings only with
            # codegraph_config index_vectors, so a keyless code-only
            # run must not pull in torch (SDK-795), and a code-only run over selected data
            # (GitHub sync) must not probe providers whichever extractor is configured.
            # That is only known from the rows, so it is decided under the dataset lock.
            run_environment = {
                "skip_connection_test": True,
                "before_run": prepare_cognify_run,
            }
        else:
            # The union over every wired route, as above. The probes run before the
            # dataset lock.
            run_environment = {
                "needs_llm": pipeline_needs_llm(
                    task for route_tasks in tasks_by_route.values() for task in route_tasks
                )
            }

        run_extras = {"graph_extractor": resolved_extractor}

        # Errors of documents whose new revision could not be built, by dataset: reported
        # on the dataset's run when it ends (``_runs_reporting_revisions``).
        revision_failures: dict[UUID, list[Exception]] = {}
        apply_pending_revisions = partial(
            _apply_pending_revisions,
            failures=revision_failures,
            llm_config=llm_config,
            embedding_config=embedding_config,
            data=data,
            graph_model=graph_model_class,
            custom_prompt=custom_prompt,
            chunker=chunker,
            extractor=resolved_extractor,
            vector_db_config=vector_db_config,
            graph_db_config=graph_db_config,
        )

        try:
            # One executor call drives both runs (see
            # cognee.modules.cognify.memory_pipelines): blocking mode still
            # returns the cognify run's final info per dataset, background mode
            # the cognify run's started info.
            result = await pipeline_executor_func(
                pipeline=partial(_runs_reporting_revisions, revision_failures),
                indexing_tasks=resolve_indexing_tasks,
                before_selection=apply_pending_revisions,
                datasets=datasets,
                data=data,
                tasks=resolve_cognify_tasks,
                pipeline_name=COGNIFY_PIPELINE_NAME,
                user=user,
                vector_db_config=vector_db_config,
                graph_db_config=graph_db_config,
                incremental_loading=incremental_loading,
                data_per_batch=data_per_batch,
                **run_environment,
                rollback_handler=cognify_rollback_handler,
                llm_config=llm_config,
                embedding_config=embedding_config,
                data_cache=data_cache,
                data_item_executor=data_item_executor,
                reserved_run=reserved_run,
                extras=run_extras,
                # Reconcile the structure document sources describe, also when an
                # item failed: one bad page must not freeze the tree of the rest.
                after_items_ran=_after_items_ran,
                # Fold the vector fragments this run wrote, once per dataset,
                # after the run is recorded complete; bounded per run, so a
                # bloated store drains over several cognify runs.
                after_run_completed=compact_vector_store,
            )
        except AfterRunHookError as error:
            # Every run completed and its data is stored; only the step after it
            # failed. raise_on_error=False reports that on the runs, like an
            # errored run, instead of raising.
            if raise_on_error:
                # A dataset whose run errored outranks one whose data is stored.
                raise_if_cognify_errored(error.run_info)
                raise
            logger.warning("cognify: the step after the run failed: %s", error)
            result = error.run_info
        except Exception as error:
            # Run-level failures (e.g. an AuthenticationError escaping a task)
            # re-raise straight out of the pipeline generator, bypassing the
            # errored-run-info path below. Wrap them in the same typed,
            # classified exception so foreground callers see ONE failure
            # surface either way; raise_on_error=False keeps the raw exception
            # (today's behavior). Already-typed cognee errors — e.g.
            # PermissionDeniedError / DatasetNotFoundError from dataset
            # resolution — pass through unchanged so callers' except clauses
            # keep matching.
            from cognee.exceptions import CogneeApiError

            if raise_on_error and not run_in_background and not isinstance(error, CogneeApiError):
                raise _wrap_cognify_exception(error, datasets) from error
            raise

        # Loud-by-default failure: a silently "errored" run info is invisible to
        # first-time users (57% of first SDK cognify runs errored and 0 of those
        # accounts ever searched — the run object was never inspected). Raise a
        # typed, classified error instead; batch/pipeline users opt out with
        # raise_on_error=False. Background runs can't raise here — their errors
        # land on the run record and the warm-up marker.
        if raise_on_error and not run_in_background:
            raise_if_cognify_errored(result)

        dataset_desc = str(datasets) if datasets else "all datasets"
        span.set_attribute(
            COGNEE_RESULT_SUMMARY,
            f"Cognify completed for {dataset_desc}",
        )

        _duration_ms = (_time.monotonic_ns() - _cognify_start_ns) / 1_000_000
        _attrs = {"memory.system": "cognee", "memory.operation": "process"}
        record_operation_duration(_duration_ms, _attrs)

        return result


async def get_default_tasks(  # TODO: Find out a better way to do this (Boris's comment)
    user: User = None,
    graph_model: BaseModel = KnowledgeGraph,
    chunker=None,
    chunk_size: int | None = None,
    config: Config = None,
    custom_prompt: str | None = None,
    chunks_per_batch: int | None = None,
    chunk_attachment: Literal["direct", "all"] | None = None,
    summary_method: Literal["llm", "from_extraction"] | None = None,
    early_chunk_indexing: bool | None = None,
    **kwargs,
) -> list[Task]:
    chunker = resolve_chunker(chunker)
    cognify_config = get_cognify_config()
    summary_method = summary_method or cognify_config.summary_method
    if early_chunk_indexing is None:
        early_chunk_indexing = cognify_config.early_chunk_indexing
    chunks_per_batch = resolve_chunks_per_batch(chunks_per_batch)

    # EXTRACT: classify raw Data items into typed Document objects, then split
    # them into semantic text chunks. needs_llm=False marks the tasks that
    # never call the LLM; the run's need is the union over the tasks, so the
    # LLM connection probe runs exactly when some task in the list will use it.
    tasks = list(build_chunking_tasks(chunker, await resolve_chunk_size(chunk_size)))
    if early_chunk_indexing:
        # The indexing pipeline (get_indexing_tasks) stored and embedded these
        # very chunks before this run; find them in the vector store so the
        # final add_data_points upserts them without embedding them again
        # (SDK-397).
        tasks.append(
            Task(
                find_indexed_chunks,
                task_config={"batch_size": chunks_per_batch},
                needs_llm=False,
            )
        )
    tasks += [
        # COGNIFY: extract entities and relationships into a knowledge graph and
        # summarize each chunk for retrieval with the LLM.
        Task(
            extract_graph_and_summarize,
            graph_model=graph_model,
            config=config,
            custom_prompt=custom_prompt,
            chunk_attachment=chunk_attachment,
            summary_method=summary_method,
            task_config={"batch_size": chunks_per_batch},
            **kwargs,
        ),
        # LOAD: persist nodes, edges, and embeddings to graph/vector DBs
        Task(
            add_data_points,
            task_config={"batch_size": chunks_per_batch},
            needs_llm=False,
        ),
    ]
    # The audit ledger (PROVENANCE_TRACKING) is not a task here: add_data_points
    # records it at the storage seam, so every writer is covered, not just cognify.

    return tasks


async def get_indexing_tasks(
    chunker=None,
    chunk_size: int | None = None,
    chunks_per_batch: int | None = None,
) -> list[Task]:
    """The indexing pipeline's task list: classify, chunk, store + embed the chunks.

    Run as ``indexing_pipeline`` before the cognify pipeline (SDK-397), it makes
    a dataset answer chunk-based searches before any entity is extracted. No
    task calls the LLM. Its chunking step comes from ``build_chunking_tasks``,
    as the cognify task lists' does, so both runs cut the same chunks and the
    cognify run finds them in the store instead of embedding them again. The
    temporal hints are left out: nothing here reads them, and the cognify run
    computes its own when it re-chunks.
    """
    chunker = resolve_chunker(chunker)
    return [
        *build_chunking_tasks(chunker, await resolve_chunk_size(chunk_size), temporal_hints=False),
        # LOAD: chunk and document nodes to the graph, chunk text to the vector
        # store. From here on the dataset is searchable at chunk level.
        Task(
            index_chunks_for_search,
            task_config={"batch_size": resolve_chunks_per_batch(chunks_per_batch)},
            needs_llm=False,
        ),
    ]


async def get_dlt_tasks(
    chunk_size: int | None = None,
    chunks_per_batch: int | None = None,
    *,
    config: Config,
) -> list[Task]:
    """Deterministic pipeline for DLT-source manifest datasets.

    No LLM tasks: each manifest row becomes one DocumentChunk (vector-indexed
    by add_data_points) and the graph structure comes from the relational
    schema via extract_dlt_source_edges. ``config`` is the one cognify resolved:
    its ontology resolver and authoritative sources align the tables.
    """
    from cognee.tasks.ingestion.extract_dlt_source_edges import extract_dlt_source_edges
    from cognee.tasks.ingestion.purge_stale_dlt_source_artifacts import (
        purge_stale_dlt_source_artifacts,
    )

    chunks_per_batch = resolve_dlt_chunks_per_batch(chunks_per_batch)

    return [
        # EXTRACT: classify manifest Data items into DltSourceDocument objects
        Task(classify_documents, needs_llm=False),
        # PURGE: manifests have stable ids — drop the source's previously
        # derived artifacts so re-emission replaces instead of accreting.
        Task(purge_stale_dlt_source_artifacts, needs_llm=False),
        # EXTRACT: one DocumentChunk per manifest row (no text chunking)
        Task(
            extract_chunks_from_documents,
            max_chunk_size=await resolve_chunk_size(chunk_size),
            chunker=TextChunker,
            needs_llm=False,
        ),
        # LOAD: persist row chunks and embeddings to graph/vector DBs
        Task(
            add_data_points,
            task_config={"batch_size": chunks_per_batch},
            needs_llm=False,
        ),
        # LOAD: schema nodes and deterministic FK edges from the manifest.
        # Cross-batch dedup state lives in ctx.extras (per data item = per
        # source), so these Task objects are safe to share across datasets.
        Task(
            extract_dlt_source_edges,
            ontology_resolver=config["ontology_config"]["ontology_resolver"],
            authoritative_sources=config["ontology_config"]["authoritative_sources"],
            needs_llm=False,
        ),
    ]


def resolve_dlt_chunks_per_batch(chunks_per_batch: int | None) -> int:
    """The rows the DLT list stores at a time: the explicit value, else the
    CHUNKS_PER_BATCH setting, else 100."""
    if chunks_per_batch is not None:
        return chunks_per_batch
    configured = get_cognify_config().chunks_per_batch
    return configured if configured is not None else 100
