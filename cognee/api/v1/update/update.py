from time import perf_counter
from typing import Any, Literal
from uuid import UUID

from fastapi import UploadFile
from pydantic import BaseModel

from cognee.api.v1.add import add
from cognee.api.v1.cognify import cognify
from cognee.api.v1.forget import forget
from cognee.api.v1.update.incremental import (
    IncrementalUpdateNotPossible,
    RefusalReason,
    incremental_update,
    recorded_chunk_budget,
)
from cognee.api.v1.update.result import Fallback, UpdateError, UpdateResult
from cognee.modules.chunking.chunk_policy import DEFAULT_CHUNK_POLICY, ChunkPolicy
from cognee.modules.chunking.Chunker import Chunker
from cognee.modules.chunking.chunker_registry import resolve_chunker
from cognee.modules.cognify.config import (
    ensure_extractor_runtime,
    get_cognify_config,
    resolve_extractor,
)
from cognee.modules.data.exceptions import StoredFileNotRemovedError
from cognee.modules.pipelines.models.PipelineRunInfo import get_errored_run_info
from cognee.modules.users.methods import get_default_user
from cognee.modules.users.models import User
from cognee.shared.data_models import KnowledgeGraph
from cognee.shared.logging_utils import get_logger

logger = get_logger("update")

# What a caller is told when the full rebuild stops at a file it could not remove.
REBUILD_INTERRUPTED = (
    "The update stored the document's new content but did not finish: its memory has not "
    "been rebuilt. Run the update again to rebuild it."
)


async def update(
    data_id: UUID,
    data: str | list[str] | UploadFile | list[UploadFile],
    dataset_id: UUID,
    user: User = None,
    node_set: list[str] | None = None,
    vector_db_config: dict | None = None,
    graph_db_config: dict | None = None,
    preferred_loaders: dict[str, dict[str, Any]] | None = None,
    incremental_loading: bool = True,
    data_cache: bool = True,
    chunk_level_diff: bool = True,
    graph_model: type[BaseModel] = KnowledgeGraph,
    custom_prompt: str | None = None,
    chunker: type[Chunker] | None = None,
    policy: ChunkPolicy = DEFAULT_CHUNK_POLICY,
    extractor: Literal["llm", "gliner_demo", "gliner"] | None = None,
) -> dict:
    """
    Replace one stored document's content and bring its memory up to date in one call.

    update() combines the steps a caller would otherwise sequence by hand (authorize, find
    the document, drop its stale graph and vectors, re-add, re-cognify). By default it
    diffs the new content against the stored text and re-extracts only the chunks the
    edit touched. When that path is switched off or not possible it rebuilds the
    document's memory in full, and the result says which path ran and, on a rebuild, why.
    Both paths resolve the chunker and extractor the way ``cognify()`` does. A full rebuild
    also reuses the chunk token budget recorded on the document's stored chunks (when the
    current provider limit allows it), so the document keeps its chunk granularity.
    Write permission on ``dataset_id`` is checked before the id is looked up.

    When connected to a remote instance via ``serve()``, the call is proxied to
    ``PATCH /api/v1/update``. Only ``data``, ``data_id``, ``dataset_id``, ``node_set`` and
    ``chunk_level_diff`` are sent, and the server applies its own configuration. Non-default
    store, loader, extraction and chunking arguments are named in a logged warning.

    The document keeps its ``data_id`` across updates — on EVERY path. The
    incoming id is resolved first (exact, or the recorded pre-fork
    ``legacy_id``), the chunk-level incremental path operates on the resolved
    row in place, and the full rebuild drops the document's memory and
    refreshes the same row with a pinned re-add — the row is never deleted, so
    externally held id mappings never break and a failed rebuild leaves a
    document to re-cognify rather than a document that is gone.
    Exactly one document is replaced per call — lists of more than one item
    are rejected. An id that resolves to no document raises
    ``UpdateTargetNotFoundError`` (404) — update() never creates documents;
    use add() for that.

    Supported Input Types:
        - **Text strings**: Direct text content (str) - any string not starting with "/" or "file://"
        - **File paths**: Local file paths as strings in these formats:
            * Absolute paths: "/path/to/document.pdf"
            * File URLs: "file:///path/to/document.pdf" or "file://relative/path.txt"
            * S3 paths: "s3://bucket-name/path/to/file.pdf"
        - **File uploads**: FastAPI ``UploadFile`` objects, which is what
          ``PATCH /api/v1/update`` hands in for its multipart ``data`` field. Plain open
          file objects (``open(path, "rb")``, ``BytesIO``) are not accepted: pass the
          file's path instead.

    Supported File Formats:
        - Text files (.txt, .md, .csv)
        - PDFs (.pdf)
        - Images (.png, .jpg, .jpeg) - extracted via OCR/vision models
        - Audio files (.mp3, .wav) - transcribed to text
        - Code files (.py, .js, .ts, etc.) - parsed for structure and content
        - Office documents (.docx, .pptx)

    Args:
        data_id: UUID of existing data to update (current or pre-fork)
        data: The latest version of the data. ``data_id`` names the document, so the
            replacement may carry any filename; the new name lands on the row. Can be:
            - Single text string: "Your text content here"
            - DLT resource or source: replaces a DLT source manifest under the same
              source name. Like a changed CSV file, it keeps the source's memory: the
              rows that changed are read and built again, the others are left as
              they are (the whole source when its rows cannot be compared).
            - Absolute file path: "/path/to/document.pdf"
            - File URL: "file:///absolute/path/to/document.pdf" or "file://relative/path.txt"
            - S3 path: "s3://my-bucket/documents/file.pdf"
            - File upload: a FastAPI UploadFile, as PATCH /api/v1/update receives it
        dataset_id: UUID of the dataset holding the document (required).
        user: User object for authentication and permissions. Uses default user if None.
              Default user: "default_user@example.com" (created automatically on first use).
              Users can only access datasets they have permissions for.
        node_set: Optional list of node identifiers used to organize and filter data points
                 in the knowledge graph. Not an access-control mechanism.
                 update() is a PATCH for document metadata: node_set, and the label,
                 external_metadata and node_set of a DataItem, keep their stored values
                 when not passed; an explicit empty value (node_set=[], label="",
                 external_metadata={}) clears them; a value replaces them (the call's
                 and the item's node_set together, as on add). Passing any of them runs
                 the full rebuild, since the chunk-level path does not touch document
                 metadata.
        vector_db_config: Optional configuration for vector database (for custom setups).
                 Chunk-level incremental updates do not support per-call config
                 forwarding: when provided, the update runs full ingestion
                 instead (a warning is logged). For incremental updates,
                 configure stores through environment settings and the
                 dataset-context database routing system.
        graph_db_config: Optional configuration for graph database (for custom setups).
                 Same routing note as vector_db_config.
        preferred_loaders: Loader names to try first, each mapped to that loader's options,
                 as on ``add()``. Applies to both paths.
        incremental_loading: Forwarded to ``add()`` and ``cognify()`` on the full rebuild.
                 The rebuild's cognify runs over the whole dataset, so ``False``
                 (together with ``data_cache=False``) re-extracts every document in
                 it, not only this one.
        data_cache: Forwarded to ``add()`` and ``cognify()`` on the full rebuild; see
                 ``incremental_loading``.
        graph_model: Graph schema used for extraction, as on ``cognify()``. Anything other
                 than the default ``KnowledgeGraph`` runs the full rebuild. The stored
                 chunks do not record which model built them, so extracting only the
                 edited chunks with another model would mix two schemas in one document.
        custom_prompt: Extraction prompt, as on ``cognify()``. Setting it runs the full
                 rebuild for the same reason as graph_model.
        chunk_level_diff: When True (default), diff the new content against the stored
                 processed text and replace only the chunks the edit touched — unaffected
                 chunks keep their nodes, entities, and summaries. Falls back to the full
                 rebuild (memory dropped, row refreshed by a pinned re-add, cognify) when
                 chunk-level preconditions are
                 not met (first ingestion, non-text content, unverified graph adapter,
                 a code file or a DLT source manifest — those routes keep no chunks).
                 Permission errors always propagate and never trigger the fallback.
        chunker: Chunking strategy for both paths: the chunk-level path cuts the edited
                 regions with it and the full rebuild cuts the whole document with it.
                 None uses the chunker DEFAULT_CHUNKER names (TextChunker when unset),
                 as ``cognify()`` does. The chunk-level path needs the chunker that
                 built the document's stored chunks: a mismatch is refused
                 (``unsupported_chunker``) and the document is rebuilt with this one,
                 so the first update after a deployment changes its default chunker
                 rebuilds the document once and later updates are chunk-level again.
                 Chunks stored before cognee 1.5.4 carry no chunker id: TextChunker
                 still updates them chunk-level, any other chunker rebuilds them.
        policy: Decides which chunks exist after the edit and what happens to the old
                 ones. Replaceable without touching storage or update orchestration.
                 Chunk-level path only; not exposed on the HTTP route.
        extractor: Which implementation extracts the graph for the replaced chunks,
                 resolved exactly as ``cognify()`` resolves it: "llm", "gliner_demo"
                 (no LLM call), or None for the ``GRAPH_EXTRACTOR`` setting, whose
                 default ``auto`` picks the LLM when a usable key is configured and
                 the GLiNER demo otherwise. Applies to both the chunk-level path and
                 the full rebuild. Use the extractor the document was ingested with;
                 the baseline does not record it.

    Returns:
        One dict on every path (schema: ``UpdateResult``), a superset of the
        chunk-level summary returned before:
            - ``status``: "incremental" (chunks replaced), "unchanged" (no content
              change), "full_rebuild" (memory dropped and rebuilt from the new
              content) or "failed"
              (the rebuild's cognify run errored; ``error`` says why, and the call
              can be retried).
            - ``regions``, ``deleted_chunks``, ``added_chunks``, ``reused_chunks``,
              ``redated_chunks``, ``kept_chunks``, ``reindexed_chunks``,
              ``total_chunks``: the chunk-level counters; None on a rebuild, which
              has no diff.
            - ``data_id``, ``dataset_id``: the document, the handle to retry with.
            - ``duration_seconds``: wall-clock time of the update.
            - ``pipeline_run_id``: the run to inspect; None for a no-op.
            - ``fallback``: set on every rebuild, its ``reason`` and ``detail`` naming
              why the chunk-level path did not run — the caller switched it off, an
              unsupported parameter, or one of the engine's refusals.
            - ``error``: ``error_class`` and ``message`` when ``status`` is "failed".
    """
    # Route to the remote instance when connected via serve(). This must come
    # before any local work: the paths below resolve the LOCAL default user and
    # delete/re-add locally, which against a remote dataset id fails with
    # "Dataset not found" while the remote document stays untouched.
    from cognee.api.v1.serve.state import get_remote_client

    client = get_remote_client()
    if client is not None:
        dropped = [
            name
            for name, value, default in (
                ("vector_db_config", vector_db_config, None),
                ("graph_db_config", graph_db_config, None),
                ("preferred_loaders", preferred_loaders, None),
                ("graph_model", graph_model, KnowledgeGraph),
                ("custom_prompt", custom_prompt, None),
                ("chunker", chunker, None),
                ("policy", policy, DEFAULT_CHUNK_POLICY),
                ("extractor", extractor, None),
            )
            if value is not default
        ]
        if dropped:
            logger.warning(
                "update() is proxied to the remote instance; PATCH /api/v1/update has no "
                "slot for %s — the server applies its own configuration",
                ", ".join(dropped),
            )
        return await client.update(
            data_id=data_id,
            data=data,
            dataset_id=dataset_id,
            node_set=node_set,
            chunk_level_diff=chunk_level_diff,
        )

    started = perf_counter()
    if not user:
        user = await get_default_user()

    from cognee.modules.data.methods import (
        get_authorized_dataset,
        reset_data_pipeline_status,
        resolve_data_id,
    )
    from cognee.modules.ingestion.exceptions import IngestionError
    from cognee.modules.users.exceptions import PermissionDeniedError
    from cognee.tasks.ingestion.data_item import DataItem
    from cognee.tasks.ingestion.resolve_dlt_sources import check_dlt_replacement, is_dlt_input
    from cognee.tasks.ingestion.screen_server_paths import screen_server_paths

    if isinstance(data, list):
        if len(data) != 1:
            raise IngestionError(
                f"update() replaces exactly one document; got a list of {len(data)} items."
            )
        data = data[0]

    # Decide a caller string before anything is dropped: with the gate closed an
    # explicit server path is refused here, not after the full rebuild has
    # already dropped the document's memory, and both paths store the rest as text.
    data = screen_server_paths(data)

    # Authorize before the id is resolved: a caller without write access must
    # not learn from 404-versus-further whether a (dataset, data) pair exists.
    if await get_authorized_dataset(user, dataset_id, "write") is None:
        raise PermissionDeniedError(message="Not authorized to update this dataset")

    # The document KEEPS its data_id through updates. Resolve the incoming id
    # (exact, then pre-fork legacy_id) once, up front: the incremental path
    # operates on the resolved row, and the fallback re-ingests pinned to it.
    # An id that resolves to nothing is a caller error, not a create: ids are
    # random uuid4s now, so a stale or mistyped id can never match — silently
    # creating a second document would hide the mistake as duplication.
    # add() is the path for new documents.
    resolved_id = await resolve_data_id(dataset_id, data_id)
    if resolved_id is None:
        from cognee.api.v1.exceptions import UpdateTargetNotFoundError

        raise UpdateTargetNotFoundError(data_id=data_id, dataset_id=dataset_id)
    pinned_id = resolved_id

    # Why the chunk-level path is not taken, if it is not. Every full rebuild
    # names its cause in the result, so an update that took far longer than
    # usual explains itself instead of leaving the reason in the server log.
    fallback = _full_rebuild_reason(
        chunk_level_diff,
        data,
        node_set,
        graph_model,
        custom_prompt,
        vector_db_config,
        graph_db_config,
    )
    if fallback is not None:
        logger.warning("%s; running full update", fallback[1])

    # One extractor decision for both paths, made the way cognify() makes it,
    # and the runtime it needs made importable before either path starts.
    cognify_config = get_cognify_config()
    resolved_extractor = resolve_extractor(extractor, cognify_config)
    await ensure_extractor_runtime(resolved_extractor, cognify_config)

    # One chunker decision for both paths too, made the way cognify() makes it.
    # Without it a document cut by the deployment's default chunker is compared
    # with TextChunker, refused, and rebuilt in full on every update.
    chunker = resolve_chunker(chunker)

    if fallback is None:
        # Chunk-level incremental path: diff the new text against the stored
        # processed text, replace only the affected chunks — the Data row is
        # updated in place, so the id trivially survives. Falls through to
        # the full flow when its preconditions aren't met (first ingestion,
        # non-text content, stored chunks unavailable). Permission errors
        # propagate — they must never trigger the fallback.
        try:
            summary = await incremental_update(
                data_id=pinned_id,
                data=data,
                dataset_id=dataset_id,
                user=user,
                node_set=node_set,
                preferred_loaders=preferred_loaders,
                graph_model=graph_model,
                custom_prompt=custom_prompt,
                chunker=chunker,
                policy=policy,
                extractor=resolved_extractor,
            )
        except IncrementalUpdateNotPossible as refusal:
            # The reason is a structured field, not just prose: an unsupported
            # chunker and a first ingestion produce the same sentence otherwise,
            # so a permanent misconfiguration is indistinguishable from a
            # one-off in the logs.
            logger.warning(
                "chunk-level update not possible (%s); running full update",
                refusal,
                extra={"refusal_reason": refusal.reason.value},
            )
            fallback = (refusal.reason, str(refusal))
        else:
            return UpdateResult(
                status=summary["status"],
                regions=summary["regions"],
                deleted_chunks=summary["deleted_chunks"],
                added_chunks=summary["added_chunks"],
                reused_chunks=summary["reused_chunks"],
                redated_chunks=summary["redated_chunks"],
                kept_chunks=summary["kept_chunks"],
                reindexed_chunks=summary["reindexed_chunks"],
                total_chunks=summary["total_chunks"],
                data_id=pinned_id,
                dataset_id=dataset_id,
                duration_seconds=round(perf_counter() - started, 3),
                pipeline_run_id=summary["pipeline_run_id"],
            ).model_dump()

    # The rebuild re-cognifies the whole document. It keeps the chunk budget
    # the stored chunks record so the document's granularity survives the
    # rebuild, whichever way the rebuild was decided; None (no baseline, or a
    # recorded budget the current provider cannot take) means the current
    # default.
    fallback_chunk_size = await recorded_chunk_budget(pinned_id, dataset_id, user)

    # A dlt source's identity is decided by the resolver, not by the pinned
    # id, so a replacement the re-add would refuse is refused now, before the
    # document's memory is dropped.
    replacement = data.data if isinstance(data, DataItem) else data
    if is_dlt_input(replacement):
        from cognee.modules.data.methods import get_authorized_dataset

        dataset = await get_authorized_dataset(user, dataset_id, "write")
        await check_dlt_replacement(replacement, pinned_id, dataset.name, user)

    # The rebuild never deletes the document: its memory is dropped and its row
    # refreshed in place, then cognify rebuilds the graph. A table source keeps
    # its memory and has its changed rows replaced (replace_document_content).
    await replace_document_content(
        pinned_id,
        data,
        dataset_id,
        user,
        node_set=node_set,
        vector_db_config=vector_db_config,
        graph_db_config=graph_db_config,
        preferred_loaders=preferred_loaders,
        incremental_loading=incremental_loading,
        data_cache=data_cache,
    )

    cognify_runs = await cognify(
        datasets=[dataset_id],
        user=user,
        vector_db_config=vector_db_config,
        graph_db_config=graph_db_config,
        incremental_loading=incremental_loading,
        data_cache=data_cache,
        graph_model=graph_model,
        custom_prompt=custom_prompt,
        extractor=resolved_extractor,
        chunker=chunker,
        chunk_size=fallback_chunk_size,
        # An errored run is reported as a failed result, not raised: the
        # caller gets the document id and the error to retry this one update.
        # So is a failed step after the completed run (``after_run_error``).
        raise_on_error=False,
    )

    errored = get_errored_run_info(cognify_runs)
    run = errored or next(iter(cognify_runs.values()))
    return UpdateResult(
        status="failed" if errored else "full_rebuild",
        data_id=pinned_id,
        dataset_id=dataset_id,
        duration_seconds=round(perf_counter() - started, 3),
        pipeline_run_id=run.pipeline_run_id,
        fallback=Fallback(reason=fallback[0], detail=fallback[1]),
        error=UpdateError(error_class=errored.error_class, message=errored.error_message)
        if errored
        else None,
        after_run_error=getattr(run, "after_run_error", None),
    ).model_dump()


async def replace_document_content(
    data_id: UUID,
    data: Any,
    dataset_id: UUID,
    user: User,
    *,
    node_set: list[str] | None = None,
    vector_db_config: dict | None = None,
    graph_db_config: dict | None = None,
    preferred_loaders: Any = None,
    incremental_loading: bool = True,
    data_cache: bool = True,
) -> None:
    """Replace a document's content in place and leave it for cognify to build again.

    Its memory (graph nodes, edges, vectors) is dropped while the row and its stored files
    stay; a re-add pinned to ``data_id`` then refreshes the row with the new content, name
    and metadata. A re-add that fails leaves a document with no graph that the next
    cognify() rebuilds from its stored content, not a document that is gone. The row keeps
    its id, owner and pre-fork legacy id by construction.

    A table source (a DLT source manifest) keeps its memory: its re-add compares the source
    with the rows cognee applied, which needs them in the graph, and cognify then replaces
    the rows that changed, as it does for a source added again. Its memory is dropped
    after the re-add when the new content turned out not to be that table source.
    """
    from cognee.modules.data.methods import reset_data_pipeline_status
    from cognee.shared.pipeline_names import ADD_PIPELINE_NAME
    from cognee.tasks.ingestion.data_item import DataItem

    table_source = await _is_table_source(data_id, dataset_id, added=False)
    if table_source:
        # Only the add stamp, so the pinned re-add runs: the cognify stamp tells the
        # re-add that the stored manifest was built, and new content clears it.
        await reset_data_pipeline_status(data_id, dataset_id, (ADD_PIPELINE_NAME,))
    else:
        await forget(data_id=data_id, dataset_id=dataset_id, memory_only=True, user=user)
        # forget() clears the cognify stamp; the add stamp must go too, or the
        # pinned re-add is skipped as already added and the row is never refreshed.
        await reset_data_pipeline_status(data_id, dataset_id)

    if isinstance(data, DataItem):
        data.data_id = data_id
        pinned_item = data
    else:
        pinned_item = DataItem(data=data, data_id=data_id)

    try:
        await add(
            data=pinned_item,
            dataset_id=dataset_id,
            user=user,
            node_set=node_set,
            vector_db_config=vector_db_config,
            graph_db_config=graph_db_config,
            preferred_loaders=preferred_loaders,
            incremental_loading=incremental_loading,
            data_cache=data_cache,
        )
    except StoredFileNotRemovedError as error:
        # The re-add stored the new content and then could not remove a file
        # the row left. The memory dropped above is not rebuilt yet, so the
        # error states that, not just that the content was stored.
        raise StoredFileNotRemovedError(error.not_removed, REBUILD_INTERRUPTED) from error

    if table_source and not await _is_table_source(data_id, dataset_id, added=True):
        await forget(data_id=data_id, dataset_id=dataset_id, memory_only=True, user=user)


async def _is_table_source(data_id: UUID, dataset_id: UUID, *, added: bool) -> bool:
    """Whether the document is a DLT source manifest and, with ``added``, one the add
    pipeline completed: a re-add that went to another document leaves this one unadded."""
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Data
    from cognee.modules.pipelines.models.DataItemStatus import is_item_stamped
    from cognee.shared.pipeline_names import ADD_PIPELINE_NAME
    from cognee.tasks.ingestion.dlt_utils import is_dlt_source_manifest

    async with get_relational_engine().get_async_session() as session:
        stored = await session.get(Data, data_id)
    if stored is None or not is_dlt_source_manifest(stored):
        return False
    return not added or is_item_stamped(stored, ADD_PIPELINE_NAME, dataset_id)


def _full_rebuild_reason(
    chunk_level_diff: bool,
    data,
    node_set,
    graph_model,
    custom_prompt,
    vector_db_config,
    graph_db_config,
) -> tuple[RefusalReason, str] | None:
    """Decide, before the engine is consulted, whether the full rebuild must run.

    Returns the reason and a sentence for the caller, or None when the
    chunk-level path may be attempted. Each cause is a limitation of the
    chunk-level engine: it reconciles chunks, not document metadata; the
    baseline does not persist the model or prompt that produced its graph, so
    a different one applied to fresh chunks only would mix extraction schemas
    inside one document; and it resolves its stores through the dataset
    context, not per-call config dicts, so running it with those would read
    and write the default stores while the caller's stores never see the edit.
    """
    from cognee.tasks.ingestion.data_item import DataItem

    if not chunk_level_diff:
        return RefusalReason.DISABLED, "chunk_level_diff=False was requested"

    data_item_changes_metadata = isinstance(data, DataItem) and (
        data.label is not None or data.external_metadata is not None or data.node_set is not None
    )
    # node_set=[] is a request to clear the stored node set, so it counts as a change.
    if node_set is not None or data_item_changes_metadata:
        return (
            RefusalReason.UNSUPPORTED_METADATA,
            "chunk-level update does not reconcile node_set or document metadata",
        )
    if graph_model is not KnowledgeGraph or custom_prompt is not None:
        return (
            RefusalReason.CUSTOM_EXTRACTION_CONFIG,
            "chunk-level update supports only the default graph model and prompt",
        )
    if vector_db_config is not None or graph_db_config is not None:
        return (
            RefusalReason.PER_CALL_DB_CONFIG,
            (
                "chunk-level update does not take per-call vector_db_config/graph_db_config; "
                "configure stores through environment settings and the dataset-context routing"
            ),
        )
    return None
