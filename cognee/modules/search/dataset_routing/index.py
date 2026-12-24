"""Keep the routing collection equal to the index rows search can address.

A dataset's routing rows are the global context index rows whose ids derive
from the relational database: its root (``create_root_summary_id``) and one
bucket per document (``create_document_bucket_id``, keyed by ``Data.id``).
``sync_dataset_routes`` runs after every index build and reconciles that set
against what the build computed: it writes the rows whose text is new or
changed and deletes the rest. It can only address rows whose document still
has a ``Data`` row, so deletion removes rows itself, while their ids are still
derivable: ``remove_dataset_routes`` with the deleted documents, which also
takes the root, since the root names every document and the index drops its
own root at the same time; ``prune_dataset_routes`` drops the whole
collection, so a prune followed by an embedding model change starts from a
clean table.

Nothing here runs with backend access control off. Every dataset then shares
one store, so there is nothing to route between, and the rows would land in
the store the datasets themselves use.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from cognee.infrastructure.databases.vector.config import get_vectordb_config
from cognee.infrastructure.databases.vector.embeddings.vector_size import engine_vector_size
from cognee.modules.data.methods.get_data_ids_by_dataset import get_data_ids_by_dataset
from cognee.shared.logging_utils import get_logger

from .store import (
    DATASET_ROUTE_COLLECTION,
    get_dataset_route_engine,
    routing_width_matches,
)

if TYPE_CHECKING:
    from cognee.tasks.summarization.models import GlobalContextSummary

logger = get_logger("dataset_routing")


def backend_access_control_enabled() -> bool:
    # Imported at call time: this module is reached from the data methods
    # package, which the context module's own imports lead back to.
    from cognee.context_global_variables import backend_access_control_enabled

    return backend_access_control_enabled()


def _index_rows_per_write() -> int:
    # Imported at call time, like the id functions below: the improve package
    # imports the stages, whose pipelines lead back to this module.
    from cognee.modules.improve.config import get_improve_config

    return get_improve_config().index_rows_per_write


def dataset_route_ids(dataset_id: UUID | str, document_ids: list[UUID | str]) -> list[str]:
    """The routing row ids a dataset can have: its root, then one bucket per document."""
    # The id functions live with the index that writes the nodes; imported here
    # because that package imports the task that calls back into this module.
    from cognee.tasks.memify.global_context_index.ids import (
        create_document_bucket_id,
        create_root_summary_id,
    )

    dataset_key = str(dataset_id)
    return [str(create_root_summary_id(dataset_key))] + [
        str(create_document_bucket_id(dataset_key, str(document_id)))
        for document_id in document_ids
    ]


async def sync_dataset_routes(
    dataset_id: str,
    desired: list[GlobalContextSummary],
    index_engine,
    rows_per_step: int | None = None,
) -> int:
    """Make the dataset's routing rows equal to ``desired``; returns how many rows changed.

    ``desired`` is the full index the build computed (changed or not), so a row
    missing from the collection, for instance after an upgrade that found the
    graph index already built, is written on the next build. A summary whose id
    the read path cannot derive (an ``llm``-method bucket) is not mirrored.
    Nothing is written while the collection's vector width differs from the
    configured model's; the rows wait for a prune.

    The rows are not embedded again: ``index_engine`` is the dataset's own
    vector store, where the index build just embedded these summaries, and the
    rows it stored for them are copied as they are, vector and payload, so a
    routing row is the index row of every other ``<Type>_<field>`` collection
    (the adapter's ``IndexSchema``; ``upsert_raw_vectors`` with no payload
    schema stores that shape). One embedding model for the deployment is what
    makes the copy correct, and it is the assumption routing rests on anyway
    (the width check above is its guard).

    The rows are compared and copied ``rows_per_step`` at a time, never all at
    once: a row is copied with its vector. Left out, ``rows_per_step`` is
    ``IMPROVE_INDEX_ROWS_PER_WRITE``, the size of the index's own writes.

    A sync that writes or deletes rows compacts the routing collection
    afterwards. A compaction failure is logged and does not fail the sync.
    """
    if not backend_access_control_enabled():
        return 0
    if rows_per_step is None:
        rows_per_step = _index_rows_per_write()
    if rows_per_step < 1:
        # A negative size would compare and copy nothing and say nothing.
        raise ValueError(f"rows_per_step must be >= 1, got {rows_per_step}.")

    engine = await get_dataset_route_engine()
    if not await routing_width_matches(engine):
        return 0

    documents = await get_data_ids_by_dataset([UUID(dataset_id)])
    addressable = set(dataset_route_ids(dataset_id, documents.get(UUID(dataset_id), [])))
    wanted = {str(summary.id): summary for summary in desired if str(summary.id) in addressable}

    stale: list[UUID] = []
    unchanged: set[str] = set()
    row_ids = sorted(addressable)
    for start in range(0, len(row_ids), rows_per_step):
        page = row_ids[start : start + rows_per_step]
        existing = {
            str(row.id): (row.payload or {}).get("text")
            for row in await engine.retrieve(DATASET_ROUTE_COLLECTION, page)
        }
        stale.extend(UUID(row_id) for row_id in existing if row_id not in wanted)
        unchanged.update(
            row_id
            for row_id, text in existing.items()
            if row_id in wanted and text == wanted[row_id].text
        )
    changed = [summary for row_id, summary in wanted.items() if row_id not in unchanged]
    if stale:
        await engine.delete_data_points(DATASET_ROUTE_COLLECTION, stale)
    for start in range(0, len(changed), rows_per_step):
        batch = changed[start : start + rows_per_step]
        rows = await _index_rows(index_engine, dataset_id, batch)
        try:
            await engine.upsert_raw_vectors(
                DATASET_ROUTE_COLLECTION,
                [
                    {
                        "id": summary.id,
                        "vector": rows[str(summary.id)]["vector"],
                        "payload": {
                            key: value
                            for key, value in rows[str(summary.id)].items()
                            if key != "vector"
                        },
                    }
                    for summary in batch
                ],
            )
        except NotImplementedError:
            logger.warning(
                "The %s vector adapter cannot write precomputed vectors; the dataset routing "
                "rows of %s were not written and the dataset is searched without routing.",
                type(engine).__name__,
                dataset_id,
            )
            return len(stale)
    if stale or changed:
        # No cognify runs on the default store, so its compaction never
        # reaches this collection. Each sync appends fragments here.
        try:
            await engine.compact(DATASET_ROUTE_COLLECTION)
        except Exception:
            # The rows are already committed and the callers have writes still
            # to make (bucket edges, the rebuilt root), so a failed compaction
            # must not fail the sync. The next sync that writes compacts again.
            logger.warning(
                "Compaction of the dataset routing collection failed after the sync of %s; "
                "the rows are written.",
                dataset_id,
                exc_info=True,
            )
    logger.info(
        "Dataset routing index for %s: %d row(s) written, %d removed",
        dataset_id,
        len(changed),
        len(stale),
    )
    return len(changed) + len(stale)


async def _index_rows(
    index_engine, dataset_id: str, summaries: list[GlobalContextSummary]
) -> dict[str, dict]:
    """The rows the index build stored for ``summaries``, by id, from the dataset's store.

    Each is the stored payload with the vector under ``"vector"``, as
    ``retrieve(..., include_vector=True)`` returns it.
    """
    from cognee.tasks.memify.global_context_index.constants import (
        GLOBAL_CONTEXT_SUMMARY_COLLECTION,
    )

    rows = await index_engine.retrieve(
        GLOBAL_CONTEXT_SUMMARY_COLLECTION,
        [str(summary.id) for summary in summaries],
        include_vector=True,
    )
    stored = {str(row.id): row.payload for row in rows}
    missing = [str(summary.id) for summary in summaries if str(summary.id) not in stored]
    if missing:
        raise LookupError(
            f"Dataset routing: {len(missing)} index row(s) of dataset {dataset_id} have no "
            f"vector in {GLOBAL_CONTEXT_SUMMARY_COLLECTION}; the index is written before it "
            "is mirrored, so the routing rows copy its vectors instead of embedding again."
        )
    return stored


async def copy_dataset_routes(dataset_id: UUID | str, index_engine) -> int:
    """Write the dataset's routing rows from the index rows its store holds now.

    For when the dataset's vectors were computed again (``reembed_dataset``): the
    routing rows are copies of them, and no index build follows to copy them
    anew. The rows are the ones a build mirrors, the index rows whose id the read
    path can derive (see ``sync_dataset_routes``).

    Nothing is written when ``index_engine`` embeds with another model than the
    routing store, the deployment's, which every routing row is scored against;
    nor, as in a build, while the routing collection's vector width differs from
    that model's. Returns the rows written.
    """
    if not backend_access_control_enabled():
        return 0

    engine = await get_dataset_route_engine()
    if not await _embed_with_one_model(index_engine, engine):
        return 0
    if not await routing_width_matches(engine):
        return 0

    from cognee.tasks.memify.global_context_index.constants import (
        GLOBAL_CONTEXT_SUMMARY_COLLECTION,
    )

    dataset_key = UUID(str(dataset_id))
    documents = await get_data_ids_by_dataset([dataset_key])
    rows = await index_engine.retrieve(
        GLOBAL_CONTEXT_SUMMARY_COLLECTION,
        dataset_route_ids(dataset_key, documents.get(dataset_key, [])),
        include_vector=True,
    )
    if not rows:
        return 0
    try:
        await engine.upsert_raw_vectors(
            DATASET_ROUTE_COLLECTION,
            [
                {
                    "id": row.id,
                    "vector": row.payload["vector"],
                    "payload": {
                        key: value for key, value in row.payload.items() if key != "vector"
                    },
                }
                for row in rows
            ],
        )
    except NotImplementedError:
        logger.warning(
            "The %s vector adapter cannot write precomputed vectors; the dataset routing "
            "rows of %s were not written and the dataset is searched without routing.",
            type(engine).__name__,
            dataset_id,
        )
        return 0
    return len(rows)


async def prepare_dataset_route_width(index_engine) -> None:
    """Apply an explicit routing width before a refresh can remove existing routes."""
    width = get_vectordb_config().vector_collection_dimensions.get(DATASET_ROUTE_COLLECTION)
    if width is None or not backend_access_control_enabled():
        return
    route_engine = await get_dataset_route_engine()
    if not await _embed_with_one_model(index_engine, route_engine):
        return
    stored = await route_engine.get_collection_vector_size(DATASET_ROUTE_COLLECTION)
    if stored is None or stored == width:
        return
    # Only the model's full width is known to hold this model's vectors; any other
    # was written by another model or cannot be shortened to ``width``.
    model_width = await engine_vector_size(route_engine.embedding_engine)
    if stored != model_width:
        logger.warning(
            "Dataset routing stays off: the routing collection holds %d-dimensional vectors, "
            "neither the configured %d nor the embedding model's %d. Drop it "
            "(prune_dataset_routes) to rebuild it.",
            stored,
            width,
            model_width,
        )
        return
    await route_engine.shorten_collection_vectors(DATASET_ROUTE_COLLECTION, width)


async def _embed_with_one_model(index_engine, route_engine) -> bool:
    """Whether a dataset's store and the routing store embed with the same model."""
    index_embedder, route_embedder = index_engine.embedding_engine, route_engine.embedding_engine
    return index_embedder.model == route_embedder.model and await engine_vector_size(
        index_embedder
    ) == await engine_vector_size(route_embedder)


async def remove_dataset_routes(dataset_id: UUID | str, document_ids: list[UUID | str]) -> None:
    """Delete the dataset's root row and the bucket rows of the given documents.

    Called with one document when it, or its memory, is deleted, and with all
    of them when the dataset is. The root goes either way: its text names every
    document, so the index drops it with any of them. After a document deletion
    the index writes a ``from_entities`` root again at once and mirrors it here
    (``rebuild_document_index_root``); the buckets wait for the next build.
    """
    if not backend_access_control_enabled():
        return
    await (await get_dataset_route_engine()).delete_data_points(
        DATASET_ROUTE_COLLECTION,
        [UUID(row_id) for row_id in dataset_route_ids(dataset_id, document_ids)],
    )


async def prune_dataset_routes() -> None:
    """Drop the routing collection; for ``prune_system``.

    The collection's vector width is fixed when it is created, so emptying it
    would leave a prune followed by an ``EMBEDDING_MODEL`` change unable to
    write; dropping it lets the next index build create it at the new width.
    """
    if not backend_access_control_enabled():
        return
    engine = await get_dataset_route_engine()
    try:
        await engine.delete_collection(DATASET_ROUTE_COLLECTION)
    except NotImplementedError:
        logger.warning(
            "The %s vector adapter cannot drop a collection; the dataset routing "
            "collection %s was left in place.",
            type(engine).__name__,
            DATASET_ROUTE_COLLECTION,
        )
