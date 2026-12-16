from collections.abc import AsyncGenerator
from uuid import UUID

from sqlalchemy import select

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.infrastructure.utils.run_cpu_bound import run_cpu_bound
from cognee.modules.chunking.Chunker import Chunker
from cognee.modules.chunking.chunker_registry import (
    chunker_for_document,
    resolve_chunker,
    stamp_chunk,
)
from cognee.modules.cognify.chunk_slots import chunk_slots
from cognee.modules.data.models import Data
from cognee.modules.data.processing.document_types.Document import Document
from cognee.modules.engine.utils.temporal_hints import hint_lines
from cognee.modules.pipelines.tasks.bounded_results import bounded_by
from cognee.modules.pipelines.tasks.task import task_summary
from cognee.shared.logging_utils import get_logger
from cognee.tasks.documents.exceptions import InvalidChunkerError, InvalidChunkSizeError


async def update_document_token_count(document_id: UUID, token_count: int) -> None:
    db_engine = get_relational_engine()
    async with db_engine.get_async_session() as session:
        document_data_point = (
            await session.execute(select(Data).filter(Data.id == document_id))
        ).scalar_one_or_none()

        if document_data_point:
            document_data_point.token_count = token_count
            await session.merge(document_data_point)
            await session.commit()
        else:
            raise ValueError(f"Document with id {document_id} not found.")


@task_summary("Extracted {n} chunk(s)")
@bounded_by(chunk_slots)
async def extract_chunks_from_documents(
    documents: list[Document],
    max_chunk_size: int,
    chunker: type[Chunker] | None = None,
    temporal_hints: bool = True,
) -> AsyncGenerator:
    """
    Extracts chunks of data from a list of documents based on the specified chunking parameters.

    Notes:
        - The `read` method of the `Document` class must be implemented to support the chunking operation.
        - The `chunker` parameter determines the chunking logic and should align with the document type.
        - `temporal_hints` attaches the date hints graph extraction puts in its prompt. The
          indexing pipeline turns it off: its chunks are only stored and embedded, the hints
          are never persisted, and the dateparser pass costs more than cutting the chunks.
        - Run as a pipeline task, each chunk holds one of `chunk_slots()` until the tasks
          after this one have finished with it (MAX_CONCURRENT_CHUNKS).
    """
    chunker = resolve_chunker(chunker)
    if not isinstance(max_chunk_size, int) or max_chunk_size <= 0:
        raise InvalidChunkSizeError(max_chunk_size)
    if not isinstance(chunker, type):
        raise InvalidChunkerError()
    if not hasattr(chunker, "read"):
        raise InvalidChunkerError()

    for document in documents:
        document_token_count = 0
        # This is the one place that sees a document's chunks in order, so the
        # date hints are computed here and travel with each chunk: the rolling
        # base is local to this loop and never crosses into another document
        # (the same pass ``document_temporal_hints`` runs over a text list).
        temporal_base = None

        # A per-type rule may cut this document with another chunker than the run's.
        document_chunker = chunker_for_document(document, chunker)
        async for document_chunk in document.read(
            max_chunk_size=max_chunk_size, chunker_cls=document_chunker
        ):
            stamp_chunk(document_chunker, document_chunk)
            document_token_count += document_chunk.chunk_size
            document_chunk.belongs_to_set = document.belongs_to_set
            if temporal_hints:
                # dateparser's search is CPU-bound and costs more than cutting the chunks
                # did, so like the chunker it runs on the shared CPU worker.
                document_chunk._temporal_hints, temporal_base = await run_cpu_bound(
                    hint_lines, document_chunk.text, temporal_base
                )
            yield document_chunk

        await update_document_token_count(document.id, document_token_count)
