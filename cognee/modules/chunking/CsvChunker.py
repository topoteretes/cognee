from os.path import basename

from cognee.modules.chunking.chunk_id import chunk_content_hash, content_chunk_id
from cognee.modules.chunking.Chunker import Chunker
from cognee.shared.logging_utils import get_logger
from cognee.tasks.chunks import chunk_by_row

from .models.DocumentChunk import DocumentChunk

logger = get_logger()


class CsvChunker(Chunker):
    chunker_id = "csv_chunker_v1"

    async def read(self):
        document_id = str(self.document.id)
        document_name = self.document.name or basename(self.document.raw_data_location)
        # Chunk identity is content-derived and scoped to the document, as in TextChunker:
        # chunk_by_row derives its chunk_id from the row text alone, so two rows with the
        # same text -- in one file, or in two files of one dataset -- carried one id and the
        # graph's node deduplication collapsed them into a single chunk. The occurrence
        # counter keeps repeated rows distinct (see chunk_id module).
        hash_occurrences: dict = {}

        def chunk_identity(text: str):
            content_hash = chunk_content_hash(text)
            occurrence = hash_occurrences.get(content_hash, 0)
            hash_occurrences[content_hash] = occurrence + 1
            return content_chunk_id(document_id, content_hash, occurrence), content_hash

        async for content_text in self.get_text():
            if content_text is None:
                continue

            for chunk_data in chunk_by_row(content_text, self.max_chunk_size):
                if chunk_data["chunk_size"] <= self.max_chunk_size:
                    chunk_id, content_hash = chunk_identity(chunk_data["text"])
                    yield DocumentChunk(
                        chunker_id=self.chunker_id,
                        id=chunk_id,
                        text=chunk_data["text"],
                        content_hash=content_hash,
                        chunk_size=chunk_data["chunk_size"],
                        is_part_of=self.document,
                        chunk_index=self.chunk_index,
                        cut_type=chunk_data["cut_type"],
                        contains=[],
                        document_id=document_id,
                        document_name=document_name,
                        importance_weight=self.document.importance_weight,
                        metadata={
                            "index_fields": ["text"],
                        },
                    )
                    self.chunk_index += 1
                else:
                    raise ValueError(
                        f"Chunk size is larger than the maximum chunk size {self.max_chunk_size}"
                    )
