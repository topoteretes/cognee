import builtins
from collections.abc import AsyncGenerator
from io import StringIO
from typing import Any

from cognee.infrastructure.files.utils.open_data_file import open_data_file
from cognee.infrastructure.loaders.external.docling_loader import docling_text
from cognee.modules.chunking.Chunker import Chunker

from .Document import Document


class UnstructuredDocument(Document):
    """An Office or similar file stored as it was added, read with docling.

    The class and its ``type`` keep the names they have in existing graphs.
    """

    type: str = "unstructured"

    async def read(
        self, chunker_cls: builtins.type[Chunker], max_chunk_size: int
    ) -> AsyncGenerator[Any, Any]:
        async def get_text():
            async with open_data_file(self.raw_data_location, mode="rb") as f:
                content = f.read()

            in_memory_file = StringIO(docling_text(self.raw_data_location, content))

            while True:
                text = in_memory_file.read(1024)
                if not text:
                    # The end of the text only. docling pads table cells to the column
                    # width, so a block of nothing but spaces can sit in the middle.
                    break
                yield text

        chunker = chunker_cls(self, get_text=get_text, max_chunk_size=max_chunk_size)

        async for chunk in chunker.read():
            yield chunk
