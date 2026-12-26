import builtins
from typing import Any

from pydantic import PrivateAttr

from cognee.infrastructure.engine import DataPoint
from cognee.modules.chunking.Chunker import Chunker


class Document(DataPoint):
    name: str
    raw_data_location: str
    external_metadata: str | None
    mime_type: str
    # The uploaded file's mime type (Data.original_mime_type). ``mime_type`` is the
    # stored text's, which is text/plain for every text upload; the per-type chunker
    # rules (chunker_registry.chunker_for_document) match on this one.
    source_mime_type: str | None = None
    metadata: dict = {"index_fields": ["name"]}
    importance_weight: float | None = 0.5
    _gliner_schema: Any = PrivateAttr(default=None)

    async def read(self, chunker_cls: builtins.type[Chunker], max_chunk_size: int) -> str:
        pass
