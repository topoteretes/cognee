import json
from os.path import basename
from uuid import NAMESPACE_OID, uuid5

from cognee.modules.chunking.Chunker import Chunker
from cognee.modules.chunking.models.DocumentChunk import DocumentChunk
from cognee.shared.logging_utils import get_logger

logger = get_logger()


def _is_record_list(value) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(x, dict) for x in value)


def _iter_records(node, path="", context=None):
    """Yield (json_path, record, parent_scalars) for every leaf object in nested lists of objects.

    Scalar fields of each enclosing object are passed down as context; child values
    override parent values with the same key. Lists that are not lists of objects
    are ignored.
    """
    context = context or {}
    if isinstance(node, dict):
        scalars = {k: v for k, v in node.items() if not isinstance(v, (dict, list))}
        context = {**context, **scalars}
        for key, value in node.items():
            if isinstance(value, (dict, list)):
                yield from _iter_records(value, f"{path}.{key}" if path else key, context)
    elif _is_record_list(node):
        for i, record in enumerate(node):
            record_path = f"{path}[{i}]"
            if any(_is_record_list(v) for v in record.values()):
                yield from _iter_records(record, record_path, context)
            else:
                yield record_path, record, context


class JsonListChunker(Chunker):
    """Chunk a JSON document into one item per chunk.

    A JSON list yields one stringified item per chunk. A JSON object yields one
    chunk per leaf object found in its nested lists of objects; each chunk holds the
    record plus the scalar fields of its enclosing objects, and its metadata carries
    ``json_path`` (for example ``records[0].items[1]``). An object with no list of
    objects raises ``ValueError``.
    """

    chunker_id = "json_list_chunker_v1"

    async def read(self):
        document_id = str(self.document.id)
        document_name = self.document.name or basename(self.document.raw_data_location)
        content = ""

        async for content_text in self.get_text():
            if content_text is not None:
                content += content_text

        root = json.loads(content)
        if isinstance(root, list):
            entries = [(str(item), {"json_list_index": i}) for i, item in enumerate(root)]
        elif isinstance(root, dict):
            entries = [
                (
                    json.dumps({"context": context, "record": record}, ensure_ascii=False),
                    {"json_path": json_path},
                )
                for json_path, record, context in _iter_records(root)
            ]
            if not entries:
                raise ValueError("JsonListChunker found no list of JSON objects in the document.")
        else:
            raise ValueError(
                "JsonListChunker expects the document content to be a JSON list or object."
            )

        max_observed_chunk_size = 0
        for index, (text, extra_metadata) in enumerate(entries):
            chunk_size = len(text.split())
            max_observed_chunk_size = max(max_observed_chunk_size, chunk_size)

            if chunk_size > self.max_chunk_size:
                logger.warning(
                    "JsonListChunker item exceeds max_chunk_size",
                    chunk_index=index,
                    chunk_size=chunk_size,
                    max_chunk_size=self.max_chunk_size,
                    document_name=document_name,
                )

            yield DocumentChunk(
                chunker_id=self.chunker_id,
                id=uuid5(NAMESPACE_OID, f"{document_id}-{index}"),
                text=text,
                chunk_size=chunk_size,
                is_part_of=self.document,
                chunk_index=index,
                cut_type="json_list_item",
                contains=[],
                importance_weight=self.document.importance_weight,
                document_id=document_id,
                document_name=document_name,
                metadata={"index_fields": ["text"], **extra_metadata},
            )

        if max_observed_chunk_size > self.max_chunk_size:
            logger.warning(
                "JsonListChunker max item size exceeds max_chunk_size",
                max_observed_chunk_size=max_observed_chunk_size,
                max_chunk_size=self.max_chunk_size,
                document_name=document_name,
            )
