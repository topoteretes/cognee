import builtins
from os.path import basename
from uuid import UUID

from cognee.modules.chunking.Chunker import Chunker

from .Document import Document


class DltSourceDocument(Document):
    """Document type for a whole DLT-ingested source (one Data item per source).

    The raw data is a JSON manifest describing every unique row of the source
    (see resolve_dlt_sources._build_source_manifest_item). Skips text chunking
    entirely — yields one DltRow per manifest row so each row remains an
    individual node in the graph/vector stores. A row the manifest records no text
    for (its table selects no column for it, ``dlt_row_text_columns``) is a node
    named by its table and key that is not embedded. Chunk ids are the stable row
    node ids from the manifest, which FK edges reference. The graph structure
    is built deterministically by extract_dlt_source_edges, so no LLM
    extraction is needed.
    """

    type: str = "dlt_source"
    mime_type: str = "application/x-dlt-source"

    async def read(self, chunker_cls: builtins.type[Chunker], max_chunk_size: int):
        from cognee.modules.chunking.models.DltRow import DltRow
        from cognee.tasks.ingestion.dlt_utils import load_dlt_manifest

        manifest = await load_dlt_manifest(self.raw_data_location)

        for chunk_index, row in enumerate(manifest.get("rows", [])):
            name = f"{row['table_name']}:{row['primary_key_value']}"
            text = (row.get("text") or "").strip()
            # No text: the node carries its name and nothing is embedded for it. Its
            # foreign-key and value edges still need the node to point at.
            not_embedded = {} if text else {"metadata": {"index_fields": []}}

            yield DltRow(
                id=UUID(row["node_id"]),
                name=name,
                text=text or name,
                **not_embedded,
                chunk_size=len(text.split()),
                chunk_index=chunk_index,
                cut_type="dlt_row",
                is_part_of=self,
                contains=[],
                document_id=str(self.id),
                document_name=self.name or basename(self.raw_data_location),
            )
