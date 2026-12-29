import builtins
from os.path import basename
from uuid import UUID

from pydantic import PrivateAttr

from cognee.modules.chunking.Chunker import Chunker

from .Document import Document


class DltSourceDocument(Document):
    """Document type for a whole DLT-ingested source (one Data item per source).

    The raw data is a JSON manifest describing every unique row of the source
    (see resolve_dlt_sources._build_source_manifest_item). Skips text chunking
    entirely — yields one DltRow per manifest row so each row remains an
    individual node in the graph/vector stores, except the rows the graph already
    holds as the manifest has them (``_applied_row_ids``). Chunk ids are the stable row
    node ids from the manifest, which FK edges reference. The graph structure
    is built deterministically by extract_dlt_source_edges, so no LLM
    extraction is needed.
    """

    type: str = "dlt_source"
    mime_type: str = "application/x-dlt-source"

    # The rows the graph already holds as this manifest has them, by node id: ``read``
    # yields none of them, so a run writes and embeds only the rows that are new or
    # changed. Set by ``purge_stale_dlt_source_artifacts``; empty when the source is built
    # whole. Private: a fact about one run, never a node property.
    _applied_row_ids: set = PrivateAttr(default_factory=set)

    def node_set_names(self) -> list[str]:
        """The node sets the source was added under; each of its rows belongs to them."""
        return [getattr(node_set, "name", node_set) for node_set in self.belongs_to_set or []]

    async def read(self, chunker_cls: builtins.type[Chunker], max_chunk_size: int):
        from cognee.modules.chunking.models.DltRow import DltRow
        from cognee.tasks.ingestion.dlt_utils import load_dlt_manifest, manifest_row_revision

        manifest = await load_dlt_manifest(self.raw_data_location)
        tables = manifest.get("tables", {})
        node_set = self.node_set_names()

        for chunk_index, row in enumerate(manifest.get("rows", [])):
            if row["node_id"] in self._applied_row_ids:
                continue
            text = (row.get("text") or "").strip()
            if not text:
                continue

            yield DltRow(
                id=UUID(row["node_id"]),
                name=f"{row['table_name']}:{row['primary_key_value']}",
                text=text,
                row_revision=manifest_row_revision(
                    row, tables.get(row["table_name"], {}).get("foreign_keys", []), node_set
                ),
                chunk_size=len(text.split()),
                chunk_index=chunk_index,
                cut_type="dlt_row",
                is_part_of=self,
                contains=[],
                document_id=str(self.id),
                document_name=self.name or basename(self.raw_data_location),
            )
