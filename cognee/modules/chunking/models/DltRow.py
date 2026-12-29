from cognee.modules.chunking.models.DocumentChunk import DocumentChunk


class DltRow(DocumentChunk):
    """One row of a DLT source manifest — its own graph type AND its own
    vector collection (``DltRow.vector_collection()``).

    Chunk search (DocumentChunk_text) is for document ingestion only, so rows
    deliberately do NOT appear there. Row text is searchable through the
    collections that opt in — graph completion includes that collection,
    and the row-aware search type reads it directly. Rows carry
    ``cut_type="dlt_row"`` and structural edges (is_row_of → SchemaTable, FK
    edges, column-value edges). Subclassing DocumentChunk reuses the chunk
    field shape; filter by type NAME, not isinstance. ``name`` is the row's
    table and primary key, ``table:pk``, which labels the row in the graph.
    """

    name: str
    # Hash of what cognee emits for the row (``dlt_utils.manifest_row_revision``): its
    # text, its value and time cells, its table's foreign keys and the source's node sets.
    # The row's id follows its content only, so this is what tells that a row already in
    # the graph was built from other settings (``purge_stale_dlt_source_artifacts``). None
    # on a row written before rows were kept across runs.
    row_revision: str | None = None
