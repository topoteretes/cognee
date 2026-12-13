import os
import pathlib
import sys
import uuid
from unittest.mock import patch

import pytest

from cognee.modules.chunking.TextChunker import TextChunker
from cognee.modules.data.processing.document_types.UnstructuredDocument import UnstructuredDocument
from cognee.tests.integration.documents.AudioDocument_test import mock_get_embedding_engine

chunk_by_sentence_module = sys.modules.get("cognee.tasks.chunks.chunk_by_sentence")


@patch.object(
    chunk_by_sentence_module, "get_embedding_engine", side_effect=mock_get_embedding_engine
)
@pytest.mark.asyncio
async def test_UnstructuredDocument(mock_engine):
    # Define file paths of test data
    pptx_file_path = os.path.join(
        pathlib.Path(__file__).parent.parent.parent,
        "test_data",
        "example.pptx",
    )

    docx_file_path = os.path.join(
        pathlib.Path(__file__).parent.parent.parent,
        "test_data",
        "example.docx",
    )

    csv_file_path = os.path.join(
        pathlib.Path(__file__).parent.parent.parent,
        "test_data",
        "example.csv",
    )

    xlsx_file_path = os.path.join(
        pathlib.Path(__file__).parent.parent.parent,
        "test_data",
        "example.xlsx",
    )

    # Define test documents
    pptx_document = UnstructuredDocument(
        id=uuid.uuid4(),
        name="example.pptx",
        raw_data_location=pptx_file_path,
        external_metadata="",
        mime_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
    )

    docx_document = UnstructuredDocument(
        id=uuid.uuid4(),
        name="example.docx",
        raw_data_location=docx_file_path,
        external_metadata="",
        mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    csv_document = UnstructuredDocument(
        id=uuid.uuid4(),
        name="example.csv",
        raw_data_location=csv_file_path,
        external_metadata="",
        mime_type="text/csv",
    )

    xlsx_document = UnstructuredDocument(
        id=uuid.uuid4(),
        name="example.xlsx",
        raw_data_location=xlsx_file_path,
        external_metadata="",
        mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    async def read_single_chunk(document):
        chunks = [
            chunk async for chunk in document.read(chunker_cls=TextChunker, max_chunk_size=1024)
        ]
        assert len(chunks) == 1, f"expected one chunk, got {len(chunks)}"
        return chunks[0]

    # docling keeps a table as a table, so the checks are on rows, not on the text length.

    # Test PPTX
    paragraph_data = await read_single_chunk(pptx_document)
    assert paragraph_data.text.startswith("A Slide with a Table"), paragraph_data.text
    assert "| Red " in paragraph_data.text, paragraph_data.text
    assert "sentence_cut" == paragraph_data.cut_type, (
        f" sentence_cut != {paragraph_data.cut_type = }"
    )

    # Test DOCX
    paragraph_data = await read_single_chunk(docx_document)
    assert paragraph_data.text.endswith("Paragraph with floating shape attached."), (
        paragraph_data.text
    )
    assert "sentence_end" == paragraph_data.cut_type, (
        f" sentence_end != {paragraph_data.cut_type = }"
    )

    # TEST CSV
    paragraph_data = await read_single_chunk(csv_document)
    assert paragraph_data.text.startswith("| A "), paragraph_data.text
    assert "sentence_cut" == paragraph_data.cut_type, (
        f" sentence_cut != {paragraph_data.cut_type = }"
    )

    # Test XLSX
    paragraph_data = await read_single_chunk(xlsx_document)
    assert paragraph_data.text.startswith("| a "), paragraph_data.text
    assert "| c " in paragraph_data.text, paragraph_data.text
    assert "sentence_cut" == paragraph_data.cut_type, (
        f" sentence_cut != {paragraph_data.cut_type = }"
    )
