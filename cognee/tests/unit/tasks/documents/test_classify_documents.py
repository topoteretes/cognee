import uuid
from types import SimpleNamespace

import pytest

from cognee.modules.data.processing.document_types import (
    CsvDocument,
    PdfDocument,
    TextDocument,
)
from cognee.tasks.documents.classify_documents import classify_documents


def _make_data_item(extension):
    return SimpleNamespace(
        id=uuid.uuid4(),
        name="sample",
        extension=extension,
        mime_type="text/plain",
        original_mime_type="text/markdown",
        raw_data_location="/tmp/sample",
        external_metadata={},
        importance_weight=0.5,
    )


@pytest.mark.parametrize(
    "extension,expected_class",
    [
        ("md", TextDocument),
        ("json", TextDocument),
        ("yaml", TextDocument),
        ("xml", TextDocument),
        ("csv", CsvDocument),
        ("pdf", PdfDocument),
        ("PDF", PdfDocument),  # case-insensitive lookup
        ("unknown_ext", TextDocument),  # falls back instead of raising KeyError
    ],
)
@pytest.mark.asyncio
async def test_classify_documents_resolves_extensions(extension, expected_class):
    documents = await classify_documents([_make_data_item(extension)])

    assert len(documents) == 1
    assert isinstance(documents[0], expected_class)


@pytest.mark.asyncio
async def test_a_document_keeps_its_uploaded_files_mime_type():
    """A .md upload is stored as text/plain text; the chunker rules need the source type."""
    (document,) = await classify_documents([_make_data_item("txt")])

    assert document.mime_type == "text/plain"
    assert document.source_mime_type == "text/markdown"
