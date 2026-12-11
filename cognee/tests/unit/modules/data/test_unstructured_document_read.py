"""UnstructuredDocument.read delivers the whole text of a stored document.

docling pads table cells to the column width, so the text of a spreadsheet with one wide
cell holds long runs of spaces. The reader takes 1,024 characters at a time and used to stop
at the first block of nothing but spaces, which dropped every row after it.
"""

import io
import sys
import uuid
from types import SimpleNamespace

import pytest

from cognee.modules.data.processing.document_types.UnstructuredDocument import UnstructuredDocument

# The package exports the class under the module's name, so the module is taken from here.
module = sys.modules[UnstructuredDocument.__module__]
BLOCK = 1024


class _StoredFile:
    async def __aenter__(self):
        return io.BytesIO(b"never parsed: docling_text is a stand-in")

    async def __aexit__(self, *_exc_info):
        return False


class _CaptureChunker:
    """Passes the reader's blocks through untouched."""

    def __init__(self, document, get_text, max_chunk_size):
        self.get_text = get_text

    async def read(self):
        async for block in self.get_text():
            yield SimpleNamespace(text=block)


@pytest.mark.asyncio
async def test_a_block_of_spaces_does_not_end_the_text(monkeypatch):
    # Exactly one block of text, one block of spaces, then the rows the old reader dropped.
    head = "| 1 | first row |".ljust(BLOCK, "-")
    full_text = head + " " * BLOCK + "| 2 | LAST_ROW |"
    monkeypatch.setattr(module, "open_data_file", lambda *_args, **_kwargs: _StoredFile())
    monkeypatch.setattr(module, "docling_text", lambda _path, _content: full_text)
    document = UnstructuredDocument(
        id=uuid.uuid4(),
        name="sheet",
        raw_data_location="sheet.xlsx",
        external_metadata="{}",
        mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    blocks = [chunk.text async for chunk in document.read(_CaptureChunker, max_chunk_size=512)]

    assert "".join(blocks) == full_text
    assert len(blocks) == 3
