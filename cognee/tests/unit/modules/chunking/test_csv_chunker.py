"""Regression tests: CsvChunker chunk ids must not collide for identical rows.

chunk_by_row derives its chunk_id from the row text alone, so two identical
rows in one CSV — or the same row in two documents — used to share one chunk
node id, and graph storage merging overwrote the earlier chunk. CsvChunker
now derives identity the way TextChunker does: document id + content hash +
occurrence (see chunk_id module).
"""

from uuid import uuid4

import pytest

from cognee.modules.chunking.chunk_id import chunk_content_hash
from cognee.modules.chunking.CsvChunker import CsvChunker
from cognee.modules.data.processing.document_types import Document

ROW = "name: John, age: 30"
OTHER_ROW = "name: Jane, age: 25"


def _make_text_generator(*texts):
    async def gen():
        for text in texts:
            yield text

    return gen


def _document():
    return Document(
        id=uuid4(),
        name="data.csv",
        raw_data_location="/test/path.csv",
        external_metadata=None,
        mime_type="text/plain",
    )


async def _collect(document, text):
    chunker = CsvChunker(document, _make_text_generator(text), max_chunk_size=4096)
    return [chunk async for chunk in chunker.read()]


@pytest.mark.asyncio
async def test_identical_rows_in_one_document_get_distinct_ids():
    chunks = await _collect(_document(), f"{ROW}\n\n{ROW}\n\n{OTHER_ROW}")

    assert [chunk.text for chunk in chunks] == [ROW, ROW, OTHER_ROW]
    assert chunks[0].id != chunks[1].id
    assert len({chunk.id for chunk in chunks}) == 3
    # Same text, same content hash; identity differs by occurrence only.
    assert chunks[0].content_hash == chunk_content_hash(ROW)
    assert chunks[0].content_hash == chunks[1].content_hash
    assert chunks[2].content_hash == chunk_content_hash(OTHER_ROW)


@pytest.mark.asyncio
async def test_same_row_in_two_documents_gets_distinct_ids():
    first = await _collect(_document(), ROW)
    second = await _collect(_document(), ROW)

    assert len(first) == len(second) == 1
    assert first[0].id != second[0].id


@pytest.mark.asyncio
async def test_rechunking_same_document_keeps_ids():
    document = _document()
    text = f"{ROW}\n\n{ROW}\n\n{OTHER_ROW}"

    first = await _collect(document, text)
    second = await _collect(document, text)

    assert [chunk.id for chunk in first] == [chunk.id for chunk in second]
