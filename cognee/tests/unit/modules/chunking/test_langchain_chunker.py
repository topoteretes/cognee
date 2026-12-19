"""Regression tests for LangchainChunker.

LangchainChunker was left targeting the pre-unification chunker API
(``max_chunk_tokens``, a 4-arg base ``Chunker.__init__``, and
``word_count``/``token_count`` fields ``DocumentChunk`` does not define), so
it could not be instantiated at all — neither positionally nor through the
standard ``Document.read`` call path
(``chunker_cls(self, max_chunk_size=..., get_text=...)``). These tests pin
the class to the current API.

The langchain import is guarded so test collection stays safe in
environments without the ``langchain`` extra installed (the previous fix,
#2966, was reverted in #3167; its regression test imported langchain
unconditionally).
"""

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip("langchain_text_splitters")

from cognee.modules.chunking.LangchainChunker import LangchainChunker
from cognee.modules.chunking.models.DocumentChunk import DocumentChunk
from cognee.modules.data.processing.document_types import Document


class _WordCountTokenizer:
    def count_tokens(self, text: str) -> int:
        return len(text.split())


def _make_document() -> Document:
    return Document(
        id=uuid.uuid4(),
        name="test-document",
        raw_data_location="/tmp/test-document.txt",
        external_metadata=None,
        mime_type="text/plain",
    )


def _mock_vector_engine():
    engine = MagicMock()
    engine.embedding_engine.tokenizer = _WordCountTokenizer()
    return engine


def test_constructs_positionally_like_base_chunker():
    document = _make_document()

    async def get_text():
        yield "hello world"

    chunker = LangchainChunker(document, get_text, 512)

    assert chunker.max_chunk_size == 512
    assert chunker.document is document


def test_constructs_via_document_read_call_shape():
    """Every Document.read() builds its chunker with
    chunker_cls(self, max_chunk_size=..., get_text=...)."""
    document = _make_document()

    async def get_text():
        yield "hello world"

    chunker = LangchainChunker(document, max_chunk_size=512, get_text=get_text)

    assert chunker.max_chunk_size == 512


@pytest.mark.asyncio
async def test_read_yields_valid_document_chunks():
    document = _make_document()
    text = "one two three four five. " * 40

    async def get_text():
        yield text

    chunker = LangchainChunker(document, max_chunk_size=512, get_text=get_text)

    with patch(
        "cognee.modules.chunking.LangchainChunker.get_vector_engine_async",
        new=AsyncMock(return_value=_mock_vector_engine()),
    ):
        chunks = [chunk async for chunk in chunker.read()]

    assert len(chunks) > 0
    for index, chunk in enumerate(chunks):
        assert isinstance(chunk, DocumentChunk)
        assert chunk.text
        assert chunk.chunk_size > 0
        assert chunk.chunk_index == index
        assert chunk.is_part_of == document
        assert chunk.document_id == str(document.id)


@pytest.mark.asyncio
async def test_read_raises_for_chunks_over_max_chunk_size():
    document = _make_document()

    async def get_text():
        yield "word " * 50

    # splitter chunk_size is large enough that the split chunk exceeds
    # max_chunk_size, which must raise instead of yielding oversized chunks
    chunker = LangchainChunker(document, max_chunk_size=3, get_text=get_text, chunk_size=1000)

    with (
        patch(
            "cognee.modules.chunking.LangchainChunker.get_vector_engine_async",
            new=AsyncMock(return_value=_mock_vector_engine()),
        ),
        pytest.raises(ValueError, match="larger than the maximum"),
    ):
        [chunk async for chunk in chunker.read()]


async def _read_chunks(document, text, **kwargs):
    async def get_text():
        yield text

    chunker = LangchainChunker(document, max_chunk_size=512, get_text=get_text, **kwargs)
    with patch(
        "cognee.modules.chunking.LangchainChunker.get_vector_engine_async",
        new=AsyncMock(return_value=_mock_vector_engine()),
    ):
        return [chunk async for chunk in chunker.read()]


@pytest.mark.asyncio
async def test_repeated_chunk_text_keeps_its_own_id():
    """Two equal chunks in one document stay two nodes, as with TextChunker."""
    chunks = await _read_chunks(
        _make_document(),
        "alpha beta gamma\n\nalpha beta gamma",
        chunk_size=3,
        chunk_overlap=0,
    )

    assert [chunk.text for chunk in chunks] == ["alpha beta gamma", "alpha beta gamma"]
    assert chunks[0].id != chunks[1].id


@pytest.mark.asyncio
async def test_chunk_ids_are_scoped_to_their_document():
    """The same passage in two documents must not share one chunk node."""
    text = "shared legal footer"
    first = await _read_chunks(_make_document(), text)
    second = await _read_chunks(_make_document(), text)

    assert first[0].text == second[0].text == text
    assert first[0].id != second[0].id
    assert first[0].content_hash == second[0].content_hash
