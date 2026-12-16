"""Unit tests for CsvChunker chunk identity.

``chunk_by_row`` derives its ``chunk_id`` from the row text alone, so two rows with the
same text — in one file, or in two files of the same dataset — produced one id, and the
graph's node deduplication collapsed them into a single chunk. CsvChunker has to scope
identity to the document and disambiguate repeats, as TextChunker does (see
``cognee/modules/chunking/chunk_id.py``).
"""

import importlib
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest

from cognee.infrastructure.llm.tokenizer.TikToken.adapter import TikTokenTokenizer
from cognee.modules.chunking.chunk_id import chunk_content_hash
from cognee.modules.chunking.CsvChunker import CsvChunker
from cognee.modules.data.processing.document_types import Document
from cognee.modules.graph.utils.deduplicate_nodes_and_edges import deduplicate_nodes_and_edges

# importlib rather than `import ... as`: tasks/chunks/__init__.py re-exports the
# function under the module's own name, so the dotted import resolves to the
# function and patch.object has nothing to patch.
_chunk_by_row = importlib.import_module("cognee.tasks.chunks.chunk_by_row")


@pytest.fixture(autouse=True)
def _pinned_tokenizer():
    """Count tokens with tiktoken, whatever engine an earlier test left behind."""
    engine = SimpleNamespace(
        tokenizer=TikTokenTokenizer(model="text-embedding-3-large", max_completion_tokens=8191)
    )
    with patch.object(_chunk_by_row, "get_embedding_engine", return_value=engine):
        yield


def _document(name="rows.csv"):
    return Document(
        id=uuid4(),
        name=name,
        raw_data_location=f"/test/{name}",
        external_metadata=None,
        mime_type="text/csv",
    )


def _text_source(*texts):
    async def gen():
        for text in texts:
            yield text

    return gen


async def _collect(document, *texts, max_chunk_size=512):
    chunker = CsvChunker(document, _text_source(*texts), max_chunk_size=max_chunk_size)
    return [chunk async for chunk in chunker.read()]


@pytest.mark.asyncio
async def test_repeated_rows_in_one_file_keep_distinct_ids():
    """Three identical rows are three chunks, not one node written three times."""
    chunks = await _collect(_document(), "x, y\n\nx, y\n\nx, y")

    assert [chunk.text for chunk in chunks] == ["x, y", "x, y", "x, y"]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2]
    assert len({str(chunk.id) for chunk in chunks}) == 3
    assert [chunk.content_hash for chunk in chunks] == [
        chunk_content_hash("x, y") for _ in range(3)
    ]


@pytest.mark.asyncio
async def test_chunk_ids_are_scoped_to_the_document():
    """The same row in two documents is two nodes, one per document."""
    first = await _collect(_document("first.csv"), "x, y\n\nx, y")
    second = await _collect(_document("second.csv"), "x, y\n\nx, y")

    assert not {str(chunk.id) for chunk in first} & {str(chunk.id) for chunk in second}


@pytest.mark.asyncio
async def test_same_rows_in_two_documents_survive_node_deduplication():
    """A dataset holding two such files must keep every chunk through deduplication."""
    first = await _collect(_document("first.csv"), "x, y\n\nx, y")
    second = await _collect(_document("second.csv"), "x, y\n\nx, y")

    nodes, _ = deduplicate_nodes_and_edges(first + second, [])

    assert len(nodes) == len(first) + len(second)
