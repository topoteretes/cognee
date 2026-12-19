"""cognify's chunk task cuts each document with the chunker its source type names."""

import importlib
import uuid
from unittest.mock import AsyncMock

import pytest

from cognee.exceptions import CogneeConfigurationError
from cognee.modules.chunking import chunker_registry
from cognee.modules.chunking.chunker_registry import register_chunker
from cognee.modules.chunking.TextChunker import TextChunker
from cognee.modules.cognify.config import get_cognify_config
from cognee.modules.data.processing.document_types import TextDocument

task_module = importlib.import_module("cognee.tasks.documents.extract_chunks_from_documents")

TEXT = "# Ropewalk\n\nRun by Adaeze Wren.\n\n# Smithy\n\nRun by Tomas Ferreira.\n"


class HeadingChunker(TextChunker):
    """TextChunker under its own id, so the test sees which chunker cut a document."""

    chunker_id = "heading_chunker_test"


class UnregisteredChunker(TextChunker):
    chunker_id = "unregistered_chunker_test"


@pytest.fixture(autouse=True)
def clean_registry(monkeypatch):
    monkeypatch.setattr(chunker_registry, "registered_chunkers", {"TextChunker": TextChunker})
    monkeypatch.setattr(chunker_registry, "chunkers_by_type", {})
    monkeypatch.delenv("DEFAULT_CHUNKER", raising=False)
    monkeypatch.delenv("CHUNKER_BY_TYPE", raising=False)
    monkeypatch.setattr(task_module, "update_document_token_count", AsyncMock())
    get_cognify_config.cache_clear()
    yield
    get_cognify_config.cache_clear()


class InMemoryTextDocument(TextDocument):
    """TextDocument.read with the stored text in memory instead of on disk."""

    async def read(self, chunker_cls, max_chunk_size: int):
        async def get_text():
            yield TEXT

        async for chunk in chunker_cls(self, get_text, max_chunk_size).read():
            yield chunk


def _document(tmp_path, name: str, source_mime_type: str) -> TextDocument:
    return InMemoryTextDocument(
        id=uuid.uuid4(),
        name=name,
        raw_data_location=str(tmp_path / f"{name}.txt"),
        external_metadata=None,
        mime_type="text/plain",
        source_mime_type=source_mime_type,
    )


async def _chunker_ids(documents, chunker=None) -> dict[str, set[str]]:
    ids: dict[str, set[str]] = {}
    async for chunk in task_module.extract_chunks_from_documents(
        documents, max_chunk_size=512, chunker=chunker, temporal_hints=False
    ):
        ids.setdefault(chunk.document_name, set()).add(chunk.chunker_id)
    return ids


@pytest.mark.asyncio
async def test_a_dataset_of_mixed_types_is_cut_per_document(tmp_path):
    register_chunker("HeadingChunker", HeadingChunker, for_types=["text/markdown"])
    documents = [
        _document(tmp_path, "handbook", "text/markdown"),
        _document(tmp_path, "notes", "text/plain"),
    ]

    assert await _chunker_ids(documents) == {
        "handbook": {HeadingChunker.chunker_id},
        "notes": {TextChunker.chunker_id},
    }


@pytest.mark.asyncio
async def test_the_setting_picks_a_documents_chunker(tmp_path, monkeypatch):
    register_chunker("HeadingChunker", HeadingChunker)
    monkeypatch.setenv("CHUNKER_BY_TYPE", '{"text/markdown": "HeadingChunker"}')
    get_cognify_config.cache_clear()

    ids = await _chunker_ids([_document(tmp_path, "handbook", "text/markdown")])

    assert ids == {"handbook": {HeadingChunker.chunker_id}}


@pytest.mark.asyncio
async def test_a_chunker_the_caller_named_cuts_every_document(tmp_path):
    register_chunker("HeadingChunker", HeadingChunker, for_types=["text/markdown"])

    ids = await _chunker_ids(
        [_document(tmp_path, "handbook", "text/markdown")], chunker=UnregisteredChunker
    )

    assert ids == {"handbook": {UnregisteredChunker.chunker_id}}


@pytest.mark.asyncio
async def test_a_rule_for_an_unregistered_chunker_fails_before_any_document(tmp_path, monkeypatch):
    monkeypatch.setenv("CHUNKER_BY_TYPE", '{"text/markdown": "UnregisteredChunker"}')
    get_cognify_config.cache_clear()

    with pytest.raises(CogneeConfigurationError, match="unknown chunkers: UnregisteredChunker"):
        await _chunker_ids([_document(tmp_path, "notes", "text/plain")])
