"""Journey: a chunker per document, picked by the uploaded file's type (SDK-2015).

A deployment keeps TextChunker as its default and adds a rule: markdown uploads are
cut by a heading-aware chunker. One dataset holds a markdown file and a plain-text
file. Each must be cut by its own chunker, and an edit to either must take the
chunk-level path: the rule must not make update() rebuild the markdown file, and it
must not touch the plain-text file that TextChunker cut. The rule can come from
``register_chunker(for_types=...)`` or from ``CHUNKER_BY_TYPE``, and ``.mdx`` counts
as markdown.
"""

from __future__ import annotations

import io

import pytest
from starlette.datastructures import UploadFile

import cognee
from cognee.modules.chunking import chunker_registry
from cognee.modules.chunking.chunker_registry import register_chunker
from cognee.modules.chunking.TextChunker import TextChunker
from cognee.modules.cognify.config import get_cognify_config
from cognee.modules.data.methods import get_dataset_data
from cognee.tests.journeys import _support
from cognee.tests.journeys.test_default_chunker_update import (
    DOC_V1,
    DOC_V2,
    WORKSHOPS,
    SectionChunker,
    _graph_extractions,
    _stored_chunks,
)

DATASET = "journey_chunker_by_type"


@pytest.fixture
def rules(monkeypatch):
    """A registry with TextChunker as the default and no per-type rules."""
    monkeypatch.setattr(chunker_registry, "registered_chunkers", {"TextChunker": TextChunker})
    monkeypatch.setattr(chunker_registry, "chunkers_by_type", {})
    monkeypatch.delenv("DEFAULT_CHUNKER", raising=False)
    monkeypatch.delenv("CHUNKER_BY_TYPE", raising=False)
    get_cognify_config.cache_clear()
    yield monkeypatch
    get_cognify_config.cache_clear()


def _upload(text: str, filename: str) -> UploadFile:
    return UploadFile(file=io.BytesIO(text.encode()), filename=filename)


async def _rows_by_name(dataset_id) -> dict:
    return {row.name: row for row in await get_dataset_data(dataset_id)}


async def _chunks_of(row, dataset_id, user) -> list[dict]:
    chunks = await _stored_chunks(dataset_id, user)
    return [chunk for chunk in chunks if chunk["document_id"] == str(row.id)]


@pytest.mark.journey
@pytest.mark.asyncio
async def test_each_file_is_cut_and_updated_by_its_own_chunker(
    clean_env, default_user, mock_llm, rules
):
    register_chunker("SectionChunker", SectionChunker, for_types=["text/markdown"])
    await cognee.add(
        [_upload(DOC_V1, "handbook.md"), _upload(DOC_V1, "notes.txt")], dataset_name=DATASET
    )
    await cognee.cognify(datasets=[DATASET])
    dataset_id = await _support.dataset_id_by_name(DATASET, default_user)
    rows = await _rows_by_name(dataset_id)

    markdown = await _chunks_of(rows["handbook"], dataset_id, default_user)
    assert {chunk["chunker_id"] for chunk in markdown} == {SectionChunker.chunker_id}
    assert [chunk["text"].splitlines()[0] for chunk in markdown] == [
        f"# {name}" for name, _ in WORKSHOPS
    ], "the markdown file was not cut at its headings"
    plain = await _chunks_of(rows["notes"], dataset_id, default_user)
    assert {chunk["chunker_id"] for chunk in plain} == {TextChunker.chunker_id}

    for name, filename in (("handbook", "handbook.md"), ("notes", "notes.txt")):
        if mock_llm is not None:
            mock_llm.calls.clear()
        result = await cognee.update(
            data_id=rows[name].id,
            data=_upload(DOC_V2, filename),
            dataset_id=dataset_id,
            user=default_user,
        )
        assert result["status"] == "incremental", f"{filename} was rebuilt: {result}"
        if mock_llm is not None:
            assert _graph_extractions(mock_llm) == 1, f"{filename}: more than the edit extracted"

    markdown = await _chunks_of(rows["handbook"], dataset_id, default_user)
    assert "".join(chunk["text"] for chunk in markdown) == DOC_V2
    assert {chunk["chunker_id"] for chunk in markdown} == {SectionChunker.chunker_id}
    plain = await _chunks_of(rows["notes"], dataset_id, default_user)
    assert "".join(chunk["text"] for chunk in plain) == DOC_V2
    assert {chunk["chunker_id"] for chunk in plain} == {TextChunker.chunker_id}


@pytest.mark.journey
@pytest.mark.asyncio
async def test_the_setting_routes_mdx_uploads_to_the_markdown_chunker(
    clean_env, default_user, mock_llm, rules
):
    register_chunker("SectionChunker", SectionChunker)
    rules.setenv("CHUNKER_BY_TYPE", '{"text/markdown": "SectionChunker"}')
    get_cognify_config.cache_clear()

    await cognee.add(_upload(DOC_V1, "guide.mdx"), dataset_name=DATASET)
    await cognee.cognify(datasets=[DATASET])
    dataset_id = await _support.dataset_id_by_name(DATASET, default_user)
    row = (await _rows_by_name(dataset_id))["guide"]

    assert row.original_mime_type == "text/markdown"
    chunks = await _chunks_of(row, dataset_id, default_user)
    assert {chunk["chunker_id"] for chunk in chunks} == {SectionChunker.chunker_id}
    assert len(chunks) == len(WORKSHOPS)
