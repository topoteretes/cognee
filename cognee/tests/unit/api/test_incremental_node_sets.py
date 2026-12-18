"""Incremental writes must remain searchable by the document's node sets."""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from cognee.modules.chunking.chunk_policy import ChunkPlan
from cognee.modules.chunking.models import DocumentChunk
from cognee.modules.chunking.TextChunker import TextChunker
from cognee.modules.data.processing.document_types.TextDocument import TextDocument
from cognee.tasks.documents.classify_documents import update_node_set

incremental = importlib.import_module("cognee.api.v1.update.incremental")


def _document(tagged=True):
    document = TextDocument(
        id=uuid4(),
        title="brief.md",
        name="brief",
        raw_data_location="/tmp/brief.md",
        mime_type="text/markdown",
        external_metadata='{"node_set":["workflow:meeting-actions","kind:brief"]}'
        if tagged
        else "{}",
    )
    update_node_set(document)
    return document


@pytest.mark.asyncio
@pytest.mark.parametrize("tagged", [True, False])
async def test_fresh_chunks_reach_extraction_with_document_membership(monkeypatch, tagged):
    document = _document(tagged)
    fresh = [
        DocumentChunk(
            id=uuid4(),
            text=f"Changed action {i}",
            chunk_size=3,
            chunk_index=i,
            cut_type="paragraph_end",
            is_part_of=document,
        )
        for i in range(2)
    ]
    observed = []

    async def extract(batch, **kwargs):
        observed.extend(batch)
        assert kwargs["summary_method"] == config.summary_method
        for chunk in batch:
            assert chunk.belongs_to_set == document.belongs_to_set
            assert chunk.source_node_set == document.source_node_set
        return []

    config = SimpleNamespace(
        chunks_per_batch=1,
        triplet_embedding=False,
        summary_method="llm",
    )
    publish = AsyncMock()
    monkeypatch.setattr(incremental, "get_cognify_config", lambda: config)
    monkeypatch.setattr(incremental, "_resolve_extraction_config", lambda: None)
    monkeypatch.setattr(incremental, "extract_graph_and_summarize", extract)
    monkeypatch.setattr(incremental, "add_data_points", AsyncMock())
    monkeypatch.setattr(incremental, "publish_updated_data", publish)
    result = await incremental._write_and_publish(
        {
            "staged": SimpleNamespace(content_hash="staged-hash"),
            "document": document,
            "stored_chunks": [],
            "plan": ChunkPlan(fresh=fresh),
        },
        document.id,
        SimpleNamespace(id=uuid4()),
        SimpleNamespace(id=uuid4()),
        object,
        None,
        uuid4(),
        TextChunker,
    )
    assert observed == fresh
    assert result["added_chunks"] == 2
    publish.assert_awaited_once()


@pytest.mark.parametrize("tagged", [True, False])
def test_repositioned_chunks_keep_document_membership(tagged):
    document = _document(tagged)
    chunk_id = uuid4()
    chunk = incremental._rehydrate_chunk(
        document,
        {"id": str(chunk_id), "text": "existing action", "chunk_size": 2},
        7,
    )
    assert chunk.belongs_to_set == document.belongs_to_set
    assert chunk.source_node_set == document.source_node_set
    assert chunk.id == chunk_id
    assert chunk.chunk_index == 7


def _stored(node_set, column=...):
    """A Data row as ingestion stores it: the names in external_metadata, and
    the same names as JSON text in the node_set column (or ``column``)."""
    import json

    if column is ...:
        column = json.dumps(node_set) if node_set else None
    return SimpleNamespace(
        node_set=column, external_metadata={"node_set": node_set} if node_set else {}
    )


@pytest.mark.parametrize(
    "stored, item_node_set, node_set",
    [
        (["a"], None, None),  # nothing requested keeps the stored node set
        (["a"], None, ["a"]),
        (["a", "b"], None, ["b", "a"]),  # compared as sets: order does not count
        (["a", "b"], None, ["a", "b", "a"]),  # nor do repeats
        (None, None, []),  # clearing a node set the document does not have
        (["a", "b"], ["b"], ["a"]),  # the call's and the item's count together
        (["a"], ["a"], None),
        (["a"], [], ["a"]),
        (["team "], None, ["team "]),  # a stored spelling, requested as stored
    ],
)
def test_the_stored_node_set_requested_again_is_not_a_change(stored, item_node_set, node_set):
    from cognee.tasks.ingestion.data_item import DataItem

    data = "new" if item_node_set is None else DataItem(data="new", node_set=item_node_set)
    incremental._require_node_set_unchanged(_stored(stored), data, node_set)


@pytest.mark.parametrize(
    "stored, item_node_set, node_set",
    [
        (["a"], None, ["a", "b"]),  # adds a node set
        (["a", "b"], None, ["a"]),  # drops one
        (["a"], None, ["b"]),
        (["a"], None, []),  # an explicit empty list clears
        (["a"], [], None),
        (None, None, ["a"]),
        (["a"], ["b"], ["a"]),
        (["team "], None, ["team"]),  # another spelling is another node set
        (["team"], None, ["team "]),
        (["Team"], None, ["team"]),
    ],
)
def test_a_different_node_set_is_refused_as_unsupported_metadata(stored, item_node_set, node_set):
    from cognee.tasks.ingestion.data_item import DataItem

    data = "new" if item_node_set is None else DataItem(data="new", node_set=item_node_set)
    with pytest.raises(incremental.IncrementalUpdateNotPossible) as raised:
        incremental._require_node_set_unchanged(_stored(stored), data, node_set)
    assert raised.value.reason is incremental.RefusalReason.UNSUPPORTED_METADATA
    # The caller may hold write access without read access.
    assert not any(repr(name) in str(raised.value) for name in stored or [])


@pytest.mark.parametrize(
    "row",
    [
        _stored(["a"], column='["b"]'),  # the column names another membership
        _stored(["a"], column=None),
        _stored(None, column='["a"]'),
        SimpleNamespace(node_set='["a"]', external_metadata=None),
        SimpleNamespace(node_set='["a"]', external_metadata={"node_set": "a"}),
    ],
)
def test_a_row_whose_two_node_set_copies_disagree_is_rebuilt(row):
    """Fresh chunks are tagged from external_metadata, readers filter on the
    column: when they differ, neither is a membership to compare the request with."""
    with pytest.raises(incremental.IncrementalUpdateNotPossible) as raised:
        incremental._require_node_set_unchanged(row, "new", ["a"])
    assert raised.value.reason is incremental.RefusalReason.UNSUPPORTED_METADATA


def test_a_node_set_that_is_not_a_list_of_names_is_an_error_not_a_refusal():
    """A bare string would otherwise compare equal to its own letters."""
    from cognee.modules.engine.models.node_set import InvalidNodeSetError

    with pytest.raises(InvalidNodeSetError):
        incremental._require_node_set_unchanged(_stored(["a"]), "new", "a")
