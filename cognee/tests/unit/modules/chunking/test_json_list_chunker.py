import json
from uuid import NAMESPACE_OID, uuid4, uuid5

import pytest

from cognee.modules.chunking.JsonListChunker import JsonListChunker, _iter_records
from cognee.modules.data.processing.document_types import Document


def _make_document():
    # UNVERIFIED: copy the exact fields from how test_text_chunker.py builds a Document.
    return Document(
        id=uuid4(),
        name="test_document",
        raw_data_location="/test/path",
        external_metadata=None,
        mime_type="text/plain",
    )


async def _read_chunks(payload, max_chunk_size=1000):
    document = _make_document()

    async def get_text():
        yield payload

    chunker = JsonListChunker(document, get_text, max_chunk_size=max_chunk_size)
    return document, [chunk async for chunk in chunker.read()]


@pytest.mark.asyncio
async def test_read_dict_root_flattens_nested_records():
    _, chunks = await _read_chunks(json.dumps(NESTED))

    assert [c.metadata["json_path"] for c in chunks] == [
        "records[0].items[0]",
        "records[0].items[1]",
        "records[1].items[0]",
    ]
    assert [c.chunk_index for c in chunks] == [0, 1, 2]
    first = json.loads(chunks[0].text)
    assert first == {"context": {"company": "Acme", "id": 1}, "record": {"sku": "a"}}


@pytest.mark.asyncio
async def test_read_list_root_is_unchanged():
    items = [{"a": 1}, {"b": [1, 2]}]
    document, chunks = await _read_chunks(json.dumps(items))

    assert [c.text for c in chunks] == [str(item) for item in items]
    assert [c.id for c in chunks] == [uuid5(NAMESPACE_OID, f"{document.id}-{i}") for i in range(2)]
    assert [c.metadata for c in chunks] == [
        {"index_fields": ["text"], "json_list_index": 0},
        {"index_fields": ["text"], "json_list_index": 1},
    ]


@pytest.mark.asyncio
async def test_read_dict_root_without_record_list_raises():
    with pytest.raises(ValueError, match="no list of JSON objects"):
        await _read_chunks(json.dumps({"a": 1, "tags": ["x", "y"]}))


@pytest.mark.asyncio
async def test_read_scalar_root_raises():
    with pytest.raises(ValueError, match="list or object"):
        await _read_chunks(json.dumps("just a string"))


NESTED = {
    "company": "Acme",
    "records": [
        {"id": 1, "items": [{"sku": "a"}, {"sku": "b"}]},
        {"id": 2, "items": [{"sku": "c"}]},
    ],
}


def test_nested_paths():
    paths = [p for p, _, _ in _iter_records(NESTED)]
    assert paths == ["records[0].items[0]", "records[0].items[1]", "records[1].items[0]"]


def test_parent_context_is_carried():
    results = list(_iter_records(NESTED))
    assert results[0][1] == {"sku": "a"}
    assert results[0][2] == {"company": "Acme", "id": 1}
    assert results[2][2] == {"company": "Acme", "id": 2}


def test_flat_record_list_in_dict():
    paths = [p for p, _, _ in _iter_records({"rows": [{"a": 1}, {"a": 2}]})]
    assert paths == ["rows[0]", "rows[1]"]


def test_no_record_lists_yields_nothing():
    assert list(_iter_records({"a": 1, "tags": ["x", "y"]})) == []
