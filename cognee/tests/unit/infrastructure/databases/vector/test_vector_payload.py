"""What a pgvector index row keeps of its payload, and how a read gives the payload back:
the defaults an index row leaves out, and the text a graph node's row reads from the graph."""

from uuid import uuid4

import pytest

from cognee.infrastructure.databases.vector.models.ScoredResult import ScoredResult
from cognee.infrastructure.databases.vector.payload_text_from_graph import (
    TEXT_FIELD,
    TEXT_HASH,
    VectorTextNotInGraphError,
    fill_text_from_graph,
    text_hash,
    without_text,
)
from cognee.infrastructure.databases.vector.pgvector.index_payload import (
    compact_payload,
    rebuild_payload,
)
from cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter import IndexSchema
from cognee.infrastructure.databases.vector.pgvector.serialize_data import serialize_data


def _payload(**fields) -> dict:
    """An index row's payload as the adapter stores it."""
    return serialize_data(IndexSchema(text="Ada", **fields).model_dump())


def test_an_index_row_keeps_only_what_differs_from_the_defaults():
    payload = _payload(chunk_index=3, belongs_to_set=["team"])

    kept = compact_payload(payload, IndexSchema)

    assert set(kept) == {
        "id",
        "text",
        "type",
        "created_at",
        "updated_at",
        "chunk_index",
        "belongs_to_set",
    }
    assert rebuild_payload(kept, IndexSchema) == payload


def test_a_changed_weight_is_kept_and_read_back():
    payload = _payload(importance_weight=0.9)

    kept = compact_payload(payload, IndexSchema)

    assert kept["importance_weight"] == 0.9
    assert rebuild_payload(kept, IndexSchema) == payload


def test_a_row_written_before_reads_back_unchanged():
    payload = _payload()

    assert rebuild_payload(dict(payload), IndexSchema) == payload


@pytest.mark.parametrize("payload", [None, {}, {"id": "x", "vector_meta": 1}, {"type": "Other"}])
def test_a_payload_of_another_shape_is_stored_and_read_as_it_is(payload):
    assert compact_payload(payload, IndexSchema) == payload
    assert rebuild_payload(payload, IndexSchema) == payload


def test_a_rebuilt_payload_does_not_share_the_defaults():
    first = rebuild_payload(compact_payload(_payload(), IndexSchema), IndexSchema)
    first["metadata"]["index_fields"].append("changed")

    second = rebuild_payload(compact_payload(_payload(), IndexSchema), IndexSchema)

    assert second["metadata"] == {"index_fields": ["text"]}


def test_a_row_of_a_graph_node_keeps_the_field_and_a_hash_instead_of_the_text():
    kept = without_text({"id": "x", "text": "Ada", "type": "IndexSchema"}, "name")

    assert kept == {"id": "x", "type": "IndexSchema", TEXT_FIELD: "name", TEXT_HASH: text_hash("Ada")}
    assert text_hash("Ada") != text_hash("Bob")


class _Graph:
    def __init__(self, nodes):
        self.nodes = nodes
        self.asked: list[list[str]] = []

    async def get_nodes(self, node_ids):
        self.asked.append(list(node_ids))
        return [self.nodes[node_id] for node_id in node_ids if node_id in self.nodes]


def _hit(node_id, payload):
    return ScoredResult(id=node_id, score=0.1, payload=payload)


@pytest.fixture
def graph(monkeypatch):
    graph = _Graph({})

    async def get_graph_engine():
        return graph

    import cognee.infrastructure.databases.graph as graph_package

    monkeypatch.setattr(graph_package, "get_graph_engine", get_graph_engine)
    return graph


@pytest.mark.asyncio
async def test_text_is_read_from_the_nodes_in_one_read(graph):
    ada, bob, kept = uuid4(), uuid4(), uuid4()
    graph.nodes = {
        str(ada): {"id": str(ada), "name": " Ada ", "type": "Entity"},
        str(bob): {"id": str(bob), "name": "Bob", "type": "Entity"},
    }
    results = [
        _hit(ada, {"type": "IndexSchema", TEXT_FIELD: "name", TEXT_HASH: "h"}),
        _hit(kept, {"type": "IndexSchema", "text": "stored"}),
        _hit(bob, {"type": "IndexSchema", TEXT_FIELD: "name", TEXT_HASH: "h"}),
    ]

    filled = await fill_text_from_graph(results)

    assert [result.id for result in filled] == [ada, kept, bob]
    assert [result.payload["text"] for result in filled] == ["Ada", "stored", "Bob"]
    assert all(TEXT_FIELD not in result.payload for result in filled)
    assert all(TEXT_HASH not in result.payload for result in filled)
    assert graph.asked == [[str(ada), str(bob)]]


@pytest.mark.asyncio
async def test_rows_that_keep_their_text_read_nothing_from_the_graph(graph):
    results = [_hit(uuid4(), {"text": "stored"}), _hit(uuid4(), None)]

    assert await fill_text_from_graph(results) == results
    assert graph.asked == []


@pytest.mark.asyncio
async def test_a_hit_whose_node_was_deleted_is_left_out(graph):
    gone, there = uuid4(), uuid4()
    graph.nodes = {str(there): {"id": str(there), "name": "there"}}

    filled = await fill_text_from_graph(
        [
            _hit(gone, {TEXT_FIELD: "name", TEXT_HASH: "h"}),
            _hit(there, {TEXT_FIELD: "name", TEXT_HASH: "h"}),
        ]
    )

    assert [result.id for result in filled] == [there]


@pytest.mark.asyncio
async def test_a_node_without_the_text_field_fails(graph):
    node_id = uuid4()
    graph.nodes = {str(node_id): {"id": str(node_id), "name": "x"}}

    with pytest.raises(VectorTextNotInGraphError, match="text"):
        await fill_text_from_graph([_hit(node_id, {TEXT_FIELD: "text", TEXT_HASH: "h"})])

