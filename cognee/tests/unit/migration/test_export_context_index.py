"""A COGX export leaves out the dataset's global context index."""

from uuid import uuid4

from cognee.modules.migration.export import _without_context_index


def test_the_context_index_is_left_out_with_its_edges():
    nodes = [
        ("root", {"type": "GlobalContextSummary", "is_root": True}),
        ("bucket", {"type": "GlobalContextSummary", "document_id": str(uuid4())}),
        ("entity", {"type": "Entity", "name": "kite"}),
        ("chunk", {"type": "DocumentChunk"}),
    ]
    edges = [
        ("bucket", "root", "summarized_in", {}),
        ("entity", "bucket", "mentioned_in", {}),
        ("chunk", "entity", "contains", {}),
    ]

    kept_nodes, kept_edges = _without_context_index(nodes, edges)

    assert [node_id for node_id, _ in kept_nodes] == ["entity", "chunk"]
    assert kept_edges == [("chunk", "entity", "contains", {})]
