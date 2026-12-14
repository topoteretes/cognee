from cognee.infrastructure.databases.vector import get_vector_engine_async


async def assert_no_edge_text_vectors():
    """Edges are not embedded: a dataset cognee wrote has no edge-text collection."""
    vector_engine = await get_vector_engine_async()
    assert not await vector_engine.has_collection("EdgeType_relationship_name"), (
        "An edge-text collection exists, though edges are not embedded."
    )
