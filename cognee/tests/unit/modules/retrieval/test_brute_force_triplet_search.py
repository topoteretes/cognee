from types import MethodType
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import pytest

from cognee.exceptions import CogneeValidationError
from cognee.infrastructure.databases.vector.exceptions.exceptions import CollectionNotFoundError
from cognee.infrastructure.databases.vector.vector_db_interface import VectorDBInterface
from cognee.modules.engine.models.node_set import NodeSet
from cognee.modules.graph.cognee_graph.CogneeGraph import CogneeGraph
from cognee.modules.graph.cognee_graph.CogneeGraphElements import Edge, Node
from cognee.modules.graph.exceptions.exceptions import EntityNotFoundError
from cognee.modules.graph.models.EdgeType import EdgeType
from cognee.modules.retrieval.utils.brute_force_triplet_search import (
    brute_force_triplet_search,
    format_triplets,
    get_memory_fragment,
)
from cognee.tasks.schema.models import SchemaTable


def vector_engine_mock() -> AsyncMock:
    """A vector engine mock with the interface defaults a bare mock lacks: every
    collection exists, and a batch is scored one ``score_by_ids`` call per vector."""
    engine = AsyncMock()
    engine.existing_collections = AsyncMock(side_effect=lambda names: list(names))
    engine.score_by_ids_batch = MethodType(VectorDBInterface.score_by_ids_batch, engine)
    return engine


class MockScoredResult:
    """Mock class for vector search results."""

    def __init__(self, id, score, payload=None):
        self.id = id
        self.score = score
        self.payload = payload or {}


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
async def test_typed_scope_projects_before_scoring_only_its_node_and_edge_ids(batch):
    graph = CogneeGraph()
    anchor, first, second = [Node(name, {"name": name}) for name in ["anchor", "first", "second"]]
    for node in [anchor, first, second]:
        graph.add_node(node)
    for node in [first, second]:
        graph.add_edge(Edge(anchor, node, {"edge_text": f"contains {node.id}"}))
    engine = vector_engine_mock()
    engine.embedding_engine.embed_text.return_value = [[1.0, 0.0]] * (2 if batch else 1)

    async def score(collection_name, data_point_ids, query_vector):
        if collection_name == "Entity_name":
            # The unembedded anchor keeps its normal missing-distance penalty.
            return [MockScoredResult("first", 0.1), MockScoredResult("second", 0.9)]
        return [MockScoredResult(point_id, 0.2) for point_id in data_point_ids]

    engine.score_by_ids.side_effect = score
    module = "cognee.modules.retrieval.utils.brute_force_triplet_search"
    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=engine,
        ),
        patch(f"{module}.get_memory_fragment", return_value=graph) as project,
    ):
        results = await brute_force_triplet_search(
            query=None if batch else "first",
            query_batch=["first", "second"] if batch else None,
            node_type=SchemaTable,
            node_name=["table"],
            collections=["Entity_name"],
            top_k=2,
            feedback_influence=0.0,
        )
    project.assert_awaited_once()
    assert project.call_args.kwargs["node_name"] == ["table"]
    engine.search.assert_not_awaited()
    engine.batch_search.assert_not_awaited()
    for call in engine.score_by_ids.call_args_list:
        expected = (
            list(graph.nodes)
            if call.kwargs["collection_name"] == "Entity_name"
            else list(graph.edges_by_distance_key)
        )
        assert call.kwargs["data_point_ids"] == expected
    for edges in results if batch else [results]:
        assert [edge.node2.id for edge in edges] == ["first", "second"]
    assert anchor.attributes["vector_distance"] == [6.5] * (2 if batch else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
async def test_empty_typed_scope_does_not_embed_or_search(batch):
    engine = vector_engine_mock()
    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=CogneeGraph(),
        ),
    ):
        results = await brute_force_triplet_search(
            query=None if batch else "query",
            query_batch=["first", "second"] if batch else None,
            node_type=SchemaTable,
            node_name=["missing"],
        )
    assert results == ([[], []] if batch else [])
    engine.embedding_engine.embed_text.assert_not_awaited()
    engine.search.assert_not_awaited()
    engine.score_by_ids.assert_not_awaited()


@pytest.mark.asyncio
async def test_typed_scope_keeps_unembedded_edges_with_existing_distance_penalties():
    graph = CogneeGraph()
    first, second = Node("first"), Node("second")
    graph.add_node(first)
    graph.add_node(second)
    graph.add_edge(Edge(first, second, {"relationship_type": "has_value"}))
    engine = vector_engine_mock()
    engine.embedding_engine.embed_text.return_value = [[1.0, 0.0]]
    engine.score_by_ids.return_value = []
    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=graph,
        ),
    ):
        results = await brute_force_triplet_search(
            query="query", node_type=SchemaTable, node_name=["table"], feedback_influence=0.0
        )
    assert results == graph.edges
    assert first.attributes["vector_distance"] == [6.5]
    assert results[0].attributes["vector_distance"] == [6.5]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode", ["unscoped", "nodeset", "nodeset-subclass", "unsupported", "provided", "neighborhood"]
)
async def test_other_search_paths_keep_existing_vector_retrieval(mode):
    engine = vector_engine_mock()
    engine.embedding_engine.embed_text.return_value = [[1.0, 0.0]]
    engine.search.return_value = [MockScoredResult("hit", 0.1)]
    if mode == "unsupported":
        engine.score_by_ids = MethodType(VectorDBInterface.score_by_ids, object())
    kwargs = {"node_type": SchemaTable, "node_name": ["table"]}
    if mode == "unscoped":
        kwargs["node_name"] = None
    elif mode == "nodeset":
        kwargs["node_type"] = NodeSet
    elif mode == "nodeset-subclass":

        class CustomNodeSet(NodeSet):
            pass

        kwargs["node_type"] = CustomNodeSet
    elif mode == "provided":
        kwargs["memory_fragment"] = CogneeGraph()
    elif mode == "neighborhood":
        kwargs["neighborhood_depth"] = 1
    module = "cognee.modules.retrieval.utils.brute_force_triplet_search"
    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=engine,
        ),
        patch(f"{module}.get_memory_fragment") as project,
        patch(f"{module}._get_top_triplet_importances", return_value=[]),
    ):
        await brute_force_triplet_search(query="query", **kwargs)
    project.assert_not_awaited()
    assert engine.search.await_count > 0
    if mode != "unsupported":
        engine.score_by_ids.assert_not_awaited()

    # Only the typed-scope fallback drops the NodeSet filter from the vector search.
    searched_names = [call.kwargs["node_name"] for call in engine.search.await_args_list]
    if mode in ("unsupported", "unscoped"):
        assert searched_names == [None] * len(searched_names)
    else:
        assert ["table"] in searched_names


@pytest.mark.asyncio
async def test_typed_scope_fallback_scans_unfiltered_and_scopes_through_projection():
    """An engine without ``score_by_ids`` still scores every node of a typed scope.

    The vector ``node_name`` filter means NodeSet membership, which an Entity scope
    never has: forwarding it matches nothing and every scoped node is penalised.
    The fallback scans unfiltered and leaves the scoping to the graph projection.
    """
    graph = CogneeGraph()
    first, second = Node("first"), Node("second")
    graph.add_node(first)
    graph.add_node(second)
    graph.add_edge(Edge(first, second, {"relationship_type": "has_value"}))
    engine = vector_engine_mock()
    engine.embedding_engine.embed_text.return_value = [[1.0, 0.0]]
    engine.score_by_ids = MethodType(VectorDBInterface.score_by_ids, object())

    async def search(collection_name, **kwargs):
        if collection_name == "Entity_name":
            return [MockScoredResult("first", 0.2), MockScoredResult("outside", 0.1)]
        return []

    engine.search = AsyncMock(side_effect=search)
    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=graph,
        ) as project,
    ):
        results = await brute_force_triplet_search(
            query="query", node_type=SchemaTable, node_name=["table"], feedback_influence=0.0
        )

    for call in engine.search.await_args_list:
        assert call.kwargs["node_name"] is None
        assert call.kwargs["limit"] is None
    project.assert_awaited_once()
    assert project.await_args.kwargs["node_type"] is SchemaTable
    assert project.await_args.kwargs["node_name"] == ["table"]
    assert results == graph.edges
    assert first.attributes["vector_distance"] == [0.2]
    assert second.attributes["vector_distance"] == [6.5]
    assert "outside" not in graph.nodes


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
async def test_typed_scope_fallback_keeps_unembedded_scope_when_no_vector_matches(batch):
    """Without ``score_by_ids``, an all-empty vector result must not drop a typed scope.

    The ID-scoring path keeps such a scope with missing-distance penalties; the
    fallback has to return the same triplets rather than stopping before projection.
    """
    graph = CogneeGraph()
    first, second = Node("first"), Node("second")
    graph.add_node(first)
    graph.add_node(second)
    graph.add_edge(Edge(first, second, {"relationship_type": "has_value"}))
    engine = vector_engine_mock()
    engine.embedding_engine.embed_text.return_value = [[1.0, 0.0]]
    engine.score_by_ids = MethodType(VectorDBInterface.score_by_ids, object())
    engine.search = AsyncMock(return_value=[])
    engine.batch_search = AsyncMock(return_value=[[], []])
    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=graph,
        ) as project,
    ):
        results = await brute_force_triplet_search(
            query=None if batch else "query",
            query_batch=["first", "second"] if batch else None,
            node_type=SchemaTable,
            node_name=["table"],
            feedback_influence=0.0,
        )

    project.assert_awaited_once()
    assert results == ([graph.edges, graph.edges] if batch else graph.edges)
    assert first.attributes["vector_distance"] == [6.5] * (2 if batch else 1)


@pytest.mark.asyncio
async def test_brute_force_triplet_search_empty_query():
    """Test that empty query raises ValueError."""
    with pytest.raises(ValueError, match="The query must be a non-empty string."):
        await brute_force_triplet_search(query="")


@pytest.mark.asyncio
async def test_brute_force_triplet_search_none_query():
    """Test that None query raises ValueError."""
    with pytest.raises(ValueError, match="Must provide either 'query' or 'query_batch'."):
        await brute_force_triplet_search(query=None)


@pytest.mark.asyncio
async def test_brute_force_triplet_search_negative_top_k():
    """Test that negative top_k raises ValueError."""
    with pytest.raises(ValueError, match="top_k must be a positive integer."):
        await brute_force_triplet_search(query="test query", top_k=-1)


@pytest.mark.asyncio
async def test_brute_force_triplet_search_zero_top_k():
    """Test that zero top_k raises ValueError."""
    with pytest.raises(ValueError, match="top_k must be a positive integer."):
        await brute_force_triplet_search(query="test query", top_k=0)


@pytest.mark.asyncio
async def test_brute_force_triplet_search_wide_search_limit_global_search():
    """Test that wide_search_limit is applied for global search (node_name=None)."""
    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(return_value=[])

    with patch(
        "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
        return_value=mock_vector_engine,
    ):
        await brute_force_triplet_search(
            query="test",
            node_name=None,  # Global search
            wide_search_top_k=75,
        )

        for call in mock_vector_engine.search.call_args_list:
            assert call[1]["limit"] == 75


@pytest.mark.asyncio
async def test_brute_force_triplet_search_wide_search_limit_filtered_search():
    """Test that wide_search_limit is None for filtered search (node_name provided)."""
    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(return_value=[])

    with patch(
        "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
        return_value=mock_vector_engine,
    ):
        await brute_force_triplet_search(
            query="test",
            node_name=["Node1"],
            wide_search_top_k=50,
        )

        for call in mock_vector_engine.search.call_args_list:
            assert call[1]["limit"] is None


@pytest.mark.asyncio
async def test_brute_force_triplet_search_wide_search_default():
    """Test that wide_search_top_k defaults to 100."""
    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(return_value=[])

    with patch(
        "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
        return_value=mock_vector_engine,
    ):
        await brute_force_triplet_search(query="test", node_name=None)

        for call in mock_vector_engine.search.call_args_list:
            assert call[1]["limit"] == 100


@pytest.mark.asyncio
async def test_brute_force_triplet_search_default_collections():
    """Test that default collections are used when none provided."""
    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(return_value=[])

    with patch(
        "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
        return_value=mock_vector_engine,
    ):
        await brute_force_triplet_search(query="test")

        expected_collections = [
            "Entity_name",
            "TextSummary_text",
            "EntityType_name",
            "DocumentChunk_text",
            "DltRow_text",
            "EdgeType_relationship_name",
        ]

        call_collections = [
            call[1]["collection_name"] for call in mock_vector_engine.search.call_args_list
        ]
        assert call_collections == expected_collections


@pytest.mark.asyncio
async def test_brute_force_triplet_search_custom_collections():
    """Test that custom collections are used when provided."""
    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(return_value=[])

    custom_collections = ["CustomCol1", "CustomCol2"]

    with patch(
        "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
        return_value=mock_vector_engine,
    ):
        await brute_force_triplet_search(query="test", collections=custom_collections)

        call_collections = [
            call[1]["collection_name"] for call in mock_vector_engine.search.call_args_list
        ]
        assert set(call_collections) == set(custom_collections) | {"EdgeType_relationship_name"}


@pytest.mark.asyncio
async def test_brute_force_triplet_search_always_includes_edge_collection():
    """Test that EdgeType_relationship_name is always searched even when not in collections."""
    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(return_value=[])

    collections_without_edge = ["Entity_name", "TextSummary_text"]

    with patch(
        "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
        return_value=mock_vector_engine,
    ):
        await brute_force_triplet_search(query="test", collections=collections_without_edge)

        call_collections = [
            call[1]["collection_name"] for call in mock_vector_engine.search.call_args_list
        ]
        assert "EdgeType_relationship_name" in call_collections
        assert set(call_collections) == set(collections_without_edge) | {
            "EdgeType_relationship_name"
        }


@pytest.mark.asyncio
async def test_brute_force_triplet_search_does_not_mutate_caller_collections():
    """Regression: the caller's collections list must not be mutated.

    The edge collection is appended to a local copy, not to the list the caller
    passed in (e.g. a context provider's persistent, shared ``self.collections``).
    The same list is reused across two calls to mimic a caller that runs many
    searches with one configured list — it must never grow or accumulate
    duplicates.
    """
    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(return_value=[])

    caller_collections = ["Entity_name", "TextSummary_text"]
    snapshot = list(caller_collections)

    with patch(
        "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
        return_value=mock_vector_engine,
    ):
        await brute_force_triplet_search(query="test", collections=caller_collections)
        await brute_force_triplet_search(query="test", collections=caller_collections)

    # The edge collection is still searched (added to the internal copy)...
    searched = {call[1]["collection_name"] for call in mock_vector_engine.search.call_args_list}
    assert "EdgeType_relationship_name" in searched
    # ...but the caller's own list is left untouched across repeated calls.
    assert caller_collections == snapshot


@pytest.mark.asyncio
async def test_brute_force_triplet_search_caller_collections_with_edge_not_duplicated():
    """If the caller already includes the edge collection, the list is neither
    mutated nor given a duplicate entry."""
    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(return_value=[])

    caller_collections = ["Entity_name", "EdgeType_relationship_name"]
    snapshot = list(caller_collections)

    with patch(
        "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
        return_value=mock_vector_engine,
    ):
        await brute_force_triplet_search(query="test", collections=caller_collections)

    assert caller_collections == snapshot


@pytest.mark.asyncio
async def test_triplet_context_provider_does_not_mutate_configured_collections():
    """End-to-end regression for issue #3481.

    TripletSearchContextProvider keeps a single ``self.collections`` and passes the
    same list into one brute_force_triplet_search() per entity. Running a context
    search across multiple entities must not mutate that configured list.
    """
    from cognee.modules.retrieval.context_providers.TripletSearchContextProvider import (
        TripletSearchContextProvider,
    )

    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(return_value=[])

    class _Entity:
        def __init__(self, name):
            self.name = name

    provider = TripletSearchContextProvider(collections=["Entity_name"])

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.context_providers."
            "TripletSearchContextProvider.get_memory_fragment",
            new=AsyncMock(return_value=CogneeGraph()),
        ),
    ):
        await provider.get_context([_Entity("Alice"), _Entity("Bob")], query="how are they related")

    # The provider's configured collections list is unchanged after the search.
    assert provider.collections == ["Entity_name"]


@pytest.mark.asyncio
async def test_brute_force_triplet_search_all_collections_empty():
    """Test that empty list is returned when all collections return no results."""
    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(return_value=[])

    with patch(
        "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
        return_value=mock_vector_engine,
    ):
        results = await brute_force_triplet_search(query="test")
        assert results == []


# Tests for query embedding


@pytest.mark.asyncio
async def test_brute_force_triplet_search_embeds_query():
    """Test that query is embedded before searching."""
    query_text = "test query"
    expected_vector = [0.1, 0.2, 0.3]

    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[expected_vector])
    mock_vector_engine.search = AsyncMock(return_value=[])

    with patch(
        "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
        return_value=mock_vector_engine,
    ):
        await brute_force_triplet_search(query=query_text)

        mock_vector_engine.embedding_engine.embed_text.assert_called_once_with([query_text])

        for call in mock_vector_engine.search.call_args_list:
            assert call[1]["query_vector"] == expected_vector


@pytest.mark.asyncio
async def test_brute_force_triplet_search_extracts_node_ids_global_search():
    """Test that node IDs are extracted from search results for global search."""
    scored_results = [
        MockScoredResult("node1", 0.95),
        MockScoredResult("node2", 0.87),
        MockScoredResult("node3", 0.92),
    ]

    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(return_value=scored_results)

    mock_fragment = AsyncMock(
        map_vector_distances_to_graph_nodes=AsyncMock(),
        map_vector_distances_to_graph_edges=AsyncMock(),
        calculate_top_triplet_importances=AsyncMock(return_value=[]),
    )

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=mock_fragment,
        ) as mock_get_fragment_fn,
    ):
        await brute_force_triplet_search(query="test", node_name=None)

        call_kwargs = mock_get_fragment_fn.call_args[1]
        assert set(call_kwargs["relevant_ids_to_filter"]) == {"node1", "node2", "node3"}


@pytest.mark.asyncio
async def test_brute_force_triplet_search_reuses_provided_fragment():
    """Test that provided memory fragment is reused instead of creating new one."""
    provided_fragment = AsyncMock(
        map_vector_distances_to_graph_nodes=AsyncMock(),
        map_vector_distances_to_graph_edges=AsyncMock(),
        calculate_top_triplet_importances=AsyncMock(return_value=[]),
    )

    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(return_value=[MockScoredResult("n1", 0.95)])

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment"
        ) as mock_get_fragment,
    ):
        await brute_force_triplet_search(
            query="test",
            memory_fragment=provided_fragment,
            node_name=["node"],
        )

        mock_get_fragment.assert_not_called()


@pytest.mark.asyncio
async def test_brute_force_triplet_search_creates_fragment_when_not_provided():
    """Test that memory fragment is created when not provided."""
    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(return_value=[MockScoredResult("n1", 0.95)])

    mock_fragment = AsyncMock(
        map_vector_distances_to_graph_nodes=AsyncMock(),
        map_vector_distances_to_graph_edges=AsyncMock(),
        calculate_top_triplet_importances=AsyncMock(return_value=[]),
    )

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=mock_fragment,
        ) as mock_get_fragment,
    ):
        await brute_force_triplet_search(query="test", node_name=["node"])

        mock_get_fragment.assert_called_once()


@pytest.mark.asyncio
async def test_brute_force_triplet_search_passes_top_k_to_importance_calculation():
    """Test that custom top_k is passed to importance calculation."""
    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(return_value=[MockScoredResult("n1", 0.95)])

    mock_fragment = AsyncMock(
        map_vector_distances_to_graph_nodes=AsyncMock(),
        map_vector_distances_to_graph_edges=AsyncMock(),
        calculate_top_triplet_importances=AsyncMock(return_value=[]),
    )

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=mock_fragment,
        ),
    ):
        custom_top_k = 15
        await brute_force_triplet_search(query="test", top_k=custom_top_k, node_name=["n"])

        mock_fragment.calculate_top_triplet_importances.assert_called_once_with(
            k=custom_top_k, query_list_length=None, feedback_influence=0.0
        )


@pytest.mark.asyncio
async def test_brute_force_triplet_search_applies_personal_weights():
    """personal_weights are handed to the fragment after distance mapping."""
    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(return_value=[MockScoredResult("n1", 0.95)])

    mock_fragment = AsyncMock(
        map_vector_distances_to_graph_nodes=AsyncMock(),
        map_vector_distances_to_graph_edges=AsyncMock(),
        calculate_top_triplet_importances=AsyncMock(return_value=[]),
    )
    # apply_personal_weights is a plain (sync) method on CogneeGraph.
    mock_fragment.apply_personal_weights = MagicMock()

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=mock_fragment,
        ),
    ):
        await brute_force_triplet_search(
            query="test", node_name=["node"], personal_weights={"n1": 0.9}
        )

    mock_fragment.apply_personal_weights.assert_called_once_with({"n1": 0.9})
    mock_fragment.map_vector_distances_to_graph_nodes.assert_awaited_once()
    mock_fragment.map_vector_distances_to_graph_edges.assert_awaited_once()
    mock_fragment.calculate_top_triplet_importances.assert_awaited_once()


@pytest.mark.asyncio
async def test_brute_force_triplet_search_skips_personal_weights_when_absent():
    """Without personal_weights the fragment is never touched — byte-identical path."""
    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(return_value=[MockScoredResult("n1", 0.95)])

    mock_fragment = AsyncMock(
        map_vector_distances_to_graph_nodes=AsyncMock(),
        map_vector_distances_to_graph_edges=AsyncMock(),
        calculate_top_triplet_importances=AsyncMock(return_value=[]),
    )
    mock_fragment.apply_personal_weights = MagicMock()

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=mock_fragment,
        ),
    ):
        await brute_force_triplet_search(query="test", node_name=["node"])

    mock_fragment.apply_personal_weights.assert_not_called()


@pytest.mark.asyncio
async def test_get_memory_fragment_projects_feedback_weight_only_when_feedback_influence_enabled():
    """Test that feedback_weight properties are projected only when feedback_influence > 0."""
    mock_graph_engine = AsyncMock()
    mock_fragment = MagicMock(spec=CogneeGraph)
    mock_fragment.project_graph_from_db = AsyncMock()

    with (
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_graph_engine",
            return_value=mock_graph_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.CogneeGraph",
            return_value=mock_fragment,
        ),
    ):
        await get_memory_fragment(feedback_influence=0.0)
        kwargs_without_feedback = mock_fragment.project_graph_from_db.call_args.kwargs
        assert "feedback_weight" not in kwargs_without_feedback["node_properties_to_project"]
        assert "feedback_weight" not in kwargs_without_feedback["edge_properties_to_project"]
        assert {"conflict_marks", "conflict_marks_json", "effective_date"} <= set(
            kwargs_without_feedback["edge_properties_to_project"]
        )

        await get_memory_fragment(feedback_influence=0.2)
        kwargs_with_feedback = mock_fragment.project_graph_from_db.call_args.kwargs
        assert "feedback_weight" in kwargs_with_feedback["node_properties_to_project"]
        assert "feedback_weight" in kwargs_with_feedback["edge_properties_to_project"]
        assert kwargs_with_feedback["feedback_influence"] == 0.2


@pytest.mark.asyncio
async def test_brute_force_triplet_search_invalid_feedback_influence_raises():
    """Test feedback_influence value range validation."""
    with pytest.raises(
        CogneeValidationError, match="feedback_influence must be in range \\[0, 1\\]"
    ):
        await brute_force_triplet_search(query="test query", feedback_influence=1.5)


@pytest.mark.asyncio
async def test_brute_force_triplet_search_negative_feedback_influence_raises():
    """Test feedback_influence lower bound validation."""
    with pytest.raises(
        CogneeValidationError, match="feedback_influence must be in range \\[0, 1\\]"
    ):
        await brute_force_triplet_search(query="test query", feedback_influence=-0.1)


@pytest.mark.asyncio
async def test_get_memory_fragment_returns_empty_graph_on_entity_not_found():
    """Test that get_memory_fragment returns empty graph when entity not found (line 85)."""
    mock_graph_engine = AsyncMock()

    # Create a mock fragment that will raise EntityNotFoundError when project_graph_from_db is called
    mock_fragment = MagicMock(spec=CogneeGraph)
    mock_fragment.project_graph_from_db = AsyncMock(
        side_effect=EntityNotFoundError("Entity not found")
    )

    with (
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_graph_engine",
            return_value=mock_graph_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.CogneeGraph",
            return_value=mock_fragment,
        ),
    ):
        result = await get_memory_fragment()

        # Fragment should be returned even though EntityNotFoundError was raised (pass statement on line 85)
        assert result == mock_fragment
        mock_fragment.project_graph_from_db.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_memory_fragment_preserves_unexpected_errors():
    with (
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_graph_engine",
            side_effect=Exception("Generic error"),
        ),
        pytest.raises(Exception, match="Generic error"),
    ):
        await get_memory_fragment()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["pool_timeout", "postgres_restart", "invalid_projection"])
async def test_get_memory_fragment_never_turns_store_failures_into_empty_memory(kind):
    from sqlalchemy.exc import TimeoutError as PoolTimeoutError

    class AdminShutdownError(Exception):
        sqlstate = "57P01"

    error = {
        "pool_timeout": PoolTimeoutError("QueuePool limit reached"),
        "postgres_restart": AdminShutdownError(
            "terminating connection due to administrator command"
        ),
        "invalid_projection": ValueError("invalid projection"),
    }[kind]
    with (
        patch.object(CogneeGraph, "project_graph_from_db", new=AsyncMock(side_effect=error)),
        pytest.raises(type(error)) as raised,
    ):
        await get_memory_fragment(graph_engine=AsyncMock())
    assert raised.value is error


@pytest.mark.asyncio
async def test_brute_force_triplet_search_deduplicates_node_ids():
    """Test that duplicate node IDs across collections are deduplicated."""

    def search_side_effect(*args, **kwargs):
        collection_name = kwargs.get("collection_name")
        if collection_name == "Entity_name":
            return [
                MockScoredResult("node1", 0.95),
                MockScoredResult("node2", 0.87),
            ]
        elif collection_name == "TextSummary_text":
            return [
                MockScoredResult("node1", 0.90),
                MockScoredResult("node3", 0.92),
            ]
        else:
            return []

    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(side_effect=search_side_effect)

    mock_fragment = AsyncMock(
        map_vector_distances_to_graph_nodes=AsyncMock(),
        map_vector_distances_to_graph_edges=AsyncMock(),
        calculate_top_triplet_importances=AsyncMock(return_value=[]),
    )

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=mock_fragment,
        ) as mock_get_fragment_fn,
    ):
        await brute_force_triplet_search(query="test", node_name=None)

        call_kwargs = mock_get_fragment_fn.call_args[1]
        assert set(call_kwargs["relevant_ids_to_filter"]) == {"node1", "node2", "node3"}
        assert len(call_kwargs["relevant_ids_to_filter"]) == 3


@pytest.mark.asyncio
async def test_brute_force_triplet_search_excludes_edge_collection():
    """Test that EdgeType_relationship_name collection is excluded from ID extraction."""

    def search_side_effect(*args, **kwargs):
        collection_name = kwargs.get("collection_name")
        if collection_name == "Entity_name":
            return [MockScoredResult("node1", 0.95)]
        elif collection_name == "EdgeType_relationship_name":
            return [MockScoredResult("edge1", 0.88)]
        else:
            return []

    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(side_effect=search_side_effect)

    mock_fragment = AsyncMock(
        map_vector_distances_to_graph_nodes=AsyncMock(),
        map_vector_distances_to_graph_edges=AsyncMock(),
        calculate_top_triplet_importances=AsyncMock(return_value=[]),
    )

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=mock_fragment,
        ) as mock_get_fragment_fn,
    ):
        await brute_force_triplet_search(
            query="test",
            node_name=None,
            collections=["Entity_name", "EdgeType_relationship_name"],
        )

        call_kwargs = mock_get_fragment_fn.call_args[1]
        assert call_kwargs["relevant_ids_to_filter"] == ["node1"]


@pytest.mark.asyncio
async def test_brute_force_triplet_search_skips_nodes_without_ids():
    """Test that nodes without ID attribute are skipped."""

    class ScoredResultNoId:
        """Mock result without id attribute."""

        def __init__(self, score):
            self.score = score

    def search_side_effect(*args, **kwargs):
        collection_name = kwargs.get("collection_name")
        if collection_name == "Entity_name":
            return [
                MockScoredResult("node1", 0.95),
                ScoredResultNoId(0.90),
                MockScoredResult("node2", 0.87),
            ]
        else:
            return []

    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(side_effect=search_side_effect)

    mock_fragment = AsyncMock(
        map_vector_distances_to_graph_nodes=AsyncMock(),
        map_vector_distances_to_graph_edges=AsyncMock(),
        calculate_top_triplet_importances=AsyncMock(return_value=[]),
    )

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=mock_fragment,
        ) as mock_get_fragment_fn,
    ):
        await brute_force_triplet_search(query="test", node_name=None)

        call_kwargs = mock_get_fragment_fn.call_args[1]
        assert set(call_kwargs["relevant_ids_to_filter"]) == {"node1", "node2"}


@pytest.mark.asyncio
async def test_brute_force_triplet_search_handles_tuple_results():
    """Test that both list and tuple results are handled correctly."""

    def search_side_effect(*args, **kwargs):
        collection_name = kwargs.get("collection_name")
        if collection_name == "Entity_name":
            return (
                MockScoredResult("node1", 0.95),
                MockScoredResult("node2", 0.87),
            )
        else:
            return []

    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(side_effect=search_side_effect)

    mock_fragment = AsyncMock(
        map_vector_distances_to_graph_nodes=AsyncMock(),
        map_vector_distances_to_graph_edges=AsyncMock(),
        calculate_top_triplet_importances=AsyncMock(return_value=[]),
    )

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=mock_fragment,
        ) as mock_get_fragment_fn,
    ):
        await brute_force_triplet_search(query="test", node_name=None)

        call_kwargs = mock_get_fragment_fn.call_args[1]
        assert set(call_kwargs["relevant_ids_to_filter"]) == {"node1", "node2"}


@pytest.mark.asyncio
async def test_brute_force_triplet_search_mixed_empty_collections():
    """Test ID extraction with mixed empty and non-empty collections."""

    def search_side_effect(*args, **kwargs):
        collection_name = kwargs.get("collection_name")
        if collection_name == "Entity_name":
            return [MockScoredResult("node1", 0.95)]
        elif collection_name == "TextSummary_text":
            return []
        elif collection_name == "EntityType_name":
            return [MockScoredResult("node2", 0.92)]
        else:
            return []

    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(side_effect=search_side_effect)

    mock_fragment = AsyncMock(
        map_vector_distances_to_graph_nodes=AsyncMock(),
        map_vector_distances_to_graph_edges=AsyncMock(),
        calculate_top_triplet_importances=AsyncMock(return_value=[]),
    )

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=mock_fragment,
        ) as mock_get_fragment_fn,
    ):
        await brute_force_triplet_search(query="test", node_name=None)

        call_kwargs = mock_get_fragment_fn.call_args[1]
        assert set(call_kwargs["relevant_ids_to_filter"]) == {"node1", "node2"}


def test_format_triplets():
    """Test format_triplets function."""
    mock_edge = MagicMock()
    mock_node1 = MagicMock()
    mock_node2 = MagicMock()

    mock_node1.attributes = {"name": "Node1", "type": "Entity", "id": "n1"}
    mock_node2.attributes = {"name": "Node2", "type": "Entity", "id": "n2"}
    mock_edge.attributes = {"relationship_name": "relates_to", "edge_text": "connects"}

    mock_edge.node1 = mock_node1
    mock_edge.node2 = mock_node2

    result = format_triplets([mock_edge])

    assert isinstance(result, str)
    assert "Node1" in result
    assert "Node2" in result
    assert "relates_to" in result
    assert "connects" in result


def test_format_triplets_with_none_values():
    """Test format_triplets filters out None values."""
    mock_edge = MagicMock()
    mock_node1 = MagicMock()
    mock_node2 = MagicMock()

    mock_node1.attributes = {"name": "Node1", "type": None, "id": "n1"}
    mock_node2.attributes = {"name": "Node2", "type": "Entity", "id": None}
    mock_edge.attributes = {"relationship_name": "relates_to", "edge_text": None}

    mock_edge.node1 = mock_node1
    mock_edge.node2 = mock_node2

    result = format_triplets([mock_edge])

    assert "Node1" in result
    assert "Node2" in result
    assert "relates_to" in result
    assert "None" not in result or result.count("None") == 0


def test_format_triplets_with_nested_dict():
    """Test format_triplets handles nested dict attributes (lines 23-35)."""
    mock_edge = MagicMock()
    mock_node1 = MagicMock()
    mock_node2 = MagicMock()

    mock_node1.attributes = {"name": "Node1", "metadata": {"type": "Entity", "id": "n1"}}
    mock_node2.attributes = {"name": "Node2", "metadata": {"type": "Entity", "id": "n2"}}
    mock_edge.attributes = {"relationship_name": "relates_to"}

    mock_edge.node1 = mock_node1
    mock_edge.node2 = mock_node2

    result = format_triplets([mock_edge])

    assert isinstance(result, str)
    assert "Node1" in result
    assert "Node2" in result
    assert "relates_to" in result


@pytest.mark.asyncio
async def test_brute_force_triplet_search_vector_engine_init_error():
    """Test brute_force_triplet_search handles vector engine initialization error (lines 145-147)."""
    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async"
        ) as mock_get_vector_engine,
    ):
        mock_get_vector_engine.side_effect = Exception("Initialization error")

        with pytest.raises(RuntimeError, match="Initialization error"):
            await brute_force_triplet_search(query="test query")


@pytest.mark.asyncio
async def test_brute_force_triplet_search_collection_not_found_error():
    """Test brute_force_triplet_search handles CollectionNotFoundError in search (lines 156-157)."""
    mock_vector_engine = vector_engine_mock()
    mock_embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine = mock_embedding_engine
    mock_embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])

    mock_vector_engine.search = AsyncMock(
        side_effect=[
            CollectionNotFoundError("Collection not found"),
            [],
            [],
        ]
    )

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=CogneeGraph(),
        ),
    ):
        result = await brute_force_triplet_search(
            query="test query", collections=["missing_collection", "existing_collection"]
        )

    assert result == []


@pytest.mark.asyncio
async def test_brute_force_triplet_search_generic_exception():
    """Test brute_force_triplet_search handles generic exceptions (lines 209-217)."""
    mock_vector_engine = vector_engine_mock()
    mock_embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine = mock_embedding_engine
    mock_embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])

    mock_vector_engine.search = AsyncMock(side_effect=Exception("Generic error"))

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        pytest.raises(Exception, match="Generic error"),
    ):
        await brute_force_triplet_search(query="test query")


@pytest.mark.asyncio
async def test_brute_force_triplet_search_with_node_name_sets_relevant_ids_to_none():
    """Test brute_force_triplet_search sets relevant_ids_to_filter to None when node_name is provided (line 191)."""
    mock_vector_engine = vector_engine_mock()
    mock_embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine = mock_embedding_engine
    mock_embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])

    mock_result = MockScoredResult(id="node1", score=0.8, payload={"id": "node1"})
    mock_vector_engine.search = AsyncMock(return_value=[mock_result])

    mock_fragment = AsyncMock()
    mock_fragment.map_vector_distances_to_graph_nodes = AsyncMock()
    mock_fragment.map_vector_distances_to_graph_edges = AsyncMock()
    mock_fragment.calculate_top_triplet_importances = AsyncMock(return_value=[])

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=mock_fragment,
        ) as mock_get_fragment,
    ):
        await brute_force_triplet_search(query="test query", node_name=["Node1"])

        assert mock_get_fragment.called
        call_kwargs = mock_get_fragment.call_args.kwargs if mock_get_fragment.call_args else {}
        assert call_kwargs.get("relevant_ids_to_filter") is None


@pytest.mark.asyncio
async def test_brute_force_triplet_search_collection_not_found_at_top_level():
    """Test brute_force_triplet_search handles CollectionNotFoundError at top level (line 210)."""
    mock_vector_engine = vector_engine_mock()
    mock_embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine = mock_embedding_engine
    mock_embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])

    mock_result = MockScoredResult(id="node1", score=0.8, payload={"id": "node1"})
    mock_vector_engine.search = AsyncMock(return_value=[mock_result])

    mock_fragment = AsyncMock()
    mock_fragment.map_vector_distances_to_graph_nodes = AsyncMock()
    mock_fragment.map_vector_distances_to_graph_edges = AsyncMock()
    mock_fragment.calculate_top_triplet_importances = AsyncMock(
        side_effect=CollectionNotFoundError("Collection not found")
    )

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=mock_fragment,
        ),
    ):
        result = await brute_force_triplet_search(query="test query")

    assert result == []


@pytest.mark.asyncio
async def test_brute_force_triplet_search_single_query_regression():
    """Test that single-query mode maintains legacy behavior (flat list, ID filtering)."""
    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    mock_vector_engine.search = AsyncMock(return_value=[MockScoredResult("node1", 0.95)])

    mock_fragment = AsyncMock(
        map_vector_distances_to_graph_nodes=AsyncMock(),
        map_vector_distances_to_graph_edges=AsyncMock(),
        calculate_top_triplet_importances=AsyncMock(return_value=[]),
    )

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=mock_fragment,
        ) as mock_get_fragment,
    ):
        result = await brute_force_triplet_search(
            query="q1", query_batch=None, wide_search_top_k=10, node_name=None
        )

        assert isinstance(result, list)
        assert not (result and isinstance(result[0], list))
        mock_get_fragment.assert_called_once()
        call_kwargs = mock_get_fragment.call_args[1]
        assert call_kwargs["relevant_ids_to_filter"] is not None


@pytest.mark.asyncio
async def test_brute_force_triplet_search_batch_wiring_happy_path():
    """Test that batch mode returns list-of-lists and skips ID filtering."""
    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.batch_search = AsyncMock(
        return_value=[
            [MockScoredResult("node1", 0.95)],
            [MockScoredResult("node2", 0.87)],
        ]
    )

    mock_fragment = AsyncMock(
        map_vector_distances_to_graph_nodes=AsyncMock(),
        map_vector_distances_to_graph_edges=AsyncMock(),
        calculate_top_triplet_importances=AsyncMock(return_value=[[], []]),
    )

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=mock_fragment,
        ) as mock_get_fragment,
    ):
        result = await brute_force_triplet_search(query_batch=["q1", "q2"])

        assert isinstance(result, list)
        assert len(result) == 2
        assert isinstance(result[0], list)
        assert isinstance(result[1], list)
        mock_get_fragment.assert_called_once()
        call_kwargs = mock_get_fragment.call_args[1]
        assert call_kwargs["relevant_ids_to_filter"] is None


@pytest.mark.asyncio
async def test_brute_force_triplet_search_shape_propagation_to_graph():
    """Test that query_list_length is passed through to graph mapping methods."""
    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.batch_search = AsyncMock(
        return_value=[
            [MockScoredResult("node1", 0.95)],
            [MockScoredResult("node2", 0.87)],
        ]
    )

    mock_fragment = AsyncMock(
        map_vector_distances_to_graph_nodes=AsyncMock(),
        map_vector_distances_to_graph_edges=AsyncMock(),
        calculate_top_triplet_importances=AsyncMock(return_value=[[], []]),
    )

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=mock_fragment,
        ),
    ):
        await brute_force_triplet_search(query_batch=["q1", "q2"])

        mock_fragment.map_vector_distances_to_graph_nodes.assert_called_once()
        node_call_kwargs = mock_fragment.map_vector_distances_to_graph_nodes.call_args[1]
        assert "query_list_length" in node_call_kwargs
        assert node_call_kwargs["query_list_length"] == 2

        mock_fragment.map_vector_distances_to_graph_edges.assert_called_once()
        edge_call_kwargs = mock_fragment.map_vector_distances_to_graph_edges.call_args[1]
        assert "query_list_length" in edge_call_kwargs
        assert edge_call_kwargs["query_list_length"] == 2

        mock_fragment.calculate_top_triplet_importances.assert_called_once()
        importance_call_kwargs = mock_fragment.calculate_top_triplet_importances.call_args[1]
        assert "query_list_length" in importance_call_kwargs
        assert importance_call_kwargs["query_list_length"] == 2


@pytest.mark.asyncio
async def test_brute_force_triplet_search_batch_path_comprehensive():
    """Test batch mode: returns list-of-lists, skips ID filtering, passes None for wide_search_limit."""
    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()

    def batch_search_side_effect(*args, **kwargs):
        collection_name = kwargs.get("collection_name")
        if collection_name == "Entity_name":
            return [
                [MockScoredResult("node1", 0.95)],
                [MockScoredResult("node2", 0.87)],
            ]
        elif collection_name == "EdgeType_relationship_name":
            return [
                [MockScoredResult("edge1", 0.92)],
                [MockScoredResult("edge2", 0.88)],
            ]
        return [[], []]

    mock_vector_engine.batch_search = AsyncMock(side_effect=batch_search_side_effect)

    mock_fragment = AsyncMock(
        map_vector_distances_to_graph_nodes=AsyncMock(),
        map_vector_distances_to_graph_edges=AsyncMock(),
        calculate_top_triplet_importances=AsyncMock(return_value=[[], []]),
    )

    with (
        patch(
            "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
            return_value=mock_vector_engine,
        ),
        patch(
            "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
            return_value=mock_fragment,
        ) as mock_get_fragment,
    ):
        result = await brute_force_triplet_search(
            query_batch=["q1", "q2"], collections=["Entity_name", "EdgeType_relationship_name"]
        )

        assert isinstance(result, list)
        assert len(result) == 2
        assert isinstance(result[0], list)
        assert isinstance(result[1], list)

        mock_get_fragment.assert_called_once()
        fragment_call_kwargs = mock_get_fragment.call_args[1]
        assert fragment_call_kwargs["relevant_ids_to_filter"] is None

        batch_search_calls = mock_vector_engine.batch_search.call_args_list
        assert len(batch_search_calls) > 0
        for call in batch_search_calls:
            assert call[1]["limit"] is None


@pytest.mark.asyncio
async def test_brute_force_triplet_search_batch_error_fallback():
    """Test that CollectionNotFoundError in batch mode returns [[], []] matching batch length."""
    mock_vector_engine = vector_engine_mock()
    mock_vector_engine.embedding_engine = AsyncMock()
    mock_vector_engine.batch_search = AsyncMock(
        side_effect=CollectionNotFoundError("Collection not found")
    )

    with patch(
        "cognee.modules.retrieval.utils.node_edge_vector_search.get_vector_engine_async",
        return_value=mock_vector_engine,
    ):
        result = await brute_force_triplet_search(query_batch=["q1", "q2"])

        assert result == [[], []]
        assert len(result) == 2


@pytest.mark.asyncio
async def test_cognee_graph_mapping_batch_shapes():
    """Test that CogneeGraph mapping methods accept list-of-lists with query_list_length set."""
    from cognee.modules.graph.cognee_graph.CogneeGraphElements import Edge, Node

    graph = CogneeGraph()
    node1 = Node("node1", {"name": "Node1"})
    node2 = Node("node2", {"name": "Node2"})
    graph.add_node(node1)
    graph.add_node(node2)

    edge = Edge(node1, node2, attributes={"edge_text": "relates_to"})
    graph.add_edge(edge)

    node_distances_batch = {
        "Entity_name": [
            [MockScoredResult("node1", 0.95)],
            [MockScoredResult("node2", 0.87)],
        ]
    }

    edge_1_text = "relates_to"
    edge_2_text = "relates_to"
    edge_distances_batch = [
        [MockScoredResult(EdgeType.id_for(edge_1_text), 0.92, payload={"text": edge_1_text})],
        [MockScoredResult(EdgeType.id_for(edge_2_text), 0.88, payload={"text": edge_2_text})],
    ]

    await graph.map_vector_distances_to_graph_nodes(
        node_distances=node_distances_batch, query_list_length=2
    )
    await graph.map_vector_distances_to_graph_edges(
        edge_distances=edge_distances_batch, query_list_length=2
    )

    assert node1.attributes.get("vector_distance") == [0.95, 6.5]
    assert node2.attributes.get("vector_distance") == [6.5, 0.87]
    assert edge.attributes.get("vector_distance") == [0.92, 0.88]


@pytest.mark.asyncio
@pytest.mark.parametrize("unsupported", [False, True])
async def test_neighborhood_scores_only_expansion_ids(unsupported):
    from cognee.modules.retrieval.utils.brute_force_triplet_search import (
        _get_top_triplet_importances,
    )
    from cognee.modules.retrieval.utils.node_edge_vector_search import NodeEdgeVectorSearch

    seed_id = UUID("00000000-0000-0000-0000-000000000001")
    neighbor_id = UUID("00000000-0000-0000-0000-000000000002")
    seed = MockScoredResult(seed_id, 0.1)
    neighbor = MockScoredResult(neighbor_id, 0.8)
    engine = vector_engine_mock()
    engine.search.return_value = []
    engine.score_by_ids.return_value = [neighbor]
    if unsupported:
        engine.score_by_ids.side_effect = NotImplementedError
    search = NodeEdgeVectorSearch(vector_engine=engine)
    search.query_vector = [1.0, 0.0]
    search.node_distances = {"Entity_name": [seed]}
    graph = AsyncMock()
    # Graph IDs may be UUIDs while vector search exposes string IDs.
    graph.nodes = {seed_id: object(), neighbor_id: object()}
    with patch(
        "cognee.modules.retrieval.utils.brute_force_triplet_search.get_memory_fragment",
        return_value=graph,
    ):
        await _get_top_triplet_importances(
            memory_fragment=None,
            vector_search=search,
            properties_to_project=None,
            node_type=None,
            node_name=None,
            node_name_filter_operator="OR",
            triplet_distance_penalty=6.5,
            feedback_influence=0.0,
            wide_search_limit=1,
            top_k=5,
            neighborhood_depth=1,
        )
    expected = [seed] if unsupported else [seed, neighbor]
    assert search.node_distances["Entity_name"] == expected
    engine.score_by_ids.assert_awaited_once_with(
        collection_name="Entity_name",
        data_point_ids=[str(neighbor_id)],
        query_vector=[1.0, 0.0],
    )
    engine.search.assert_not_awaited()
    graph.map_vector_distances_to_graph_nodes.assert_awaited_once_with(
        node_distances={"Entity_name": expected}, query_list_length=None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("neighborhood", [False, True])
async def test_procedures_are_excluded_before_ranking_but_user_data_remains(neighborhood):
    graph = AsyncMock()
    nodes = [
        ("guide", {"type": "Skill", "name": "cognee-with-memgraph"}),
        ("user", {"type": "Entity", "name": "Our company"}),
        ("fact", {"type": "Entity", "name": "Uses Postgres"}),
    ]
    edges = [("guide", "fact", "mentions", {}), ("user", "fact", "uses", {})]
    graph.get_graph_data.return_value = (nodes, edges)
    graph.get_neighborhood.return_value = (nodes, edges)
    kwargs = {"graph_engine": graph, "excluded_node_types": ("Skill",)}
    if neighborhood:
        kwargs.update(neighborhood_depth=1, relevant_ids_to_filter=["guide", "user"])
    fragment = await get_memory_fragment(**kwargs)
    assert "guide" not in fragment.nodes
    assert "user" in fragment.nodes
    assert [(e.node1.id, e.node2.id) for e in fragment.edges] == [("user", "fact")]
