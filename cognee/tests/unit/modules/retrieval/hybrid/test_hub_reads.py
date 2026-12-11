"""An entity with more relations than ``HUB_RELATIONS`` is read only toward the nodes
nearest the question; every other entity is read whole, as before.

The nearest nodes are the hub's own neighbours where the stores can join the graph to
the vectors (an unscoped search), and the nearest of the whole dataset everywhere else."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from cognee.infrastructure.databases.unified import EngineCapability
from cognee.modules.retrieval.hybrid import entities as entities_module
from cognee.modules.retrieval.hybrid.entities import (
    HUB_NEAREST_NODES_FLOOR,
    HUB_RELATIONS,
    build_entities,
    hub_nearest_nodes,
)

HUB, NEAR, FAR, KIND = "hub-id", "near-id", "far-id", "kind-id"
NODES = {
    HUB: {"name": "Hub", "type": "Entity"},
    NEAR: {"name": "Near", "type": "Entity"},
    FAR: {"name": "Far", "type": "Entity"},
    KIND: {"name": "company", "type": "EntityType"},
}
IS_A = (HUB, KIND, "is_a", {})
TO_NEAR = (NEAR, HUB, "works_with", {"edge_text": "Near works with Hub."})
# Carries every word of the question, but its far end is not among the nearest nodes.
TO_FAR = (FAR, HUB, "works_with", {"edge_text": "Who works with Hub?"})


def _hit(node_id, score=0.2):
    return SimpleNamespace(id=node_id, score=score, payload={"id": node_id, **NODES[node_id]})


def _graph(relations: int):
    graph = MagicMock()
    graph.count_relations = AsyncMock(return_value={HUB: relations})

    async def neighborhood(node_ids, depth=1, edge_types=None):
        edges = [IS_A] if edge_types == ["is_a"] else [IS_A, TO_NEAR, TO_FAR]
        ends = {end for edge in edges for end in edge[:2]}
        return [(node_id, NODES[node_id]) for node_id in ends], edges

    async def between(node_ids, other_ids):
        edges = [
            edge
            for edge in (IS_A, TO_NEAR, TO_FAR)
            if (edge[0] in node_ids and edge[1] in other_ids)
            or (edge[1] in node_ids and edge[0] in other_ids)
        ]
        ends = {end for edge in edges for end in edge[:2]}
        return [(node_id, NODES[node_id]) for node_id in ends], edges

    graph.get_neighborhood = AsyncMock(side_effect=neighborhood)
    graph.get_edges_between = AsyncMock(side_effect=between)
    return graph


def _vectors():
    async def search(collection_name, query_text, **kwargs):
        return [_hit(NEAR, 0.1)] if collection_name == "Entity_name" else []

    return SimpleNamespace(search=AsyncMock(side_effect=search))


async def _build(graph):
    return await build_entities(
        graph,
        [_hit(HUB)],
        max_edges_per_entity=10,
        vector_engine=_vectors(),
        query="Who works with Hub?",
        query_vector=[1.0],
    )


@pytest.mark.asyncio
async def test_an_entity_at_the_threshold_is_read_whole():
    graph = _graph(HUB_RELATIONS)

    entities, _ = await _build(graph)

    graph.get_neighborhood.assert_awaited_once_with([HUB], depth=1)
    graph.get_edges_between.assert_not_awaited()
    graph.count_relations.assert_awaited_once_with([HUB], at_most=HUB_RELATIONS + 1)
    assert {edge["text"] for edge in entities[0]["edges"]} >= {
        "Near works with Hub.",
        "Who works with Hub?",
    }


@pytest.mark.asyncio
async def test_a_hub_shows_its_type_and_its_relations_to_the_nearest_nodes_only():
    graph = _graph(HUB_RELATIONS + 1)

    entities, _ = await _build(graph)

    # Its whole neighbourhood is never read; its type edges are.
    graph.get_neighborhood.assert_awaited_once_with([HUB], depth=1, edge_types=["is_a"])
    first_call = graph.get_edges_between.await_args_list[0].args
    assert first_call[0] == [HUB] and NEAR in first_call[1] and FAR not in first_call[1]
    texts = [edge["text"] for edge in entities[0]["edges"]]
    assert texts[0] == "Hub -- is_a -- company"
    assert "Near works with Hub." in texts
    assert "Who works with Hub?" not in texts
    assert entities[0]["type"] == "company"


@pytest.mark.asyncio
async def test_a_scoped_search_reads_a_hub_toward_the_nearest_nodes_of_its_node_set():
    """Nodes of other node sets can be nearer the question than the hub's only
    neighbour in the wanted one. They are dropped after the read, so they must not
    take its place among the nearest."""
    wanted = {"belongs_to_set": ["wanted"]}
    nodes = {
        HUB: {**NODES[HUB], **wanted},
        NEAR: {**NODES[NEAR], **wanted},
        FAR: {**NODES[FAR], "belongs_to_set": ["other"]},
        KIND: NODES[KIND],
    }

    def hit(node_id):
        return SimpleNamespace(id=node_id, score=0.1, payload={"id": node_id, **nodes[node_id]})

    async def search(collection_name, query_text, **kwargs):
        if collection_name != "Entity_name":
            return []
        # One place among the nearest: the other node set's node is nearer.
        return [hit(NEAR)] if kwargs["node_name"] == ["wanted"] else [hit(FAR)]

    async def between(node_ids, other_ids):
        edges = [
            edge
            for edge in (TO_NEAR, TO_FAR)
            if (edge[0] in node_ids and edge[1] in other_ids)
            or (edge[1] in node_ids and edge[0] in other_ids)
        ]
        ends = {end for edge in edges for end in edge[:2]}
        return [(node_id, nodes[node_id]) for node_id in ends], edges

    graph = _graph(HUB_RELATIONS + 1)
    graph.get_edges_between = AsyncMock(side_effect=between)
    vectors = SimpleNamespace(search=AsyncMock(side_effect=search))

    entities, _ = await build_entities(
        graph,
        [hit(HUB)],
        max_edges_per_entity=10,
        node_name=["wanted"],
        node_name_filter_operator="AND",
        vector_engine=vectors,
        query="Who works with Hub?",
        query_vector=[1.0],
    )

    assert all(
        call.kwargs["node_name"] == ["wanted"] and call.kwargs["node_name_filter_operator"] == "AND"
        for call in vectors.search.await_args_list
    )
    assert "Near works with Hub." in [edge["text"] for edge in entities[0]["edges"]]


@pytest.mark.asyncio
async def test_an_unscoped_search_reads_a_hub_toward_the_nearest_nodes_of_every_node_set():
    vectors = _vectors()

    await build_entities(
        _graph(HUB_RELATIONS + 1),
        [_hit(HUB)],
        max_edges_per_entity=10,
        vector_engine=vectors,
        query="Who works with Hub?",
        query_vector=[1.0],
    )

    assert all(call.kwargs["node_name"] is None for call in vectors.search.await_args_list)


@pytest.mark.parametrize(
    ("facts_reach", "nearest"),
    [
        (None, HUB_NEAREST_NODES_FLOOR),
        (55, HUB_NEAREST_NODES_FLOOR),  # the retriever's defaults: 5 + 5 x 10
        (HUB_NEAREST_NODES_FLOOR // 2, HUB_NEAREST_NODES_FLOOR),
        (HUB_NEAREST_NODES_FLOOR // 2 + 1, HUB_NEAREST_NODES_FLOOR + 2),
        (1_000, 2_000),
    ],
)
def test_a_hub_is_read_to_twice_what_the_search_can_show_and_never_fewer_than_the_floor(
    facts_reach, nearest
):
    assert hub_nearest_nodes(facts_reach) == nearest


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("facts_reach", "nearest"),
    [(None, HUB_NEAREST_NODES_FLOOR), (55, HUB_NEAREST_NODES_FLOOR), (600, 1200)],
)
async def test_the_nearest_nodes_are_asked_for_once_per_scored_collection(facts_reach, nearest):
    vectors = _vectors()
    graph = _graph(HUB_RELATIONS + 1)

    await build_entities(
        graph,
        [_hit(HUB)],
        max_edges_per_entity=10,
        vector_engine=vectors,
        query="Who works with Hub?",
        query_vector=[1.0],
        facts_reach=facts_reach,
    )

    collections = sorted(call.args[0] for call in vectors.search.await_args_list)
    assert collections == sorted(set(entities_module.NODE_VECTOR_COLLECTIONS.values()))
    assert all(call.kwargs["limit"] == nearest for call in vectors.search.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("settings", "nearest"),
    [
        ({}, HUB_NEAREST_NODES_FLOOR),
        ({"entities_top_k": 40, "max_edges_per_entity": 20, "facts_top_k": 30}, 2 * 830),
        ({"entities_top_k": 5, "max_edges_per_entity": 10, "facts_top_k": 500}, 2 * 550),
    ],
)
async def test_the_retriever_reads_a_hub_to_twice_the_answer_it_can_show(
    monkeypatch, settings, nearest
):
    from cognee.modules.retrieval import hybrid_retriever as retriever_module
    from cognee.modules.retrieval.hybrid_retriever import HybridRetriever
    from cognee.modules.retrieval.utils import resolved_context

    vectors = _vectors()
    graph = _graph(HUB_RELATIONS + 1)

    async def hub_hit(*args, **kwargs):
        return [_hit(HUB)]

    monkeypatch.setattr(retriever_module, "search_entities", hub_hit)
    monkeypatch.setattr(resolved_context, "read_user_resolutions", AsyncMock(return_value=[]))
    monkeypatch.setattr(resolved_context, "read_user_explanations", AsyncMock(return_value=[]))
    retriever = HybridRetriever(**settings)
    retriever._unified_engine = SimpleNamespace(
        graph=graph, vector=vectors, has_capability=lambda capability: False
    )

    await retriever._retrieve_entities_and_facts("Who works with Hub?", [1.0], concepts=[])

    assert {call.kwargs["limit"] for call in vectors.search.await_args_list} == {nearest}


def _joining_engine(found=(NEAR,)):
    """A unified engine whose stores can join the graph's edges to the vectors."""
    return SimpleNamespace(
        has_capability=lambda capability: capability is EngineCapability.HYBRID_SEARCH,
        nearest_neighbors=AsyncMock(return_value=list(found)),
    )


@pytest.mark.asyncio
async def test_stores_that_can_join_read_a_hub_toward_its_own_nearest_neighbours():
    graph = _graph(HUB_RELATIONS + 1)
    vectors = _vectors()
    unified = _joining_engine()

    entities, _ = await build_entities(
        graph,
        [_hit(HUB)],
        max_edges_per_entity=10,
        vector_engine=vectors,
        query="Who works with Hub?",
        query_vector=[1.0],
        facts_reach=55,
        unified_engine=unified,
    )

    unified.nearest_neighbors.assert_awaited_once_with(
        [HUB], [1.0], entities_module.NODE_VECTOR_COLLECTIONS, 55
    )
    # The nearest nodes of the whole dataset are not searched for.
    vectors.search.assert_not_awaited()
    graph.get_neighborhood.assert_awaited_once_with([HUB], depth=1, edge_types=["is_a"])
    assert graph.get_edges_between.await_args_list[0].args == ([HUB], [NEAR])
    texts = [edge["text"] for edge in entities[0]["edges"]]
    assert texts[0] == "Hub -- is_a -- company"
    assert texts[1:] == ["Near works with Hub."]


@pytest.mark.asyncio
async def test_the_joint_read_asks_for_the_floor_when_the_fact_candidates_are_not_cut():
    unified = _joining_engine()

    await build_entities(
        _graph(HUB_RELATIONS + 1),
        [_hit(HUB)],
        max_edges_per_entity=10,
        vector_engine=_vectors(),
        query="Who works with Hub?",
        query_vector=[1.0],
        unified_engine=unified,
    )

    assert unified.nearest_neighbors.await_args.args[3] == hub_nearest_nodes(None)


@pytest.mark.asyncio
async def test_a_hub_among_another_hub_s_neighbours_is_not_read_as_a_neighbour():
    graph = _graph(HUB_RELATIONS + 1)

    await build_entities(
        graph,
        [_hit(HUB)],
        max_edges_per_entity=10,
        vector_engine=_vectors(),
        query="Who works with Hub?",
        query_vector=[1.0],
        unified_engine=_joining_engine(found=(HUB, NEAR)),
    )

    assert graph.get_edges_between.await_args_list[0].args == ([HUB], [NEAR])


@pytest.mark.asyncio
async def test_a_scoped_search_keeps_the_nearest_nodes_of_its_node_set_where_stores_can_join():
    vectors = _vectors()
    unified = _joining_engine()

    await build_entities(
        _graph(HUB_RELATIONS + 1),
        [_hit(HUB)],
        max_edges_per_entity=10,
        node_name=["wanted"],
        vector_engine=vectors,
        query="Who works with Hub?",
        query_vector=[1.0],
        unified_engine=unified,
    )

    unified.nearest_neighbors.assert_not_awaited()
    assert vectors.search.await_count == len(set(entities_module.NODE_VECTOR_COLLECTIONS.values()))
    assert all(call.kwargs["node_name"] == ["wanted"] for call in vectors.search.await_args_list)


@pytest.mark.asyncio
async def test_stores_that_cannot_join_keep_the_nearest_nodes_of_the_dataset():
    vectors = _vectors()
    unified = SimpleNamespace(
        has_capability=lambda capability: False, nearest_neighbors=AsyncMock()
    )

    entities, _ = await build_entities(
        _graph(HUB_RELATIONS + 1),
        [_hit(HUB)],
        max_edges_per_entity=10,
        vector_engine=vectors,
        query="Who works with Hub?",
        query_vector=[1.0],
        unified_engine=unified,
    )

    unified.nearest_neighbors.assert_not_awaited()
    assert vectors.search.await_count == len(set(entities_module.NODE_VECTOR_COLLECTIONS.values()))
    assert "Near works with Hub." in [edge["text"] for edge in entities[0]["edges"]]


@pytest.mark.asyncio
async def test_a_failed_joint_read_is_not_replaced_by_the_other_read():
    """The entity is shown without relations, as for any failed neighbourhood read."""
    vectors = _vectors()
    graph = _graph(HUB_RELATIONS + 1)
    unified = _joining_engine()
    unified.nearest_neighbors = AsyncMock(side_effect=RuntimeError("statement timeout"))

    entities, facts = await build_entities(
        graph,
        [_hit(HUB)],
        max_edges_per_entity=10,
        vector_engine=vectors,
        query="Who works with Hub?",
        query_vector=[1.0],
        unified_engine=unified,
    )

    vectors.search.assert_not_awaited()
    graph.get_edges_between.assert_not_awaited()
    assert [entity["id"] for entity in entities] == [HUB]
    assert entities[0]["edges"] == [] and facts == []


@pytest.mark.asyncio
async def test_the_retriever_gives_its_unified_engine_to_the_hub_read(monkeypatch):
    from cognee.modules.retrieval import hybrid_retriever as retriever_module
    from cognee.modules.retrieval.hybrid_retriever import HybridRetriever
    from cognee.modules.retrieval.utils import resolved_context

    async def hub_hit(*args, **kwargs):
        return [_hit(HUB)]

    monkeypatch.setattr(retriever_module, "search_entities", hub_hit)
    monkeypatch.setattr(resolved_context, "read_user_resolutions", AsyncMock(return_value=[]))
    monkeypatch.setattr(resolved_context, "read_user_explanations", AsyncMock(return_value=[]))
    retriever = HybridRetriever()
    unified = _joining_engine()
    unified.graph, unified.vector = _graph(HUB_RELATIONS + 1), _vectors()
    retriever._unified_engine = unified

    await retriever._retrieve_entities_and_facts("Who works with Hub?", [1.0], concepts=[])

    # The retriever's defaults: 5 facts + 5 entities x 10 edges.
    unified.nearest_neighbors.assert_awaited_once_with(
        [HUB], [1.0], entities_module.NODE_VECTOR_COLLECTIONS, 55
    )
