"""Resolution reads are shared within a search, never across searches or datasets."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from cognee.context_global_variables import current_dataset_id
from cognee.modules.engine.utils.generate_edge_object_id import generate_edge_object_id
from cognee.modules.graph.cognee_graph.CogneeGraphElements import Edge, Node
from cognee.modules.graph.models.EdgeType import EdgeType
from cognee.modules.retrieval.graph_completion_context_extension_retriever import (
    GraphCompletionContextExtensionRetriever,
)
from cognee.modules.retrieval.graph_completion_cot_retriever import GraphCompletionCotRetriever
from cognee.modules.retrieval.graph_completion_retriever import GraphCompletionRetriever
from cognee.modules.retrieval.hybrid.context import format_hybrid_context
from cognee.modules.retrieval.hybrid.facts import fact_candidates, select_facts
from cognee.modules.retrieval.hybrid_retriever import HybridRetriever
from cognee.modules.retrieval.utils.resolved_context import (
    attach_fact_explanations,
    read_user_explanations,
    read_user_resolutions,
    user_resolution_scope,
)


@pytest.mark.asyncio
async def test_concurrent_reads_share_one_node_only_query_and_next_search_reads_again():
    graph = SimpleNamespace(get_filtered_graph_data=AsyncMock(return_value=([], [])))
    async with user_resolution_scope():
        results = await asyncio.gather(*(read_user_resolutions(graph) for _ in range(3)))
        assert results == [[], [], []]
        graph.get_filtered_graph_data.assert_awaited_once_with(
            [{"type": ["FactConflict"]}], include_edges=False
        )
    graph.get_filtered_graph_data.return_value = (
        [("decision", {"resolution_source": "user", "selected_fact": "New decision"})],
        [],
    )
    async with user_resolution_scope():
        assert (await read_user_resolutions(graph))[0]["selected_fact"] == "New decision"
    assert graph.get_filtered_graph_data.await_count == 2


@pytest.mark.asyncio
async def test_resolution_cache_does_not_cross_dataset_contexts_or_keep_failed_reads():
    graph = SimpleNamespace(get_filtered_graph_data=AsyncMock(return_value=([], [])))
    async with user_resolution_scope():
        token = current_dataset_id.set(uuid4())
        try:
            await read_user_resolutions(graph)
            current_dataset_id.set(uuid4())
            await read_user_resolutions(graph)
        finally:
            current_dataset_id.reset(token)
    assert graph.get_filtered_graph_data.await_count == 2
    graph.get_filtered_graph_data.side_effect = RuntimeError("offline")
    with pytest.raises(RuntimeError, match="offline"):
        async with user_resolution_scope():
            await read_user_resolutions(graph)
    graph.get_filtered_graph_data.side_effect = None
    async with user_resolution_scope():
        assert await read_user_resolutions(graph) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
async def test_hybrid_completion_reads_once_across_lanes_and_global_context(monkeypatch, batch):
    import cognee.modules.retrieval.hybrid_retriever as module

    chunk = SimpleNamespace(id="chunk", payload={"id": "chunk", "text": "A passage"}, score=0.1)
    vector = SimpleNamespace(
        has_collection=AsyncMock(return_value=False),
        embedding_engine=SimpleNamespace(embed_text=AsyncMock(return_value=[[0.1, 0.2]])),
        search=AsyncMock(
            side_effect=lambda collection, *a, **kw: (
                [chunk] if collection == "DocumentChunk_text" else []
            )
        ),
    )
    graph = SimpleNamespace(
        get_filtered_graph_data=AsyncMock(return_value=([], [])),
        get_neighborhood=AsyncMock(return_value=([], [])),
        is_empty=AsyncMock(return_value=False),
    )
    monkeypatch.setattr(
        module,
        "get_unified_engine",
        AsyncMock(return_value=SimpleNamespace(graph=graph, vector=vector)),
    )
    monkeypatch.setattr(module, "load_root_text", AsyncMock(return_value="Root summary"))
    monkeypatch.setattr(module, "search_top_global_context_summaries", AsyncMock(return_value=[]))
    retriever = HybridRetriever(text_summaries_top_k=0, include_global_context_index=True)
    monkeypatch.setattr(retriever, "_use_session_cache", lambda: False)
    monkeypatch.setattr(
        retriever, "get_completion_from_context", AsyncMock(return_value=["answer"])
    )
    kwargs = {"query_batch": ["first", "second"]} if batch else {"query": "first"}
    await retriever.get_completion(**kwargs)
    assert graph.get_filtered_graph_data.await_count == 1
    await retriever.get_completion(**kwargs)
    assert graph.get_filtered_graph_data.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "retriever_type", [GraphCompletionCotRetriever, GraphCompletionContextExtensionRetriever]
)
async def test_followup_rounds_share_one_resolution_read(monkeypatch, retriever_type):
    import importlib

    graph = SimpleNamespace(get_filtered_graph_data=AsyncMock(return_value=([], [])))
    retriever = (
        retriever_type(max_iter=2)
        if retriever_type is GraphCompletionCotRetriever
        else retriever_type(context_extension_rounds=2)
    )
    retriever._unified_engine = SimpleNamespace(graph=graph)
    monkeypatch.setattr(retriever, "_use_session_cache", lambda: False)
    calls = 0

    async def triplets(*args, **kwargs):
        nonlocal calls
        calls += 1
        return [
            Edge(Node("subject"), Node(f"value-{calls}"), attributes={"edge_text": f"fact-{calls}"})
        ]

    monkeypatch.setattr(retriever, "get_triplets", AsyncMock(side_effect=triplets))
    if retriever_type is GraphCompletionCotRetriever:
        monkeypatch.setattr(retriever, "_generate_completions", AsyncMock())
        monkeypatch.setattr(retriever, "_run_cot_round", AsyncMock(return_value=["followup"]))
    else:
        module = importlib.import_module(retriever_type.__module__)
        monkeypatch.setattr(
            module, "generate_completion_batch", AsyncMock(return_value=["followup"])
        )
    await retriever.get_retrieved_objects(query="question")
    assert calls == 3
    assert graph.get_filtered_graph_data.await_count == 1


@pytest.mark.asyncio
async def test_a_choice_and_an_explanation_are_read_apart_from_one_scan():
    choice = {"resolution_source": "user", "selected_fact": "Alice is CEO", "kept_fact_ids": []}
    # Neo4j hands a list property back as JSON text under the `_json` alias.
    explanation = {"resolution_source": "user", "text": "Both held", "kept_fact_ids_json": '["f1"]'}
    review = {"resolution_source": "review", "text": "Bob followed Alice"}
    graph = SimpleNamespace(
        get_filtered_graph_data=AsyncMock(
            return_value=([("a", choice), ("b", explanation), ("c", review)], [])
        )
    )
    async with user_resolution_scope():
        resolutions = await read_user_resolutions(graph)
        explanations = await read_user_explanations(graph)
    assert [item["id"] for item in resolutions] == ["a"]
    assert [item["id"] for item in explanations] == ["b"]
    assert explanations[0]["kept_fact_ids"] == ["f1"]
    graph.get_filtered_graph_data.assert_awaited_once()


def _covered_edge():
    return Edge(
        Node("subject"),
        Node("value"),
        attributes={
            "edge_object_id": "f1",
            "edge_text": "The check passed",
            "relationship_name": "r",
        },
    )


@pytest.mark.asyncio
async def test_a_failed_explanation_read_fails_the_context_as_a_failed_choice_read_does():
    graph = SimpleNamespace(get_filtered_graph_data=AsyncMock(side_effect=RuntimeError("offline")))
    retriever = GraphCompletionRetriever()
    retriever._unified_engine = SimpleNamespace(graph=graph)
    with pytest.raises(RuntimeError, match="offline"):
        await retriever.resolve_edges_to_text([_covered_edge()])


@pytest.mark.asyncio
async def test_a_failed_chunk_conflict_read_still_states_the_explanation(monkeypatch):
    import cognee.modules.retrieval.graph_completion_retriever as module

    explanation = {"resolution_source": "user", "text": "Both held", "kept_fact_ids": ["f1"]}
    graph = SimpleNamespace(
        get_filtered_graph_data=AsyncMock(return_value=([("b", explanation)], []))
    )
    monkeypatch.setattr(module, "_document_chunk_ids", lambda edges: ["chunk"])
    monkeypatch.setattr(
        module, "get_chunk_conflicts", AsyncMock(side_effect=RuntimeError("chunks offline"))
    )
    retriever = GraphCompletionRetriever()
    retriever._unified_engine = SimpleNamespace(graph=graph)
    rendered = await retriever.resolve_edges_to_text([_covered_edge()])
    assert rendered.endswith("## Fact conflicts\n- Both held")


@pytest.mark.asyncio
async def test_edges_of_another_shape_are_not_read_when_the_dataset_has_no_explanation():
    """A subclass may render shapes other than a flat list of ``Edge``; with nothing to
    match, the explanation block leaves them alone and the search answers."""

    class GroupedEdges(GraphCompletionRetriever):
        async def render_edges(self, retrieved_edges):
            return "rendered groups"

    graph = SimpleNamespace(get_filtered_graph_data=AsyncMock(return_value=([], [])))
    retriever = GroupedEdges()
    retriever._unified_engine = SimpleNamespace(graph=graph)
    assert await retriever.resolve_edges_to_text([["not", "an", "edge"]]) == "rendered groups"


def _bullet(text, **ids):
    return {"edge_type_id": str(EdgeType.id_for(text)), "text": text, **ids}


def test_a_fact_bullet_carries_the_explanation_of_the_fact_it_is():
    """The claim and its explanation reach the context when no entity or chunk was retrieved."""
    failed, passed = "Pull request check failed", "Pull request check passed"
    explanation = "Explained by user: the check failed first and passed later"
    covering = {"text": explanation, "kept_fact_ids": ["f1"]}
    bullets = [_bullet(failed, edge_object_id="f1"), _bullet(passed, edge_object_id="f2")]
    attached = attach_fact_explanations(bullets, [covering])
    assert "conflicts" not in bullets[0]  # The retrieved bullet is not changed in place.
    facts = select_facts(fact_candidates(attached), set(), 5)
    assert [fact.get("conflicts") for fact in facts] == [[explanation], None]
    context = format_hybrid_context("", {"facts": facts})
    assert f"- {failed}" in context and f"- {passed}" in context
    assert context.endswith(f"## Fact conflicts\n- {explanation}")
    assert context.count(explanation) == 1


def test_a_fact_sharing_only_its_text_with_a_covered_fact_carries_no_explanation():
    """Facts with no text of their own share their relationship name; the match is by fact."""
    covered = _bullet("works_at", edge_object_id="f1")
    other = _bullet("works_at", edge_object_id="f2")
    covering = {"text": "Both held", "kept_fact_ids": ["f1"]}
    assert attach_fact_explanations([other, covered], [covering]) == [
        other,
        {**covered, "conflicts": ["Both held"]},
    ]


def test_a_fact_the_graph_stamped_no_id_on_is_matched_by_the_id_made_from_its_ends():
    source, target = str(uuid4()), str(uuid4())
    fact_id = str(generate_edge_object_id(source, target, "has_result"))
    bullet = _bullet(
        "Pull request check failed",
        edge_object_id=None,
        source_id=source,
        target_id=target,
        relationship="has_result",
    )
    covering = {"text": "Both held", "kept_fact_ids": [fact_id]}
    assert attach_fact_explanations([bullet], [covering])[0]["conflicts"] == ["Both held"]


@pytest.mark.asyncio
async def test_hybrid_retrieval_hands_the_stored_explanation_to_a_fact_hit_nothing_else_retrieved(
    monkeypatch,
):
    """The retriever itself reads the stored explanations and joins them to the facts.

    No entity, chunk or conflict was retrieved beside it: one covered claim is the only fact
    bullet of the neighbourhood. The helpers are tested apart; this pins that the retriever
    calls them.
    """
    import cognee.modules.retrieval.hybrid_retriever as module

    claim = "Pull request check failed"
    explanation = {
        "resolution_source": "user",
        "text": "Explained by user: the check failed first and passed later",
        "kept_fact_ids": ["f1"],
    }
    graph = SimpleNamespace(
        get_filtered_graph_data=AsyncMock(return_value=([("c1", explanation)], []))
    )
    bullet = {"edge_type_id": str(EdgeType.id_for(claim)), "edge_object_id": "f1", "text": claim}
    monkeypatch.setattr(module, "search_entities", AsyncMock(return_value=[]))
    monkeypatch.setattr(module, "build_entities", AsyncMock(return_value=([], [bullet])))
    retriever = HybridRetriever()
    retriever._unified_engine = SimpleNamespace(graph=graph, vector=SimpleNamespace())

    entities, candidates = await retriever._retrieve_entities_and_facts(
        "did the check pass", [0.1], concepts=[]
    )

    assert entities == []
    facts = select_facts(candidates.facts, set(), 5)
    context = format_hybrid_context("", {"facts": facts})
    assert f"- {claim}" in context
    assert context.endswith(f"## Fact conflicts\n- {explanation['text']}")
