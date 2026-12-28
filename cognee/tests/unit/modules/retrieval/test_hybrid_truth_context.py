from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cognee.context_global_variables import current_dataset_id
from cognee.modules.retrieval.hybrid.chunks import retrieve_hybrid_chunks
from cognee.modules.retrieval.hybrid.truth import TruthContext
from cognee.modules.retrieval.hybrid_retriever import HybridRetriever
from cognee.modules.truth_subspace.models import TruthCentroidPayload


def _result(result_id="chunk-1", payload=None, score=0.1):
    scored_result = MagicMock()
    scored_result.id = result_id
    scored_result.score = score
    scored_result.payload = payload or {"id": result_id, "text": result_id}
    return scored_result


def _centroid(epoch=3):
    return TruthCentroidPayload(
        dataset_id="dataset-1",
        slot=0,
        count=1,
        truth_epoch=epoch,
        updated_at=123,
        centroid=[1.0, 0.0, 0.0],
    )


def _unified_engine():
    engine = MagicMock()
    engine.vector = MagicMock()
    engine.vector.has_collection = AsyncMock(return_value=False)
    engine.vector.embedding_engine.embed_text = AsyncMock(return_value=[[1.0, 0.0, 0.0]])
    engine.vector.search = AsyncMock(return_value=[_result()])
    engine.vector.retrieve = AsyncMock(return_value=[])
    engine.graph = MagicMock()
    engine.graph.is_empty = AsyncMock(return_value=False)
    engine.graph.get_neighborhood = AsyncMock(return_value=([], []))
    engine.graph.get_filtered_graph_data = AsyncMock(return_value=([], []))
    engine.graph.get_node_truth_state = AsyncMock(
        return_value={"chunk-1": {"truth_alignment": [1.0], "truth_epoch": 3}}
    )
    return engine


@pytest.mark.asyncio
async def test_truth_context_loads_exact_centroid_slots_for_current_dataset():
    retriever = HybridRetriever(chunks_top_k=1, use_truth_weight=True)
    engine = _unified_engine()
    centroid_loader = AsyncMock(return_value=[_centroid()])
    token = current_dataset_id.set("dataset-1")

    try:
        with (
            patch(
                "cognee.modules.retrieval.hybrid_retriever.get_unified_engine",
                new_callable=AsyncMock,
                return_value=engine,
            ),
            patch(
                "cognee.modules.retrieval.hybrid.truth.load_centroids",
                centroid_loader,
            ),
            patch(
                "cognee.modules.retrieval.hybrid_retriever.load_preference_weights",
                new_callable=AsyncMock,
                return_value={},
            ),
        ):
            retrieved = await retriever.get_retrieved_objects(query="q")
    finally:
        current_dataset_id.reset(token)

    centroid_loader.assert_awaited_once_with(engine.vector, "dataset-1")
    engine.graph.get_node_truth_state.assert_awaited_once_with(["chunk-1"])
    doc_chunk_searches = [
        call
        for call in engine.vector.search.await_args_list
        if call.args[0] == "DocumentChunk_text"
    ]
    assert len(doc_chunk_searches) == 1
    assert retrieved["chunks"][0].id == "chunk-1"


@pytest.mark.asyncio
async def test_retriever_threads_truth_context_into_chunk_lane():
    retriever = HybridRetriever(use_truth_weight=True)
    engine = _unified_engine()
    truth = TruthContext(
        q_coords=[1.0],
        truth_state_by_id={"chunk-1": {"truth_epoch": 3}},
        current_truth_epoch=3,
    )

    with (
        patch(
            "cognee.modules.retrieval.hybrid_retriever.get_unified_engine",
            new_callable=AsyncMock,
            return_value=engine,
        ),
        patch(
            "cognee.modules.retrieval.hybrid_retriever.build_truth_context",
            new_callable=AsyncMock,
            return_value=truth,
        ) as build,
        patch(
            "cognee.modules.retrieval.hybrid_retriever.retrieve_hybrid_chunks",
            new_callable=AsyncMock,
            return_value={"chunks": [], "chunk_summaries": {}},
        ) as retrieve_chunks,
    ):
        await retriever.get_retrieved_objects(query="q")

    build.assert_awaited_once()
    assert retrieve_chunks.await_args.kwargs["q_coords"] == truth.q_coords
    assert retrieve_chunks.await_args.kwargs["truth_state_by_id"] == truth.truth_state_by_id
    assert retrieve_chunks.await_args.kwargs["current_truth_epoch"] == truth.current_truth_epoch
    assert retrieve_chunks.await_args.kwargs["graph_engine"] is engine.graph


@pytest.mark.asyncio
async def test_summary_surfaced_chunk_outside_vector_window_receives_truth_reranking():
    retriever = HybridRetriever(
        chunks_top_k=1,
        use_importance_weight=False,
        use_truth_weight=True,
    )
    engine = _unified_engine()

    async def fake_search(collection_name, *_args, **_kwargs):
        if collection_name == "DocumentChunk_text":
            return [_result("vec-0", score=0.1), _result("vec-1", score=0.2)]
        if collection_name == "TextSummary_text":
            return [
                _result(
                    "sum-1",
                    payload={
                        "id": "sum-1",
                        "source_chunk_id": "summary-only-chunk",
                        "text": "summary for non-vector chunk",
                    },
                    score=0.05,
                )
            ]
        return []

    async def fake_retrieve(collection_name, ids):
        if collection_name == "DocumentChunk_text" and ids == ["summary-only-chunk"]:
            return [_result("summary-only-chunk")]
        return []

    truth_db = {
        "vec-0": {"truth_alignment": [0.6], "truth_epoch": 3},
        "vec-1": {"truth_alignment": [0.0], "truth_epoch": 3},
        "summary-only-chunk": {"truth_alignment": [1.0], "truth_epoch": 3},
    }
    engine.vector.search = AsyncMock(side_effect=fake_search)
    engine.vector.retrieve = AsyncMock(side_effect=fake_retrieve)
    engine.graph.get_node_truth_state = AsyncMock(
        side_effect=lambda ids: {chunk_id: truth_db[chunk_id] for chunk_id in ids}
    )

    token = current_dataset_id.set("dataset-1")
    try:
        with (
            patch(
                "cognee.modules.retrieval.hybrid_retriever.get_unified_engine",
                new_callable=AsyncMock,
                return_value=engine,
            ),
            patch(
                "cognee.modules.retrieval.hybrid.truth.load_centroids",
                new_callable=AsyncMock,
                return_value=[_centroid()],
            ),
            patch(
                "cognee.modules.retrieval.hybrid_retriever.load_preference_weights",
                new_callable=AsyncMock,
                return_value={},
            ),
        ):
            retrieved = await retriever.get_retrieved_objects(query="q")
    finally:
        current_dataset_id.reset(token)

    engine.graph.get_node_truth_state.assert_awaited_once_with(
        ["vec-0", "vec-1", "summary-only-chunk"]
    )
    doc_chunk_searches = [
        call
        for call in engine.vector.search.await_args_list
        if call.args[0] == "DocumentChunk_text"
    ]
    assert len(doc_chunk_searches) == 1
    assert [chunk.id for chunk in retrieved["chunks"]] == ["summary-only-chunk"]


@pytest.mark.asyncio
async def test_dlt_row_chunk_receives_truth_reranking():
    retriever = HybridRetriever(
        chunks_top_k=1,
        use_importance_weight=False,
        use_truth_weight=True,
    )
    engine = _unified_engine()
    engine.vector.has_collection = AsyncMock(
        side_effect=lambda collection_name: collection_name == "DltRow_text"
    )

    async def fake_search(collection_name, *_args, **_kwargs):
        if collection_name == "DocumentChunk_text":
            return [_result("doc-chunk", score=0.1)]
        if collection_name == "DltRow_text":
            return [
                _result(
                    "dlt-row",
                    payload={"id": "dlt-row", "text": "dlt row", "type": "DltRow"},
                    score=0.2,
                )
            ]
        return []

    truth_db = {
        "doc-chunk": {"truth_alignment": [0.6], "truth_epoch": 3},
        "dlt-row": {"truth_alignment": [1.0], "truth_epoch": 3},
    }
    engine.vector.search = AsyncMock(side_effect=fake_search)
    engine.graph.get_node_truth_state = AsyncMock(
        side_effect=lambda ids: {chunk_id: truth_db[chunk_id] for chunk_id in ids}
    )

    token = current_dataset_id.set("dataset-1")
    try:
        with (
            patch(
                "cognee.modules.retrieval.hybrid_retriever.get_unified_engine",
                new_callable=AsyncMock,
                return_value=engine,
            ),
            patch(
                "cognee.modules.retrieval.hybrid.truth.load_centroids",
                new_callable=AsyncMock,
                return_value=[_centroid()],
            ),
            patch(
                "cognee.modules.retrieval.hybrid_retriever.load_preference_weights",
                new_callable=AsyncMock,
                return_value={},
            ),
        ):
            retrieved = await retriever.get_retrieved_objects(query="q")
    finally:
        current_dataset_id.reset(token)

    engine.graph.get_node_truth_state.assert_awaited_once_with(["doc-chunk", "dlt-row"])
    assert [chunk.id for chunk in retrieved["chunks"]] == ["dlt-row"]


@pytest.mark.asyncio
async def test_explicit_truth_state_by_id_skips_graph_lookup():
    engine = _unified_engine()

    async def fake_search(collection_name, *_args, **_kwargs):
        if collection_name == "DocumentChunk_text":
            return [_result("chunk-a", score=0.1), _result("chunk-b", score=0.2)]
        return []

    engine.vector.search = AsyncMock(side_effect=fake_search)

    result = await retrieve_hybrid_chunks(
        vector_engine=engine.vector,
        query="q",
        chunks_top_k=2,
        text_summaries_top_k=0,
        node_name=None,
        node_name_filter_operator="OR",
        use_importance_weight=False,
        query_vector=[1.0, 0.0, 0.0],
        use_truth_weight=True,
        q_coords=[1.0],
        truth_state_by_id={
            "chunk-a": {"truth_alignment": [0.0], "truth_epoch": 3},
            "chunk-b": {"truth_alignment": [1.0], "truth_epoch": 3},
        },
        current_truth_epoch=3,
        graph_engine=engine.graph,
    )

    engine.graph.get_node_truth_state.assert_not_awaited()
    assert [chunk.id for chunk in result["chunks"]] == ["chunk-b", "chunk-a"]


@pytest.mark.asyncio
async def test_truth_state_lookup_failure_fails_open_to_baseline_ranking(caplog):
    retriever = HybridRetriever(
        chunks_top_k=2,
        use_importance_weight=False,
        use_truth_weight=True,
    )
    engine = _unified_engine()

    async def fake_search(collection_name, *_args, **_kwargs):
        if collection_name == "DocumentChunk_text":
            return [_result("chunk-a", score=0.1), _result("chunk-b", score=0.2)]
        return []

    engine.vector.search = AsyncMock(side_effect=fake_search)
    engine.graph.get_node_truth_state = AsyncMock(side_effect=RuntimeError("graph offline"))

    token = current_dataset_id.set("dataset-1")
    try:
        with (
            caplog.at_level("DEBUG", logger="HybridRetriever"),
            patch(
                "cognee.modules.retrieval.hybrid_retriever.get_unified_engine",
                new_callable=AsyncMock,
                return_value=engine,
            ),
            patch(
                "cognee.modules.retrieval.hybrid.truth.load_centroids",
                new_callable=AsyncMock,
                return_value=[_centroid()],
            ),
            patch(
                "cognee.modules.retrieval.hybrid_retriever.load_preference_weights",
                new_callable=AsyncMock,
                return_value={},
            ),
        ):
            retrieved = await retriever.get_retrieved_objects(query="q")
    finally:
        current_dataset_id.reset(token)

    assert [chunk.id for chunk in retrieved["chunks"]] == ["chunk-a", "chunk-b"]
    assert "Truth-subspace lookup failed" in caplog.text
