from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cognee.context_global_variables import current_dataset_id
from cognee.modules.retrieval.hybrid.truth import (
    TruthContext,
    build_truth_context,
    load_truth_state_for_ids,
)
from cognee.modules.truth_subspace.models import TruthCentroidPayload

QUERY_VECTOR = [1.0, 0.0, 0.0]


def _engine():
    engine = MagicMock()
    engine.vector = MagicMock()
    engine.vector.has_collection = AsyncMock(return_value=False)
    engine.graph = MagicMock()
    engine.graph.get_node_truth_state = AsyncMock(return_value={"chunk-1": {"truth_epoch": 3}})
    return engine


def _centroid(epoch=3):
    return TruthCentroidPayload(
        dataset_id="dataset-1",
        slot=0,
        count=1,
        truth_epoch=epoch,
        updated_at=123,
        centroid=[1.0, 0.0, 0.0],
    )


async def _build(*, use_truth_weight=True, engine=None):
    return await build_truth_context(
        engine if engine is not None else _engine(),
        QUERY_VECTOR,
        use_truth_weight=use_truth_weight,
    )


@pytest.mark.asyncio
async def test_truth_off_makes_no_engine_calls():
    engine = _engine()

    with patch(
        "cognee.modules.retrieval.hybrid.truth.load_centroids", new_callable=AsyncMock
    ) as load:
        truth = await _build(use_truth_weight=False, engine=engine)

    assert truth == TruthContext()
    load.assert_not_awaited()
    engine.vector.search.assert_not_called()
    engine.graph.get_node_truth_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_dataset_id_returns_empty_context():
    engine = _engine()
    token = current_dataset_id.set(None)
    try:
        with patch(
            "cognee.modules.retrieval.hybrid.truth.load_centroids", new_callable=AsyncMock
        ) as load:
            truth = await _build(engine=engine)
    finally:
        current_dataset_id.reset(token)

    assert truth == TruthContext()
    load.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_centroids_returns_empty_context():
    engine = _engine()
    token = current_dataset_id.set("dataset-1")
    try:
        with patch(
            "cognee.modules.retrieval.hybrid.truth.load_centroids",
            new_callable=AsyncMock,
            return_value=[],
        ) as load:
            truth = await _build(engine=engine)
    finally:
        current_dataset_id.reset(token)

    assert truth == TruthContext()
    load.assert_awaited_once_with(engine.vector, "dataset-1")
    engine.graph.get_node_truth_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_centroids_populate_coords_and_epoch():
    engine = _engine()
    token = current_dataset_id.set("dataset-1")
    try:
        with patch(
            "cognee.modules.retrieval.hybrid.truth.load_centroids",
            new_callable=AsyncMock,
            return_value=[_centroid(epoch=3)],
        ):
            truth = await _build(engine=engine)
            legacy_call_truth = await build_truth_context(
                engine,
                QUERY_VECTOR,
                use_truth_weight=True,
                chunks_top_k=1,
                node_name=["scope"],
                node_name_filter_operator="AND",
            )
    finally:
        current_dataset_id.reset(token)

    assert truth.q_coords == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert truth.current_truth_epoch == 3
    assert truth.truth_state_by_id is None
    assert legacy_call_truth == truth
    engine.vector.search.assert_not_called()
    engine.graph.get_node_truth_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_load_centroids_error_fails_open(caplog):
    engine = _engine()
    token = current_dataset_id.set("dataset-1")
    try:
        with (
            caplog.at_level("DEBUG", logger="HybridRetriever"),
            patch(
                "cognee.modules.retrieval.hybrid.truth.load_centroids",
                new_callable=AsyncMock,
                side_effect=RuntimeError("boom"),
            ),
        ):
            truth = await _build(engine=engine)
    finally:
        current_dataset_id.reset(token)

    assert truth == TruthContext()
    assert "Truth-subspace lookup failed" in caplog.text


@pytest.mark.asyncio
async def test_load_truth_state_for_ids_filters_empty_and_deduplicates():
    engine = _engine()
    engine.graph.get_node_truth_state = AsyncMock(
        return_value={
            "chunk-1": {"truth_epoch": 3},
            "chunk-2": {"truth_epoch": 3},
        }
    )

    state = await load_truth_state_for_ids(
        engine.graph,
        ["chunk-1", "", None, "   ", "chunk-2", "chunk-1"],
    )

    assert state == {
        "chunk-1": {"truth_epoch": 3},
        "chunk-2": {"truth_epoch": 3},
    }
    engine.graph.get_node_truth_state.assert_awaited_once_with(["chunk-1", "chunk-2"])


@pytest.mark.asyncio
async def test_load_truth_state_for_ids_skips_empty_input_or_missing_graph():
    engine = _engine()

    assert await load_truth_state_for_ids(engine.graph, ["", None, "  "]) == {}
    assert await load_truth_state_for_ids(None, ["chunk-1"]) == {}
    engine.graph.get_node_truth_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_load_truth_state_for_ids_error_fails_open(caplog):
    engine = _engine()
    engine.graph.get_node_truth_state = AsyncMock(side_effect=RuntimeError("graph boom"))

    with caplog.at_level("DEBUG", logger="HybridRetriever"):
        state = await load_truth_state_for_ids(engine.graph, ["chunk-1"])

    assert state == {}
    assert "Truth-subspace lookup failed" in caplog.text
