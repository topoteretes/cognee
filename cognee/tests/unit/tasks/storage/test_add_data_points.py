import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from cognee.infrastructure.engine import DataPoint
from cognee.modules.chunking.models.DocumentChunk import DocumentChunk
from cognee.modules.data.processing.document_types.Document import Document
from cognee.modules.graph.utils import ensure_default_edge_properties
from cognee.modules.pipelines.models import PipelineContext
from cognee.tasks.storage.add_data_points import (
    InvalidDataPointsInAddDataPointsError,
    add_data_points,
)

adp_module = sys.modules["cognee.tasks.storage.add_data_points"]


class SimplePoint(DataPoint):
    text: str
    metadata: dict = {"index_fields": ["text"]}


class NamedPoint(DataPoint):
    name: str
    metadata: dict = {"index_fields": ["name"]}


class TitledPoint(DataPoint):
    title: str
    metadata: dict = {"index_fields": ["title"]}


class IndexedNonNamePoint(DataPoint):
    """`name` is present, but `index_fields` points to a different field."""

    name: str
    handle: str
    metadata: dict = {"index_fields": ["handle"]}


class OnlyNamePoint(DataPoint):
    """Has `name` but no `index_fields` declared."""

    name: str


class UnlabelablePoint(DataPoint):
    """Has neither `name` nor `index_fields` — the misuse case."""

    payload: str


def _make_unified_mock():
    """Create a mock UnifiedStoreEngine with graph and vector properties."""
    graph_engine = AsyncMock()
    vector_engine = MagicMock()
    unified = AsyncMock()
    unified.graph = graph_engine
    unified.vector = vector_engine
    unified.has_capability = MagicMock(return_value=False)
    # Default-stack backend is not graph-provenance (until Part 1): a non-empty/
    # unmarked graph keeps add_data_points on the relational-ledger path.
    graph_engine.is_empty = AsyncMock(return_value=False)
    graph_engine.get_graph_metadata = AsyncMock(return_value={})
    return unified, graph_engine, vector_engine


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_input", [None, ["not_datapoint"]])
async def test_add_data_points_validates_inputs(bad_input):
    with pytest.raises(InvalidDataPointsInAddDataPointsError):
        await add_data_points(bad_input)


@pytest.mark.asyncio
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
async def test_add_data_points_indexes_nodes_and_edges(
    mock_get_graph, mock_dedup, mock_get_unified, mock_index_nodes
):
    dp1 = SimplePoint(text="first")
    dp2 = SimplePoint(text="second")

    edge1 = (str(dp1.id), str(dp2.id), "related_to", {"edge_text": "connects"})
    custom_edges = [(str(dp2.id), str(dp1.id), "custom_edge", {})]

    mock_get_graph.side_effect = [([dp1], [edge1]), ([dp2], [])]
    mock_dedup.side_effect = lambda n, e: (n, e)
    unified, graph_engine, _vector_engine = _make_unified_mock()
    mock_get_unified.return_value = unified

    result = await add_data_points([dp1, dp2], custom_edges=custom_edges)

    assert result == [dp1, dp2]
    graph_engine.add_nodes.assert_awaited_once()
    mock_index_nodes.assert_awaited_once()
    assert graph_engine.add_edges.await_count == 2
    expected_main_edges = ensure_default_edge_properties([edge1], nodes=[dp1, dp2])
    expected_custom_edges = ensure_default_edge_properties(custom_edges, nodes=[dp1, dp2])
    first_call_edges = graph_engine.add_edges.await_args_list[0].args[0]
    assert expected_main_edges[0] in first_call_edges
    assert expected_custom_edges[0] not in first_call_edges, (
        "custom edges are written in their own call, not the main-edge batch"
    )
    assert graph_engine.add_edges.await_args_list[1].args[0] == expected_custom_edges
    # Edges are not embedded: only the nodes are handed to the vector store.
    assert mock_index_nodes.await_args.args[0] == [dp1, dp2]


@pytest.mark.asyncio
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
async def test_a_failed_graph_write_indexes_no_vectors(
    mock_get_graph, mock_dedup, mock_get_unified, mock_index_nodes
):
    """A vector point whose graph write failed is unreachable, and searchable.

    It carries no source ref, so neither rollback nor delete can ever find it,
    while CHUNKS retrieval reads the vector collection directly and returns
    it — content from a failed run, served to users. Writing the graph first
    makes the failure leave nothing behind; the opposite order (a graph
    artifact with no vector) keeps its ref and heals.
    """
    dp1 = SimplePoint(text="first")
    mock_get_graph.side_effect = [([dp1], [])]
    mock_dedup.side_effect = lambda n, e: (n, e)
    unified, graph_engine, _vector_engine = _make_unified_mock()
    mock_get_unified.return_value = unified
    graph_engine.add_nodes.side_effect = RuntimeError("graph is down")

    with pytest.raises(RuntimeError):
        await add_data_points([dp1])

    mock_index_nodes.assert_not_awaited()


@pytest.mark.asyncio
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
async def test_node_vectors_are_written_while_the_edge_graph_rows_are(
    mock_get_graph, mock_dedup, mock_get_unified, mock_index_nodes
):
    """Each store's vectors follow its graph rows, and the two kinds overlap: the edge
    graph rows are written while the node vectors are still in flight."""
    import asyncio

    dp1 = SimplePoint(text="first")
    dp2 = SimplePoint(text="second")
    edge1 = (str(dp1.id), str(dp2.id), "related_to", {"edge_text": "connects"})
    mock_get_graph.side_effect = [([dp1], [edge1]), ([dp2], [])]
    mock_dedup.side_effect = lambda n, e: (n, e)
    unified, graph_engine, _vector_engine = _make_unified_mock()
    mock_get_unified.return_value = unified

    order = []
    edges_written = asyncio.Event()

    async def _add_nodes(*_args, **_kwargs):
        order.append("graph_add_nodes")

    async def _add_edges(*_args, **_kwargs):
        order.append("graph_add_edges")
        edges_written.set()

    async def _index_nodes(*_args, **_kwargs):
        order.append("index_nodes:start")
        # Returns only once the edge rows went in: they must not wait for this.
        await asyncio.wait_for(edges_written.wait(), timeout=5)
        order.append("index_nodes:end")

    graph_engine.add_nodes.side_effect = _add_nodes
    graph_engine.add_edges.side_effect = _add_edges
    mock_index_nodes.side_effect = _index_nodes

    await add_data_points([dp1, dp2])

    assert order.index("graph_add_nodes") < order.index("index_nodes:start")
    assert order.index("graph_add_edges") < order.index("index_nodes:end")


@pytest.mark.asyncio
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
async def test_a_failed_node_indexing_lets_the_edge_writes_finish_before_raising(
    mock_get_graph, mock_dedup, mock_get_unified, mock_index_nodes
):
    """The error is raised only once the concurrent edge half has finished, so nothing
    is still writing after add_data_points has reported failure."""
    dp1 = SimplePoint(text="first")
    dp2 = SimplePoint(text="second")
    edge1 = (str(dp1.id), str(dp2.id), "related_to", {"edge_text": "connects"})
    mock_get_graph.side_effect = [([dp1], [edge1]), ([dp2], [])]
    mock_dedup.side_effect = lambda n, e: (n, e)
    unified, graph_engine, _vector_engine = _make_unified_mock()
    mock_get_unified.return_value = unified
    mock_index_nodes.side_effect = RuntimeError("vector store down")

    with pytest.raises(RuntimeError, match="vector store down"):
        await add_data_points([dp1, dp2])

    graph_engine.add_edges.assert_awaited_once()


@pytest.mark.asyncio
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
async def test_a_failed_edge_graph_write_still_finishes_the_node_vectors(
    mock_get_graph, mock_dedup, mock_get_unified, mock_index_nodes
):
    dp1 = SimplePoint(text="first")
    dp2 = SimplePoint(text="second")
    edge1 = (str(dp1.id), str(dp2.id), "related_to", {"edge_text": "connects"})
    mock_get_graph.side_effect = [([dp1], [edge1]), ([dp2], [])]
    mock_dedup.side_effect = lambda n, e: (n, e)
    unified, graph_engine, _vector_engine = _make_unified_mock()
    mock_get_unified.return_value = unified
    graph_engine.add_edges.side_effect = RuntimeError("graph is down")

    with pytest.raises(RuntimeError, match="graph is down"):
        await add_data_points([dp1, dp2])

    mock_index_nodes.assert_awaited_once()  # the node half still ran to its end


@pytest.mark.asyncio
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
async def test_add_data_points_with_empty_list(
    mock_get_graph, mock_dedup, mock_get_unified, mock_index_nodes
):
    mock_dedup.side_effect = lambda n, e: (n, e)
    unified, graph_engine, _vector_engine = _make_unified_mock()
    mock_get_unified.return_value = unified

    result = await add_data_points([])

    assert result == []
    mock_get_graph.assert_not_called()
    graph_engine.add_nodes.assert_not_awaited()  # nothing to write, no empty call


@pytest.mark.asyncio
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
async def test_add_data_points_with_single_datapoint(
    mock_get_graph, mock_dedup, mock_get_unified, mock_index_nodes
):
    dp = SimplePoint(text="single")
    mock_get_graph.side_effect = [([dp], [])]
    mock_dedup.side_effect = lambda n, e: (n, e)
    unified, _graph_engine, _vector_engine = _make_unified_mock()
    mock_get_unified.return_value = unified

    result = await add_data_points([dp])

    assert result == [dp]
    mock_get_graph.assert_called_once()
    mock_index_nodes.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "replace_nodes, expected",
    [
        # Graph adapters outside this repository may not take ``replace``, so an
        # ordinary write must not pass it at all.
        pytest.param(False, {}, id="default"),
        pytest.param(True, {"replace": True}, id="replace"),
    ],
)
@pytest.mark.parametrize("ownership", [False, True], ids=["one-call", "per-row"])
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
async def test_replace_nodes_reaches_add_nodes_only_when_set(
    mock_get_graph,
    mock_dedup,
    mock_get_unified,
    mock_index_nodes,
    ownership,
    replace_nodes,
    expected,
):
    dp = SimplePoint(text="node")
    mock_get_graph.side_effect = [([dp], [])]
    mock_dedup.side_effect = lambda n, e: (n, e)
    unified, graph_engine, _vector_engine = _make_unified_mock()
    graph_engine.supports_per_row_source_refs = ownership
    mock_get_unified.return_value = unified
    # A provenance-marked graph whose batch has chunk owners takes the per-row write.
    chunk_owners = SimpleNamespace(has_chunks=True, node_owners={}, edge_owners={})

    with (
        patch.object(adp_module, "mark_graph_provenance_if_empty", AsyncMock(return_value=True)),
        patch.object(
            adp_module,
            "collect_chunk_ownership",
            AsyncMock(
                return_value=chunk_owners if ownership else SimpleNamespace(has_chunks=False)
            ),
        ),
        patch.object(adp_module, "capture_graph_provenance", AsyncMock()),
        patch.object(adp_module, "record_provenance_at_storage", AsyncMock()),
    ):
        await add_data_points([dp], ctx=_provenance_ctx(), replace_nodes=replace_nodes)

    graph_engine.add_nodes.assert_awaited_once()
    call = graph_engine.add_nodes.await_args
    assert isinstance(call.kwargs["source_ref_key"], dict) is ownership
    assert {key: call.kwargs[key] for key in call.kwargs if key == "replace"} == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "replace_nodes, expected",
    [pytest.param(False, {}, id="default"), pytest.param(True, {"replace": True}, id="replace")],
)
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
async def test_replace_nodes_reaches_the_hybrid_write_of_already_indexed_nodes(
    mock_get_graph,
    mock_dedup,
    mock_get_unified,
    mock_index_nodes,
    replace_nodes,
    expected,
):
    from cognee.infrastructure.databases.unified.capabilities import EngineCapability

    dp = SimplePoint(text="indexed")
    mock_get_graph.side_effect = [([dp], [])]
    mock_dedup.side_effect = lambda n, e: (n, e)
    unified, graph_engine, _vector_engine = _make_unified_mock()
    unified.has_capability = MagicMock(side_effect=lambda cap: cap == EngineCapability.HYBRID_WRITE)
    mock_get_unified.return_value = unified

    ctx = PipelineContext(extras={adp_module.SEARCH_INDEXED_IDS: {str(dp.id)}})

    await add_data_points([dp], ctx=ctx, replace_nodes=replace_nodes)

    graph_engine.add_nodes.assert_awaited_once()
    call = graph_engine.add_nodes.await_args
    assert {key: call.kwargs[key] for key in call.kwargs if key == "replace"} == expected


class _AsyncCM:
    """Minimal async context manager yielding a fixed session."""

    def __init__(self, session):
        self._session = session

    async def __aenter__(self):
        return self._session

    async def __aexit__(self, *_args):
        return False


def _provenance_ctx():
    user = SimpleNamespace(id=uuid4(), tenant_id=uuid4())
    dataset = SimpleNamespace(id=uuid4())
    data_item = SimpleNamespace(id=uuid4())
    return PipelineContext(
        user=user,
        dataset=dataset,
        data_item=data_item,
        pipeline_run_id=uuid4(),
    )


@pytest.mark.asyncio
@patch.object(adp_module, "upsert_edges")
@patch.object(adp_module, "upsert_nodes")
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
async def test_add_data_points_graph_provenance_folds_provenance_and_skips_ledger(
    mock_get_graph,
    mock_dedup,
    mock_get_unified,
    mock_index_nodes,
    mock_upsert_nodes,
    mock_upsert_edges,
):
    from cognee.infrastructure.databases.provenance import (
        GRAPH_DELETE_MODE_GRAPH_PROVENANCE,
        GRAPH_DELETE_MODE_KEY,
        GRAPH_PROVENANCE_VERSION,
        GRAPH_PROVENANCE_VERSION_KEY,
        make_source_ref_key,
    )

    dp1 = SimplePoint(text="first")
    dp2 = SimplePoint(text="second")
    edge1 = (str(dp1.id), str(dp2.id), "related_to", {"edge_text": "connects"})
    custom_edges = [(str(dp2.id), str(dp1.id), "custom_edge", {})]

    mock_get_graph.side_effect = [([dp1], [edge1]), ([dp2], [])]
    mock_dedup.side_effect = lambda n, e: (n, e)

    unified, graph_engine, _vector_engine = _make_unified_mock()
    # Marked graph-provenance: stores_provenance_in_graph -> True (both marker fields).
    graph_engine.get_graph_metadata = AsyncMock(
        return_value={
            GRAPH_DELETE_MODE_KEY: GRAPH_DELETE_MODE_GRAPH_PROVENANCE,
            GRAPH_PROVENANCE_VERSION_KEY: GRAPH_PROVENANCE_VERSION,
        }
    )
    mock_get_unified.return_value = unified

    ctx = _provenance_ctx()
    await add_data_points([dp1, dp2], custom_edges=custom_edges, ctx=ctx)

    # Ledger is skipped entirely on a graph-provenance graph.
    mock_upsert_nodes.assert_not_called()
    mock_upsert_edges.assert_not_called()

    expected_key = make_source_ref_key(ctx.dataset.id, ctx.data_item.id)
    expected_run = str(ctx.pipeline_run_id)

    # On the non-hybrid path provenance is folded INTO the graph write: the
    # source ref + run id are passed to add_nodes / add_edges, and there is no
    # separate attach pass.
    graph_engine.add_nodes.assert_awaited_once()
    assert graph_engine.add_nodes.await_args.kwargs["source_ref_key"] == expected_key
    assert graph_engine.add_nodes.await_args.kwargs["pipeline_run_id"] == expected_run

    assert graph_engine.add_edges.await_count == 2  # main edges + custom edges
    for call in graph_engine.add_edges.await_args_list:
        assert call.kwargs["source_ref_key"] == expected_key
        assert call.kwargs["pipeline_run_id"] == expected_run

    graph_engine.attach_node_source_refs.assert_not_called()
    graph_engine.attach_edge_source_refs.assert_not_called()


def _graph_provenance_unified(mock_get_unified):
    """A graph-provenance-marked unified engine; returns (unified, graph)."""
    from cognee.infrastructure.databases.provenance import (
        GRAPH_DELETE_MODE_GRAPH_PROVENANCE,
        GRAPH_DELETE_MODE_KEY,
        GRAPH_PROVENANCE_VERSION,
        GRAPH_PROVENANCE_VERSION_KEY,
    )

    unified, graph_engine, _vector = _make_unified_mock()
    graph_engine.get_graph_metadata = AsyncMock(
        return_value={
            GRAPH_DELETE_MODE_KEY: GRAPH_DELETE_MODE_GRAPH_PROVENANCE,
            GRAPH_PROVENANCE_VERSION_KEY: GRAPH_PROVENANCE_VERSION,
        }
    )
    mock_get_unified.return_value = unified
    return unified, graph_engine


@pytest.mark.asyncio
@patch.object(adp_module, "upsert_edges")
@patch.object(adp_module, "upsert_nodes")
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
async def test_add_data_points_stamps_from_dataitem_data_id(
    mock_get_graph,
    mock_dedup,
    mock_get_unified,
    mock_index_nodes,
    mock_upsert_nodes,
    mock_upsert_edges,
):
    """A pipeline DataItem exposes `.data_id` (no `.id`); provenance must still be
    stamped from it (DLT-style ingestion)."""
    from cognee.infrastructure.databases.provenance import make_source_ref_key

    dp = SimplePoint(text="only")
    mock_get_graph.side_effect = [([dp], [])]
    mock_dedup.side_effect = lambda n, e: (n, e)
    _unified, graph_engine = _graph_provenance_unified(mock_get_unified)

    item_data_id = uuid4()
    ctx = PipelineContext(
        user=SimpleNamespace(id=uuid4(), tenant_id=uuid4()),
        dataset=SimpleNamespace(id=uuid4()),
        data_item=SimpleNamespace(data=object(), data_id=item_data_id),  # DataItem shape
        pipeline_run_id=uuid4(),
    )

    await add_data_points([dp], ctx=ctx)

    expected_key = make_source_ref_key(ctx.dataset.id, item_data_id)
    graph_engine.add_nodes.assert_awaited_once()
    assert graph_engine.add_nodes.await_args.kwargs["source_ref_key"] == expected_key


@pytest.mark.asyncio
@patch.object(adp_module, "upsert_edges")
@patch.object(adp_module, "upsert_nodes")
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
async def test_add_data_points_skips_provenance_when_data_item_has_no_id(
    mock_get_graph,
    mock_dedup,
    mock_get_unified,
    mock_index_nodes,
    mock_upsert_nodes,
    mock_upsert_edges,
):
    """memify hands the CogneeGraph itself as data_item (no `.id`/`.data_id`):
    add_data_points must not crash, must skip the ledger, and must not stamp."""
    dp = SimplePoint(text="only")
    mock_get_graph.side_effect = [([dp], [])]
    mock_dedup.side_effect = lambda n, e: (n, e)
    _unified, graph_engine = _graph_provenance_unified(mock_get_unified)

    class _GraphLike:  # stand-in for CogneeGraph: no id, no data_id
        pass

    ctx = PipelineContext(
        user=SimpleNamespace(id=uuid4(), tenant_id=uuid4()),
        dataset=SimpleNamespace(id=uuid4()),
        data_item=_GraphLike(),
        pipeline_run_id=uuid4(),
    )

    await add_data_points([dp], ctx=ctx)  # must not raise

    mock_upsert_nodes.assert_not_called()
    graph_engine.add_nodes.assert_awaited_once()
    assert graph_engine.add_nodes.await_args.kwargs["source_ref_key"] is None
    assert graph_engine.add_nodes.await_args.kwargs["pipeline_run_id"] is None


@pytest.mark.asyncio
@patch.object(adp_module, "upsert_edges")
@patch.object(adp_module, "upsert_nodes")
@patch.object(adp_module, "index_graph_edges")
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
async def test_add_data_points_graph_provenance_hybrid_attaches_after_write(
    mock_get_graph,
    mock_dedup,
    mock_get_unified,
    mock_index_nodes,
    mock_index_edges,
    mock_upsert_nodes,
    mock_upsert_edges,
):
    """A hybrid backend cannot fold provenance into its combined node+vector
    write, so it stamps via the separate attach pass (the retained fallback)."""
    from cognee.infrastructure.databases.provenance import (
        GRAPH_DELETE_MODE_GRAPH_PROVENANCE,
        GRAPH_DELETE_MODE_KEY,
        GRAPH_PROVENANCE_VERSION,
        GRAPH_PROVENANCE_VERSION_KEY,
        EdgeIdentity,
        make_source_ref_key,
    )
    from cognee.infrastructure.databases.unified.capabilities import EngineCapability

    dp1 = SimplePoint(text="first")
    dp2 = SimplePoint(text="second")
    edge1 = (str(dp1.id), str(dp2.id), "related_to", {"edge_text": "connects"})
    custom_edges = [(str(dp2.id), str(dp1.id), "custom_edge", {})]

    mock_get_graph.side_effect = [([dp1], [edge1]), ([dp2], [])]
    mock_dedup.side_effect = lambda n, e: (n, e)

    unified, graph_engine, _vector_engine = _make_unified_mock()
    unified.has_capability = MagicMock(side_effect=lambda cap: cap == EngineCapability.HYBRID_WRITE)
    graph_engine.get_graph_metadata = AsyncMock(
        return_value={
            GRAPH_DELETE_MODE_KEY: GRAPH_DELETE_MODE_GRAPH_PROVENANCE,
            GRAPH_PROVENANCE_VERSION_KEY: GRAPH_PROVENANCE_VERSION,
        }
    )
    mock_get_unified.return_value = unified

    ctx = _provenance_ctx()
    await add_data_points([dp1, dp2], custom_edges=custom_edges, ctx=ctx)

    expected_key = make_source_ref_key(ctx.dataset.id, ctx.data_item.id)

    graph_engine.attach_node_source_refs.assert_awaited_once()
    node_args = graph_engine.attach_node_source_refs.await_args.args
    assert set(node_args[0]) == {str(dp1.id), str(dp2.id)}
    assert node_args[1] == [expected_key]
    assert node_args[2] == str(ctx.pipeline_run_id)

    graph_engine.attach_edge_source_refs.assert_awaited_once()
    edge_args = graph_engine.attach_edge_source_refs.await_args.args
    edge_ids = edge_args[0]
    assert EdgeIdentity(str(dp1.id), str(dp2.id), "related_to") in edge_ids
    assert EdgeIdentity(str(dp2.id), str(dp1.id), "custom_edge") in edge_ids
    assert edge_args[1] == [expected_key]


@pytest.mark.asyncio
@patch.object(adp_module, "get_async_session")
@patch.object(adp_module, "upsert_edges")
@patch.object(adp_module, "upsert_nodes")
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
async def test_add_data_points_old_graph_uses_ledger_and_skips_attach(
    mock_get_graph,
    mock_dedup,
    mock_get_unified,
    mock_index_nodes,
    mock_upsert_nodes,
    mock_upsert_edges,
    mock_get_session,
):
    dp1 = SimplePoint(text="first")
    dp2 = SimplePoint(text="second")
    edge1 = (str(dp1.id), str(dp2.id), "related_to", {"edge_text": "connects"})

    mock_get_graph.side_effect = [([dp1], [edge1]), ([dp2], [])]
    mock_dedup.side_effect = lambda n, e: (n, e)

    # Default mock is NOT graph-provenance (empty metadata + non-empty graph).
    unified, graph_engine, _vector_engine = _make_unified_mock()
    mock_get_unified.return_value = unified
    mock_get_session.return_value = _AsyncCM(AsyncMock())

    await add_data_points([dp1, dp2], ctx=_provenance_ctx())

    # Old graph keeps the relational ledger and never stamps graph provenance.
    mock_upsert_nodes.assert_awaited_once()
    mock_upsert_edges.assert_awaited()
    graph_engine.attach_node_source_refs.assert_not_called()
    graph_engine.attach_edge_source_refs.assert_not_called()


def test_entity_description_not_in_index_fields():
    from cognee.modules.engine.models import Entity, EntityType

    entity_type = EntityType(name="Person", description="A human being")
    entity = Entity(name="Alice", description="A software engineer", is_a=entity_type)
    # description is stored but not indexed — only name is embedded
    assert entity.metadata["index_fields"] == ["name"]


def test_ensure_default_edge_properties_preserves_existing_defaults():
    # edge_text is supplied so the fallback path isn't invoked; this test
    # focuses on edge_object_id and feedback_weight surviving.
    edge = (
        "source",
        "target",
        "related_to",
        {
            "edge_object_id": "edge-id",
            "feedback_weight": 0.9,
            "edge_text": "source related to target",
        },
    )

    result = ensure_default_edge_properties([edge])

    properties = result[0][3]
    assert properties["edge_object_id"] == "edge-id"
    assert properties["feedback_weight"] == 0.9
    assert properties["edge_text"] == "source related to target"


@pytest.mark.parametrize(
    "properties",
    [{}, {"edge_text": None}, {"edge_text": ""}, {"edge_text": "   "}],
)
def test_ensure_default_edge_properties_falls_back_for_missing_or_blank_edge_text(properties):
    source = NamedPoint(name="Alice")
    target = NamedPoint(name="Acme")
    edge = (str(source.id), str(target.id), "works_at", properties)

    result = ensure_default_edge_properties([edge], nodes=[source, target])

    assert result[0][3]["edge_text"] == "Alice works at Acme."


def test_ensure_default_edge_properties_preserves_nonblank_edge_text():
    edge = ("source", "target", "related_to", {"edge_text": "Alice works at Acme."})

    result = ensure_default_edge_properties([edge])

    assert result[0][3]["edge_text"] == "Alice works at Acme."


def test_ensure_default_edge_properties_uses_node_id_when_node_lookup_fails():
    # Nodes were not passed to ensure_default_edge_properties, so neither
    # endpoint can be resolved. Soft-fall back to the raw id so structural
    # edges still get a usable (if ugly) label.
    edge = ("source-node-id", "target-node-id", "related_to", {})

    result = ensure_default_edge_properties([edge])

    assert result[0][3]["edge_text"] == "source-node-id related to target-node-id."


def test_ensure_default_edge_properties_uses_type_name_when_label_cannot_be_derived():
    # Structural DataPoints (e.g. `Timestamp`) intentionally declare empty
    # `index_fields` and no `name`. The helper soft-falls back to the class
    # name so the graph still functions; a warning is emitted separately.
    source = UnlabelablePoint(payload="hello")
    target = NamedPoint(name="Acme")
    edge = (str(source.id), str(target.id), "related_to", {})

    result = ensure_default_edge_properties([edge], nodes=[source, target])

    assert result[0][3]["edge_text"] == "UnlabelablePoint related to Acme."


def test_ensure_default_edge_properties_prefers_index_field_over_name():
    # When both `name` and a different `index_fields[0]` are declared, the
    # author's index_fields choice wins.
    source = IndexedNonNamePoint(name="Display Name", handle="@actual_handle")
    target = NamedPoint(name="Acme")
    edge = (str(source.id), str(target.id), "tagged", {})

    result = ensure_default_edge_properties([edge], nodes=[source, target])

    assert result[0][3]["edge_text"] == "@actual_handle tagged Acme."


def test_ensure_default_edge_properties_falls_back_to_name_when_index_fields_missing():
    source = OnlyNamePoint(name="Alice")
    target = OnlyNamePoint(name="Bob")
    edge = (str(source.id), str(target.id), "knows", {})

    result = ensure_default_edge_properties([edge], nodes=[source, target])

    assert result[0][3]["edge_text"] == "Alice knows Bob."


def test_ensure_default_edge_properties_prefers_title_when_name_is_unavailable():
    source = TitledPoint(title="Source Title")
    target = TitledPoint(title="Target Title")
    edge = (str(source.id), str(target.id), "references", {})

    result = ensure_default_edge_properties([edge], nodes=[source, target])

    assert result[0][3]["edge_text"] == "Source Title references Target Title."


def test_ensure_default_edge_properties_uses_index_field_for_document_chunks():
    # DocumentChunk declares `metadata = {"index_fields": ["text"]}`, so the
    # fallback label uses the chunk's text (trimmed), per the index_fields
    # contract — no class-name special-casing in the helper.
    document = Document(
        name="Doc",
        raw_data_location="memory",
        external_metadata=None,
        mime_type="text/plain",
    )
    chunk = DocumentChunk(
        text="Chunk text",
        chunk_size=10,
        chunk_index=3,
        cut_type="paragraph",
        is_part_of=document,
    )
    entity = NamedPoint(name="Alice")
    edge = (str(chunk.id), str(entity.id), "contains", {})

    result = ensure_default_edge_properties([edge], nodes=[chunk, entity])

    assert result[0][3]["edge_text"] == "Chunk text contains Alice."


@pytest.mark.asyncio
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
async def test_add_data_points_with_empty_custom_edges(
    mock_get_graph, mock_dedup, mock_get_unified, mock_index_nodes
):
    dp = SimplePoint(text="test")
    mock_get_graph.side_effect = [([dp], [])]
    mock_dedup.side_effect = lambda n, e: (n, e)
    unified, graph_engine, _vector_engine = _make_unified_mock()
    mock_get_unified.return_value = unified

    result = await add_data_points([dp], custom_edges=[])

    assert result == [dp]
    # No edges at all (main empty, custom empty): no edge writes are issued.
    assert graph_engine.add_edges.await_count == 0


@pytest.mark.asyncio
@patch.object(adp_module, "index_graph_edges")
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
async def test_add_data_points_hybrid_write_path(
    mock_get_graph, mock_dedup, mock_get_unified, mock_index_nodes, mock_index_edges
):
    """When unified engine has HYBRID_WRITE, use add_nodes_with_vectors and add_edges_with_vectors."""
    from cognee.infrastructure.databases.unified.capabilities import EngineCapability

    dp1 = SimplePoint(text="first")
    dp2 = SimplePoint(text="second")

    edge1 = (str(dp1.id), str(dp2.id), "related_to", {"edge_text": "connects"})
    custom_edges = [(str(dp2.id), str(dp1.id), "custom_edge", {})]

    mock_get_graph.side_effect = [([dp1], [edge1]), ([dp2], [])]
    mock_dedup.side_effect = lambda n, e: (n, e)
    unified, graph_engine, _vector_engine = _make_unified_mock()
    unified.has_capability = MagicMock(side_effect=lambda cap: cap == EngineCapability.HYBRID_WRITE)
    mock_get_unified.return_value = unified

    result = await add_data_points([dp1, dp2], custom_edges=custom_edges)

    assert result == [dp1, dp2]

    # Hybrid path: add_nodes_with_vectors called, not add_nodes
    graph_engine.add_nodes_with_vectors.assert_awaited_once()
    graph_engine.add_nodes.assert_not_awaited()

    # Hybrid path: add_edges_with_vectors called, not add_edges
    assert graph_engine.add_edges_with_vectors.await_count == 2
    graph_engine.add_edges.assert_not_awaited()

    # Standard index_data_points and index_graph_edges should NOT be called
    mock_index_nodes.assert_not_awaited()
    mock_index_edges.assert_not_awaited()


@pytest.mark.asyncio
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "upsert_edges")
@patch.object(adp_module, "upsert_nodes")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
async def test_add_data_points_relational_upserts_happen_before_graph_and_vector_writes(
    mock_get_graph,
    mock_dedup,
    mock_get_unified,
    mock_upsert_nodes,
    mock_upsert_edges,
    mock_index_nodes,
):
    dp1 = SimplePoint(text="first")
    dp2 = SimplePoint(text="second")
    edge1 = (str(dp1.id), str(dp2.id), "related_to", {"edge_text": "connects"})
    custom_edges = [(str(dp2.id), str(dp1.id), "custom_edge", {})]

    mock_get_graph.side_effect = [([dp1], [edge1]), ([dp2], [])]
    mock_dedup.side_effect = lambda n, e: (n, e)
    unified, graph_engine, _vector_engine = _make_unified_mock()
    mock_get_unified.return_value = unified

    call_order = []

    async def _upsert_nodes(*_args, **_kwargs):
        call_order.append("upsert_nodes")

    async def _upsert_edges(*_args, **_kwargs):
        call_order.append("upsert_edges")

    async def _add_nodes(*_args, **_kwargs):
        call_order.append("graph_add_nodes")

    async def _add_edges(*_args, **_kwargs):
        call_order.append("graph_add_edges")

    async def _index_nodes(*_args, **_kwargs):
        call_order.append("index_nodes")

    mock_upsert_nodes.side_effect = _upsert_nodes
    mock_upsert_edges.side_effect = _upsert_edges
    graph_engine.add_nodes.side_effect = _add_nodes
    graph_engine.add_edges.side_effect = _add_edges
    mock_index_nodes.side_effect = _index_nodes

    ctx = PipelineContext(
        user=SimpleNamespace(id=uuid4(), tenant_id=uuid4()),
        dataset=SimpleNamespace(id=uuid4()),
        data_item=SimpleNamespace(id=uuid4()),
        pipeline_name="cognify_pipeline",
        pipeline_run_id=uuid4(),
    )

    await add_data_points([dp1, dp2], custom_edges=custom_edges, ctx=ctx)

    first_graph_index = min(
        call_order.index("graph_add_nodes"),
        call_order.index("index_nodes"),
        call_order.index("graph_add_edges"),
    )
    assert call_order[:3] == ["upsert_nodes", "upsert_edges", "upsert_edges"]
    assert first_graph_index >= 3


# --- owner_map: a batch whose elements belong to several data items ---------


@pytest.mark.asyncio
@patch.object(adp_module, "get_async_session")
@patch.object(adp_module, "upsert_edges")
@patch.object(adp_module, "upsert_nodes")
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
async def test_owner_map_writes_the_ledger_rows_of_each_owner(
    mock_get_graph,
    mock_dedup,
    mock_get_unified,
    mock_index_nodes,
    mock_upsert_nodes,
    mock_upsert_edges,
    mock_get_session,
):
    dp1, dp2, dp3 = (SimplePoint(text=text) for text in ("first", "second", "third"))
    edge = (str(dp1.id), str(dp2.id), "related_to", {})
    custom_edge = (str(dp2.id), str(dp3.id), "custom_edge", {})
    mock_get_graph.side_effect = [([dp1], [edge]), ([dp2], []), ([dp3], [])]
    mock_dedup.side_effect = lambda n, e: (n, e)
    unified, _graph_engine, _vector_engine = _make_unified_mock()
    mock_get_unified.return_value = unified
    mock_get_session.return_value = _AsyncCM(AsyncMock())
    ctx = _provenance_ctx()
    first, second = uuid4(), uuid4()

    await add_data_points(
        [dp1, dp2, dp3],
        custom_edges=[custom_edge],
        ctx=ctx,
        owner_map={
            str(dp1.id): [first],
            str(dp2.id): [first, second],
            (str(dp1.id), str(dp2.id), "related_to"): [first, second],
            (str(dp2.id), str(dp3.id), "custom_edge"): [second],
        },
    )

    # A node has one ledger row per owner; a node the map does not name
    # belongs to the pipeline's data item.
    nodes_by_owner = {
        call.kwargs["data_id"]: [node.id for node in call.args[0]]
        for call in mock_upsert_nodes.await_args_list
    }
    assert nodes_by_owner == {
        first: [dp1.id, dp2.id],
        second: [dp2.id],
        ctx.data_item.id: [dp3.id],
    }
    # An edge row holds one owner: its first.
    edges_by_owner = {
        call.kwargs["data_id"]: [edge[2] for edge in call.args[0]]
        for call in mock_upsert_edges.await_args_list
    }
    assert edges_by_owner == {first: ["related_to"], second: ["custom_edge"]}


@pytest.mark.asyncio
@patch.object(adp_module, "upsert_edges")
@patch.object(adp_module, "upsert_nodes")
@patch.object(adp_module, "index_data_points")
@patch.object(adp_module, "get_unified_engine")
@patch.object(adp_module, "deduplicate_nodes_and_edges")
@patch.object(adp_module, "get_graph_from_model")
@pytest.mark.parametrize("per_row", [True, False])
async def test_owner_map_stamps_each_element_with_its_owners_refs(
    mock_get_graph,
    mock_dedup,
    mock_get_unified,
    mock_index_nodes,
    mock_upsert_nodes,
    mock_upsert_edges,
    per_row,
):
    from cognee.infrastructure.databases.provenance import EdgeIdentity, make_source_ref_key

    dp1, dp2, dp3 = (SimplePoint(text=text) for text in ("first", "second", "third"))
    edge = (str(dp1.id), str(dp2.id), "related_to", {})
    custom_edge = (str(dp2.id), str(dp3.id), "custom_edge", {})
    mock_get_graph.side_effect = [([dp1], [edge]), ([dp2], []), ([dp3], [])]
    mock_dedup.side_effect = lambda n, e: (n, e)
    _unified, graph_engine = _graph_provenance_unified(mock_get_unified)
    graph_engine.supports_per_row_source_refs = per_row
    ctx = _provenance_ctx()
    first, second = uuid4(), uuid4()
    first_key = make_source_ref_key(ctx.dataset.id, first)
    second_key = make_source_ref_key(ctx.dataset.id, second)
    import_key = make_source_ref_key(ctx.dataset.id, ctx.data_item.id)

    await add_data_points(
        [dp1, dp2, dp3],
        custom_edges=[custom_edge],
        ctx=ctx,
        owner_map={
            str(dp1.id): [first],
            str(dp2.id): [first, second],
            (str(dp1.id), str(dp2.id), "related_to"): [first, second],
            (str(dp2.id), str(dp3.id), "custom_edge"): [second],
        },
    )

    mock_upsert_nodes.assert_not_called()

    # Every element is written with its first owner's ref in the same statement.
    written_nodes, written_edges = {}, {}
    for call in graph_engine.add_nodes.await_args_list:
        key = call.kwargs["source_ref_key"]
        for node in call.args[0]:
            written_nodes[str(node.id)] = key[str(node.id)] if per_row else key
    for call in graph_engine.add_edges.await_args_list:
        key = call.kwargs["source_ref_key"]
        if per_row:
            written_edges.update(key)
            continue
        for written in call.args[0]:
            written_edges[(str(written[0]), str(written[1]), str(written[2]))] = key
    assert written_nodes == {
        str(dp1.id): first_key,
        str(dp2.id): first_key,
        str(dp3.id): import_key,
    }
    assert written_edges == {
        (str(dp1.id), str(dp2.id), "related_to"): first_key,
        (str(dp2.id), str(dp3.id), "custom_edge"): second_key,
    }

    # The remaining owners are attached, and nothing else is.
    graph_engine.attach_node_source_refs.assert_awaited_once()
    assert graph_engine.attach_node_source_refs.await_args.args[:2] == (
        [str(dp2.id)],
        [second_key],
    )
    graph_engine.attach_edge_source_refs.assert_awaited_once()
    assert graph_engine.attach_edge_source_refs.await_args.args[:2] == (
        [EdgeIdentity(str(dp1.id), str(dp2.id), "related_to")],
        [second_key],
    )
