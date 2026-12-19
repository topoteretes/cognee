"""EdgeType vector points are shared per retrieval text: deleting an edge must not
drop the point while surviving edges still use the same text (#6997)."""

from __future__ import annotations

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from cognee.modules.graph.models.EdgeType import EdgeType
from cognee.modules.graph.utils.prepare_edges_for_storage import get_edge_retrieval_text

module = importlib.import_module("cognee.modules.graph.methods.delete_from_graph_and_vector")
delete_from_graph_and_vector = module.delete_from_graph_and_vector


def _edge(relationship_name: str):
    return SimpleNamespace(
        slug=uuid4(),
        relationship_name=relationship_name,
        attributes=None,
        source_node_id=uuid4(),
        destination_node_id=uuid4(),
    )


def _remaining_row(relationship_name: str):
    # get_graph_data edge rows: (..., relationship_name, properties, ...)
    return (uuid4(), "Entity", relationship_name, {})


def _edgetype_deletes(vector_engine):
    return [
        call
        for call in vector_engine.delete_data_points.await_args_list
        if call.args[0] == "EdgeType_relationship_name"
    ]


@pytest.mark.asyncio
async def test_shared_edgetype_point_survives_when_edge_text_still_used():
    """Two edges share the 'relies_on' text; deleting one keeps the point."""
    graph_engine = AsyncMock()
    graph_engine.get_graph_data = AsyncMock(return_value=([], [_remaining_row("relies_on")]))
    vector_engine = AsyncMock()

    with (
        patch.object(module, "get_graph_engine", AsyncMock(return_value=graph_engine)),
        patch.object(module, "get_vector_engine_async", AsyncMock(return_value=vector_engine)),
        patch.object(module, "mark_ledger_nodes_as_deleted", AsyncMock()),
        patch.object(module, "mark_ledger_edges_as_deleted", AsyncMock()),
    ):
        await delete_from_graph_and_vector(
            affected_nodes=[],
            affected_edges=[_edge("relies_on"), _edge("depends_on")],
            is_legacy_node=[],
            is_legacy_edge=[False, False],
        )

    edgetype_deletes = _edgetype_deletes(vector_engine)
    assert len(edgetype_deletes) == 1
    deleted_ids = edgetype_deletes[0].args[1]
    shared_text = get_edge_retrieval_text(None, "relies_on")
    orphaned_text = get_edge_retrieval_text(None, "depends_on")
    assert str(EdgeType.id_for(shared_text)) not in deleted_ids
    assert str(EdgeType.id_for(orphaned_text)) in deleted_ids


@pytest.mark.asyncio
async def test_edgetype_point_deleted_when_no_edge_text_remains():
    """With no surviving edges, every deleted text's point is removed."""
    graph_engine = AsyncMock()
    graph_engine.get_graph_data = AsyncMock(return_value=([], []))
    vector_engine = AsyncMock()

    with (
        patch.object(module, "get_graph_engine", AsyncMock(return_value=graph_engine)),
        patch.object(module, "get_vector_engine_async", AsyncMock(return_value=vector_engine)),
        patch.object(module, "mark_ledger_nodes_as_deleted", AsyncMock()),
        patch.object(module, "mark_ledger_edges_as_deleted", AsyncMock()),
    ):
        await delete_from_graph_and_vector(
            affected_nodes=[],
            affected_edges=[_edge("relies_on")],
            is_legacy_node=[],
            is_legacy_edge=[False],
        )

    edgetype_deletes = _edgetype_deletes(vector_engine)
    assert len(edgetype_deletes) == 1
    deleted_ids = edgetype_deletes[0].args[1]
    text = get_edge_retrieval_text(None, "relies_on")
    assert deleted_ids == [str(EdgeType.id_for(text))]
