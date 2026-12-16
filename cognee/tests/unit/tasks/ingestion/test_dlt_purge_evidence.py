"""A purged dlt source loses its edge evidence after its authorized graph delete."""

import importlib
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cognee.modules.data.processing.document_types import DltSourceDocument
from cognee.tasks.ingestion.purge_stale_dlt_source_artifacts import (
    purge_stale_dlt_source_artifacts,
)


def _ctx():
    return SimpleNamespace(dataset=SimpleNamespace(id=uuid4()), user=SimpleNamespace(id=uuid4()))


def _patch(monkeypatch, order, graph_error=None):
    async def _delete_graph(dataset_id, data_id, user_id):
        order.append(("graph", data_id))
        if graph_error:
            raise graph_error
        return SimpleNamespace(node_ids=[], edge_ids=[])

    async def _delete_evidence(dataset_id, data_id):
        order.append(("evidence", data_id))

    async def _invalidate(*args, **kwargs):
        return None

    # The package re-exports the function under the module's name, so patch the module.
    graph_module = importlib.import_module(
        "cognee.modules.graph.methods.delete_data_nodes_and_edges"
    )
    monkeypatch.setattr(graph_module, "delete_data_nodes_and_edges", _delete_graph)
    monkeypatch.setattr(
        "cognee.modules.provenance.edge_evidence.delete_edge_evidence", _delete_evidence
    )
    monkeypatch.setattr(
        "cognee.modules.session_lifecycle.invalidate_sessions.invalidate_sessions_for_deleted_data",
        _invalidate,
    )


@pytest.mark.asyncio
async def test_evidence_of_a_purged_source_is_deleted_after_its_graph(monkeypatch):
    order = []
    _patch(monkeypatch, order)
    doc = DltSourceDocument.model_construct(id=uuid4())

    await purge_stale_dlt_source_artifacts([doc], ctx=_ctx())

    assert order == [("graph", doc.id), ("evidence", doc.id)]


@pytest.mark.asyncio
async def test_a_refused_graph_delete_leaves_the_evidence(monkeypatch):
    """The graph delete authorizes; evidence must not go when it is refused."""
    order = []
    _patch(monkeypatch, order, graph_error=PermissionError("no delete permission"))
    doc = DltSourceDocument.model_construct(id=uuid4())

    with pytest.raises(PermissionError):
        await purge_stale_dlt_source_artifacts([doc], ctx=_ctx())

    assert order == [("graph", doc.id)]
