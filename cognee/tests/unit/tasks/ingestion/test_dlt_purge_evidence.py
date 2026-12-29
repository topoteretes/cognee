"""A purged dlt source loses its edge evidence after its authorized graph delete
and after the sessions that used its elements are invalidated."""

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
        return SimpleNamespace(node_ids=["n1"], edge_ids=[])

    async def _delete_evidence(dataset_id, data_id):
        order.append(("evidence", data_id))

    async def _invalidate(dataset_id, node_ids, edge_ids, user_id):
        order.append(("sessions", node_ids))

    # The package re-exports the function under the module's name, so patch the module.
    graph_module = importlib.import_module(
        "cognee.modules.graph.methods.delete_data_nodes_and_edges"
    )
    monkeypatch.setattr(graph_module, "delete_data_nodes_and_edges", _delete_graph)

    async def _no_rows_to_tell_apart(dataset_id, data_id):
        return None

    # A source whose rows cannot be told apart in the graph is purged whole.
    purge_module = importlib.import_module(
        "cognee.tasks.ingestion.purge_stale_dlt_source_artifacts"
    )
    monkeypatch.setattr(purge_module, "_applied_rows", _no_rows_to_tell_apart)

    async def _whole_manifest(raw_data_location):
        return {"version": 1, "tables": {}, "rows": []}

    # The manifest says whether it is one of every row or one of changes.
    monkeypatch.setattr("cognee.tasks.ingestion.dlt_utils.load_dlt_manifest", _whole_manifest)
    monkeypatch.setattr(
        "cognee.modules.provenance.edge_evidence.delete_edge_evidence", _delete_evidence
    )
    monkeypatch.setattr(
        "cognee.modules.session_lifecycle.invalidate_sessions.invalidate_sessions_for_deleted_data",
        _invalidate,
    )


@pytest.mark.asyncio
async def test_evidence_of_a_purged_source_is_deleted_after_its_graph_and_sessions(monkeypatch):
    order = []
    _patch(monkeypatch, order)
    doc = DltSourceDocument.model_construct(id=uuid4(), raw_data_location="manifest")

    await purge_stale_dlt_source_artifacts([doc], ctx=_ctx())

    assert order == [("graph", doc.id), ("sessions", ["n1"]), ("evidence", doc.id)]


@pytest.mark.asyncio
async def test_a_refused_graph_delete_leaves_the_evidence(monkeypatch):
    """The graph delete authorizes; evidence must not go when it is refused."""
    order = []
    _patch(monkeypatch, order, graph_error=PermissionError("no delete permission"))
    doc = DltSourceDocument.model_construct(id=uuid4(), raw_data_location="manifest")

    with pytest.raises(PermissionError):
        await purge_stale_dlt_source_artifacts([doc], ctx=_ctx())

    assert order == [("graph", doc.id)]


@pytest.mark.asyncio
async def test_a_failed_evidence_delete_still_invalidates_the_sessions(monkeypatch):
    """A retry's graph delete finds nothing, so only this run has the ids."""
    order = []
    _patch(monkeypatch, order)

    async def _failing_evidence(dataset_id, data_id):
        raise OSError("relational store unreachable")

    monkeypatch.setattr(
        "cognee.modules.provenance.edge_evidence.delete_edge_evidence", _failing_evidence
    )
    doc = DltSourceDocument.model_construct(id=uuid4(), raw_data_location="manifest")

    with pytest.raises(OSError):
        await purge_stale_dlt_source_artifacts([doc], ctx=_ctx())

    assert order == [("graph", doc.id), ("sessions", ["n1"])]
