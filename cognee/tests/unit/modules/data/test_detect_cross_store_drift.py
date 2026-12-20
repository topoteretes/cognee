"""Read-only cross-store drift detection: report, never repair."""

import importlib
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cognee.infrastructure.databases.provenance.source_refs import make_source_ref_key
from cognee.modules.data.methods import detect_cross_store_drift
from cognee.modules.data.methods.detect_cross_store_drift import CrossStoreDriftReport
from cognee.modules.users.exceptions import PermissionDeniedError

drift_methods = importlib.import_module("cognee.modules.data.methods.detect_cross_store_drift")


@pytest.fixture
def world(monkeypatch):
    dataset_id = uuid4()
    owner_id = uuid4()
    user = SimpleNamespace(id=uuid4())
    dataset = SimpleNamespace(id=dataset_id, owner_id=owner_id)
    data_a, data_b, missing = uuid4(), uuid4(), uuid4()

    refs = {
        "n1": [make_source_ref_key(dataset_id, data_a)],
        "n2": [make_source_ref_key(dataset_id, data_b)],
    }
    graph_nodes = {"n1", "n2"}
    vectors = {
        "DocumentChunk_text": ["n1", "n2"],
        "TextDocument_name": ["n1"],
        "TruthCentroid_text": ["vector-only-by-design"],
    }

    async def get_authorized_dataset(_user, _dataset_id, _permission):
        return dataset if _dataset_id == dataset_id else None

    async def get_data_ids_by_dataset(dataset_ids):
        assert dataset_ids == [dataset_id]
        return {dataset_id: [data_a, data_b]}

    @asynccontextmanager
    async def fake_context(_dataset_id, _owner_id):
        yield

    class FakeGraph:
        async def find_node_source_refs_by_dataset(self, _dataset_id):
            return refs

        async def get_nodes(self, node_ids):
            return [SimpleNamespace(id=node_id) for node_id in node_ids if node_id in graph_nodes]

    class FakeVector:
        async def get_collection_names(self):
            return list(vectors)

        async def get_data_point_ids(self, collection):
            return vectors.get(collection, [])

    async def get_graph_engine():
        return FakeGraph()

    async def get_vector_engine_async():
        return FakeVector()

    monkeypatch.setattr(drift_methods, "backend_access_control_enabled", lambda: False)
    monkeypatch.setattr(drift_methods, "get_authorized_dataset", get_authorized_dataset)
    monkeypatch.setattr(drift_methods, "get_data_ids_by_dataset", get_data_ids_by_dataset)
    monkeypatch.setattr(drift_methods, "set_database_global_context_variables", fake_context)
    monkeypatch.setattr(drift_methods, "get_graph_engine", get_graph_engine)
    monkeypatch.setattr(drift_methods, "get_vector_engine_async", get_vector_engine_async)

    return SimpleNamespace(
        dataset_id=dataset_id,
        user=user,
        refs=refs,
        graph_nodes=graph_nodes,
        vectors=vectors,
        missing=str(missing),
        data_a=str(data_a),
        data_b=str(data_b),
        get_authorized_dataset=get_authorized_dataset,
    )


@pytest.mark.asyncio
async def test_detects_graph_node_whose_source_ref_lost_its_data_row(world):
    from uuid import UUID

    # Keep n1's first ref valid, and point the second at a missing Data row.
    valid_ref = make_source_ref_key(world.dataset_id, UUID(world.data_a))
    missing_ref = make_source_ref_key(world.dataset_id, UUID(world.missing))
    world.refs["n1"] = [valid_ref, missing_ref]

    report = await detect_cross_store_drift(world.dataset_id, world.user)

    assert report.data_item_count == 2
    assert report.graph_nodes_missing_data == {"n1": [world.missing]}
    assert report.vector_rows_missing_graph == {}
    assert report.has_drift is True
    assert report.as_dict()["has_drift"] is True


@pytest.mark.asyncio
async def test_detects_vector_rows_without_a_graph_node(world):
    world.vectors["DocumentChunk_text"] = ["n2", "orphan-chunk"]
    world.vectors["TextDocument_name"] = ["n1", "orphan-document"]

    report = await detect_cross_store_drift(world.dataset_id, world.user)

    assert report.graph_nodes_missing_data == {}
    assert report.vector_rows_missing_graph == {
        "DocumentChunk_text": ["orphan-chunk"],
        "TextDocument_name": ["orphan-document"],
    }
    assert report.vector_row_scope == "shared"
    assert report.has_drift is True


@pytest.mark.asyncio
async def test_ignores_vector_collections_that_are_not_graph_backed(world):
    world.vectors["TruthCentroid_text"] = ["truth-only"]

    report = await detect_cross_store_drift(world.dataset_id, world.user)

    assert report.vector_rows_missing_graph == {}
    assert report.has_drift is False


@pytest.mark.asyncio
async def test_reports_dataset_vector_scope_when_access_control_is_on(world, monkeypatch):
    monkeypatch.setattr(drift_methods, "backend_access_control_enabled", lambda: True)

    report = await detect_cross_store_drift(world.dataset_id, world.user)

    assert report.vector_row_scope == "dataset"


@pytest.mark.asyncio
async def test_clean_dataset_reports_no_drift(world):
    report = await detect_cross_store_drift(world.dataset_id, world.user)

    assert report == CrossStoreDriftReport(
        dataset_id=world.dataset_id,
        data_item_count=2,
        graph_nodes_missing_data={},
        vector_rows_missing_graph={},
        vector_row_scope="shared",
    )


@pytest.mark.asyncio
async def test_requires_read_access(world, monkeypatch):
    async def deny(_user, _dataset_id, _permission):
        return None

    monkeypatch.setattr(drift_methods, "get_authorized_dataset", deny)

    with pytest.raises(PermissionDeniedError, match="not accessible"):
        await detect_cross_store_drift(world.dataset_id, world.user)
