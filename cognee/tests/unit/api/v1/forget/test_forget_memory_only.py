"""Tests for the memory_only option in cognee.forget().

Covers:
- _forget_dataset_memory: clears graph+vector, resets pipeline_status, preserves data
- _forget_data_memory: clears graph+vector for a single item, resets its pipeline_status
- Validation: memory_only without dataset raises ValueError
- Routing: memory_only with dataset vs memory_only with dataset+data_id
- Telemetry target labels for memory_only combinations
"""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from cognee.modules.graph.methods.deleted_graph_elements import DeletedGraphElements

# Import the actual module (not the function) to access private helpers
forget_module = importlib.import_module("cognee.api.v1.forget.forget")
serve_state_module = importlib.import_module("cognee.api.v1.serve.state")
delete_dataset_nodes_and_edges_module = importlib.import_module(
    "cognee.modules.graph.methods.delete_dataset_nodes_and_edges"
)
delete_data_nodes_and_edges_module = importlib.import_module(
    "cognee.modules.graph.methods.delete_data_nodes_and_edges"
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DATASET_ID = uuid4()
DATA_ID_A = uuid4()
DATA_ID_B = uuid4()
USER = SimpleNamespace(id=uuid4())

authorized_dataset_module = importlib.import_module(
    "cognee.modules.data.methods.get_authorized_dataset"
)


@pytest.fixture(autouse=True)
def _delete_allowed(monkeypatch):
    """delete_data_memory checks the delete permission; these tests are about what
    follows it."""
    monkeypatch.setattr(
        authorized_dataset_module,
        "get_authorized_dataset",
        AsyncMock(return_value=SimpleNamespace(id=DATASET_ID)),
    )


def _make_data_record(data_id, pipeline_status=None):
    """Create a fake Data record with mutable pipeline_status."""
    return SimpleNamespace(id=data_id, pipeline_status=pipeline_status)


class _FakeScalarsResult:
    def __init__(self, items):
        self._items = items

    def all(self):
        return self._items

    def first(self):
        return self._items[0] if self._items else None


class _FakeExecuteResult:
    def __init__(self, items):
        self._items = items

    def scalars(self):
        return _FakeScalarsResult(self._items)


class _FakeSession:
    def __init__(self, data_records):
        self._data_records = data_records
        self.committed = False

    async def execute(self, _query):
        return _FakeExecuteResult(self._data_records)

    async def commit(self):
        self.committed = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _FakeEngine:
    def __init__(self, session):
        self._session = session

    def get_async_session(self):
        return self._session


class _NoOpAsyncContext:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


# ---------------------------------------------------------------------------
# Tests for _forget_dataset_memory
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def routing_removals(monkeypatch):
    """Record the dataset routing rows the memory-only helpers remove (the real
    functions would open the default vector store)."""
    routing = importlib.import_module("cognee.modules.search.dataset_routing")
    calls = []

    async def remove_dataset_routes(dataset_id, document_ids):
        calls.append((dataset_id, list(document_ids)))

    monkeypatch.setattr(routing, "remove_dataset_routes", remove_dataset_routes)
    return calls


@pytest.fixture(autouse=True)
def index_removals(monkeypatch):
    """Record the documents the memory-only helpers remove from the index (the
    real function opens the dataset's engines). ``had_index`` is what the fake
    reports: whether the dataset had an index to remove from."""
    index = importlib.import_module("cognee.tasks.memify.global_context_index")
    removals = SimpleNamespace(calls=[], had_index=True)

    async def remove_document_index(dataset_id, data_ids):
        removals.calls.append((dataset_id, list(data_ids)))
        return removals.had_index

    monkeypatch.setattr(index, "remove_document_index", remove_document_index)
    return removals


@pytest.fixture(autouse=True)
def root_rebuilds(monkeypatch):
    """Record the datasets whose index root the memory-only helpers rebuild (the
    real function reads the dataset's graph and embeds the root)."""
    index = importlib.import_module("cognee.tasks.memify.global_context_index")
    calls = []

    async def rebuild_document_index_root(dataset_id, user):
        calls.append((dataset_id, user))

    monkeypatch.setattr(index, "rebuild_document_index_root", rebuild_document_index_root)
    return calls


@pytest.mark.asyncio
async def test_forget_dataset_memory_clears_graph_and_resets_pipeline(
    monkeypatch, routing_removals, root_rebuilds
):
    """memory_only=True with dataset clears graph/vector and resets pipeline_status."""
    other_dataset_id = str(uuid4())
    pipeline_status_a = {
        "cognify": {str(DATASET_ID): "COMPLETE", other_dataset_id: "COMPLETE"},
    }
    pipeline_status_b = {
        "cognify": {str(DATASET_ID): "COMPLETE"},
    }
    data_a = _make_data_record(DATA_ID_A, pipeline_status_a)
    data_b = _make_data_record(DATA_ID_B, pipeline_status_b)

    session = _FakeSession([data_a, data_b])
    engine = _FakeEngine(session)

    mock_delete = AsyncMock(return_value=DeletedGraphElements(node_ids={"node_deleted"}))
    mock_invalidate_deleted_data = AsyncMock()
    monkeypatch.setattr(
        forget_module,
        "_resolve_dataset_id",
        AsyncMock(return_value=DATASET_ID),
    )
    # The memory helpers enter the dataset database context inside the lock
    # (canonical order, SDK-483); stub it out for these unit tests.
    monkeypatch.setattr(
        forget_module,
        "set_database_global_context_variables",
        lambda *args, **kwargs: _NoOpAsyncContext(),
    )

    with (
        patch.object(
            delete_dataset_nodes_and_edges_module,
            "delete_dataset_nodes_and_edges",
            mock_delete,
        ),
        patch(
            "cognee.modules.session_lifecycle.invalidate_sessions.invalidate_sessions_for_dataset",
            AsyncMock(),
        ),
        patch(
            "cognee.modules.session_lifecycle.invalidate_sessions.invalidate_sessions_for_deleted_data",
            mock_invalidate_deleted_data,
        ),
        patch(
            "cognee.infrastructure.databases.relational.get_relational_engine",
            return_value=engine,
        ),
        patch("sqlalchemy.orm.attributes.flag_modified"),
    ):
        result = await forget_module._forget_dataset_memory(str(DATASET_ID), USER)

    assert result["status"] == "success"
    assert result["dataset_id"] == str(DATASET_ID)
    assert result["data_records_reset"] == 2

    mock_delete.assert_awaited_once_with(DATASET_ID, USER.id)
    mock_invalidate_deleted_data.assert_awaited_once_with(
        DATASET_ID,
        {"node_deleted"},
        set(),
        user_id=USER.id,
    )

    # pipeline_status should have dataset entry removed
    assert str(DATASET_ID) not in data_a.pipeline_status["cognify"]
    assert str(DATASET_ID) not in data_b.pipeline_status["cognify"]

    # Other dataset entries should be preserved
    assert len(data_a.pipeline_status["cognify"]) == 1

    assert session.committed
    # Every routing row of the dataset goes with its memory, and no root is
    # written again: nothing of the dataset's memory is left to describe.
    assert routing_removals == [(DATASET_ID, [DATA_ID_A, DATA_ID_B])]
    assert root_rebuilds == []


@pytest.mark.asyncio
async def test_forget_dataset_memory_skips_records_without_pipeline_status(monkeypatch):
    """Records with no pipeline_status should not cause errors."""
    data_no_status = _make_data_record(DATA_ID_A, None)
    data_empty_status = _make_data_record(DATA_ID_B, {})

    session = _FakeSession([data_no_status, data_empty_status])
    engine = _FakeEngine(session)

    monkeypatch.setattr(
        forget_module,
        "_resolve_dataset_id",
        AsyncMock(return_value=DATASET_ID),
    )
    # The memory helpers enter the dataset database context inside the lock
    # (canonical order, SDK-483); stub it out for these unit tests.
    monkeypatch.setattr(
        forget_module,
        "set_database_global_context_variables",
        lambda *args, **kwargs: _NoOpAsyncContext(),
    )

    with (
        patch.object(
            delete_dataset_nodes_and_edges_module,
            "delete_dataset_nodes_and_edges",
            AsyncMock(return_value=DeletedGraphElements()),
        ),
        patch(
            "cognee.infrastructure.databases.relational.get_relational_engine",
            return_value=engine,
        ),
    ):
        result = await forget_module._forget_dataset_memory(str(DATASET_ID), USER)

    assert result["status"] == "success"
    assert result["data_records_reset"] == 2


# ---------------------------------------------------------------------------
# Tests for _forget_data_memory
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("had_index", [True, False])
async def test_forget_data_memory_clears_graph_and_resets_pipeline(
    monkeypatch, routing_removals, index_removals, root_rebuilds, had_index
):
    """memory_only=True with dataset+data_id clears graph/vector for the item."""
    index_removals.had_index = had_index
    other_dataset_id = str(uuid4())
    pipeline_status = {
        "add_pipeline": {str(DATASET_ID): "COMPLETE"},
        "cognify_pipeline": {str(DATASET_ID): "COMPLETE", other_dataset_id: "COMPLETE"},
    }
    data_record = _make_data_record(DATA_ID_A, pipeline_status)

    session = _FakeSession([data_record])
    engine = _FakeEngine(session)

    mock_delete = AsyncMock()
    monkeypatch.setattr(
        forget_module,
        "_resolve_dataset_id",
        AsyncMock(return_value=DATASET_ID),
    )
    # The memory helpers enter the dataset database context inside the lock
    # (canonical order, SDK-483); stub it out for these unit tests.
    monkeypatch.setattr(
        forget_module,
        "set_database_global_context_variables",
        lambda *args, **kwargs: _NoOpAsyncContext(),
    )

    with (
        patch.object(
            delete_data_nodes_and_edges_module,
            "delete_data_nodes_and_edges",
            mock_delete,
        ),
        patch(
            "cognee.infrastructure.databases.relational.get_relational_engine",
            return_value=engine,
        ),
        patch("sqlalchemy.orm.attributes.flag_modified"),
    ):
        result = await forget_module._forget_data_memory(DATA_ID_A, str(DATASET_ID), USER)

    assert result["status"] == "success"
    assert result["data_id"] == str(DATA_ID_A)
    assert result["dataset_id"] == str(DATASET_ID)

    mock_delete.assert_awaited_once_with(DATASET_ID, DATA_ID_A, USER.id)

    # only cognify status should be reset for this dataset
    assert str(DATASET_ID) not in data_record.pipeline_status["cognify_pipeline"]
    # other cognify dataset entries should remain
    assert other_dataset_id in data_record.pipeline_status["cognify_pipeline"]
    # add pipeline status should remain untouched
    assert str(DATASET_ID) in data_record.pipeline_status["add_pipeline"]
    assert session.committed
    # The item's bucket and the dataset's root, whose text named the item, go
    # with its memory, in the graph and in the routing collection.
    assert routing_removals == [(DATASET_ID, [DATA_ID_A])]
    assert index_removals.calls == [(DATASET_ID, [DATA_ID_A])]
    # The root is then written again from the documents that keep their memory,
    # so a broad query still routes to the dataset before the next improve. A
    # dataset that had no index gets none: routing searches it always.
    assert root_rebuilds == ([(DATASET_ID, USER)] if had_index else [])


@pytest.mark.asyncio
async def test_forget_data_memory_no_record_found(monkeypatch):
    """When data record is not found, should still succeed (graph cleanup done)."""
    session = _FakeSession([])  # No data records
    engine = _FakeEngine(session)

    monkeypatch.setattr(
        forget_module,
        "_resolve_dataset_id",
        AsyncMock(return_value=DATASET_ID),
    )
    # The memory helpers enter the dataset database context inside the lock
    # (canonical order, SDK-483); stub it out for these unit tests.
    monkeypatch.setattr(
        forget_module,
        "set_database_global_context_variables",
        lambda *args, **kwargs: _NoOpAsyncContext(),
    )

    with (
        patch.object(
            delete_data_nodes_and_edges_module,
            "delete_data_nodes_and_edges",
            AsyncMock(),
        ),
        patch(
            "cognee.infrastructure.databases.relational.get_relational_engine",
            return_value=engine,
        ),
    ):
        result = await forget_module._forget_data_memory(DATA_ID_A, str(DATASET_ID), USER)

    assert result["status"] == "success"


# ---------------------------------------------------------------------------
# Routing rows go before the irreversible memory delete
# ---------------------------------------------------------------------------


def _stub_context(monkeypatch):
    monkeypatch.setattr(forget_module, "_resolve_dataset_id", AsyncMock(return_value=DATASET_ID))
    monkeypatch.setattr(
        forget_module,
        "set_database_global_context_variables",
        lambda *args, **kwargs: _NoOpAsyncContext(),
    )


@pytest.mark.asyncio
async def test_forget_dataset_memory_removes_routing_rows_before_deleting_memory(monkeypatch):
    """The routing store can be unreachable; its rows go while the memory is intact."""
    steps = []
    routing = importlib.import_module("cognee.modules.search.dataset_routing")

    async def remove_dataset_routes(dataset_id, document_ids):
        steps.append(("routing", list(document_ids)))

    async def delete_memory(dataset_id, user_id):
        steps.append(("memory",))
        return DeletedGraphElements()

    monkeypatch.setattr(routing, "remove_dataset_routes", remove_dataset_routes)
    _stub_context(monkeypatch)
    session = _FakeSession([_make_data_record(DATA_ID_A, {}), _make_data_record(DATA_ID_B, {})])

    with (
        patch.object(
            delete_dataset_nodes_and_edges_module, "delete_dataset_nodes_and_edges", delete_memory
        ),
        patch(
            "cognee.infrastructure.databases.relational.get_relational_engine",
            return_value=_FakeEngine(session),
        ),
    ):
        await forget_module._forget_dataset_memory(str(DATASET_ID), USER)

    assert steps == [("routing", [DATA_ID_A, DATA_ID_B]), ("memory",)]


@pytest.mark.asyncio
async def test_forget_dataset_memory_keeps_memory_when_the_routing_store_fails(monkeypatch):
    routing = importlib.import_module("cognee.modules.search.dataset_routing")

    async def remove_dataset_routes(dataset_id, document_ids):
        raise ConnectionError("default store down")

    monkeypatch.setattr(routing, "remove_dataset_routes", remove_dataset_routes)
    _stub_context(monkeypatch)
    delete_memory = AsyncMock(return_value=DeletedGraphElements())
    session = _FakeSession([_make_data_record(DATA_ID_A, {"cognify": {str(DATASET_ID): "x"}})])

    with (
        patch.object(
            delete_dataset_nodes_and_edges_module, "delete_dataset_nodes_and_edges", delete_memory
        ),
        patch(
            "cognee.infrastructure.databases.relational.get_relational_engine",
            return_value=_FakeEngine(session),
        ),
        pytest.raises(ConnectionError),
    ):
        await forget_module._forget_dataset_memory(str(DATASET_ID), USER)

    delete_memory.assert_not_awaited()
    assert not session.committed, "pipeline statuses must not be reset while the memory stays"


@pytest.mark.asyncio
async def test_forget_data_memory_removes_the_routing_row_before_deleting_memory(monkeypatch):
    steps = []
    routing = importlib.import_module("cognee.modules.search.dataset_routing")

    async def remove_dataset_routes(dataset_id, document_ids):
        steps.append(("routing", list(document_ids)))

    async def delete_memory(dataset_id, data_id, user_id):
        steps.append(("memory", data_id))
        return DeletedGraphElements()

    monkeypatch.setattr(routing, "remove_dataset_routes", remove_dataset_routes)
    _stub_context(monkeypatch)
    session = _FakeSession([_make_data_record(DATA_ID_A, {})])

    with (
        patch.object(
            delete_data_nodes_and_edges_module, "delete_data_nodes_and_edges", delete_memory
        ),
        patch(
            "cognee.infrastructure.databases.relational.get_relational_engine",
            return_value=_FakeEngine(session),
        ),
    ):
        await forget_module._forget_data_memory(DATA_ID_A, str(DATASET_ID), USER)

    assert steps == [("routing", [DATA_ID_A]), ("memory", DATA_ID_A)]


@pytest.mark.asyncio
async def test_forget_data_memory_keeps_the_graph_when_evidence_cannot_be_deleted(monkeypatch):
    """A retry's graph delete must still find the elements whose sessions it invalidates."""
    steps = []
    routing = importlib.import_module("cognee.modules.search.dataset_routing")
    edge_evidence = importlib.import_module("cognee.modules.provenance.edge_evidence")

    async def remove_dataset_routes(dataset_id, document_ids):
        steps.append(("routing", list(document_ids)))

    async def delete_evidence(dataset_id, data_id):
        raise OSError("relational store unreachable")

    async def delete_memory(dataset_id, data_id, user_id):
        steps.append(("memory", data_id))
        return DeletedGraphElements()

    monkeypatch.setattr(routing, "remove_dataset_routes", remove_dataset_routes)
    monkeypatch.setattr(edge_evidence, "delete_edge_evidence", delete_evidence)
    _stub_context(monkeypatch)
    session = _FakeSession([_make_data_record(DATA_ID_A, {})])

    with (
        patch.object(
            delete_data_nodes_and_edges_module, "delete_data_nodes_and_edges", delete_memory
        ),
        patch(
            "cognee.infrastructure.databases.relational.get_relational_engine",
            return_value=_FakeEngine(session),
        ),
        pytest.raises(OSError),
    ):
        await forget_module._forget_data_memory(DATA_ID_A, str(DATASET_ID), USER)

    assert steps == [("routing", [DATA_ID_A])]


@pytest.mark.asyncio
async def test_delete_data_memory_removes_nothing_without_the_delete_permission(monkeypatch):
    """judge_stored_lessons reaches this with only write: nothing may go before the
    check, not the routing rows, not the evidence, not the graph."""
    from cognee.modules.users.exceptions import PermissionDeniedError

    removed = []
    routing = importlib.import_module("cognee.modules.search.dataset_routing")
    edge_evidence = importlib.import_module("cognee.modules.provenance.edge_evidence")

    async def record(name):
        async def step(*args, **kwargs):
            removed.append(name)
            return DeletedGraphElements()

        return step

    monkeypatch.setattr(routing, "remove_dataset_routes", await record("routing"))
    monkeypatch.setattr(edge_evidence, "delete_edge_evidence", await record("evidence"))
    monkeypatch.setattr(
        delete_data_nodes_and_edges_module, "delete_data_nodes_and_edges", await record("graph")
    )
    monkeypatch.setattr(
        authorized_dataset_module,
        "get_authorized_dataset",
        AsyncMock(side_effect=PermissionDeniedError("no delete")),
    )
    _stub_context(monkeypatch)

    with pytest.raises(PermissionDeniedError):
        await forget_module.delete_data_memory(DATASET_ID, DATA_ID_A, USER)

    assert removed == []


# ---------------------------------------------------------------------------
# Tests for forget() routing with memory_only
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_forget_memory_only_without_dataset_raises(monkeypatch):
    """memory_only=True without dataset should raise ValueError."""
    monkeypatch.setattr(
        forget_module,
        "_forget_dataset_memory",
        AsyncMock(),
    )

    with (
        patch("cognee.shared.utils.send_telemetry", lambda *a, **kw: None),
        patch.object(serve_state_module, "get_remote_client", return_value=None),
        patch("cognee.low_level.setup", AsyncMock()),
        patch("cognee.modules.users.methods.get_default_user", AsyncMock(return_value=USER)),
        patch.object(forget_module, "_resolve_dataset_id", AsyncMock(return_value=DATASET_ID)),
        patch.object(
            forget_module, "set_database_global_context_variables", return_value=_NoOpAsyncContext()
        ),
        pytest.raises(ValueError, match="memory_only requires dataset or dataset_id"),
    ):
        await forget_module.forget(memory_only=True)


@pytest.mark.asyncio
async def test_forget_routes_to_dataset_memory(monkeypatch):
    """memory_only=True with dataset routes to _forget_dataset_memory."""
    mock_forget_dataset_memory = AsyncMock(
        return_value={"status": "success", "dataset_id": str(DATASET_ID), "data_records_reset": 1}
    )
    monkeypatch.setattr(
        forget_module,
        "_forget_dataset_memory",
        mock_forget_dataset_memory,
    )

    with (
        patch("cognee.shared.utils.send_telemetry", lambda *a, **kw: None),
        patch.object(serve_state_module, "get_remote_client", return_value=None),
        patch("cognee.low_level.setup", AsyncMock()),
        patch("cognee.modules.users.methods.get_default_user", AsyncMock(return_value=USER)),
        patch.object(forget_module, "_resolve_dataset_id", AsyncMock(return_value=DATASET_ID)),
        patch.object(
            forget_module, "set_database_global_context_variables", return_value=_NoOpAsyncContext()
        ),
    ):
        result = await forget_module.forget(dataset="my-dataset", memory_only=True)

    assert result["status"] == "success"
    mock_forget_dataset_memory.assert_awaited_once_with("my-dataset", USER)


@pytest.mark.asyncio
async def test_forget_routes_to_data_memory(monkeypatch):
    """memory_only=True with dataset+data_id routes to _forget_data_memory."""
    mock_forget_data_memory = AsyncMock(
        return_value={"status": "success", "data_id": str(DATA_ID_A), "dataset_id": str(DATASET_ID)}
    )
    monkeypatch.setattr(
        forget_module,
        "_forget_data_memory",
        mock_forget_data_memory,
    )

    with (
        patch("cognee.shared.utils.send_telemetry", lambda *a, **kw: None),
        patch.object(serve_state_module, "get_remote_client", return_value=None),
        patch("cognee.low_level.setup", AsyncMock()),
        patch("cognee.modules.users.methods.get_default_user", AsyncMock(return_value=USER)),
        patch.object(forget_module, "_resolve_dataset_id", AsyncMock(return_value=DATASET_ID)),
        patch.object(
            forget_module, "set_database_global_context_variables", return_value=_NoOpAsyncContext()
        ),
    ):
        result = await forget_module.forget(
            dataset="my-dataset", data_id=DATA_ID_A, memory_only=True
        )

    assert result["status"] == "success"
    mock_forget_data_memory.assert_awaited_once_with(DATA_ID_A, "my-dataset", USER)


# ---------------------------------------------------------------------------
# Tests for telemetry target labels
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_forget_telemetry_target_labels(monkeypatch):
    """Verify correct telemetry target strings for memory_only combinations."""
    captured_targets = []

    def fake_telemetry(_event, _user, additional_properties=None):
        if additional_properties:
            captured_targets.append(additional_properties.get("target"))

    monkeypatch.setattr(
        forget_module,
        "_forget_dataset_memory",
        AsyncMock(return_value={"status": "success", "dataset_id": "x", "data_records_reset": 0}),
    )
    monkeypatch.setattr(
        forget_module,
        "_forget_data_memory",
        AsyncMock(return_value={"status": "success", "data_id": "x", "dataset_id": "x"}),
    )

    with (
        patch("cognee.shared.utils.send_telemetry", fake_telemetry),
        patch.object(serve_state_module, "get_remote_client", return_value=None),
        patch("cognee.low_level.setup", AsyncMock()),
        patch("cognee.modules.users.methods.get_default_user", AsyncMock(return_value=USER)),
        patch.object(forget_module, "_resolve_dataset_id", AsyncMock(return_value=DATASET_ID)),
        patch.object(
            forget_module, "set_database_global_context_variables", return_value=_NoOpAsyncContext()
        ),
    ):
        await forget_module.forget(dataset="ds", memory_only=True)
        await forget_module.forget(dataset="ds", data_id=DATA_ID_A, memory_only=True)

    assert captured_targets == ["dataset_memory_only", "data_item_memory_only"]
