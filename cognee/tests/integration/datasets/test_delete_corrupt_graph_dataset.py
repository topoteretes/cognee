"""Deleting a dataset whose Ladybug store is damaged, using real store files (FR-0030, FR-0036)."""

import importlib
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from cognee.infrastructure.databases.graph.ladybug.adapter import LadybugAdapter
from cognee.infrastructure.databases.provenance import make_chunk_source_ref_key
from cognee.infrastructure.databases.unified.capabilities import EngineCapability
from cognee.infrastructure.databases.unified.unified_store_engine import UnifiedStoreEngine

datasets_module = importlib.import_module("cognee.api.v1.datasets.datasets")
data_methods_module = importlib.import_module("cognee.modules.data.methods")
search_operations_module = importlib.import_module("cognee.modules.search.operations")
dataset_graph_delete = importlib.import_module(
    "cognee.modules.graph.methods.delete_dataset_nodes_and_edges"
)


class _NoopContextManager:
    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


def _not_a_database(content: bytes) -> bytes:
    return b"not a ladybug database"


def _zeroed_header(content: bytes) -> bytes:
    return bytes(4096) + content[4096:]


def _zeroed_middle(content: bytes) -> bytes:
    start, end = len(content) // 3, 2 * len(content) // 3
    return content[:start] + bytes(end - start) + content[end:]


def _truncated(content: bytes) -> bytes:
    return content[: len(content) // 2]


async def _write_store(path, dataset_id):
    graph = LadybugAdapter(str(path))
    try:
        for _ in range(4):
            nodes = [
                SimpleNamespace(
                    id=str(uuid4()), name=f"node-{index}", type="Entity", text="x" * 500
                )
                for index in range(200)
            ]
            ref = make_chunk_source_ref_key(dataset_id, uuid4(), uuid4())
            await graph.add_nodes(nodes, source_ref_key=ref, pipeline_run_id=str(uuid4()))
    finally:
        await graph.close()


async def _delete_damaged_dataset(tmp_path, damage):
    """Run ``empty_dataset`` on a damaged store. Returns the mocks that record what was removed."""
    dataset_id, owner_id = uuid4(), uuid4()
    user = SimpleNamespace(id=uuid4())
    dataset = SimpleNamespace(id=dataset_id, owner_id=owner_id)
    store = tmp_path / f"{dataset_id}.lbug"
    await _write_store(store, dataset_id)
    store.write_bytes(damage(store.read_bytes()))

    opened = []

    async def open_graph():
        if not opened:
            opened.append(LadybugAdapter(str(store)))
        return opened[0]

    async def open_unified():
        return UnifiedStoreEngine(
            graph_engine=await open_graph(),
            vector_engine=AsyncMock(),
            capabilities=EngineCapability.GRAPH | EngineCapability.VECTOR,
        )

    removed = SimpleNamespace(dataset=AsyncMock(), nodes=AsyncMock(), edges=AsyncMock())
    replacements = [
        (datasets_module, "get_authorized_dataset", AsyncMock(return_value=dataset)),
        (datasets_module, "dataset_lock", _NoopContextManager),
        (datasets_module, "set_database_global_context_variables", _NoopContextManager),
        (datasets_module, "_invalidate_sessions_for_dataset_nonfatal", AsyncMock()),
        (datasets_module, "_invalidate_sessions_for_deleted_data_nonfatal", AsyncMock()),
        (datasets_module, "tombstone_dataset", AsyncMock()),
        (search_operations_module, "delete_dataset_search_history", AsyncMock()),
        (data_methods_module, "delete_dataset", removed.dataset),
        (dataset_graph_delete, "get_user", AsyncMock(return_value=user)),
        (dataset_graph_delete, "get_authorized_dataset", AsyncMock(return_value=dataset)),
        (dataset_graph_delete, "_existing_dataset_database", AsyncMock(return_value=None)),
        (dataset_graph_delete, "backend_access_control_enabled", lambda: True),
        (dataset_graph_delete, "get_graph_engine", open_graph),
        (dataset_graph_delete, "get_unified_engine", open_unified),
        (
            dataset_graph_delete,
            "get_graph_context_config",
            lambda: {"graph_database_provider": "ladybug"},
        ),
        (dataset_graph_delete, "delete_dataset_related_nodes", removed.nodes),
        (dataset_graph_delete, "delete_dataset_related_edges", removed.edges),
    ]
    error = None
    with ExitStack() as stack:
        for target, name, replacement in replacements:
            stack.enter_context(patch.object(target, name, replacement))
        try:
            await datasets_module.datasets.empty_dataset(dataset_id, user)
        except RuntimeError as raised:
            error = raised
    for graph in opened:
        await graph.close()
    return removed, error


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", [_not_a_database, _zeroed_header, _zeroed_middle])
async def test_delete_continues_when_the_store_is_provably_corrupt(tmp_path, damage):
    removed, error = await _delete_damaged_dataset(tmp_path, damage)

    assert error is None
    removed.nodes.assert_awaited_once()
    removed.edges.assert_awaited_once()
    removed.dataset.assert_awaited_once()


@pytest.mark.asyncio
async def test_delete_stops_when_the_store_may_still_be_checkpointing(tmp_path):
    # Ladybug reports a short file as "may be checkpointing; please retry later", so it is
    # not proof of corruption and nothing may be removed.
    removed, error = await _delete_damaged_dataset(tmp_path, _truncated)

    assert error is not None
    assert "retry later" in str(error)
    removed.nodes.assert_not_awaited()
    removed.edges.assert_not_awaited()
    removed.dataset.assert_not_awaited()
