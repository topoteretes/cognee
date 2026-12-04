import importlib
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

datasets_module = importlib.import_module("cognee.api.v1.datasets.datasets")
data_methods_module = importlib.import_module("cognee.modules.data.methods")
search_operations_module = importlib.import_module("cognee.modules.search.operations")
dataset_graph_delete = (
    sys.modules["cognee.modules.graph.methods.delete_dataset_nodes_and_edges"]
    if "cognee.modules.graph.methods.delete_dataset_nodes_and_edges" in sys.modules
    else (importlib.import_module("cognee.modules.graph.methods.delete_dataset_nodes_and_edges"))
)


class _NoopContextManager:
    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


@pytest.mark.asyncio
async def test_empty_dataset_continues_after_corrupt_ladybug_open(tmp_path):
    dataset_id = uuid4()
    user_id = uuid4()
    owner_id = uuid4()
    user = SimpleNamespace(id=user_id)
    dataset = SimpleNamespace(id=dataset_id, owner_id=owner_id)
    corrupt_graph_file = tmp_path / f"{dataset_id}.lbug"
    corrupt_graph_file.write_bytes(b"not a ladybug database")

    async def remove_dataset(_dataset):
        corrupt_graph_file.unlink(missing_ok=True)
        return {"status": "success"}

    with (
        patch.object(
            datasets_module,
            "get_authorized_dataset",
            AsyncMock(return_value=dataset),
        ),
        patch.object(datasets_module, "dataset_lock", _NoopContextManager),
        patch.object(
            datasets_module,
            "set_database_global_context_variables",
            _NoopContextManager,
        ),
        patch.object(
            search_operations_module,
            "delete_dataset_search_history",
            AsyncMock(),
        ),
        patch.object(
            datasets_module,
            "_invalidate_sessions_for_dataset_nonfatal",
            AsyncMock(),
        ),
        patch.object(
            datasets_module,
            "_invalidate_sessions_for_deleted_data_nonfatal",
            AsyncMock(),
        ),
        patch.object(datasets_module, "tombstone_dataset", AsyncMock()),
        patch.object(
            data_methods_module,
            "delete_dataset",
            AsyncMock(side_effect=remove_dataset),
        ),
        patch.object(
            datasets_module,
            "delete_dataset_nodes_and_edges",
            AsyncMock(side_effect=dataset_graph_delete.delete_dataset_nodes_and_edges),
        ),
        patch.object(
            dataset_graph_delete,
            "get_user",
            AsyncMock(return_value=user),
        ),
        patch.object(
            dataset_graph_delete,
            "get_authorized_dataset",
            AsyncMock(return_value=dataset),
        ),
        patch.object(
            dataset_graph_delete,
            "get_unified_engine",
            AsyncMock(
                side_effect=RuntimeError(
                    "Runtime exception: Unable to open database. "
                    "The file is not a valid Lbug database file!"
                )
            ),
        ),
        patch.object(
            dataset_graph_delete,
            "get_graph_config",
            lambda: SimpleNamespace(graph_database_provider="ladybug"),
        ),
        patch.object(
            dataset_graph_delete,
            "get_base_config",
            lambda: SimpleNamespace(system_root_directory=str(tmp_path)),
        ),
        patch.object(
            dataset_graph_delete,
            "delete_dataset_related_nodes",
            AsyncMock(),
        ),
        patch.object(
            dataset_graph_delete,
            "delete_dataset_related_edges",
            AsyncMock(),
        ),
    ):
        result = await datasets_module.datasets.empty_dataset(dataset_id, user)

    assert result == {"status": "success"}
    assert not corrupt_graph_file.exists()
