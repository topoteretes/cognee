import importlib
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from cognee.infrastructure.databases.graph.get_graph_engine import (
    is_corrupt_graph_store_open_error,
)

dataset_graph_delete = (
    sys.modules["cognee.modules.graph.methods.delete_dataset_nodes_and_edges"]
    if "cognee.modules.graph.methods.delete_dataset_nodes_and_edges" in sys.modules
    else (importlib.import_module("cognee.modules.graph.methods.delete_dataset_nodes_and_edges"))
)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            (
                "Runtime exception: Unable to open database. "
                "The file is not a valid Lbug database file!"
            ),
            True,
        ),
        ("Database file is corrupt", True),
        ("Unable to open database: permission denied", False),
        ("Connection refused while opening graph database", False),
        ("Unexpected graph traversal failure", False),
    ],
)
def test_corrupt_graph_store_open_error_classifier(message, expected):
    assert is_corrupt_graph_store_open_error(RuntimeError(message)) is expected


@pytest.mark.asyncio
async def test_dataset_delete_falls_back_for_corrupt_graph_open():
    dataset_id = uuid4()
    user_id = uuid4()
    owner_id = uuid4()
    user = SimpleNamespace(id=user_id)
    dataset = SimpleNamespace(id=dataset_id, owner_id=owner_id)

    with (
        patch.object(dataset_graph_delete, "get_user", AsyncMock(return_value=user)),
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
            lambda: SimpleNamespace(system_root_directory="/tmp/cognee"),
        ),
        patch.object(
            dataset_graph_delete,
            "delete_dataset_related_nodes",
            AsyncMock(),
        ) as delete_nodes,
        patch.object(
            dataset_graph_delete,
            "delete_dataset_related_edges",
            AsyncMock(),
        ) as delete_edges,
    ):
        result = await dataset_graph_delete.delete_dataset_nodes_and_edges(dataset_id, user_id)

    assert result.node_ids == set()
    assert result.edge_ids == set()
    delete_nodes.assert_awaited_once_with(dataset_id)
    delete_edges.assert_awaited_once_with(dataset_id)


@pytest.mark.asyncio
async def test_dataset_delete_does_not_swallow_unrelated_graph_open_error():
    dataset_id = uuid4()
    user_id = uuid4()
    user = SimpleNamespace(id=user_id)
    dataset = SimpleNamespace(id=dataset_id, owner_id=user_id)

    with (
        patch.object(dataset_graph_delete, "get_user", AsyncMock(return_value=user)),
        patch.object(
            dataset_graph_delete,
            "get_authorized_dataset",
            AsyncMock(return_value=dataset),
        ),
        patch.object(
            dataset_graph_delete,
            "get_unified_engine",
            AsyncMock(side_effect=RuntimeError("Unable to open database: permission denied")),
        ),
        patch.object(
            dataset_graph_delete,
            "delete_dataset_related_nodes",
            AsyncMock(),
        ) as delete_nodes,
        patch.object(
            dataset_graph_delete,
            "delete_dataset_related_edges",
            AsyncMock(),
        ) as delete_edges,
        pytest.raises(RuntimeError, match="permission denied"),
    ):
        await dataset_graph_delete.delete_dataset_nodes_and_edges(dataset_id, user_id)

    delete_nodes.assert_not_awaited()
    delete_edges.assert_not_awaited()
