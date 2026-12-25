import importlib
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from cognee.infrastructure.databases.graph.get_graph_engine import (
    is_corrupt_graph_store_open_error,
)
from cognee.infrastructure.databases.unified.capabilities import EngineCapability
from cognee.infrastructure.databases.unified.unified_store_engine import UnifiedStoreEngine

dataset_graph_delete = (
    sys.modules["cognee.modules.graph.methods.delete_dataset_nodes_and_edges"]
    if "cognee.modules.graph.methods.delete_dataset_nodes_and_edges" in sys.modules
    else (importlib.import_module("cognee.modules.graph.methods.delete_dataset_nodes_and_edges"))
)


@pytest.fixture(autouse=True)
def _one_store_per_dataset(monkeypatch):
    # The corruption fallback needs per-dataset stores. Other test modules switch access
    # control off for the whole session, so do not depend on the environment.
    monkeypatch.setattr(dataset_graph_delete, "backend_access_control_enabled", lambda: True)


@pytest.fixture(autouse=True)
def mock_graph_engine_open():
    with (
        patch.object(dataset_graph_delete, "get_graph_engine", AsyncMock(), create=True),
        patch.object(
            dataset_graph_delete, "_existing_dataset_database", AsyncMock(return_value=None)
        ),
    ):
        yield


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
        ("idx: 0 of the DiskArray; The database file may be corrupted", True),
        (
            (
                "Runtime exception: Cannot read PIP page 1196769868 from disk: out of bounds "
                "for file with 3246 pages. The database file may be corrupted."
            ),
            True,
        ),
        (
            (
                "Runtime exception: Cannot read checkpoint: header expects 3246 database pages, "
                "but the file has 1623 pages. The database may be checkpointing; please retry later."
            ),
            False,
        ),
        (
            (
                "Checkpoint failed after its commit record may have reached storage "
                "IO exception: Cannot read from file: 9882ca2f.lbug.shadow "
                "numBytesRead: 0 numBytesToRead: 4096"
            ),
            False,
        ),
        ("Unable to open database: permission denied", False),
        ("Database is locked", False),
        ("Connection refused while opening graph database", False),
        ("Unexpected graph traversal failure", False),
        ("Unable to read graph metadata: network timeout", False),
        ("Cannot read from file: /tmp/test.lbug: Permission denied", False),
        ("Cannot read from file: /tmp/test.lbug: Input/output error", False),
        ("Cannot read from file: /tmp/test.lbug: No such file or directory", False),
        ("Cannot read from file: /tmp/test.lbug: Read-only file system", False),
        ("Cannot read from file: /tmp/test.lbug: Resource temporarily unavailable", False),
        ("DiskArray access failed: database is locked", False),
        ("Checkpoint failed", False),
        ("WAL is in panic state", False),
        ("idx: 0 of the DiskArray; database file may be corrupted: Permission denied", False),
        ("Database file is corrupt: operation not permitted", False),
        ("Database file is corrupt: I/O error", False),
        ("Database file is corrupt: failed to acquire lock", False),
        ("Database file is corrupt: network is unreachable", False),
        ("Cannot read from file: /tmp/test.other numBytesRead: 0 numBytesToRead: 4096", False),
    ],
)
def test_corrupt_graph_store_open_error_classifier(message, expected):
    assert is_corrupt_graph_store_open_error(RuntimeError(message)) is expected


def test_corrupt_graph_store_classifier_rejects_os_error_even_with_corruption_text():
    error = PermissionError("Database file is corrupt")
    assert not is_corrupt_graph_store_open_error(error)


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "extension"), [("ladybug", ".lbug"), ("kuzu", ".pkl")])
async def test_dataset_delete_falls_back_for_corrupt_graph_open(provider, extension):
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
            "get_graph_engine",
            AsyncMock(
                side_effect=RuntimeError(
                    "Runtime exception: Unable to open database. "
                    "The file is not a valid Lbug database file!"
                )
            ),
        ),
        patch.object(
            dataset_graph_delete,
            "get_graph_context_config",
            lambda: {"graph_database_provider": provider},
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
        patch.object(dataset_graph_delete.logger, "warning") as warning,
    ):
        result = await dataset_graph_delete.delete_dataset_nodes_and_edges(
            dataset_id, user_id, allow_missing_storage=True
        )

    assert result.node_ids == set()
    assert result.edge_ids == set()
    delete_nodes.assert_awaited_once_with(dataset_id)
    delete_edges.assert_awaited_once_with(dataset_id)
    assert f"{dataset_id}{extension}" in warning.call_args.args


@pytest.mark.asyncio
async def test_dataset_delete_propagates_relational_corruption_error():
    dataset_id = uuid4()
    user_id = uuid4()
    user = SimpleNamespace(id=user_id)
    dataset = SimpleNamespace(id=dataset_id, owner_id=user_id)
    unified = SimpleNamespace(supports_graph_provenance_delete=lambda: False)
    error = RuntimeError("Database file is corrupt")

    with (
        patch.object(dataset_graph_delete, "get_user", AsyncMock(return_value=user)),
        patch.object(
            dataset_graph_delete, "get_authorized_dataset", AsyncMock(return_value=dataset)
        ),
        patch.object(dataset_graph_delete, "get_unified_engine", AsyncMock(return_value=unified)),
        patch.object(dataset_graph_delete, "backend_access_control_enabled", lambda: False),
        patch.object(
            dataset_graph_delete, "get_global_dataset_related_nodes", AsyncMock(side_effect=error)
        ),
        patch.object(
            dataset_graph_delete,
            "get_graph_context_config",
            lambda: {"graph_database_provider": "ladybug"},
        ),
        patch.object(dataset_graph_delete, "delete_dataset_related_nodes", AsyncMock()) as nodes,
        patch.object(dataset_graph_delete, "delete_dataset_related_edges", AsyncMock()) as edges,
        pytest.raises(RuntimeError, match="Database file is corrupt"),
    ):
        await dataset_graph_delete.delete_dataset_nodes_and_edges(dataset_id, user_id)

    nodes.assert_not_awaited()
    edges.assert_not_awaited()


@pytest.mark.asyncio
async def test_dataset_delete_propagates_vector_corruption_error():
    dataset_id = uuid4()
    user_id = uuid4()
    user = SimpleNamespace(id=user_id)
    dataset = SimpleNamespace(id=dataset_id, owner_id=user_id)
    unified = SimpleNamespace(
        graph=object(),
        supports_graph_provenance_delete=lambda: True,
        delete_by_dataset_id=AsyncMock(side_effect=RuntimeError("Database file is corrupt")),
    )
    with (
        patch.object(dataset_graph_delete, "get_user", AsyncMock(return_value=user)),
        patch.object(
            dataset_graph_delete, "get_authorized_dataset", AsyncMock(return_value=dataset)
        ),
        patch.object(dataset_graph_delete, "get_unified_engine", AsyncMock(return_value=unified)),
        patch.object(
            dataset_graph_delete, "stores_provenance_in_graph", AsyncMock(return_value=True)
        ),
        patch.object(
            dataset_graph_delete,
            "get_graph_context_config",
            lambda: {"graph_database_provider": "ladybug"},
        ),
        patch.object(dataset_graph_delete, "delete_dataset_related_nodes", AsyncMock()) as nodes,
        patch.object(dataset_graph_delete, "delete_dataset_related_edges", AsyncMock()) as edges,
        pytest.raises(RuntimeError, match="Database file is corrupt"),
    ):
        await dataset_graph_delete.delete_dataset_nodes_and_edges(dataset_id, user_id)

    nodes.assert_not_awaited()
    edges.assert_not_awaited()


@pytest.mark.asyncio
async def test_dataset_delete_propagates_vector_initialization_corruption():
    dataset_id = uuid4()
    user_id = uuid4()
    user = SimpleNamespace(id=user_id)
    dataset = SimpleNamespace(id=dataset_id, owner_id=user_id)
    with (
        patch.object(dataset_graph_delete, "get_user", AsyncMock(return_value=user)),
        patch.object(
            dataset_graph_delete, "get_authorized_dataset", AsyncMock(return_value=dataset)
        ),
        patch.object(
            dataset_graph_delete,
            "get_unified_engine",
            AsyncMock(side_effect=RuntimeError("Database file is corrupt")),
        ),
        patch.object(
            dataset_graph_delete,
            "get_graph_context_config",
            lambda: {"graph_database_provider": "ladybug"},
        ),
        patch.object(dataset_graph_delete, "delete_dataset_related_nodes", AsyncMock()) as nodes,
        patch.object(dataset_graph_delete, "delete_dataset_related_edges", AsyncMock()) as edges,
        pytest.raises(RuntimeError, match="Database file is corrupt"),
    ):
        await dataset_graph_delete.delete_dataset_nodes_and_edges(dataset_id, user_id)

    nodes.assert_not_awaited()
    edges.assert_not_awaited()


@pytest.mark.asyncio
async def test_dataset_delete_uses_context_provider_for_corruption_fallback():
    dataset_id = uuid4()
    user_id = uuid4()
    user = SimpleNamespace(id=user_id)
    dataset = SimpleNamespace(id=dataset_id, owner_id=user_id)
    error = RuntimeError("Database file is corrupt")
    with (
        patch.object(dataset_graph_delete, "get_user", AsyncMock(return_value=user)),
        patch.object(
            dataset_graph_delete, "get_authorized_dataset", AsyncMock(return_value=dataset)
        ),
        patch.object(dataset_graph_delete, "get_graph_engine", AsyncMock(side_effect=error)),
        patch.object(dataset_graph_delete, "get_unified_engine", AsyncMock(side_effect=error)),
        patch.object(
            dataset_graph_delete,
            "get_graph_config",
            lambda: SimpleNamespace(graph_database_provider="ladybug"),
            create=True,
        ),
        patch.object(
            dataset_graph_delete,
            "get_graph_context_config",
            lambda: {"graph_database_provider": "neo4j"},
            create=True,
        ),
        patch.object(dataset_graph_delete, "delete_dataset_related_nodes", AsyncMock()) as nodes,
        patch.object(dataset_graph_delete, "delete_dataset_related_edges", AsyncMock()) as edges,
        pytest.raises(RuntimeError, match="Database file is corrupt"),
    ):
        await dataset_graph_delete.delete_dataset_nodes_and_edges(dataset_id, user_id)

    nodes.assert_not_awaited()
    edges.assert_not_awaited()


@pytest.mark.asyncio
async def test_dataset_delete_falls_back_for_read_time_corruption():
    dataset_id = uuid4()
    user_id = uuid4()
    user = SimpleNamespace(id=user_id)
    dataset = SimpleNamespace(id=dataset_id, owner_id=user_id)

    graph = SimpleNamespace(
        get_graph_metadata=AsyncMock(
            side_effect=RuntimeError("idx: 0 of the DiskArray: The database file may be corrupted")
        )
    )
    unified = SimpleNamespace(graph=graph, supports_graph_provenance_delete=lambda: True)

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
            AsyncMock(return_value=unified),
        ),
        patch.object(
            dataset_graph_delete,
            "get_graph_context_config",
            lambda: {"graph_database_provider": "ladybug"},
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
        result = await dataset_graph_delete.delete_dataset_nodes_and_edges(
            dataset_id, user_id, allow_missing_storage=True
        )

    assert result.node_ids == set()
    assert result.edge_ids == set()
    graph.get_graph_metadata.assert_awaited_once()
    delete_nodes.assert_awaited_once_with(dataset_id)
    delete_edges.assert_awaited_once_with(dataset_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "corrupt"),
    [
        ("idx: 0 of the DiskArray: The database file may be corrupted", True),
        ("Cannot read from file: /tmp/test.lbug: Permission denied", False),
        ("Cannot read from file: /tmp/test.lbug: database is locked", False),
    ],
)
async def test_dataset_delete_handles_graph_provenance_read_errors(message, corrupt):
    dataset_id = uuid4()
    user_id = uuid4()
    user = SimpleNamespace(id=user_id)
    dataset = SimpleNamespace(id=dataset_id, owner_id=user_id)
    graph = SimpleNamespace(
        find_node_source_refs_by_dataset=AsyncMock(return_value={}),
        find_edge_source_refs_by_dataset=AsyncMock(return_value={}),
        get_node_delete_data=AsyncMock(return_value={}),
        get_edge_delete_data=AsyncMock(side_effect=RuntimeError(message)),
    )
    unified = UnifiedStoreEngine(
        graph_engine=graph,
        vector_engine=object(),
        capabilities=EngineCapability.GRAPH | EngineCapability.VECTOR,
    )
    with (
        patch.object(dataset_graph_delete, "get_user", AsyncMock(return_value=user)),
        patch.object(
            dataset_graph_delete, "get_authorized_dataset", AsyncMock(return_value=dataset)
        ),
        patch.object(dataset_graph_delete, "get_unified_engine", AsyncMock(return_value=unified)),
        patch.object(
            dataset_graph_delete, "stores_provenance_in_graph", AsyncMock(return_value=True)
        ),
        patch.object(
            dataset_graph_delete,
            "get_graph_context_config",
            lambda: {"graph_database_provider": "ladybug"},
        ),
        patch.object(
            dataset_graph_delete,
            "get_base_config",
            lambda: SimpleNamespace(system_root_directory="/tmp/cognee"),
        ),
        patch.object(dataset_graph_delete, "delete_dataset_related_nodes", AsyncMock()) as nodes,
        patch.object(dataset_graph_delete, "delete_dataset_related_edges", AsyncMock()) as edges,
    ):
        if corrupt:
            await dataset_graph_delete.delete_dataset_nodes_and_edges(
                dataset_id, user_id, allow_missing_storage=True
            )
        else:
            with pytest.raises(RuntimeError, match="Permission denied|database is locked"):
                await dataset_graph_delete.delete_dataset_nodes_and_edges(
                    dataset_id, user_id, allow_missing_storage=True
                )

    graph.get_edge_delete_data.assert_awaited_once()
    if corrupt:
        nodes.assert_awaited_once_with(dataset_id)
        edges.assert_awaited_once_with(dataset_id)
    else:
        nodes.assert_not_awaited()
        edges.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("allow_missing_storage", "isolated"), [(False, True), (True, False)])
async def test_corruption_does_not_skip_cleanup_for_shared_or_partial_deletion(
    allow_missing_storage, isolated
):
    dataset_id = uuid4()
    user_id = uuid4()
    user = SimpleNamespace(id=user_id)
    dataset = SimpleNamespace(id=dataset_id, owner_id=user_id)
    error = RuntimeError("The file is not a valid Lbug database file")
    with (
        patch.object(dataset_graph_delete, "get_user", AsyncMock(return_value=user)),
        patch.object(
            dataset_graph_delete, "get_authorized_dataset", AsyncMock(return_value=dataset)
        ),
        patch.object(dataset_graph_delete, "get_graph_engine", AsyncMock(side_effect=error)),
        patch.object(dataset_graph_delete, "backend_access_control_enabled", lambda: isolated),
        patch.object(
            dataset_graph_delete,
            "get_graph_context_config",
            lambda: {"graph_database_provider": "ladybug"},
        ),
        patch.object(dataset_graph_delete, "delete_dataset_related_nodes", AsyncMock()) as nodes,
        patch.object(dataset_graph_delete, "delete_dataset_related_edges", AsyncMock()) as edges,
        pytest.raises(RuntimeError, match="not a valid Lbug database file"),
    ):
        await dataset_graph_delete.delete_dataset_nodes_and_edges(
            dataset_id, user_id, allow_missing_storage=allow_missing_storage
        )

    nodes.assert_not_awaited()
    edges.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "message"),
    [
        ("ladybug", "Cannot read from file: /tmp/test.lbug: Permission denied"),
        ("ladybug", "Cannot read from file: /tmp/test.lbug: Input/output error"),
        ("ladybug", "DiskArray access failed: database is locked"),
        ("neo4j", "idx: 0 of the DiskArray: The database file may be corrupted"),
    ],
)
async def test_dataset_delete_propagates_graph_read_errors(provider, message):
    dataset_id = uuid4()
    user_id = uuid4()
    user = SimpleNamespace(id=user_id)
    dataset = SimpleNamespace(id=dataset_id, owner_id=user_id)
    graph = SimpleNamespace(get_graph_metadata=AsyncMock(side_effect=RuntimeError(message)))
    unified = SimpleNamespace(graph=graph, supports_graph_provenance_delete=lambda: True)

    with (
        patch.object(dataset_graph_delete, "get_user", AsyncMock(return_value=user)),
        patch.object(
            dataset_graph_delete, "get_authorized_dataset", AsyncMock(return_value=dataset)
        ),
        patch.object(dataset_graph_delete, "get_unified_engine", AsyncMock(return_value=unified)),
        patch.object(
            dataset_graph_delete,
            "get_graph_context_config",
            lambda: {"graph_database_provider": provider},
        ),
        patch.object(dataset_graph_delete, "delete_dataset_related_nodes", AsyncMock()) as nodes,
        patch.object(dataset_graph_delete, "delete_dataset_related_edges", AsyncMock()) as edges,
        pytest.raises(RuntimeError, match=message.replace(".", r"\.")),
    ):
        await dataset_graph_delete.delete_dataset_nodes_and_edges(dataset_id, user_id)

    graph.get_graph_metadata.assert_awaited_once()
    nodes.assert_not_awaited()
    edges.assert_not_awaited()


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
