import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

import cognee.infrastructure.databases.dataset_database_handler

handler_module = importlib.import_module(
    "cognee.infrastructure.databases.graph.ladybug.LadybugDatasetDatabaseHandler"
)
LadybugDatasetDatabaseHandler = handler_module.LadybugDatasetDatabaseHandler


@pytest.mark.asyncio
async def test_delete_dataset_removes_checkpoint_sidecars_without_primary(monkeypatch, tmp_path):
    owner_id = uuid4()
    graph_db_name = f"{uuid4()}.lbug"
    databases_path = tmp_path / "databases" / str(owner_id)
    databases_path.mkdir(parents=True)
    sidecars = [
        f"{graph_db_name}.checkpoint.intent.lock",
        f"{graph_db_name}.wal.checkpoint",
        f"{graph_db_name}.checkpoint.apply.lock",
        f"{graph_db_name}.lock",
        f"{graph_db_name}.wal",
    ]
    for file_name in sidecars:
        (databases_path / file_name).write_text("leftover")
    unrelated = databases_path / f"{graph_db_name}-other.lbug"
    unrelated.write_text("keep")

    monkeypatch.setattr(
        handler_module,
        "get_base_config",
        lambda: SimpleNamespace(system_root_directory=str(tmp_path)),
    )
    monkeypatch.setattr(
        handler_module,
        "graph_engine_cache",
        SimpleNamespace(aevict_for_database=AsyncMock()),
    )

    await LadybugDatasetDatabaseHandler.delete_dataset(
        SimpleNamespace(owner_id=owner_id, graph_database_name=graph_db_name)
    )

    assert not any((databases_path / file_name).exists() for file_name in sidecars)
    assert unrelated.exists()
