"""``codegraph_config={"index_vectors": True}`` reaches the code graph load of both routes.

The CODE and CODE_REPO adapters build the graph only by default, since
``SearchType.CODE`` reads the graph; ``index_vectors`` also embeds the code facts.
"""

import importlib
import json
from contextlib import asynccontextmanager
from io import StringIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

code_files = importlib.import_module("cognee.tasks.code_graph.code_files")
code_repo = importlib.import_module("cognee.tasks.code_graph.code_repo")
cluster = importlib.import_module("cognee.tasks.code_graph.cluster")
extract = importlib.import_module("cognee.tasks.code_graph.extract_code_graph")
open_data_file_module = importlib.import_module("cognee.infrastructure.files.utils.open_data_file")


@pytest.fixture
def load(monkeypatch):
    load = AsyncMock()
    monkeypatch.setattr(extract, "load_code_graph", load)
    return load


def _stored(monkeypatch, content):
    @asynccontextmanager
    async def open_data_file(*_args, **_kwargs):
        yield StringIO(content)

    monkeypatch.setattr(open_data_file_module, "open_data_file", open_data_file)


@pytest.mark.asyncio
@pytest.mark.parametrize("index_vectors", [False, True])
async def test_code_file_route(load, monkeypatch, index_vectors):
    _stored(monkeypatch, "def a():\n    return 1\n")
    item = SimpleNamespace(
        id=uuid4(),
        name="a",
        extension="py",
        raw_data_location="a.py",
        original_data_location="a.py",
        system_metadata={"source": "code"},
    )

    await code_files.extract_code_files_graph([item], index_vectors=index_vectors)

    assert load.await_args.kwargs["graph_only"] is (not index_vectors)


@pytest.mark.asyncio
@pytest.mark.parametrize("index_vectors", [False, True])
async def test_code_repo_route(load, monkeypatch, tmp_path, index_vectors):
    _stored(monkeypatch, json.dumps({"repo_path": str(tmp_path)}))
    cluster_load = AsyncMock(return_value=False)
    monkeypatch.setattr(cluster, "load_dataset_cluster", cluster_load)
    item = SimpleNamespace(
        id=uuid4(), raw_data_location="manifest.json", system_metadata={"source": "code_repo"}
    )

    await code_repo.extract_code_repo_graph([item], index_vectors=index_vectors)

    assert cluster_load.await_args.kwargs["index_vectors"] is index_vectors
    assert load.await_args.kwargs["graph_only"] is (not index_vectors)


@pytest.mark.asyncio
@pytest.mark.parametrize("configured", ["", "coding"])
@pytest.mark.parametrize("clustered", [False, True])
async def test_first_lessons_require_an_explicit_opt_in_per_build(
    load, monkeypatch, tmp_path, configured, clustered
):
    from cognee.modules.improve import config as improve_config
    from cognee.modules.session_distillation import first_lessons

    settings = improve_config.ImproveConfig(distillation_mode=configured)
    monkeypatch.setattr(improve_config, "get_improve_config", lambda: settings)
    start = Mock()
    monkeypatch.setattr(first_lessons, "start_first_lessons", start)
    _stored(monkeypatch, json.dumps({"repo_path": str(tmp_path)}))
    monkeypatch.setattr(cluster, "load_dataset_cluster", AsyncMock(return_value=clustered))
    item = SimpleNamespace(
        id=uuid4(), raw_data_location="manifest.json", system_metadata={"source": "code_repo"}
    )
    ctx = SimpleNamespace(dataset=object(), user=object())

    await code_repo.extract_code_repo_graph([item], ctx=ctx)
    start.assert_not_called()
    await code_repo.extract_code_repo_graph([item], ctx=ctx, extract_first_lessons=True)
    start.assert_called_once_with(item, ctx.dataset, ctx.user)
    await code_repo.extract_code_repo_graph([item], ctx=ctx, extract_first_lessons=False)
    await code_repo.extract_code_repo_graph([item], ctx=ctx)
    start.assert_called_once()
