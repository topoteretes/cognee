"""Keep connector integration tests inside their disposable storage roots."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
import pytest_asyncio

import cognee
from cognee.tasks.ingestion.connectors import linear as linear_module


@pytest.fixture(autouse=True)
def forget_cached_ai_settings():
    """Drop the LLM and embedding settings the connector tests cache with "mock-key".

    Defined first and requesting nothing, so it is set up before ``monkeypatch`` and
    torn down after it has restored the environment: a clear made any earlier is
    undone by the next teardown step that reads the settings while "mock-key" is
    still set, and the next module would then call a real provider with it.
    """
    from cognee.infrastructure.databases.vector.embeddings.config import get_embedding_config
    from cognee.infrastructure.llm.config import get_llm_config

    yield
    get_embedding_config.cache_clear()
    get_llm_config.cache_clear()


@pytest.fixture(autouse=True)
def isolated_connector_state(tmp_path, monkeypatch):
    pytest.importorskip("dlt")
    from dlt.common.configuration.container import Container
    from dlt.common.pipeline import PipelineContext

    from cognee.context_global_variables import graph_db_config, vector_db_config
    from cognee.infrastructure.databases.graph.get_graph_engine import _create_graph_engine
    from cognee.infrastructure.databases.relational.create_relational_engine import (
        create_relational_engine,
    )
    from cognee.infrastructure.databases.vector.create_vector_engine import _create_vector_engine
    from cognee.tasks.ingestion.get_dlt_destination import get_dlt_destination

    monkeypatch.setenv("DB_PATH", str(tmp_path / "databases"))
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path / "dlt"))
    monkeypatch.setenv("PIPELINES_DIR", str(tmp_path / "dlt" / "pipelines"))

    def reset_cached_state():
        Container()[PipelineContext].deactivate()
        _create_graph_engine.cache_clear()
        _create_vector_engine.cache_clear()
        create_relational_engine.cache_clear()
        get_dlt_destination.cache_clear()
        graph_db_config.set(None)
        vector_db_config.set(None)

    reset_cached_state()
    yield
    reset_cached_state()


@pytest_asyncio.fixture
async def clean_environment(tmp_path, monkeypatch):
    pytest.importorskip("dlt")
    from dlt.common.configuration.container import Container
    from dlt.common.pipeline import PipelineContext

    Container()[PipelineContext].deactivate()
    monkeypatch.setenv("COGNEE_SKIP_CONNECTION_TEST", "true")
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path / "dlt"))
    monkeypatch.setenv("PIPELINES_DIR", str(tmp_path / "dlt" / "pipelines"))

    from cognee.context_global_variables import graph_db_config, vector_db_config
    from cognee.infrastructure.databases.graph.get_graph_engine import _create_graph_engine
    from cognee.infrastructure.databases.relational.create_relational_engine import (
        create_relational_engine,
    )
    from cognee.infrastructure.databases.vector.create_vector_engine import _create_vector_engine
    from cognee.tasks.ingestion.get_dlt_destination import get_dlt_destination

    _create_graph_engine.cache_clear()
    _create_vector_engine.cache_clear()
    create_relational_engine.cache_clear()
    get_dlt_destination.cache_clear()
    graph_db_config.set(None)
    vector_db_config.set(None)

    cognee.config.data_root_directory(str(tmp_path / "data"))
    cognee.config.system_root_directory(str(tmp_path / "system"))
    cognee.config.set_relational_db_config({"db_provider": "sqlite"})

    # The fake's timestamps are on 2026-10-01; the source seeds its comment floor
    # from the wall clock, so pin it just before them.
    start = datetime(2026, 10, 1, 10, 0, 0, tzinfo=timezone.utc).timestamp()
    monkeypatch.setattr(
        linear_module, "time", SimpleNamespace(time=lambda: start, sleep=lambda _: None)
    )

    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)

    yield

    Container()[PipelineContext].deactivate()
    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)
