"""SDK-1953: what an empty or failed dlt read does to what the dataset already holds.

A table source (a database, a dlt resource) whose tables loaded and hold no row is kept,
and the add says so: an empty read is also what a truncated table or a wrong database looks
like. With ``forget_empty_source`` its records are forgotten, as a document is when its row
leaves a connector, but only when the load read every table the source's record holds. A
source that fails while it is read, or that stages no table, changes nothing. Whatever
happens to the forgetting is reported on the add's result as ``dlt_cleanup``.

Real add + cognify against local stores; the DLT route is LLM-free, and embeddings are
mocked so the vector store works offline.
"""

import asyncio
import logging
import pathlib
from unittest.mock import patch

import pytest
import pytest_asyncio

import cognee
from cognee.context_global_variables import graph_db_config, vector_db_config
from cognee.infrastructure.databases.vector.embeddings.EmbeddingEngine import EmbeddingResult
from cognee.infrastructure.databases.vector.embeddings.LiteLLMEmbeddingEngine import (
    LiteLLMEmbeddingEngine,
)
from cognee.modules.data.methods import get_authorized_existing_datasets
from cognee.modules.data.methods.get_dataset_data import get_dataset_data
from cognee.modules.engine.operations.setup import setup as engine_setup
from cognee.modules.users.methods import get_default_user
from cognee.tasks.ingestion.dlt_utils import (
    DLT_CLEANUP_COMPLETED,
    DLT_CLEANUP_SKIPPED_BACKGROUND,
    DLT_CLEANUP_SKIPPED_EMPTY_PARTIAL_READ,
    DLT_CLEANUP_SKIPPED_EMPTY_SOURCE,
)
from cognee.tasks.ingestion.exceptions.exceptions import DLTIngestionError

logger = logging.getLogger(__name__)

KWARGS = {"primary_key": "id", "write_disposition": "replace", "max_rows_per_table": 0}
ROWS = [{"id": "1", "status": "active"}, {"id": "2", "status": "pending"}]
COMPLETION_TIMEOUT_SECONDS = 60


async def _mock_embed_text(self, texts):
    vectors = [[float(len(t) % 7) / 10.0] * self.dimensions for t in texts]
    return EmbeddingResult(vectors=vectors, tokens=0)


@pytest_asyncio.fixture
async def clean_env(tmp_path, monkeypatch):
    pytest.importorskip("dlt")
    pytest.importorskip("ladybug")

    monkeypatch.setenv("COGNEE_SKIP_CONNECTION_TEST", "true")
    monkeypatch.setenv("ENABLE_BACKEND_ACCESS_CONTROL", "false")
    root = pathlib.Path(tmp_path)
    monkeypatch.setenv("DLT_DATA_DIR", str(root / "dlt"))

    from cognee.infrastructure.databases.graph.get_graph_engine import _create_graph_engine
    from cognee.infrastructure.databases.relational.create_relational_engine import (
        create_relational_engine,
    )
    from cognee.infrastructure.databases.vector.create_vector_engine import _create_vector_engine

    _create_graph_engine.cache_clear()
    _create_vector_engine.cache_clear()
    create_relational_engine.cache_clear()
    graph_db_config.set(None)
    vector_db_config.set(None)

    cognee.config.set_relational_db_config({"db_provider": "sqlite"})
    cognee.config.system_root_directory(str(root / "system"))
    cognee.config.data_root_directory(str(root / "data"))
    cognee.config.set_vector_db_url(str(root / "system" / "databases" / "cognee.lancedb"))

    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)
    await engine_setup()

    with patch.object(LiteLLMEmbeddingEngine, "embed_text", new=_mock_embed_text):
        yield

    try:
        await cognee.prune.prune_data()
        await cognee.prune.prune_system(metadata=True)
    except Exception:
        logger.debug("Ignoring exception in clean_env", exc_info=True)


def _table(rows, name, fails_after: int | None = None):
    """A table source; with ``fails_after`` it raises once it has yielded that many rows."""
    import dlt

    @dlt.resource(name=name, primary_key="id", write_disposition="replace")
    def table():
        for position, row in enumerate(rows):
            if position == fails_after:
                raise RuntimeError("the source went away")
            yield row

    return table


def _two_tables(orders, invoices, name):
    """A source of two tables, ``orders_partial`` and ``invoices_partial``."""
    import dlt

    @dlt.resource(name="orders_partial", primary_key="id", write_disposition="replace")
    def orders_table():
        yield from orders

    @dlt.resource(name="invoices_partial", primary_key="id", write_disposition="replace")
    def invoices_table():
        yield from invoices

    @dlt.source(name=name)
    def tables():
        return orders_table, invoices_table

    return tables()


async def _records(dataset_name) -> list:
    """The dataset's table-source records; none when the dataset does not exist."""
    datasets = await get_authorized_existing_datasets(
        user=await get_default_user(), permission_type="read", datasets=[dataset_name]
    )
    if not datasets:
        return []
    return [
        record
        for record in await get_dataset_data(datasets[0].id)
        if isinstance(record.system_metadata, dict)
        and record.system_metadata.get("source") == "dlt_source"
    ]


async def _row_texts() -> str:
    from cognee.infrastructure.databases.graph import get_graph_engine

    nodes, _ = await (await get_graph_engine()).get_graph_data()
    return " ".join(
        str(props.get("text", "")) for _, props in nodes if props.get("type") == "DltRow"
    )


@pytest.mark.asyncio
async def test_a_table_source_that_loads_empty_is_kept_and_reported(clean_env):
    dataset = "kept_empty_ds"
    await cognee.add(_table(ROWS, "orders_kept_empty"), dataset_name=dataset, **KWARGS)
    await cognee.cognify(datasets=[dataset])
    before = [(record.id, record.content_hash) for record in await _records(dataset)]

    emptied = await cognee.add(_table([], "orders_kept_empty"), dataset_name=dataset, **KWARGS)

    assert emptied.dlt_cleanup == DLT_CLEANUP_SKIPPED_EMPTY_SOURCE
    assert [(record.id, record.content_hash) for record in await _records(dataset)] == before
    assert "pending" in await _row_texts()


@pytest.mark.asyncio
async def test_a_table_source_that_loads_empty_is_forgotten_when_asked(clean_env):
    dataset = "emptied_ds"
    loaded = await cognee.add(_table(ROWS, "orders_emptied"), dataset_name=dataset, **KWARGS)
    await cognee.cognify(datasets=[dataset])
    assert loaded.dlt_cleanup == DLT_CLEANUP_COMPLETED
    assert "pending" in await _row_texts()

    emptied = await cognee.add(
        _table([], "orders_emptied"), dataset_name=dataset, forget_empty_source=True, **KWARGS
    )

    assert emptied.dlt_cleanup == DLT_CLEANUP_COMPLETED
    assert await _records(dataset) == []
    assert "pending" not in await _row_texts()


@pytest.mark.asyncio
async def test_a_source_with_nested_lists_that_loads_empty_is_forgotten_when_asked(clean_env):
    """dlt puts a row's list in a table of its own, which an empty load does not stage."""
    dataset = "nested_emptied_ds"
    nested = [{"id": "1", "status": "pending", "items": [{"sku": "a"}, {"sku": "b"}]}]
    await cognee.add(_table(nested, "orders_nested"), dataset_name=dataset, **KWARGS)
    await cognee.cognify(datasets=[dataset])
    (record,) = await _records(dataset)
    assert any(name.endswith("orders_nested__items") for name in record.system_metadata["tables"])

    emptied = await cognee.add(
        _table([], "orders_nested"), dataset_name=dataset, forget_empty_source=True, **KWARGS
    )

    assert emptied.dlt_cleanup == DLT_CLEANUP_COMPLETED
    assert await _records(dataset) == []


@pytest.mark.asyncio
async def test_an_empty_read_of_some_tables_keeps_the_source(clean_env):
    """Zero rows in the tables read say nothing about the ones that were not."""
    dataset = "partial_ds"
    await cognee.add(_two_tables(ROWS, ROWS, "shop"), dataset_name=dataset, **KWARGS)
    await cognee.cognify(datasets=[dataset])
    before = [(record.id, record.content_hash) for record in await _records(dataset)]

    emptied = await cognee.add(
        _two_tables([], ROWS, "shop").with_resources("orders_partial"),
        dataset_name=dataset,
        forget_empty_source=True,
        **KWARGS,
    )

    assert emptied.dlt_cleanup == DLT_CLEANUP_SKIPPED_EMPTY_PARTIAL_READ
    assert [(record.id, record.content_hash) for record in await _records(dataset)] == before
    assert "pending" in await _row_texts()


@pytest.mark.asyncio
async def test_a_source_that_fails_while_it_is_read_erases_nothing(clean_env):
    dataset = "failed_read_ds"
    await cognee.add(_table(ROWS, "orders_failed"), dataset_name=dataset, **KWARGS)
    await cognee.cognify(datasets=[dataset])
    before = [(record.id, record.content_hash) for record in await _records(dataset)]

    with pytest.raises(DLTIngestionError):
        await cognee.add(
            _table(ROWS, "orders_failed", fails_after=1), dataset_name=dataset, **KWARGS
        )

    assert [(record.id, record.content_hash) for record in await _records(dataset)] == before
    assert "pending" in await _row_texts()


@pytest.mark.asyncio
async def test_a_source_that_has_never_loaded_and_is_empty_changes_nothing(clean_env):
    dataset = "never_loaded_ds"
    await cognee.add(_table(ROWS, "orders_kept"), dataset_name=dataset, **KWARGS)

    result = await cognee.add(_table([], "orders_never"), dataset_name=dataset, **KWARGS)

    assert result.dlt_cleanup is None
    assert [record.system_metadata["source_name"] for record in await _records(dataset)] == [
        "orders_kept"
    ]


@pytest.mark.asyncio
async def test_emptying_one_source_keeps_the_other_sources_of_the_dataset(clean_env):
    dataset = "two_sources_ds"
    await cognee.add(_table(ROWS, "orders_two"), dataset_name=dataset, **KWARGS)
    await cognee.add(_table(ROWS, "invoices_two"), dataset_name=dataset, **KWARGS)

    await cognee.add(
        _table([], "orders_two"), dataset_name=dataset, forget_empty_source=True, **KWARGS
    )

    assert [record.system_metadata["source_name"] for record in await _records(dataset)] == [
        "invoices_two"
    ]


@pytest.mark.asyncio
async def test_a_background_add_reports_that_it_forgot_nothing(clean_env):
    dataset = "background_ds"
    await cognee.add(_table(ROWS, "orders_background"), dataset_name=dataset, **KWARGS)

    result = await cognee.add(
        _table([], "orders_background"), dataset_name=dataset, run_in_background=True, **KWARGS
    )

    assert result.dlt_cleanup == DLT_CLEANUP_SKIPPED_BACKGROUND
    # The detached run finishes before the fixture tears the stores down.
    deadline = asyncio.get_running_loop().time() + COMPLETION_TIMEOUT_SECONDS
    while asyncio.get_running_loop().time() < deadline:
        if await _add_runs_settled(result.dataset_id):
            break
        await asyncio.sleep(0.2)
    assert len(await _records(dataset)) == 1, "nothing is forgotten without a foreground sync"


async def _add_runs_settled(dataset_id) -> bool:
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.pipelines.models.PipelineRun import PipelineRun

    async with get_relational_engine().get_async_session() as session:
        runs = (await session.execute(select(PipelineRun))).scalars().all()
    statuses = [
        str(run.status).split(".")[-1]
        for run in runs
        if run.pipeline_name == "add_pipeline" and str(run.dataset_id) == str(dataset_id)
    ]
    return statuses.count("DATASET_PROCESSING_COMPLETED") >= 2
