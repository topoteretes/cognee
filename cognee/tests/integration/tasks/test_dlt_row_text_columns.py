"""SDK-2165: choose which cells of a table row are embedded, or that none are.

Every row of a dlt table source got one vector of its whole text. A vector has a fixed size
whatever it embeds, so on a large table the vectors outweigh the table many times over.
``row_text_columns`` selects the columns that make up a row's text, per table; a table with
none selected keeps its rows as graph nodes, with their value and foreign-key edges, and
embeds none of them.

Real add + cognify against local stores; the DLT route is LLM-free, and the embedder is
replaced by one that records what it is asked to embed.
"""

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
from cognee.modules.engine.operations.setup import setup as engine_setup

logger = logging.getLogger(__name__)

KWARGS = {"primary_key": "id", "write_disposition": "replace", "max_rows_per_table": 0}
ROWS = [
    {"id": "1", "subject": "Refund", "body": "Customer asks for a refund.", "status": "open"},
    {"id": "2", "subject": "Login", "body": "Password reset fails.", "status": "closed"},
]


@pytest_asyncio.fixture
async def embedded(tmp_path, monkeypatch):
    """A clean environment; yields every text the embedder was asked to embed."""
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

    texts: list[str] = []

    async def record(self, batch):
        texts.extend(batch)
        return EmbeddingResult(vectors=[[0.1] * self.dimensions for _ in batch], tokens=0)

    with patch.object(LiteLLMEmbeddingEngine, "embed_text", new=record):
        yield texts

    try:
        await cognee.prune.prune_data()
        await cognee.prune.prune_system(metadata=True)
    except Exception:
        logger.debug("Ignoring exception in embedded", exc_info=True)


def _tickets(name):
    import dlt

    @dlt.resource(name=name, primary_key="id", write_disposition="replace")
    def tickets():
        yield from ROWS

    return tickets


async def _row_nodes() -> list[dict]:
    from cognee.infrastructure.databases.graph import get_graph_engine

    nodes, _ = await (await get_graph_engine()).get_graph_data()
    return [props for _, props in nodes if props.get("type") == "DltRow"]


def _row_texts(texts: list[str]) -> list[str]:
    """The embedded texts that are a row's (they open with its table)."""
    return sorted(text for text in texts if text.startswith("Table: "))


@pytest.mark.asyncio
async def test_every_cell_is_embedded_by_default(embedded):
    await cognee.add(_tickets("tickets_all"), dataset_name="row_text_all", **KWARGS)
    await cognee.cognify(datasets=["row_text_all"])

    rows = _row_texts(embedded)
    assert len(rows) == 2
    assert all("status:" in text and "body:" in text for text in rows)


@pytest.mark.asyncio
async def test_only_the_selected_columns_make_up_a_rows_text(embedded):
    await cognee.add(
        _tickets("tickets_some"),
        dataset_name="row_text_some",
        row_text_columns={"tickets_some": ["subject", "body"]},
        **KWARGS,
    )
    await cognee.cognify(datasets=["row_text_some"])

    assert _row_texts(embedded) == [
        "Table: tickets_some\nRow Data:\n  subject: Login\n  body: Password reset fails.",
        "Table: tickets_some\nRow Data:\n  subject: Refund\n  body: Customer asks for a refund.",
    ]


@pytest.mark.asyncio
async def test_a_table_with_no_column_selected_keeps_its_rows_and_embeds_none(embedded):
    await cognee.add(
        _tickets("tickets_none"),
        dataset_name="row_text_none",
        row_text_columns={"tickets_none": []},
        **KWARGS,
    )
    await cognee.cognify(datasets=["row_text_none"])

    assert _row_texts(embedded) == []
    assert not any("refund" in text.lower() for text in embedded if "Row Data" in text)
    assert sorted(node["name"] for node in await _row_nodes()) == [
        "tickets_none:1",
        "tickets_none:2",
    ]
