"""Tests of the previous Postgres graph layout's adapter that depend on its tables.

The migration chain uses PostgresPreviousLayoutAdapter for the entries that run
before the graph is converted to the ``kg_*`` tables. Requires a running Postgres
instance (DB_HOST, DB_PORT, DB_USERNAME, DB_PASSWORD, DB_NAME).
"""

import os
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import text

from cognee.infrastructure.databases.graph.postgres_demo.previous_layout.adapter import (
    PostgresPreviousLayoutAdapter,
)
from cognee.infrastructure.databases.graph.postgres_demo.previous_layout.tables import _meta
from cognee.infrastructure.databases.provenance import (
    EdgeIdentity,
    make_chunk_source_ref_key,
    make_source_ref_key,
)


@pytest_asyncio.fixture
async def adapter():
    """The previous layout's adapter on a real Postgres database.

    Its tables are dropped after each test: ``PostgresDemoAdapter`` refuses a database
    that holds them.
    """
    username = os.environ.get("DB_USERNAME", "cognee")
    password = os.environ.get("DB_PASSWORD", "cognee")
    host = os.environ.get("DB_HOST", "localhost")
    port = os.environ.get("DB_PORT", "5432")
    database = os.environ.get("DB_NAME", "cognee_db")
    connection_string = f"postgresql+asyncpg://{username}:{password}@{host}:{port}/{database}"
    a = PostgresPreviousLayoutAdapter(connection_string=connection_string)
    await a.initialize()
    await a.delete_graph()
    yield a
    async with a.engine.begin() as connection:
        await connection.run_sync(_meta.drop_all)
    await a.close()


class _FakeDataPoint:
    def __init__(self, id, name="", type="", **extra):
        self._data = {"id": str(id), "name": name, "type": type, **extra}

    def model_dump(self):
        return dict(self._data)


@pytest.mark.asyncio
async def test_node_write_rolls_back_when_provenance_fails(adapter, monkeypatch):
    async def fail_transition(*args, **kwargs):
        raise RuntimeError("provenance failed")

    monkeypatch.setattr(adapter, "_update_node_provenance", fail_transition)
    source_ref = make_source_ref_key(uuid4(), uuid4())

    with pytest.raises(RuntimeError, match="provenance failed"):
        await adapter.add_nodes(
            [("rollback-node", {"name": "Rollback", "type": "T"})],
            source_ref_key=source_ref,
        )

    assert await adapter.has_node("rollback-node") is False


@pytest.mark.asyncio
async def test_edge_write_rolls_back_when_provenance_fails(adapter, monkeypatch):
    await adapter.add_nodes(
        [
            ("rollback-source", {"name": "Source", "type": "T"}),
            ("rollback-target", {"name": "Target", "type": "T"}),
        ]
    )

    async def fail_transition(*args, **kwargs):
        raise RuntimeError("provenance failed")

    monkeypatch.setattr(adapter, "_update_edge_provenance", fail_transition)
    source_ref = make_source_ref_key(uuid4(), uuid4())

    with pytest.raises(RuntimeError, match="provenance failed"):
        await adapter.add_edges(
            [("rollback-source", "rollback-target", "R", {})],
            source_ref_key=source_ref,
        )

    assert await adapter.has_edge("rollback-source", "rollback-target", "R") is False


@pytest.mark.asyncio
async def test_source_refs_by_data_take_the_key_literally(adapter):
    """Issue 6791: one document's refs are selected in the database. ``_`` is a LIKE
    wildcard and every key has one, so a row that differs from the document's chunk
    keys only where the pattern has ``_`` must not come back."""
    dataset, data = uuid4(), uuid4()
    document_key = make_source_ref_key(dataset, data)
    chunk_key = make_chunk_source_ref_key(dataset, data, uuid4())
    other_document_key = make_source_ref_key(dataset, uuid4())
    for node_id in ("document", "chunk", "other", "lookalike"):
        await adapter.add_node(_FakeDataPoint(id=node_id, name=node_id, type="Entity"))
    await adapter.add_edge("document", "chunk", "has_chunk")
    await adapter.add_edge("other", "chunk", "mentions")
    await adapter.attach_node_source_refs(["document"], [other_document_key, document_key])
    await adapter.attach_node_source_refs(["chunk"], [chunk_key])
    await adapter.attach_node_source_refs(["other"], [other_document_key])
    await adapter.attach_edge_source_refs(
        [EdgeIdentity("document", "chunk", "has_chunk")], [chunk_key]
    )
    await adapter.attach_edge_source_refs(
        [EdgeIdentity("other", "chunk", "mentions")], [other_document_key]
    )
    # Not a key cognee writes: "source_ref" with its "_" replaced, which only an
    # unescaped LIKE pattern would match.
    async with adapter.engine.begin() as connection:
        await connection.execute(
            text(
                "INSERT INTO graph_node_source_ref (node_id, source_ref_key, dataset_id) "
                "VALUES ('lookalike', :key, :dataset)"
            ),
            {"key": chunk_key.replace("source_ref", "sourceXref"), "dataset": str(dataset)},
        )

    assert await adapter.find_node_source_refs_by_data(str(dataset), str(data)) == {
        "document": [document_key],
        "chunk": [chunk_key],
    }
    assert await adapter.find_edge_source_refs_by_data(str(dataset), str(data)) == {
        EdgeIdentity("document", "chunk", "has_chunk"): [chunk_key]
    }
    assert await adapter.find_node_source_refs_by_data(str(dataset), str(uuid4())) == {}
