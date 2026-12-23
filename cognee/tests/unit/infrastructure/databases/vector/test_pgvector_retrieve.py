"""``retrieve`` reads the stored embedding only for a caller that asks for it."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

pytest.importorskip("asyncpg")
pytest.importorskip("pgvector")

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, Column, MetaData, String, Table

from cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter import PGVectorAdapter

TABLE = Table(
    "Entity_name",
    MetaData(),
    Column("id", String),
    Column("payload", JSON),
    Column("vector", Vector(2)),
)


@pytest.mark.asyncio
async def test_pgvector_retrieve_reads_the_embedding_only_when_asked():
    row = {"id": str(uuid4()), "payload": {"text": "a"}, "vector": [1.0, 0.0]}
    adapter = object.__new__(PGVectorAdapter)
    adapter.get_table = AsyncMock(return_value=TABLE)
    read = []

    async def execute(statement):
        read.append(statement.selected_columns.keys())
        selected = SimpleNamespace(**{column: row[column] for column in read[-1]})
        return SimpleNamespace(all=lambda: [selected])

    session = AsyncMock()
    session.__aenter__.return_value = session
    session.execute.side_effect = execute
    with patch.object(adapter, "get_async_session", return_value=session):
        (plain,) = await adapter.retrieve("Entity_name", [row["id"]])
        (with_vector,) = await adapter.retrieve("Entity_name", [row["id"]], include_vector=True)

    assert read == [["id", "payload"], ["id", "payload", "vector"]]
    assert plain.payload == {"text": "a"}
    assert with_vector.payload == {"text": "a", "vector": [1.0, 0.0]}
