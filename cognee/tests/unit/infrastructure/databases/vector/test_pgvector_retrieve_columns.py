"""pgvector ``retrieve`` reads the vector column only when the caller asks for it.

The vector is the widest column of a collection by far, and the default result is the
payload alone. These tests pin which columns the statement selects, with a fake session;
``cognee/tests/integration/test_pgvector_upsert_live.py`` runs both statements against
Postgres.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest

pytest.importorskip("asyncpg")
pytest.importorskip("pgvector")

from pgvector.sqlalchemy import HALFVEC, HalfVector
from sqlalchemy import JSON, Column, MetaData, Table, Uuid

from cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter import PGVectorAdapter


def _adapter(rows, statements):
    """An adapter over a fake session that answers every statement with ``rows``."""
    adapter = object.__new__(PGVectorAdapter)
    table = Table(
        "Thing_text",
        MetaData(),
        Column("id", Uuid, primary_key=True),
        Column("payload", JSON),
        Column("vector", HALFVEC(3)),
    )

    async def get_table(collection_name):
        return table

    class _Session:
        async def execute(self, statement):
            statements.append(statement)
            return SimpleNamespace(all=lambda: rows)

    @asynccontextmanager
    async def get_async_session():
        yield _Session()

    adapter.get_table = get_table
    adapter.get_async_session = get_async_session
    return adapter


def _selected(statements) -> list[list[str]]:
    return [[column.name for column in statement.selected_columns] for statement in statements]


@pytest.mark.asyncio
async def test_retrieve_selects_the_id_and_the_payload():
    point_id = uuid4()
    statements = []
    # A row as that statement returns it: it has no vector to read.
    adapter = _adapter([SimpleNamespace(id=point_id, payload={"text": "alpha"})], statements)

    (result,) = await adapter.retrieve("Thing_text", [str(point_id)])

    assert result.id == point_id
    assert result.payload == {"text": "alpha"}
    assert _selected(statements) == [["id", "payload"]]


@pytest.mark.asyncio
async def test_retrieve_selects_the_vector_too_when_asked():
    point_id = uuid4()
    statements = []
    # A halfvec column comes back as a HalfVector; the result carries floats.
    stored = HalfVector([0.25, 0.5, 0.75])
    row = SimpleNamespace(id=point_id, payload={"text": "alpha"}, vector=stored)
    adapter = _adapter([row], statements)

    (result,) = await adapter.retrieve("Thing_text", [str(point_id)], include_vector=True)

    assert result.payload == {"text": "alpha", "vector": [0.25, 0.5, 0.75]}
    assert _selected(statements) == [["id", "payload", "vector"]]
