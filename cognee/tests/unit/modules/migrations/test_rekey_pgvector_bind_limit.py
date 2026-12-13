"""``rekey_pgvector`` must keep every statement under asyncpg's bind-argument cap.

asyncpg refuses a statement with more than 32,767 bound arguments, and the
id map has one entry per distinct edge text, so a large graph used to fail
the ``namespace_edge_type_point_ids`` migration on its first lookup (#7116).
The fake session below keeps the rows in a dict and records the size of every
``IN`` list it is handed.
"""

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from sqlalchemy import Column, MetaData, String, Table
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql import JSON
from sqlalchemy.sql import Delete, Select, Update

from cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter import QUERY_BATCH_SIZE
from cognee.modules.migrations.versions._vector_rekey import rekey_pgvector

TABLE = Table(
    "EdgeType_relationship_name",
    MetaData(),
    Column("id", String, primary_key=True),
    Column("payload", JSON),
)


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def scalars(self):
        return [row[0] for row in self._rows]

    def all(self):
        return [SimpleNamespace(id=row[0], payload=row[1]) for row in self._rows]


class _FakeSession:
    """Executes the select / update / delete shapes ``rekey_pgvector`` sends."""

    def __init__(self, rows: dict):
        self.rows = rows
        self.in_list_sizes = []

    async def execute(self, statement):
        params = statement.compile(dialect=postgresql.dialect()).params
        if isinstance(statement, Select):
            (ids,) = params.values()
            self.in_list_sizes.append(len(ids))
            hits = [(row_id, self.rows[row_id]) for row_id in ids if row_id in self.rows]
            return _Result(hits)
        if isinstance(statement, Delete):
            self.rows.pop(params["id_1"])
        elif isinstance(statement, Update):
            payload = self.rows.pop(params["id_1"])
            self.rows[params["id"]] = params["payload"]
            assert payload is not None
        return _Result([])

    async def commit(self):
        pass


class _FakeEngine:
    def __init__(self, session):
        self.session = session

    async def get_table(self, _collection):
        return TABLE

    @asynccontextmanager
    async def get_async_session(self):
        yield self.session


@pytest.mark.asyncio
async def test_lookups_stay_under_the_bind_cap_and_every_row_moves():
    count = 2 * QUERY_BATCH_SIZE + 7  # three slices, the last one partial
    id_map = {f"old-{i}": f"new-{i}" for i in range(count)}
    rows = {old: {"id": old, "text": f"t{old}"} for old in id_map}
    # Targets that already exist, in the first and last slice: their old rows merge away.
    rows["new-0"] = {"id": "new-0", "text": "kept"}
    rows[f"new-{count - 1}"] = {"id": f"new-{count - 1}", "text": "kept"}
    session = _FakeSession(rows)

    await rekey_pgvector(_FakeEngine(session), TABLE.name, id_map)

    assert max(session.in_list_sizes) <= QUERY_BATCH_SIZE
    assert sum(session.in_list_sizes) == 2 * count  # each id looked up once per lookup
    assert set(session.rows) == set(id_map.values())
    assert all(
        payload["id"] == row_id
        for row_id, payload in session.rows.items()
        if payload["text"] != "kept"
    )
    assert session.rows["new-0"]["text"] == "kept"
    assert session.rows[f"new-{count - 1}"]["text"] == "kept"


@pytest.mark.asyncio
async def test_two_old_ids_in_different_slices_move_once():
    """Two old ids in different slices that map to one new id leave one row."""
    id_map = {f"old-{i}": f"new-{i}" for i in range(QUERY_BATCH_SIZE + 1)}
    id_map[f"old-{QUERY_BATCH_SIZE}"] = "new-0"  # last slice maps onto the first's target
    rows = {old: {"id": old} for old in id_map}
    session = _FakeSession(rows)

    await rekey_pgvector(_FakeEngine(session), TABLE.name, id_map)

    assert set(session.rows) == {f"new-{i}" for i in range(QUERY_BATCH_SIZE)}
