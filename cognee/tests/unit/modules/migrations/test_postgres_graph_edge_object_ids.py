"""The parts of ``postgres_graph_edge_object_ids`` that need no database.

What the migration does to a graph is covered against a real Postgres in
``cognee/tests/e2e/postgres/test_postgres_adapter.py``.
"""

from types import SimpleNamespace

import pytest

from cognee.modules.engine.utils import generate_edge_object_id
from cognee.modules.migrations.migration import MigrationContext
from cognee.modules.migrations.versions import postgres_graph_edge_object_ids as migration

_EDGE = ("3F2504E0-4F89-11D3-9A0C-0305E82C3301", "Bob's node", "is part of")


class _UnusableEngine:
    """Fails on any use: a graph stored elsewhere must not be opened."""

    def __init__(self, dialect: str) -> None:
        self.dialect = SimpleNamespace(name=dialect)

    def connect(self):
        raise AssertionError("the engine was used")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "graph_engine",
    [
        object(),
        SimpleNamespace(engine=None),
        SimpleNamespace(engine=object()),
        SimpleNamespace(engine=_UnusableEngine("sqlite")),
    ],
)
async def test_graph_outside_postgres_is_skipped(graph_engine):
    context = MigrationContext(graph_engine=graph_engine, vector_engine=None)

    await migration.migrate(context)
    await migration.downgrade(context)


def test_frozen_edge_object_id_is_the_id_stored_edges_are_read_back_with():
    """The value is pinned: a database migrated by this revision holds these ids."""
    source, target, relationship_name = _EDGE

    object_id = migration._frozen_edge_object_id(source, target, relationship_name)

    assert object_id == "d7f9d5e8-1d62-5cfe-9f93-67670fdb44e7"


def test_frozen_edge_object_id_is_what_feedback_names_an_edge_by():
    """Fails when the live derivation changes: stored ids then need a new migration."""
    source, target, relationship_name = _EDGE

    assert migration._frozen_edge_object_id(
        source, target, relationship_name
    ) == generate_edge_object_id(source, target, relationship_name)
