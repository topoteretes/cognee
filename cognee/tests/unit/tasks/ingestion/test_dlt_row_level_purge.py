"""Row-level apply of a dlt table source: what tells a row is already written, and what
is cleaned up with the rows that left (``purge_stale_dlt_source_artifacts``).

The end-to-end behaviour is in ``tests/integration/tasks/test_dlt_row_level_apply.py``.
"""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from cognee.modules.engine.utils.timestamp_from_text import timestamp_from_text
from cognee.tasks.ingestion.dlt_schema_graph import (
    ROW_OF_TABLE_EDGE,
    _column_node_id,
    _table_node_id,
    column_node_id_of_table,
    column_value_node_id,
)
from cognee.tasks.ingestion.dlt_utils import manifest_row_revision

purge = importlib.import_module("cognee.tasks.ingestion.purge_stale_dlt_source_artifacts")
graph_package = importlib.import_module("cognee.infrastructure.databases.graph")


def _row(node_id: str, table: str = "orders", **cells) -> dict:
    return {"node_id": node_id, "table_name": table, "text": f"Table: {table}", **cells}


def test_a_rows_revision_follows_the_node_sets_of_its_source():
    """SDK-2165: a source added again under other node sets left its unchanged rows in
    the old ones, since nothing told them from rows already written."""
    row = _row(str(uuid4()))

    sales = manifest_row_revision(row, [], ["sales"])

    assert sales != manifest_row_revision(row, [], ["finance"])
    assert sales != manifest_row_revision(row, [], [])
    assert manifest_row_revision(row, [], ["a", "b"]) == manifest_row_revision(row, [], ["b", "a"])


def test_the_column_node_of_a_table_node_is_the_tables_column_node():
    scope = str(uuid4())

    assert column_node_id_of_table(_table_node_id("orders", scope), "status") == _column_node_id(
        "orders", "status", scope
    )


@pytest.mark.asyncio
async def test_only_a_row_with_its_edge_to_its_table_counts_as_written(monkeypatch):
    """A run killed between a row's node and its edges leaves the node, with its
    revision, and no edges. Taking the row for written left the edges missing for good."""
    doc = SimpleNamespace(id=uuid4())
    whole, half, other = str(uuid4()), str(uuid4()), str(uuid4())
    manifest = {"rows": [_row(whole), _row(half), _row(other, table="customers")]}
    orders = str(_table_node_id("orders", str(doc.id)))
    asked = []

    async def has_edges(edges):
        asked.extend(edges)
        return [edge for edge in edges if edge[0] == whole]

    monkeypatch.setattr(
        graph_package,
        "get_graph_engine",
        AsyncMock(return_value=SimpleNamespace(has_edges=has_edges)),
    )

    written = await purge._rows_written_whole(doc, manifest, {whole, half})

    assert written == {whole}
    assert sorted(asked) == sorted(
        [(whole, orders, ROW_OF_TABLE_EDGE), (half, orders, ROW_OF_TABLE_EDGE)]
    )


@pytest.mark.asyncio
async def test_no_row_to_check_asks_the_graph_nothing(monkeypatch):
    monkeypatch.setattr(
        graph_package, "get_graph_engine", AsyncMock(side_effect=AssertionError("not needed"))
    )

    assert (
        await purge._rows_written_whole(SimpleNamespace(id=uuid4()), {"rows": []}, set()) == set()
    )


def test_the_values_a_manifest_holds_include_its_instants():
    """A time node is the source's like a value node: one no row holds any more is removed
    with the rows that left, so the ones still held have to be known."""
    manifest = {
        "rows": [
            _row(
                str(uuid4()),
                column_values={"status": "open"},
                timestamps={"placed": "2024-03-01", "noted": "not a date"},
            ),
            _row(str(uuid4()), timestamps={"placed": "2024-03-01"}),
        ]
    }

    assert purge._held_values(manifest) == {
        str(column_value_node_id("orders", "status", "open")),
        str(timestamp_from_text("2024-03-01").id),
    }


@pytest.mark.asyncio
async def test_a_change_that_leaves_every_row_as_it_was_still_writes_the_tables(monkeypatch):
    """The tables are written with the first rows a run emits. A manifest that differs in
    something no row holds (the source's label) emitted none, and the graph kept the old
    table descriptions."""
    schema_graph = importlib.import_module("cognee.tasks.ingestion.dlt_schema_graph")
    row_id = str(uuid4())
    manifest = {
        "source_label": "crm",
        "tables": {"orders": {"schema_info": [], "foreign_keys": []}},
        "rows": [_row(row_id, primary_key_column="id")],
    }
    doc = SimpleNamespace(id=uuid4(), node_set_names=list, _applied_row_ids=None)
    ctx = SimpleNamespace(extras={}, dataset=SimpleNamespace(id=uuid4()), user=None)
    emit = AsyncMock()
    monkeypatch.setattr(schema_graph, "emit_dlt_schema_graph", emit)
    monkeypatch.setattr(purge, "_rows_written_whole", AsyncMock(return_value={row_id}))

    await purge._replace_changed_rows(
        doc, manifest, {row_id: manifest_row_revision(manifest["rows"][0], [], [])}, ctx
    )

    assert doc._applied_row_ids == {row_id}
    emit.assert_awaited_once()
    tables, row_records, _ = emit.await_args.args
    assert row_records == []
    assert tables[f"{doc.id}:orders"]["source_label"] == "crm"
