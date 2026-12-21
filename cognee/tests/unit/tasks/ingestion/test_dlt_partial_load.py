"""SDK-1950: a load replaces what is stored for the tables it read, and each database is a
source of its own.

A plain add() of a changed table source replaces its stored manifest. A load of some of a
source's tables must then keep the stored rows of the others, and two databases added to
one dataset must not share one manifest.
"""

import importlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import NAMESPACE_OID, uuid4, uuid5

import pytest

from cognee.tasks.ingestion.create_dlt_source import _database_source_name
from cognee.tasks.ingestion.dlt_row_data import DltRowData
from cognee.tasks.ingestion.dlt_utils import SOURCE_NAME_ATTR, table_source_name

resolve = importlib.import_module("cognee.tasks.ingestion.resolve_dlt_sources")

WAREHOUSE_NODE = str(uuid4())
OLD_PRODUCT_NODE = str(uuid4())


def _product(product_id: str, name: str, warehouse_id: str) -> DltRowData:
    return DltRowData(
        table_name="products",
        primary_key_columns=["id"],
        primary_key_value=product_id,
        row_data={"id": product_id, "name": name, "warehouse_id": warehouse_id},
        content_hash=f"hash of {name}",
        schema_info=[],
        schema_hash="schema",
        foreign_keys=[{"column": "warehouse_id", "ref_table": "warehouses", "ref_column": "id"}],
        dlt_db_name="shop",
        dataset_name="ds",
    )


def _stored_row(table: str, key: str, node_id: str, references=()) -> dict:
    return {
        "node_id": node_id,
        "table_name": table,
        "primary_key_column": "id",
        "primary_key_value": key,
        "content_hash": "stored",
        "text": f"{table} {key}",
        "fk_references": list(references),
    }


def _reference(column: str, table: str, value: str, node_id: str) -> dict:
    return {
        "column": column,
        "target_table": table,
        "target_column": "id",
        "target_pk_value": value,
        "target_node_id": node_id,
        "relationship_name": f"{column}_references_{table}",
    }


@pytest.fixture
def ids(monkeypatch):
    """Node ids derived from the identifier alone, and no stored manifest to compare."""

    async def unique_ids(identifiers, _user):
        return [uuid5(NAMESPACE_OID, identifier) for identifier in identifiers]

    monkeypatch.setattr(resolve, "get_unique_data_ids", unique_ids)
    monkeypatch.setattr(resolve, "get_unique_data_id", AsyncMock(return_value=uuid4()))
    monkeypatch.setattr(resolve, "_stored_manifest_differs", AsyncMock(return_value=True))


@pytest.mark.asyncio
async def test_a_load_of_one_table_keeps_the_stored_rows_of_the_others(ids):
    unread = {
        "tables": {"warehouses": {"schema_info": [], "foreign_keys": [], "dlt_db_name": "shop"}},
        "rows": [_stored_row("warehouses", "w1", WAREHOUSE_NODE)],
    }

    item = await resolve._build_source_manifest_item(
        [_product("p1", "Lamp", "w1")], "shop", "ds", SimpleNamespace(id=uuid4()), unread=unread
    )

    manifest = json.loads(item.data)
    assert sorted(manifest["tables"]) == ["products", "warehouses"]
    assert item.system_metadata["tables"] == ["products", "warehouses"]
    assert item.system_metadata["row_count"] == 2
    rows = {row["table_name"]: row for row in manifest["rows"]}
    assert rows["warehouses"]["node_id"] == WAREHOUSE_NODE
    # The row just read finds its warehouse among the rows that were kept.
    assert [ref["target_node_id"] for ref in rows["products"]["fk_references"]] == [WAREHOUSE_NODE]


def test_a_kept_row_points_at_the_row_now_loaded_and_drops_one_that_is_gone():
    new_product_node = uuid4()
    unread = {
        "tables": {"stock": {}},
        "rows": [
            _stored_row(
                "stock",
                "s1",
                str(uuid4()),
                [
                    _reference("product_id", "products", "p1", OLD_PRODUCT_NODE),
                    _reference("product_id", "products", "gone", str(uuid4())),
                ],
            )
        ],
    }

    (row,) = resolve._carry_unread_rows(
        unread, {("products", "p1"): new_product_node}, {"products": ["id"]}, lambda *_: {}
    )

    assert [ref["target_node_id"] for ref in row["fk_references"]] == [str(new_product_node)]


def test_a_reference_between_two_kept_rows_is_left_as_stored():
    reference = _reference("warehouse_id", "warehouses", "w1", WAREHOUSE_NODE)
    unread = {
        "tables": {"stock": {}, "warehouses": {}},
        "rows": [_stored_row("stock", "s1", str(uuid4()), [reference])],
    }

    (row,) = resolve._carry_unread_rows(unread, {}, {}, lambda *_: {})

    assert row["fk_references"] == [reference]


def test_each_database_has_a_source_name_of_its_own():
    shop = _database_source_name("postgresql://ana:secret@db.example.com:5432/shop")

    assert shop != _database_source_name("postgresql://ana:secret@db.example.com:5432/billing")
    assert shop != _database_source_name("postgresql://ana:secret@other.example.com:5432/shop")
    assert shop.startswith("sql_database_")


def test_a_database_keeps_its_name_whoever_reads_it_and_with_whatever_driver():
    shop = _database_source_name("postgresql://ana:secret@db.example.com:5432/shop")

    assert shop == _database_source_name("postgresql://ben:other@db.example.com:5432/shop")
    assert shop == _database_source_name(
        "postgresql+psycopg2://ana:secret@DB.example.com:5432/shop?sslmode=require"
    )
    assert "db.example.com" not in shop and "secret" not in shop


def test_a_source_is_stored_under_its_own_name_when_it_carries_one():
    database = SimpleNamespace(name="sql_database")
    setattr(database, SOURCE_NAME_ATTR, "sql_database_0123456789abcdef")

    assert table_source_name(database, "ds") == "sql_database_0123456789abcdef"
    assert table_source_name(SimpleNamespace(name="orders"), "ds") == "orders"
    assert table_source_name(object(), "ds") == "ds"
