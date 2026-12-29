"""SDK-2165: a merge or append load of a table cognee emptied in staging is applied to the
rows it stored.

A ``replace`` load leaves no row in staging once it is read. A merge or append load that
follows stages only what arrived since. Taken for the whole table, a one-row update
removed every other row of the source from the dataset.
"""

import importlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import NAMESPACE_OID, uuid4, uuid5

import pytest

from cognee.tasks.ingestion.dlt_row_data import DltRowData
from cognee.tasks.ingestion.exceptions.exceptions import InvalidDLTArgumentError

resolve = importlib.import_module("cognee.tasks.ingestion.resolve_dlt_sources")

ADA_NODE, BEN_NODE, ORDER_NODE = str(uuid4()), str(uuid4()), str(uuid4())
TABLE = {"schema_info": [], "foreign_keys": [], "dlt_db_name": "shop"}


def _customer(key: str, name: str, key_columns=("id",)) -> DltRowData:
    return DltRowData(
        table_name="customers",
        primary_key_columns=list(key_columns),
        primary_key_value=key,
        row_data={"id": key, "name": name},
        content_hash=f"hash of {name}",
        schema_info=[],
        schema_hash="schema",
        foreign_keys=[],
        dlt_db_name="shop",
        dataset_name="ds",
    )


def _stored(table: str, key: str, node_id: str, content_hash: str, references=()) -> dict:
    return {
        "node_id": node_id,
        "table_name": table,
        "primary_key_column": "id",
        "primary_key_value": key,
        "content_hash": content_hash,
        "text": f"{table} {key}",
        "fk_references": list(references),
    }


STORED = [
    _stored("customers", "1", ADA_NODE, "hash of Ada"),
    _stored("customers", "2", BEN_NODE, "hash of Ben"),
]


def _not_staged(staged, write_disposition="merge", stored=STORED):
    return resolve._rows_not_staged("customers", stored, staged, "shop", write_disposition)


def test_a_merge_load_replaces_the_stored_row_with_its_key_and_keeps_the_others():
    kept = _not_staged([_customer("2", "Benjamin")])

    assert [row["node_id"] for row in kept] == [ADA_NODE]


def test_a_merge_load_that_staged_nothing_of_the_table_keeps_every_stored_row():
    assert _not_staged([]) == STORED


def test_an_append_load_keeps_every_stored_row_but_one_staged_again_as_it_is():
    kept = _not_staged([_customer("2", "Benjamin"), _customer("1", "Ada")], "append")

    assert [row["node_id"] for row in kept] == [BEN_NODE]


@pytest.mark.parametrize(
    "stored, staged, reason",
    [
        (STORED, [_customer("3", "Cy"), _customer("3", "Di")], "several staged rows share a key"),
        (
            [*STORED, _stored("customers", "2", str(uuid4()), "hash of Bo")],
            [_customer("3", "Cy")],
            "several stored rows share a key",
        ),
        (STORED, [_customer("Cy", "Cy", key_columns=("name",))], "keyed on 'id'"),
    ],
)
def test_a_merge_load_whose_rows_cannot_be_matched_by_key_is_refused(stored, staged, reason):
    with pytest.raises(InvalidDLTArgumentError, match=reason):
        _not_staged(staged, stored=stored)


def test_an_append_load_needs_no_key():
    twins = [*STORED, _stored("customers", "2", str(uuid4()), "hash of Bo")]

    assert len(_not_staged([_customer("3", "Cy"), _customer("3", "Di")], "append", twins)) == 3


@pytest.fixture
def ids(monkeypatch):
    """Node ids derived from the identifier alone, and no stored manifest to compare."""

    async def unique_ids(identifiers, _user):
        return [uuid5(NAMESPACE_OID, identifier) for identifier in identifiers]

    monkeypatch.setattr(resolve, "get_unique_data_ids", unique_ids)
    monkeypatch.setattr(resolve, "get_unique_data_id", AsyncMock(return_value=uuid4()))
    monkeypatch.setattr(resolve, "_stored_manifest_differs", AsyncMock(return_value=True))


@pytest.mark.asyncio
async def test_the_manifest_of_an_update_holds_the_stored_rows_it_did_not_replace(ids):
    """One customer changed. The other stays as stored, and the stored order that points
    at the changed one points at the row that replaced it."""
    reference = {
        "column": "customer_id",
        "target_table": "customers",
        "target_column": "id",
        "target_pk_value": "2",
        "target_node_id": BEN_NODE,
        "relationship_name": "customer_id_references_customers",
    }
    kept = {
        "tables": {"orders": TABLE},
        "rows": [
            _stored("customers", "1", ADA_NODE, "hash of Ada"),
            _stored("orders", "10", ORDER_NODE, "hash of order", [reference]),
        ],
        "partial_tables": {"customers": {**TABLE, "schema_info": ["stored"]}},
    }

    item = await resolve._build_source_manifest_item(
        [_customer("2", "Benjamin")], "shop", "ds", SimpleNamespace(id=uuid4()), unread=kept
    )

    manifest = json.loads(item.data)
    rows = {(row["table_name"], row["primary_key_value"]): row for row in manifest["rows"]}
    assert set(rows) == {("customers", "1"), ("customers", "2"), ("orders", "10")}
    assert rows[("customers", "1")]["node_id"] == ADA_NODE
    benjamin = rows[("customers", "2")]["node_id"]
    assert benjamin != BEN_NODE
    assert [ref["target_node_id"] for ref in rows[("orders", "10")]["fk_references"]] == [benjamin]
    # The table as this load staged it, not as it was stored.
    assert manifest["tables"]["customers"]["schema_info"] == []
    assert item.system_metadata["row_count"] == 3


@pytest.mark.asyncio
async def test_a_table_the_update_staged_no_row_of_keeps_what_was_stored_for_it(ids):
    kept = {
        "tables": {},
        "rows": [_stored("orders", "10", ORDER_NODE, "hash of order")],
        "partial_tables": {"orders": TABLE},
    }

    item = await resolve._build_source_manifest_item(
        [_customer("2", "Benjamin")], "shop", "ds", SimpleNamespace(id=uuid4()), unread=kept
    )

    manifest = json.loads(item.data)
    assert sorted(manifest["tables"]) == ["customers", "orders"]
    assert manifest["tables"]["orders"] == TABLE


def test_a_kept_row_keeps_its_link_to_a_kept_row_no_index_of_the_read_rows_finds():
    """A foreign key to a UNIQUE column is resolved from cells, which a manifest does not
    keep: the stored target is another kept row, so the link stands."""
    reference = {
        "column": "customer_email",
        "target_table": "customers",
        "target_column": "email",
        "target_pk_value": "ada@example.com",
        "target_node_id": ADA_NODE,
        "relationship_name": "customer_email_references_customers",
    }
    kept = {
        "tables": {},
        "rows": [
            _stored("customers", "1", ADA_NODE, "hash of Ada"),
            _stored("orders", "10", ORDER_NODE, "hash of order", [reference]),
        ],
        "partial_tables": {"customers": TABLE, "orders": TABLE},
    }

    rows = resolve._carry_unread_rows(kept, {}, {"customers": ["id"]}, lambda *_: {})

    assert rows[1]["fk_references"] == [reference]
