"""SDK-2165: a sync of a table source reads only the rows that changed.

A table source (a database, a CSV file) is staged whole on every sync, and every staged
row was read, hashed and written into the manifest, whatever had changed. The rows cognee
applied are now recorded next to the staged ones (``dlt_row_state``), the comparison runs
in the staging database, and the manifest of a changed source shows the changed rows, the
nodes to delete. A changed row's targets are found by key among the applied rows, and
the edges unchanged rows had to it are read from the graph and written again.

Real add + cognify against local stores, on SQLite and on PostgreSQL staging. The DLT route
is LLM-free, and the embedder is replaced by one that records what it is asked to embed.
"""

import importlib
import json
from uuid import UUID

import pytest

import cognee
from cognee.tests.integration.tasks import test_dlt_row_level_apply as row_level
from cognee.tests.integration.tasks.test_dlt_row_level_apply import (
    DATASET,
    Source,
    _references,
    _row_texts,
    _rows,
    _values,
    bare,
)

embedded = row_level.embedded

ingest_module = importlib.import_module("cognee.tasks.ingestion.ingest_dlt_source")


async def _manifest() -> dict:
    """The manifest stored for the dataset's one table source."""
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Data
    from cognee.tasks.ingestion.dlt_utils import load_dlt_manifest

    async with get_relational_engine().get_async_session() as session:
        stored = (await session.execute(select(Data))).scalars().one()
    return await load_dlt_manifest(stored.raw_data_location)


@pytest.fixture
def rows_read(monkeypatch):
    """The names (``table:key``) of every staged row a sync read into memory."""
    read: list[str] = []
    read_table = ingest_module._read_single_table

    async def recording(**kwargs):
        rows = await read_table(**kwargs)
        read.extend(bare(f"{row.table_name}:{row.primary_key_value}") for row in rows)
        return rows

    monkeypatch.setattr(ingest_module, "_read_single_table", recording)
    state_module = importlib.import_module("cognee.tasks.ingestion.dlt_row_state")
    monkeypatch.setattr(state_module, "_read_single_table", recording)
    return read


@pytest.fixture
def loads(monkeypatch):
    """For every load a sync read: the tables it staged, and how many rows the tables
    of the loads before it still held in staging."""
    from sqlalchemy import text

    state_module = importlib.import_module("cognee.tasks.ingestion.dlt_row_state")
    seen: list[tuple[list[str], int]] = []
    earlier: list[str] = []
    read = state_module.SourceRead.read

    async def recording(self, staged):
        left = 0
        async with ingest_module._staging_connection(staged) as conn:
            for table in earlier:
                qualified = ingest_module._qualified_table(staged.relational_config, table)
                left += (await conn.execute(text(f"SELECT COUNT(*) FROM {qualified}"))).scalar()
        seen.append((sorted(bare(name) for name in staged.schema), left))
        earlier.extend(staged.schema)
        return await read(self, staged)

    monkeypatch.setattr(state_module.SourceRead, "read", recording)
    return seen


@pytest.mark.asyncio
async def test_a_source_is_staged_a_table_at_a_time_after_the_tables_it_points_at(
    embedded, tmp_path, loads
):
    source = Source(tmp_path / "shop.db")
    await source.sync()

    assert loads == [(["customers"], 0), (["orders"], 0)], (
        "orders point at customers, and customers were emptied before orders were staged"
    )
    assert len(await _rows()) == 5
    assert len(await _references()) == 3

    loads.clear()
    source.run("UPDATE orders SET status = 'shipped' WHERE id = 11")
    await source.sync()

    assert [tables for tables, _ in loads] == [["customers"], ["orders"]]
    assert (await _manifest())["version"] == 2
    assert ("orders:11", "customers:1") in await _references()


@pytest.mark.asyncio
async def test_tables_a_key_to_a_unique_column_links_are_staged_together(embedded, tmp_path, loads):
    source = Source(
        tmp_path / "stock.db",
        """
        CREATE TABLE products (sku TEXT UNIQUE, id INTEGER PRIMARY KEY);
        CREATE TABLE stock (
            id INTEGER PRIMARY KEY, sku TEXT REFERENCES products (sku), amount REAL
        );
        CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT);
        INSERT INTO products VALUES ('a-1', 1);
        INSERT INTO stock VALUES (1, 'a-1', 2.5);
        INSERT INTO notes VALUES (1, 'restock on monday');
        """,
    )
    await source.sync()

    assert sorted(tables for tables, _ in loads) == [["notes"], ["products", "stock"]]


@pytest.mark.asyncio
async def test_a_changed_key_found_in_a_later_load_stages_every_table_again(
    embedded, tmp_path, loads, rows_read
):
    source = Source(tmp_path / "shop.db")
    await source.sync()
    await source.sync()
    loads.clear()
    rows_read.clear()

    source.run(
        """
        ALTER TABLE orders RENAME TO old_orders;
        CREATE TABLE orders (
            id INTEGER, customer_id INTEGER REFERENCES customers (id), status TEXT,
            PRIMARY KEY (id, customer_id)
        );
        INSERT INTO orders SELECT * FROM old_orders;
        DROP TABLE old_orders;
        """
    )
    await source.sync()

    assert [tables for tables, _ in loads] == [["customers"], ["orders"]] * 2, (
        "customers were read by their changes before orders showed another key"
    )
    assert "base" not in await _manifest()
    assert sorted(await _rows()) == [
        "customers:1",
        "customers:2",
        "orders:10:1",
        "orders:11:1",
        "orders:12:2",
    ]
    assert len(await _references()) == 3


@pytest.mark.asyncio
async def test_a_changed_source_is_read_and_recorded_by_its_changes(embedded, tmp_path, rows_read):
    source = Source(tmp_path / "shop.db")
    await source.sync()
    assert len(rows_read) == 5 and "base" not in await _manifest()
    before = await _rows()
    rows_read.clear()
    embedded.clear()

    source.run("UPDATE orders SET status = 'shipped' WHERE id = 11")
    await source.sync()

    assert rows_read == ["orders:11"], "the row its foreign key points at is not read"
    manifest = await _manifest()
    assert manifest["version"] == 2
    (changed,) = manifest["rows"]
    assert changed["primary_key_value"] == "11"
    assert changed["replaces"] == manifest["removed"] == [before["orders:11"]]
    assert [ref["target_node_id"] for ref in changed["fk_references"]] == [before["customers:1"]]
    assert {bare(name): table["row_count"] for name, table in manifest["tables"].items()} == {
        "customers": 2,
        "orders": 3,
    }
    after = await _rows()
    assert {name: after[name] for name in after if name != "orders:11"} == {
        name: before[name] for name in before if name != "orders:11"
    }
    assert after["orders:11"] != before["orders:11"]
    assert len(_row_texts(embedded)) == 1
    assert ("orders:11", "customers:1") in await _references()
    assert "orders:status:shipped" in await _values()
    assert "orders:status:closed" not in await _values()


@pytest.mark.asyncio
async def test_an_unchanged_source_reads_no_row_and_keeps_its_manifest(
    embedded, tmp_path, rows_read
):
    source = Source(tmp_path / "shop.db")
    await source.sync()
    source.run("UPDATE orders SET status = 'shipped' WHERE id = 11")
    await source.sync()
    stored = await _manifest()
    rows_read.clear()
    embedded.clear()

    await source.sync()
    await source.sync()

    assert rows_read == []
    assert await _manifest() == stored
    assert embedded == []
    assert len(await _rows()) == 5


@pytest.mark.asyncio
async def test_a_removed_and_an_added_row(embedded, tmp_path, rows_read):
    source = Source(tmp_path / "shop.db")
    await source.sync()
    before = await _rows()
    rows_read.clear()

    source.run("DELETE FROM orders WHERE id = 12; INSERT INTO orders VALUES (13, 2, 'new')")
    await source.sync()

    assert rows_read == ["orders:13"]
    after = await _rows()
    assert set(after) == (set(before) - {"orders:12"}) | {"orders:13"}
    assert ("orders:13", "customers:2") in await _references()
    assert (await _manifest())["removed"] == [before["orders:12"]]

    rows_read.clear()
    source.run("DELETE FROM orders WHERE id = 13")
    await source.sync()
    assert rows_read == [], "a sync that only removes rows reads none"
    assert "orders:13" not in await _rows()


@pytest.mark.asyncio
async def test_a_changed_row_keeps_the_edges_of_the_rows_that_point_at_it(
    embedded, tmp_path, rows_read
):
    source = Source(tmp_path / "shop.db")
    await source.sync()
    rows_read.clear()
    embedded.clear()

    source.run("UPDATE customers SET name = 'Ada L.' WHERE id = 1")
    await source.sync()

    assert rows_read == ["customers:1"], (
        "the orders that point at it are not read: their edges are read from the graph"
    )
    assert len(_row_texts(embedded)) == 1
    assert await _references() == {
        ("orders:10", "customers:1"),
        ("orders:11", "customers:1"),
        ("orders:12", "customers:2"),
    }


@pytest.mark.asyncio
async def test_a_sync_of_one_table_leaves_the_rows_of_the_others(embedded, tmp_path, rows_read):
    """A sync may read some of a source's tables (a ``query`` on one of them). The rows of
    the tables it did not stage are not gone from the source."""
    source = Source(tmp_path / "shop.db")
    await source.sync()
    source.run("UPDATE customers SET name = 'Ada L.' WHERE id = 1")
    await source.sync()
    assert "base" in await _manifest(), "the stored manifest is one of changes"
    rows_read.clear()

    source.run("UPDATE orders SET status = 'closed' WHERE id = 10")
    await source.sync(query="SELECT * FROM orders WHERE id > 0")

    assert rows_read == ["orders:10"]
    assert set(await _rows()) == {
        "customers:1",
        "customers:2",
        "orders:10",
        "orders:11",
        "orders:12",
    }
    assert await _references() == {
        ("orders:10", "customers:1"),
        ("orders:11", "customers:1"),
        ("orders:12", "customers:2"),
    }


@pytest.mark.asyncio
async def test_changes_made_before_cognify_ran_are_carried_by_the_next_sync(
    embedded, tmp_path, rows_read
):
    source = Source(tmp_path / "shop.db")
    await source.sync()
    before = await _rows()

    source.run("UPDATE orders SET status = 'shipped' WHERE id = 11")
    await cognee.add(f"sqlite:///{source.path}", dataset_name=DATASET)
    source.run("UPDATE orders SET status = 'lost' WHERE id = 12")
    rows_read.clear()
    await cognee.add(f"sqlite:///{source.path}", dataset_name=DATASET)

    assert {"orders:11", "orders:12"} <= set(rows_read), (
        "the row the waiting manifest changed is read again with the newly changed one"
    )
    manifest = await _manifest()
    assert {before["orders:11"], before["orders:12"]} <= set(manifest["removed"])

    await cognee.cognify(datasets=[DATASET])
    values = await _values()
    assert {"orders:status:shipped", "orders:status:lost"} <= values
    assert "orders:status:closed" not in values
    assert len(await _rows()) == 5

    rows_read.clear()
    await source.sync()
    assert rows_read == []


@pytest.mark.asyncio
async def test_a_run_that_failed_midway_is_finished_by_the_next_sync(
    embedded, tmp_path, monkeypatch
):
    edges_module = importlib.import_module("cognee.tasks.ingestion.extract_dlt_source_edges")
    source = Source(tmp_path / "shop.db")
    await source.sync()

    async def unreachable(*_args, **_kwargs):
        raise ConnectionError("the graph store is unreachable")

    source.run("UPDATE orders SET status = 'shipped' WHERE id = 11")
    with monkeypatch.context() as outage:
        outage.setattr(edges_module, "emit_dlt_schema_graph", unreachable)
        with pytest.raises(Exception, match="the graph store is unreachable"):
            await source.sync()

    source.run("UPDATE orders SET status = 'returned' WHERE id = 11")
    await source.sync()

    values = await _values()
    assert "orders:status:returned" in values
    assert not {"orders:status:shipped", "orders:status:closed"} & values
    assert len(await _rows()) == 5
    assert ("orders:11", "customers:1") in await _references()


@pytest.mark.asyncio
async def test_changed_output_settings_read_the_source_whole(embedded, tmp_path, rows_read):
    source = Source(tmp_path / "shop.db")
    await source.sync()
    await source.sync()
    rows_read.clear()
    embedded.clear()

    # PostgreSQL staging names a table with its dataset, and a selection names it as staged.
    await source.sync(column_value_columns={"orders": [], f"{DATASET}.orders": [], "*": ["*"]})

    assert len(rows_read) == 5, "what is emitted for a row changed, for every row"
    assert "base" not in await _manifest()
    assert len(_row_texts(embedded)) == 3, "and the rows whose output changed are written again"


@pytest.mark.asyncio
async def test_a_graph_that_lost_the_source_asks_for_it_whole(embedded, tmp_path, rows_read):
    source = Source(tmp_path / "shop.db")
    await source.sync()
    await source.sync()

    from cognee.infrastructure.databases.graph import get_graph_engine

    await (await get_graph_engine()).delete_graph()
    source.run("UPDATE orders SET status = 'shipped' WHERE id = 11")
    with pytest.raises(Exception, match="Add the source again"):
        await source.sync()

    rows_read.clear()
    await source.sync()

    assert len(rows_read) == 5
    assert len(await _rows()) == 5
    assert "orders:status:shipped" in await _values()


@pytest.mark.asyncio
async def test_rows_that_share_a_key_leave_the_source_read_whole(embedded, tmp_path, rows_read):
    source = Source(
        tmp_path / "log.db",
        "CREATE TABLE events (kind TEXT, note TEXT);"
        "INSERT INTO events VALUES ('login', 'a'), ('login', 'b'), ('logout', 'c');",
    )
    await source.sync()
    await source.sync()
    rows_read.clear()

    source.run("UPDATE events SET note = 'z' WHERE note = 'c'")
    await source.sync()

    assert len(rows_read) == 3
    assert "base" not in await _manifest()


@pytest.mark.asyncio
async def test_a_row_limit_leaves_the_source_read_as_it_is(embedded, tmp_path, rows_read):
    source = Source(tmp_path / "shop.db")
    await source.sync(max_rows_per_table=2)
    rows_read.clear()

    await source.sync(max_rows_per_table=2)

    assert len(rows_read) == 4
    assert "base" not in await _manifest()


@pytest.mark.asyncio
async def test_composite_keys_empty_cells_and_a_key_to_a_unique_column(
    embedded, tmp_path, rows_read
):
    source = Source(
        tmp_path / "stock.db",
        """
        CREATE TABLE products (sku TEXT UNIQUE, id INTEGER PRIMARY KEY, photo BLOB, note TEXT);
        CREATE TABLE stock (
            warehouse TEXT, shelf INTEGER, sku TEXT REFERENCES products (sku), amount REAL,
            PRIMARY KEY (warehouse, shelf)
        );
        INSERT INTO products VALUES ('a-1', 1, x'00ff10', NULL), ('b-2', 2, NULL, '');
        INSERT INTO stock VALUES ('north', 1, 'a-1', 2.5), ('north', 2, 'b-2', NULL),
            ('south', 1, 'a-1', 0);
        """,
    )
    await source.sync()
    await source.sync()
    before = await _rows()
    rows_read.clear()

    await source.sync()
    assert rows_read == [], "an empty cell, a blob and a number compare equal to themselves"

    source.run("UPDATE stock SET amount = 3 WHERE warehouse = 'north' AND shelf = 2")
    await source.sync()

    assert set(rows_read) == {"stock:north:2", "products:2"}, (
        "a key to a UNIQUE column finds its row by reading it"
    )
    after = await _rows()
    changed = {name for name in after if after[name] != before.get(name)}
    assert changed == {"stock:north:2"}

    rows_read.clear()
    source.run("UPDATE products SET note = NULL WHERE id = 2")
    await source.sync()

    assert rows_read == ["products:2"], "an empty text is not an absent one"
    nodes, edges = await row_level._graph()
    names = {str(node_id): bare(props.get("name")) for node_id, props in nodes}
    assert {
        (names[str(start)], names[str(end)])
        for start, end, relationship, _ in edges
        if relationship == "sku_references_products"
    } == {
        ("stock:north:1", "products:1"),
        ("stock:north:2", "products:2"),
        ("stock:south:1", "products:1"),
    }


LEDGER = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers (id), status TEXT,
    updated_at INTEGER NOT NULL
);
INSERT INTO customers VALUES (1, 'Ada'), (2, 'Ben');
INSERT INTO orders VALUES (10, 1, 'open', 1), (11, 1, 'closed', 2), (12, 2, 'open', 3);
"""
BY_CURSOR = {"cursor_columns": {"orders": "updated_at"}}


@pytest.fixture
def staged_orders(monkeypatch):
    """How many rows of ``orders`` each load that staged the table held."""
    from sqlalchemy import text

    state_module = importlib.import_module("cognee.tasks.ingestion.dlt_row_state")
    counts: list[int] = []
    read = state_module.SourceRead.read

    async def recording(self, staged):
        for table in staged.schema:
            if bare(table) == "orders":
                qualified = ingest_module._qualified_table(staged.relational_config, table)
                async with ingest_module._staging_connection(staged) as conn:
                    counts.append(
                        (await conn.execute(text(f"SELECT COUNT(*) FROM {qualified}"))).scalar()
                    )
        return await read(self, staged)

    monkeypatch.setattr(state_module.SourceRead, "read", recording)
    return counts


@pytest.mark.asyncio
async def test_a_table_read_by_a_cursor_stages_only_its_new_rows(
    embedded, tmp_path, rows_read, staged_orders
):
    source = Source(tmp_path / "ledger.db", LEDGER)
    await source.sync(**BY_CURSOR)
    assert staged_orders == [3]
    assert len(await _rows()) == 5
    before = await _rows()
    rows_read.clear()
    staged_orders.clear()

    source.run(
        "UPDATE orders SET status = 'shipped', updated_at = 4 WHERE id = 11;"
        "DELETE FROM orders WHERE id = 12"
    )
    await source.sync(**BY_CURSOR)

    assert staged_orders == [1], "only the row past the last value seen was staged"
    assert rows_read == ["orders:11"]
    after = await _rows()
    assert set(after) == set(before) - {"orders:12"}, "the row that left is found by its key"
    assert after["orders:11"] != before["orders:11"]
    assert await _references() == {("orders:10", "customers:1"), ("orders:11", "customers:1")}
    assert "orders:status:shipped" in await _values()

    rows_read.clear()
    staged_orders.clear()
    stored = await _manifest()
    await source.sync(**BY_CURSOR)

    assert staged_orders == [0] and rows_read == []
    assert await _manifest() == stored
    assert await _rows() == after, "a table with nothing new is not a table that is gone"


@pytest.mark.asyncio
async def test_a_source_read_whole_forgets_its_cursors(embedded, tmp_path, staged_orders):
    source = Source(tmp_path / "ledger.db", LEDGER)
    await source.sync(**BY_CURSOR)
    await source.sync(**BY_CURSOR)
    staged_orders.clear()

    # What is emitted for a row changed, so every row is read again.
    await source.sync(
        column_value_columns={"orders": [], f"{DATASET}.orders": [], "*": ["*"]},
        **BY_CURSOR,
    )

    assert staged_orders == [3], "every row, although none is past the last value seen"
    assert "base" not in await _manifest()
    assert len(await _rows()) == 5

    source.run("DELETE FROM orders")
    await source.sync(
        column_value_columns={"orders": [], f"{DATASET}.orders": [], "*": ["*"]},
        **BY_CURSOR,
    )
    assert sorted(await _rows()) == ["customers:1", "customers:2"]


@pytest.mark.asyncio
async def test_an_add_that_fails_after_a_cursor_load_is_made_up_by_the_next(
    embedded, tmp_path, monkeypatch
):
    """dlt does not send a row twice once its cursor is past it. The rows a sync read were
    deleted from staging at once, so an add that failed after that lost them for good."""
    source = Source(tmp_path / "ledger.db", LEDGER)
    await source.sync(**BY_CURSOR)
    source.run("UPDATE orders SET status = 'shipped', updated_at = 4 WHERE id = 11")
    resolve = importlib.import_module("cognee.tasks.ingestion.resolve_dlt_sources")

    async def failing(*_args, **_kwargs):
        raise RuntimeError("the add failed after the rows were read")

    with monkeypatch.context() as failed:
        failed.setattr(resolve, "_build_source_manifest_item", failing)
        with pytest.raises(Exception, match="after the rows were read"):
            await source.sync(**BY_CURSOR)
    assert "orders:status:shipped" not in await _values()

    await source.sync(**BY_CURSOR)

    assert "orders:status:shipped" in await _values()
    assert len(await _rows()) == 5


@pytest.mark.asyncio
async def test_another_query_reads_a_table_read_by_a_cursor_whole(embedded, tmp_path):
    """What a cursor has read past depends on the rows the query selects. Under another
    query the old cursor skipped rows it had never seen, while the key scan removed the
    rows of the old one: the source ended up empty."""
    source = Source(tmp_path / "ledger.db", LEDGER)
    await source.sync(query="SELECT * FROM orders WHERE customer_id = 2", **BY_CURSOR)
    assert set(await _rows()) == {"orders:12"}

    await source.sync(query="SELECT * FROM orders WHERE customer_id = 1", **BY_CURSOR)

    assert set(await _rows()) == {"orders:10", "orders:11"}


@pytest.mark.asyncio
async def test_a_cursor_on_a_column_the_table_lacks_is_refused(embedded, tmp_path):
    source = Source(tmp_path / "ledger.db", LEDGER)
    with pytest.raises(Exception, match="orders.touched_at"):
        await source.sync(cursor_columns={"orders": "touched_at"})


@pytest.mark.asyncio
async def test_an_updated_csv_file_is_read_by_its_changes(embedded, tmp_path, rows_read):
    """add() refuses a changed file; update() keeps the memory of a table source, so its
    re-add compares the file with the rows cognee applied and cognify replaces one row."""
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Data

    path = tmp_path / "people.csv"
    path.write_text("id,name,city\n1,Ada,Berlin\n2,Ben,Paris\n3,Cyd,Rome\n")
    await cognee.add(str(path), dataset_name=DATASET)
    await cognee.cognify(datasets=[DATASET])
    await cognee.add(str(path), dataset_name=DATASET)
    assert len(rows_read) == 3, "the same file again is not read: its add is skipped"
    async with get_relational_engine().get_async_session() as session:
        stored = (await session.execute(select(Data))).scalars().one()
    kept = await _rows()
    rows_read.clear()
    embedded.clear()

    path.write_text("id,name,city\n1,Ada,Berlin\n2,Ben,Madrid\n3,Cyd,Rome\n")
    result = await cognee.update(
        data_id=stored.id, data=str(path), dataset_id=stored_dataset_id(stored)
    )

    assert result["status"] == "full_rebuild"
    assert rows_read == ["people:2"]
    manifest = await _manifest()
    assert manifest["base"] and len(manifest["rows"]) == 1
    rows = await _rows()
    assert len(rows) == 3
    assert {key for key in rows if rows[key] == kept.get(key)} == {"people:1", "people:3"}
    values = await _values()
    assert "people:city:Madrid" in values and "people:city:Paris" not in values
    assert len(_row_texts(embedded)) == 1 and "Madrid" in _row_texts(embedded)[0]


@pytest.mark.asyncio
async def test_a_table_source_replaced_by_a_document_loses_its_rows(embedded, tmp_path):
    """update() keeps a table source's memory for the comparison only: content of another
    kind under the same id leaves none of the source's rows in the graph."""
    from sqlalchemy import select

    from cognee.api.v1.update.update import replace_document_content
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Data
    from cognee.modules.users.methods import get_default_user

    path = tmp_path / "people.csv"
    path.write_text("id,name,city\n1,Ada,Berlin\n2,Ben,Paris\n")
    await cognee.add(str(path), dataset_name=DATASET)
    await cognee.cognify(datasets=[DATASET])
    assert len(await _rows()) == 2
    async with get_relational_engine().get_async_session() as session:
        stored = (await session.execute(select(Data))).scalars().one()

    await replace_document_content(
        stored.id, "Ada moved to Madrid.", stored_dataset_id(stored), await get_default_user()
    )

    async with get_relational_engine().get_async_session() as session:
        replaced = (await session.execute(select(Data))).scalars().one()
    assert replaced.id == stored.id and not replaced.system_metadata
    assert await _rows() == {} and await _values() == set()


@pytest.mark.asyncio
async def test_an_updated_dlt_resource_is_read_by_its_changes(embedded, rows_read):
    import dlt
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Data

    people = [{"id": 1, "name": "Ada"}, {"id": 2, "name": "Ben"}]
    await cognee.add(dlt.resource(people, name="people", primary_key="id"), DATASET)
    await cognee.cognify(datasets=[DATASET])
    async with get_relational_engine().get_async_session() as session:
        stored = (await session.execute(select(Data))).scalars().one()
    rows_read.clear()

    people = [{"id": 1, "name": "Ada"}, {"id": 2, "name": "Bea"}, {"id": 3, "name": "Cyd"}]
    await cognee.update(
        data_id=stored.id,
        data=dlt.resource(people, name="people", primary_key="id"),
        dataset_id=stored_dataset_id(stored),
    )

    assert sorted(rows_read) == ["people:2", "people:3"]
    assert sorted(await _rows()) == ["people:1", "people:2", "people:3"]


def stored_dataset_id(stored):
    return UUID(next(iter(stored.pipeline_status["add_pipeline"])))
