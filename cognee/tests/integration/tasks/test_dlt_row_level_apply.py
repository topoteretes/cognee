"""SDK-2165: a changed table source replaces only the rows that changed.

A dlt table source (a database, a CSV file) was purged and built again whole whenever any
of its rows changed: one changed cell re-embedded every row. Each row now owns its node,
its vector and the edges that start at it, so a cognify of a changed source deletes the
rows the source no longer has as the graph holds them, emits the new and changed ones, and
leaves the rest alone. A foreign-key edge to a row that changed is written again without
its own row being emitted, and a value no row holds any more is removed.

Real add + cognify against local stores; the DLT route is LLM-free, and the embedder is
replaced by one that records what it is asked to embed.
"""

import importlib
import logging
import os
import pathlib
import sqlite3
import uuid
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

DATASET = "shop"
SHOP = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers (id), status TEXT
);
INSERT INTO customers VALUES (1, 'Ada', 'Germany'), (2, 'Ben', 'Germany');
INSERT INTO orders VALUES (10, 1, 'open'), (11, 1, 'closed'), (12, 2, 'open');
"""


@pytest_asyncio.fixture(params=["sqlite", "postgres"])
async def embedded(request, tmp_path, monkeypatch):
    """A clean environment, staging on SQLite and on PostgreSQL; yields every text the
    embedder was asked to embed."""
    pytest.importorskip("dlt")
    pytest.importorskip("ladybug")
    from cognee.infrastructure.databases.relational import get_relational_config
    from cognee.tests.integration.tasks.connectors.test_dlt_forget_residue import (
        PG,
        _pg_admin,
        _pg_staging_databases,
    )

    # Put back afterwards: a later test would otherwise connect to the dropped database.
    relational_config = get_relational_config()
    configured = {
        key: getattr(relational_config, key)
        for key in ("db_provider", "db_host", "db_port", "db_username", "db_password", "db_name")
    }
    database = None
    if request.param == "postgres":
        # CI sets TEST_POSTGRES_HOST: a missing driver there must fail, not skip the half.
        if os.environ.get("TEST_POSTGRES_HOST"):
            import asyncpg
        else:
            asyncpg = pytest.importorskip("asyncpg")
        database = f"sdk2165_{uuid.uuid4().hex[:8]}"
        try:
            await _pg_admin(f'create database "{database}"')
        except (OSError, asyncpg.PostgresError) as error:
            if os.environ.get("TEST_POSTGRES_HOST"):
                raise
            pytest.skip(f"no Postgres on localhost:5432 ({type(error).__name__})")
        staging_before = await _pg_staging_databases()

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

    if database:
        cognee.config.set_relational_db_config(
            {
                "db_provider": "postgres",
                "db_host": PG["host"],
                "db_port": str(PG["port"]),
                "db_username": PG["user"],
                "db_password": PG["password"],
                "db_name": database,
            }
        )
    else:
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
    if database:
        await _pg_admin(f'drop database if exists "{database}" with (force)')
        # Staging databases are named after dataset ids, which the prune just deleted.
        for staging_db in await _pg_staging_databases() - staging_before:
            await _pg_admin(f'drop database if exists "{staging_db}" with (force)')
    cognee.config.set_relational_db_config(configured)


class Source:
    """A SQLite database that is synced into the dataset as often as it is changed."""

    def __init__(self, path: pathlib.Path, sql: str = SHOP):
        self.path = path
        self.run(sql)

    def run(self, sql: str) -> None:
        connection = sqlite3.connect(self.path)
        connection.executescript(sql)
        connection.commit()
        connection.close()

    async def sync(self, **options) -> None:
        await cognee.add(f"sqlite:///{self.path}", dataset_name=DATASET, **options)
        await cognee.cognify(datasets=[DATASET])


async def _graph():
    from cognee.infrastructure.databases.graph import get_graph_engine

    return await (await get_graph_engine()).get_graph_data()


def bare(name: str | None) -> str | None:
    """A name without the dataset PostgreSQL staging puts in front of its tables."""
    return name.removeprefix(f"{DATASET}.") if name else name


async def _rows() -> dict[str, str]:
    """Row name (``table:key``) -> node id, of every row in the graph."""
    nodes, _ = await _graph()
    return {
        bare(props["name"]): str(node_id)
        for node_id, props in nodes
        if props.get("type") == "DltRow"
    }


async def _values() -> set[str]:
    nodes, _ = await _graph()
    return {bare(props["name"]) for _, props in nodes if props.get("type") == "DltColumn"}


async def _references() -> set[tuple[str, str]]:
    """(order, customer) of every foreign-key edge between rows."""
    nodes, edges = await _graph()
    names = {str(node_id): bare(props.get("name")) for node_id, props in nodes}
    return {
        (names[str(source)], names[str(target)])
        for source, target, relationship, _ in edges
        if relationship == "customer_id_references_customers"
    }


def _row_texts(texts: list[str]) -> list[str]:
    return [
        text.replace(f"Table: {DATASET}.", "Table: ", 1)
        for text in texts
        if text.startswith("Table: ")
    ]


@pytest.mark.asyncio
async def test_one_changed_row_is_the_only_row_embedded_again(embedded, tmp_path):
    source = Source(tmp_path / "shop.db")
    await source.sync()
    before = await _rows()
    assert len(_row_texts(embedded)) == 5
    embedded.clear()

    source.run("UPDATE orders SET status = 'shipped' WHERE id = 11")
    await source.sync()

    after = await _rows()
    assert [text for text in _row_texts(embedded)] == [
        "Table: orders\nRow Data:\n  id: 11\n  customer_id: 1\n  status: shipped"
    ]
    assert after["orders:11"] != before["orders:11"]
    assert {name: after[name] for name in after if name != "orders:11"} == {
        name: before[name] for name in before if name != "orders:11"
    }
    assert ("orders:11", "customers:1") in await _references()


@pytest.mark.asyncio
async def test_a_sync_of_an_unchanged_source_embeds_nothing(embedded, tmp_path):
    source = Source(tmp_path / "shop.db")
    await source.sync()
    before = await _rows()
    embedded.clear()

    await source.sync()

    assert embedded == []
    assert await _rows() == before


@pytest.mark.asyncio
async def test_a_removed_row_goes_with_the_value_only_it_held(embedded, tmp_path):
    source = Source(tmp_path / "shop.db")
    await source.sync()
    assert {"orders:status:closed", "orders:status:open"} <= await _values()
    embedded.clear()

    source.run("DELETE FROM orders WHERE id = 11")
    await source.sync()

    assert "orders:11" not in await _rows()
    values = await _values()
    assert "orders:status:closed" not in values, "no row holds the value any more"
    assert "orders:status:open" in values, "two rows still hold it"
    assert _row_texts(embedded) == [], "a removal embeds no row"


@pytest.mark.asyncio
async def test_a_value_a_new_row_takes_over_is_kept(embedded, tmp_path):
    """The row that held the value is replaced in the same sync by one that holds it too."""
    source = Source(tmp_path / "shop.db")
    await source.sync()

    source.run("DELETE FROM orders WHERE id = 11; INSERT INTO orders VALUES (13, 2, 'closed')")
    await source.sync()

    assert "orders:status:closed" in await _values()
    assert {"orders:13", "orders:10", "orders:12"} <= set(await _rows())


@pytest.mark.asyncio
async def test_the_rows_that_reference_a_changed_row_point_at_it_again(embedded, tmp_path):
    source = Source(tmp_path / "shop.db")
    await source.sync()
    before = await _rows()
    embedded.clear()

    source.run("UPDATE customers SET country = 'Austria' WHERE id = 1")
    await source.sync()

    after = await _rows()
    assert after["customers:1"] != before["customers:1"]
    # Its orders are the rows they were: not emitted, and so not embedded again.
    assert (after["orders:10"], after["orders:11"]) == (before["orders:10"], before["orders:11"])
    assert _row_texts(embedded) == [
        "Table: customers\nRow Data:\n  id: 1\n  name: Ada\n  country: Austria"
    ]
    assert await _references() == {
        ("orders:10", "customers:1"),
        ("orders:11", "customers:1"),
        ("orders:12", "customers:2"),
    }


@pytest.mark.asyncio
async def test_another_selection_of_cells_replaces_the_rows_it_changes(embedded, tmp_path):
    """A row's id follows its content only: what was emitted for it is compared too."""
    source = Source(tmp_path / "shop.db")
    await source.sync()
    before = await _rows()
    embedded.clear()

    # No cell of an order is a value node any more; a customer's are as they were.
    # PostgreSQL staging names a table with its dataset, and a selection names it as staged.
    await source.sync(column_value_columns={"orders": [], f"{DATASET}.orders": [], "*": ["*"]})

    assert await _rows() == before
    assert sorted(_row_texts(embedded)) == [
        "Table: orders\nRow Data:\n  id: 10\n  customer_id: 1\n  status: open",
        "Table: orders\nRow Data:\n  id: 11\n  customer_id: 1\n  status: closed",
        "Table: orders\nRow Data:\n  id: 12\n  customer_id: 2\n  status: open",
    ]


@pytest.mark.asyncio
async def test_a_source_added_under_other_node_sets_moves_every_row(embedded, tmp_path):
    """One row changed and the source was added under another node set: the rows that
    did not change stayed in the old one, so a search of either set saw part of it."""
    source = Source(tmp_path / "shop.db")
    await source.sync(node_set=["sales"])
    embedded.clear()

    source.run("UPDATE orders SET status = 'closed' WHERE id = 10")
    await source.sync(node_set=["finance"])

    assert len(_row_texts(embedded)) == 5, "every row is written under the new node set"
    nodes, _ = await _graph()
    sets = [str(props.get("belongs_to_set")) for _, props in nodes if props.get("type") == "DltRow"]
    assert len(sets) == 5
    assert all("finance" in names and "sales" not in names for names in sets)


async def _instants() -> set[str]:
    nodes, _ = await _graph()
    return {props["timestamp_str"] for _, props in nodes if props.get("type") == "Timestamp"}


@pytest.mark.asyncio
async def test_a_removed_row_goes_with_the_instant_only_it_held(embedded, tmp_path):
    """A time node is the source's, like a value node: it was left behind, with its edge
    from the column, when the last row that stated it was removed."""
    source = Source(
        tmp_path / "shop.db",
        SHOP
        + "CREATE TABLE visits (id INTEGER PRIMARY KEY, day TEXT);"
        + "INSERT INTO visits VALUES (1, '2024-03-01'), (2, '2024-03-01'), (3, '2024-06-20');",
    )
    await source.sync()
    assert {"2024-03-01", "2024-06-20"} <= await _instants()

    source.run("DELETE FROM visits WHERE id IN (2, 3)")
    await source.sync()

    instants = await _instants()
    assert "2024-06-20" not in instants, "no row states it any more"
    assert "2024-03-01" in instants, "a row still states it"


@pytest.mark.asyncio
async def test_a_source_built_before_rows_owned_their_output_is_built_whole_once(
    embedded, tmp_path, monkeypatch
):
    chunk_ownership = importlib.import_module("cognee.tasks.storage.chunk_ownership")
    schema_graph = importlib.import_module("cognee.tasks.ingestion.dlt_schema_graph")
    resolve = importlib.import_module("cognee.tasks.ingestion.resolve_dlt_sources")
    source = Source(tmp_path / "shop.db")

    async def owned_by_the_source(graph_engine, edges, _row_ids, provenance_kwargs):
        await graph_engine.add_edges(edges, **provenance_kwargs)

    async def no_row_state(*_args, **_kwargs):
        return None

    with monkeypatch.context() as earlier_release:
        earlier_release.setattr(chunk_ownership, "_CHUNK_TYPE_NAMES", frozenset({"DocumentChunk"}))
        earlier_release.setattr(schema_graph, "_add_edges_with_their_owners", owned_by_the_source)
        # Nor did that release record which rows it applied.
        earlier_release.setattr(resolve, "stored_table_manifest", no_row_state)
        await source.sync()
    embedded.clear()

    source.run("UPDATE orders SET status = 'shipped' WHERE id = 11")
    await source.sync()

    assert len(_row_texts(embedded)) == 5, "its rows cannot be told apart, so all are built"
    assert "orders:status:closed" not in await _values()
    embedded.clear()

    source.run("UPDATE orders SET status = 'returned' WHERE id = 11")
    await source.sync()

    assert len(_row_texts(embedded)) == 1, "from then on only the changed row is"


@pytest.mark.asyncio
async def test_a_run_that_fails_after_deleting_rows_is_finished_by_the_next(
    embedded, tmp_path, monkeypatch
):
    edges_module = importlib.import_module("cognee.tasks.ingestion.extract_dlt_source_edges")
    source = Source(tmp_path / "shop.db")
    await source.sync()
    emit = edges_module.emit_dlt_schema_graph

    async def unreachable(*_args, **_kwargs):
        raise ConnectionError("the graph store is unreachable")

    source.run("UPDATE orders SET status = 'shipped' WHERE id = 11")
    monkeypatch.setattr(edges_module, "emit_dlt_schema_graph", unreachable)
    with pytest.raises(Exception, match="the graph store is unreachable"):
        await source.sync()

    monkeypatch.setattr(edges_module, "emit_dlt_schema_graph", emit)
    await cognee.cognify(datasets=[DATASET])

    assert ("orders:11", "customers:1") in await _references()
    assert "orders:status:shipped" in await _values()
    assert len(await _rows()) == 5


async def _schema_nodes() -> set[tuple[str, str]]:
    """(type, name) of every table, column and foreign-key node in the graph."""
    nodes, _ = await _graph()
    return {
        (props["type"], props["name"].replace(f"{DATASET}.", ""))
        for _, props in nodes
        if props.get("type") in ("SchemaTable", "SchemaColumn", "SchemaRelationship")
    }


ORDERS_SCHEMA_NODES = {
    ("SchemaTable", "orders"),
    ("SchemaColumn", "orders:status"),
    ("SchemaRelationship", "orders:customer_id->customers:id"),
}


@pytest.mark.asyncio
async def test_a_dropped_table_goes_with_its_table_column_and_foreign_key_nodes(embedded, tmp_path):
    source = Source(tmp_path / "shop.db")
    await source.sync()
    before = await _schema_nodes()
    assert ORDERS_SCHEMA_NODES <= before

    source.run("DROP TABLE orders")
    await source.sync()

    assert await _schema_nodes() == {node for node in before if not node[1].startswith("orders")}
    assert set(await _rows()) == {"customers:1", "customers:2"}
    assert not {value for value in await _values() if value.startswith("orders:")}


@pytest.mark.asyncio
async def test_a_removed_foreign_key_goes_with_its_node(embedded, tmp_path):
    source = Source(tmp_path / "shop.db")
    await source.sync()
    before = await _schema_nodes()

    source.run(
        """
        CREATE TABLE unlinked (id INTEGER PRIMARY KEY, customer_id INTEGER, status TEXT);
        INSERT INTO unlinked SELECT * FROM orders;
        DROP TABLE orders;
        ALTER TABLE unlinked RENAME TO orders;
        """
    )
    await source.sync()

    # Without the key its column is a value like any other, with a column node.
    assert await _schema_nodes() == before - {
        ("SchemaRelationship", "orders:customer_id->customers:id")
    } | {("SchemaColumn", "orders:customer_id")}
    assert await _references() == set()
    _, edges = await _graph()
    assert not [edge for edge in edges if edge[2] in ("has_foreign_key", "references_table")]


@pytest.mark.asyncio
async def test_a_column_left_without_values_goes_with_its_node(embedded, tmp_path):
    source = Source(tmp_path / "shop.db")
    await source.sync()
    before = await _schema_nodes()

    source.run("UPDATE orders SET status = NULL")
    await source.sync()

    assert await _schema_nodes() == before - {("SchemaColumn", "orders:status")}
    assert not {value for value in await _values() if value.startswith("orders:status:")}


def _orders_of(source_name: str, rows: list[dict]):
    """A dlt source of its own name that stages a table ``orders``."""
    import dlt

    @dlt.resource(name="orders", primary_key="id", write_disposition="replace")
    def orders():
        yield from rows

    @dlt.source(name=source_name)
    def shop():
        return orders

    return shop()


async def _sync_orders(source_name: str, rows: list[dict]) -> None:
    await cognee.add(
        _orders_of(source_name, rows),
        dataset_name=DATASET,
        primary_key="id",
        write_disposition="replace",
        max_rows_per_table=0,
    )
    await cognee.cognify(datasets=[DATASET])


@pytest.mark.asyncio
async def test_a_value_another_source_still_holds_stays_and_that_source_is_untouched(
    embedded, tmp_path
):
    """Two sources that stage a table of one name share the node of a value both hold."""
    north = [{"id": 1, "status": "open"}, {"id": 2, "status": "closed"}]
    south = [{"id": 7, "status": "closed"}]
    await _sync_orders("north", north)
    await _sync_orders("south", south)
    before = await _rows()
    assert set(before) == {"orders:1", "orders:2", "orders:7"}
    embedded.clear()

    await _sync_orders("north", north[:1])

    after = await _rows()
    assert after == {name: node_id for name, node_id in before.items() if name != "orders:2"}
    assert "orders:status:closed" in await _values(), "the other source's order holds it"
    assert _row_texts(embedded) == []

    await _sync_orders("south", [{"id": 7, "status": "open"}])

    assert "orders:status:closed" not in await _values()
    assert set(await _rows()) == {"orders:1", "orders:7"}


def _orders(rows: list[dict]):
    import dlt

    @dlt.resource(name="orders", primary_key="id")
    def orders():
        yield from rows

    return orders()


@pytest.mark.asyncio
@pytest.mark.parametrize("write_disposition", ["merge", "append"])
async def test_an_update_after_a_full_load_keeps_the_rows_it_does_not_name(
    embedded, write_disposition
):
    """A replace load leaves no row in staging, so the update that follows staged one row.
    Read as the whole table, it removed every other row from the dataset."""
    await cognee.add(
        _orders([{"id": 1, "status": "open"}, {"id": 2, "status": "open"}]), dataset_name=DATASET
    )
    await cognee.cognify(datasets=[DATASET])
    before = await _rows()
    assert set(before) == {"orders:1", "orders:2"}

    await cognee.add(
        _orders([{"id": 3, "status": "open"}]),
        dataset_name=DATASET,
        write_disposition=write_disposition,
    )
    await cognee.cognify(datasets=[DATASET])

    after = await _rows()
    assert set(after) == {"orders:1", "orders:2", "orders:3"}
    assert (after["orders:1"], after["orders:2"]) == (before["orders:1"], before["orders:2"])


@pytest.mark.asyncio
async def test_a_merge_update_after_a_full_load_replaces_the_row_with_its_key(embedded):
    await cognee.add(
        _orders([{"id": 1, "status": "open"}, {"id": 2, "status": "open"}]), dataset_name=DATASET
    )
    await cognee.cognify(datasets=[DATASET])
    before = await _rows()

    await cognee.add(
        _orders([{"id": 2, "status": "closed"}]), dataset_name=DATASET, write_disposition="merge"
    )
    await cognee.cognify(datasets=[DATASET])

    after = await _rows()
    assert set(after) == {"orders:1", "orders:2"}
    assert after["orders:1"] == before["orders:1"]
    assert after["orders:2"] != before["orders:2"]
