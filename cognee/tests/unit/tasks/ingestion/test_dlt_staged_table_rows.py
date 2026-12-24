"""SDK-2165: a table source's staged rows are deleted once cognee has read them.

A replace load rewrites its tables from the source, and nothing reads them between two
loads, so the staging database held a second copy of every database and CSV file a dataset
ingested for as long as the dataset lived. The rows a load keeps for later ones (merge,
append) stay.
"""

import sqlite3

import pytest

from cognee.tests.unit.tasks.ingestion.conftest import BRAIN_DATASET_ID, ingest

ROWS = [{"id": 1, "item": "Secret launch plan."}, {"id": 2, "item": "Pricing sheet."}]


def _orders(rows):
    dlt = pytest.importorskip("dlt")

    @dlt.resource(name="orders", primary_key="id")
    def orders():
        yield from rows

    return orders()


async def _load(rows, write_disposition="replace"):
    return await ingest.ingest_dlt_source(
        _orders(rows), "brain", BRAIN_DATASET_ID, write_disposition=write_disposition
    )


def _staged(staging_dir) -> tuple[int, bytes]:
    """(rows of ``orders`` left in staging, the bytes of the staging file)."""
    (dataset,) = staging_dir.glob("dlt_database_*__brain")
    with sqlite3.connect(dataset) as connection:
        count = connection.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    return count, dataset.read_bytes()


@pytest.mark.asyncio
async def test_a_replace_load_leaves_no_row_in_staging(staging, tmp_path):
    """The rows are deleted. The file is not vacuumed: it keeps its size, and the next
    load reuses the space."""
    rows = await _load(ROWS)

    assert sorted(row.row_data["item"] for row in rows) == ["Pricing sheet.", "Secret launch plan."]
    count, file = _staged(tmp_path)
    assert count == 0

    await _load(ROWS)

    assert len(_staged(tmp_path)[1]) == len(file)


@pytest.mark.asyncio
async def test_the_next_load_reads_what_the_source_holds_then(staging, tmp_path):
    await _load(ROWS)

    rows = await _load(ROWS[:1])

    assert [row.row_data["id"] for row in rows] == [1]
    assert rows.loaded_tables == {"orders"}


@pytest.mark.asyncio
async def test_a_source_that_holds_nothing_any_more_is_still_a_loaded_empty_table(
    staging, tmp_path
):
    """The tables being empty already must not make an empty snapshot look like no load."""
    await _load(ROWS)

    emptied = await _load([])

    assert list(emptied) == []
    assert emptied.loaded_tables == {"orders"}


@pytest.mark.asyncio
@pytest.mark.parametrize("write_disposition", ["merge", "append"])
async def test_rows_a_later_load_builds_on_are_kept(staging, tmp_path, write_disposition):
    await _load(ROWS, write_disposition)

    assert _staged(tmp_path)[0] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("write_disposition", ["merge", "append"])
async def test_a_load_that_follows_a_replace_load_says_its_table_was_emptied(
    staging, tmp_path, write_disposition
):
    """What it staged is what arrived since, not the table: read as the whole table, a
    one-row update removed every other row from the dataset."""
    first = await _load(ROWS)
    assert first.emptied_tables == frozenset()

    update = await _load([{"id": 2, "item": "New pricing sheet."}], write_disposition)

    assert [row.row_data["item"] for row in update] == ["New pricing sheet."]
    assert update.emptied_tables == {"orders"}
    # It stays so: the rows staged from here on never add up to the table.
    assert (await _load([{"id": 3, "item": "Roadmap."}], write_disposition)).emptied_tables == {
        "orders"
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("write_disposition", ["merge", "append"])
async def test_a_table_that_was_never_emptied_is_read_as_the_table(
    staging, tmp_path, write_disposition
):
    await _load(ROWS, write_disposition)

    assert (await _load(ROWS[:1], write_disposition)).emptied_tables == frozenset()


def _site(feeds_both: bool):
    """Two tables: each from a resource of its own, or both fed by one resource."""
    dlt = pytest.importorskip("dlt")
    columns = {"id": {"data_type": "bigint"}}

    @dlt.resource(name="pages", columns=columns, primary_key="id")
    def pages():
        yield {"id": 1}

    @dlt.transformer(data_from=pages, name="titles", columns=columns, primary_key="id")
    def titles(page):
        yield {"id": page["id"]}

    @dlt.transformer(data_from=pages, name="bodies", columns=columns, primary_key="id")
    def bodies(page):
        yield {"id": page["id"]}

    @dlt.resource(name="authors", columns=columns, primary_key="id")
    def authors():
        yield {"id": 1}

    @dlt.source
    def site():
        return (titles, bodies) if feeds_both else (pages, authors)

    return site()


def test_a_source_whose_tables_one_resource_feeds_is_staged_in_one_load():
    """Staged a table at a time, each load drew on the shared resource again: one that
    keeps state between runs had nothing left for the second table."""
    fed_by_one = _site(feeds_both=True)

    assert ingest._load_parts(fed_by_one, None) == [fed_by_one]
    assert len(ingest._load_parts(_site(feeds_both=False), None)) == 2
