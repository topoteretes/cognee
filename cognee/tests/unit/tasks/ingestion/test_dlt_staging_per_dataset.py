"""dlt staging belongs to one dataset id, never to a dataset name.

A dataset name is unique only per owner and tenant. Staging keyed by the name put two
users' ``main_dataset`` into one database: a same-named table held both users' rows, the
read-back after a load returned all of them, and a drop removed the staging of both. These
tests run the real pipeline on SQLite with two datasets that share a name.
"""

import importlib
from uuid import UUID

import pytest

from cognee.tasks.ingestion.create_dlt_source import create_dlt_source_from_csv
from cognee.tasks.ingestion.dlt_utils import (
    DOCUMENT_SOURCE_ATTR,
    PIPELINE_SCOPE_ATTR,
    pipeline_name_for_scope,
)
from cognee.tasks.ingestion.exceptions.exceptions import InvalidDLTArgumentError

ingest = importlib.import_module("cognee.tasks.ingestion.ingest_dlt_source")

ALICE = UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
MALLORY = UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")


def _csv(tmp_path, owner: str, rows: list[str]):
    """``customers.csv`` of one owner: both owners use the same file name."""
    folder = tmp_path / owner
    folder.mkdir()
    path = folder / "customers.csv"
    path.write_text("id,name\n" + "\n".join(rows) + "\n")
    return create_dlt_source_from_csv(str(path), source_name="customers")


def _cursor_source(dlt, emitted: list):
    """An incremental document source: a run emits its rows once, then only its cursor."""

    @dlt.resource(name="pages", primary_key="id", write_disposition="merge")
    def pages():
        state = dlt.current.resource_state()
        if not state.get("synced"):
            state["synced"] = True
            emitted.append("full")
            yield {"id": "1", "title": "Plan", "content": "Body"}

    resource = pages()
    setattr(resource, DOCUMENT_SOURCE_ATTR, "notion")
    setattr(resource, PIPELINE_SCOPE_ATTR, "pages")
    return resource


@pytest.mark.asyncio
@pytest.mark.parametrize("write_disposition", ["append", "merge"])
async def test_a_same_named_dataset_never_reads_another_owners_rows(
    staging, tmp_path, write_disposition
):
    """Two owners' same-named CSVs in same-named datasets each read back only their own rows."""
    await ingest.ingest_dlt_source(
        _csv(tmp_path, "alice", ["1,Alice secret"]), "main_dataset", ALICE, primary_key="id"
    )

    rows = await ingest.ingest_dlt_source(
        _csv(tmp_path, "mallory", ["2,Mallory"]),
        "main_dataset",
        MALLORY,
        primary_key="id",
        write_disposition=write_disposition,
    )

    assert [row.row_data["name"] for row in rows] == ["Mallory"]
    assert {row.dlt_db_name for row in rows} == {f"dlt_database_{MALLORY.hex}"}


@pytest.mark.asyncio
async def test_dropping_a_dataset_keeps_a_same_named_datasets_staging_and_cursor(
    staging, tmp_path, monkeypatch
):
    """The other owner's next unchanged sync reads its staged rows back, with no resync."""
    dlt = pytest.importorskip("dlt")
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path))
    emitted: list = []

    async def sync(dataset_id):
        rows = await ingest.ingest_dlt_source(
            _cursor_source(dlt, emitted),
            "main_dataset",
            dataset_id,
            primary_key="id",
            write_disposition="merge",
            max_rows_per_table=0,
        )
        return [row.row_data["id"] for row in rows]

    assert await sync(ALICE) == ["1"]
    assert await sync(MALLORY) == ["1"]
    assert emitted == ["full", "full"]  # each dataset has its own cursor

    await ingest.drop_dlt_dataset(ALICE)

    pipelines = tmp_path / "pipelines"
    assert not (pipelines / pipeline_name_for_scope("pages", ALICE)).exists()
    assert (pipelines / pipeline_name_for_scope("pages", MALLORY)).exists()
    assert not list(tmp_path.glob(f"dlt_database_{ALICE.hex}*"))
    assert await sync(MALLORY) == ["1"]
    assert emitted == ["full", "full"]


@pytest.mark.asyncio
async def test_staging_written_under_the_dataset_name_is_never_read(staging, tmp_path):
    """After the upgrade the name-keyed staging stays on disk, untouched and unread: a sync
    stages under the id and reads back only what it staged there."""
    import sqlite3

    legacy = tmp_path / "dlt_database_main_dataset__main_dataset"
    (tmp_path / "dlt_database_main_dataset").write_bytes(b"")
    with sqlite3.connect(legacy) as connection:
        connection.execute("CREATE TABLE customers (id INTEGER, name TEXT)")
        connection.execute("INSERT INTO customers VALUES (1, 'Another owner')")
    before = legacy.read_bytes()

    rows = await ingest.ingest_dlt_source(
        _csv(tmp_path, "mallory", ["2,Mallory"]),
        "main_dataset",
        MALLORY,
        primary_key="id",
        write_disposition="append",
    )

    assert [row.row_data["name"] for row in rows] == ["Mallory"]
    assert legacy.read_bytes() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("dataset_id", [None, "main_dataset", str(ALICE)])
async def test_staging_without_a_dataset_id_is_refused(staging, tmp_path, dataset_id):
    """No name-keyed path is left: a caller without the dataset's id stages nothing."""
    with pytest.raises(InvalidDLTArgumentError):
        await ingest.ingest_dlt_source(
            _csv(tmp_path, "alice", ["1,Alice"]), "main_dataset", dataset_id
        )
    assert not list(tmp_path.glob("dlt_database_*"))


@pytest.mark.asyncio
async def test_the_upgrade_deletes_name_keyed_staging_and_keeps_id_keyed(
    staging, tmp_path, monkeypatch
):
    """Staging keyed by dataset name mixed owners, so the upgrade deletes all of it, with
    the pipelines that loaded into it. Staging keyed by id keeps its rows and its cursor."""
    dlt = pytest.importorskip("dlt")
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path))
    emitted: list = []

    async def sync():
        rows = await ingest.ingest_dlt_source(
            _cursor_source(dlt, emitted),
            "main_dataset",
            ALICE,
            primary_key="id",
            write_disposition="merge",
            max_rows_per_table=0,
        )
        return [row.row_data["id"] for row in rows]

    assert await sync() == ["1"]
    kept_files = {path.name for path in tmp_path.glob("dlt_database_*")}
    assert kept_files, "the id-keyed staging files"
    name_keyed = [
        "dlt_database_main_dataset",
        "dlt_database_main_dataset__main_dataset",
        "dlt_database_main_dataset__main_dataset_staging",
        "dlt_database_team_a__b__team_a_b",
        f"dlt_database_{ALICE.hex}_more",  # a dataset name that starts like an id
    ]
    for name in name_keyed + ["cognee_db", "notes_dlt_database_x"]:
        (tmp_path / name).write_bytes(b"")
    pipelines = tmp_path / "pipelines"
    states = {
        "ingest_dlt_source": b'{"pipeline_name": "ingest_dlt_source", "destination_name": null}',
        "ingest_dlt_0123": b'{"pipeline_name": "ingest_dlt_0123", "dataset_name": "main_dataset"}',
        "ingest_dlt_not_a_state": b"[]",
        "host_pipeline": b'{"pipeline_name": "host_pipeline", "destination_name": null}',
    }
    for name, state in states.items():
        (pipelines / name).mkdir(parents=True)
        (pipelines / name / "state.json").write_bytes(state)

    deleted = await ingest.drop_name_keyed_dlt_staging()

    assert sorted(deleted) == sorted(name_keyed + ["ingest_dlt_source", "ingest_dlt_0123"])
    assert {path.name for path in tmp_path.glob("dlt_database_*")} == kept_files
    assert (tmp_path / "cognee_db").exists() and (tmp_path / "notes_dlt_database_x").exists()
    assert sorted(path.name for path in pipelines.iterdir()) == sorted(
        ["host_pipeline", "ingest_dlt_not_a_state", pipeline_name_for_scope("pages", ALICE)]
    )
    # The id-keyed dataset still has its rows and its cursor, and a second run finds nothing.
    assert await sync() == ["1"]
    assert emitted == ["full"]
    assert await ingest.drop_name_keyed_dlt_staging() == []
