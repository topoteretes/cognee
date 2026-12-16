"""SDK-1549: forgetting one dlt table must leave none of its text in the staging database.

``ingestion.empty_resource`` empties the table and clears its resource state, but the merge
staging copy (``<dataset>_staging.<table>``) and the older ``_dlt_pipeline_state`` rows stay.
Every test runs on SQLite (one staging file per dataset) and on a real Postgres (schemas
``<dataset>`` and ``<dataset>_staging``; skipped when none answers on localhost:5432 with
cognee/cognee). ``_holders`` reads every table of the staging database, decoding the
base64+zlib state, and reports where a token still lives.
"""

import base64
import os
import sqlite3
import uuid
import zlib
from pathlib import Path

import pytest
import pytest_asyncio

import cognee
from cognee.infrastructure.databases.relational import get_relational_config
from cognee.tasks.ingestion.connectors import onenote_source
from cognee.tests.unit.tasks.connectors.fake_onenote import Graph

DATASET = f"forget_residue_{uuid.uuid4().hex[:8]}"
SECRET = "Zebracorpsecret"
PG = {
    "host": os.environ.get("TEST_POSTGRES_HOST", "localhost"),
    "port": 5432,
    "user": "cognee",
    "password": "cognee",
}


async def _dataset_id() -> uuid.UUID | None:
    """The id of the test dataset, which keys its staging database and pipelines."""
    from cognee.modules.data.methods import get_datasets_by_name
    from cognee.modules.users.methods import get_default_user

    datasets = await get_datasets_by_name(DATASET, (await get_default_user()).id)
    return datasets[0].id if datasets else None


async def _staging_db() -> str:
    from cognee.tasks.ingestion.ingest_dlt_source import dlt_staging_db_name

    return dlt_staging_db_name(await _dataset_id())


async def _pg_admin(sql: str) -> None:
    import asyncpg

    conn = await asyncpg.connect(database="postgres", **PG)
    try:
        await conn.execute(sql)
    finally:
        await conn.close()


async def _pg_staging_databases() -> set[str]:
    import asyncpg

    conn = await asyncpg.connect(database="postgres", **PG)
    try:
        rows = await conn.fetch(
            r"select datname from pg_database where datname like 'dlt\_database\_%'"
        )
    finally:
        await conn.close()
    return {row["datname"] for row in rows}


@pytest_asyncio.fixture(params=["sqlite", "postgres"])
async def backend(request, tmp_path, monkeypatch):
    """``(kind, system_root, postgres database name)``, with the relational DB configured."""
    pytest.importorskip("dlt")
    monkeypatch.setenv("COGNEE_SKIP_CONNECTION_TEST", "true")
    cognee.config.data_root_directory(str(tmp_path / "data"))
    cognee.config.system_root_directory(str(tmp_path / "system"))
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
        database = f"sdk1549_{uuid.uuid4().hex[:8]}"
        try:
            await _pg_admin(f'create database "{database}"')
        except (OSError, asyncpg.PostgresError) as error:
            if os.environ.get("TEST_POSTGRES_HOST"):
                raise  # CI provides Postgres: a skip there would hide the half it exists for.
            pytest.skip(f"no Postgres on localhost:5432 ({type(error).__name__})")
        staging_before = await _pg_staging_databases()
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
    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)
    yield request.param, tmp_path / "system", database
    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)
    if database:
        await _pg_admin(f'drop database if exists "{database}" with (force)')
        # Staging databases are named after dataset ids, which the prune just deleted.
        for staging_db in await _pg_staging_databases() - staging_before:
            await _pg_admin(f'drop database if exists "{staging_db}" with (force)')
    cognee.config.set_relational_db_config(configured)


def _is_sqlite(path: Path) -> bool:
    with path.open("rb") as file:
        return file.read(15) == b"SQLite format 3"


def _sqlite_files(system_root: Path) -> list[Path]:
    """The staging database files; dlt's -shm and -wal side files are not databases."""
    return [
        path for path in system_root.rglob("*dlt_database*") if path.is_file() and _is_sqlite(path)
    ]


def _text(cell) -> str:
    """A cell as text, with dlt's base64+zlib pipeline state decoded next to the raw value."""
    text = str(cell)
    try:
        return zlib.decompress(base64.b64decode(text, validate=True)).decode() + text
    except (ValueError, zlib.error):
        return text


async def _holders(backend, token: str, only: str = "") -> list[str]:
    """``<where> <table> (<rows holding token>)`` for every staging-database table."""
    kind, system_root, _ = backend
    found = []
    if kind == "sqlite":
        for path in _sqlite_files(system_root):
            with sqlite3.connect(path) as db:
                for (table,) in db.execute("select name from sqlite_master where type='table'"):
                    rows = db.execute(f'select * from "{table}"').fetchall()
                    hits = sum(any(token in _text(cell) for cell in row) for row in rows)
                    if hits:
                        found.append(f"{path.name} {table} ({hits})")
    else:
        import asyncpg

        conn = await asyncpg.connect(database=await _staging_db(), **PG)
        try:
            tables = await conn.fetch(
                "select table_schema, table_name from information_schema.tables "
                "where table_schema like $1 and table_type = 'BASE TABLE'",
                f"{DATASET}%",
            )
            for schema, table in tables:
                rows = await conn.fetch(f'select * from "{schema}"."{table}"')
                hits = sum(any(token in _text(cell) for cell in row.values()) for row in rows)
                if hits:
                    found.append(f"{schema} {table} ({hits})")
        finally:
            await conn.close()
    return [h for h in found if only in h]


async def _state_rows(backend, table: str) -> int:
    """``_dlt_pipeline_state`` rows of the pipeline a table's sync runs under."""
    from cognee.tasks.ingestion.dlt_utils import pipeline_name_for_scope

    pipeline = pipeline_name_for_scope(table, await _dataset_id())
    kind, system_root, _ = backend
    if kind == "sqlite":
        total = 0
        for path in _sqlite_files(system_root):
            with sqlite3.connect(path) as db:
                if db.execute(
                    "select 1 from sqlite_master where name = '_dlt_pipeline_state'"
                ).fetchone():
                    total += db.execute(
                        "select count(*) from _dlt_pipeline_state where pipeline_name = ?",
                        (pipeline,),
                    ).fetchone()[0]
        return total
    import asyncpg

    conn = await asyncpg.connect(database=await _staging_db(), **PG)
    try:
        return await conn.fetchval(
            f'select count(*) from "{DATASET}"._dlt_pipeline_state where pipeline_name = $1',
            pipeline,
        )
    finally:
        await conn.close()


async def _merge_load(table: str, text: str, state_text: str = "", **extra):
    import dlt

    from cognee.tasks.ingestion.dlt_utils import DOCUMENT_SOURCE_ATTR, PIPELINE_SCOPE_ATTR

    @dlt.resource(name=table, primary_key="id", write_disposition="merge")
    def documents():
        if state_text:
            dlt.current.resource_state()["note"] = state_text
        yield {"id": "1", "title": "t", "content": text, "url": "https://example.com/1", **extra}

    resource = documents()
    setattr(resource, DOCUMENT_SOURCE_ATTR, "onenote")
    setattr(resource, PIPELINE_SCOPE_ATTR, table)
    await cognee.add(
        resource,
        dataset_name=DATASET,
        primary_key="id",
        write_disposition="merge",
        max_rows_per_table=0,
    )


async def _forget(name: str):
    from cognee.modules.integrations.ingestion import empty_resource

    await cognee.add(
        empty_resource("onenote", name),
        dataset_name=DATASET,
        write_disposition="replace",
        primary_key="id",
        max_rows_per_table=0,
    )


def _notebook(pages: int = 6) -> Graph:
    graph = Graph()
    graph.pages["a"] = [Graph.page(f"p{i}") for i in range(pages)]
    graph.html.update({f"p{i}": f"<p>{SECRET} page {i}</p>" for i in range(pages)})
    return graph


async def _onenote_sync(graph: Graph, resource_name: str, **limits):
    with graph.client() as client:
        source = onenote_source(
            "offline-token",
            notebook_id="a",
            account_id="tenant:user",
            resource_name=resource_name,
            http_client=client,
            **limits,
        )
        await cognee.add(
            source,
            dataset_name=DATASET,
            primary_key="id",
            write_disposition="merge",
            max_rows_per_table=0,
        )
    return source


def _bodies_fetched(graph: Graph) -> int:
    return sum(graph.content_requests().values())


@pytest.mark.asyncio
async def test_empty_resource_leaves_no_text_in_the_merge_staging_copy(backend):
    await _merge_load("onenote_x", f"page about {SECRET}")
    assert await _holders(backend, SECRET, "onenote_x"), "the load must stage the text"
    assert await _state_rows(backend, "onenote_x"), "the load must write a state row"

    await _forget("onenote_x")

    assert await _holders(backend, SECRET) == []
    assert await _state_rows(backend, "onenote_x") == 1  # the cleared one, which holds no text


@pytest.mark.asyncio
async def test_empty_under_another_spelling_of_the_name_leaves_no_text(backend):
    """Cloud's scoped delete empties under ``<dataset>.<resource>``, a pipeline of its own."""
    await _merge_load("onenote_x", f"page about {SECRET}", state_text=f"state {SECRET}")
    assert await _state_rows(backend, "onenote_x")
    assert await _holders(backend, SECRET, "_dlt_pipeline_state"), "the state must hold text"

    await _forget(f"{DATASET}.onenote_x")

    assert await _holders(backend, SECRET) == []
    assert await _state_rows(backend, "onenote_x") == 1  # the cleared one


@pytest.mark.asyncio
@pytest.mark.parametrize("spelling", ["onenote_x", f"{DATASET}.onenote_x"])
async def test_nested_tables_of_the_forgotten_table_are_emptied_too(backend, spelling):
    await _merge_load("onenote_x", "page", tags=[{"name": f"tag {SECRET}"}])
    assert any("__" in holder for holder in await _holders(backend, SECRET, "onenote_x"))

    await _forget(spelling)

    assert await _holders(backend, SECRET) == []


@pytest.mark.asyncio
async def test_a_name_dlt_normalizes_is_emptied_by_the_name_it_was_given(backend):
    await _merge_load("OneNote-X", f"page about {SECRET}")
    assert await _holders(backend, SECRET, "one_note_x")

    await _forget("OneNote-X")

    assert await _holders(backend, SECRET) == []


@pytest.mark.asyncio
async def test_forgetting_one_table_keeps_the_other_tables(backend):
    await _merge_load("onenote_x", f"page about {SECRET}")
    await _merge_load("onenote_other", "unrelated text Keepme")
    state_before = await _state_rows(backend, "onenote_other")
    assert state_before

    await _forget("onenote_x")

    assert await _holders(backend, SECRET) == []
    kept = await _holders(backend, "Keepme")
    assert any("onenote_other" in h and "staging" in h for h in kept), "its merge copy stays"
    assert any("onenote_other" in h and "staging" not in h for h in kept), "its rows stay"
    assert await _state_rows(backend, "onenote_other") == state_before


@pytest.mark.asyncio
@pytest.mark.parametrize("spelling", ["onenote_x", f"{DATASET}.onenote_x"])
async def test_a_reselected_table_fetches_every_record_again(backend, spelling):
    graph = _notebook()
    await _onenote_sync(graph, "onenote_x")
    assert _bodies_fetched(graph) == 6
    await _forget(spelling)

    before = _bodies_fetched(graph)
    await _onenote_sync(graph, "onenote_x")

    assert _bodies_fetched(graph) - before == 6


@pytest.mark.asyncio
@pytest.mark.parametrize("spelling", ["onenote_x", f"{DATASET}.onenote_x"])
async def test_a_worker_that_kept_its_own_pipeline_directory_fetches_every_record_again(
    backend, spelling, tmp_path
):
    """Cloud workers keep their own ``~/.dlt/pipelines``; dlt restores state from the destination
    only from a row at least as new as its local copy, so the forget must leave that row."""
    import shutil
    from pathlib import Path

    from dlt.common.pipeline import get_dlt_pipelines_dir

    from cognee.tasks.ingestion.dlt_utils import pipeline_name_for_scope

    graph = _notebook()
    await _onenote_sync(graph, "onenote_x")
    assert _bodies_fetched(graph) == 6
    pipeline_dir = Path(get_dlt_pipelines_dir()) / pipeline_name_for_scope(
        "onenote_x", await _dataset_id()
    )
    shutil.copytree(pipeline_dir, tmp_path / "worker_b")  # worker B synced it before the forget

    await _forget(spelling)  # served by worker A
    shutil.rmtree(pipeline_dir)
    shutil.copytree(tmp_path / "worker_b", pipeline_dir)  # the re-selection lands on worker B

    before = _bodies_fetched(graph)
    await _onenote_sync(graph, "onenote_x")

    assert _bodies_fetched(graph) - before == 6


@pytest.mark.asyncio
async def test_a_cut_onenote_run_keeps_no_page_text_in_state(backend):
    graph = _notebook()

    source = await _onenote_sync(graph, "onenote_cut", max_requests=6)

    assert source.cognee_sync_stats.get("complete") == 0, "the run must be cut"
    assert await _holders(backend, SECRET, "pipeline_state") == []


@pytest.mark.asyncio
async def test_a_cut_onenote_run_leaves_no_page_text_after_forget(backend):
    graph = _notebook()
    await _onenote_sync(graph, "onenote_cut", max_requests=6)

    await _forget("onenote_cut")

    assert await _holders(backend, SECRET) == []


@pytest.mark.asyncio
async def test_a_cut_run_then_a_complete_run_publishes_every_page_and_the_next_fetches_none(
    backend,
):
    graph = _notebook()
    cut = await _onenote_sync(graph, "onenote_cut", max_requests=6)
    assert cut.cognee_sync_stats.get("complete") == 0

    complete = await _onenote_sync(graph, "onenote_cut")
    assert complete.cognee_sync_stats.get("complete") == 1
    published = await _holders(backend, SECRET, "onenote_cut")
    assert sum(int(h.rsplit("(", 1)[1].rstrip(")")) for h in published if "staging" not in h) == 6

    before = _bodies_fetched(graph)
    await _onenote_sync(graph, "onenote_cut")

    assert _bodies_fetched(graph) == before


@pytest.mark.asyncio
async def test_runs_cut_by_the_same_budget_get_further_and_every_body_is_fetched_once(backend):
    """No page text in state must not cost progress: a notebook bigger than the budget ends."""
    graph = _notebook()

    completes = [
        (await _onenote_sync(graph, "onenote_cut", max_requests=6)).cognee_sync_stats["complete"]
        for _ in range(4)
    ]

    assert completes[-1] == 1, f"never completed: {completes}"
    assert _bodies_fetched(graph) == 6


@pytest.mark.asyncio
async def test_a_dotted_forget_works_on_a_pod_without_the_local_pipeline_directory(backend):
    """A fresh Cloud pod has the staging database but no ``~/.dlt/pipelines`` of its own."""
    import shutil
    from pathlib import Path

    from dlt.common.pipeline import get_dlt_pipelines_dir

    from cognee.tasks.ingestion.dlt_utils import pipeline_name_for_scope

    await _merge_load("onenote_x", "page", tags=[{"name": f"tag {SECRET}"}])
    assert await _holders(backend, SECRET, "onenote_x")
    shutil.rmtree(
        Path(get_dlt_pipelines_dir()) / pipeline_name_for_scope("onenote_x", await _dataset_id())
    )

    await _forget(f"{DATASET}.onenote_x")

    assert await _holders(backend, SECRET) == []


@pytest.mark.asyncio
async def test_a_dotted_forget_of_a_name_dlt_normalizes_keeps_only_the_cleared_state(
    backend,
):
    from cognee.tasks.ingestion.dlt_utils import pipeline_name_for_scope

    await _merge_load("OneNote-X", f"page about {SECRET}")
    assert await _state_rows(backend, "OneNote-X")

    await _forget(f"{DATASET}.OneNote-X")

    assert await _state_rows(backend, "OneNote-X") == 1, pipeline_name_for_scope(
        "OneNote-X", await _dataset_id()
    )
    assert await _holders(backend, SECRET) == []


@pytest.mark.asyncio
async def test_a_throttled_run_keeps_the_bodies_it_fetched_and_the_next_run_fetches_each_once(
    backend,
):
    """A 503 after three pages must not cost those pages: a throttled notebook still ends."""
    graph = _notebook()
    graph.script("pages/p3/content", *[(503, {"Retry-After": "0"})] * 20)

    failed = await _onenote_sync(graph, "onenote_cut")
    assert failed.cognee_sync_stats.get("complete") == 0, "the run must fail"
    first = {path: n for path, n in graph.content_requests().items() if "p3" not in path}
    assert first, "the pages before p3 must have been fetched"
    graph.scripted.clear()  # Graph recovers

    done = await _onenote_sync(graph, "onenote_cut")

    assert done.cognee_sync_stats.get("complete") == 1
    for path in first:
        assert graph.content_requests()[path] == 1, f"{path} was fetched again"
