"""pgvector HNSW indexes against a live Postgres: created, used, complete, migrated.

The unit tests pin the generated SQL; these run it. They check that ``create_collection``
builds the 1-bit index, that the planner uses it for the adapter's own search query, that
a search returns ``limit`` rows sorted by their exact distance (also when its candidates
are more than one pass over the index returns, and while deleted rows are still in it)
and a ``limit=None`` search every row, and that a collection of an earlier release (a ``vector`` column, its
full-precision index or none) gets the 1-bit index from the adapter's index sync, in
both the dedicated-database and the shared-database (per-dataset schema) layout.

No LLM or embedding calls: the embedding engine is a deterministic stub. Skipped unless
``TEST_PGVECTOR_URL`` is set, e.g.:

    TEST_PGVECTOR_URL="postgresql+asyncpg://cognee:cognee@127.0.0.1:5432/cognee_db"
"""

from __future__ import annotations

import os
import random
import re
from types import SimpleNamespace
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import event, text

from cognee.infrastructure.engine import DataPoint

PG_URL = os.getenv("TEST_PGVECTOR_URL")

pytestmark = [
    pytest.mark.skipif(not PG_URL, reason="TEST_PGVECTOR_URL not set"),
    pytest.mark.asyncio,
]

try:
    from cognee.infrastructure.databases.vector.pgvector import one_bit_index
    from cognee.infrastructure.databases.vector.pgvector.one_bit_index import (
        index_candidates,
        scan_settings,
    )
    from cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter import (
        PGVectorAdapter,
        hnsw_index_name,
        hnsw_index_statement,
    )
    from cognee.modules.migrations.versions import pgvector_hnsw_indexes
except ModuleNotFoundError:  # postgres extra not installed
    pytestmark.append(pytest.mark.skip(reason="pgvector extra not installed"))


class _Embeddings:
    """Deterministic embeddings: the same text always maps to the same vector."""

    def __init__(self, dimensions: int):
        self.dimensions = dimensions

    def get_vector_size(self) -> int:
        return self.dimensions

    def get_batch_size(self) -> int:
        return 100

    def vector(self, value: str) -> list[float]:
        rng = random.Random(value)
        return [rng.uniform(-1, 1) for _ in range(self.dimensions)]

    async def embed_text(self, texts: list[str]) -> list[list[float]]:
        return [self.vector(value) for value in texts]


class _Point(DataPoint):
    text: str
    metadata: dict = {"index_fields": ["text"]}


def _adapter(dimensions: int, schema: str = "") -> PGVectorAdapter:
    return PGVectorAdapter(
        connection_string=PG_URL,
        api_key=None,
        embedding_engine=_Embeddings(dimensions),
        schema=schema,
    )


async def _index_names(adapter: PGVectorAdapter, table: str) -> list[str]:
    async with adapter.engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT indexname FROM pg_indexes "
                "WHERE schemaname = current_schema() AND tablename = :t AND indexdef ILIKE '% USING hnsw %'"
            ),
            {"t": table},
        )
        return [row[0] for row in rows]


async def _hnsw_indexes(adapter: PGVectorAdapter, collection: str) -> list[str]:
    """The HNSW indexes a search of the collection scans: the table's own, or, for a
    partitioned collection, the one on each of its partitions."""
    async with adapter.engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT child.relname FROM pg_inherits i "
                "JOIN pg_class child ON child.oid = i.inhrelid "
                "JOIN pg_class parent ON parent.oid = i.inhparent "
                "JOIN pg_namespace n ON n.oid = parent.relnamespace "
                "WHERE n.nspname = current_schema() AND parent.relname = :index"
            ),
            {"index": hnsw_index_name(collection)},
        )
        on_partitions = [row[0] for row in rows]
    return on_partitions or [hnsw_index_name(collection)]


async def _fill(adapter: PGVectorAdapter, collection: str, count: int) -> list[_Point]:
    points = [_Point(text=f"point {i}") for i in range(count)]
    await adapter.create_data_points(collection, points)
    return points


async def _column_type(adapter: PGVectorAdapter, table: str) -> str:
    """The declared type of the collection's vector column, as the catalog prints it."""
    async with adapter.engine.connect() as conn:
        return (
            await conn.execute(
                text(
                    "SELECT format_type(a.atttypid, a.atttypmod) FROM pg_attribute a "
                    "JOIN pg_class c ON c.oid = a.attrelid "
                    "JOIN pg_namespace n ON n.oid = c.relnamespace "
                    "WHERE n.nspname = current_schema() AND c.relname = :t "
                    "AND a.attname = 'vector'"
                ),
                {"t": table},
            )
        ).scalar_one()


async def _index_definition(adapter: PGVectorAdapter, table: str) -> str:
    async with adapter.engine.connect() as conn:
        return (
            await conn.execute(
                text(
                    "SELECT indexdef FROM pg_indexes "
                    "WHERE schemaname = current_schema() AND tablename = :t "
                    "AND indexdef ILIKE '% USING hnsw %'"
                ),
                {"t": table},
            )
        ).scalar_one()


async def _create_vector_collection(
    adapter: PGVectorAdapter, collection: str, dimensions: int, *, indexed: bool
) -> None:
    """A collection as created before columns were stored as ``halfvec``: a ``vector``
    column, with (when ``indexed``) the full-precision index created for it then."""
    async with adapter.engine.begin() as conn:
        await conn.execute(
            text(
                f'CREATE TABLE "{collection}" '
                f"(id uuid PRIMARY KEY, payload json, vector vector({dimensions}))"
            )
        )
        if indexed:
            statement = pgvector_hnsw_indexes._frozen_index_statement(
                collection, dimensions, (0, 8, 0)
            )
            await conn.execute(text(statement))


async def _assert_search_uses_index(
    adapter: PGVectorAdapter, collection: str, query_vector, limit: int = 100
):
    """Run the adapter's own search, EXPLAIN its statement with its settings, and return
    the results."""
    captured = []

    def _capture(_conn, _cursor, statement, parameters, _context, _many):
        if "ORDER BY" in statement and collection in statement:
            captured.append((statement, parameters))

    event.listen(adapter.engine.sync_engine, "before_cursor_execute", _capture)
    try:
        results = await adapter.search(collection, query_vector=query_vector, limit=limit)
    finally:
        event.remove(adapter.engine.sync_engine, "before_cursor_execute", _capture)

    statement, parameters = captured[-1]
    async with adapter.engine.begin() as conn:
        for name, value in scan_settings(index_candidates(limit)).items():
            await conn.execute(
                text("SELECT set_config(:name, :value, true)"), {"name": name, "value": value}
            )
        plan = await conn.exec_driver_sql("EXPLAIN " + statement, parameters)
        plan_text = "\n".join(row[0] for row in plan)
    # The plan scans the collection's own HNSW indexes and nothing else: the table's,
    # or one per partition.
    scanned = re.findall(r'Index Scan using "?([^" ]+)"? on ', plan_text)
    assert sorted(scanned) == sorted(await _hnsw_indexes(adapter, collection)), plan_text
    assert "Seq Scan" not in plan_text, plan_text
    return results


@pytest_asyncio.fixture
async def cleanup():
    # The dataset database handlers create the extension before any collection.
    setup = _adapter(8)
    async with setup.engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    await setup.engine.dispose()
    created: list[tuple[PGVectorAdapter, str]] = []
    yield created
    for adapter, statement in created:
        async with adapter.engine.begin() as conn:
            await conn.execute(text(statement))
        await adapter.engine.dispose()


@pytest.mark.parametrize("dimensions", [8, 1536, 3072, 4097])
async def test_collections_get_an_index_the_search_uses(dimensions, cleanup):
    """A new collection stores ``halfvec`` and is indexed on the sign of each number, at
    any width."""
    adapter = _adapter(dimensions)
    collection = f"HnswLive_{uuid4().hex[:8]}_text"
    cleanup.append((adapter, f'DROP TABLE IF EXISTS "{collection}"'))

    points = await _fill(adapter, collection, 120)
    assert await _index_names(adapter, collection) == [hnsw_index_name(collection)]
    assert await _column_type(adapter, collection) == f"halfvec({dimensions})"
    assert (
        f"(binary_quantize(vector))::bit({dimensions})) bit_hamming_ops"
        in await _index_definition(adapter, collection)
    )

    query_vector = adapter.embedding_engine.vector("point 7")
    results = await _assert_search_uses_index(adapter, collection, query_vector)

    # More rows than pgvector's own hnsw.ef_search default of 40, sorted by their exact
    # distance, the stored copy of the query first.
    assert len(results) == 100
    scores = [result.score for result in results]
    assert scores == sorted(scores)
    assert results[0].id == points[7].id
    assert scores[0] == pytest.approx(0, abs=1e-3)


@pytest.mark.parametrize("dimensions", [8, 3072])
async def test_a_halfvec_collection_reads_scores_and_deletes(dimensions, cleanup):
    """Everything that reads or writes the column works on a halfvec collection: the
    stored width, vectors read back (half precision), scoring by id, an exact search with
    no limit, a node-set filtered search, raw vectors, deletes."""
    # Its own schema, so the stored width is read from this collection alone.
    schema = f"ds_half_{uuid4().hex[:8]}"
    adapter = _adapter(dimensions, schema=schema)
    async with adapter.engine.begin() as conn:
        await conn.execute(text(f'CREATE SCHEMA "{schema}"'))
    cleanup.append((adapter, f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
    collection = f"HnswHalf_{uuid4().hex[:8]}_text"
    points = [
        _Point(text=f"point {i}", belongs_to_set=["tagged"] if i % 50 == 0 else [])
        for i in range(600)
    ]
    await adapter.create_data_points(collection, points)
    assert await _column_type(adapter, collection) == f"halfvec({dimensions})"
    assert await adapter.get_stored_vector_size() == dimensions

    # Half precision: a value in [-1, 1] is off by < 4.9e-4.
    query_vector = adapter.embedding_engine.vector("point 3")
    (row,) = await adapter.retrieve(collection, [str(points[3].id)], include_vector=True)
    assert all(isinstance(value, float) for value in row.payload["vector"])
    assert row.payload["vector"] == pytest.approx(query_vector, abs=1e-3)

    (score,) = await adapter.score_by_ids(collection, [str(points[3].id)], query_vector)
    assert score.score == pytest.approx(0, abs=1e-3)
    (batch,) = await adapter.score_by_ids_batch(collection, [str(points[3].id)], [query_vector])
    assert batch[0].score == pytest.approx(0, abs=1e-3)

    # A search that must be exact turns index scans off: on a collection with the
    # full-precision index of an earlier release, the planner would otherwise answer the
    # exact ORDER BY from that index and return at most hnsw.ef_search rows.
    statements = []

    def _capture(_conn, _cursor, statement, _parameters, _context, _many):
        statements.append(statement)

    event.listen(adapter.engine.sync_engine, "before_cursor_execute", _capture)
    try:
        everything = await adapter.search(collection, query_vector=query_vector, limit=None)
        tagged = await adapter.search(
            collection, query_vector=query_vector, limit=20, node_name=["tagged"]
        )
    finally:
        event.remove(adapter.engine.sync_engine, "before_cursor_execute", _capture)
    assert len(everything) == 600
    assert everything[0].id == points[3].id
    assert len(tagged) == 12
    assert statements.count("SET LOCAL enable_indexscan = off") == 2

    raw_id = uuid4()
    await adapter.upsert_raw_vectors(
        collection, [{"id": str(raw_id), "vector": [0.5] * dimensions, "payload": {"text": "raw"}}]
    )
    (raw,) = await adapter.retrieve(collection, [str(raw_id)], include_vector=True)
    assert raw.payload["vector"] == [0.5] * dimensions

    await adapter.delete_data_points(collection, [points[3].id, raw_id])
    assert await adapter.retrieve(collection, [str(points[3].id), str(raw_id)]) == []


@pytest.mark.parametrize("dimensions", [8, 3072])
async def test_a_vector_collection_keeps_working(dimensions, cleanup):
    """A collection created with a ``vector`` column and its full-precision index keeps
    its column type. The index sync adds the 1-bit index and drops the full-precision
    one, which no search uses, and writes,
    upserts, the search through that index, scoring, reads and deletes all work."""
    adapter = _adapter(dimensions)
    collection = f"HnswVector_{uuid4().hex[:8]}_text"
    cleanup.append((adapter, f'DROP TABLE IF EXISTS "{collection}"'))
    await _create_vector_collection(adapter, collection, dimensions, indexed=True)
    assert collection in (await adapter.run_migrations())["hnsw_index_checked"]
    assert sorted(await _index_names(adapter, collection)) == sorted([hnsw_index_name(collection)])

    points = await _fill(adapter, collection, 120)
    # An upsert that changes a row's text re-embeds it; raw vectors are written as given.
    await adapter.create_data_points(collection, [_Point(id=points[5].id, text="changed")])
    raw_id = uuid4()
    await adapter.upsert_raw_vectors(
        collection, [{"id": str(raw_id), "vector": [0.1] * dimensions, "payload": {"text": "raw"}}]
    )
    assert await _column_type(adapter, collection) == f"vector({dimensions})"

    query_vector = adapter.embedding_engine.vector("point 7")
    results = await _assert_search_uses_index(adapter, collection, query_vector)
    assert results[0].id == points[7].id
    assert results[0].score == pytest.approx(0, abs=1e-6)

    changed, raw = await adapter.retrieve(
        collection, [str(points[5].id), str(raw_id)], include_vector=True
    )
    by_id = {str(row.id): row.payload["vector"] for row in (changed, raw)}
    assert by_id[str(points[5].id)] == pytest.approx(
        adapter.embedding_engine.vector("changed"), abs=1e-6
    )
    assert by_id[str(raw_id)] == pytest.approx([0.1] * dimensions, abs=1e-6)
    (score,) = await adapter.score_by_ids(collection, [str(points[7].id)], query_vector)
    assert score.score == pytest.approx(0, abs=1e-6)
    assert len(await adapter.search(collection, query_vector=query_vector, limit=None)) == 121

    assert await _column_type(adapter, collection) == f"vector({dimensions})"

    await adapter.delete_data_points(collection, [points[7].id])
    assert await adapter.retrieve(collection, [str(points[7].id)]) == []


async def test_a_search_without_limit_returns_every_row(cleanup):
    adapter = _adapter(8)
    collection = f"HnswLive_{uuid4().hex[:8]}_text"
    cleanup.append((adapter, f'DROP TABLE IF EXISTS "{collection}"'))
    await _fill(adapter, collection, 150)

    results = await adapter.search(
        collection, query_vector=adapter.embedding_engine.vector("x"), limit=None
    )
    assert len(results) == 150


async def test_a_node_set_filtered_search_finds_every_tagged_row(cleanup):
    # The filter runs after the scan, so a search through the index would see only the
    # candidates it took and miss tagged rows. A filtered search stays exact.
    adapter = _adapter(8)
    collection = f"HnswLive_{uuid4().hex[:8]}_text"
    cleanup.append((adapter, f'DROP TABLE IF EXISTS "{collection}"'))
    points = [
        _Point(text=f"point {i}", belongs_to_set=["tagged"] if i % 400 == 0 else [])
        for i in range(5000)
    ]
    await adapter.create_data_points(collection, points)

    results = await adapter.search(
        collection,
        query_vector=adapter.embedding_engine.vector("x"),
        limit=20,
        node_name=["tagged"],
    )
    assert len(results) == 13


@pytest.mark.parametrize("dimensions", [8, 2048])
@pytest.mark.parametrize("shared_schema", [False, True])
async def test_the_migration_indexes_collections_created_without_one(
    shared_schema, dimensions, cleanup
):
    schema = f"ds_hnsw_{uuid4().hex[:8]}" if shared_schema else ""
    adapter = _adapter(dimensions, schema=schema)
    collection = f"HnswLegacy_{uuid4().hex[:8]}_text"
    if schema:
        async with adapter.engine.begin() as conn:
            await conn.execute(text(f'CREATE SCHEMA "{schema}"'))
        cleanup.append((adapter, f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
    else:
        cleanup.append((adapter, f'DROP TABLE IF EXISTS "{collection}"'))

    # A collection as earlier releases created it: a ``vector`` column, primary key only.
    await _create_vector_collection(adapter, collection, dimensions, indexed=False)
    await _fill(adapter, collection, 30)
    assert await _index_names(adapter, collection) == []

    context = SimpleNamespace(vector_engine=adapter)
    # The frozen migration builds the full-precision index of its release, as it did.
    await pgvector_hnsw_indexes.migrate(context)
    frozen = pgvector_hnsw_indexes._frozen_index_name(collection)
    assert await _index_names(adapter, collection) == [frozen]
    # The adapter's index sync replaces it with the 1-bit index.
    assert collection in (await adapter.run_migrations())["hnsw_index_checked"]
    assert sorted(await _index_names(adapter, collection)) == sorted([hnsw_index_name(collection)])
    assert await _column_type(adapter, collection) == f"vector({dimensions})"
    if schema:
        async with adapter.engine.connect() as conn:
            located = await conn.execute(
                text("SELECT schemaname FROM pg_indexes WHERE indexname = :n"),
                {"n": hnsw_index_name(collection)},
            )
            assert [row[0] for row in located] == [schema]

    await pgvector_hnsw_indexes.downgrade(context)
    assert await _index_names(adapter, collection) == [hnsw_index_name(collection)]


@pytest.mark.parametrize("shared_schema", [False, True])
async def test_a_version_change_rebuilds_a_missing_index(shared_schema, cleanup):
    # The migration logs and skips a table whose build fails; the adapter's storage
    # sync, which the runner calls on every cognee version change, retries it.
    from cognee.modules.migrations.versions import adapter_storage_migration

    schema = f"ds_hnsw_{uuid4().hex[:8]}" if shared_schema else ""
    adapter = _adapter(8, schema=schema)
    collection = f"HnswRetry_{uuid4().hex[:8]}_text"
    if schema:
        async with adapter.engine.begin() as conn:
            await conn.execute(text(f'CREATE SCHEMA "{schema}"'))
        cleanup.append((adapter, f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
    else:
        cleanup.append((adapter, f'DROP TABLE IF EXISTS "{collection}"'))

    await _fill(adapter, collection, 30)
    async with adapter.engine.begin() as conn:
        await conn.execute(text(f'DROP INDEX "{hnsw_index_name(collection)}"'))

    await adapter_storage_migration.migrate(SimpleNamespace(vector_engine=adapter))
    assert await _index_names(adapter, collection) == [hnsw_index_name(collection)]

    # Idempotent: an indexed store is left as it is.
    result = await adapter.run_migrations()
    assert result["hnsw_index_failed"] == []
    assert await _index_names(adapter, collection) == [hnsw_index_name(collection)]


async def test_a_failed_build_is_logged_and_the_rest_are_indexed(monkeypatch, cleanup):
    # The runner blocks writes to a dataset when run_migrations raises, so one table
    # that cannot be indexed must not stop the others or fail the sync.
    import cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter as adapter_module

    adapter = _adapter(8)
    broken, healthy = (f"HnswFail_{uuid4().hex[:8]}_{name}" for name in ("a", "b"))
    for collection in (broken, healthy):
        cleanup.append((adapter, f'DROP TABLE IF EXISTS "{collection}"'))
        await _fill(adapter, collection, 10)
        async with adapter.engine.begin() as conn:
            await conn.execute(text(f'DROP INDEX "{hnsw_index_name(collection)}"'))

    real_statement = adapter_module.hnsw_index_statement

    def statement(table_name, dimensions, *, schema=None):
        if table_name == broken:
            return f'CREATE INDEX "{hnsw_index_name(table_name)}" ON "{table_name}" USING nope (vector)'
        return real_statement(table_name, dimensions, schema=schema)

    monkeypatch.setattr(adapter_module, "hnsw_index_statement", statement)
    result = await adapter.run_migrations()

    assert broken in result["hnsw_index_failed"]
    assert healthy in result["hnsw_index_checked"]
    assert await _index_names(adapter, broken) == []
    assert await _index_names(adapter, healthy) == [hnsw_index_name(healthy)]


@pytest.mark.parametrize("dimensions", [8, 3072])
async def test_a_halfvec_collection_is_left_to_the_adapter_by_the_frozen_migration(
    dimensions, cleanup
):
    """The frozen migration reads ``vector`` columns only, so it passes a halfvec
    collection by, building nothing and dropping nothing; the adapter's index sync builds
    its 1-bit index."""
    adapter = _adapter(dimensions)
    collection = f"HnswHalfSync_{uuid4().hex[:8]}_text"
    cleanup.append((adapter, f'DROP TABLE IF EXISTS "{collection}"'))
    await _fill(adapter, collection, 30)
    async with adapter.engine.begin() as conn:
        await conn.execute(text(f'DROP INDEX "{hnsw_index_name(collection)}"'))

    context = SimpleNamespace(vector_engine=adapter)
    await pgvector_hnsw_indexes.migrate(context)
    assert await _index_names(adapter, collection) == []

    result = await adapter.run_migrations()
    assert collection in result["hnsw_index_checked"]
    assert "binary_quantize(vector)" in await _index_definition(adapter, collection)

    await pgvector_hnsw_indexes.downgrade(context)
    assert await _index_names(adapter, collection) == [hnsw_index_name(collection)]


async def test_new_indexes_are_built_with_eight_links_per_node(cleanup):
    adapter = _adapter(8)
    collection = f"HnswLive_{uuid4().hex[:8]}_text"
    cleanup.append((adapter, f'DROP TABLE IF EXISTS "{collection}"'))
    await _fill(adapter, collection, 10)

    async with adapter.engine.connect() as conn:
        options = (
            await conn.execute(
                text("SELECT reloptions FROM pg_class WHERE relname = :index"),
                {"index": hnsw_index_name(collection)},
            )
        ).scalar_one()
    assert sorted(options) == ["ef_construction=64", "m=8"]


@pytest.mark.parametrize(
    ("limit", "ef_search"),
    [(5, 200), (30, 1000), (100, 1000), (101, 1000), (1000, 1000), (1001, None)],
)
async def test_an_indexed_search_is_an_iterative_scan_of_ten_times_its_limit(
    limit, ef_search, cleanup
):
    """A search takes ten times its limit from the index, through an iterative scan whose
    first pass examines four times that, at least 100 and at most pgvector's cap of 1,000,
    and it runs with the settings of ``scan_settings``. A limit above the row count returns
    every row. Above 10,000 candidates (1,000 hits) the search keeps the exact scan and
    sets none."""
    adapter = _adapter(8)
    collection = f"HnswLive_{uuid4().hex[:8]}_text"
    cleanup.append((adapter, f'DROP TABLE IF EXISTS "{collection}"'))
    await _fill(adapter, collection, 30)

    settings = []
    statements = []

    def _capture(_conn, _cursor, statement, parameters, _context, _many):
        statements.append(statement)
        if "set_config" in statement:
            values = [value for value in parameters if isinstance(value, str)]
            settings.append(dict(zip(values[0::2], values[1::2])))

    event.listen(adapter.engine.sync_engine, "before_cursor_execute", _capture)
    try:
        results = await adapter.search(
            collection, query_vector=adapter.embedding_engine.vector("x"), limit=limit
        )
    finally:
        event.remove(adapter.engine.sync_engine, "before_cursor_execute", _capture)

    assert len(results) == min(limit, 30)
    if ef_search is None:
        assert settings == []
        assert "SET LOCAL enable_indexscan = off" in statements
    else:
        assert settings == [scan_settings(index_candidates(limit))]
        assert settings[0]["hnsw.ef_search"] == str(ef_search)


async def test_more_candidates_than_one_pass_returns_come_from_the_index(cleanup, monkeypatch):
    """One pass over the index returns at most ``hnsw.ef_search`` rows, 1,000 at most. A
    search for 300 hits takes 3,000 candidates: the iterative scan continues past the
    first pass until they are all there. Without it the search ranks one pass only."""
    # 64 numbers: rows with the same code share one index entry, and with 8 numbers
    # there are 256 codes, so one pass would return every row.
    adapter = _adapter(64)
    # One index: with partitions every partition's pass brings its own candidates, and
    # together they are more than a search takes.
    adapter.collection_partitions = 1
    collection = f"HnswLive_{uuid4().hex[:8]}_text"
    cleanup.append((adapter, f'DROP TABLE IF EXISTS "{collection}"'))
    points = await _fill(adapter, collection, 3000)

    query_vector = adapter.embedding_engine.vector("point 7")
    results = await _assert_search_uses_index(adapter, collection, query_vector, limit=300)
    everything = await adapter.search(collection, query_vector=query_vector, limit=None)

    assert len(results) == 300
    scores = [result.score for result in results]
    assert scores == sorted(scores)
    assert results[0].id == points[7].id
    # The 3,000 candidates are every row, so the hits are the true nearest.
    nearest = [result.id for result in everything[:300]]
    assert [result.id for result in results] == nearest

    # One pass has 1,000 of the 3,000 rows as candidates and misses some of the nearest.
    monkeypatch.setattr(one_bit_index, "ITERATIVE_SCAN", "off")
    one_pass = await adapter.search(collection, query_vector=query_vector, limit=300)
    assert [result.id for result in one_pass] != nearest


async def test_a_search_returns_limit_rows_while_deleted_rows_are_in_the_index(
    cleanup, monkeypatch
):
    """A deleted row stays in the index until the table is vacuumed, and one pass counts
    it among its candidates: with 2,700 of 3,000 rows deleted, a pass of 1,000 reaches
    about 100 live rows. The iterative scan continues until the candidates are all there."""
    # 64 numbers, so that every row has its own index entry (see the test above).
    adapter = _adapter(64)
    # One table, whatever the default layout is: autovacuum is switched off per table,
    # which the parent of a partitioned collection does not take, and with partitions
    # every partition's pass brings its own candidates.
    adapter.collection_partitions = 1
    collection = f"HnswLive_{uuid4().hex[:8]}_text"
    cleanup.append((adapter, f'DROP TABLE IF EXISTS "{collection}"'))
    points = await _fill(adapter, collection, 3000)
    async with adapter.engine.begin() as conn:
        await conn.execute(text(f'ALTER TABLE "{collection}" SET (autovacuum_enabled = off)'))
    kept = {point.id for index, point in enumerate(points) if index % 10 == 0}
    await adapter.delete_data_points(
        collection, [point.id for point in points if point.id not in kept]
    )
    query_vector = adapter.embedding_engine.vector("x")

    results = await adapter.search(collection, query_vector=query_vector, limit=200)

    assert len(results) == 200
    assert {result.id for result in results} <= kept

    # One pass returns 1,000 index entries, most of them deleted rows.
    monkeypatch.setattr(one_bit_index, "ITERATIVE_SCAN", "off")
    one_pass = await adapter.search(collection, query_vector=query_vector, limit=200)
    assert len(one_pass) < 200


async def test_a_search_that_meets_a_vacuum_is_run_again_as_an_exact_scan(cleanup):
    """pgvector 0.8 fails an iterative scan that continues while a vacuum removes index
    entries ("cannot load deleted element"). The search is then run again as an exact scan.
    The failure is raised here in place of the indexed query: the real one needs a vacuum at
    the right moment."""
    from sqlalchemy.exc import DBAPIError

    adapter = _adapter(8)
    collection = f"HnswLive_{uuid4().hex[:8]}_text"
    cleanup.append((adapter, f'DROP TABLE IF EXISTS "{collection}"'))
    await _fill(adapter, collection, 300)
    query_vector = adapter.embedding_engine.vector("point 7")
    statements = []

    def _fail_the_indexed_search(_conn, _cursor, statement, parameters, _context, _many):
        first_search = "ORDER BY" in statement and not any("ORDER BY" in s for s in statements)
        statements.append(statement)
        if first_search:
            raise DBAPIError(statement, parameters, Exception("cannot load deleted element"))

    event.listen(adapter.engine.sync_engine, "before_cursor_execute", _fail_the_indexed_search)
    try:
        results = await adapter.search(collection, query_vector=query_vector, limit=20)
    finally:
        event.remove(adapter.engine.sync_engine, "before_cursor_execute", _fail_the_indexed_search)
    everything = await adapter.search(collection, query_vector=query_vector, limit=None)

    assert [result.id for result in results] == [result.id for result in everything[:20]]
    assert len([statement for statement in statements if "ORDER BY" in statement]) == 2
    assert "SET LOCAL enable_indexscan = off" in statements
