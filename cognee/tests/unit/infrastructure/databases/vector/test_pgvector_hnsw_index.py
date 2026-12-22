"""pgvector collections get a 1-bit HNSW index, and search re-ranks its candidates.

Without an index every search is a full scan of every stored vector. A collection is
indexed on ``binary_quantize(vector)``, one bit per number, so the index holds no second
copy of the vectors and any width can be indexed, whether the column is ``halfvec`` or a
``vector`` column of an earlier release. A search takes ten times the wanted hits from
the index, ordered by the indexed expression so the planner uses it, and orders them by
the exact distance of the stored vectors; the candidates come from an iterative index
scan. The adapter requires pgvector 0.8.0: halfvec arrived in 0.7.0, and iterative index
scans in 0.8.0. New indexes are built with 8 links per node (``m``) instead of pgvector's
16, see ``_HNSW_M``.
"""

import pytest

pytest.importorskip("pgvector")

from contextlib import asynccontextmanager
from types import SimpleNamespace

from pgvector.sqlalchemy import HALFVEC, Vector
from sqlalchemy import Column, MetaData, String, Table
from sqlalchemy.dialects import postgresql

from cognee.infrastructure.databases.vector.pgvector.one_bit_index import (
    CANDIDATE_FACTOR,
    MAX_INDEXED_CANDIDATES,
    ef_search,
    index_candidates,
    scan_settings,
)
from cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter import (
    _HNSW_EF_CONSTRUCTION,
    _HNSW_M,
    _binary_distance,
    _vector_values,
    hnsw_index_name,
    hnsw_index_statement,
    parse_pgvector_version,
)
from cognee.modules.migrations.versions import pgvector_hnsw_indexes

CURRENT = (0, 8, 0)
BUILD_PARAMETERS = f" WITH (m = {_HNSW_M}, ef_construction = {_HNSW_EF_CONSTRUCTION})"


@pytest.mark.parametrize("column_type", [Vector, HALFVEC])
def test_stored_embedding_decodes_to_python_floats(column_type):
    decode = column_type(3).result_processor(postgresql.dialect(), None)
    values = _vector_values(decode("[0.5,-1,2]"))

    assert values == [0.5, -1.0, 2.0]
    assert all(type(value) is float for value in values)


def test_new_indexes_get_eight_links_per_node():
    assert (_HNSW_M, _HNSW_EF_CONSTRUCTION) == (8, 64)


def test_a_search_takes_ten_times_the_wanted_hits_from_the_index():
    assert CANDIDATE_FACTOR == 10
    assert index_candidates(15) == 150


@pytest.mark.parametrize("limit", [1, 100, 101, 1000, MAX_INDEXED_CANDIDATES // CANDIDATE_FACTOR])
def test_every_search_takes_the_full_factor_from_the_index(limit):
    """The candidates come from an iterative scan, so more hits than one pass over the
    index returns still get ten times their number."""
    assert index_candidates(limit) == CANDIDATE_FACTOR * limit


@pytest.mark.parametrize("limit", [None, MAX_INDEXED_CANDIDATES // CANDIDATE_FACTOR + 1])
def test_a_search_is_exact_for_every_row_or_more_candidates_than_the_index_serves(limit):
    assert index_candidates(limit) is None


@pytest.mark.parametrize(
    ("candidates", "expected"),
    [(10, 100), (50, 200), (150, 600), (250, 1000), (1000, 1000), (20000, 1000)],
)
def test_the_first_pass_examines_four_times_the_candidates_up_to_pgvectors_cap(
    candidates, expected
):
    assert ef_search(candidates) == expected


@pytest.mark.parametrize(
    ("candidates", "ef_search_value", "memory"),
    [(10, "100", "1"), (1000, "1000", "1"), (1001, "1000", "2"), (10000, "1000", "10")],
)
def test_an_index_search_is_an_iterative_scan_sized_to_its_candidates(
    candidates, ef_search_value, memory
):
    """Past its first pass the scan continues until every candidate is returned, with no
    stop on tuples scanned and one ``work_mem`` per 1,000 candidates."""
    assert scan_settings(candidates) == {
        "enable_seqscan": "off",
        "hnsw.ef_search": ef_search_value,
        "hnsw.iterative_scan": "relaxed_order",
        "hnsw.max_scan_tuples": "2147483647",
        "hnsw.scan_mem_multiplier": memory,
    }


@pytest.mark.parametrize("dimensions", [8, 256, 384, 1024, 1536, 3072, 4097])
def test_every_width_is_indexed_on_the_sign_of_each_number(dimensions):
    assert hnsw_index_statement("Entity_name", dimensions) == (
        'CREATE INDEX IF NOT EXISTS "Entity_name_vector_bit_hnsw" '
        f'ON "Entity_name" USING hnsw ((binary_quantize(vector)::bit({dimensions})) '
        "bit_hamming_ops)" + BUILD_PARAMETERS
    )


def test_a_schema_pinned_collection_is_indexed_in_its_schema():
    assert hnsw_index_statement("Entity_name", 8, schema="ds_1").startswith(
        'CREATE INDEX IF NOT EXISTS "Entity_name_vector_bit_hnsw" ON "ds_1"."Entity_name" '
    )


def test_a_collection_of_undeclared_width_gets_no_index():
    assert hnsw_index_statement("Entity_name", 0) is None


def test_pgvector_version_parsing():
    assert parse_pgvector_version("0.8.0") == (0, 8, 0)
    assert parse_pgvector_version("0.7.4") == (0, 7, 4)
    assert parse_pgvector_version("0.5") == (0, 5)
    assert parse_pgvector_version(None) is None
    assert parse_pgvector_version("") is None


def test_long_collection_names_get_distinct_index_names():
    # Postgres truncates identifiers to 63 bytes; two long names sharing a prefix must
    # not collapse to one index name, or IF NOT EXISTS skips the second table.
    first = "A" * 60 + "_one"
    second = "A" * 60 + "_two"
    assert hnsw_index_name(first) != hnsw_index_name(second)
    for name in (first, second, "é" * 40):
        assert len(hnsw_index_name(name).encode()) <= 63
    assert hnsw_index_name("Entity_name") == "Entity_name_vector_bit_hnsw"


def _compiled(dimensions, column_type=Vector):
    table = Table(
        "Entity_name",
        MetaData(),
        Column("id", String, primary_key=True),
        Column("vector", column_type(dimensions)),
    )
    expression = _binary_distance(table.c.vector, [0.1] * dimensions, dimensions)
    return str(expression.compile(dialect=postgresql.dialect()))


@pytest.mark.parametrize("column_type", [Vector, HALFVEC])
@pytest.mark.parametrize("dimensions", [3, 3072])
def test_search_orders_the_candidates_by_the_indexed_expression(column_type, dimensions):
    # The ORDER BY must match the index expression or Postgres cannot use the index.
    assert _compiled(dimensions, column_type) == (
        f'CAST(binary_quantize("Entity_name".vector) AS BIT({dimensions})) <~> '
        f"binary_quantize(CAST(%(query_bits)s AS HALFVEC({dimensions})))"
    )


@pytest.mark.parametrize("dimensions", [1536, 3072])
@pytest.mark.parametrize("table_name", ["Entity_name", "B" * 70])
def test_the_migration_keeps_building_the_index_of_earlier_releases(dimensions, table_name):
    """The migration carries a frozen copy of the full-precision index earlier releases
    built. The adapter's 1-bit index has another name, so a collection that has the
    frozen one still gets the adapter's (``IF NOT EXISTS`` would skip it otherwise)."""
    assert "t.typname = 'vector'" in pgvector_hnsw_indexes._COLLECTIONS_SQL
    frozen = pgvector_hnsw_indexes._frozen_index_statement(table_name, dimensions, CURRENT)
    assert "_cosine_ops" in frozen and "binary_quantize" not in frozen
    assert pgvector_hnsw_indexes._frozen_index_name(table_name) != hnsw_index_name(table_name)


@pytest.mark.asyncio
async def test_migration_is_a_noop_for_other_vector_backends():
    # No engine attribute is touched for a non-pgvector store.
    await pgvector_hnsw_indexes.migrate(SimpleNamespace(vector_engine=object()))
    await pgvector_hnsw_indexes.downgrade(SimpleNamespace(vector_engine=object()))


class _Result:
    def __init__(self, rows=(), scalar=None):
        self._rows = list(rows)
        self._scalar = scalar

    def all(self):
        return self._rows

    def scalar_one_or_none(self):
        return self._scalar

    def scalar(self):
        return self._scalar


class _Connection:
    """Records every statement; answers the catalog queries with one 3072-dim ``vector``
    table: (name, dimensions) for the frozen migration's query, (name, type, dimensions)
    for the adapter's."""

    def __init__(self, log):
        self.log = log

    async def execute(self, statement, params=None):
        sql = " ".join(str(statement).split())
        self.log.append(sql)
        if "pg_attribute" in sql and "t.typname IN" in sql:
            return _Result(rows=[("Entity_name", "vector", 3072)])
        if "pg_attribute" in sql:
            return _Result(rows=[("Entity_name", 3072)])
        if "pg_extension" in sql:
            return _Result(scalar="0.8.0")
        return _Result()


class _Engine:
    def __init__(self):
        self.log = []

    @asynccontextmanager
    async def connect(self):
        yield _Connection(self.log)

    @asynccontextmanager
    async def begin(self):
        self.log.append("BEGIN")
        yield _Connection(self.log)
        self.log.append("COMMIT")


def _adapter_with(engine):
    from cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter import PGVectorAdapter

    adapter = PGVectorAdapter.__new__(PGVectorAdapter)
    adapter.engine = engine
    adapter._pgvector_version_cache = None
    return adapter


def _build_transaction(log):
    start = log.index("BEGIN")
    return log[start + 1 : log.index("COMMIT")]


def _assert_serial_build_in_raised_memory(statements, index_statement):
    # Docker caps /dev/shm at 64 MB; a parallel build at the raised maintenance_work_mem
    # needs a shared segment of that size and fails, so the build must be serial, and the
    # settings must come before the CREATE INDEX in its own transaction (SET LOCAL).
    assert statements == [
        (
            "SELECT set_config('maintenance_work_mem', :target, true) FROM pg_settings "
            "WHERE name = 'maintenance_work_mem' AND setting::bigint < :target_kb"
        ),
        "SET LOCAL max_parallel_maintenance_workers = 0",
        index_statement,
    ]


@pytest.mark.asyncio
async def test_adapter_rebuild_runs_a_serial_build_with_raised_memory():
    engine = _Engine()
    result = await _adapter_with(engine).run_migrations()
    assert result == {"hnsw_index_checked": ["Entity_name"], "hnsw_index_failed": []}
    statements = _build_transaction(engine.log)
    _assert_serial_build_in_raised_memory(statements[:3], hnsw_index_statement("Entity_name", 3072))
    # Then whether the new index is valid, which decides whether the old one is dropped.
    assert statements[3].startswith("SELECT i.indisvalid FROM pg_index i")


@pytest.mark.asyncio
async def test_migration_runs_a_serial_build_with_raised_memory():
    engine = _Engine()
    await pgvector_hnsw_indexes.migrate(SimpleNamespace(vector_engine=_adapter_with(engine)))
    _assert_serial_build_in_raised_memory(
        _build_transaction(engine.log),
        pgvector_hnsw_indexes._frozen_index_statement("Entity_name", 3072, CURRENT),
    )


class _VersionConnection:
    """Answers the pgvector version query with ``version``; anything else returns nothing."""

    def __init__(self, version):
        self.version = version
        self.log = []

    async def execute(self, statement, params=None):
        sql = " ".join(str(statement).split())
        self.log.append(sql)
        if "pg_extension" in sql:
            return _Result(scalar=self.version)
        return _Result()


@pytest.mark.parametrize("version", ["0.7.4", "0.6.2", "0.5.1", "0.4.4"])
@pytest.mark.asyncio
async def test_an_outdated_pgvector_raises_a_clear_error(version):
    from cognee.infrastructure.databases.vector.exceptions import PgvectorVersionError

    adapter = _adapter_with(_Engine())
    with pytest.raises(PgvectorVersionError) as raised:
        await adapter._pgvector_version(_VersionConnection(version))
    message = str(raised.value)
    assert f"version {version}" in message
    assert "0.8.0 or newer" in message
    assert "ALTER EXTENSION vector UPDATE" in message
    # Not cached: an upgraded extension is seen without a restart.
    assert adapter._pgvector_version_cache is None
    assert await adapter._pgvector_version(_VersionConnection("0.8.0")) == (0, 8, 0)


@pytest.mark.asyncio
async def test_an_unknown_pgvector_version_is_not_an_error():
    # Before CREATE EXTENSION the version is unknown; create_collection installs it first.
    adapter = _adapter_with(_Engine())
    assert await adapter._pgvector_version(_VersionConnection(None)) is None
    assert adapter._pgvector_version_cache is None


class _OutdatedConnection(_VersionConnection):
    """pgvector 0.6.2 with one 1536-dimensional ``vector`` collection in the catalog."""

    def __init__(self, log):
        super().__init__("0.6.2")
        self.log = log

    async def execute(self, statement, params=None):
        if "pg_attribute" in str(statement):
            self.log.append("catalog")
            return _Result(rows=[("Entity_name", "vector", 1536)])
        return await super().execute(statement, params)

    async def run_sync(self, fn, *args, **kwargs):
        self.log.append("run_sync")


class _OutdatedEngine(_Engine):
    @asynccontextmanager
    async def connect(self):
        yield _OutdatedConnection(self.log)

    @asynccontextmanager
    async def begin(self):
        yield _OutdatedConnection(self.log)


def _assert_outdated(raised):
    assert "version 0.6.2" in str(raised.value)
    assert "0.8.0 or newer" in str(raised.value)


@pytest.mark.asyncio
async def test_an_outdated_pgvector_fails_the_index_check():
    from cognee.infrastructure.databases.vector.exceptions import PgvectorVersionError

    engine = _OutdatedEngine()
    with pytest.raises(PgvectorVersionError) as raised:
        await _adapter_with(engine).run_migrations()
    _assert_outdated(raised)
    assert not any("CREATE INDEX" in sql for sql in engine.log)


@pytest.mark.asyncio
async def test_an_outdated_pgvector_fails_creating_a_collection_before_any_table():
    from unittest.mock import AsyncMock

    from cognee.infrastructure.databases.relational.ModelBase import Base
    from cognee.infrastructure.databases.vector.exceptions import PgvectorVersionError
    from cognee.infrastructure.locks.loop_agnostic_lock import LoopAgnosticLock

    engine = _OutdatedEngine()
    adapter = _adapter_with(engine)
    adapter.has_collection = AsyncMock(return_value=False)
    adapter.VECTOR_DB_LOCK = LoopAgnosticLock()
    adapter.embedding_engine = SimpleNamespace(get_vector_size=lambda: 8)
    adapter.collection_partitions = 1
    collection = "OutdatedPgvector_text"
    try:
        with pytest.raises(PgvectorVersionError) as raised:
            await adapter.create_collection(collection)
    finally:
        # create_collection declares the table on the shared declarative Base.
        table = Base.metadata.tables.get(collection)
        if table is not None:
            Base.metadata.remove(table)
    _assert_outdated(raised)
    # The extension statement ran first (it must, on a database without pgvector), and
    # neither the table nor its index was created.
    assert engine.log[0] == "CREATE EXTENSION IF NOT EXISTS vector;"
    assert "run_sync" not in engine.log
    assert not any("CREATE INDEX" in sql for sql in engine.log)


@pytest.mark.asyncio
async def test_an_outdated_pgvector_fails_a_search():
    from unittest.mock import AsyncMock

    from cognee.infrastructure.databases.vector.exceptions import PgvectorVersionError

    engine = _OutdatedEngine()
    adapter = _adapter_with(engine)
    table = Table(
        "Entity_name",
        MetaData(),
        Column("id", String, primary_key=True),
        Column("vector", Vector(3)),
    )
    adapter.get_table = AsyncMock(return_value=table)
    adapter.embedding_engine = SimpleNamespace(get_vector_size=lambda: 3)

    @asynccontextmanager
    async def session():
        yield _OutdatedConnection(engine.log)

    adapter.get_async_session = session
    with pytest.raises(PgvectorVersionError) as raised:
        await adapter.search("Entity_name", query_vector=[0.1, 0.2, 0.3], limit=5)
    _assert_outdated(raised)
    assert not any("ORDER BY" in sql for sql in engine.log)


_ROW_ID = "00000000-0000-0000-0000-000000000001"


class _VacuumingSession(_VersionConnection):
    """pgvector 0.8.0 whose searches fail with the errors still in ``failures``, one each."""

    def __init__(self, log, failures):
        super().__init__("0.8.0")
        self.log = log
        self.failures = failures

    async def execute(self, statement, params=None):
        if "ORDER BY" not in str(statement):
            return await super().execute(statement, params)
        self.log.append(" ".join(str(statement).split()))
        if self.failures:
            raise self.failures.pop(0)
        return _Result(rows=[SimpleNamespace(id=_ROW_ID, payload=None, similarity=0.25)])


def _searching_adapter(failures):
    """An adapter over one indexed 3-dimensional collection, and the statements it runs."""
    from unittest.mock import AsyncMock

    from cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter import PGVectorAdapter

    log = []
    adapter = PGVectorAdapter.__new__(PGVectorAdapter)
    adapter._pgvector_version_cache = None
    table = Table(
        "Entity_name",
        MetaData(),
        Column("id", String, primary_key=True),
        Column("vector", Vector(3)),
    )
    adapter.get_table = AsyncMock(return_value=table)
    adapter.embedding_engine = SimpleNamespace(get_vector_size=lambda: 3)

    @asynccontextmanager
    async def session():
        yield _VacuumingSession(log, failures)

    adapter.get_async_session = session
    return adapter, log


def _database_error(message):
    from sqlalchemy.exc import DBAPIError

    return DBAPIError("SELECT", {}, Exception(message))


@pytest.mark.asyncio
async def test_a_search_that_meets_a_vacuum_is_run_again_as_an_exact_scan():
    """pgvector 0.8 fails an iterative scan that continues while a vacuum removes index
    entries. The exact scan reads no index, so the search is run again as one."""
    adapter, log = _searching_adapter([_database_error("cannot load deleted element")])

    results = await adapter.search("Entity_name", query_vector=[0.1, 0.2, 0.3], limit=5)

    assert [result.score for result in results] == [0.25]
    searches = [sql for sql in log if "ORDER BY" in sql]
    assert len(searches) == 2
    # The first attempt ran with the index settings; the second turned index scans off.
    assert any("set_config" in sql for sql in log[: log.index(searches[0])])
    between = log[log.index(searches[0]) + 1 : log.index(searches[1])]
    assert "SET LOCAL enable_indexscan = off" in between
    assert not any("set_config" in sql for sql in between)


@pytest.mark.asyncio
async def test_a_second_failure_and_any_other_database_error_are_raised():
    from sqlalchemy.exc import DBAPIError

    adapter, log = _searching_adapter([_database_error("connection is closed")])
    with pytest.raises(DBAPIError, match="connection is closed"):
        await adapter.search("Entity_name", query_vector=[0.1, 0.2, 0.3], limit=5)
    assert len([sql for sql in log if "ORDER BY" in sql]) == 1

    # The exact scan is the last attempt: what it raises reaches the caller.
    adapter, log = _searching_adapter(
        [_database_error("cannot load deleted element"), _database_error("connection is closed")]
    )
    with pytest.raises(DBAPIError, match="connection is closed"):
        await adapter.search("Entity_name", query_vector=[0.1, 0.2, 0.3], limit=5)
    assert len([sql for sql in log if "ORDER BY" in sql]) == 2
