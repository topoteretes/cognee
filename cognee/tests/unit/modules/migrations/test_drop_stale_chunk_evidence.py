"""The stale chunk evidence migration, on a real SQLite table and a fake graph."""

import asyncio
from contextlib import asynccontextmanager
from uuid import uuid4

import pytest
from sqlalchemy import event, select
from sqlalchemy import text as sql_text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from cognee.modules.migrations.migration import MigrationContext
from cognee.modules.migrations.versions import drop_stale_chunk_evidence as migration
from cognee.modules.provenance.edge_evidence.models import ProvenanceEdgeEvidence


class _Relational:
    def __init__(self, engine):
        self._sessions = async_sessionmaker(engine, expire_on_commit=False)
        self.open_sessions = 0

    @asynccontextmanager
    async def get_async_session(self):
        self.open_sessions += 1
        try:
            async with self._sessions() as session:
                yield session
        finally:
            self.open_sessions -= 1


class _Graph:
    def __init__(self, node_ids, fail=False):
        self.node_ids = {str(node_id) for node_id in node_ids}
        self.fail = fail
        self.reads = []
        self.relational = None
        self.log = None

    async def get_filtered_graph_data(self, attribute_filters, *, include_edges=True):
        if self.fail:
            raise RuntimeError("graph not reachable")
        assert include_edges is False
        assert self.relational.open_sessions == 0, "graph read inside a relational session"
        ids = attribute_filters[0]["id"]
        self.reads.append(ids)
        if self.log is not None:
            self.log.append(f"GRAPH {len(ids)}")
        return [(node_id, {}) for node_id in ids if node_id in self.node_ids], []


def _row(dataset_id, chunk_id, data_id=None):
    return ProvenanceEdgeEvidence(
        user_id=uuid4(),
        dataset_id=dataset_id,
        data_id=data_id or uuid4(),
        chunk_id=chunk_id,
        edge_id=uuid4(),
        source_node_id=uuid4(),
        destination_node_id=uuid4(),
        relationship_name="has_ceo",
    )


async def _run(monkeypatch, rows, graph, dataset_id, statements=None, isolated_datasets=()):
    engine = create_async_engine("sqlite+aiosqlite://")
    if statements is not None:
        event.listen(
            engine.sync_engine,
            "before_cursor_execute",
            lambda conn, cursor, sql, params, context, many: statements.append(sql),
        )
    async with engine.begin() as connection:
        await connection.run_sync(ProvenanceEdgeEvidence.__table__.create)
        await connection.execute(sql_text("CREATE TABLE dataset_database (dataset_id CHAR(32))"))
        for isolated in isolated_datasets:
            await connection.execute(
                sql_text("INSERT INTO dataset_database (dataset_id) VALUES (:d)"),
                {"d": isolated.hex},
            )
    relational = _Relational(engine)
    graph.relational = relational
    async with relational.get_async_session() as session:
        session.add_all(rows)
        await session.commit()
    monkeypatch.setattr(
        "cognee.infrastructure.databases.relational.get_relational_engine", lambda: relational
    )
    try:
        await migration.migrate(MigrationContext(graph, None, dataset_id))
    finally:
        async with relational.get_async_session() as session:
            left = (
                await session.execute(
                    select(ProvenanceEdgeEvidence.dataset_id, ProvenanceEdgeEvidence.chunk_id)
                )
            ).all()
        await engine.dispose()
    return sorted(left)


def test_rows_of_missing_chunks_go_and_the_rest_of_the_database_stays(monkeypatch):
    dataset, other_dataset = uuid4(), uuid4()
    live, retired = uuid4(), uuid4()
    rows = [
        _row(dataset, live),
        _row(dataset, live),
        _row(dataset, retired),
        _row(other_dataset, retired),
    ]

    left = asyncio.run(_run(monkeypatch, rows, _Graph([live]), dataset))

    assert left == sorted([(dataset, live), (dataset, live), (other_dataset, retired)])


def test_global_mode_checks_every_dataset(monkeypatch):
    live, retired = uuid4(), uuid4()
    rows = [_row(uuid4(), live), _row(uuid4(), retired)]

    left = asyncio.run(_run(monkeypatch, rows, _Graph([live]), None))

    assert [chunk_id for _, chunk_id in left] == [live]


def test_a_failing_graph_stops_the_upgrade_and_deletes_nothing(monkeypatch):
    dataset, chunk = uuid4(), uuid4()
    with pytest.raises(RuntimeError):
        asyncio.run(_run(monkeypatch, [_row(dataset, chunk)], _Graph([], fail=True), dataset))


def test_chunks_are_read_in_batches_and_an_empty_table_reads_nothing(monkeypatch):
    dataset = uuid4()
    chunks = [uuid4() for _ in range(migration._FROZEN_BATCH_SIZE + 1)]
    graph = _Graph(chunks)

    left = asyncio.run(_run(monkeypatch, [_row(dataset, c) for c in chunks], graph, dataset))

    assert len(left) == len(chunks)
    assert [len(ids) for ids in graph.reads] == [migration._FROZEN_BATCH_SIZE, 1]

    empty = _Graph([])
    assert asyncio.run(_run(monkeypatch, [], empty, dataset)) == []
    assert empty.reads == []


def test_each_delete_filters_on_the_dataset_also_in_global_mode(monkeypatch):
    """ix_prov_evidence_source leads with dataset_id; a chunk_id-only delete scans."""
    retired = uuid4()
    rows = [_row(uuid4(), retired), _row(uuid4(), retired)]
    statements = []

    left = asyncio.run(_run(monkeypatch, rows, _Graph([]), None, statements))

    deletes = [sql for sql in statements if sql.startswith("DELETE")]
    assert left == []
    assert len(deletes) == 2
    assert all("dataset_id = " in sql and "data_id = " in sql for sql in deletes)


def test_the_log_counts_deleted_rows_and_names_the_scope(monkeypatch):
    """One chunk cited by two rows is two rows; a clean run still says it ran."""
    logged = []
    monkeypatch.setattr(
        migration.logger, "info", lambda message, *args: logged.append(message % args)
    )
    dataset, retired = uuid4(), uuid4()

    asyncio.run(
        _run(monkeypatch, [_row(dataset, retired), _row(dataset, retired)], _Graph([]), dataset)
    )
    asyncio.run(_run(monkeypatch, [_row(dataset, retired)], _Graph([retired]), None))

    assert logged == [
        f"Deleted 2 edge-evidence rows citing chunks no longer in the graph (dataset {dataset})",
        "Deleted 0 edge-evidence rows citing chunks no longer in the graph (all datasets)",
    ]


def test_a_global_run_keeps_the_evidence_of_datasets_with_their_own_graph(monkeypatch):
    """Built with access control on, upgraded with it off: the shared graph never holds
    an isolated dataset's chunks, so they must not read as missing."""
    isolated, shared = uuid4(), uuid4()
    isolated_chunk, retired = uuid4(), uuid4()
    rows = [_row(isolated, isolated_chunk), _row(shared, retired)]

    left = asyncio.run(_run(monkeypatch, rows, _Graph([]), None, isolated_datasets=[isolated]))

    assert left == [(isolated, isolated_chunk)]


def test_each_page_is_deleted_before_the_next_is_read(monkeypatch):
    """Memory stays one page, and an upgrade stopped half way keeps what it deleted."""
    dataset, document = uuid4(), uuid4()
    chunks = [uuid4() for _ in range(migration._FROZEN_BATCH_SIZE + 1)]
    graph = _Graph([])
    log = []
    graph.log = log
    rows = [_row(dataset, c, document) for c in chunks]

    left = asyncio.run(_run(monkeypatch, rows, graph, dataset, log))

    steps = [entry.split()[0] for entry in log if entry.split()[0] in ("GRAPH", "DELETE")]
    assert left == []
    assert steps == ["GRAPH", "DELETE", "GRAPH", "DELETE"]


def test_every_page_is_a_range_read_of_the_source_index(monkeypatch):
    """A page that does not follow ix_prov_evidence_source sorts the rest of the
    table again for every page: quadratic on the startup path."""
    plans = []

    def explain(conn, cursor, sql, params, context, many):
        if sql.startswith("SELECT DISTINCT"):
            plan = conn.connection.cursor()
            plan.execute("EXPLAIN QUERY PLAN " + sql, params)
            plans.append([row[3] for row in plan.fetchall()])

    original = event.listen

    def listen(target, name, fn, *args, **kwargs):
        original(target, name, fn, *args, **kwargs)
        if name == "before_cursor_execute":
            original(target, name, explain)

    monkeypatch.setattr(event, "listen", listen)
    dataset = uuid4()
    chunks = [uuid4() for _ in range(migration._FROZEN_BATCH_SIZE + 1)]

    asyncio.run(_run(monkeypatch, [_row(dataset, c) for c in chunks], _Graph([]), dataset, []))

    assert len(plans) == 3  # two full pages' worth and the empty read that ends it
    for plan in plans:
        assert any("ix_prov_evidence_source" in step for step in plan), plan
        assert not any("TEMP B-TREE" in step for step in plan), plan
