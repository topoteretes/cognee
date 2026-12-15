"""The conversion of a Postgres graph from the previous graph tables to the ``kg_*`` tables.

A dataset is written with the previous layout's graph adapter
(``PostgresPreviousLayoutAdapter``) and ``PGVectorAdapter`` in a schema of its own,
converted by the ``postgres_graph_kg_tables`` migration and read back through
``PostgresDemoAdapter``, which must return what the previous adapter returned; the
pgvector tables stay as they are. Then: a conversion that stops or fails keeps the old
tables complete and is finished by the next run, and the old tables are dropped only
by the last transaction.

Requires a running Postgres with pgvector (the ``DB_*`` settings). Each test works in
a schema of its own, dropped afterwards. Embeddings are a deterministic stub.
"""

import hashlib
import json
import os
import secrets
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from cognee.infrastructure.databases.exceptions import PostgresGraphPreviousLayoutError
from cognee.infrastructure.databases.graph.postgres_demo.adapter import PostgresDemoAdapter
from cognee.infrastructure.databases.graph.postgres_demo.previous_layout.adapter import (
    PostgresPreviousLayoutAdapter,
)
from cognee.infrastructure.databases.provenance import make_chunk_source_ref_key
from cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter import PGVectorAdapter
from cognee.infrastructure.engine import DataPoint
from cognee.modules.chunking.models import DocumentChunk
from cognee.modules.data.processing.document_types import TextDocument
from cognee.modules.engine.models import Entity, EntityType
from cognee.modules.graph.utils import get_graph_from_model
from cognee.modules.graph.utils.prepare_edges_for_storage import ensure_default_edge_properties
from cognee.modules.migrations.migration import MigrationContext
from cognee.modules.migrations.versions import (
    pgvector_bit_indexes,
    postgres_graph_edge_object_ids,
    remove_edge_text_vectors,
)
from cognee.modules.migrations.versions import postgres_graph_kg_tables as migration

pytestmark = pytest.mark.asyncio

DIMENSIONS = 24
DATASET = uuid4()


def _url() -> str:
    username = os.environ.get("DB_USERNAME", "cognee")
    password = os.environ.get("DB_PASSWORD", "cognee")
    host = os.environ.get("DB_HOST", "localhost")
    port = os.environ.get("DB_PORT", "5432")
    database = os.environ.get("DB_NAME", "cognee_db")
    return f"postgresql+asyncpg://{username}:{password}@{host}:{port}/{database}"


class _Embeddings:
    """Deterministic vectors of ``DIMENSIONS`` numbers."""

    model = "stub"

    def get_vector_size(self) -> int:
        return DIMENSIONS

    def get_batch_size(self) -> int:
        return 100

    async def embed_text(self, texts: list[str]) -> list[list[float]]:
        return [
            [
                (hashlib.sha256(t.encode()).digest()[i % 32] - 127.5) / 127.5
                for i in range(DIMENSIONS)
            ]
            for t in texts
        ]


class Person(DataPoint):
    """A class with two index fields."""

    name: str
    role: str
    metadata: dict = {"index_fields": ["name", "role"]}


class Routing(DataPoint):
    """Points that are no graph node."""

    text: str
    metadata: dict = {"index_fields": ["text"]}


class _Previous:
    """The previous layout's graph adapter and the pgvector adapter on one schema."""

    def __init__(self, schema: str):
        self.schema = schema
        self.graph = PostgresPreviousLayoutAdapter(_url(), schema=schema)
        self.vectors = PGVectorAdapter(_url(), None, _Embeddings(), schema=schema)

    def context(self) -> MigrationContext:
        return MigrationContext(self.graph, self.vectors, graph_is_postgres_demo=True)

    def converted(self) -> PostgresDemoAdapter:
        """The graph adapter of the converted layout, on the same schema."""
        return PostgresDemoAdapter(_url(), schema=self.schema)

    async def close(self):
        await self.graph.close()
        await self.vectors.close()


async def _write_dataset(previous: _Previous) -> None:
    await previous.graph.initialize()
    await _write(previous.graph, previous.vectors, edge_texts=True)


async def _write(graph, vectors, edge_texts: bool = False) -> None:
    """A chunk with its document, two entities and their type, a person with two index
    fields, nodes with ids that are not uuids, edges, refs of two runs, the edge-text
    collection and a collection of points."""
    document = TextDocument(
        name="doc.txt", raw_data_location="x", external_metadata=None, mime_type="t"
    )
    person = EntityType(name="person", description="a person")
    ada = Entity(name="Ada", description="mathematician", is_a=person)
    alan = Entity(name="Alan", description="", is_a=person)
    chunk = DocumentChunk(
        text="Ada and Alan wrote programs.",
        chunk_size=5,
        chunk_index=0,
        cut_type="x",
        is_part_of=document,
        contains=[ada, alan],
        belongs_to_set=["team_red"],
    )
    nodes, edges = await get_graph_from_model(
        chunk, added_nodes={}, added_edges={}, visited_properties={}
    )
    edges = ensure_default_edge_properties(edges, nodes=nodes)
    grace = Person(name="Grace", role="admiral")
    first, second = (make_chunk_source_ref_key(DATASET, uuid4(), chunk.id) for _ in range(2))
    run_one, run_two = str(uuid4()), str(uuid4())
    await graph.add_nodes([*nodes, grace], source_ref_key=first, pipeline_run_id=run_one)
    await graph.add_edges(edges, source_ref_key=first, pipeline_run_id=run_one)
    await graph.add_nodes([ada], source_ref_key=second, pipeline_run_id=run_two)
    await graph.add_nodes(
        [
            ("module:alpha", {"name": "alpha", "type": "CodeModule", "path": "a.py"}),
            ("module:beta", {"name": "beta", "type": "CodeModule", "created_at": 1700000000000}),
        ],
        source_ref_key=second,
        pipeline_run_id=run_two,
    )
    await graph.add_edges(
        [
            (
                "module:alpha",
                "module:beta",
                "imports",
                {"line": 3, "updated_at": "2024-02-29 10:00:00"},
            )
        ],
        source_ref_key=second,
    )
    await graph.set_graph_metadata({"delete_mode": "graph_native", "provenance_version": "1"})
    # As the indexing task does it: each field through a copy that names only that field.
    for data_point in (chunk, document, ada, alan, person, grace):
        for field in data_point.metadata["index_fields"]:
            copy = data_point.model_copy(
                update={"metadata": {**data_point.metadata, "index_fields": [field]}}
            )
            await vectors.index_data_points(type(data_point).__name__, field, [copy])
    await vectors.create_data_points(
        "Routing_text", [Routing(text="a dataset about programs"), Routing(text="another one")]
    )
    if edge_texts:  # only the previous layout's writers made edge-text vectors
        await vectors.create_data_points(
            "EdgeType_relationship_name", [Routing(text="Ada works with Alan")]
        )


async def _read_graph(graph) -> dict:
    """Everything a graph engine answers about the dataset, comparable across engines."""
    nodes, edges = await graph.get_graph_data()
    node_refs = await graph.find_node_source_refs_by_dataset(str(DATASET))
    edge_refs = await graph.find_edge_source_refs_by_dataset(str(DATASET))
    return {
        "nodes": sorted([str(i), json.dumps(p, sort_keys=True, default=str)] for i, p in nodes),
        "edges": sorted(
            [s, t, r, json.dumps(p, sort_keys=True, default=str)] for s, t, r, p in edges
        ),
        "node_refs": {k: sorted(v) for k, v in node_refs.items()},
        "edge_refs": sorted(
            [e.source_id, e.target_id, e.relationship_name, sorted(v)] for e, v in edge_refs.items()
        ),
        "metadata": await graph.get_graph_metadata(),
    }


async def _read_vectors(vectors, collections: list[str]) -> dict:
    """Ids and vectors (as half precision stores them) of each collection."""
    result = {}
    for name in collections:
        ids = sorted(map(str, await vectors.get_data_point_ids(name)))
        rows = await vectors.retrieve(name, ids, include_vector=True)
        result[name] = sorted(
            [str(row.id), [round(v, 3) for v in row.payload["vector"]], row.payload.get("text")]
            for row in rows
        )
    return result


async def _tables(engine, schema: str) -> set[str]:
    async with engine.connect() as connection:
        rows = await connection.execute(
            text(
                "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE n.nspname = :schema AND c.relkind IN ('r', 'p')"
            ),
            {"schema": schema},
        )
        return {row[0] for row in rows}


_OLD_TABLES = {
    "graph_node",
    "graph_edge",
    "graph_node_source_ref",
    "graph_edge_source_ref",
    "graph_metadata",
}
_COLLECTIONS = [
    "DocumentChunk_text",
    "TextDocument_name",
    "Entity_name",
    "EntityType_name",
    "Person_name",
    "Person_role",
    "Routing_text",
]


@pytest_asyncio.fixture
async def previous():
    schema = f"conv_{uuid4().hex[:12]}"
    admin = create_async_engine(_url())
    async with admin.begin() as connection:
        await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    layout = _Previous(schema)
    try:
        yield layout
    finally:
        await layout.close()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        await admin.dispose()


@pytest_asyncio.fixture
async def written(previous):
    """A dataset in the previous layout, with what its adapters read back."""
    await _write_dataset(previous)
    before = {
        "graph": await _read_graph(previous.graph),
        "vectors": await _read_vectors(previous.vectors, _COLLECTIONS),
        "edge_texts": await previous.vectors.get_data_point_ids("EdgeType_relationship_name"),
    }
    return previous, before


async def _read_converted(previous: _Previous) -> dict:
    """The graph through the converted layout's adapter, the vectors through pgvector."""
    graph = previous.converted()
    try:
        return {
            "graph": await _read_graph(graph),
            "vectors": await _read_vectors(previous.vectors, _COLLECTIONS),
        }
    finally:
        await graph.close()


async def test_every_row_of_a_graph_arrives_and_the_old_tables_go(written):
    previous, before = written
    assert len(before["edge_texts"]) == 1

    await migration.migrate(previous.context())

    after = await _read_converted(previous)
    assert after["graph"] == before["graph"]
    assert after["vectors"] == before["vectors"]
    tables = await _tables(previous.graph.engine, previous.schema)
    assert not tables & (_OLD_TABLES | {"kg_conversion", "kg_conversion_left_out"})
    # The vectors stay in pgvector's own tables; the graph tables hold none.
    assert set(_COLLECTIONS) | {"EdgeType_relationship_name"} <= tables
    async with previous.graph.engine.connect() as connection:
        vector_columns = (
            await connection.execute(
                text(
                    "SELECT count(*) FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid "
                    "JOIN pg_namespace n ON n.oid = c.relnamespace "
                    "JOIN pg_type t ON t.oid = a.atttypid WHERE n.nspname = :schema "
                    "AND c.relname LIKE 'kg%' AND t.typname IN ('vector', 'halfvec')"
                ),
                {"schema": previous.schema},
            )
        ).scalar()
    assert vector_columns == 0


async def test_converted_edges_are_found_by_their_object_id(written):
    """The conversion keeps every edge's object id in ``props`` (it cannot tell a generated
    one in SQL), so a feedback write finds a converted edge, and
    ``postgres_graph_edge_object_ids`` leaves such an edge as it is."""
    previous, before = written
    await migration.migrate(previous.context())
    graph = previous.converted()
    try:
        _, edges = await graph.get_graph_data()
        object_ids = [
            properties["edge_object_id"]
            for _, _, _, properties in edges
            if "edge_object_id" in properties
        ]
        assert object_ids
        assert await graph.get_edge_feedback_weights(object_ids) == dict.fromkeys(object_ids, 0.5)

        await postgres_graph_edge_object_ids.migrate(previous.context())

        assert await _read_graph(graph) == before["graph"]
        assert await graph.get_edge_feedback_weights(object_ids) == dict.fromkeys(object_ids, 0.5)
        assert await graph.set_edge_feedback_weights({object_ids[0]: 0.9}) == {object_ids[0]: True}
        assert await graph.get_edge_feedback_weights(object_ids[:1]) == {object_ids[0]: 0.9}
    finally:
        await graph.close()


async def test_the_next_entries_remove_the_edge_texts_and_give_pgvector_its_one_bit_indexes(
    written,
):
    """After the graph conversion the chain's next two entries change the vectors where
    they are: the edge-text collection goes, every other collection gets its 1-bit index."""
    previous, before = written
    await migration.migrate(previous.context())
    await remove_edge_text_vectors.migrate(previous.context())
    await pgvector_bit_indexes.migrate(previous.context())

    tables = await _tables(previous.graph.engine, previous.schema)
    assert "EdgeType_relationship_name" not in tables
    assert set(_COLLECTIONS) <= tables
    async with previous.graph.engine.connect() as connection:
        indexed = {
            row[0]
            for row in await connection.execute(
                # A collection's own table: a partitioned one also lists an index on
                # each of its partitions, which come with the index on the table.
                text(
                    "SELECT t.relname FROM pg_index i "
                    "JOIN pg_class t ON t.oid = i.indrelid "
                    "JOIN pg_namespace n ON n.oid = t.relnamespace "
                    "WHERE n.nspname = :schema AND NOT t.relispartition "
                    "AND pg_get_indexdef(i.indexrelid) LIKE '%binary_quantize%'"
                ),
                {"schema": previous.schema},
            )
        }
    assert indexed == set(_COLLECTIONS)
    assert await _read_converted(previous) == {
        "graph": before["graph"],
        "vectors": before["vectors"],
    }


async def test_a_stopped_conversion_keeps_the_old_tables_and_finishes_on_the_next_run(
    written, monkeypatch
):
    previous, before = written
    monkeypatch.setattr(migration, "_BATCH_ROWS", 2)
    real_insert_edges, calls = migration._insert_edges, []

    def insert_edges_until_the_third_batch(after):
        calls.append(after)
        if len(calls) == 3:
            raise RuntimeError("stopped")
        return real_insert_edges(after)

    monkeypatch.setattr(migration, "_insert_edges", insert_edges_until_the_third_batch)
    with pytest.raises(RuntimeError, match="stopped"):
        await migration.migrate(previous.context())

    assert _OLD_TABLES <= await _tables(previous.graph.engine, previous.schema)
    assert await _read_graph(previous.graph) == before["graph"]
    graph = previous.converted()
    try:
        with pytest.raises(PostgresGraphPreviousLayoutError):
            await graph.get_graph_data()
    finally:
        await graph.close()
    async with previous.graph.engine.connect() as connection:
        progress = dict(
            (await connection.execute(text("SELECT step, done FROM kg_conversion"))).all()
        )
    assert progress["nodes"] is True and progress["edges"] is False

    monkeypatch.setattr(migration, "_insert_edges", real_insert_edges)
    await migration.migrate(previous.context())
    after = await _read_converted(previous)
    assert after["graph"] == before["graph"]
    assert after["vectors"] == before["vectors"]


async def test_a_failed_last_transaction_drops_nothing_and_the_next_run_finishes(written):
    previous, before = written
    # Something that depends on graph_node makes its DROP fail in the last transaction.
    async with previous.graph.engine.begin() as connection:
        await connection.execute(text("CREATE VIEW node_names AS SELECT name FROM graph_node"))
    with pytest.raises(Exception, match="depend"):
        await migration.migrate(previous.context())
    tables = await _tables(previous.graph.engine, previous.schema)
    assert _OLD_TABLES | set(_COLLECTIONS) | {"kg_conversion"} <= tables
    assert await _read_graph(previous.graph) == before["graph"]

    async with previous.graph.engine.begin() as connection:
        await connection.execute(text("DROP VIEW node_names"))
    await migration.migrate(previous.context())
    after = await _read_converted(previous)
    assert after["graph"] == before["graph"]
    assert after["vectors"] == before["vectors"]


async def test_old_tables_stay_when_the_new_ones_miss_a_row(written, monkeypatch):
    previous, _ = written
    real_build = migration._build_indexes

    async def build_and_lose_a_ref(conversion):
        await real_build(conversion)
        async with conversion.transaction() as connection:
            await connection.execute(
                text("DELETE FROM kg_node_ref WHERE ctid = (SELECT min(ctid) FROM kg_node_ref)")
            )

    monkeypatch.setattr(migration, "_build_indexes", build_and_lose_a_ref)
    with pytest.raises(RuntimeError, match="node source refs"):
        await migration.migrate(previous.context())
    assert _OLD_TABLES <= await _tables(previous.graph.engine, previous.schema)


async def test_a_converted_dataset_is_left_alone(written):
    previous, before = written
    await migration.migrate(previous.context())
    await migration.migrate(previous.context())
    assert (await _read_converted(previous))["graph"] == before["graph"]


async def test_rows_in_the_new_tables_without_a_conversion_are_not_mixed_in(written):
    previous, _ = written
    graph = previous.converted()
    try:
        await graph.initialize()
    finally:
        await graph.close()
    async with previous.graph.engine.begin() as connection:
        await connection.execute(text("INSERT INTO kg_metadata (key, value) VALUES ('x', 'y')"))
    with pytest.raises(RuntimeError, match="already holds rows"):
        await migration.migrate(previous.context())
    assert _OLD_TABLES <= await _tables(previous.graph.engine, previous.schema)


_PLANTED = {
    # (source, reason) -> the statement that plants one such row. The previous layout's
    # foreign keys stop most of these, so they are written with its triggers off, as a
    # database whose keys are gone would hold them.
    ("graph_edge", "edge whose target node is missing"): (
        "INSERT INTO graph_edge (source_id, target_id, relationship_name, properties) "
        "VALUES ('module:alpha', 'ghost:node', 'points_at', '{}')"
    ),
    ("graph_node_source_ref", "source row whose node is missing"): (
        "INSERT INTO graph_node_source_ref (node_id, source_ref_key, dataset_id) VALUES "
        "('ghost:node', 'source_ref:v1:00000000-0000-0000-0000-000000000001:"
        "00000000-0000-0000-0000-000000000002', '00000000-0000-0000-0000-000000000001')"
    ),
    ("graph_edge_source_ref", "source row whose edge is missing"): (
        "INSERT INTO graph_edge_source_ref (source_id, target_id, relationship_name, "
        "source_ref_key, dataset_id) VALUES ('module:beta', 'module:alpha', 'never_written', "
        "'source_ref:v1:00000000-0000-0000-0000-000000000001:"
        "00000000-0000-0000-0000-000000000002', '00000000-0000-0000-0000-000000000001')"
    ),
    ("graph_node_source_ref", "source ref key of no known format"): (
        "INSERT INTO graph_node_source_ref (node_id, source_ref_key, dataset_id) "
        "VALUES ('module:alpha', 'legacy-key', 'x')"
    ),
    ("graph_node_source_ref", "source row whose run id is not a uuid"): (
        "INSERT INTO graph_node_source_ref (node_id, source_ref_key, dataset_id, pipeline_run_id) "
        "VALUES ('module:beta', 'source_ref:v1:00000000-0000-0000-0000-000000000003:"
        "00000000-0000-0000-0000-000000000004', 'x', 'run-7')"
    ),
    ("graph_node", "node without a type"): (
        "INSERT INTO graph_node (id, name, type, properties) VALUES ('typeless', 'x', NULL, '{}')"
    ),
    ("graph_node", "node whose properties are not a JSON object"): (
        "INSERT INTO graph_node (id, name, type, properties) "
        "VALUES ('listed', 'x', 'CodeModule', '[1, 2]')"
    ),
}


async def test_rows_the_new_tables_cannot_hold_are_left_out_and_kept(written, caplog):
    """A row whose node or edge does not exist, a key of no known format, a node the
    new tables cannot hold: the graph still converts in one run, each such row is kept as
    stored and named in a warning, every other row arrives."""
    previous, before = written
    async with previous.graph.engine.begin() as connection:
        await connection.execute(text("SET LOCAL session_replication_role = replica"))
        for statement in _PLANTED.values():
            for part in statement.split("; "):
                await connection.execute(text(part))

    with caplog.at_level("WARNING"):
        await migration.migrate(previous.context())

    tables = await _tables(previous.graph.engine, previous.schema)
    assert not tables & (_OLD_TABLES | {"kg_conversion"})
    assert "kg_conversion_left_out" in tables
    async with previous.graph.engine.connect() as connection:
        kept = (
            await connection.execute(
                text("SELECT source, reason, row FROM kg_conversion_left_out ORDER BY 1, 2")
            )
        ).all()
    assert sorted((source, reason) for source, reason, _ in kept) == sorted(_PLANTED)
    rows = {(source, reason): row for source, reason, row in kept}
    assert rows[("graph_edge", "edge whose target node is missing")]["target_id"] == "ghost:node"
    assert rows[("graph_node", "node without a type")]["id"] == "typeless"
    assert rows[("graph_node", "node whose properties are not a JSON object")]["properties"] == [
        1,
        2,
    ]
    assert (
        rows[("graph_node_source_ref", "source ref key of no known format")]["source_ref_key"]
        == "legacy-key"
    )
    warned = [record.getMessage() for record in caplog.records if "left out" in record.getMessage()]
    assert len(warned) == len(_PLANTED)
    after = await _read_converted(previous)
    assert after["graph"] == before["graph"]
    assert after["vectors"] == before["vectors"]


async def test_stamps_too_long_for_their_lookup_stay_in_the_node(written):
    """A node whose source stamps would not fit the stamp lookup's unique index still
    converts in one run, and is read back as the previous adapter read it."""
    previous, _ = written
    stamps = {
        "source_pipeline": "cognify",
        "source_task": "extract",
        # Random, so compression does not bring it under the index's limit.
        "source_node_set": secrets.token_hex(2000),
        "source_user": "u",
        "source_content_hash": "h",
    }
    async with previous.graph.engine.begin() as connection:
        await connection.execute(
            text(
                "INSERT INTO graph_node (id, name, type, properties) "
                "VALUES ('long-stamp', 'long', 'CodeModule', CAST(:properties AS jsonb))"
            ),
            {"properties": json.dumps({**stamps, "note": "kept"})},
        )
    expected = await previous.graph.get_node("long-stamp")

    await migration.migrate(previous.context())

    graph = previous.converted()
    try:
        assert await graph.get_node("long-stamp") == expected
    finally:
        await graph.close()


async def test_a_schema_without_the_previous_tables_is_left_alone(previous):
    await migration.migrate(previous.context())
    assert not await _tables(previous.graph.engine, previous.schema)


async def test_a_write_of_the_previous_layout_during_the_conversion_is_caught(written, monkeypatch):
    """An older process updates a node that was already copied and adds an edge while
    the conversion is between steps: nothing is dropped, and the next run carries both."""
    previous, _ = written
    real_walk = migration._Conversion.walk

    async def walk_after_a_write(self, step, walk, statements_for, check=None):
        if step == "edges":
            nodes, _ = await previous.graph.get_graph_data()
            grace_id, grace = next((i, p) for i, p in nodes if p.get("name") == "Grace")
            grace = {k: v for k, v in grace.items() if k != "id"}
            await previous.graph.add_nodes(
                [(str(grace_id), {**grace, "role": "rear admiral"})], replace=True
            )
            await previous.graph.add_edges([("module:beta", "module:alpha", "imported_by", {})])
        return await real_walk(self, step, walk, statements_for, check)

    monkeypatch.setattr(migration._Conversion, "walk", walk_after_a_write)
    with pytest.raises(RuntimeError, match="written during the conversion"):
        await migration.migrate(previous.context())

    tables = await _tables(previous.graph.engine, previous.schema)
    assert _OLD_TABLES <= tables and "kg_conversion" not in tables
    graph = await _read_graph(previous.graph)
    assert any('"rear admiral"' in props for _, props in graph["nodes"])
    assert any(edge[2] == "imported_by" for edge in graph["edges"])
    async with previous.graph.engine.connect() as connection:
        assert (await connection.execute(text("SELECT count(*) FROM kg_node"))).scalar() == 0

    monkeypatch.setattr(migration._Conversion, "walk", real_walk)
    await migration.migrate(previous.context())
    assert (await _read_converted(previous))["graph"]["nodes"] == graph["nodes"]
    assert (await _read_converted(previous))["graph"]["edges"] == graph["edges"]


async def test_a_writer_already_running_when_the_conversion_starts_is_caught(written, monkeypatch):
    """A transaction that holds the oldest running id when the conversion notes its start
    updates a node the copy has already read and commits before the last transaction:
    its row version carries exactly the noted id. Nothing is dropped, and the next run
    carries the update."""
    previous, _ = written
    writer = await previous.graph.engine.connect()
    try:
        # Assigns the writer's transaction id now, before the conversion starts.
        await writer.execute(text("SELECT pg_current_xact_id()"))
        real_walk = migration._Conversion.walk

        async def walk_after_the_writer_commits(self, step, walk, statements_for, check=None):
            if step == "edges":
                await writer.execute(
                    text(
                        "UPDATE graph_node SET properties = properties || "
                        "'{\"role\": \"rear admiral\"}'::jsonb WHERE name = 'Grace'"
                    )
                )
                await writer.commit()
            return await real_walk(self, step, walk, statements_for, check)

        monkeypatch.setattr(migration._Conversion, "walk", walk_after_the_writer_commits)
        with pytest.raises(RuntimeError, match="written during the conversion"):
            await migration.migrate(previous.context())
    finally:
        await writer.close()

    tables = await _tables(previous.graph.engine, previous.schema)
    assert _OLD_TABLES <= tables and "kg_conversion" not in tables
    graph = await _read_graph(previous.graph)
    assert any('"rear admiral"' in props for _, props in graph["nodes"])

    monkeypatch.setattr(migration._Conversion, "walk", real_walk)
    await migration.migrate(previous.context())
    assert (await _read_converted(previous))["graph"]["nodes"] == graph["nodes"]


async def test_the_writer_window_keeps_out_old_and_future_row_versions(previous):
    """The last transaction's check counts a row version of a transaction that was running
    at the noted start, or of one from the first id not given out then up to now.
    A view stands in for a table so that ``xmin`` can hold any id: a raw id more than
    2^31 transactions old (negative age, as a frozen row keeps it), one that was running
    at the start, one that committed after that one began and before the start, the
    first id not given out, one after it, and the current one."""
    async with previous.graph.engine.begin() as connection:
        now = (await connection.execute(text("SELECT pg_current_xact_id()::text::bigint"))).scalar()
        first_free = (now - 100) % 2**32
        ids = {
            "ancient": (now - 2**31 - 1000) % 2**32,
            "running at the start": (first_free - 50) % 2**32,
            "committed before the start": (first_free - 1) % 2**32,
            "first not given out": first_free,
            "after the start": (first_free + 50) % 2**32,
            "now": now % 2**32,
        }
        started = [str(first_free), str(ids["running at the start"])]
        counted = {}
        for name, xid in ids.items():
            view = "written_" + name.replace(" ", "_")
            await connection.execute(
                text(f"CREATE TEMP VIEW {view} AS SELECT CAST('{xid}' AS xid) AS xmin")
            )
            counted[name] = (await migration._old_count(connection, view, started))[1]
    assert counted == {
        "ancient": 0,
        "running at the start": 1,
        "committed before the start": 0,
        "first not given out": 1,
        "after the start": 1,
        "now": 1,
    }


async def test_a_transaction_open_elsewhere_does_not_make_earlier_writes_look_concurrent(written):
    """A transaction that writes nothing to the graph stays open from before the dataset's
    last write until after the conversion. That write committed before the conversion
    started, so it is copied and nothing is refused."""
    previous, _ = written
    idle = await previous.graph.engine.connect()
    try:
        await idle.execute(text("SELECT pg_current_xact_id()"))
        await previous.graph.add_edges([("module:beta", "module:alpha", "imported_by", {})])
        before = await _read_graph(previous.graph)
        await migration.migrate(previous.context())
    finally:
        await idle.close()
    assert not _OLD_TABLES & await _tables(previous.graph.engine, previous.schema)
    assert (await _read_converted(previous))["graph"]["edges"] == before["edges"]


async def test_previous_tables_an_older_release_creates_again_do_not_stop_a_converted_graph(
    written,
):
    """After the conversion a process of an older release opens the dataset: its adapter
    creates the previous tables again, empty. The converted graph is still served, and
    another run of the migration changes nothing."""
    previous, before = written
    await migration.migrate(previous.context())
    older = PostgresPreviousLayoutAdapter(_url(), schema=previous.schema)
    try:
        await older.initialize()
    finally:
        await older.close()
    assert _OLD_TABLES <= await _tables(previous.graph.engine, previous.schema)

    assert (await _read_converted(previous))["graph"] == before["graph"]
    await migration.migrate(previous.context())
    assert _OLD_TABLES <= await _tables(previous.graph.engine, previous.schema)
    assert (await _read_converted(previous))["graph"] == before["graph"]


async def test_a_graph_another_adapter_serves_is_left_alone_by_the_whole_chain(
    written, monkeypatch
):
    """An adapter registered for the provider by another package keeps tables of these
    names: every entry of the chain leaves every table and row as it was."""
    from cognee.modules.migrations import runner

    previous, before = written

    class OtherPostgresGraph(PostgresPreviousLayoutAdapter):
        """Not ``PostgresDemoAdapter``: the class name is what the runner looks at."""

    other = OtherPostgresGraph(_url(), schema=previous.schema)

    class OtherVectors:
        async def delete_collection(self, name):
            return None

    async def graph_engine():
        return other

    async def vector_engine():
        return OtherVectors()

    async def table_rows():
        counts = {}
        async with previous.graph.engine.connect() as connection:
            for table in sorted(await _tables(previous.graph.engine, previous.schema)):
                counts[table] = (
                    await connection.execute(text(f'SELECT count(*) FROM "{table}"'))
                ).scalar()
        return counts

    rows_before = await table_rows()
    monkeypatch.setattr(runner, "get_graph_engine", graph_engine)
    monkeypatch.setattr(runner, "get_vector_engine_async", vector_engine)
    try:
        applied = await runner._apply(None, "reembed_local_default_embedding_model")
    finally:
        await other.close()
    assert "postgres_graph_kg_tables" in applied
    assert await table_rows() == rows_before
    assert await _read_graph(previous.graph) == before["graph"]


_INDEXES_AND_KEYS = """
    SELECT 'index', c.relname, pg_get_indexdef(c.oid)
    FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid JOIN pg_class t ON t.oid = i.indrelid
    JOIN pg_namespace n ON n.oid = t.relnamespace
    WHERE n.nspname = :schema AND t.relname LIKE 'kg%'
    UNION ALL
    SELECT 'foreign key', c.conname, pg_get_constraintdef(c.oid)
    FROM pg_constraint c JOIN pg_class t ON t.oid = c.conrelid
    JOIN pg_namespace n ON n.oid = t.relnamespace
    WHERE n.nspname = :schema AND c.contype = 'f' AND t.relname LIKE 'kg%'
"""


async def _indexes_and_keys(engine, schema: str) -> set[tuple[str, str, str]]:
    """Every index and foreign key of the kg tables, without the schema's name."""
    async with engine.connect() as connection:
        rows = (await connection.execute(text(_INDEXES_AND_KEYS), {"schema": schema})).all()
    return {(kind, name, definition.replace(f"{schema}.", "")) for kind, name, definition in rows}


async def test_a_converted_graph_has_exactly_the_indexes_and_keys_the_adapter_builds(written):
    """The same indexes and keys as a schema the adapter filled itself from the same data."""
    previous, _ = written
    await migration.migrate(previous.context())
    # The conversion is frozen; the index added to the adapter since comes from its own entry.
    await postgres_graph_edge_object_ids.migrate(previous.context())
    # One connection reads both schemas: an index definition names functions through
    # the reading connection's search path.
    admin = create_async_engine(_url())
    converted = await _indexes_and_keys(admin, previous.schema)

    own_schema = f"conv_{uuid4().hex[:12]}"
    async with admin.begin() as connection:
        await connection.execute(text(f'CREATE SCHEMA "{own_schema}"'))
    own_graph = PostgresDemoAdapter(_url(), schema=own_schema)
    own_vectors = PGVectorAdapter(_url(), None, _Embeddings(), schema=own_schema)
    try:
        await _write(own_graph, own_vectors)
        assert converted == await _indexes_and_keys(admin, own_schema)
    finally:
        await own_graph.close()
        await own_vectors.close()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA "{own_schema}" CASCADE'))
        await admin.dispose()
