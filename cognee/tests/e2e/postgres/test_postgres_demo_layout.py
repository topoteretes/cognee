"""The Postgres graph adapter's ``kg_*`` layout against a live Postgres.

The graph contract tests (``tests/integration/infrastructure/graph``) cover what every
graph adapter must do; these cover what is particular to this layout: what a write
rewrites and what it leaves alone, a write's source refs in its transaction, the
schema set-up, the refusal of the previous layout, the per-dataset schema, and that
the graph tables hold no vectors.

Requires a running Postgres (the ``DB_*`` settings). Each test works in a schema of
its own, dropped afterwards.
"""

import logging
import os
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncSession

from cognee.infrastructure.databases.exceptions import PostgresGraphPreviousLayoutError
from cognee.infrastructure.databases.graph.postgres_demo.adapter import PostgresDemoAdapter
from cognee.infrastructure.databases.provenance import (
    EdgeIdentity,
    make_chunk_source_ref_key,
    make_source_ref_key,
)
from cognee.infrastructure.engine import DataPoint
from cognee.modules.chunking.models import DocumentChunk
from cognee.modules.data.processing.document_types import TextDocument
from cognee.modules.engine.models import Entity, EntityType
from cognee.modules.graph.utils import get_graph_from_model
from cognee.modules.graph.utils.prepare_edges_for_storage import ensure_default_edge_properties
from cognee.tests.utils.assert_bounded_neighborhood_contract import (
    assert_bounded_neighborhood_contract,
)

pytestmark = pytest.mark.asyncio


def _url() -> str:
    username = os.environ.get("DB_USERNAME", "cognee")
    password = os.environ.get("DB_PASSWORD", "cognee")
    host = os.environ.get("DB_HOST", "localhost")
    port = os.environ.get("DB_PORT", "5432")
    database = os.environ.get("DB_NAME", "cognee_db")
    return f"postgresql+asyncpg://{username}:{password}@{host}:{port}/{database}"


async def _store(schema: str) -> PostgresDemoAdapter:
    store = PostgresDemoAdapter(_url(), schema=schema)
    async with store.engine.begin() as connection:
        await connection.execute(text(f"CREATE SCHEMA IF NOT EXISTS {schema}"))
    return store


@pytest_asyncio.fixture
async def schemas():
    created: list[tuple[PostgresDemoAdapter, str]] = []

    async def make() -> PostgresDemoAdapter:
        schema = f"graph_test_{uuid4().hex[:10]}"
        store = await _store(schema)
        created.append((store, schema))
        return store

    yield make
    for store, schema in created:
        async with store.engine.begin() as connection:
            await connection.execute(text(f"DROP SCHEMA IF EXISTS {schema} CASCADE"))
        await store.close()


@pytest_asyncio.fixture
async def store(schemas):
    return await schemas()


async def _scalar(store, statement: str, **params):
    async with store.engine.connect() as connection:
        return (await connection.execute(text(statement), params)).scalar()


async def _row_version(store, uid) -> str:
    """The node row's xmin: it changes whenever the row is written."""
    return await _scalar(store, "SELECT xmin::text FROM kg_node WHERE uid = :uid", uid=str(uid))


_DOCUMENT = TextDocument(name="doc", raw_data_location="x", external_metadata=None, mime_type="t")


def _chunk(chunk_text: str, index: int = 0) -> DocumentChunk:
    """A chunk alone: its document edge is not followed by these writes."""
    return DocumentChunk(
        text=chunk_text, chunk_size=1, chunk_index=index, cut_type="x", is_part_of=_DOCUMENT
    )


async def _graph():
    document = TextDocument(
        name="doc.txt", raw_data_location="x", external_metadata=None, mime_type="t"
    )
    person = EntityType(name="person", description="a person")
    ada = Entity(name="Ada", description="mathematician", is_a=person)
    chunk = DocumentChunk(
        text="Ada wrote programs.",
        chunk_size=3,
        chunk_index=0,
        cut_type="x",
        is_part_of=document,
        contains=[ada],
    )
    nodes, edges = await get_graph_from_model(
        chunk, added_nodes={}, added_edges={}, visited_properties={}
    )
    return nodes, ensure_default_edge_properties(edges, nodes=nodes), ada


async def test_a_second_set_up_runs_no_ddl_and_takes_no_lock(store):
    await store.initialize()
    second = PostgresDemoAdapter(_url(), schema=store.schema)
    statements = []

    def capture(_conn, _cursor, statement, _parameters, _context, _many):
        statements.append(statement)

    event.listen(second.engine.sync_engine, "before_cursor_execute", capture)
    try:
        await second.initialize()
    finally:
        event.remove(second.engine.sync_engine, "before_cursor_execute", capture)
        await second.close()
    assert statements and not any(
        word in statement.upper()
        for statement in statements
        for word in ("CREATE", "LOCK", "ADVISORY", "ALTER")
    )


async def test_a_dataset_schema_that_does_not_exist_is_refused():
    store = PostgresDemoAdapter(_url(), schema=f"missing_{uuid4().hex[:8]}")
    try:
        with pytest.raises(RuntimeError, match="does not exist"):
            await store.is_empty()
    finally:
        await store.close()


async def test_the_previous_layout_is_refused(store):
    """A schema that held ``graph_node`` before this adapter first opened it."""
    async with store.engine.begin() as connection:
        await connection.execute(text("CREATE TABLE graph_node (id text PRIMARY KEY)"))
    with pytest.raises(PostgresGraphPreviousLayoutError):
        await store.get_graph_data()
    with pytest.raises(PostgresGraphPreviousLayoutError):
        await store.add_nodes([Entity(name="Ada", description="d")])


async def test_previous_tables_created_after_the_current_layout_do_not_stop_the_graph(
    store, caplog
):
    """A process of an older release opens the dataset and creates its tables again."""
    await store.add_nodes([Entity(name="Ada", description="d")])
    async with store.engine.begin() as connection:
        await connection.execute(text("CREATE TABLE graph_node (id text PRIMARY KEY)"))
    fresh = PostgresDemoAdapter(_url(), schema=store.schema)
    try:
        with caplog.at_level(logging.WARNING):
            nodes, _ = await fresh.get_graph_data()
        assert [properties["name"] for _, properties in nodes] == ["Ada"]
        assert "older cognee release" in caplog.text
        await fresh.add_nodes([Entity(name="Alan", description="d")])
        assert len((await fresh.get_graph_data())[0]) == 2
    finally:
        await fresh.close()


async def test_a_write_stores_each_row_with_its_own_source_ref_in_its_transaction(store):
    nodes, edges, _ = await _graph()
    dataset, document = uuid4(), uuid4()
    document_key = make_source_ref_key(dataset, document)
    chunk_key = make_chunk_source_ref_key(dataset, document, uuid4())
    document_ids = [str(node.id) for node in nodes if type(node).__name__ == "TextDocument"]
    owners = {
        str(node.id): document_key if str(node.id) in document_ids else chunk_key for node in nodes
    }
    await store.add_nodes(nodes, source_ref_key=owners, pipeline_run_id=str(uuid4()))
    await store.add_edges(
        edges, source_ref_key={(str(e[0]), str(e[1]), str(e[2])): chunk_key for e in edges}
    )

    assert await store.find_nodes_by_source_ref(document_key) == document_ids
    assert sorted(await store.find_nodes_by_source_ref(chunk_key)) == sorted(
        node_id for node_id, key in owners.items() if key == chunk_key
    )
    assert set(await store.find_edges_by_source_ref(chunk_key)) == {
        EdgeIdentity(str(e[0]), str(e[1]), str(e[2])) for e in edges
    }
    with pytest.raises(ValueError, match="No source ref key"):
        await store.add_nodes(nodes, source_ref_key={str(nodes[0].id): chunk_key})


async def test_a_failed_ref_write_leaves_no_node_without_its_owner(store, monkeypatch):
    nodes, _, _ = await _graph()

    async def fail(*_args, **_kwargs):
        raise RuntimeError("the source ref write failed")

    monkeypatch.setattr(store, "_attach_refs", fail)
    with pytest.raises(RuntimeError, match="source ref write failed"):
        await store.add_nodes(nodes, source_ref_key=make_source_ref_key(uuid4(), uuid4()))
    assert await store.is_empty()
    assert await _scalar(store, "SELECT count(*) FROM kg_node_type") == 0


async def test_a_node_write_takes_the_graph_write_lock_once(store):
    nodes, _, _ = await _graph()
    await store.initialize()
    statements = []

    def capture(_conn, _cursor, statement, _parameters, _context, _many):
        statements.append(statement)

    event.listen(store.engine.sync_engine, "before_cursor_execute", capture)
    try:
        await store.add_nodes(nodes)
    finally:
        event.remove(store.engine.sync_engine, "before_cursor_execute", capture)
    assert sum("pg_advisory_xact_lock" in statement for statement in statements) == 1


async def test_a_shared_entity_keeps_its_first_description_unless_replaced(store):
    first = Entity(name="Ada", description="first words")
    await store.add_nodes([first])
    version = await _row_version(store, first.id)

    await store.add_nodes([Entity(name="Ada", description="other words")])
    assert (await store.get_node(str(first.id)))["description"] == "first words"
    assert await _row_version(store, first.id) == version

    # An entity seen with no relations and with an empty list is the same node.
    await store.add_nodes([Entity(name="Ada", description="first words", relations=[])])
    assert await _row_version(store, first.id) == version

    await store.add_nodes([Entity(name="Ada", description="merged words")], replace=True)
    assert (await store.get_node(str(first.id)))["description"] == "merged words"


async def test_an_empty_stored_description_takes_a_real_one(store):
    entity = Entity(name="Ada", description="")
    await store.add_nodes([entity])
    await store.add_nodes([Entity(name="Ada", description="mathematician")])
    assert (await store.get_node(str(entity.id)))["description"] == "mathematician"


async def test_write_times_and_stamps_are_read_back_and_kept_from_the_first_write(store):
    entity = Entity(
        name="Ada",
        description="d",
        source_pipeline="cognify_pipeline",
        source_task="extract_graph",
        source_user="user-1",
        source_node_set="notes",
        source_content_hash="hash-1",
    )
    await store.add_nodes([entity])
    again = entity.model_copy(
        update={"source_task": "other_task", "created_at": entity.created_at + 5}
    )
    await store.add_nodes([again])

    node = await store.get_node(str(entity.id))
    assert node["created_at"] == entity.created_at
    assert node["updated_at"] == entity.updated_at
    assert (
        node["source_pipeline"],
        node["source_task"],
        node["source_user"],
        node["source_node_set"],
        node["source_content_hash"],
    ) == ("cognify_pipeline", "extract_graph", "user-1", "notes", "hash-1")
    assert await _scalar(store, "SELECT count(*) FROM kg_stamp") == 1


async def test_string_node_set_tags_survive_and_can_be_removed(store):
    tagged = Entity(name="Ada", description="d", belongs_to_set=["people", "team"])
    other = Entity(name="Bob", description="d", belongs_to_set=["people"])
    await store.add_nodes([tagged, other])
    assert (await store.get_node(str(tagged.id)))["belongs_to_set"] == ["people", "team"]

    await store.remove_belongs_to_set_tags(["people"], [str(tagged.id)])
    assert (await store.get_node(str(tagged.id)))["belongs_to_set"] == ["team"]
    assert (await store.get_node(str(other.id)))["belongs_to_set"] == ["people"]


class _TaggedByDefault(DataPoint):
    name: str
    belongs_to_set: list[str] = ["retired", "keep"]
    metadata: dict = {"index_fields": ["name"]}


async def test_node_set_tags_that_are_the_class_default_can_be_removed(store):
    """A value equal to the class default is not kept with the node, so the tags are
    read from the class, and the tags left are written to the node."""
    by_default = _TaggedByDefault(name="by default")
    untouched = _TaggedByDefault(name="untouched")
    await store.add_nodes([by_default, untouched])
    assert await _scalar(store, "SELECT count(*) FROM kg_node WHERE props ? 'belongs_to_set'") == 0

    await store.remove_belongs_to_set_tags(["retired"], [str(by_default.id)])

    assert (await store.get_node(str(by_default.id)))["belongs_to_set"] == ["keep"]
    assert (await store.get_node(str(untouched.id)))["belongs_to_set"] == ["retired", "keep"]


def _thing_with_a_colour():
    class Thing(DataPoint):
        name: str
        colour: str = "red"
        metadata: dict = {"index_fields": ["name"]}

    return Thing


def _thing_with_a_size():
    class Thing(DataPoint):  # the same class name, written with other fields
        name: str
        size: int = 3
        metadata: dict = {"index_fields": ["name"]}

    return Thing


async def test_a_node_is_read_back_with_the_fields_it_was_written_with(store):
    """A value equal to the class default is rebuilt on read, so a node's class row
    must default only fields the node has. A class name written with other fields (a
    changed class, a plain pair) must not get the defaults of the first one."""
    first = _thing_with_a_colour()(name="first")
    rewritten = _thing_with_a_colour()(name="rewritten")
    await store.add_nodes([first, rewritten])

    second = _thing_with_a_size()(name="second")
    again = _thing_with_a_size()(id=rewritten.id, name="rewritten")
    plain = ("plain-thing", {"name": "plain", "type": "Thing"})
    await store.add_nodes([second, again, plain])

    assert (await store.get_node(str(first.id)))["colour"] == "red"
    for written in (second, again):
        read = await store.get_node(str(written.id))
        assert "colour" not in read and read["size"] == 3
    assert await store.get_node("plain-thing") == {
        "id": "plain-thing",
        "name": "plain",
        "type": "Thing",
    }
    # Every one of them is still a ``Thing`` to a read by class.
    assert sorted(
        await store.get_node_ids_by_property(
            ["Thing"], "name", ["first", "rewritten", "second", "plain"]
        )
    ) == sorted([str(first.id), str(rewritten.id), str(second.id), "plain-thing"])
    assert await _scalar(store, "SELECT count(*) FROM kg_node_type WHERE name = 'Thing'") == 3


async def test_a_class_written_again_takes_no_new_class_row(store):
    for name in ("one", "two"):
        await store.add_nodes([_thing_with_a_colour()(name=name, colour="blue")])
        await store.add_nodes([("plain-" + name, {"name": name, "type": "Thing"})])
    assert await _scalar(store, "SELECT count(*) FROM kg_node_type WHERE name = 'Thing'") == 2


async def test_update_node_keeps_a_node_under_its_class_row(store):
    thing = _thing_with_a_colour()(name="thing")
    await store.add_nodes([thing])

    assert await store.update_node(str(thing.id), {"note": "added"})

    read = await store.get_node(str(thing.id))
    assert (read["colour"], read["note"]) == ("red", "added")
    assert await _scalar(store, "SELECT count(*) FROM kg_node_type WHERE name = 'Thing'") == 1


class _Coded(DataPoint):
    name: str
    code: int
    metadata: dict = {"index_fields": ["code"]}


async def test_a_property_is_found_wherever_the_write_put_it(store):
    """Property lookup reads what a node reads back as: a text field that is not a
    string stays with the properties, and the write times and the source stamps are
    kept in columns of their own."""
    entity = Entity(name="Ada", description="d", source_task="extract_graph", source_user="user-1")
    unstamped = Entity(name="Bob", description="d")
    coded = _Coded(name="Ada", code=42)
    await store.add_nodes([entity, unstamped, coded])

    async def found(types, name, values):
        return sorted(await store.get_node_ids_by_property(types, name, values))

    assert await found(["_Coded"], "code", [42]) == [str(coded.id)]
    assert await found(["Entity"], "source_task", ["extract_graph"]) == [str(entity.id)]
    assert await found(["Entity"], "source_user", ["user-1"]) == [str(entity.id)]
    assert await found(["Entity"], "source_task", ["another_task"]) == []
    assert await found(["Entity"], "created_at", [entity.created_at]) == sorted(
        str(node.id) for node in (entity, unstamped) if node.created_at == entity.created_at
    )
    assert await found(["Entity"], "name", ["Bob"]) == [str(unstamped.id)]


async def test_a_chunk_index_moves_without_a_rewrite_of_anything_else(store):
    chunk = _chunk("t")
    await store.add_nodes([chunk])
    await store.update_chunk_index({str(chunk.id): 3})
    node = await store.get_node(str(chunk.id))
    assert (node["chunk_index"], node["text"]) == (3, "t")


async def test_update_node_merges_values(store):
    entity = Entity(name="Ada", description="d")
    await store.add_nodes([entity])
    assert await store.update_node(str(entity.id), {"preference": "tea"}) is True
    node = await store.get_node(str(entity.id))
    assert (node["preference"], node["description"]) == ("tea", "d")
    assert await store.update_node(str(uuid4()), {"preference": "tea"}) is False


async def test_nodes_with_ids_that_are_not_uuids(store):
    """Any text is a node id, as on every graph adapter: written, read, looked up,
    given source refs and deleted like any other."""
    dataset, document = uuid4(), uuid4()
    key = make_source_ref_key(dataset, document)
    await store.add_node("model:Person", {"name": "Person", "type": "ModelClass"})
    await store.add_nodes(
        [("field:name", {"name": "name", "type": "ModelField"})], source_ref_key=key
    )
    await store.add_edges([("model:Person", "field:name", "has_field", {})], source_ref_key=key)

    assert (await store.get_node("model:Person"))["name"] == "Person"
    assert await store.has_node("field:name")
    assert await store.has_edge("model:Person", "field:name", "has_field")
    assert [node["id"] for node in await store.get_neighbors("model:Person")] == ["field:name"]
    assert await store.get_node_ids_by_property(["ModelField"], "name", ["name"]) == ["field:name"]
    assert await store.find_nodes_by_source_ref(key) == ["field:name"]
    assert await store.find_edges_by_source_ref(key) == [
        EdgeIdentity("model:Person", "field:name", "has_field")
    ]
    assert list(await store.get_node_delete_data(["field:name"])) == ["field:name"]

    await store.remove_node_source_refs(["field:name"], [key])
    assert await store.find_nodes_by_source_ref(key) == []
    await store.delete_nodes(["model:Person", "field:name"])
    assert await store.is_empty()
    assert await _scalar(store, "SELECT count(*) FROM kg_source") == 0


async def test_edges_are_found_by_their_ends_and_name(store):
    alice, acme = Entity(name="alice", description="d"), Entity(name="acme", description="d")
    await store.add_nodes([alice, acme])
    await store.add_edges([(str(alice.id), str(acme.id), "works_at", {})])

    assert await store.has_edge(str(alice.id), str(acme.id), "works_at") is True
    assert await store.has_edge(str(acme.id), str(alice.id), "works_at") is False
    assert await store.has_edges(
        [(str(alice.id), str(acme.id), "works_at"), (str(alice.id), str(acme.id), "knows")]
    ) == [(str(alice.id), str(acme.id), "works_at")]


async def test_a_source_row_goes_with_its_last_ref(store):
    entity, other = Entity(name="Ada", description="d"), Entity(name="Bob", description="d")
    dataset = uuid4()
    first, second = make_source_ref_key(dataset, uuid4()), make_source_ref_key(dataset, uuid4())
    await store.add_nodes([entity, other], source_ref_key=first)
    await store.attach_node_source_refs([str(entity.id)], [second])
    await store.add_edges([(str(entity.id), str(other.id), "knows", {})], source_ref_key=second)

    await store.remove_node_source_refs([str(entity.id)], [second])
    assert await _scalar(store, "SELECT count(*) FROM kg_source") == 2  # the edge still has it
    await store.remove_edge_source_refs(
        [EdgeIdentity(str(entity.id), str(other.id), "knows")], [second]
    )
    assert await _scalar(store, "SELECT count(*) FROM kg_source") == 1
    await store.delete_nodes([str(entity.id), str(other.id)])
    assert await _scalar(store, "SELECT count(*) FROM kg_source") == 0


async def test_a_forgotten_document_takes_the_runs_and_stamps_nothing_else_uses(store):
    """Forgetting removes the refs of a document and the nodes left without one; the run
    and stamp rows only they used go too, those still used stay."""
    dataset = uuid4()
    kept_key, forgotten_key = (
        make_source_ref_key(dataset, uuid4()),
        make_source_ref_key(dataset, uuid4()),
    )
    kept_run, forgotten_run = str(uuid4()), str(uuid4())
    shared = Entity(name="Acme", description="d", source_content_hash="kept")
    kept = Entity(name="Ada", description="d", source_content_hash="kept")
    forgotten = Entity(name="Bob", description="d", source_content_hash="forgotten")
    await store.add_nodes([shared, kept], source_ref_key=kept_key, pipeline_run_id=kept_run)
    await store.add_nodes([forgotten], source_ref_key=forgotten_key, pipeline_run_id=forgotten_run)
    await store.attach_node_source_refs([str(shared.id)], [forgotten_key], forgotten_run)
    await store.add_edges(
        [(str(forgotten.id), str(shared.id), "knows", {})],
        source_ref_key=forgotten_key,
        pipeline_run_id=forgotten_run,
    )
    assert await _scalar(store, "SELECT count(*) FROM kg_run") == 2
    assert await _scalar(store, "SELECT count(*) FROM kg_stamp") == 2

    # What a forget of the second document does: its refs go, then its own node.
    await store.remove_node_source_refs([str(shared.id)], [forgotten_key])
    assert await _scalar(store, "SELECT count(*) FROM kg_run") == 2  # the node still has it
    await store.delete_nodes([str(forgotten.id)])

    assert await _scalar(store, "SELECT count(*) FROM kg_run") == 1
    assert await _scalar(store, "SELECT count(*) FROM kg_stamp") == 1
    assert await _scalar(store, "SELECT count(*) FROM kg_source") == 1
    assert sorted(await store.find_nodes_by_source_ref(kept_key)) == sorted(
        [str(shared.id), str(kept.id)]
    )
    assert (await store.get_node(str(kept.id)))["source_content_hash"] == "kept"


async def test_a_read_takes_a_node_of_a_class_written_after_it_read_the_classes(store):
    """Reads take no lock: a node can be of a class another writer added since the
    session read the classes."""
    await store.add_nodes([Entity(name="Ada", description="d")])
    other = PostgresDemoAdapter(_url(), schema=store.schema)
    chunk = _chunk("written later")
    try:
        async with store._read_session() as session:
            await store._types(session)
            await other.add_nodes([chunk])
            records = await store._nodes_by_uid(session, [str(chunk.id)])
    finally:
        await other.close()
    assert records[str(chunk.id)].type.name == "DocumentChunk"


@pytest.mark.parametrize(
    "read", ["get_connections", "get_id_filtered_graph_data", "get_neighborhood"]
)
async def test_a_read_that_overlaps_a_delete_leaves_the_deleted_edge_out(store, monkeypatch, read):
    """A search runs while a document is forgotten. Reads take no lock and read an edge's
    ends after the edge, so a node can be deleted in between: the read must leave its
    edge out, not fail."""
    await store.add_nodes(
        [("left", {"name": "left", "type": "Thing"}), ("right", {"name": "right", "type": "Thing"})]
    )
    await store.add_edge("left", "right", "rel", {"edge_text": "left rel right"})
    other = PostgresDemoAdapter(_url(), schema=store.schema)
    execute = AsyncSession.execute
    deleted = False

    async def delete_after_the_edges_are_read(session, statement, *args, **kwargs):
        nonlocal deleted
        result = await execute(session, statement, *args, **kwargs)
        if not deleted and "FROM kg_edge e" in str(statement):
            deleted = True
            await other.delete_node("right")
        return result

    monkeypatch.setattr(AsyncSession, "execute", delete_after_the_edges_are_read)
    try:
        if read == "get_connections":
            assert await store.get_connections("left") == []
        elif read == "get_id_filtered_graph_data":
            nodes, edges = await store.get_id_filtered_graph_data(["left"])
            assert edges == []
        else:
            # Reads its nodes before its edges: the edge it returns has both ends.
            nodes, edges = await store.get_neighborhood(["left"], depth=1)
            returned = {node_id for node_id, _ in nodes}
            assert all(edge[0] in returned and edge[1] in returned for edge in edges)
    finally:
        await other.close()
    assert deleted


async def test_two_dataset_schemas_do_not_see_each_other(schemas):
    first, second = await schemas(), await schemas()
    await first.add_nodes([Entity(name="Ada", description="d")])
    assert await second.is_empty()
    assert not await first.is_empty()


async def test_an_adapter_outlives_its_schema_being_dropped_and_built_again(store):
    """A dataset emptied by its handler gets new tables, and so new class ids, while
    an adapter of the old tables can still be cached: it must not reuse old ids."""
    await store.add_nodes([_chunk("first"), Entity(name="Ada", description="d")])
    async with store.engine.begin() as connection:
        await connection.execute(text(f"DROP SCHEMA {store.schema} CASCADE"))
        await connection.execute(text(f"CREATE SCHEMA {store.schema}"))
    other = PostgresDemoAdapter(_url(), schema=store.schema)
    try:
        await other.add_nodes([Entity(name="Bob", description="d")])
    finally:
        await other.close()
    await store.add_nodes([_chunk("second")])
    assert await _scalar(store, "SELECT count(*) FROM kg_node") == 2
    written_as = (
        "SELECT t.name FROM kg_node n JOIN kg_node_type t ON t.id = n.type WHERE n.text = :t"
    )
    assert await _scalar(store, written_as, t="second") == "DocumentChunk"


async def test_the_bounded_neighbourhood_keeps_its_contract(store):
    hub = Entity(name="hub", description="d")
    leaves = [Entity(name=f"leaf {index}", description="d") for index in range(12)]
    await store.add_nodes([hub, *leaves])
    edges = [(str(hub.id), str(leaf.id), "links", {}) for leaf in leaves]
    await store.add_edges(edges)

    chunks = [
        chunk
        async for chunk in store.iter_bounded_neighborhood(
            [str(hub.id)], depth=2, max_nodes=8, chunk_size=3, property_keys=["description"]
        )
    ]
    members, identities = assert_bounded_neighborhood_contract(
        chunks, max_nodes=8, chunk_size=3, seed_ids=[str(hub.id)], graph_edges=edges
    )
    assert len(members) == 8
    assert all(
        set(node) <= {"name", "type", "description"} for nodes, _ in chunks for _, node in nodes
    )
    assert len(identities) == 7


async def test_the_graph_tables_hold_no_vectors(store):
    """Vectors belong to the vector store: no column of the graph's tables is a vector
    and no index is a vector index, also after a write of nodes with index fields."""
    nodes, edges, _ = await _graph()
    await store.add_nodes(nodes)
    await store.add_edges(edges)
    vector_columns = await _scalar(
        store,
        "SELECT count(*) FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid "
        "JOIN pg_namespace n ON n.oid = c.relnamespace JOIN pg_type t ON t.oid = a.atttypid "
        "WHERE n.nspname = :schema AND t.typname IN ('vector', 'halfvec', 'bit')",
        schema=store.schema,
    )
    vector_indexes = await _scalar(
        store,
        "SELECT count(*) FROM pg_indexes WHERE schemaname = :schema AND indexdef ILIKE '%hnsw%'",
        schema=store.schema,
    )
    tables = await _scalar(
        store,
        "SELECT array_agg(tablename::text ORDER BY tablename) FROM pg_tables "
        "WHERE schemaname = :schema",
        schema=store.schema,
    )
    assert (vector_columns, vector_indexes) == (0, 0)
    assert tables == [
        "kg_current_layout",
        "kg_edge",
        "kg_edge_ref",
        "kg_metadata",
        "kg_node",
        "kg_node_ref",
        "kg_node_type",
        "kg_run",
        "kg_source",
        "kg_stamp",
    ]
