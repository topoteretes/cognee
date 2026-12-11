"""A node's nearest neighbours, read by one statement that joins the Postgres graph's
edges to the pgvector tables of the same database (``PostgresDemoAdapter.nearest_neighbors``,
fed by ``PGVectorAdapter.scoring_tables``).

Runs the real adapters against a running Postgres with pgvector (default:
cognee:cognee@localhost:5432/cognee_db) and skips if it is unreachable. Each test has its
own schemas, dropped afterwards: the graph and the vectors in two schemas of the database,
or pinned to one.
"""

import os
import uuid

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import create_async_engine

from cognee.infrastructure.databases.postgres import (
    create_pg_schema_if_not_exists,
    drop_pg_schema_if_exists,
)

QUESTION = [1.0, 0, 0, 0, 0, 0, 0, 0]
NEAREST = [1.0, 0, 0, 0, 0, 0, 0, 0]
SECOND = [1.0, 1.0, 0, 0, 0, 0, 0, 0]
THIRD = [1.0, 2.0, 0, 0, 0, 0, 0, 0]
LAST = [0, 1.0, 0, 0, 0, 0, 0, 0]


def _db() -> dict:
    return {
        "host": os.environ.get("DB_HOST", "localhost"),
        "port": os.environ.get("DB_PORT", "5432"),
        "username": os.environ.get("DB_USERNAME", "cognee"),
        "password": os.environ.get("DB_PASSWORD", "cognee"),
        "name": os.environ.get("DB_NAME", "cognee_db"),
    }


def _base_url() -> str:
    d = _db()
    return (
        f"postgresql+asyncpg://{d['username']}:{d['password']}@{d['host']}:{d['port']}/{d['name']}"
    )


class FakeEmbeddingEngine:
    """Offline embedder: the tests write their own vectors, this only gives their size."""

    def __init__(self, dim: int = 8):
        self.dim = dim

    async def embed_text(self, texts):
        return [[0.0] * self.dim for _ in texts]

    def get_vector_size(self) -> int:
        return self.dim

    def get_batch_size(self) -> int:
        return 100


async def _postgres_reachable() -> bool:
    engine = create_async_engine(_base_url())
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except (OSError, SQLAlchemyError):
        return False
    finally:
        await engine.dispose()


@pytest.fixture(scope="session")
def event_loop():
    import asyncio

    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture(params=["two schemas", "one schema"])
async def stores(request):
    """A Postgres graph adapter and a pgvector adapter of one database: pinned to two
    schemas of it, or both to the same one."""
    if not await _postgres_reachable():
        pytest.skip("Postgres not reachable for the nearest-neighbours tests")
    from cognee.infrastructure.databases.graph.postgres_demo.adapter import PostgresDemoAdapter
    from cognee.infrastructure.databases.vector.pgvector.PGVectorAdapter import PGVectorAdapter

    d = _db()
    graph_schema = f"ds_{uuid.uuid4().hex}"
    vector_schema = graph_schema if request.param == "one schema" else f"ds_{uuid.uuid4().hex}"
    schemas = sorted({graph_schema, vector_schema})
    connection = {key: d[key] for key in ("host", "port", "username", "password")}
    for schema in schemas:
        await create_pg_schema_if_not_exists(
            d["name"], schema, with_vector_extension=True, **connection
        )
    graph = PostgresDemoAdapter(_base_url(), schema=graph_schema)
    vectors = PGVectorAdapter(_base_url(), "", FakeEmbeddingEngine(), schema=vector_schema)
    try:
        yield graph, vectors
    finally:
        await graph.close()
        await vectors.close()
        for schema in schemas:
            await drop_pg_schema_if_exists(d["name"], schema, **connection)


def _id() -> str:
    return str(uuid.uuid4())


async def _node(graph, vectors, vector, node_type="Entity", collection="Entity_name") -> str:
    """A graph node of ``node_type`` with ``vector`` stored for it in ``collection``."""
    node_id = _id()
    await graph.add_nodes([(node_id, {"name": node_id, "type": node_type})])
    await vectors.upsert_raw_vectors(
        collection, [{"id": node_id, "vector": vector, "payload": {"text": node_id}}]
    )
    return node_id


async def _hub(graph) -> str:
    hub = _id()
    await graph.add_nodes([(hub, {"name": "hub", "type": "Entity"})])
    return hub


async def _tables_by_type(vectors, collections_by_type: dict[str, str]) -> dict:
    tables = await vectors.scoring_tables(sorted(set(collections_by_type.values())), QUESTION)
    return {
        type_name: tables[collection]
        for type_name, collection in collections_by_type.items()
        if collection in tables
    }


ENTITIES = {"Entity": "Entity_name"}


@pytest.mark.asyncio
async def test_a_node_s_neighbours_come_back_nearest_first_and_cut_to_the_limit(stores):
    graph, vectors = stores
    hub = await _hub(graph)
    last = await _node(graph, vectors, LAST)
    second = await _node(graph, vectors, SECOND)
    nearest = await _node(graph, vectors, NEAREST)
    # Nearer the question than any neighbour, but not connected to the node.
    stranger = await _node(graph, vectors, NEAREST)
    await graph.add_edges([(other, hub, "works_with", {}) for other in (last, second, nearest)])
    tables = await _tables_by_type(vectors, ENTITIES)

    assert await graph.nearest_neighbors([hub], tables, 10) == [nearest, second, last]
    assert await graph.nearest_neighbors([hub], tables, 2) == [nearest, second]
    assert stranger not in await graph.nearest_neighbors([hub], tables, 10)


@pytest.mark.asyncio
async def test_neighbours_over_incoming_and_over_outgoing_edges_are_both_found(stores):
    graph, vectors = stores
    hub = await _hub(graph)
    incoming = await _node(graph, vectors, NEAREST)
    outgoing = await _node(graph, vectors, SECOND)
    await graph.add_edges([(incoming, hub, "works_with", {}), (hub, outgoing, "works_with", {})])

    found = await graph.nearest_neighbors([hub], await _tables_by_type(vectors, ENTITIES), 10)

    assert found == [incoming, outgoing]


@pytest.mark.asyncio
async def test_a_neighbour_joined_by_several_edges_takes_one_place_of_the_limit(stores):
    graph, vectors = stores
    hub = await _hub(graph)
    nearest = await _node(graph, vectors, NEAREST)
    second = await _node(graph, vectors, SECOND)
    last = await _node(graph, vectors, LAST)
    await graph.add_edges(
        [
            (nearest, hub, "works_with", {}),
            (nearest, hub, "founded", {}),
            (hub, nearest, "employs", {}),
            (second, hub, "works_with", {}),
            (last, hub, "works_with", {}),
        ]
    )
    tables = await _tables_by_type(vectors, ENTITIES)

    assert await graph.nearest_neighbors([hub], tables, 2) == [nearest, second]
    assert await graph.nearest_neighbors([hub], tables, 10) == [nearest, second, last]


@pytest.mark.asyncio
async def test_a_neighbour_of_another_type_with_an_id_that_is_no_uuid_is_left_out(stores):
    graph, vectors = stores
    hub = await _hub(graph)
    near = await _node(graph, vectors, NEAREST)
    await graph.add_nodes([("not-a-uuid", {"name": "a date", "type": "Timestamp"})])
    await graph.add_edges([(near, hub, "works_with", {}), (hub, "not-a-uuid", "at", {})])

    found = await graph.nearest_neighbors([hub], await _tables_by_type(vectors, ENTITIES), 10)

    assert found == [near]


@pytest.mark.asyncio
async def test_two_node_types_are_ranked_together_and_each_cut_to_the_limit(stores):
    graph, vectors = stores
    hub = await _hub(graph)
    entity_second = await _node(graph, vectors, SECOND)
    chunk_nearest = await _node(graph, vectors, NEAREST, "DocumentChunk", "DocumentChunk_text")
    chunk_last = await _node(graph, vectors, LAST, "DocumentChunk", "DocumentChunk_text")
    entity_third = await _node(graph, vectors, THIRD)
    await graph.add_edges(
        [
            (other, hub, "mentions", {})
            for other in (entity_second, chunk_nearest, chunk_last, entity_third)
        ]
    )
    tables = await _tables_by_type(
        vectors, {"Entity": "Entity_name", "DocumentChunk": "DocumentChunk_text"}
    )

    assert await graph.nearest_neighbors([hub], tables, 10) == [
        chunk_nearest,
        entity_second,
        entity_third,
        chunk_last,
    ]
    # The limit is per type: the nearest chunk and the nearest entity.
    assert await graph.nearest_neighbors([hub], tables, 1) == [chunk_nearest, entity_second]
    assert await graph.nearest_neighbors([hub], tables, 2) == [
        chunk_nearest,
        entity_second,
        entity_third,
        chunk_last,
    ]


@pytest.mark.asyncio
async def test_a_collection_that_does_not_exist_is_left_out(stores):
    graph, vectors = stores
    hub = await _hub(graph)
    near = await _node(graph, vectors, NEAREST)
    await graph.add_edges([(near, hub, "works_with", {})])
    collections = {"Entity": "Entity_name", "DocumentChunk": "DocumentChunk_text"}

    tables = await _tables_by_type(vectors, collections)

    assert set(tables) == {"Entity"}
    assert await graph.nearest_neighbors([hub], tables, 10) == [near]


@pytest.mark.asyncio
async def test_no_collection_no_known_type_and_no_node_give_nothing(stores):
    graph, vectors = stores
    hub = await _hub(graph)

    # No collection exists yet.
    assert await _tables_by_type(vectors, ENTITIES) == {}
    assert await graph.nearest_neighbors([hub], {}, 10) == []

    near = await _node(graph, vectors, NEAREST)
    await graph.add_edges([(near, hub, "works_with", {})])
    tables = await _tables_by_type(vectors, ENTITIES)

    assert await graph.nearest_neighbors([], tables, 10) == []
    # The graph holds no node of this type.
    assert await graph.nearest_neighbors([hub], {"DltRow": tables["Entity"]}, 10) == []
    # A node the graph does not hold has no neighbours.
    assert await graph.nearest_neighbors([_id()], tables, 10) == []


@pytest.mark.asyncio
async def test_each_node_s_neighbours_follow_one_another_without_repeats(stores):
    graph, vectors = stores
    first_hub, second_hub = await _hub(graph), await _hub(graph)
    shared = await _node(graph, vectors, NEAREST)
    of_first = await _node(graph, vectors, SECOND)
    of_second = await _node(graph, vectors, LAST)
    await graph.add_edges(
        [
            (shared, first_hub, "works_with", {}),
            (of_first, first_hub, "works_with", {}),
            (shared, second_hub, "works_with", {}),
            (of_second, second_hub, "works_with", {}),
        ]
    )

    found = await graph.nearest_neighbors(
        [first_hub, second_hub], await _tables_by_type(vectors, ENTITIES), 10
    )

    assert found == [shared, of_first, of_second]


@pytest.mark.asyncio
async def test_the_unified_engine_reads_the_neighbours_of_a_postgres_pair(stores):
    from cognee.infrastructure.databases.unified import EngineCapability, UnifiedStoreEngine
    from cognee.infrastructure.databases.unified.get_unified_engine import _same_postgres_database

    graph, vectors = stores
    hub = await _hub(graph)
    near = await _node(graph, vectors, NEAREST)
    far = await _node(graph, vectors, LAST)
    await graph.add_edges([(near, hub, "works_with", {}), (far, hub, "works_with", {})])
    assert _same_postgres_database(graph, vectors)
    unified = UnifiedStoreEngine(
        graph,
        vectors,
        EngineCapability.GRAPH | EngineCapability.VECTOR | EngineCapability.HYBRID_SEARCH,
    )

    found = await unified.nearest_neighbors(
        [hub], QUESTION, {"Entity": "Entity_name", "DltRow": "DltRow_text"}, 1
    )

    assert found == [near]


@pytest.mark.asyncio
async def test_a_hub_s_chunk_mentions_do_not_take_the_places_of_its_relations(stores):
    """Every chunk that mentions a hub is near a question about it, and their mentions
    carry one text, shown once. They must not fill the places of the hub's neighbours:
    the relation that answers the question is to an entity farther away than any of them."""
    from types import SimpleNamespace

    from cognee.infrastructure.databases.unified import EngineCapability, UnifiedStoreEngine
    from cognee.modules.retrieval.hybrid.entities import HUB_RELATIONS, build_entities

    graph, vectors = stores
    hub, founder = _id(), _id()
    chunks = [_id() for _ in range(30)]
    others = [_id() for _ in range(HUB_RELATIONS)]
    await graph.add_nodes(
        [(hub, {"name": "Hub", "type": "Entity"}), (founder, {"name": "Alice", "type": "Entity"})]
        + [(chunk, {"name": "", "type": "DocumentChunk"}) for chunk in chunks]
        + [
            (other, {"name": f"other {index}", "type": "Entity"})
            for index, other in enumerate(others)
        ]
    )
    await vectors.upsert_raw_vectors(
        "DocumentChunk_text",
        [
            {
                "id": chunk,
                "vector": [1.0, 0.001 * index, 0, 0, 0, 0, 0, 0],
                "payload": {"text": "c"},
            }
            for index, chunk in enumerate(chunks)
        ],
    )
    await vectors.upsert_raw_vectors(
        "Entity_name",
        [
            {"id": hub, "vector": NEAREST, "payload": {"text": "Hub"}},
            {"id": founder, "vector": [1.0, 0.5, 0, 0, 0, 0, 0, 0], "payload": {"text": "Alice"}},
        ]
        + [
            {
                "id": other,
                "vector": [0.001 * index, 1.0, 0, 0, 0, 0, 0, 0],
                "payload": {"text": "o"},
            }
            for index, other in enumerate(others)
        ],
    )
    mention = {"edge_text": "Document chunk mentions hub: A company."}
    await graph.add_edges(
        [(chunk, hub, "contains", mention) for chunk in chunks]
        + [(founder, hub, "founded", {"edge_text": "Alice founded Hub."})]
        + [(other, hub, "works_at", {"edge_text": "Someone works at Hub."}) for other in others]
    )
    unified = UnifiedStoreEngine(
        graph,
        vectors,
        EngineCapability.GRAPH | EngineCapability.VECTOR | EngineCapability.HYBRID_SEARCH,
    )

    entities, _facts = await build_entities(
        graph,
        [SimpleNamespace(id=hub, score=0.0, payload={"id": hub, "name": "Hub", "type": "Entity"})],
        max_edges_per_entity=5,
        vector_engine=vectors,
        query="Who founded Hub?",
        query_vector=QUESTION,
        facts_reach=10,
        unified_engine=unified,
    )

    bullets = [edge["text"] for edge in entities[0]["edges"]]
    assert "Alice founded Hub." in bullets
    assert bullets.count("Document chunk mentions hub: A company.") == 1
