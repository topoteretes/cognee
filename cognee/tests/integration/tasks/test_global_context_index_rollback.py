"""A global context index build that does not finish is rolled back.

A build that fails with its process alive leaves the index as it was. A build
whose process was killed is taken back by startup recovery, or by the next
build that fails on what it left.

Runs the real pipeline on the default stores (SQLite, Ladybug, LanceDB) with
backend access control on, so the routing rows are written too. Only the
embedding call is replaced: it returns a vector that depends on the text, so a
wrong or stale vector is visible, and it can be made to fail the way an
embedding provider does. No API key is used.
"""

import hashlib
import pathlib
from datetime import datetime, timedelta, timezone
from uuid import NAMESPACE_OID, uuid4, uuid5

import pytest
import pytest_asyncio

import cognee
from cognee.context_global_variables import (
    graph_db_config,
    set_database_global_context_variables,
    vector_db_config,
)
from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.infrastructure.databases.unified import get_unified_engine
from cognee.infrastructure.databases.vector.embeddings.EmbeddingEngine import EmbeddingResult
from cognee.infrastructure.databases.vector.embeddings.get_embedding_engine import (
    get_embedding_engine,
)
from cognee.memify_pipelines.global_context_index import global_context_index_pipeline
from cognee.modules.chunking.models.DocumentChunk import DocumentChunk
from cognee.modules.cognify.recovery import recover_stale_pipeline_runs_on_startup
from cognee.modules.data.methods import create_authorized_dataset, get_dataset_data
from cognee.modules.data.processing.document_types import TextDocument
from cognee.modules.engine.models import Entity, EntityType
from cognee.modules.engine.operations.setup import setup as engine_setup
from cognee.modules.improve.result import first_run_info
from cognee.modules.pipelines.models import PipelineRun, PipelineRunStatus
from cognee.modules.pipelines.models.PipelineRunInfo import PipelineRunCompleted
from cognee.modules.pipelines.run_ownership import pipeline_run_ownership
from cognee.modules.search.dataset_routing.store import (
    DATASET_ROUTE_COLLECTION,
    get_dataset_route_engine,
)
from cognee.modules.users.methods import create_user
from cognee.shared.pipeline_names import MEMIFY_PIPELINE_NAME
from cognee.tasks.memify.global_context_index.constants import GLOBAL_CONTEXT_SUMMARY_COLLECTION
from cognee.tasks.memify.global_context_index.rollback import IndexBuildRollback
from cognee.tasks.storage import add_data_points

DOCUMENTS = {
    "alpha.md": ("Bob works at Acme. Acme builds rockets.", ["Bob", "Acme", "Rocket"]),
    "beta.md": ("Cara leads Borealis. Borealis sells maps.", ["Cara", "Borealis", "Map"]),
    "gamma.md": ("Dan joined Acme. Dan draws maps.", ["Dan", "Acme", "Map"]),
}


class Embeddings:
    """The embedding call of the test: text-dependent vectors, or a provider that is down."""

    def __init__(self):
        self.down = False

    @staticmethod
    def vector(text: str, size: int) -> list[float]:
        values: list[float] = []
        counter = 0
        while len(values) < size:
            block = hashlib.sha256(f"{counter}:{text}".encode()).digest()
            values.extend(byte / 255.0 for byte in block)
            counter += 1
        return values[:size]


@pytest_asyncio.fixture
async def embeddings(request, tmp_path, monkeypatch):
    """The default stores in a directory of their own, with the test's embedding call."""
    pytest.importorskip("ladybug")
    pytest.importorskip("lancedb")

    monkeypatch.setenv("COGNEE_SKIP_CONNECTION_TEST", "true")
    monkeypatch.setenv("ENABLE_BACKEND_ACCESS_CONTROL", "true")
    monkeypatch.setenv("GRAPH_DATASET_DATABASE_HANDLER", "ladybug")
    monkeypatch.setenv("VECTOR_DATASET_DATABASE_HANDLER", "lancedb")
    # The embedding call is replaced below; this keeps a missed call off the network.
    monkeypatch.setenv("MOCK_EMBEDDING", "true")
    root = pathlib.Path(tmp_path) / request.node.name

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
    cognee.config.set_graph_db_config(
        {"graph_database_provider": "ladybug", "graph_dataset_database_handler": "ladybug"}
    )
    cognee.config.set_vector_db_config(
        {"vector_db_provider": "lancedb", "vector_dataset_database_handler": "lancedb"}
    )
    cognee.config.set_relational_db_config({"db_provider": "sqlite"})
    cognee.config.set_migration_db_config({"migration_db_provider": "sqlite"})
    cognee.config.system_root_directory(str(root / "system"))
    cognee.config.data_root_directory(str(root / "data"))
    cognee.config.set_vector_db_url(str(root / "system" / "databases" / "cognee.lancedb"))

    state = Embeddings()

    async def embed_text(self, text):
        if state.down:
            raise RuntimeError("embedding provider is down")
        return EmbeddingResult(
            [Embeddings.vector(item, self.get_vector_size()) for item in text], tokens=0
        )

    monkeypatch.setattr(type(get_embedding_engine()), "embed_text", embed_text)

    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)
    await engine_setup()

    yield state

    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)


async def _dataset_with_documents(*names: str):
    user = await create_user("index-rollback@cognee-test.dev", "password", is_verified=True)
    dataset = await create_authorized_dataset("index_rollback", user)
    for name in names:
        await _add_document(dataset, user, name)
    return user, dataset


async def _add_document(dataset, user, name: str) -> None:
    """Add a document and write one chunk naming its entities, as cognify stores them."""
    text, entity_names = DOCUMENTS[name]
    known = {row.id for row in await get_dataset_data(dataset.id)}
    await cognee.add(text, dataset_id=dataset.id, user=user)
    (row,) = [row for row in await get_dataset_data(dataset.id) if row.id not in known]

    thing = EntityType(id=uuid5(NAMESPACE_OID, "type:thing"), name="Thing", description="thing")
    chunk = DocumentChunk(
        id=uuid5(NAMESPACE_OID, f"chunk:{row.id}"),
        text=text,
        chunk_size=len(text.split()),
        chunk_index=0,
        cut_type="paragraph_end",
        is_part_of=TextDocument(
            id=row.id,
            name=name,
            raw_data_location=row.raw_data_location,
            external_metadata="",
            mime_type="text/plain",
        ),
        contains=[
            Entity(
                id=uuid5(NAMESPACE_OID, f"entity:{entity_name}"),
                name=entity_name,
                is_a=thing,
                description=entity_name,
            )
            for entity_name in entity_names
        ],
        document_id=str(row.id),
        document_name=name,
    )
    async with set_database_global_context_variables(dataset.id, dataset.owner_id):
        await add_data_points([chunk])


async def _build(user, dataset):
    return first_run_info(
        await global_context_index_pipeline(user=user, dataset=dataset.id, run_in_background=False)
    )


async def _index(dataset) -> dict[str, dict]:
    """The dataset's index as stored: per node its text, its vector row and its routing row."""
    async with set_database_global_context_variables(dataset.id, dataset.owner_id):
        unified = await get_unified_engine()
        nodes, _edges = await unified.graph.get_filtered_graph_data(
            attribute_filters=[{"type": ["GlobalContextSummary"]}]
        )
        texts = {str(node_id): properties["text"] for node_id, properties in nodes}
        vector_rows = await _rows(unified.vector, GLOBAL_CONTEXT_SUMMARY_COLLECTION, list(texts))
    route_rows = await _rows(
        await get_dataset_route_engine(), DATASET_ROUTE_COLLECTION, list(texts)
    )
    return {
        node_id: {
            "text": text,
            "vector_row": vector_rows.get(node_id),
            "route_row": route_rows.get(node_id),
        }
        for node_id, text in texts.items()
    }


async def _rows(vector_engine, collection: str, ids: list[str]) -> dict[str, tuple]:
    """Each stored row of ``ids`` as (text, vector), or nothing when the collection is absent."""
    if not ids or not await vector_engine.has_collection(collection):
        return {}
    rows = await vector_engine.retrieve(collection, ids, include_vector=True)
    return {str(row.id): (row.payload["text"], tuple(row.payload["vector"])) for row in rows}


def _assert_every_summary_is_embedded(index: dict[str, dict], size: int) -> None:
    """Every index node has a vector row and a routing row, both of its own text."""
    for node_id, stored in index.items():
        for row in (stored["vector_row"], stored["route_row"]):
            assert row is not None, f"{node_id} has no row"
            text, vector = row
            assert text == stored["text"]
            # The store keeps fewer bits than a float; another text's vector is far off.
            assert vector == pytest.approx(Embeddings.vector(text, size), abs=1e-3)


@pytest.mark.asyncio
async def test_a_failed_build_leaves_the_index_as_it_was(embeddings):
    user, dataset = await _dataset_with_documents("alpha.md", "beta.md")
    assert isinstance(await _build(user, dataset), PipelineRunCompleted)
    before = await _index(dataset)
    # The root and one bucket per document, each with its vector and routing row.
    assert len(before) == 3
    assert all(stored["vector_row"] and stored["route_row"] for stored in before.values())

    # A third document changes the root and alpha's bucket and adds a bucket,
    # and the build stops where it embeds them: after their nodes were written.
    await _add_document(dataset, user, "gamma.md")
    embeddings.down = True
    with pytest.raises(RuntimeError, match="embedding provider is down"):
        await _build(user, dataset)

    # Same nodes, same texts, and the very vectors and routing rows stored before.
    assert await _index(dataset) == before

    embeddings.down = False
    assert isinstance(await _build(user, dataset), PipelineRunCompleted)
    after = await _index(dataset)
    assert len(after) == 4
    _assert_every_summary_is_embedded(after, len(next(iter(before.values()))["vector_row"][1]))


@pytest.mark.asyncio
async def test_a_failed_first_build_leaves_no_index(embeddings):
    user, dataset = await _dataset_with_documents("alpha.md", "beta.md")

    embeddings.down = True
    with pytest.raises(RuntimeError, match="embedding provider is down"):
        await _build(user, dataset)

    # Every summary was new, so every one of them is removed again.
    assert await _index(dataset) == {}

    embeddings.down = False
    assert isinstance(await _build(user, dataset), PipelineRunCompleted)
    index = await _index(dataset)
    assert len(index) == 3
    _assert_every_summary_is_embedded(index, len(next(iter(index.values()))["vector_row"][1]))


async def _killed_build(user, dataset, embeddings, monkeypatch):
    """Leave the index as a build does whose process is killed where it embeds.

    The nodes are written, their vectors are not, and no rollback handler ran.
    The dead process's run is recorded as started, with the ownership marker a
    killed writer leaves; returns that run's id.
    """

    async def no_rollback(self, **run):
        return None

    with monkeypatch.context() as killed:
        killed.setattr(IndexBuildRollback, "undo", no_rollback)
        embeddings.down = True
        with pytest.raises(RuntimeError, match="embedding provider is down"):
            await _build(user, dataset)
        embeddings.down = False

    with pipeline_run_ownership() as owner:
        recovery_lock = owner.token
    run_id = uuid4()
    async with get_relational_engine().get_async_session() as session:
        session.add(
            PipelineRun(
                pipeline_run_id=run_id,
                pipeline_name=MEMIFY_PIPELINE_NAME,
                pipeline_id=uuid4(),
                status=PipelineRunStatus.DATASET_PROCESSING_STARTED,
                dataset_id=dataset.id,
                run_info={"recovery_lock": recovery_lock},
                created_at=datetime.now(timezone.utc) - timedelta(hours=2),
            )
        )
        await session.commit()
    return run_id


def _without_vector(index: dict[str, dict]) -> set[str]:
    return {node_id for node_id, stored in index.items() if stored["vector_row"] is None}


@pytest.mark.asyncio
async def test_startup_recovery_takes_back_what_a_killed_build_left(embeddings, monkeypatch):
    user, dataset = await _dataset_with_documents("alpha.md", "beta.md")
    assert isinstance(await _build(user, dataset), PipelineRunCompleted)
    before = await _index(dataset)
    await _add_document(dataset, user, "gamma.md")

    await _killed_build(user, dataset, embeddings, monkeypatch)
    left = await _index(dataset)
    # The root and alpha's bucket were rewritten and gamma's was added: three
    # nodes with new text and no vector. Beta's bucket was not touched.
    assert len(left) == 4 and len(_without_vector(left)) == 3
    (untouched,) = set(left) - _without_vector(left)

    await recover_stale_pipeline_runs_on_startup()

    # The half-written summaries are gone and the untouched one is as it was.
    assert await _index(dataset) == {untouched: before[untouched]}

    assert isinstance(await _build(user, dataset), PipelineRunCompleted)
    after = await _index(dataset)
    assert len(after) == 4
    _assert_every_summary_is_embedded(after, len(before[untouched]["vector_row"][1]))


@pytest.mark.asyncio
async def test_a_build_that_fails_on_what_a_killed_build_left_takes_it_back(
    embeddings, monkeypatch
):
    """Where no recovery ran first, the first build after the kill is the one that fails."""
    user, dataset = await _dataset_with_documents("alpha.md", "beta.md")
    assert isinstance(await _build(user, dataset), PipelineRunCompleted)
    await _add_document(dataset, user, "gamma.md")
    await _killed_build(user, dataset, embeddings, monkeypatch)

    # The texts are current, so the build writes nothing, and the routing rows
    # cannot be copied from vectors that are not there.
    with pytest.raises(LookupError, match="have no vector"):
        await _build(user, dataset)
    assert _without_vector(await _index(dataset)) == set()

    assert isinstance(await _build(user, dataset), PipelineRunCompleted)
    after = await _index(dataset)
    assert len(after) == 4
    _assert_every_summary_is_embedded(after, len(next(iter(after.values()))["vector_row"][1]))
