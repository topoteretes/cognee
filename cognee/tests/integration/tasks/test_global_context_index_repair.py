"""A global context index build that stopped half way is repaired by the next build.

The index node is written before its text is embedded, so a build stopped in
between leaves summaries whose text is current and which have no vector. These
tests run the real pipeline on the default stores (SQLite, Ladybug, LanceDB),
with backend access control on and off: on, the routing rows are written too
and a build over such summaries used to fail; off, it completed and left them.

The embedding call is replaced. It returns a vector that depends on the
text, so a wrong or stale vector is visible, it counts the texts it embeds,
and it can be made to fail the way an embedding provider does. A build that
fails at that call leaves the stores as a process killed there does. No API
key is used.
"""

import hashlib
import pathlib
from uuid import NAMESPACE_OID, uuid5

import pytest
import pytest_asyncio

import cognee
from cognee.context_global_variables import (
    graph_db_config,
    set_database_global_context_variables,
    vector_db_config,
)
from cognee.infrastructure.databases.unified import get_unified_engine
from cognee.infrastructure.databases.vector.embeddings.EmbeddingEngine import EmbeddingResult
from cognee.infrastructure.databases.vector.embeddings.get_embedding_engine import (
    get_embedding_engine,
)
from cognee.memify_pipelines.global_context_index import global_context_index_pipeline
from cognee.modules.chunking.models.DocumentChunk import DocumentChunk
from cognee.modules.data.methods import create_authorized_dataset, get_dataset_data
from cognee.modules.data.processing.document_types import TextDocument
from cognee.modules.engine.models import Entity, EntityType
from cognee.modules.engine.operations.setup import setup as engine_setup
from cognee.modules.improve.result import first_run_info
from cognee.modules.pipelines.models.PipelineRunInfo import PipelineRunCompleted
from cognee.modules.search.dataset_routing.store import (
    DATASET_ROUTE_COLLECTION,
    get_dataset_route_engine,
)
from cognee.modules.users.methods import create_user
from cognee.tasks.memify.global_context_index.constants import (
    GLOBAL_CONTEXT_SUMMARY_COLLECTION,
    SUMMARIZED_IN,
)
from cognee.tasks.memify.global_context_index.ids import create_root_summary_id
from cognee.tasks.memify.global_context_index.persist import delete_context_index_nodes
from cognee.tasks.storage import add_data_points

DOCUMENTS = {
    "alpha.md": ("Bob works at Acme. Acme builds rockets.", ["Bob", "Acme", "Rocket"]),
    "beta.md": ("Cara leads Borealis. Borealis sells maps.", ["Cara", "Borealis", "Map"]),
    "gamma.md": ("Dan joined Acme. Dan draws maps.", ["Dan", "Acme", "Map"]),
}


class Embeddings:
    """The embedding call of the test: text-dependent vectors, or a provider that is down."""

    def __init__(self, access_control: bool):
        self.access_control = access_control
        self.down = False
        self.embedded: list[str] = []  # every text embedded so far, in order

    @staticmethod
    def vector(text: str, size: int) -> list[float]:
        values: list[float] = []
        counter = 0
        while len(values) < size:
            block = hashlib.sha256(f"{counter}:{text}".encode()).digest()
            values.extend(byte / 255.0 for byte in block)
            counter += 1
        return values[:size]


@pytest_asyncio.fixture(params=[True, False], ids=["access_control_on", "access_control_off"])
async def embeddings(request, tmp_path, monkeypatch):
    """The default stores in a directory of their own, with the test's embedding call."""
    pytest.importorskip("ladybug")
    pytest.importorskip("lancedb")

    monkeypatch.setenv("COGNEE_SKIP_CONNECTION_TEST", "true")
    monkeypatch.setenv("ENABLE_BACKEND_ACCESS_CONTROL", "true" if request.param else "false")
    monkeypatch.setenv("GRAPH_DATASET_DATABASE_HANDLER", "ladybug")
    monkeypatch.setenv("VECTOR_DATASET_DATABASE_HANDLER", "lancedb")
    # The embedding call is replaced below; this keeps a missed call off the network.
    monkeypatch.setenv("MOCK_EMBEDDING", "true")
    root = pathlib.Path(tmp_path) / "stores"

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

    state = Embeddings(access_control=request.param)

    async def embed_text(self, text):
        if state.down:
            raise RuntimeError("embedding provider is down")
        state.embedded.extend(text)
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
    user = await create_user("index-repair@cognee-test.dev", "password", is_verified=True)
    dataset = await create_authorized_dataset("index_repair", user)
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


async def _linked_to_root(dataset) -> set[str]:
    """The ids of the summaries that have their edge to the dataset's root."""
    root_id = str(create_root_summary_id(str(dataset.id)))
    async with set_database_global_context_variables(dataset.id, dataset.owner_id):
        unified = await get_unified_engine()
        _nodes, edges = await unified.graph.get_filtered_graph_data(
            attribute_filters=[{"type": ["GlobalContextSummary"]}]
        )
    return {
        str(source_id)
        for source_id, target_id, relationship_name, properties in edges
        if str(target_id) == root_id
        and (properties.get("relationship_name") or relationship_name) == SUMMARIZED_IN
    }


def _without_vector(index: dict[str, dict]) -> set[str]:
    return {node_id for node_id, stored in index.items() if stored["vector_row"] is None}


def _assert_complete(index: dict[str, dict], embeddings: Embeddings) -> None:
    """Every summary has a vector of its own text, and its routing row where one is written."""
    for node_id, stored in index.items():
        rows = [stored["vector_row"]]
        if embeddings.access_control:
            rows.append(stored["route_row"])
        else:
            # Routing rows are only written with backend access control on.
            assert stored["route_row"] is None
        for row in rows:
            assert row is not None, f"summary {node_id} has no row"
            text, vector = row
            assert text == stored["text"]
            # The store keeps fewer bits than a float; another text's vector is far off.
            assert vector == pytest.approx(Embeddings.vector(text, len(vector)), abs=1e-3)


@pytest.mark.asyncio
async def test_a_build_stopped_at_the_embedding_is_repaired_by_the_next_build(embeddings):
    user, dataset = await _dataset_with_documents("alpha.md", "beta.md")
    assert isinstance(await _build(user, dataset), PipelineRunCompleted)
    complete = await _index(dataset)
    assert len(complete) == 3  # the root and one summary per document
    _assert_complete(complete, embeddings)

    # A third document changes the root and alpha's summary and adds one, and
    # the build stops where it embeds them: after their nodes were written.
    await _add_document(dataset, user, "gamma.md")
    embeddings.down = True
    with pytest.raises(RuntimeError, match="embedding provider is down"):
        await _build(user, dataset)
    stopped = await _index(dataset)
    assert len(stopped) == 4 and len(_without_vector(stopped)) == 3

    embeddings.down = False
    assert isinstance(await _build(user, dataset), PipelineRunCompleted)

    repaired = await _index(dataset)
    assert len(repaired) == 4
    _assert_complete(repaired, embeddings)
    # The summaries kept the text the stopped build wrote: only their vectors were missing.
    assert {node_id: stored["text"] for node_id, stored in repaired.items()} == {
        node_id: stored["text"] for node_id, stored in stopped.items()
    }


@pytest.mark.asyncio
async def test_a_first_build_stopped_at_the_embedding_is_repaired_by_the_next_build(embeddings):
    """The summaries are stored with current text, and their vector collection does not exist."""
    user, dataset = await _dataset_with_documents("alpha.md", "beta.md")

    embeddings.down = True
    with pytest.raises(RuntimeError, match="embedding provider is down"):
        await _build(user, dataset)
    stopped = await _index(dataset)
    assert len(stopped) == 3 and len(_without_vector(stopped)) == 3

    embeddings.down = False
    assert isinstance(await _build(user, dataset), PipelineRunCompleted)

    repaired = await _index(dataset)
    assert len(repaired) == 3
    _assert_complete(repaired, embeddings)


@pytest.mark.asyncio
@pytest.mark.parametrize("embeddings", [True], indirect=True)
async def test_routing_failure_leaves_buckets_linked_on_an_unchanged_retry(embeddings, monkeypatch):
    """Routing can reconcile unchanged summaries, but the builder only links changed buckets."""
    user, dataset = await _dataset_with_documents("alpha.md", "beta.md")

    async def routing_unavailable():
        raise RuntimeError("routing store is down")

    with monkeypatch.context() as failure:
        failure.setattr(
            "cognee.modules.search.dataset_routing.index.get_dataset_route_engine",
            routing_unavailable,
        )
        with pytest.raises(RuntimeError, match="routing store is down"):
            await _build(user, dataset)

    stopped = await _index(dataset)
    assert len(stopped) == 3 and not _without_vector(stopped)
    assert all(row["route_row"] is None for row in stopped.values())
    buckets = set(stopped) - {str(create_root_summary_id(str(dataset.id)))}
    assert await _linked_to_root(dataset) == buckets

    embedded = len(embeddings.embedded)
    assert isinstance(await _build(user, dataset), PipelineRunCompleted)
    assert len(embeddings.embedded) == embedded
    _assert_complete(await _index(dataset), embeddings)
    assert await _linked_to_root(dataset) == buckets


@pytest.mark.asyncio
async def test_a_build_over_a_complete_index_embeds_nothing(embeddings):
    user, dataset = await _dataset_with_documents("alpha.md", "beta.md")
    assert isinstance(await _build(user, dataset), PipelineRunCompleted)
    complete = await _index(dataset)
    embedded_by_first_build = len(embeddings.embedded)

    assert isinstance(await _build(user, dataset), PipelineRunCompleted)

    assert len(embeddings.embedded) == embedded_by_first_build
    assert await _index(dataset) == complete


@pytest.mark.asyncio
async def test_only_the_summaries_without_a_vector_are_embedded_again(embeddings):
    user, dataset = await _dataset_with_documents("alpha.md", "beta.md")
    assert isinstance(await _build(user, dataset), PipelineRunCompleted)
    complete = await _index(dataset)
    # Pick a document bucket by ID. The published filename can differ from the chunk name.
    root_id = str(create_root_summary_id(str(dataset.id)))
    lost = min(set(complete) - {root_id})
    async with set_database_global_context_variables(dataset.id, dataset.owner_id):
        unified = await get_unified_engine()
        await unified.vector.delete_data_points(GLOBAL_CONTEXT_SUMMARY_COLLECTION, [lost])
    assert _without_vector(await _index(dataset)) == {lost}
    embedded_before = len(embeddings.embedded)

    assert isinstance(await _build(user, dataset), PipelineRunCompleted)

    assert embeddings.embedded[embedded_before:] == [complete[lost]["text"]]
    repaired = await _index(dataset)
    _assert_complete(repaired, embeddings)
    # The summaries that had their vector were not written again.
    assert {node_id: repaired[node_id] for node_id in complete if node_id != lost} == {
        node_id: complete[node_id] for node_id in complete if node_id != lost
    }


@pytest.mark.parametrize("document_added_before_the_repair", [False, True])
@pytest.mark.asyncio
async def test_a_root_repaired_after_a_stopped_build_is_linked_to_every_summary(
    embeddings, document_added_before_the_repair
):
    """The edges are written after the vectors, so the build that stopped wrote none.

    A document added before the repair changes the root's text: the root the
    stopped build left has no vector and is not stored with current text either.
    """
    user, dataset = await _dataset_with_documents("alpha.md", "beta.md")
    assert isinstance(await _build(user, dataset), PipelineRunCompleted)
    complete = await _index(dataset)
    root_id = str(create_root_summary_id(str(dataset.id)))
    summaries = set(complete) - {root_id}
    assert await _linked_to_root(dataset) == summaries

    # The root goes, and its edges with it, as after a document deletion whose
    # root rebuild failed. The build that writes it again stops at its embedding.
    async with set_database_global_context_variables(dataset.id, dataset.owner_id):
        await delete_context_index_nodes(await get_unified_engine(), [root_id])
    embeddings.down = True
    with pytest.raises(RuntimeError, match="embedding provider is down"):
        await _build(user, dataset)
    assert _without_vector(await _index(dataset)) == {root_id}
    assert await _linked_to_root(dataset) == set()

    embeddings.down = False
    if document_added_before_the_repair:
        await _add_document(dataset, user, "gamma.md")
    assert isinstance(await _build(user, dataset), PipelineRunCompleted)

    repaired = await _index(dataset)
    assert len(repaired) == (4 if document_added_before_the_repair else 3)
    _assert_complete(repaired, embeddings)
    if document_added_before_the_repair:
        # The new document changed the root and left a summary as it was: that
        # one is linked only because the repair links every summary.
        assert repaired[root_id]["text"] != complete[root_id]["text"]
        assert [node_id for node_id in summaries if repaired[node_id] == complete[node_id]]
    assert await _linked_to_root(dataset) == set(repaired) - {root_id}
