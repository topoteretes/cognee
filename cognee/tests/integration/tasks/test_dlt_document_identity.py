"""SDK-1951: a connector document keeps its id when its record is edited.

A document's id comes from the record it renders (source, table, key), and the revision of
the row it holds is kept apart from it. A sync that finds the record edited stores nothing:
the document is marked as waiting for the new revision, which stays in dlt staging, and the
next cognify builds it, replacing only the chunks the edit touched where it can. Until then
the revision before stays searchable. Before, the id held the content hash, so an edit was
a new document: the old one was forgotten by the add and the new one extracted whole.

Real add + cognify against local stores with the LLM and the embeddings mocked.
"""

import importlib

import pytest
import pytest_asyncio

import cognee
from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.infrastructure.databases.vector.embeddings.EmbeddingEngine import EmbeddingResult
from cognee.infrastructure.databases.vector.embeddings.LiteLLMEmbeddingEngine import (
    LiteLLMEmbeddingEngine,
)
from cognee.infrastructure.llm import LLMGateway
from cognee.modules.data.methods import get_authorized_existing_datasets
from cognee.modules.data.methods.get_dataset_data import get_dataset_data
from cognee.modules.users.methods import get_default_user
from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME
from cognee.tasks.ingestion.dlt_utils import (
    DLT_CLEANUP_COMPLETED,
    DOCUMENT_SOURCE_ATTR,
    PIPELINE_SCOPE_ATTR,
)

add_data_points_module = importlib.import_module("cognee.tasks.storage.add_data_points")
incremental_module = importlib.import_module("cognee.api.v1.update.incremental")
resolve = importlib.import_module("cognee.tasks.ingestion.resolve_dlt_sources")

# Distinctive tokens, so each revision of a document maps to one graph entity.
ALPHA = "Alphacorp"
BRAVO = "Bravocorp"


async def _mock_structured_output(
    text_input=None, system_prompt=None, response_model=str, **_kwargs
):
    """Extract one entity named after whichever token appears in the chunk text."""
    from cognee.shared.data_models import KnowledgeGraph, SummarizedContent
    from cognee.shared.data_models import Node as KGNode

    if response_model is str:
        return "Mocked answer."
    if response_model == SummarizedContent:
        return SummarizedContent(summary="Mock summary", description="Mock summary")
    if response_model == KnowledgeGraph:
        name = next((t for t in (ALPHA, BRAVO) if text_input and t in text_input), None)
        nodes = (
            [KGNode(id=name, name=name, type="Company", description=f"{name} entity")]
            if name
            else []
        )
        return KnowledgeGraph(nodes=nodes, edges=[])
    return response_model()


@pytest_asyncio.fixture
async def clean_environment(tmp_path, monkeypatch):
    pytest.importorskip("dlt")
    pytest.importorskip("ladybug")

    monkeypatch.setenv("COGNEE_SKIP_CONNECTION_TEST", "true")
    monkeypatch.setenv("DLT_DATA_DIR", str(tmp_path / "dlt"))
    cognee.config.data_root_directory(str(tmp_path / "data"))
    cognee.config.system_root_directory(str(tmp_path / "system"))
    cognee.config.set_relational_db_config({"db_provider": "sqlite"})

    async def _noop_index(*_a, **_k):
        return None

    monkeypatch.setattr(add_data_points_module, "index_data_points", _noop_index)
    monkeypatch.setattr(LLMGateway, "acreate_structured_output", _mock_structured_output)

    async def _mock_embed_text(self, text):
        return EmbeddingResult(vectors=[[0.0] * self.get_vector_size() for _ in text], tokens=0)

    monkeypatch.setattr(LiteLLMEmbeddingEngine, "embed_text", _mock_embed_text)

    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)
    yield
    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)


def _pages(rows, table, tag):
    """A document source: one text document per row of ``table``, tagged ``tag``."""
    import dlt

    @dlt.resource(name=table, primary_key="id", write_disposition="merge")
    def pages():
        yield from rows

    source = pages()
    setattr(source, DOCUMENT_SOURCE_ATTR, tag)
    setattr(source, PIPELINE_SCOPE_ATTR, f"{tag}_{table}")
    return source


def _page(company: str, page_id: str = "p1") -> dict:
    return {"id": page_id, "title": "Supplier", "content": f"{company} is our supplier."}


async def _add(dataset, rows, table="pages", tag="notion"):
    return await cognee.add(
        _pages(rows, table, tag),
        dataset_name=dataset,
        primary_key="id",
        write_disposition="merge",
        max_rows_per_table=0,
    )


async def _documents(dataset_name) -> list:
    (dataset,) = await get_authorized_existing_datasets(
        user=await get_default_user(), permission_type="read", datasets=[dataset_name]
    )
    return await get_dataset_data(dataset.id)


async def _graph_has(token: str) -> bool:
    nodes, _ = await (await get_graph_engine()).get_graph_data()
    return any(
        token.lower() in str(value).lower()
        for _, props in nodes
        for value in (props or {}).values()
    )


def _cognified(document) -> bool:
    return bool((document.pipeline_status or {}).get(COGNIFY_PIPELINE_NAME))


@pytest.mark.asyncio
async def test_an_edited_record_keeps_its_document(clean_environment):
    dataset = "edited_record_ds"
    await _add(dataset, [_page(ALPHA)])
    await cognee.cognify(datasets=[dataset])
    (stored,) = await _documents(dataset)
    assert await _graph_has(ALPHA)

    edited = await _add(dataset, [_page(BRAVO)])

    assert edited.dlt_cleanup == DLT_CLEANUP_COMPLETED
    (waiting,) = await _documents(dataset)
    assert waiting.id == stored.id, "an edit must not mint a new document"
    assert waiting.content_hash == stored.content_hash, "the add stores nothing for an edit"
    assert waiting.system_metadata[resolve.PENDING_REVISION_KEY]
    assert await _graph_has(ALPHA), "the revision before stays searchable until cognify"

    await cognee.cognify(datasets=[dataset])

    (document,) = await _documents(dataset)
    assert document.id == stored.id
    assert document.content_hash != stored.content_hash
    assert resolve.PENDING_REVISION_KEY not in document.system_metadata
    assert (
        document.system_metadata[resolve.REVISION_KEY]
        == waiting.system_metadata[resolve.PENDING_REVISION_KEY]
    )
    assert _cognified(document)
    assert await _graph_has(BRAVO)
    assert not await _graph_has(ALPHA)


@pytest.mark.asyncio
async def test_an_edit_of_a_document_that_was_never_cognified_is_built_whole(clean_environment):
    dataset = "never_cognified_ds"
    await _add(dataset, [_page(ALPHA)])
    (stored,) = await _documents(dataset)
    await _add(dataset, [_page(BRAVO)])

    await cognee.cognify(datasets=[dataset])

    (document,) = await _documents(dataset)
    assert document.id == stored.id
    assert resolve.PENDING_REVISION_KEY not in document.system_metadata
    assert await _graph_has(BRAVO)
    assert not await _graph_has(ALPHA)


@pytest.mark.asyncio
async def test_an_unchanged_record_sent_again_is_left_alone(clean_environment):
    dataset = "unchanged_record_ds"
    await _add(dataset, [_page(ALPHA)])
    await cognee.cognify(datasets=[dataset])
    (stored,) = await _documents(dataset)

    await _add(dataset, [_page(ALPHA)])

    (document,) = await _documents(dataset)
    assert (document.id, document.content_hash) == (stored.id, stored.content_hash)
    assert _cognified(document), "an unchanged record is not processed again"
    assert await _graph_has(ALPHA)


@pytest.mark.asyncio
async def test_two_sources_with_the_same_table_and_key_are_two_documents(clean_environment):
    dataset = "two_sources_ds"
    await _add(dataset, [_page(ALPHA)], tag="notion")

    await _add(dataset, [_page(ALPHA)], tag="wiki")

    documents = await _documents(dataset)
    assert sorted(document.system_metadata["source"] for document in documents) == [
        "notion",
        "wiki",
    ]
    assert len({document.id for document in documents}) == 2


@pytest.mark.asyncio
async def test_a_revision_that_cannot_be_built_stays_pending_and_is_built_later(
    clean_environment, monkeypatch
):
    dataset = "failed_build_ds"
    await _add(dataset, [_page(ALPHA)])
    await cognee.cognify(datasets=[dataset])
    (stored,) = await _documents(dataset)
    await _add(dataset, [_page(BRAVO)])
    build = incremental_module.incremental_update

    async def unreachable(*_args, **_kwargs):
        raise ConnectionError("the graph store is unreachable")

    monkeypatch.setattr(incremental_module, "incremental_update", unreachable)
    # The run goes on for the other documents and is not failed by this one: a revision
    # that fails for good would otherwise make every cognify of the dataset raise.
    result = await cognee.cognify(datasets=[dataset])

    (run,) = result.values()
    assert "ConnectionError" in run.pending_revision_error
    (document,) = await _documents(dataset)
    assert document.system_metadata[resolve.PENDING_REVISION_KEY]
    assert document.content_hash == stored.content_hash
    assert await _graph_has(ALPHA), "a failed build leaves the revision before in place"

    monkeypatch.setattr(incremental_module, "incremental_update", build)
    await cognee.cognify(datasets=[dataset])

    (document,) = await _documents(dataset)
    assert document.id == stored.id
    assert resolve.PENDING_REVISION_KEY not in document.system_metadata
    assert await _graph_has(BRAVO)
    assert not await _graph_has(ALPHA)


@pytest.mark.asyncio
async def test_a_revision_that_cannot_be_built_is_reported_when_nothing_is_raised(
    clean_environment, monkeypatch
):
    dataset = "reported_build_ds"
    await _add(dataset, [_page(ALPHA)])
    await cognee.cognify(datasets=[dataset])
    await _add(dataset, [_page(BRAVO)])

    async def unreachable(*_args, **_kwargs):
        raise ConnectionError("the graph store is unreachable")

    monkeypatch.setattr(incremental_module, "incremental_update", unreachable)

    result = await cognee.cognify(datasets=[dataset], raise_on_error=False)

    (run,) = result.values()
    assert "ConnectionError" in run.pending_revision_error
    (document,) = await _documents(dataset)
    assert document.system_metadata[resolve.PENDING_REVISION_KEY]


@pytest.mark.asyncio
async def test_a_background_run_keeps_the_failed_revisions_on_its_record(
    clean_environment, monkeypatch
):
    """A background cognify returns before its revisions are built, so the run it returns
    cannot name them: the run's stored record does."""
    import asyncio

    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.pipelines.models import PipelineRun

    dataset = "background_build_ds"
    await _add(dataset, [_page(ALPHA)])
    await cognee.cognify(datasets=[dataset])
    await _add(dataset, [_page(BRAVO)])

    async def unreachable(*_args, **_kwargs):
        raise ConnectionError("the graph store is unreachable")

    monkeypatch.setattr(incremental_module, "incremental_update", unreachable)

    result = await cognee.cognify(datasets=[dataset], run_in_background=True)

    (started,) = result.values()
    reported = None
    for _ in range(300):
        async with get_relational_engine().get_async_session() as session:
            records = (
                (
                    await session.execute(
                        select(PipelineRun).where(
                            PipelineRun.pipeline_run_id == started.pipeline_run_id
                        )
                    )
                )
                .scalars()
                .all()
            )
        reported = next(
            (
                record.run_info["pending_revision_error"]
                for record in records
                if "pending_revision_error" in (record.run_info or {})
            ),
            None,
        )
        if reported:
            break
        await asyncio.sleep(0.1)
    assert reported and "ConnectionError" in reported


@pytest.mark.asyncio
async def test_a_revision_marked_while_another_is_built_stays_marked(clean_environment):
    """A sync marks a document before it takes the dataset lock, so it may mark a newer
    revision while cognify builds the one before. Publishing wrote the mark over: the
    document passed for current with a newer row in staging."""
    from cognee.tasks.ingestion.pending_document_revisions import (
        pending_document_revisions,
        publish_document_revision,
    )

    dataset = "marked_meanwhile_ds"
    await _add(dataset, [_page(ALPHA)])
    await cognee.cognify(datasets=[dataset])
    await _add(dataset, [{**_page(ALPHA), "content": f"{ALPHA} is our main supplier."}])
    (stored,) = await get_authorized_existing_datasets(
        user=await get_default_user(), permission_type="read", datasets=[dataset]
    )
    (revision,) = await pending_document_revisions(stored)

    # The next sync lands while that revision is being built.
    await _add(dataset, [_page(BRAVO)])
    nothing_waits = await publish_document_revision(
        revision.data_id, stored.id, revision.item, revision.marked
    )

    assert not nothing_waits
    (document,) = await _documents(dataset)
    built = revision.item.system_metadata[resolve.REVISION_KEY]
    assert document.system_metadata[resolve.REVISION_KEY] == built
    assert document.system_metadata[resolve.PENDING_REVISION_KEY] not in (built, None)

    await cognee.cognify(datasets=[dataset])

    (document,) = await _documents(dataset)
    assert resolve.PENDING_REVISION_KEY not in document.system_metadata
    assert await _graph_has(BRAVO)
    assert not await _graph_has(ALPHA)


@pytest.mark.asyncio
async def test_a_revision_whose_staged_row_is_gone_stays_pending(clean_environment):
    from cognee.tasks.ingestion.ingest_dlt_source import drop_dlt_dataset

    dataset = "lost_staging_ds"
    await _add(dataset, [_page(ALPHA)])
    await cognee.cognify(datasets=[dataset])
    (stored,) = await _documents(dataset)
    await _add(dataset, [_page(BRAVO)])
    await drop_dlt_dataset(stored.dataset_id)

    await cognee.cognify(datasets=[dataset])

    (document,) = await _documents(dataset)
    assert document.system_metadata[resolve.PENDING_REVISION_KEY]
    assert await _graph_has(ALPHA)

    # The next sync stages the row again, and the cognify after it builds the revision.
    await _add(dataset, [_page(BRAVO)])
    await cognee.cognify(datasets=[dataset])

    (document,) = await _documents(dataset)
    assert resolve.PENDING_REVISION_KEY not in document.system_metadata
    assert await _graph_has(BRAVO)
    assert not await _graph_has(ALPHA)
