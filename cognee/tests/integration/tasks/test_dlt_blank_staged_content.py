"""SDK-2165: a connector can give up the staged text of the documents cognee stores.

A connector's staged rows keep every document's text for as long as the source is synced,
next to the copy cognee stores. A source that sets ``BLANK_STAGED_CONTENT_ATTR`` has the
``content`` of a staged row replaced by a fixed marker once its document is stored. The
row stays, so a merge load and the next sync still find the record. A document forgotten
in cognee afterwards is not built again from staging.

Real add + cognify against local stores, with the LLM and the embedder mocked.
"""

import importlib

import pytest
from sqlalchemy import text

import cognee
from cognee.modules.data.methods import get_authorized_existing_datasets
from cognee.modules.users.methods import get_default_user
from cognee.tasks.ingestion.dlt_utils import BLANK_STAGED_CONTENT_ATTR, BLANKED_CONTENT
from cognee.tests.integration.tasks import test_dlt_document_identity as documents
from cognee.tests.integration.tasks.test_dlt_document_identity import (
    ALPHA,
    BRAVO,
    _documents,
    _graph_has,
    _page,
    _pages,
)

clean_environment = documents.clean_environment
ingest = importlib.import_module("cognee.tasks.ingestion.ingest_dlt_source")
pending = importlib.import_module("cognee.tasks.ingestion.pending_document_revisions")
resolve = importlib.import_module("cognee.tasks.ingestion.resolve_dlt_sources")


async def _sync(dataset: str, rows: list[dict], blank: bool = True):
    source = _pages(rows, "pages", "notion")
    if blank:
        setattr(source, BLANK_STAGED_CONTENT_ATTR, True)
    return await cognee.add(
        source,
        dataset_name=dataset,
        primary_key="id",
        write_disposition="merge",
        max_rows_per_table=0,
    )


async def _staged_content(dataset_name: str) -> dict[str, str]:
    """The staged ``content`` of every page, by page id."""
    (dataset,) = await get_authorized_existing_datasets(
        user=await get_default_user(), permission_type="read", datasets=[dataset_name]
    )
    staged = await pending._staging_of(dataset)
    table = ingest._qualified_table(staged.relational_config, "pages")
    async with ingest._staging_connection(staged) as conn:
        return dict((await conn.execute(text(f"SELECT id, content FROM {table}"))).all())


@pytest.mark.asyncio
async def test_the_staged_text_of_a_stored_document_is_blanked(clean_environment):
    await _sync("kept_text_ds", [_page(ALPHA)], blank=False)
    assert ALPHA in (await _staged_content("kept_text_ds"))["p1"], "not without asking"

    await _sync("blanked_ds", [_page(ALPHA), _page(BRAVO, "p2")])

    assert await _staged_content("blanked_ds") == {"p1": BLANKED_CONTENT, "p2": BLANKED_CONTENT}
    assert len(await _documents("blanked_ds")) == 2
    await cognee.cognify(datasets=["blanked_ds"])
    assert await _graph_has(ALPHA) and await _graph_has(BRAVO)

    # The source sends nothing new: the blanked rows are no documents to build or forget.
    await _sync("blanked_ds", [])
    assert len(await _documents("blanked_ds")) == 2
    assert await _graph_has(ALPHA)


@pytest.mark.asyncio
async def test_an_edit_keeps_its_staged_text_until_cognify_built_it(clean_environment):
    dataset = "blank_edit_ds"
    await _sync(dataset, [_page(ALPHA)])
    await cognee.cognify(datasets=[dataset])

    await _sync(dataset, [_page(BRAVO)])

    (waiting,) = await _documents(dataset)
    assert waiting.system_metadata[resolve.PENDING_REVISION_KEY]
    assert BRAVO in (await _staged_content(dataset))["p1"], "cognify builds it from this row"

    await cognee.cognify(datasets=[dataset])

    assert await _staged_content(dataset) == {"p1": BLANKED_CONTENT}
    assert await _graph_has(BRAVO) and not await _graph_has(ALPHA)
    (document,) = await _documents(dataset)
    assert resolve.PENDING_REVISION_KEY not in document.system_metadata


@pytest.mark.asyncio
async def test_a_record_sent_again_unchanged_changes_nothing_and_is_blanked_again(
    clean_environment,
):
    dataset = "blank_resend_ds"
    await _sync(dataset, [_page(ALPHA)])
    await cognee.cognify(datasets=[dataset])
    (stored,) = await _documents(dataset)

    await _sync(dataset, [_page(ALPHA)])

    (document,) = await _documents(dataset)
    assert (document.id, document.content_hash) == (stored.id, stored.content_hash)
    assert resolve.PENDING_REVISION_KEY not in document.system_metadata
    assert await _staged_content(dataset) == {"p1": BLANKED_CONTENT}


@pytest.mark.asyncio
async def test_a_forgotten_document_is_not_built_again_from_a_blanked_row(clean_environment):
    dataset = "blank_forgotten_ds"
    await _sync(dataset, [_page(ALPHA)])
    await cognee.cognify(datasets=[dataset])
    (stored,) = await _documents(dataset)
    await cognee.forget(data_id=stored.id, dataset=dataset)

    await _sync(dataset, [])

    assert await _documents(dataset) == [], "its text is gone from staging: it stays forgotten"

    await _sync(dataset, [_page(ALPHA)])

    assert len(await _documents(dataset)) == 1, "the source sent the record again"


@pytest.mark.asyncio
async def test_a_blanked_row_keeps_its_document_in_a_table_compared_whole(clean_environment):
    """A table holding a document without a record id is compared whole: a stored document
    no row read stands for is taken for gone. A blanked row builds no document, and its
    document was forgotten for that, with no staged text left to build it from again."""
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Data

    dataset = "blank_whole_ds"
    await _sync(dataset, [_page(ALPHA), _page(BRAVO, "p2")])
    await cognee.cognify(datasets=[dataset])
    blanked = next(
        document
        for document in await _documents(dataset)
        if document.system_metadata["external_id"] == "p1"
    )

    # The other document as one stored without a record id, whose row keeps its text.
    async with get_relational_engine().get_async_session() as session:
        other = (await session.execute(select(Data).where(Data.id != blanked.id))).scalars().one()
        other.system_metadata = {
            key: value for key, value in other.system_metadata.items() if key != "external_id"
        }
        await session.commit()

    await _sync(dataset, [])

    assert blanked.id in {document.id for document in await _documents(dataset)}
    assert (await _staged_content(dataset))["p1"] == BLANKED_CONTENT
    assert await _graph_has(ALPHA)


@pytest.mark.asyncio
async def test_a_row_staged_again_with_a_newer_text_is_not_blanked(clean_environment):
    """A row is blanked by its id once its document is stored. A sync that staged the
    record again in between left a newer text there, which only staging holds."""
    dataset_name = "blank_newer_ds"
    await _sync(dataset_name, [_page(ALPHA)], blank=False)
    (dataset,) = await get_authorized_existing_datasets(
        user=await get_default_user(), permission_type="read", datasets=[dataset_name]
    )
    staged = await pending._staging_of(dataset)
    built = _page(ALPHA)["content"]
    await _sync(dataset_name, [_page(BRAVO)], blank=False)

    await ingest.blank_staged_documents(staged, {"pages": [("p1", built)]})

    assert BRAVO in (await _staged_content(dataset_name))["p1"]

    await ingest.blank_staged_documents(staged, {"pages": [("p1", _page(BRAVO)["content"])]})

    assert await _staged_content(dataset_name) == {"p1": BLANKED_CONTENT}
