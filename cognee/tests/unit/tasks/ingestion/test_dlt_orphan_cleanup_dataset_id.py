"""Orphan cleanup must act on the dataset the rows were written to (#5983).

A dataset name resolves only among the caller's own datasets, so when add()
writes a dlt source to a shared dataset by id, a name lookup either picks the
caller's own same-named dataset (and sweeps its rows) or finds nothing. The
cleanup therefore resolves by id whenever one is given.
"""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from cognee.tasks.ingestion.dlt_utils import (
    DLT_CLEANUP_COMPLETED,
    DLT_CLEANUP_INCOMPLETE,
    DLT_CLEANUP_SKIPPED_EMPTY_PARTIAL_READ,
    DLT_CLEANUP_SKIPPED_EMPTY_SOURCE,
    DLT_CLEANUP_SKIPPED_NO_DELETE_PERMISSION,
    worst_dlt_cleanup,
)

resolve = importlib.import_module("cognee.tasks.ingestion.resolve_dlt_sources")
# The package re-exports get_dataset_data under the same name as its submodule, so
# a dotted patch() target resolves to the function on Python 3.10 (mock walks the
# path with getattr there); import the submodule itself and patch that.
get_dataset_data_module = importlib.import_module("cognee.modules.data.methods.get_dataset_data")


@pytest.mark.asyncio
async def test_orphan_cleanup_resolves_dataset_by_id_when_given():
    user = SimpleNamespace(id=uuid4())
    shared_dataset_id = uuid4()

    with patch(
        "cognee.modules.data.methods.get_authorized_existing_datasets",
        new=AsyncMock(return_value=[]),
    ) as lookup:
        await resolve._delete_dlt_orphans(
            "notes",
            user,
            set(),
            dataset_id=shared_dataset_id,
        )

    lookup.assert_awaited_once_with(
        user=user, permission_type="delete", datasets=[shared_dataset_id]
    )


@pytest.mark.asyncio
async def test_orphan_cleanup_falls_back_to_name_without_id():
    user = SimpleNamespace(id=uuid4())

    with patch(
        "cognee.modules.data.methods.get_authorized_existing_datasets",
        new=AsyncMock(return_value=[]),
    ) as lookup:
        await resolve._delete_dlt_orphans("notes", user, set())

    lookup.assert_awaited_once_with(user=user, permission_type="delete", datasets=["notes"])


@pytest.mark.asyncio
async def test_orphan_cleanup_skips_without_delete_permission():
    """A write-only grantee's ingest succeeds; the sweep is skipped, nothing is deleted."""
    from cognee.modules.users.exceptions import PermissionDeniedError

    user = SimpleNamespace(id=uuid4())

    with (
        patch(
            "cognee.modules.data.methods.get_authorized_existing_datasets",
            new=AsyncMock(side_effect=PermissionDeniedError("no delete")),
        ),
        patch.object(get_dataset_data_module, "get_dataset_data", new=AsyncMock()) as dataset_data,
    ):
        outcome = await resolve._delete_dlt_orphans("notes", user, set(), dataset_id=uuid4())

    dataset_data.assert_not_awaited()
    assert outcome == DLT_CLEANUP_SKIPPED_NO_DELETE_PERMISSION


@pytest.mark.asyncio
async def test_orphan_cleanup_with_nothing_to_delete_is_completed():
    with patch(
        "cognee.modules.data.methods.get_authorized_existing_datasets",
        new=AsyncMock(return_value=[]),
    ):
        outcome = await resolve._delete_dlt_orphans(
            "notes", SimpleNamespace(id=uuid4()), set(), dataset_id=uuid4()
        )

    assert outcome == DLT_CLEANUP_COMPLETED


def test_an_add_with_several_sources_reports_the_worst_cleanup():
    assert worst_dlt_cleanup(DLT_CLEANUP_COMPLETED, DLT_CLEANUP_COMPLETED) == DLT_CLEANUP_COMPLETED
    assert (
        worst_dlt_cleanup(DLT_CLEANUP_COMPLETED, DLT_CLEANUP_INCOMPLETE) == DLT_CLEANUP_INCOMPLETE
    )
    assert (
        worst_dlt_cleanup(DLT_CLEANUP_INCOMPLETE, DLT_CLEANUP_SKIPPED_NO_DELETE_PERMISSION)
        == DLT_CLEANUP_SKIPPED_NO_DELETE_PERMISSION
    )


@pytest.mark.asyncio
async def test_resolve_dlt_sources_cleanup_passes_dataset_id_through():
    """Both cleanup calls scheduled by resolve_dlt_sources carry the dataset id."""
    dlt = pytest.importorskip("dlt")

    from cognee.tasks.ingestion.dlt_utils import DOCUMENT_SOURCE_ATTR

    @dlt.resource(name="pages", primary_key="id", write_disposition="replace")
    def pages():
        yield {"id": 1, "title": "one", "content": "page one"}

    @dlt.source(name="testdocs")
    def source():
        return pages

    dlt_source = source()
    setattr(dlt_source, DOCUMENT_SOURCE_ATTR, "testdocs")

    user = SimpleNamespace(id=uuid4())
    shared_dataset_id = uuid4()
    orphans = AsyncMock(return_value=DLT_CLEANUP_COMPLETED)

    with (
        patch.object(resolve, "_delete_dlt_orphans", new=orphans),
        patch.object(
            resolve,
            "_document_identities",
            new=AsyncMock(
                side_effect=lambda rows, *_: [resolve._DocumentIdentity(uuid4()) for _ in rows]
            ),
        ),
        patch.object(resolve, "_refresh_row_metadata", new=AsyncMock()),
        # A stored document whose row is no longer staged gives the document sync
        # something to clean up.
        patch.object(
            resolve,
            "_stored_documents",
            new=AsyncMock(return_value={("pages", "gone"): [resolve._StoredDocument(uuid4())]}),
        ),
    ):
        _, cleanup = await resolve.resolve_dlt_sources(
            [dlt_source], dataset_name="notes", user=user, dataset_id=shared_dataset_id
        )
        assert cleanup is not None
        await cleanup()

    assert orphans.await_count >= 1
    for call in orphans.await_args_list:
        assert call.kwargs["dataset_id"] == shared_dataset_id


@pytest.mark.asyncio
async def test_a_manifest_stored_since_the_empty_read_is_not_forgotten(monkeypatch):
    """A sync that refilled the source stored another manifest under the same id: the empty
    load forgets only the one it read."""
    dataset_id, refilled, unchanged = uuid4(), uuid4(), uuid4()
    stored = [
        SimpleNamespace(id=refilled, content_hash="refilled"),
        SimpleNamespace(id=unchanged, content_hash="as read"),
    ]
    monkeypatch.setattr(
        importlib.import_module("cognee.modules.data.methods.get_dataset_data_by_ids"),
        "get_dataset_data_by_ids",
        AsyncMock(return_value=stored),
    )
    orphans = AsyncMock(return_value=DLT_CLEANUP_COMPLETED)
    monkeypatch.setattr(resolve, "_delete_dlt_orphans", orphans)

    outcome = await resolve._forget_sources(
        {refilled: "as read", unchanged: "as read"},
        "notes",
        SimpleNamespace(id=uuid4()),
        dataset_id,
    )

    assert outcome == DLT_CLEANUP_COMPLETED
    assert orphans.await_args.kwargs["candidate_ids"] == {unchanged}


def test_an_emptied_source_is_forgotten_only_when_asked_and_read_whole():
    stored = SimpleNamespace(system_metadata={"tables": ["invoices", "orders"]})
    whole = frozenset({"orders", "invoices"})

    assert resolve._kept_empty_source(stored, whole, True) is None
    assert resolve._kept_empty_source(stored, whole, False) == DLT_CLEANUP_SKIPPED_EMPTY_SOURCE
    assert (
        resolve._kept_empty_source(stored, frozenset({"orders"}), True)
        == DLT_CLEANUP_SKIPPED_EMPTY_PARTIAL_READ
    )


def test_an_emptied_source_with_nested_tables_is_read_whole_by_its_own_tables():
    """An empty load stages a table and none of the tables dlt made of its rows' lists."""
    stored = SimpleNamespace(
        system_metadata={"tables": ["staging.orders", "staging.orders__items", "invoices"]}
    )

    assert resolve._kept_empty_source(stored, frozenset({"orders", "invoices"}), True) is None
    assert (
        resolve._kept_empty_source(stored, frozenset({"orders"}), True)
        == DLT_CLEANUP_SKIPPED_EMPTY_PARTIAL_READ
    )
