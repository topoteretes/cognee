"""The store's origin and the revisions local work produces (plan unit 3)."""

import asyncio
import importlib
import threading
from uuid import UUID, uuid4

import pytest
from sqlalchemy import inspect, select

from cognee.infrastructure.databases.relational import Base, get_relational_engine
from cognee.modules.data.models import Dataset
from cognee.modules.memory_revisions.get_store_origin import get_store_origin
from cognee.modules.memory_revisions.identity import data_fingerprint, local_rev
from cognee.modules.memory_revisions.models import (
    MemoryRevision,
    MemoryTombstone,
    OMPStore,
)
from cognee.modules.memory_revisions.queries import list_heads
from cognee.modules.memory_revisions.receive_tombstone import receive_tombstone
from cognee.modules.memory_revisions.sync_local_revisions import sync_local_revisions
from cognee.modules.migration.cogx import external_data_id
from cognee.modules.migration.omp import OMPTombstone
from cognee.modules.users.models import User

pytestmark = pytest.mark.asyncio


async def _revisions(engine, dataset_id) -> list[MemoryRevision]:
    async with engine.get_async_session() as session:
        return list(
            await session.scalars(
                select(MemoryRevision).where(MemoryRevision.dataset_id == dataset_id)
            )
        )


async def test_migrated_database_has_the_revision_store_tables():
    """The Alembic chain (run by the unit conftest) and the models agree."""
    engine = get_relational_engine()

    def columns(connection):
        inspector = inspect(connection)
        return {
            table.__tablename__: {
                column["name"] for column in inspector.get_columns(table.__tablename__)
            }
            for table in (OMPStore, MemoryRevision, MemoryTombstone, Dataset)
        }

    async with engine.engine.connect() as connection:
        migrated = await connection.run_sync(columns)

    for table in (OMPStore, MemoryRevision, MemoryTombstone):
        assert migrated[table.__tablename__] == set(table.__table__.columns.keys())
    assert "acl_version" in migrated["datasets"]
    assert "acl_version" in Base.metadata.tables["datasets"].columns


async def test_origin_is_stable_under_concurrent_first_reads(engine):
    origins = await asyncio.gather(*(get_store_origin() for _ in range(8)))

    assert len(set(origins)) == 1
    prefix, _, store_id = origins[0].partition(":")
    assert prefix == "store"
    assert UUID(store_id).version == 4
    assert await get_store_origin() == origins[0]


async def test_data_row_gets_an_identifier_and_an_initial_revision(engine, dataset_id, data_rows):
    owner_id = uuid4()
    async with engine.get_async_session() as session:
        session.add(User(id=owner_id, email="owner@example.com", hashed_password="x"))
        await session.commit()
    data_id = await data_rows.add(owner_id=owner_id, node_set=["a"])

    result = await sync_local_revisions(dataset_id)

    assert (result.minted, result.adopted, result.revised, result.removed) == (1, 0, 0, 0)
    [head] = await list_heads(dataset_id)
    assert head.origin == await get_store_origin()
    assert UUID(head.identifier).version == 4
    assert head.identifier != str(data_id)
    assert head.rev == local_rev(head.identifier, [], head.fingerprint)
    assert (head.parents, head.data_id, head.landed, head.emptied) == ([], data_id, True, False)
    assert head.imported_at is None and head.ancestors is None and head.minted_access is None
    assert head.envelope["created_at"].endswith("+00:00")
    assert head.envelope["provenance"] == [
        {
            "id": f"user:{owner_id}",
            "kind": "human",
            "contribution": "authored",
            "at": head.envelope["created_at"],
        }
    ]

    again = await sync_local_revisions(dataset_id)

    assert (again.minted, again.revised, again.removed) == (0, 0, 0)
    assert [row.rev for row in await _revisions(engine, dataset_id)] == [head.rev]


async def test_tag_change_mints_a_child_of_the_head(engine, dataset_id, data_rows):
    data_id = await data_rows.add(node_set=["a"])
    await sync_local_revisions(dataset_id)
    [parent] = await list_heads(dataset_id)
    async with engine.get_async_session() as session:
        row = await session.get(MemoryRevision, parent.id)
        row.envelope = {**row.envelope, "x.custom": {"kept": True}, "title": "dropped"}
        row.consent = "explicit"
        await session.commit()

    await data_rows.change(data_id, node_set=["a", "b"])
    result = await sync_local_revisions(dataset_id)

    assert result.revised == 1
    [child] = await list_heads(dataset_id)
    assert child.identifier == parent.identifier and child.origin == parent.origin
    assert child.parents == [parent.rev]
    assert child.rev == local_rev(parent.identifier, [parent.rev], child.fingerprint)
    assert child.rev != parent.rev and child.fingerprint != parent.fingerprint
    assert child.data_id == data_id and child.imported_at is None
    assert child.envelope["x.custom"] == {"kept": True}
    assert "title" not in child.envelope
    assert child.envelope["created_at"] == parent.envelope["created_at"]
    assert "updated_at" in child.envelope
    assert child.consent == "explicit"
    by_rev = {row.rev: row for row in await _revisions(engine, dataset_id)}
    assert by_rev[parent.rev].is_head is False and by_rev[parent.rev].data_id is None


@pytest.mark.parametrize(
    "change",
    [{"raw_content_hash": "hash-2"}, {"label": "A title"}, {"mime_type": "text/markdown"}],
)
async def test_body_title_and_media_type_changes_mint_a_child(
    engine, dataset_id, data_rows, change
):
    data_id = await data_rows.add()
    await sync_local_revisions(dataset_id)

    await data_rows.change(data_id, **change)
    result = await sync_local_revisions(dataset_id)

    assert result.revised == 1
    assert len(await _revisions(engine, dataset_id)) == 2


async def test_other_column_changes_mint_nothing(engine, dataset_id, data_rows):
    data_id = await data_rows.add()
    await sync_local_revisions(dataset_id)

    await data_rows.change(data_id, token_count=12, pipeline_status={"cognify": "done"})
    result = await sync_local_revisions(dataset_id)

    assert result.revised == 0
    assert len(await _revisions(engine, dataset_id)) == 1


async def test_deleted_data_row_removes_its_memory(engine, dataset_id, data_rows):
    data_id = await data_rows.add()
    await sync_local_revisions(dataset_id)
    await data_rows.change(data_id, raw_content_hash="hash-2")
    await sync_local_revisions(dataset_id)
    assert len(await _revisions(engine, dataset_id)) == 2

    await data_rows.remove(data_id)
    result = await sync_local_revisions(dataset_id)

    assert result.removed == 1
    assert await _revisions(engine, dataset_id) == []


async def test_legacy_import_is_adopted_under_its_source_origin(engine, dataset_id, data_rows):
    header = {"origin": {"system": "mem0", "id": "m-1"}, "tags": ["x"]}
    data_id = await data_rows.add(
        external_metadata={
            "external_system": "mem0",
            "external_id": "m-1",
            "external_created_at": "2025-01-02T03:04:05+00:00",
            "omp_header": header,
        }
    )

    result = await sync_local_revisions(dataset_id)

    assert (result.adopted, result.minted) == (1, 0)
    [head] = await list_heads(dataset_id)
    assert head.origin == "source:mem0"
    assert head.identifier == str(external_data_id("mem0", "m-1"))
    assert head.data_id == data_id and head.imported_at is not None
    assert head.envelope == {
        "created_at": "2025-01-02T03:04:05+00:00",
        "cognee.external_id": "m-1",
        "cognee.omp_header": header,
    }


async def test_identifiers_limit_the_pass_to_those_memories(engine, dataset_id, data_rows):
    held = await data_rows.add()
    other = await data_rows.add(raw_content_hash="hash-other")
    await sync_local_revisions(dataset_id)
    heads = {head.data_id: head for head in await list_heads(dataset_id)}
    legacy = await data_rows.add(external_metadata={"external_system": "zep", "external_id": "z-9"})
    await data_rows.add(raw_content_hash="hash-new")
    await data_rows.change(held, node_set=["changed"])
    await data_rows.change(other, node_set=["changed"])
    legacy_identifier = str(external_data_id("zep", "z-9"))

    result = await sync_local_revisions(dataset_id, [heads[held].identifier, legacy_identifier])

    assert (result.revised, result.adopted, result.minted) == (1, 1, 0)
    now = {head.data_id: head for head in await list_heads(dataset_id)}
    assert now[held].parents == [heads[held].rev]
    assert now[other].rev == heads[other].rev
    assert now[legacy].identifier == legacy_identifier
    assert len(now) == 3

    full = await sync_local_revisions(dataset_id)

    assert (full.revised, full.adopted, full.minted) == (1, 0, 1)


async def test_second_row_of_an_adopted_memory_is_a_memory_of_its_own(
    engine, dataset_id, data_rows
):
    metadata = {"external_system": "mem0", "external_id": "m-1"}
    await data_rows.add(external_metadata=metadata)
    await data_rows.add(external_metadata=metadata)

    result = await sync_local_revisions(dataset_id)

    assert (result.adopted, result.minted) == (1, 1)


async def test_fingerprint_reads_title_from_label_then_name():
    class Row:
        raw_content_hash = "h"
        label = None
        name = "file.txt"
        node_set = None
        mime_type = "text/plain"

    named = data_fingerprint(Row)
    Row.label = "file.txt"
    assert data_fingerprint(Row) == named
    Row.label = "Another"
    assert data_fingerprint(Row) != named


@pytest.mark.parametrize("targeted", [False, True])
async def test_retired_legacy_row_is_not_adopted(engine, dataset_id, data_rows, targeted):
    """A memory forgotten before it had a revision must not come back as a head."""
    identifier = str(external_data_id("mem0", "m-1"))
    legacy = await data_rows.add(
        external_metadata={"external_system": "mem0", "external_id": "m-1"}
    )
    await receive_tombstone(
        dataset_id,
        OMPTombstone(identifier=identifier, origin="source:mem0"),
        default_origin="store:other",
        can_delete=True,
    )

    result = await sync_local_revisions(dataset_id, [identifier] if targeted else None)

    assert (result.adopted, result.minted) == (0, 0)
    assert result.awaiting_erasure == [legacy]
    assert await _revisions(engine, dataset_id) == []


async def test_rev_tombstone_does_not_stop_a_legacy_adoption(engine, dataset_id, data_rows):
    identifier = str(external_data_id("mem0", "m-1"))
    await data_rows.add(external_metadata={"external_system": "mem0", "external_id": "m-1"})
    await receive_tombstone(
        dataset_id,
        OMPTombstone(identifier=identifier, origin="source:mem0", rev="some-old-rev"),
        default_origin="store:other",
        can_delete=True,
    )

    result = await sync_local_revisions(dataset_id)

    assert result.adopted == 1 and result.awaiting_erasure == []


async def test_hashing_runs_off_the_event_loop_and_only_for_rows_that_need_it(
    engine, dataset_id, data_rows, monkeypatch
):
    sync_module = importlib.import_module("cognee.modules.memory_revisions.sync_local_revisions")
    held = await data_rows.add()
    await sync_local_revisions(dataset_id)
    [head] = await list_heads(dataset_id)
    # Never synced: two plain rows, a legacy row of another memory and the wanted one.
    await data_rows.add(raw_content_hash="hash-2")
    await data_rows.add(raw_content_hash="hash-3")
    await data_rows.add(external_metadata={"external_system": "zep", "external_id": "z-1"})
    wanted = await data_rows.add(external_metadata={"external_system": "zep", "external_id": "z-9"})

    hashed, threads = [], set()

    def counting_fingerprint(row):
        hashed.append(row.id)
        threads.add(threading.current_thread())
        return data_fingerprint(row)

    monkeypatch.setattr(sync_module, "data_fingerprint", counting_fingerprint)

    result = await sync_local_revisions(
        dataset_id, [head.identifier, str(external_data_id("zep", "z-9"))]
    )

    assert result.adopted == 1
    assert sorted(hashed, key=str) == sorted([held, wanted], key=str)
    assert threads and threading.main_thread() not in threads


async def test_concurrent_passes_over_one_dataset_mint_each_revision_once(
    engine, dataset_id, data_rows
):
    """A lookup, an export and an import can all start a pass at the same time."""
    data_id = await data_rows.add()
    await sync_local_revisions(dataset_id)
    await data_rows.change(data_id, raw_content_hash="hash-2")
    await data_rows.add()

    results = await asyncio.gather(*(sync_local_revisions(dataset_id) for _ in range(4)))

    assert sum(result.revised for result in results) == 1
    assert sum(result.minted for result in results) == 1
