"""A forget this store performs leaves a tombstone (plan unit 5)."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import select

from cognee.modules.memory_revisions import record_forget as record_forget_module
from cognee.modules.memory_revisions.erasure import confirm_erased
from cognee.modules.memory_revisions.models import MemoryRevision
from cognee.modules.memory_revisions.queries import (
    delete_dataset_revisions,
    list_heads,
    list_tombstones,
)
from cognee.modules.memory_revisions.receive_revision import mark_landed, receive_revision
from cognee.modules.memory_revisions.record_forget import FORGET_REASONS, record_forget
from cognee.modules.memory_revisions.sync_local_revisions import sync_local_revisions
from cognee.modules.migration.omp import OMPMemory

pytestmark = pytest.mark.asyncio

ORIGIN = "store:11111111-1111-4111-8111-111111111111"
IDENTIFIER = "9b2e7c14-3f6a-4d1e-8a5b-2c7f9e0d4b31"
PERSON = SimpleNamespace(id=uuid4(), parent_user_id=None)
AGENT = SimpleNamespace(id=uuid4(), parent_user_id=PERSON.id)


def memory(rev: str, *parents: str) -> OMPMemory:
    record = {
        "identifier": IDENTIFIER,
        "rev": rev,
        "created_at": "2026-11-01T10:00:00Z",
        "media_type": "text/plain",
        "body": f"Status updates move to Friday ({rev})",
    }
    if parents:
        record["links"] = [
            {"rel": "supersedes", "target": IDENTIFIER, "rev": parent} for parent in parents
        ]
    return OMPMemory.model_validate(record)


@pytest.fixture
def receive(dataset_id):
    async def _receive(received: OMPMemory):
        return await receive_revision(dataset_id, received, default_origin=ORIGIN, can_delete=True)

    return _receive


@pytest.fixture
def receive_and_land(dataset_id, data_rows, receive):
    async def _receive_and_land(received: OMPMemory):
        result = await receive(received)
        await data_rows.add(result.data_id, raw_content_hash=f"hash-{result.outcome.rev}")
        await data_rows.remove(*result.superseded_data_ids)
        await confirm_erased(dataset_id, result.superseded_data_ids)
        await mark_landed(result.revision_id)
        return result

    return _receive_and_land


async def _revisions(engine, dataset_id) -> list[MemoryRevision]:
    async with engine.get_async_session() as session:
        rows = await session.scalars(
            select(MemoryRevision).where(MemoryRevision.dataset_id == dataset_id)
        )
        return list(rows)


async def test_forgotten_memory_is_refused_on_reimport(
    engine, dataset_id, data_rows, receive, receive_and_land
):
    landed = await receive_and_land(memory("r1"))

    forgotten = await record_forget(
        dataset_id, landed.data_id, forgotten_by=PERSON, reason="user_request"
    )
    await data_rows.remove(*forgotten.data_ids)
    await confirm_erased(dataset_id, forgotten.data_ids)

    assert (forgotten.origin, forgotten.identifier) == (ORIGIN, IDENTIFIER)
    assert forgotten.data_ids == [landed.data_id]
    assert await _revisions(engine, dataset_id) == []
    # The same revision, and any later one, never comes back.
    for returning in (memory("r1"), memory("r2", "r1")):
        outcome = (await receive(returning)).outcome
        assert (outcome.outcome, outcome.reason) == ("rejected", "forgotten")


async def test_tombstone_retires_the_identifier_and_names_who_forgot(
    dataset_id, data_rows, receive_and_land
):
    landed = await receive_and_land(memory("r1"))

    await record_forget(dataset_id, landed.data_id, forgotten_by=AGENT, reason="legal")

    [tombstone] = await list_tombstones(dataset_id)
    wire = tombstone.to_wire()
    forgotten_at = wire.pop("forgotten_at")
    assert wire == {
        "origin": ORIGIN,
        "identifier": IDENTIFIER,
        "reason": "legal",
        "provenance": [
            {
                "id": f"agent:{AGENT.id}",
                "kind": "agent",
                "contribution": "forgot",
                "at": forgotten_at,
            }
        ],
    }


async def test_a_memory_this_store_minted_is_forgotten_under_its_own_identifier(
    dataset_id, data_rows
):
    data_id = await data_rows.add()
    await sync_local_revisions(dataset_id)
    [head] = await list_heads(dataset_id)

    forgotten = await record_forget(dataset_id, data_id, forgotten_by=PERSON)

    [tombstone] = await list_tombstones(dataset_id)
    assert (tombstone.origin, tombstone.identifier) == (head.origin, head.identifier)
    assert (tombstone.rev, tombstone.reason) == (None, None)
    assert tombstone.to_wire()["provenance"][0]["kind"] == "human"
    assert forgotten.data_ids == [data_id]


async def test_both_heads_of_a_conflict_are_erased(engine, dataset_id, data_rows, receive_and_land):
    await receive_and_land(memory("r1"))
    first = await receive_and_land(memory("r2a", "r1"))
    second = await receive_and_land(memory("r2b", "r1"))

    forgotten = await record_forget(dataset_id, first.data_id, forgotten_by=PERSON)

    assert set(forgotten.data_ids) == {first.data_id, second.data_id}
    assert all(row.emptied for row in await _revisions(engine, dataset_id))


async def test_failed_tombstone_leaves_the_content(
    engine, dataset_id, data_rows, receive_and_land, monkeypatch
):
    landed = await receive_and_land(memory("r1"))

    async def tombstone_cannot_be_written(*args, **kwargs):
        raise ConnectionError("relational store down")

    monkeypatch.setattr(record_forget_module, "receive_tombstone", tombstone_cannot_be_written)

    with pytest.raises(ConnectionError):
        await record_forget(dataset_id, landed.data_id, forgotten_by=PERSON)

    [head] = await list_heads(dataset_id)
    assert (head.data_id, head.emptied, head.envelope is None) == (landed.data_id, False, False)
    assert await list_tombstones(dataset_id) == []


async def test_repinned_data_id_gets_a_new_identifier(dataset_id, data_rows):
    data_id = await data_rows.add()
    await sync_local_revisions(dataset_id)
    [first] = await list_heads(dataset_id)

    forgotten = await record_forget(dataset_id, data_id, forgotten_by=PERSON)
    await data_rows.remove(*forgotten.data_ids)
    await confirm_erased(dataset_id, forgotten.data_ids)

    # The same content is added again under the same pinned data id.
    await data_rows.add(data_id)
    sync = await sync_local_revisions(dataset_id)

    [second] = await list_heads(dataset_id)
    assert sync.minted == 1
    assert second.data_id == data_id
    assert second.identifier != first.identifier
    assert [tombstone.identifier for tombstone in await list_tombstones(dataset_id)] == [
        first.identifier
    ]


async def test_interrupted_erasure_is_repeated_by_the_same_forget(
    dataset_id, data_rows, receive_and_land
):
    await receive_and_land(memory("r1"))
    first = await receive_and_land(memory("r2a", "r1"))
    second = await receive_and_land(memory("r2b", "r1"))

    await record_forget(dataset_id, first.data_id, forgotten_by=PERSON)
    await data_rows.remove(first.data_id)  # the delete of the second head failed

    again = await record_forget(dataset_id, first.data_id, forgotten_by=PERSON)

    assert set(again.data_ids) == {first.data_id, second.data_id}
    assert len(await list_tombstones(dataset_id)) == 1


async def test_item_without_a_revision_leaves_no_tombstone(dataset_id, data_rows):
    data_id = await data_rows.add()

    assert await record_forget(dataset_id, data_id, forgotten_by=PERSON) is None
    assert await list_tombstones(dataset_id) == []


async def test_reason_is_one_of_the_four(dataset_id, data_rows, receive_and_land):
    landed = await receive_and_land(memory("r1"))

    with pytest.raises(ValueError, match="reason must be one of"):
        await record_forget(dataset_id, landed.data_id, forgotten_by=PERSON, reason="spring clean")

    assert FORGET_REASONS == ("user_request", "legal", "retention_expiry", "error")
    assert await list_tombstones(dataset_id) == []


async def test_dataset_delete_clears_revisions_and_keeps_tombstones(
    engine, dataset_id, data_rows, receive, receive_and_land
):
    landed = await receive_and_land(memory("r1"))
    kept = await data_rows.add()
    await sync_local_revisions(dataset_id)
    forgotten = await record_forget(dataset_id, landed.data_id, forgotten_by=PERSON)
    await data_rows.remove(*forgotten.data_ids, kept)
    await confirm_erased(dataset_id, forgotten.data_ids)

    await delete_dataset_revisions(dataset_id)

    assert await _revisions(engine, dataset_id) == []
    assert [tombstone.identifier for tombstone in await list_tombstones(dataset_id)] == [IDENTIFIER]
    # A dataset created again under the same id still refuses the memory.
    assert (await receive(memory("r1"))).outcome.reason == "forgotten"
