"""The receiving rule, tombstones and conflict resolution."""

from uuid import uuid4

import pytest
from sqlalchemy import select

from cognee.modules.memory_revisions.erasure import confirm_erased
from cognee.modules.memory_revisions.identity import received_rev, revision_data_id
from cognee.modules.memory_revisions.models import MemoryRevision
from cognee.modules.memory_revisions.queries import (
    delete_dataset_revisions,
    list_heads,
    list_tombstones,
)
from cognee.modules.memory_revisions.receive_revision import (
    ReceivedRevision,
    mark_landed,
    receive_revision,
)
from cognee.modules.memory_revisions.receive_tombstone import receive_tombstone
from cognee.modules.memory_revisions.resolve_conflict import resolve_conflict
from cognee.modules.memory_revisions.sync_local_revisions import sync_local_revisions
from cognee.modules.migration.omp import (
    OMPContributor,
    OMPMemory,
    OMPTombstone,
    memory_checksum,
)
from cognee.modules.migration.receipt import ImportReceipt, RecordOutcome

pytestmark = pytest.mark.asyncio

ORIGIN = "store:11111111-1111-4111-8111-111111111111"
IDENTIFIER = "9b2e7c14-3f6a-4d1e-8a5b-2c7f9e0d4b31"


def memory(
    rev: str | None = "r1", *parents: str, body: str = "Status updates move to Friday", **fields
) -> OMPMemory:
    record = {
        "identifier": IDENTIFIER,
        "created_at": "2026-11-01T10:00:00Z",
        "media_type": "text/plain",
        "body": body,
        **fields,
    }
    if rev is not None:
        record["rev"] = rev
    if parents:
        record["links"] = [
            {"rel": "supersedes", "target": record["identifier"], "rev": parent}
            for parent in parents
        ]
    return OMPMemory.model_validate(record)


@pytest.fixture
def receive(dataset_id):
    async def _receive(received: OMPMemory, can_delete: bool = True, **options) -> ReceivedRevision:
        return await receive_revision(
            dataset_id, received, default_origin=ORIGIN, can_delete=can_delete, **options
        )

    return _receive


@pytest.fixture
def land(dataset_id, data_rows):
    """What the importer does with an applied revision: store, erase, confirm."""

    async def _land(result: ReceivedRevision) -> None:
        await data_rows.add(result.data_id, raw_content_hash=f"hash-{result.outcome.rev}")
        await data_rows.remove(*result.superseded_data_ids)
        await confirm_erased(dataset_id, result.superseded_data_ids)
        await mark_landed(result.revision_id)

    return _land


@pytest.fixture
def receive_and_land(receive, land):
    async def _receive_and_land(received: OMPMemory, **options) -> ReceivedRevision:
        result = await receive(received, **options)
        assert result.revision_id is not None, result.outcome
        await land(result)
        return result

    return _receive_and_land


async def _revisions(engine, dataset_id) -> dict[str, MemoryRevision]:
    async with engine.get_async_session() as session:
        rows = await session.scalars(
            select(MemoryRevision).where(MemoryRevision.dataset_id == dataset_id)
        )
        return {row.rev: row for row in rows}


def _tombstone(rev: str | None = None, **fields) -> OMPTombstone:
    record = {"identifier": IDENTIFIER, **fields}
    if rev is not None:
        record["rev"] = rev
    return OMPTombstone.model_validate(record)


# --- step a ---------------------------------------------------------------


@pytest.mark.parametrize(
    "fields",
    [
        {"body": None},
        {"body": "aGVsbG8=", "body_encoding": "base64"},
        {"stub": True, "body_uri": "https://example.com/full"},
    ],
)
async def test_a_bodiless_encoded_and_stub_memories_are_invalid(
    engine, dataset_id, receive, fields
):
    record = memory().to_wire() | fields
    if record["body"] is None:
        del record["body"]

    result = await receive(OMPMemory.model_validate(record))

    assert (result.outcome.outcome, result.outcome.reason) == ("rejected", "invalid")
    assert result.revision_id is None
    assert await _revisions(engine, dataset_id) == {}


async def test_a_memory_without_canonical_form_is_invalid(receive):
    result = await receive(memory(None, **{"x.big": 2**60}))

    assert (result.outcome.outcome, result.outcome.reason) == ("rejected", "invalid")


@pytest.mark.parametrize("rev", [None, "r1"])
async def test_a_memory_with_a_lone_surrogate_is_invalid(receive, rev):
    result = await receive(memory(rev, body="broken \ud800 text"))

    assert (result.outcome.outcome, result.outcome.reason) == ("rejected", "invalid")
    assert result.revision_id is None


# --- step b ---------------------------------------------------------------


@pytest.mark.parametrize("tombstone_rev", [None, "r1"])
async def test_b_tombstoned_memory_is_forgotten(engine, dataset_id, receive, tombstone_rev):
    await receive_tombstone(
        dataset_id, _tombstone(tombstone_rev), default_origin=ORIGIN, can_delete=True
    )

    # Step b decides before step c: the bad checksum is never looked at.
    result = await receive(memory("r1", checksum="sha256:00"))

    assert (result.outcome.outcome, result.outcome.reason) == ("rejected", "forgotten")
    assert await _revisions(engine, dataset_id) == {}


async def test_b_rev_tombstone_leaves_other_revisions_acceptable(dataset_id, receive):
    await receive_tombstone(dataset_id, _tombstone("r1"), default_origin=ORIGIN, can_delete=True)

    result = await receive(memory("r2", "r1"))

    assert result.outcome.outcome == "accepted"


async def test_b_tombstone_of_another_origin_does_not_cover(dataset_id, receive):
    await receive_tombstone(
        dataset_id, _tombstone(origin="store:other"), default_origin=ORIGIN, can_delete=True
    )

    assert (await receive(memory())).outcome.outcome == "accepted"


# --- step c ---------------------------------------------------------------


async def test_c_failing_checksum_is_invalid(engine, dataset_id, receive):
    result = await receive(memory(checksum="sha256:" + "0" * 64))

    assert (result.outcome.outcome, result.outcome.reason) == ("rejected", "invalid")
    assert result.outcome.checksum == "failed"
    assert await _revisions(engine, dataset_id) == {}


async def test_c_checksum_status_is_on_the_outcome(dataset_id, receive):
    plain = memory("r1")
    verified = await receive(plain.model_copy(update={"checksum": memory_checksum(plain)}))
    other = memory("r1", identifier="another")
    unverified = await receive(other)

    assert (verified.outcome.outcome, verified.outcome.checksum) == ("accepted", "verified")
    assert (unverified.outcome.outcome, unverified.outcome.checksum) == ("accepted", "unverified")


async def test_c_checksum_covers_access_imported(receive):
    minted = memory("r1", scope=["team:paper"], access={"owner": "jordan"})
    checksum = memory_checksum(minted)
    relayed = memory(
        "r1",
        scope=["user:sam"],
        access={"owner": "sam", "imported": {"scope": ["team:paper"], "owner": "jordan"}},
        checksum=checksum,
    )

    result = await receive(relayed)

    assert (result.outcome.outcome, result.outcome.checksum) == ("accepted", "verified")


# --- step d ---------------------------------------------------------------


async def test_d_held_revision_is_unchanged_and_claims_are_refreshed(
    engine, dataset_id, receive, receive_and_land
):
    await receive_and_land(memory("r1", consent="implicit", risk="none"))

    # Held is decided without comparing content.
    result = await receive(memory("r1", body="different", consent="explicit"))

    assert result.outcome.outcome == "unchanged"
    assert result.revision_id is None and result.data_id is None
    [row] = (await _revisions(engine, dataset_id)).values()
    assert (row.consent, row.risk) == ("explicit", "none")
    assert "consent" not in row.envelope and "risk" not in row.envelope


async def test_d_superseded_history_is_held_too(receive, receive_and_land):
    await receive_and_land(memory("r1"))
    await receive_and_land(memory("r2", "r1"))

    assert (await receive(memory("r1"))).outcome.outcome == "unchanged"


# --- step e ---------------------------------------------------------------


async def test_e_revision_a_head_supersedes_by_parents_is_stale(
    engine, dataset_id, receive, receive_and_land
):
    await receive_and_land(memory("r2", "r1"))

    result = await receive(memory("r1"))

    assert result.outcome.outcome == "stale"
    assert result.revision_id is None
    assert set(await _revisions(engine, dataset_id)) == {"r2"}


async def test_e_revision_in_a_heads_ancestors_is_stale(receive, receive_and_land):
    await receive_and_land(memory("r4", "r3", ancestors=["r3", "r2", "r1"]))

    assert (await receive(memory("r1"))).outcome.outcome == "stale"
    assert (await receive(memory("r2", "r1"))).outcome.outcome == "stale"


async def test_e_stale_through_held_history(receive, receive_and_land):
    await receive_and_land(memory("r2", "r1"))
    await receive_and_land(memory("r3", "r2"))

    assert (await receive(memory("r1"))).outcome.outcome == "stale"


# --- step f ---------------------------------------------------------------


async def test_f_superseding_without_delete_is_forbidden(
    engine, dataset_id, receive, receive_and_land
):
    await receive_and_land(memory("r1"))

    result = await receive(memory("r2", "r1"), can_delete=False)

    assert (result.outcome.outcome, result.outcome.reason) == ("rejected", "forbidden")
    rows = await _revisions(engine, dataset_id)
    assert set(rows) == {"r1"} and rows["r1"].is_head


async def test_f_does_not_stop_a_revision_that_supersedes_nothing(receive, receive_and_land):
    await receive_and_land(memory("r1"))

    assert (await receive(memory("rx"), can_delete=False)).outcome.outcome == "branched"


# --- step g ---------------------------------------------------------------


async def test_g_first_revision_is_accepted_and_stored_unlanded(engine, dataset_id, receive):
    received = memory(
        "r1",
        scope=["team:paper"],
        access={"owner": "jordan"},
        consent="explicit",
        ancestors=["r0"],
        **{"x.vendor": {"kept": 1}},
    )
    received = received.model_copy(update={"checksum": memory_checksum(received)})

    result = await receive(received)

    assert result.outcome == RecordOutcome(
        kind="memory",
        origin=ORIGIN,
        identifier=IDENTIFIER,
        rev="r1",
        outcome="accepted",
        checksum="verified",
    )
    assert result.data_id == revision_data_id(dataset_id, ORIGIN, IDENTIFIER, "r1")
    assert result.superseded_data_ids == []
    [row] = (await _revisions(engine, dataset_id)).values()
    assert row.id == result.revision_id
    assert (row.landed, row.is_head, row.emptied) == (False, True, False)
    assert row.imported_at is not None and row.fingerprint is None
    assert row.minted_access == {"scope": ["team:paper"], "access": {"owner": "jordan"}}
    assert row.checksum == received.checksum
    assert (row.consent, row.ancestors, row.parents) == ("explicit", ["r0"], [])
    assert "body" not in row.envelope
    assert row.envelope["x.vendor"] == {"kept": 1}
    assert row.envelope["created_at"] == "2026-11-01T10:00:00Z"


async def test_g_successor_supersedes_its_parent(
    engine, dataset_id, receive, receive_and_land, land
):
    first = await receive_and_land(memory("r1"))

    result = await receive(memory("r2", "r1"))

    assert result.outcome.outcome == "accepted"
    assert result.superseded_data_ids == [first.data_id]
    await land(result)
    rows = await _revisions(engine, dataset_id)
    assert (rows["r1"].is_head, rows["r1"].data_id) == (False, None)
    assert (rows["r2"].is_head, rows["r2"].landed) == (True, True)
    assert rows["r2"].fingerprint is not None
    # A landed import that nobody edited is not a local change.
    assert (await sync_local_revisions(dataset_id)).revised == 0


async def test_g_concurrent_revisions_branch_under_one_conflict(
    engine, dataset_id, receive_and_land
):
    await receive_and_land(memory("r1"))

    second = await receive_and_land(memory("r2a", "r1"))
    third = await receive_and_land(memory("r2b", "r1"))
    fourth = await receive_and_land(memory("r2c", "r1"))

    assert second.outcome.outcome == "accepted"
    assert third.outcome.outcome == "branched"
    assert third.outcome.heads == ["r2a", "r2b"]
    assert third.outcome.conflict_id
    assert fourth.outcome.heads == ["r2a", "r2b", "r2c"]
    assert fourth.outcome.conflict_id == third.outcome.conflict_id
    assert fourth.superseded_data_ids == []
    heads = await list_heads(dataset_id)
    assert {head.conflict_id for head in heads} == {third.outcome.conflict_id}


async def test_memory_origin_wins_over_the_manifests(engine, dataset_id, receive):
    await receive(memory("r1", origin="store:elsewhere"))
    await receive(memory("r1"))

    async with engine.get_async_session() as session:
        origins = set(await session.scalars(select(MemoryRevision.origin)))
    assert origins == {"store:elsewhere", ORIGIN}


# --- receiver-minted rev ---------------------------------------------------


async def test_revless_memory_gets_a_rev_minted_from_its_content(receive, receive_and_land):
    first = await receive_and_land(memory(None))

    again = await receive(memory(None, consent="explicit", scope=["anything"]))
    changed = await receive(memory(None, body="Status updates move to Monday"))

    assert first.outcome.rev == received_rev(memory(None), ORIGIN)
    assert again.outcome.outcome == "unchanged"
    assert again.outcome.rev == first.outcome.rev
    # An OMP payload's rev-less change does not replace what is held.
    assert changed.outcome.outcome == "branched"
    assert changed.outcome.rev != first.outcome.rev


async def test_revless_adapter_record_supersedes_the_head(
    engine, dataset_id, receive, receive_and_land
):
    first = await receive_and_land(memory(None), revless_supersedes=True)

    forbidden = await receive(
        memory(None, body="changed"), can_delete=False, revless_supersedes=True
    )
    changed = await receive(memory(None, body="changed"), revless_supersedes=True)

    assert (forbidden.outcome.outcome, forbidden.outcome.reason) == ("rejected", "forbidden")
    assert changed.outcome.outcome == "accepted"
    assert changed.superseded_data_ids == [first.data_id]
    rows = await _revisions(engine, dataset_id)
    assert rows[changed.outcome.rev].parents == [first.outcome.rev]


# --- skipped edits, history, replay -----------------------------------------


async def test_skipped_edits_are_bridged_by_ancestors(engine, dataset_id, receive_and_land):
    first = await receive_and_land(memory("r1"))

    result = await receive_and_land(memory("r4", "r3", ancestors=["r3", "r2", "r1"]))

    assert result.outcome.outcome == "accepted"
    assert result.superseded_data_ids == [first.data_id]
    assert [head.rev for head in await list_heads(dataset_id)] == ["r4"]


async def test_skipped_edits_without_ancestors_are_concurrent(receive_and_land):
    await receive_and_land(memory("r1"))

    result = await receive_and_land(memory("r4", "r3"))

    assert result.outcome.outcome == "branched"
    assert result.outcome.heads == ["r1", "r4"]


async def test_history_payload_ends_with_one_head(engine, dataset_id, receive_and_land):
    outcomes = [
        (await receive_and_land(received)).outcome.outcome
        for received in (
            memory("r1"),
            memory("r2", "r1", ancestors=["r1"]),
            memory("r3", "r2", ancestors=["r2", "r1"]),
        )
    ]

    assert outcomes == ["accepted", "accepted", "accepted"]
    rows = await _revisions(engine, dataset_id)
    assert {rev: row.is_head for rev, row in rows.items()} == {
        "r1": False,
        "r2": False,
        "r3": True,
    }
    assert [rev for rev, row in rows.items() if row.data_id is not None] == ["r3"]


async def test_history_received_newest_first_keeps_the_newest(receive, receive_and_land):
    await receive_and_land(memory("r3", "r2", ancestors=["r2", "r1"]))

    assert (await receive(memory("r2", "r1", ancestors=["r1"]))).outcome.outcome == "stale"
    assert (await receive(memory("r1"))).outcome.outcome == "stale"


async def test_interrupted_landing_is_replayed(engine, dataset_id, receive, receive_and_land, land):
    first = await receive_and_land(memory("r1"))
    crashed = await receive(memory("r2", "r1"))

    # Nothing of a revision that has not landed is touched by a local pass,
    # and the head it superseded keeps its Data row: until r2 lands, that row
    # is the only content the store holds of the memory.
    sync = await sync_local_revisions(dataset_id)
    replayed = await receive(memory("r2", "r1"))

    assert sync.removed == 0 and sync.awaiting_erasure == []
    assert replayed.outcome == crashed.outcome
    assert replayed.revision_id == crashed.revision_id
    assert replayed.data_id == crashed.data_id
    assert replayed.superseded_data_ids == [first.data_id]
    await land(replayed)
    assert (await receive(memory("r2", "r1"))).outcome.outcome == "unchanged"
    assert len(await _revisions(engine, dataset_id)) == 2
    assert (await sync_local_revisions(dataset_id)).awaiting_erasure == []


async def test_revision_superseded_before_it_landed_has_nothing_to_land(
    engine, dataset_id, receive
):
    first = await receive(memory("r1"))
    second = await receive(memory("r2", "r1", body="Status updates move to Monday"))
    assert second.superseded_data_ids == [first.data_id]

    # The caller found no Data row to erase: r1 never landed.
    await confirm_erased(dataset_id, second.superseded_data_ids)
    again = await receive(memory("r1"))

    assert again.outcome.outcome == "unchanged"
    assert again.revision_id is None


async def test_landing_needs_the_data_row_and_erasure_needs_it_gone(
    dataset_id, receive, receive_and_land
):
    first = await receive_and_land(memory("r1"))
    result = await receive(memory("r2", "r1"))

    with pytest.raises(ValueError, match="no Data row"):
        await mark_landed(result.revision_id)
    with pytest.raises(ValueError, match="still exist"):
        await confirm_erased(dataset_id, [first.data_id])


async def test_local_edit_of_a_landed_import_is_a_local_child(
    engine, dataset_id, data_rows, receive_and_land
):
    landed = await receive_and_land(memory("r1", **{"x.vendor": 1}))

    await data_rows.change(landed.data_id, node_set=["edited"])
    result = await sync_local_revisions(dataset_id)

    assert result.revised == 1
    [head] = await list_heads(dataset_id)
    assert (head.origin, head.identifier, head.parents) == (ORIGIN, IDENTIFIER, ["r1"])
    assert head.imported_at is None and head.checksum is None and head.minted_access is None
    assert head.envelope["x.vendor"] == 1
    assert head.envelope["created_at"] == "2026-11-01T10:00:00Z"


async def test_local_delete_of_one_of_two_heads_keeps_the_other(
    engine, dataset_id, data_rows, receive_and_land
):
    await receive_and_land(memory("r1"))
    kept = await receive_and_land(memory("r2a", "r1"))
    deleted = await receive_and_land(memory("r2b", "r1"))

    await data_rows.remove(deleted.data_id)
    result = await sync_local_revisions(dataset_id)

    assert result.removed == 1
    rows = await _revisions(engine, dataset_id)
    assert set(rows) == {"r1", "r2a"}
    assert rows["r2a"].is_head and rows["r2a"].conflict_id is None
    assert rows["r2a"].data_id == kept.data_id
    assert rows["r1"].is_head is False

    await data_rows.remove(kept.data_id)
    await sync_local_revisions(dataset_id)

    assert await _revisions(engine, dataset_id) == {}
    assert await list_tombstones(dataset_id) == []


# --- tombstones -------------------------------------------------------------


async def test_rev_tombstone_empties_the_head_and_keeps_it(
    engine, dataset_id, data_rows, receive, receive_and_land
):
    await receive_and_land(memory("r1"))
    head = await receive_and_land(memory("r2", "r1", consent="explicit"))

    result = await receive_tombstone(
        dataset_id, _tombstone("r2"), default_origin=ORIGIN, can_delete=True
    )

    assert (result.outcome.kind, result.outcome.outcome) == ("tombstone", "accepted")
    assert result.data_ids == [head.data_id]
    rows = await _revisions(engine, dataset_id)
    emptied = rows["r2"]
    assert (emptied.emptied, emptied.is_head) == (True, True)
    assert emptied.envelope is None and emptied.minted_access is None
    assert (emptied.checksum, emptied.fingerprint, emptied.consent, emptied.risk) == (
        None,
        None,
        None,
        None,
    )
    assert emptied.parents == ["r1"]
    # No earlier revision becomes current again.
    assert rows["r1"].is_head is False
    assert (await sync_local_revisions(dataset_id)).awaiting_erasure == [head.data_id]

    await data_rows.remove(head.data_id)
    await confirm_erased(dataset_id, result.data_ids)

    rows = await _revisions(engine, dataset_id)
    assert rows["r2"].data_id is None and rows["r2"].is_head
    assert (await receive(memory("r2", "r1"))).outcome.reason == "forgotten"
    # A revision written over the emptied one is an ordinary revision.
    successor = await receive(memory("r3", "r2"))
    assert successor.outcome.outcome == "accepted"


async def test_identifier_tombstone_drops_every_revision(
    engine, dataset_id, data_rows, receive, receive_and_land
):
    await receive_and_land(memory("r1"))
    first = await receive_and_land(memory("r2a", "r1"))
    second = await receive_and_land(memory("r2b", "r1"))

    result = await receive_tombstone(
        dataset_id,
        _tombstone(reason="user_request", forgotten_at="2026-12-01T00:00:00Z"),
        default_origin=ORIGIN,
        can_delete=True,
    )

    assert sorted(result.data_ids, key=str) == sorted([first.data_id, second.data_id], key=str)
    rows = await _revisions(engine, dataset_id)
    assert set(rows) == {"r2a", "r2b"}
    assert all(row.emptied and row.envelope is None for row in rows.values())

    await data_rows.remove(*result.data_ids)
    await confirm_erased(dataset_id, result.data_ids)

    assert await _revisions(engine, dataset_id) == {}
    assert (await receive(memory("r9"))).outcome.reason == "forgotten"
    assert (await sync_local_revisions(dataset_id)).minted == 0


async def test_interrupted_erasure_is_finished_by_the_local_pass(
    engine, dataset_id, data_rows, receive_and_land
):
    head = await receive_and_land(memory("r1"))
    result = await receive_tombstone(
        dataset_id, _tombstone(), default_origin=ORIGIN, can_delete=True
    )

    await data_rows.remove(*result.data_ids)
    sync = await sync_local_revisions(dataset_id)

    assert result.data_ids == [head.data_id]
    assert (sync.removed, sync.awaiting_erasure) == (0, [])
    assert await _revisions(engine, dataset_id) == {}


async def test_tombstone_of_an_unknown_memory_is_stored_and_travels(dataset_id):
    received = _tombstone(
        "r7",
        checksum="sha256:abc",
        forgotten_at="2026-12-01T00:00:00Z",
        reason="user_request",
        provenance=[{"id": "user:jordan", "kind": "human", "contribution": "forgot"}],
        **{"x.vendor": {"kept": True}},
    )

    first = await receive_tombstone(dataset_id, received, default_origin=ORIGIN, can_delete=True)
    second = await receive_tombstone(dataset_id, received, default_origin=ORIGIN, can_delete=True)
    whole = await receive_tombstone(
        dataset_id, _tombstone(), default_origin=ORIGIN, can_delete=True
    )

    assert (first.outcome.outcome, second.outcome.outcome, whole.outcome.outcome) == (
        "accepted",
        "unchanged",
        "accepted",
    )
    assert first.data_ids == []
    tombstones = [tombstone.to_wire() for tombstone in await list_tombstones(dataset_id)]
    assert len(tombstones) == 2
    assert {"origin": ORIGIN, **received.to_wire()} in tombstones
    assert {"origin": ORIGIN, "identifier": IDENTIFIER} in tombstones


async def test_tombstone_without_delete_is_forbidden_and_not_stored(
    engine, dataset_id, receive, receive_and_land
):
    await receive_and_land(memory("r1"))

    result = await receive_tombstone(
        dataset_id, _tombstone(), default_origin=ORIGIN, can_delete=False
    )

    assert (result.outcome.outcome, result.outcome.reason) == ("rejected", "forbidden")
    assert result.data_ids == []
    assert await list_tombstones(dataset_id) == []
    assert (await receive(memory("r1"))).outcome.outcome == "unchanged"


# --- conflicts --------------------------------------------------------------


RESOLVER = OMPContributor(id="user:jordan", kind="human", contribution="approved")


async def test_resolution_revision_closes_a_conflict(
    engine, dataset_id, data_rows, receive, receive_and_land
):
    await receive_and_land(memory("r1"))
    kept = await receive_and_land(memory("r2a", "r1", **{"x.vendor": 1}))
    lost = await receive_and_land(memory("r2b", "r1"))
    assert lost.outcome.conflict_id

    resolved = await resolve_conflict(dataset_id, ORIGIN, IDENTIFIER, "r2a", RESOLVER)

    assert resolved.superseded_data_ids == [lost.data_id]
    [head] = await list_heads(dataset_id)
    assert head.rev == resolved.rev
    assert head.parents == ["r2a", "r2b"]
    assert head.conflict_id is None
    assert head.data_id == kept.data_id
    assert head.imported_at is None and head.landed
    assert head.envelope["provenance"] == [RESOLVER.to_wire()]
    assert head.envelope["x.vendor"] == 1

    await data_rows.remove(*resolved.superseded_data_ids)
    await confirm_erased(dataset_id, resolved.superseded_data_ids)

    rows = await _revisions(engine, dataset_id)
    assert [rev for rev, row in rows.items() if row.data_id is not None] == [resolved.rev]
    assert (await sync_local_revisions(dataset_id)).revised == 0
    assert (await receive(memory("r2b", "r1"))).outcome.outcome == "unchanged"
    with pytest.raises(ValueError, match="no conflict"):
        await resolve_conflict(dataset_id, ORIGIN, IDENTIFIER, resolved.rev, RESOLVER)


async def test_received_resolution_closes_a_conflict(dataset_id, receive_and_land):
    await receive_and_land(memory("r2a"))
    await receive_and_land(memory("r2b"))

    result = await receive_and_land(memory("r3", "r2a", "r2b"))

    assert result.outcome.outcome == "accepted"
    [head] = await list_heads(dataset_id)
    assert (head.rev, head.conflict_id, head.parents) == ("r3", None, ["r2a", "r2b"])


async def test_resolution_must_keep_a_head(dataset_id, receive_and_land):
    await receive_and_land(memory("r1"))
    await receive_and_land(memory("r2a", "r1"))
    await receive_and_land(memory("r2b", "r1"))

    with pytest.raises(ValueError, match="not a head"):
        await resolve_conflict(dataset_id, ORIGIN, IDENTIFIER, "r1", RESOLVER)


# --- dataset deletion and the receipt ----------------------------------------


async def test_deleting_a_datasets_revisions_keeps_its_tombstones(
    engine, dataset_id, receive_and_land
):
    await receive_and_land(memory("r1"))
    await receive_tombstone(
        dataset_id,
        _tombstone(identifier="another"),
        default_origin=ORIGIN,
        can_delete=True,
    )
    other_dataset = uuid4()
    await receive_revision(other_dataset, memory("r1"), default_origin=ORIGIN, can_delete=True)

    await delete_dataset_revisions(dataset_id)

    assert await _revisions(engine, dataset_id) == {}
    assert len(await _revisions(engine, other_dataset)) == 1
    assert len(await list_tombstones(dataset_id)) == 1


async def test_receipt_keeps_one_outcome_per_record(receive):
    receipt = ImportReceipt()
    for index in range(2500):
        receipt.add(
            RecordOutcome(
                kind="memory",
                origin=ORIGIN,
                identifier=str(index),
                outcome="rejected",
                reason="invalid",
            )
        )
    receipt.add((await receive(memory("r1"))).outcome)
    receipt.add(RecordOutcome(kind="tombstone", origin=ORIGIN, identifier="t", outcome="unchanged"))

    assert len(receipt.records) == 2502
    assert receipt.counts() == {
        "memory.rejected.invalid": 2500,
        "memory.accepted": 1,
        "tombstone.unchanged": 1,
    }
    assert len(ImportReceipt.model_validate(receipt.model_dump(mode="json")).records) == 2502


# --- review fixes -----------------------------------------------------------


@pytest.mark.parametrize("imported", [None, "team:a", []])
@pytest.mark.parametrize("with_checksum", [True, False])
async def test_a_access_imported_that_is_not_an_object_is_invalid(
    engine, dataset_id, receive, imported, with_checksum
):
    fields = {"checksum": "sha256:" + "0" * 64} if with_checksum else {}

    result = await receive(memory(access={"imported": imported}, **fields))

    assert (result.outcome.outcome, result.outcome.reason) == ("rejected", "invalid")
    assert result.revision_id is None and await _revisions(engine, dataset_id) == {}


async def test_f_successor_of_an_emptied_head_needs_no_delete(
    engine, dataset_id, data_rows, receive, receive_and_land
):
    first = await receive_and_land(memory("r1"))
    forgotten = await receive_tombstone(
        dataset_id, _tombstone("r1"), default_origin=ORIGIN, can_delete=True
    )

    # Emptied, its Data row still there: replacing it would erase content.
    refused = await receive(memory("r2", "r1"), can_delete=False)
    assert (refused.outcome.outcome, refused.outcome.reason) == ("rejected", "forbidden")

    await data_rows.remove(first.data_id)
    await confirm_erased(dataset_id, forgotten.data_ids)
    result = await receive(memory("r2", "r1"), can_delete=False)

    assert result.outcome.outcome == "accepted" and result.superseded_data_ids == []
    rows = await _revisions(engine, dataset_id)
    assert rows["r2"].is_head and rows["r1"].emptied and not rows["r1"].is_head


async def test_f_successor_of_an_unlanded_head_needs_no_delete(
    engine, dataset_id, data_rows, receive
):
    first = await receive(memory("r1"), can_delete=False)

    second = await receive(memory("r2", "r1"), can_delete=False)

    assert second.outcome.outcome == "accepted"
    assert second.superseded_data_ids == [first.data_id]
    assert [head.rev for head in await list_heads(dataset_id)] == ["r2"]
    # The next local pass records that there was nothing to erase.
    await sync_local_revisions(dataset_id, [IDENTIFIER])
    assert (await _revisions(engine, dataset_id))["r1"].data_id is None


async def test_f_unlanded_head_whose_data_row_exists_still_needs_delete(
    engine, dataset_id, data_rows, receive
):
    # The importer died after add() and before mark_landed.
    first = await receive(memory("r1"))
    await data_rows.add(first.data_id)

    result = await receive(memory("r2", "r1"), can_delete=False)

    assert (result.outcome.outcome, result.outcome.reason) == ("rejected", "forbidden")
    assert [head.rev for head in await list_heads(dataset_id)] == ["r1"]


async def test_tombstone_keeps_nothing_derived_from_the_content(dataset_id):
    received = OMPTombstone.model_validate(
        {
            "identifier": IDENTIFIER,
            "checksum": "sha256:" + "a" * 64,
            "body": "SECRET",
            "title": "T",
            "tags": ["x"],
            "links": [{"rel": "about", "target": "other"}],
            "evidence": ["transcript#1"],
            "acme.case": "c-7",
        }
    )

    await receive_tombstone(dataset_id, received, default_origin=ORIGIN, can_delete=True)

    [tombstone] = await list_tombstones(dataset_id)
    assert tombstone.to_wire() == {
        "origin": ORIGIN,
        "identifier": IDENTIFIER,
        "acme.case": "c-7",
    }


async def test_rev_tombstone_keeps_its_checksum(dataset_id):
    checksum = "sha256:" + "a" * 64
    await receive_tombstone(
        dataset_id, _tombstone("r1", checksum=checksum), default_origin=ORIGIN, can_delete=True
    )

    [tombstone] = await list_tombstones(dataset_id)
    assert tombstone.to_wire()["checksum"] == checksum
