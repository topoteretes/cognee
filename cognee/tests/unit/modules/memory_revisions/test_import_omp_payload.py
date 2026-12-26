"""Importing an Open Memory Protocol payload end to end.

The revision store runs for real against the temporary database of
``conftest.py``. The sinks around it are stand-ins that keep its contract:
``add`` writes the Data rows and stores each body through the real local file
storage, ``datasets.delete_data`` removes Data rows, ``cognify`` records its
call, and the dataset and permission lookups answer from the test's state.
"""

import json
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import select

from cognee.infrastructure.files.utils.get_data_file_path import get_data_file_path
from cognee.modules.data.models import Data
from cognee.modules.engine.models import EntityType
from cognee.modules.memory_revisions.identity import revision_data_id
from cognee.modules.memory_revisions.queries import list_heads, list_tombstones
from cognee.modules.memory_revisions.sync_local_revisions import sync_local_revisions
from cognee.modules.memory_revisions.withdrawals import list_withdrawals
from cognee.modules.migration.cogx import (
    DERIVED_FROM_FIELD,
    COGXArchiveWriter,
    COGXEntity,
    COGXFact,
    external_data_id,
)
from cognee.modules.migration.omp import (
    OMPManifest,
    OMPMemory,
    flatten_imported,
    memory_checksum,
    verify_memory,
)
from cognee.modules.migration.omp_bundle import GRAPH_DIRECTORY, write_bundle
from cognee.modules.migration.sources.omp import OMPSource
from cognee.modules.users.exceptions import PermissionDeniedError

pytestmark = pytest.mark.asyncio

ORIGIN = "store:11111111-1111-4111-8111-111111111111"
FIRST = "9b2e7c14-3f6a-4d1e-8a5b-2c7f9e0d4b31"
SECOND = "4a1d0c52-7b3e-4f8a-9c6d-1e2f3a4b5c6d"
DATASET = "imported"


def memory(identifier: str = FIRST, rev: str | None = "r1", *parents: str, **fields) -> dict:
    """A memory record as an exporter writes it, with its checksum."""
    record = {
        "identifier": identifier,
        "created_at": "2026-11-01T10:00:00Z",
        "media_type": "text/plain",
        "body": "Status updates move to Friday",
        **fields,
    }
    if rev is not None:
        record["rev"] = rev
    if parents:
        record["links"] = [
            {"rel": "supersedes", "target": identifier, "rev": parent} for parent in parents
        ]
    record["checksum"] = memory_checksum(OMPMemory.model_validate(record))
    return record


def manifest(**fields) -> dict:
    return {
        "protocol_version": "0.6",
        "origin": ORIGIN,
        "exported_at": "2026-11-02T09:00:00Z",
        "intent": "copy",
        **fields,
    }


@pytest.fixture
def payload(tmp_path):
    """Write an inline payload file and open it as a source."""

    def _payload(
        memories=(), tombstones=(), mode="preserve", withdrawals=(), **manifest_fields
    ) -> OMPSource:
        path = tmp_path / f"payload-{uuid4()}.json"
        path.write_text(
            json.dumps(
                {
                    "manifest": manifest(**manifest_fields),
                    "tombstones": list(tombstones),
                    "withdrawals": list(withdrawals),
                    "memories": list(memories),
                }
            ),
            encoding="utf-8",
        )
        return OMPSource(path, mode=mode)

    return _payload


def stored_bytes(row: Data) -> bytes:
    return Path(get_data_file_path(row.original_data_location)).read_bytes()


def outcomes(result) -> list[tuple]:
    return [
        (record.kind, record.identifier, record.rev, record.outcome, record.reason)
        for record in result.receipt.records
    ]


async def test_import_lands_each_memory_and_reports_it(store, dataset_id, payload):
    result = await store.run(
        payload(
            [
                memory(FIRST, title="Standup", tags=["team", "rituals"]),
                memory(SECOND, body="Deploys freeze on Thursday"),
            ]
        )
    )

    assert result.status == "completed"
    assert result.dataset_id == str(dataset_id)
    assert result.items_processed == 2
    assert result.receipt.counts() == {"memory.accepted": 2}
    assert [record.checksum for record in result.receipt.records] == ["verified", "verified"]
    summary = result.items[-1]
    assert summary["kind"] == "migration_import"
    assert summary["source_system"] == "omp"
    assert [record["outcome"] for record in summary["receipt"]["records"]] == ["accepted"] * 2

    rows = await store.data_rows()
    first = rows[revision_data_id(dataset_id, ORIGIN, FIRST, "r1")]
    assert first.label == "Standup"
    assert json.loads(first.node_set) == ["team", "rituals"]
    assert stored_bytes(first) == b"Status updates move to Friday"
    assert len(rows) == 2
    revisions = await store.revisions()
    assert all(revision.landed and revision.is_head for revision in revisions.values())
    assert all(revision.fingerprint for revision in revisions.values())
    assert store.cognify_calls == []


async def test_importing_twice_is_unchanged(store, payload):
    memories = [memory(FIRST), memory(SECOND, body="Deploys freeze on Thursday")]
    await store.run(payload(memories))

    again = await store.run(payload(memories))

    assert again.receipt.counts() == {"memory.unchanged": 2}
    assert again.items_processed == 0
    assert len(store.add_calls) == 1
    assert len(await store.data_rows()) == 2
    assert store.deleted == []


async def test_crash_between_revision_row_and_add_is_replayed(store, dataset_id, payload):
    store.crash_in_add = True
    with pytest.raises(RuntimeError):
        await store.run(payload([memory()]))

    revision = (await store.revisions())[f"{FIRST}:r1"]
    assert revision.landed is False
    assert await store.data_rows() == {}

    replayed = await store.run(payload([memory()]))

    assert outcomes(replayed) == [("memory", FIRST, "r1", "accepted", None)]
    revision = (await store.revisions())[f"{FIRST}:r1"]
    assert revision.landed is True
    assert revision.data_id == revision_data_id(dataset_id, ORIGIN, FIRST, "r1")
    assert list(await store.data_rows()) == [revision.data_id]


async def test_a_body_add_did_not_store_erases_nothing(store, payload):
    await store.run(payload([memory()]))
    held = list(await store.data_rows())

    store.add_stores_nothing = True
    with pytest.raises(ValueError, match="no Data row"):
        await store.run(payload([memory(FIRST, "r2", "r1", body="Status moves to Monday")]))

    assert list(await store.data_rows()) == held
    assert store.deleted == []


async def export_unchanged_heads(store, dataset_id, directory, origin) -> None:
    """What an exporter does with imported memories nobody edited (plan section 4).

    The envelope is replayed, the body is read back from the stored file in
    binary, the checksum is the one received and the minting origin's
    ``scope`` and ``access`` travel under ``access.imported``.
    """
    rows = await store.data_rows(dataset_id)
    memories = []
    for head in await list_heads(dataset_id):
        memories.append(
            OMPMemory.model_validate(
                {
                    **head.envelope,
                    "origin": head.origin,
                    "rev": head.rev,
                    "checksum": head.checksum,
                    "scope": [f"dataset:{dataset_id}"],
                    "access": {
                        "owner": "user:local",
                        "imported": flatten_imported(head.minted_access),
                    },
                    "body": stored_bytes(rows[head.data_id]).decode("utf-8"),
                }
            )
        )
    write_bundle(
        directory,
        OMPManifest(protocol_version="0.6", origin=origin, exported_at="2026-11-03T09:00:00Z"),
        memories,
        [],
    )


async def test_crlf_body_verifies_after_three_stores(store, dataset_id, payload, tmp_path):
    body = "line one\r\nline two\r\n\r\ntrailing space \r\n"
    minted = memory(body=body, scope=["team:paper"], access={"owner": "user:jordan"})

    arrived = await store.run(payload([minted]), dataset_name=DATASET)
    assert outcomes(arrived) == [("memory", FIRST, "r1", "accepted", None)]

    hops = [dataset_id]
    for name in ("store-b", "store-c"):
        bundle = tmp_path / name
        await export_unchanged_heads(store, hops[-1], bundle, f"store:{name}")
        carried = next(OMPSource(bundle).payload.memories())
        assert verify_memory(carried) == "verified"
        assert carried.body == body

        result = await store.run(OMPSource(bundle), dataset_name=name)

        assert outcomes(result) == [("memory", FIRST, "r1", "accepted", None)]
        assert result.receipt.records[0].checksum == "verified"
        hops.append(store.datasets[name])

    for hop in hops:
        (row,) = (await store.data_rows(hop)).values()
        assert stored_bytes(row) == body.encode("utf-8")
        (revision,) = (await store.revisions(hop)).values()
        assert revision.checksum == minted["checksum"]
        assert revision.origin == ORIGIN
        assert revision.minted_access == {
            "scope": ["team:paper"],
            "access": {"owner": "user:jordan"},
        }


async def test_importer_without_delete_cannot_erase_or_supersede(store, payload):
    await store.run(payload([memory(FIRST), memory(SECOND, body="Deploys freeze on Thursday")]))
    held = set(await store.data_rows())
    store.permissions = {"write", "share"}

    result = await store.run(
        payload(
            memories=[
                memory(FIRST, "r2", "r1", body="Status updates move to Monday"),
                memory(str(uuid4()), body="A memory that replaces nothing"),
            ],
            tombstones=[{"identifier": SECOND, "reason": "user_request"}],
        )
    )

    assert [(kind, outcome, reason) for kind, _, _, outcome, reason in outcomes(result)] == [
        ("tombstone", "rejected", "forbidden"),
        ("memory", "rejected", "forbidden"),
        ("memory", "accepted", None),
    ]
    assert store.deleted == []
    assert held < set(await store.data_rows())
    assert await list_tombstones(store.datasets[DATASET]) == []
    assert (await store.revisions())[f"{FIRST}:r1"].is_head is True


async def test_importer_without_share_lands_its_memories(store, payload):
    # Imported scope and access are claims and never grant anything, so landing
    # needs write on the target, as any other write does, and not share.
    store.permissions = {"write", "delete"}

    result = await store.run(payload([memory()]))

    assert result.receipt.counts() == {"memory.accepted": 1}


async def test_claimed_wide_scope_lands_in_the_target_dataset_only(
    store, engine, dataset_id, payload
):
    grants = {"org:all": {"version": 3, "grants": [{"principal": "org:all", "permission": "read"}]}}
    claimed_access = {
        "owner": "user:alice",
        "promotion": {"status": "promoted", "from": "user:alice", "by": "user:bob"},
        "acl": {"ref": "org:all", "version": 3},
    }

    result = await store.run(
        payload([memory(scope=["org:all"], access=claimed_access)], grants=grants)
    )

    assert outcomes(result) == [("memory", FIRST, "r1", "accepted", None)]
    assert {call.dataset_id for call in store.add_calls} == {dataset_id}
    assert store.datasets == {DATASET: dataset_id}
    async with engine.get_async_session() as session:
        assert set(await session.scalars(select(Data.dataset_id))) == {dataset_id}
    assert result.receipt.grants_seen == grants
    assert result.receipt.unmapped_principals == ["org:all", "user:alice", "user:bob"]
    (revision,) = (await store.revisions()).values()
    assert revision.minted_access == {"scope": ["org:all"], "access": claimed_access}
    # The row itself carries no scope: the claim lives on the revision only.
    (row,) = (await store.data_rows()).values()
    assert row.node_set is None and row.external_metadata is None


async def test_tombstones_apply_before_memories_and_withdrawals_erase_nothing(store, payload):
    await store.run(payload([memory(FIRST), memory(SECOND, body="Deploys freeze on Thursday")]))
    revisions = await store.revisions()
    first_row, second_row = revisions[f"{FIRST}:r1"].data_id, revisions[f"{SECOND}:r1"].data_id

    result = await store.run(
        payload(
            memories=[memory(FIRST, "r2", "r1", body="Status updates move to Monday")],
            tombstones=[
                {"identifier": FIRST, "forgotten_at": "2026-11-05T08:00:00Z", "reason": "legal"},
                {
                    "withdrawal": True,
                    "identifier": SECOND,
                    "space": "team:paper",
                    "at": "2026-11-05T08:00:00Z",
                },
            ],
        )
    )

    assert outcomes(result) == [
        ("tombstone", FIRST, None, "accepted", None),
        ("memory", FIRST, "r2", "rejected", "forgotten"),
    ]
    assert (result.receipt.withdrawals_stored, result.receipt.withdrawals_ignored) == (1, 0)
    assert store.deleted == [first_row]
    assert list(await store.data_rows()) == [second_row]
    assert list(await store.revisions()) == [f"{SECOND}:r1"]
    (tombstone,) = await list_tombstones(store.datasets[DATASET])
    assert (tombstone.identifier, tombstone.reason) == (FIRST, "legal")


async def test_withdrawals_are_kept_as_received_and_held_once(store, payload):
    await store.run(payload([memory(SECOND)]))
    among_tombstones = {
        "withdrawal": True,
        "identifier": SECOND,
        "space": "team:paper",
        "at": "2026-11-05T08:00:00Z",
        "by": "user:jordan",
        ".vendor.note": "kept",
    }
    of_another_origin = {
        "withdrawal": True,
        "origin": "store:22222222-2222-4222-8222-222222222222",
        "identifier": FIRST,
        "space": "org:all",
    }
    source = payload(
        tombstones=[among_tombstones],
        withdrawals=[of_another_origin, {"withdrawal": True, "identifier": FIRST}, "not a record"],
    )

    result = await store.run(source)
    again = await store.run(source)

    # Two well-formed records, two that are not; nothing is a tombstone.
    assert (result.receipt.withdrawals_stored, result.receipt.withdrawals_ignored) == (2, 2)
    assert again.receipt.withdrawals_stored == 2
    assert outcomes(result) == [] and store.deleted == []
    assert list(await store.revisions()) == [f"{SECOND}:r1"]
    assert await list_tombstones(store.datasets[DATASET]) == []
    # As received, with the payload's origin stated where the record gave none;
    # the second import of the same records stored nothing new.
    held = await list_withdrawals(store.datasets[DATASET])
    assert sorted(held, key=lambda record: record["identifier"]) == sorted(
        [{"origin": ORIGIN, **among_tombstones}, of_another_origin],
        key=lambda record: record["identifier"],
    )


@pytest.mark.parametrize("marker", ["true", 1, False, None])
async def test_a_malformed_withdrawal_marker_is_never_executed_as_a_forget(store, payload, marker):
    """RUNTIME.md 5.2 rule 4: a withdrawal erases nothing, however it is spelled."""
    await store.run(payload([memory(FIRST)]))
    rows = set(await store.data_rows())

    result = await store.run(
        payload(tombstones=[{"withdrawal": marker, "identifier": FIRST, "space": "team:x"}])
    )

    assert result.receipt.records == []
    assert (result.receipt.withdrawals_stored, result.receipt.withdrawals_ignored) == (0, 1)
    assert set(await store.data_rows()) == rows and store.deleted == []
    assert (await store.run(payload([memory(FIRST)]))).receipt.records[0].outcome == "unchanged"


async def test_successor_replaces_the_data_row_of_the_head_it_supersedes(store, payload):
    await store.run(payload([memory()]))
    old_row = (await store.revisions())[f"{FIRST}:r1"].data_id

    result = await store.run(
        payload([memory(FIRST, "r2", "r1", body="Status updates move to Monday")])
    )

    assert outcomes(result) == [("memory", FIRST, "r2", "accepted", None)]
    assert store.deleted == [old_row]
    revisions = await store.revisions()
    assert (revisions[f"{FIRST}:r1"].is_head, revisions[f"{FIRST}:r1"].data_id) == (False, None)
    (row,) = (await store.data_rows()).values()
    assert row.id == revisions[f"{FIRST}:r2"].data_id
    assert stored_bytes(row) == b"Status updates move to Monday"


async def test_history_payload_lands_only_the_newest_body(store, payload):
    history = [
        memory(FIRST, "r1"),
        memory(FIRST, "r2", "r1", body="Status updates move to Monday"),
        memory(FIRST, "r3", "r2", body="Status updates move to Tuesday", ancestors=["r2", "r1"]),
    ]

    result = await store.run(payload(history, selection="history"))

    assert [record.outcome for record in result.receipt.records] == ["accepted"] * 3
    assert result.items_processed == 1
    assert [item.data for call in store.add_calls for item in call.items] == [
        "Status updates move to Tuesday"
    ]
    (row,) = (await store.data_rows()).values()
    revisions = await store.revisions()
    assert row.id == revisions[f"{FIRST}:r3"].data_id
    assert [revision.rev for revision in revisions.values() if revision.is_head] == ["r3"]
    assert all(revision.data_id is None for revision in revisions.values() if not revision.is_head)

    again = await store.run(payload(history, selection="history"))

    assert again.receipt.counts() == {"memory.unchanged": 3}
    assert len(store.add_calls) == 1


async def test_a_received_memory_keeps_an_unsafe_integer_as_a_string(store, payload):
    # Canonical JSON cannot hold it, so no exporter checksummed it, and a
    # revision this store mints from it later must be checksummable.
    received = {
        "identifier": FIRST,
        "rev": "r1",
        "created_at": "2026-11-01T10:00:00Z",
        "media_type": "text/plain",
        "body": "Status updates move to Friday",
        "cognee.external_metadata": {"id": 2**63 - 1},
    }

    result = await store.run(payload([received]))

    assert result.receipt.counts() == {"memory.accepted": 1}
    (row,) = (await store.data_rows()).values()
    assert row.external_metadata["id"] == "9223372036854775807"


async def test_unsupported_and_failing_memories_are_rejected_one_by_one(store, payload):
    tampered = memory(SECOND, body="Deploys freeze on Thursday")
    tampered["body"] = "Deploys never freeze"
    encoded = memory(str(uuid4()))
    encoded.update(body="aGVsbG8=", body_encoding="base64")

    result = await store.run(payload([memory(FIRST), tampered, encoded]))

    assert result.receipt.counts() == {"memory.accepted": 1, "memory.rejected.invalid": 2}
    assert [record.checksum for record in result.receipt.records] == ["verified", "failed", None]
    assert len(await store.data_rows()) == 1


async def test_a_revless_memory_branches_beside_the_held_head(store, payload):
    await store.run(payload([memory()]))

    result = await store.run(payload([memory(FIRST, None, body="Status updates move to Monday")]))

    (record,) = result.receipt.records
    assert record.outcome == "branched"
    assert record.conflict_id and len(record.heads) == 2
    assert len(await store.data_rows()) == 2
    assert store.deleted == []


@pytest.mark.parametrize("mode", ["hybrid", "re-derive"])
async def test_deriving_modes_cognify_the_dataset(store, dataset_id, payload, mode):
    result = await store.run(
        payload([memory()], mode=mode),
        run_in_background=True,
        chunk_size=512,
        self_improvement=True,
    )

    assert result.status == "started"
    # The bodies are stored before the call returns, also in the background.
    assert (await store.revisions())[f"{FIRST}:r1"].landed is True

    # One background task cognifies, then improves, as remember() does.
    await result
    assert store.cognify_calls == [
        {
            "datasets": [dataset_id],
            "user": store.user,
            "run_in_background": False,
            "chunk_size": 512,
        }
    ]
    assert store.improve_calls == [{"dataset": dataset_id, "user": store.user}]
    assert result.pipeline_run_id is not None

    # A repeat cognifies again: the first run may have died before its cognify.
    await store.run(payload([memory()], mode=mode))
    assert len(store.cognify_calls) == 2


async def test_add_only_arguments_are_refused_before_anything_lands(store, payload):
    with pytest.raises(ValueError, match="importance_weight, preferred_loaders"):
        await store.run(
            payload([memory()], mode="hybrid"),
            importance_weight=0.9,
            preferred_loaders=["text_loader"],
        )

    assert await store.data_rows() == {}
    assert store.cognify_calls == []


async def test_preserve_mode_stores_without_cognify(store, payload):
    result = await store.run(payload([memory()], mode="preserve"), run_in_background=True)

    assert store.cognify_calls == []
    assert result.status == "completed"
    assert result.pipeline_run_id is None


async def test_federation_intent_is_refused_before_anything_is_applied(store, payload):
    source = payload([memory()], tombstones=[{"identifier": SECOND}], intent="federation")

    with pytest.raises(ValueError, match="federation"):
        await store.run(source)

    assert store.add_calls == []
    assert await store.revisions() == {}
    assert await list_tombstones(store.datasets[DATASET]) == []


async def test_record_file_mismatch_is_refused_before_anything_is_applied(store, tmp_path):
    bundle = tmp_path / "bundle"
    write_bundle(
        bundle,
        OMPManifest.model_validate(manifest()),
        [OMPMemory.model_validate(memory())],
        [],
    )
    tombstones_file = bundle / "tombstones.jsonl"
    tombstones_file.write_text(json.dumps({"identifier": SECOND}) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"tombstones\.jsonl"):
        await store.run(OMPSource(bundle))

    assert store.add_calls == []
    assert await store.revisions() == {}
    assert await list_tombstones(store.datasets[DATASET]) == []


# --- review fixes -----------------------------------------------------------


async def test_malformed_records_are_rejected_and_the_rest_is_applied(store, payload):
    await store.run(payload([memory(FIRST)]))
    good = memory(SECOND, body="Deploys freeze on Thursday")

    result = await store.run(
        payload(
            memories=[
                {"rev": "r9", "body": "names no memory"},
                {**memory(str(uuid4())), "tags": [1]},
                {**memory(str(uuid4())), "access": {"imported": None}},
                "not an object",
                good,
            ],
            tombstones=[
                {"rev": "r1"},
                {"identifier": FIRST},
                {"withdrawal": True, "identifier": SECOND},
            ],
        )
    )

    assert [(kind, outcome, reason) for kind, _, _, outcome, reason in outcomes(result)] == [
        ("tombstone", "rejected", "invalid"),
        ("tombstone", "accepted", None),
        ("memory", "rejected", "invalid"),
        ("memory", "rejected", "invalid"),
        ("memory", "rejected", "invalid"),
        ("memory", "rejected", "invalid"),
        ("memory", "accepted", None),
    ]
    nameless, bad_tags = result.receipt.records[2], result.receipt.records[3]
    assert (nameless.identifier, nameless.rev, nameless.origin) == (None, "r9", ORIGIN)
    assert "identifier" in nameless.detail and "tags.0" in bad_tags.detail
    assert result.receipt.withdrawals_ignored == 1
    assert list(await store.revisions()) == [f"{SECOND}:r1"]
    assert len(await store.data_rows()) == 1


async def test_rev_tombstone_does_not_erase_a_later_local_edit(store, engine, payload):
    await store.run(payload([memory(FIRST)]))
    [data_id] = await store.data_rows()
    async with engine.get_async_session() as session:
        (await session.get(Data, data_id)).raw_content_hash = "edited-locally"
        await session.commit()

    result = await store.run(payload(tombstones=[{"identifier": FIRST, "rev": "r1"}]))

    assert outcomes(result) == [("tombstone", FIRST, "r1", "accepted", None)]
    assert store.deleted == [] and list(await store.data_rows()) == [data_id]
    revisions = await store.revisions()
    assert revisions[f"{FIRST}:r1"].emptied and not revisions[f"{FIRST}:r1"].is_head
    [head] = await list_heads(store.datasets[DATASET])
    assert head.parents == ["r1"] and head.data_id == data_id and not head.emptied


async def test_tombstone_erases_a_row_imported_before_revisions_existed(
    store, engine, dataset_id, payload
):
    legacy = uuid4()
    async with engine.get_async_session() as session:
        session.add(
            Data(
                id=legacy,
                dataset_id=dataset_id,
                name="note",
                mime_type="text/plain",
                raw_content_hash="hash-1",
                owner_id=store.user.id,
                external_metadata={"external_system": "mem0", "external_id": "m-1"},
            )
        )
        await session.commit()
    identifier = str(external_data_id("mem0", "m-1"))

    result = await store.run(
        payload(tombstones=[{"identifier": identifier, "origin": "source:mem0"}])
    )

    assert outcomes(result) == [("tombstone", identifier, None, "accepted", None)]
    assert store.deleted == [legacy] and await store.data_rows() == {}
    synced = await sync_local_revisions(dataset_id)
    assert (synced.adopted, synced.minted) == (0, 0)
    assert await list_heads(dataset_id) == []


async def test_history_payload_lands_without_delete(store, payload):
    store.permissions = {"write", "share"}

    result = await store.run(
        payload(
            [
                memory(FIRST, "r1", body="Status updates are due Tuesdays"),
                memory(FIRST, "r2", "r1", body="Status updates move to Friday"),
            ]
        )
    )

    assert [(rev, outcome) for _, _, rev, outcome, _ in outcomes(result)] == [
        ("r1", "accepted"),
        ("r2", "accepted"),
    ]
    assert [head.rev for head in await list_heads(store.datasets[DATASET])] == ["r2"]
    [row] = (await store.data_rows()).values()
    assert stored_bytes(row) == b"Status updates move to Friday"


async def test_successor_of_a_forgotten_revision_lands_without_delete(store, payload):
    await store.run(payload([memory(FIRST)]))
    await store.run(payload(tombstones=[{"identifier": FIRST, "rev": "r1"}]))
    assert await store.data_rows() == {}
    store.permissions = {"write", "share"}

    result = await store.run(
        payload([memory(FIRST, "r2", "r1", body="Status updates move to Monday")])
    )

    assert outcomes(result) == [("memory", FIRST, "r2", "accepted", None)]
    [head] = await list_heads(store.datasets[DATASET])
    assert head.rev == "r2" and head.landed
    assert len(await store.data_rows()) == 1


# --- the graph extension of a Cognee bundle ---------------------------------

THIRD = "7c3f1e85-2a4b-4c6d-9e8f-0a1b2c3d4e5f"
ALICE = "9f4a531f-57f8-5ea5-a4fa-aad1f6b11884"
BOB = "3e7ced71-522d-5b6b-ad8e-cd221bb8579b"
CAROL = "8c41b8bd-ee37-5e72-bed1-0e3e9a20a94e"
SUMMARY = "6f5959d7-3b77-5970-b9f8-4ee66deee4eb"
LOOSE = "d345c41b-4f4e-5451-8224-b19d50dad32b"


def entity(external_id: str, name: str, *derived_from: dict, **fields) -> COGXEntity:
    return COGXEntity(
        external_system="cognee",
        external_id=external_id,
        name=name,
        derived_from=list(derived_from) or None,
        **fields,
    )


def fact(subject: str, predicate: str, target: str, *derived_from: dict) -> COGXFact:
    return COGXFact(
        external_system="cognee",
        external_id=f"{subject}:{predicate}:{target}",
        subject_ref=subject,
        predicate=predicate,
        object_ref=target,
        derived_from=list(derived_from) or None,
    )


def summary_node(node_id: str, text: str, *derived_from: dict) -> dict:
    node = {"id": node_id, "type": "TextSummary", "text": text}
    if derived_from:
        node[DERIVED_FROM_FIELD] = list(derived_from)
    return node


@pytest.fixture
def bundle(tmp_path):
    """Write a bundle directory with a graph extension and open it as a source."""

    def _bundle(memories, graph_records=(), raw_nodes=(), mode="preserve", **fields) -> OMPSource:
        directory = tmp_path / f"bundle-{uuid4()}"
        write_bundle(
            directory,
            OMPManifest.model_validate(manifest(**fields)),
            [OMPMemory.model_validate(record) for record in memories],
            [],
        )
        writer = COGXArchiveWriter(directory / GRAPH_DIRECTORY)
        for record in graph_records:
            writer.write(record)
        for node in raw_nodes:
            writer.write_raw_node(node)
        writer.close(write_manifest=False)
        return OMPSource(directory, mode=mode)

    return _bundle


def owner_maps(store) -> dict:
    owners = {}
    for flush in store.graph_flushes:
        owners.update(flush.owner_map)
    return owners


async def test_graph_elements_are_owned_by_the_memories_they_were_derived_from(
    store, dataset_id, bundle
):
    first, second = {"identifier": FIRST, "rev": "r1"}, {"identifier": SECOND}
    source = bundle(
        [memory(FIRST), memory(SECOND, body="Bob joined the platform team")],
        graph_records=[
            entity(ALICE, "Alice", first, second, entity_type="Person"),
            entity(BOB, "Bob", second),
            fact(ALICE, "knows", BOB, first, second),
            fact(BOB, "knows", ALICE, second),
        ],
        raw_nodes=[summary_node(SUMMARY, "Status updates move to Friday.", first)],
    )

    result = await store.run(source)

    first_row = revision_data_id(dataset_id, ORIGIN, FIRST, "r1")
    second_row = revision_data_id(dataset_id, ORIGIN, SECOND, "r1")
    assert set(await store.data_rows()) == {first_row, second_row}
    person = str(EntityType.id_for("Person"))
    assert owner_maps(store) == {
        SUMMARY: [first_row],
        ALICE: [first_row, second_row],
        BOB: [second_row],
        # The type node and the edge to it exist because Alice does.
        person: [first_row, second_row],
        (ALICE, person, "is_a"): [first_row, second_row],
        (ALICE, BOB, "knows"): [first_row, second_row],
        (BOB, ALICE, "knows"): [second_row],
    }
    # An edge two memories state is written once.
    edges = [edge[:3] for flush in store.graph_flushes for edge in flush.edges]
    assert sorted(str(source_id) for source_id, _, _ in edges) == sorted([ALICE, BOB])

    summary = result.items[-1]
    assert (summary["graph_nodes"], summary["graph_edges"]) == (4, 2)
    assert (summary["graph_skipped"], summary["graph_unattributed"]) == (0, 0)
    assert summary["record_counts"] == {"entity": 2, "fact": 2, "raw_node": 1}
    assert result.items_processed == 2 + 4


async def test_elements_of_memories_that_did_not_land_are_skipped_and_counted(store, bundle):
    rejected = memory(THIRD, body="Carol left")
    rejected["checksum"] = "sha256:" + "0" * 64
    first = {"identifier": FIRST, "rev": "r1"}
    source = bundle(
        [memory(FIRST), rejected],
        graph_records=[
            entity(ALICE, "Alice", first),
            # Derived from a memory that failed its checksum.
            entity(CAROL, "Carol", {"identifier": THIRD}),
            # Derived from a revision this store holds no head of.
            entity(BOB, "Bob", {"identifier": FIRST, "rev": "r0"}),
            # A memory of another origin, which was never imported.
            fact(ALICE, "knows", ALICE, {"identifier": FIRST, "origin": "store:other"}),
            # Its memory landed, but one endpoint was skipped.
            fact(ALICE, "knows", CAROL, first),
        ],
    )

    result = await store.run(source)

    assert outcomes(result) == [
        ("memory", FIRST, "r1", "accepted", None),
        ("memory", THIRD, "r1", "rejected", "invalid"),
    ]
    nodes = [node for flush in store.graph_flushes for node in flush.nodes]
    assert [str(node.id) for node in nodes] == [ALICE]
    assert [flush.edges for flush in store.graph_flushes] == [[]]
    summary = result.items[-1]
    assert summary["graph_skipped"] == 3
    assert summary["skipped_facts"] == 1
    assert (summary["graph_nodes"], summary["graph_edges"]) == (1, 0)


async def test_elements_naming_no_memory_stay_with_the_import_and_are_reported(store, bundle):
    first = {"identifier": FIRST, "rev": "r1"}
    source = bundle(
        [memory(FIRST)],
        graph_records=[entity(ALICE, "Alice", first), fact(LOOSE, "mentions", ALICE)],
        raw_nodes=[summary_node(LOOSE, "Nobody says where this came from.")],
    )

    result = await store.run(source)

    (import_item,) = {flush.import_item_id for flush in store.graph_flushes}
    owners = owner_maps(store)
    assert owners[LOOSE] == [import_item]
    assert owners[(LOOSE, ALICE, "mentions")] == [import_item]
    assert import_item not in owners[ALICE]
    assert import_item not in await store.data_rows()
    summary = result.items[-1]
    assert summary["graph_unattributed"] == 2
    assert summary["graph_skipped"] == 0


async def test_an_element_stays_owned_by_a_memory_that_is_unchanged(store, dataset_id, bundle):
    first = {"identifier": FIRST, "rev": "r1"}
    records = [entity(ALICE, "Alice", first)]
    await store.run(bundle([memory(FIRST)], graph_records=records))
    store.graph_flushes.clear()

    again = await store.run(bundle([memory(FIRST)], graph_records=records))

    assert outcomes(again) == [("memory", FIRST, "r1", "unchanged", None)]
    assert owner_maps(store) == {ALICE: [revision_data_id(dataset_id, ORIGIN, FIRST, "r1")]}


async def test_re_derive_leaves_the_graph_extension_out(store, bundle):
    source = bundle(
        [memory(FIRST)],
        graph_records=[entity(ALICE, "Alice", {"identifier": FIRST})],
        mode="re-derive",
    )

    result = await store.run(source)

    assert store.graph_flushes == [] and store.pipeline_calls == []
    assert len(store.cognify_calls) == 1
    assert [len(call.items) for call in store.add_calls] == [1]
    assert result.items[-1]["graph_nodes"] == 0


async def test_hybrid_imports_the_graph_and_cognifies(store, bundle):
    source = bundle(
        [memory(FIRST)],
        graph_records=[entity(ALICE, "Alice", {"identifier": FIRST})],
        mode="hybrid",
    )

    result = await store.run(source, graph_only=True)

    assert [flush.graph_only for flush in store.graph_flushes] == [True]
    assert len(store.cognify_calls) == 1
    summary = result.items[-1]
    assert summary["pipeline_run_id"] is not None
    assert result.pipeline_run_id not in (None, summary["pipeline_run_id"])


async def test_a_bundle_states_the_migration_revision_of_its_graph(bundle):
    source = bundle([], **{"cognee.migration_revision": "rekey_fork_document_ids"})

    assert source.migration_revision == "rekey_fork_document_ids"
    assert source.keeps_node_ids
