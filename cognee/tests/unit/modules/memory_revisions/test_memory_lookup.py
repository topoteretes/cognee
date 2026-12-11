"""``cognee.lookup``: one memory by identifier (RUNTIME.md 4.3).

The revision store, the file storage and the import are the real ones, on a
temporary SQLite database; the dataset authorization is a stand-in.
"""

import importlib
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

import cognee
from cognee.modules.memory_revisions.get_store_origin import get_store_origin
from cognee.modules.memory_revisions.record_forget import record_forget
from cognee.modules.memory_revisions.sync_local_revisions import sync_local_revisions
from cognee.modules.migration.import_source import _erase_data_rows
from cognee.modules.migration.sources.omp import OMPSource
from cognee.modules.users.exceptions import PermissionDeniedError
from cognee.tasks.ingestion.data_item import DataItem

add_module = importlib.import_module("cognee.api.v1.add")
data_methods = importlib.import_module("cognee.modules.data.methods")
relational_module = importlib.import_module("cognee.infrastructure.databases.relational")

pytestmark = pytest.mark.asyncio

FOREIGN = "store:11111111-1111-4111-8111-111111111111"
FIRST = "9b2e7c14-3f6a-4d1e-8a5b-2c7f9e0d4b31"
LOCAL = "imported"
NOT_FOUND = {"error": "not_found"}
# What a runtime surface never returns (RUNTIME.md 1.2).
NEVER_RETURNED = {"scope", "access", "checksum", "session_id"}


@pytest.fixture
def reader(store, engine, monkeypatch):
    """Look memories up as a user who may read ``readable`` (all datasets by default)."""
    state = SimpleNamespace(readable=None)

    async def get_authorized_existing_datasets(datasets, permission, user):
        assert permission == "read"
        readable = store.datasets if state.readable is None else state.readable
        if datasets and any(name not in readable for name in datasets):
            raise PermissionDeniedError("No read permission for all datasets requested.")
        return [
            SimpleNamespace(id=store.datasets[name])
            for name in readable
            if not datasets or name in datasets
        ]

    monkeypatch.setattr(
        data_methods, "get_authorized_existing_datasets", get_authorized_existing_datasets
    )
    monkeypatch.setattr(relational_module, "get_relational_engine", lambda: engine)

    async def lookup(identifier, rev=None, origin=None, **options):
        return await cognee.lookup(identifier, rev, origin, user=store.user, **options)

    state.lookup = lookup
    return state


async def remember(store, body: str, data_id=None, dataset_name: str = LOCAL, **fields):
    """Store a body as local work does, then mint its revision; returns (data id, identifier)."""
    data_id = data_id or uuid4()
    dataset_id = store.datasets.setdefault(dataset_name, uuid4())
    await add_module.add(
        [DataItem(data=body, literal_text=True, data_id=data_id, **fields)],
        dataset_id=dataset_id,
        user=store.user,
    )
    await sync_local_revisions(dataset_id)
    revisions = await store.revisions(dataset_id)
    (identifier,) = {row.identifier for row in revisions.values() if row.data_id == data_id}
    return data_id, identifier


def foreign_payload(tmp_path, memories=(), tombstones=()) -> OMPSource:
    path = tmp_path / f"payload-{uuid4()}.json"
    path.write_text(
        json.dumps(
            {
                "manifest": {
                    "protocol_version": "0.6",
                    "origin": FOREIGN,
                    "exported_at": "2026-11-02T09:00:00Z",
                    "intent": "copy",
                },
                "tombstones": list(tombstones),
                "memories": list(memories),
            }
        ),
        encoding="utf-8",
    )
    return OMPSource(path)


def foreign_memory(rev: str | None = "r1", body: str = "Status updates move to Friday", **fields):
    record = {
        "identifier": FIRST,
        "created_at": "2026-11-01T10:00:00Z",
        "media_type": "text/markdown",
        "body": body,
        **fields,
    }
    if rev is not None:
        record["rev"] = rev
    return record


async def test_own_memory_is_returned_in_the_runtime_shape(store, reader):
    _, identifier = await remember(
        store, "line one\r\nline two\r\n", label="Notes", node_set=["team"]
    )

    answer = await reader.lookup(identifier)

    (entry,) = answer["results"]
    assert set(entry) == {"memory"}  # one head: no conflict
    memory = entry["memory"]
    assert memory["identifier"] == identifier
    assert memory["body"] == "line one\r\nline two\r\n"
    assert (memory["title"], memory["tags"], memory["media_type"]) == (
        "Notes",
        ["team"],
        "text/plain",
    )
    assert memory["rev"] and memory["created_at"]
    assert "origin" not in memory  # this store's own
    assert not NEVER_RETURNED & set(memory)
    # The same read by its pinned revision, and with the origin stated.
    assert await reader.lookup(identifier, memory["rev"]) == answer
    assert await reader.lookup(identifier, origin=await get_store_origin()) == answer


async def test_imported_memory_is_found_under_its_origin_only(store, reader, tmp_path):
    claimed = {"owner": "user:alice", "acl": {"ref": "team:paper", "version": 7}}
    await store.run(
        foreign_payload(
            tmp_path,
            [
                foreign_memory(
                    title="Status day",
                    scope=["team:paper"],
                    access=claimed,
                    consent="explicit",
                    links=[{"rel": "related", "target": str(uuid4())}],
                    **{"x.vendor": {"kept": 1}},
                )
            ],
        )
    )

    answer = await reader.lookup(FIRST, origin=FOREIGN)

    (entry,) = answer["results"]
    memory = entry["memory"]
    assert (memory["identifier"], memory["rev"], memory["origin"]) == (FIRST, "r1", FOREIGN)
    assert (memory["title"], memory["consent"], memory["media_type"]) == (
        "Status day",
        "explicit",
        "text/markdown",
    )
    assert memory["body"] == "Status updates move to Friday"
    assert memory["x.vendor"] == {"kept": 1}
    # A plain read: links are returned as held, not followed and not flagged.
    assert len(memory["links"]) == 1 and "dangling" not in memory["links"][0]
    # The exporter's scope and access are its claims: never returned.
    assert not NEVER_RETURNED & set(memory)
    # Without ``origin`` the identifier is looked for under this store's own.
    assert await reader.lookup(FIRST) == NOT_FOUND
    assert await reader.lookup(FIRST, origin="store:someone-else") == NOT_FOUND


async def test_one_entry_per_head_each_with_the_conflict(store, reader, tmp_path):
    await store.run(foreign_payload(tmp_path, [foreign_memory("r1")]))
    await store.run(foreign_payload(tmp_path, [foreign_memory("r2", "Status moves to Monday")]))

    answer = await reader.lookup(FIRST, origin=FOREIGN)

    assert sorted(entry["memory"]["rev"] for entry in answer["results"]) == ["r1", "r2"]
    (conflict,) = {entry["conflict"] for entry in answer["results"]}
    assert conflict
    # A pinned revision is that head alone, still marked as in conflict.
    (pinned,) = (await reader.lookup(FIRST, "r2", FOREIGN))["results"]
    assert (pinned["memory"]["body"], pinned["conflict"]) == ("Status moves to Monday", conflict)


async def test_superseded_and_unknown_revisions_are_not_found(store, reader, tmp_path):
    await store.run(foreign_payload(tmp_path, [foreign_memory("r1")]))
    await store.run(
        foreign_payload(
            tmp_path,
            [
                foreign_memory(
                    "r2",
                    "Status moves to Monday",
                    links=[{"rel": "supersedes", "target": FIRST, "rev": "r1"}],
                )
            ],
        )
    )

    (head,) = (await reader.lookup(FIRST, origin=FOREIGN))["results"]

    assert (head["memory"]["rev"], head["memory"]["ancestors"]) == ("r2", ["r1"])
    assert "conflict" not in head
    # The content of a superseded revision was erased with its Data row.
    assert await reader.lookup(FIRST, "r1", FOREIGN) == NOT_FOUND
    assert await reader.lookup(FIRST, "never-existed", FOREIGN) == NOT_FOUND
    assert await reader.lookup(str(uuid4())) == NOT_FOUND


async def test_local_edit_is_served_under_a_new_rev(store, reader):
    data_id, identifier = await remember(store, "Status updates move to Friday")
    (before,) = (await reader.lookup(identifier))["results"]

    # A local edit keeps the Data row; no export or import has run since.
    await add_module.add(
        [DataItem(data="Status updates move to Monday", literal_text=True, data_id=data_id)],
        dataset_id=store.datasets[LOCAL],
        user=store.user,
    )
    (after,) = (await reader.lookup(identifier))["results"]

    assert after["memory"]["body"] == "Status updates move to Monday"
    assert after["memory"]["rev"] != before["memory"]["rev"]
    assert after["memory"]["ancestors"] == [before["memory"]["rev"]]
    assert await reader.lookup(identifier, before["memory"]["rev"]) == NOT_FOUND


async def test_forgotten_memory_and_emptied_revision_are_not_found(store, reader, tmp_path):
    data_id, identifier = await remember(store, "Status updates move to Friday")
    user = SimpleNamespace(id=store.user.id, parent_user_id=None)
    forgotten = await record_forget(
        store.datasets[LOCAL], data_id, forgotten_by=user, reason="user_request"
    )
    await _erase_data_rows(store.datasets[LOCAL], forgotten.data_ids, store.user)

    assert await reader.lookup(identifier) == NOT_FOUND

    # A tombstone for one revision empties it; the head serves no content.
    await store.run(foreign_payload(tmp_path, [foreign_memory("r1")]))
    await store.run(foreign_payload(tmp_path, tombstones=[{"identifier": FIRST, "rev": "r1"}]))
    assert await reader.lookup(FIRST, origin=FOREIGN) == NOT_FOUND
    assert await reader.lookup(FIRST, "r1", FOREIGN) == NOT_FOUND


async def test_unauthorized_read_is_the_same_answer_as_unknown(store, reader):
    _, identifier = await remember(store, "Status updates move to Friday")
    _, other = await remember(store, "Bob joined the platform team", dataset_name="private")
    assert "results" in await reader.lookup(other)

    reader.readable = [LOCAL]

    unknown = await reader.lookup(str(uuid4()))
    assert unknown == NOT_FOUND
    # Held, but only in a dataset the caller may not read.
    assert await reader.lookup(other) == unknown
    assert await reader.lookup(other, datasets=["private"]) == unknown
    assert "results" in await reader.lookup(identifier)
    # A caller who may read nothing.
    reader.readable = []
    assert await reader.lookup(identifier) == unknown


async def test_datasets_narrow_the_read(store, reader, tmp_path):
    await store.run(foreign_payload(tmp_path, [foreign_memory("r1")]), dataset_name="b")
    await store.run(foreign_payload(tmp_path, [foreign_memory("r1")]), dataset_name="c")

    # The same revision held in two readable datasets is one entry.
    (entry,) = (await reader.lookup(FIRST, origin=FOREIGN))["results"]

    assert entry["memory"]["rev"] == "r1"
    assert await reader.lookup(FIRST, origin=FOREIGN, datasets=["b"]) == {"results": [entry]}
    assert await reader.lookup(FIRST, origin=FOREIGN, datasets=[LOCAL]) == NOT_FOUND


async def test_revision_whose_body_has_not_landed_is_unavailable(store, reader, tmp_path):
    store.crash_in_add = True
    with pytest.raises(RuntimeError):
        await store.run(foreign_payload(tmp_path, [foreign_memory("r1")]))

    assert await reader.lookup(FIRST, origin=FOREIGN) == {"error": "unavailable"}

    await store.run(foreign_payload(tmp_path, [foreign_memory("r1")]))
    assert "results" in await reader.lookup(FIRST, origin=FOREIGN)
