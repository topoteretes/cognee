"""``export_dataset(format="cogx")`` writes a COGX 1.0 bundle (plan section 4).

The revision store, the file storage and the import are the real ones, on a
temporary SQLite database; the graph engine, the dataset lookup and the
permission and space helpers are stand-ins.
"""

import asyncio
import importlib
import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import NAMESPACE_OID, UUID, uuid4, uuid5

import pytest
from sqlalchemy import select

from cognee.infrastructure.databases.exceptions import UnsupportedProvenanceCapability
from cognee.infrastructure.databases.provenance import (
    GRAPH_DELETE_MODE_GRAPH_PROVENANCE,
    GRAPH_DELETE_MODE_KEY,
    GRAPH_PROVENANCE_VERSION,
    GRAPH_PROVENANCE_VERSION_KEY,
    EdgeIdentity,
    make_chunk_source_ref_key,
    make_source_ref_key,
)
from cognee.infrastructure.files.utils.get_data_file_path import get_data_file_path
from cognee.modules.data.models import Data
from cognee.modules.graph.models import Edge, Node
from cognee.modules.memory_revisions.get_store_origin import get_store_origin
from cognee.modules.memory_revisions.record_forget import record_forget
from cognee.modules.memory_revisions.withdrawals import store_withdrawals
from cognee.modules.migration import export as export_module
from cognee.modules.migration.cogx import COGX_VERSION, read_archive
from cognee.modules.migration.export import COGX_EXPORT_COVERAGE, export_dataset
from cognee.modules.migration.import_source import _erase_data_rows
from cognee.modules.migration.omp import (
    OMPManifest,
    OMPMemory,
    OMPTombstone,
    memory_checksum,
    verify_memory,
)
from cognee.modules.migration.omp_bundle import GRAPH_DIRECTORY, write_bundle
from cognee.modules.migration.sources.omp import OMPSource, open_archive_source
from cognee.modules.users.permissions.methods.get_dataset_grants import DatasetGrants
from cognee.modules.users.permissions.methods.get_dataset_space import DatasetSpace
from cognee.tasks.ingestion.data_item import DataItem

add_module = importlib.import_module("cognee.api.v1.add")
context_module = importlib.import_module("cognee.context_global_variables")
data_methods = importlib.import_module("cognee.modules.data.methods")
graph_module = importlib.import_module("cognee.infrastructure.databases.graph")
permission_methods = importlib.import_module("cognee.modules.users.permissions.methods")
relational_module = importlib.import_module("cognee.infrastructure.databases.relational")
user_methods = importlib.import_module("cognee.modules.users.methods")

pytestmark = pytest.mark.asyncio

FOREIGN = "store:11111111-1111-4111-8111-111111111111"
FIRST = "9b2e7c14-3f6a-4d1e-8a5b-2c7f9e0d4b31"
SECOND = "4a1d0c52-7b3e-4f8a-9c6d-1e2f3a4b5c6d"
# The dataset the ``store`` fixture resolves to the ``dataset_id`` fixture.
LOCAL = "imported"

ALICE = "2e0a9b4c-0a1f-5c53-9f0b-5f0e3d1c7a11"
LOOSE = "d345c41b-4f4e-5451-8224-b19d50dad32b"
SECRET = "0c6c0f6e-5b7a-5a39-8f55-3b5e1f6f1a52"
CHUNK = "6f5959d7-3b77-5970-b9f8-4ee66deee4eb"


class FakeGraph:
    """A graph engine that stores its provenance: nodes, edges and their source refs."""

    def __init__(self, nodes=(), edges=(), node_refs=None, edge_refs=None):
        self.nodes, self.edges = list(nodes), list(edges)
        self.node_refs, self.edge_refs = node_refs or {}, edge_refs or {}

    async def get_graph_data(self):
        return self.nodes, self.edges

    async def get_graph_metadata(self):
        return {
            GRAPH_DELETE_MODE_KEY: GRAPH_DELETE_MODE_GRAPH_PROVENANCE,
            GRAPH_PROVENANCE_VERSION_KEY: GRAPH_PROVENANCE_VERSION,
        }

    async def find_node_source_refs_by_dataset(self, dataset_id):
        return self.node_refs

    async def find_edge_source_refs_by_dataset(self, dataset_id):
        return self.edge_refs


class LedgerGraph(FakeGraph):
    """A graph without provenance of its own: ownership is in the relational ledger."""

    async def get_graph_metadata(self):
        raise UnsupportedProvenanceCapability()


@pytest.fixture
def exporter(store, engine, monkeypatch):
    """Export one of the store's datasets, with stand-ins around the revision store."""
    state = SimpleNamespace(graph=FakeGraph(), grants=[("user:someone", "read")], grant_reads=0)

    @asynccontextmanager
    async def database_context(*args, **kwargs):
        yield

    async def get_authorized_existing_datasets(datasets, permission, user):
        assert permission == "read"
        name = datasets[0]
        return [
            SimpleNamespace(
                # Read before the export: a grant since raised it to the snapshot's 3.
                id=store.datasets[name],
                owner_id=store.user.id,
                name=name,
                acl_version=2,
            )
        ]

    async def get_graph_engine():
        return state.graph

    async def get_user(user_id):
        return store.user

    async def get_dataset_space(dataset, grants):
        assert grants == state.grants
        return DatasetSpace(
            name=f"user:{dataset.id}", kind="user", owner=f"user:{dataset.owner_id}"
        )

    async def get_dataset_grants(dataset_id):
        state.grant_reads += 1
        return DatasetGrants(version=3, grants=state.grants)

    async def no_edge_support(dataset_id, edges):
        return {}

    monkeypatch.setattr(context_module, "set_database_global_context_variables", database_context)
    monkeypatch.setattr(
        data_methods, "get_authorized_existing_datasets", get_authorized_existing_datasets
    )
    monkeypatch.setattr(graph_module, "get_graph_engine", get_graph_engine)
    monkeypatch.setattr(relational_module, "get_relational_engine", lambda: engine)
    monkeypatch.setattr(user_methods, "get_user", get_user)
    monkeypatch.setattr(permission_methods, "get_dataset_space", get_dataset_space)
    monkeypatch.setattr(permission_methods, "get_dataset_grants", get_dataset_grants)
    monkeypatch.setattr(export_module, "_load_edge_support", no_edge_support)

    async def export(dataset_name: str, destination: Path, **options):
        return await export_dataset(
            dataset_name, format="cogx", destination=destination, user=store.user, **options
        )

    state.export = export
    return state


async def remember(store, dataset_name: str, body: str, **fields) -> UUID:
    """Store a body as local work does: a Data row and its text file, no revision."""
    data_id = uuid4()
    dataset_id = store.datasets.setdefault(dataset_name, uuid4())
    await add_module.add(
        [DataItem(data=body, literal_text=True, data_id=data_id, **fields)],
        dataset_id=dataset_id,
        user=store.user,
    )
    return data_id


def read_manifest(bundle: Path) -> dict:
    return json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))


def read_memories(bundle: Path) -> dict[str, OMPMemory]:
    """The bundle's memories by body, read as an importer reads them."""
    return {memory.body: memory for memory in OMPSource(bundle).payload.memories()}


def read_tombstones(bundle: Path) -> list[dict]:
    return [tombstone.to_wire() for tombstone in OMPSource(bundle).payload.tombstones()]


def foreign_memory(identifier: str = FIRST, rev: str = "r1", **fields) -> OMPMemory:
    record = {
        "identifier": identifier,
        "rev": rev,
        "created_at": "2026-11-01T10:00:00Z",
        "media_type": "text/plain",
        "body": "Status updates move to Friday",
        **fields,
    }
    record["checksum"] = memory_checksum(OMPMemory.model_validate(record))
    return OMPMemory.model_validate(record)


def foreign_bundle(directory: Path, memories=(), tombstones=()) -> OMPSource:
    write_bundle(
        directory,
        OMPManifest(
            protocol_version="0.6",
            origin=FOREIGN,
            exported_at="2026-11-02T09:00:00Z",
            intent="copy",
        ),
        memories,
        [OMPTombstone.model_validate(tombstone) for tombstone in tombstones],
    )
    return OMPSource(directory)


def outcomes(result) -> list[tuple]:
    return sorted((record.kind, record.outcome, record.reason) for record in result.receipt.records)


async def test_manifest_is_an_omp_manifest_with_flat_cognee_keys(store, exporter, tmp_path):
    await remember(store, LOCAL, "Status updates move to Friday")

    result = await exporter.export(LOCAL, tmp_path / "bundle")

    manifest = read_manifest(tmp_path / "bundle")
    assert COGX_VERSION == "1.0"
    assert manifest["cogx_version"] == "1.0"
    assert manifest["protocol_version"] == "0.6"
    assert manifest["origin"] == await get_store_origin()
    assert manifest["origin"].startswith("store:")
    assert manifest["origin_name"] == "cognee"
    assert (manifest["selection"], manifest["intent"]) == ("snapshot", "copy")
    assert manifest["media_types"] == ["text/plain"]
    assert manifest["exported_at"]
    # The protocol's file list names only the two record files.
    assert [(entry["path"], entry["kind"], entry["count"]) for entry in manifest["files"]] == [
        ("tombstones.jsonl", "tombstones", 0),
        ("memories.jsonl", "memories", 1),
    ]
    assert all(entry["checksum"].startswith("sha256:") for entry in manifest["files"])
    # Cognee's own keys sit flat beside the protocol's.
    assert manifest["cognee.dataset_name"] == LOCAL
    assert manifest["cognee.files"] == []
    assert manifest["cognee.graph_unattributed"] == 0
    assert manifest["cognee.route_stamps_dropped"] == 0
    assert manifest["cognee.coverage"] == COGX_EXPORT_COVERAGE
    assert "cognee" not in manifest
    assert manifest["grants"] == [
        {
            "space": f"user:{store.datasets[LOCAL]}",
            "version": 3,
            "grants": [{"principal": "user:someone", "permission": "read"}],
        }
    ]
    assert (result.num_memories, result.num_tombstones, result.num_nodes) == (1, 0, 0)
    # The same manifest opens as an OMP source through the dispatch.
    source = open_archive_source(tmp_path / "bundle")
    assert isinstance(source, OMPSource)
    await asyncio.to_thread(source.payload.verify_files)


async def test_manifest_states_the_stores_migration_revision(
    store, exporter, tmp_path, monkeypatch
):
    async def stored_revision(dataset_id):
        return "some_migration_slug"

    monkeypatch.setattr(export_module, "_stored_migration_revision", stored_revision)

    await exporter.export(LOCAL, tmp_path / "bundle")

    assert read_manifest(tmp_path / "bundle")["cognee.migration_revision"] == "some_migration_slug"
    # The importing store re-stamps itself back to it.
    assert OMPSource(tmp_path / "bundle").migration_revision == "some_migration_slug"


async def test_one_grant_list_snapshot_versions_the_memories_and_the_manifest(
    store, exporter, tmp_path
):
    await remember(store, LOCAL, "Status updates move to Friday")

    await exporter.export(LOCAL, tmp_path / "bundle")

    (memory,) = read_memories(tmp_path / "bundle").values()
    (grants,) = read_manifest(tmp_path / "bundle")["grants"]
    assert memory.access["acl"]["version"] == grants["version"] == 3
    assert exporter.grant_reads == 1


async def test_grants_are_stated_only_for_a_caller_holding_share(store, exporter, tmp_path):
    await remember(store, LOCAL, "Status updates move to Friday")
    store.permissions = {"write"}

    await exporter.export(LOCAL, tmp_path / "bundle")

    assert "grants" not in read_manifest(tmp_path / "bundle")


async def test_a_local_memory_carries_its_fields_scope_access_and_a_checksum(
    store, exporter, tmp_path
):
    body = "line one\r\nline two\r\n\r\ntrailing space \r\n"
    await remember(store, LOCAL, body, label="Status day", node_set=["team", "process"])

    await exporter.export(LOCAL, tmp_path / "bundle")

    (memory,) = read_memories(tmp_path / "bundle").values()
    record = memory.to_wire()
    assert memory.body == body
    assert UUID(memory.identifier).version == 4
    assert memory.rev
    assert (memory.title, memory.tags, memory.media_type) == (
        "Status day",
        ["team", "process"],
        "text/plain",
    )
    assert memory.created_at
    space = f"user:{store.datasets[LOCAL]}"
    assert memory.scope == [space]
    assert memory.access == {
        "owner": f"user:{store.user.id}",
        "acl": {"ref": space, "version": 3},
        "promotion": {"status": "private"},
    }
    # Minted by the exporting store: its origin is the manifest's.
    assert "origin" not in record
    assert "ancestors" not in record and "links" not in record
    assert verify_memory(memory) == "verified"


async def test_rev_is_stable_and_changes_with_content_and_with_tags(
    store, exporter, data_rows, tmp_path
):
    data_id = await remember(store, LOCAL, "Status updates move to Friday")

    async def exported(name: str) -> OMPMemory:
        await exporter.export(LOCAL, tmp_path / name)
        (memory,) = read_memories(tmp_path / name).values()
        assert verify_memory(memory) == "verified"
        return memory

    first = await exported("first")
    again = await exported("again")
    assert (again.identifier, again.rev, again.checksum) == (
        first.identifier,
        first.rev,
        first.checksum,
    )

    # update(): the row keeps its id and gets new content.
    await add_module.add(
        [DataItem(data="Status updates move to Monday", literal_text=True, data_id=data_id)],
        dataset_id=store.datasets[LOCAL],
        user=store.user,
    )
    edited = await exported("edited")
    assert edited.identifier == first.identifier
    assert edited.rev != first.rev
    assert edited.body == "Status updates move to Monday"
    assert edited.ancestors == [first.rev]
    assert [link.model_dump(exclude_none=True) for link in edited.links] == [
        {"rel": "supersedes", "target": first.identifier, "rev": first.rev}
    ]

    await data_rows.change(data_id, node_set=json.dumps(["team"]))
    tagged = await exported("tagged")
    assert tagged.rev not in (first.rev, edited.rev)
    assert tagged.tags == ["team"]
    # The full closure, nearest first.
    assert tagged.ancestors == [edited.rev, first.rev]
    assert [link.rev for link in tagged.links] == [edited.rev]


async def test_every_export_carries_every_tombstone(store, exporter, tmp_path):
    kept = await remember(store, LOCAL, "Status updates move to Friday")
    forgotten = await remember(store, LOCAL, "Carol left the platform team")
    arrived = await store.run(
        foreign_bundle(
            tmp_path / "foreign",
            tombstones=[{"identifier": SECOND, "reason": "legal"}],
        ),
        dataset_name=LOCAL,
    )
    assert outcomes(arrived) == [("tombstone", "accepted", None)]

    await exporter.export(LOCAL, tmp_path / "before")
    identifier = next(
        memory.identifier
        for body, memory in read_memories(tmp_path / "before").items()
        if body.startswith("Carol")
    )
    retired = await record_forget(
        store.datasets[LOCAL],
        forgotten,
        forgotten_by=SimpleNamespace(id=store.user.id, parent_user_id=None),
        reason="user_request",
    )
    for data_id in retired.data_ids:
        await store_delete(store, data_id)

    for name in ("after", "after-again"):
        result = await exporter.export(LOCAL, tmp_path / name)
        tombstones = {
            tombstone["identifier"]: tombstone for tombstone in read_tombstones(tmp_path / name)
        }
        assert set(tombstones) == {SECOND, identifier}
        # A tombstone names its origin, so it reaches the right memory anywhere.
        assert tombstones[SECOND]["origin"] == FOREIGN
        assert tombstones[SECOND]["reason"] == "legal"
        assert tombstones[identifier]["origin"] == await get_store_origin()
        assert tombstones[identifier]["reason"] == "user_request"
        assert list(read_memories(tmp_path / name)) == ["Status updates move to Friday"]
        assert (result.num_memories, result.num_tombstones) == (1, 2)
        assert read_manifest(tmp_path / name)["files"][0]["count"] == 2
    assert kept in await store.data_rows()


async def store_delete(store, data_id: UUID) -> None:
    from cognee.api.v1.datasets.datasets import datasets
    from cognee.modules.memory_revisions.erasure import confirm_erased

    await datasets.delete_data(dataset_id=store.datasets[LOCAL], data_id=data_id, user=store.user)
    await confirm_erased(store.datasets[LOCAL], [data_id])


async def test_an_imported_memory_is_replayed_with_its_checksum_and_minted_access(
    store, exporter, tmp_path
):
    minted = foreign_memory(
        body="line one\r\nline two\r\n",
        title="Status day",
        scope=["team:paper"],
        access={"owner": "user:jordan", "acl": {"ref": "team:paper", "version": 7}},
        consent="explicit",
        auditable=True,
        session_id="sess-4f2a",
        **{"x.vendor": {"kept": 1}},
    )
    arrived = await store.run(foreign_bundle(tmp_path / "foreign", [minted]), dataset_name=LOCAL)
    assert outcomes(arrived) == [("memory", "accepted", None)]

    await exporter.export(LOCAL, tmp_path / "bundle")

    (memory,) = read_memories(tmp_path / "bundle").values()
    record = memory.to_wire()
    assert (memory.identifier, memory.rev, memory.origin) == (FIRST, "r1", FOREIGN)
    assert memory.body == minted.body
    assert memory.checksum == minted.checksum
    assert verify_memory(memory) == "verified"
    space = f"user:{store.datasets[LOCAL]}"
    assert memory.scope == [space]
    # The minting origin's scope and access travel flat, the scope beside the access keys.
    assert memory.access == {
        "owner": f"user:{store.user.id}",
        "acl": {"ref": space, "version": 3},
        "promotion": {"status": "private"},
        "imported": {
            "scope": ["team:paper"],
            "owner": "user:jordan",
            "acl": {"ref": "team:paper", "version": 7},
        },
    }
    assert (memory.title, memory.consent) == ("Status day", "explicit")
    assert record["x.vendor"] == {"kept": 1}
    # Runtime-only fields and this store's own record of the import never travel.
    assert "auditable" not in record and "session_id" not in record
    assert not any(key.startswith("imported") for key in record)
    assert "provenance" not in record


async def test_references_outside_the_export_are_kept_and_flagged_dangling(
    store, exporter, tmp_path
):
    elsewhere = str(uuid4())
    first = foreign_memory(
        FIRST,
        links=[
            {"rel": "derived_from", "target": elsewhere},
            {"rel": "related", "target": SECOND},
            {"rel": "supported_by", "type": "url", "target": "https://wiki.example.com/process"},
        ],
        evidence=[{"ref": "transcripts/standup#turn-14", "relation": "stated"}],
    )
    second = foreign_memory(SECOND, body="Bob joined the platform team")
    await store.run(foreign_bundle(tmp_path / "foreign", [first, second]), dataset_name=LOCAL)

    await exporter.export(LOCAL, tmp_path / "bundle")

    memory = read_memories(tmp_path / "bundle")[first.body]
    assert [link.model_dump(exclude_none=True) for link in memory.links] == [
        {"rel": "derived_from", "target": elsewhere, "dangling": True},
        {"rel": "related", "target": SECOND},
        {
            "rel": "supported_by",
            "type": "url",
            "target": "https://wiki.example.com/process",
            "dangling": True,
        },
    ]
    assert memory.evidence == [
        {"ref": "transcripts/standup#turn-14", "relation": "stated", "dangling": True}
    ]
    assert verify_memory(memory) == "verified"


async def test_only_heads_holding_content_are_exported(store, exporter, tmp_path):
    await store.run(
        foreign_bundle(
            tmp_path / "foreign",
            [foreign_memory(FIRST), foreign_memory(SECOND, body="Bob joined the platform team")],
        ),
        dataset_name=LOCAL,
    )
    # A tombstone for one revision empties it; the revision stays a head.
    await store.run(
        foreign_bundle(tmp_path / "forget", tombstones=[{"identifier": SECOND, "rev": "r1"}]),
        dataset_name=LOCAL,
    )

    await exporter.export(LOCAL, tmp_path / "bundle")

    assert [memory.identifier for memory in read_memories(tmp_path / "bundle").values()] == [FIRST]
    assert [
        (tombstone["identifier"], tombstone["rev"])
        for tombstone in read_tombstones(tmp_path / "bundle")
    ] == [(SECOND, "r1")]


async def test_round_trip_through_three_datasets_verifies_at_every_hop(store, exporter, tmp_path):
    bodies = {
        "line one\r\nline two\r\n\r\ntrailing space \r\n",
        "Status updates move to Friday",
    }
    await remember(store, "a", "line one\r\nline two\r\n\r\ntrailing space \r\n", label="Notes")
    await remember(store, "a", "Status updates move to Friday", node_set=["team"])

    exported: dict[str, dict[str, OMPMemory]] = {}
    for source, target in (("a", "b"), ("b", "c")):
        bundle = tmp_path / f"from-{source}"
        await exporter.export(source, bundle)
        exported[source] = read_memories(bundle)
        assert set(exported[source]) == bodies
        assert all(verify_memory(memory) == "verified" for memory in exported[source].values())

        arrived = await store.run(open_archive_source(bundle), dataset_name=target)
        assert outcomes(arrived) == [("memory", "accepted", None)] * 2
        assert all(record.checksum == "verified" for record in arrived.receipt.records)
        again = await store.run(open_archive_source(bundle), dataset_name=target)
        assert outcomes(again) == [("memory", "unchanged", None)] * 2
        assert len(await store.data_rows(store.datasets[target])) == 2

    await exporter.export("c", tmp_path / "from-c")
    exported["c"] = read_memories(tmp_path / "from-c")

    for body in bodies:
        minted, second, third = (exported[name][body] for name in ("a", "b", "c"))
        # Identity, revision and checksum are the minting export's at every hop.
        for hop in (second, third):
            assert (hop.identifier, hop.rev, hop.checksum) == (
                minted.identifier,
                minted.rev,
                minted.checksum,
            )
            assert (hop.title, hop.tags, hop.created_at) == (
                minted.title,
                minted.tags,
                minted.created_at,
            )
            assert verify_memory(hop) == "verified"
            # What the minting dataset stated travels unchanged, flat.
            assert hop.access["imported"] == {**minted.access, "scope": minted.scope}
        # Each hop serves the memory in its own dataset.
        assert second.scope == [f"user:{store.datasets['b']}"]
        assert third.scope == [f"user:{store.datasets['c']}"]


async def test_graph_elements_name_the_memories_they_were_derived_from(store, exporter, tmp_path):
    dataset_id = store.datasets.setdefault("a", uuid4())
    first = await remember(store, "a", "Alice works on the platform team")
    second = await remember(store, "a", "Alice knows Bob")
    # The single data item an earlier graph import ran as: no memory.
    import_item = uuid5(NAMESPACE_OID, "cogx-import:omp:a")
    exporter.graph = FakeGraph(
        nodes=[
            (ALICE, {"type": "Entity", "name": "Alice", "description": "A person"}),
            (LOOSE, {"type": "Entity", "name": "Loose"}),
            (CHUNK, {"type": "DocumentChunk", "text": "Alice works on the platform team"}),
        ],
        edges=[
            (CHUNK, ALICE, "contains", {}),
            (ALICE, LOOSE, "knows", {}),
            # Ladybug synthesizes these for a graph without edges; never exported.
            (ALICE, ALICE, "SELF", {}),
        ],
        node_refs={
            ALICE: [
                make_chunk_source_ref_key(dataset_id, first, UUID(CHUNK)),
                make_source_ref_key(dataset_id, second),
                make_source_ref_key(dataset_id, first),
            ],
            CHUNK: [make_source_ref_key(dataset_id, first)],
            LOOSE: [make_source_ref_key(dataset_id, import_item)],
        },
        edge_refs={
            EdgeIdentity(CHUNK, ALICE, "contains"): [make_source_ref_key(dataset_id, first)],
        },
    )

    result = await exporter.export("a", tmp_path / "bundle")

    memories = read_memories(tmp_path / "bundle")
    refs = {
        body: {"identifier": memory.identifier, "rev": memory.rev}
        for body, memory in memories.items()
    }
    one, two = refs["Alice works on the platform team"], refs["Alice knows Bob"]
    records = list(OMPSource(tmp_path / "bundle").payload.graph_records())
    derived = {
        (record.kind, getattr(record, "external_id", None) or record.properties["id"]): [
            ref.model_dump(exclude_none=True) for ref in record.derived_from or []
        ]
        for record in records
    }
    assert derived == {
        ("entity", ALICE): [one, two],
        ("entity", LOOSE): [],
        ("raw_node", CHUNK): [one],
        ("fact", f"{CHUNK}:contains:{ALICE}"): [one],
        ("fact", f"{ALICE}:knows:{LOOSE}"): [],
    }
    # The chunk's text travels as its raw node; the content itself is the memories.
    graph_directory = tmp_path / "bundle" / GRAPH_DIRECTORY
    assert sorted(path.name for path in graph_directory.iterdir()) == [
        "entities.jsonl",
        "facts.jsonl",
        "nodes.jsonl",
    ]
    assert {record.kind for record in read_archive(graph_directory)} == {
        "entity",
        "fact",
        "raw_node",
    }
    manifest = read_manifest(tmp_path / "bundle")
    assert manifest["cognee.files"] == [
        {"path": "cognee/graph/entities.jsonl", "kind": "entity", "count": 2},
        {"path": "cognee/graph/facts.jsonl", "kind": "fact", "count": 2},
        {"path": "cognee/graph/nodes.jsonl", "kind": "raw_node", "count": 1},
    ]
    assert manifest["cognee.graph_unattributed"] == 2
    # The protocol's file list still names the record files alone.
    assert [entry["kind"] for entry in manifest["files"]] == ["tombstones", "memories"]
    assert (result.num_nodes, result.num_edges, result.num_memories) == (3, 2, 2)

    # The receiving store attributes each element to the memories that landed.
    arrived = await store.run(open_archive_source(tmp_path / "bundle"), dataset_name="b")
    summary = arrived.items[-1]
    assert summary["record_counts"] == {"entity": 2, "fact": 2, "raw_node": 1}
    assert (summary["graph_skipped"], summary["graph_unattributed"]) == (0, 2)


async def test_ledger_graph_takes_its_owners_from_the_relational_ledger(
    store, engine, exporter, tmp_path
):
    dataset_id = store.datasets.setdefault("a", uuid4())
    first = await remember(store, "a", "Alice works on the platform team")
    exporter.graph = LedgerGraph(
        nodes=[
            (ALICE, {"type": "Entity", "name": "Alice"}),
            (CHUNK, {"type": "DocumentChunk", "text": "Alice works on the platform team"}),
        ],
        edges=[(CHUNK, ALICE, "contains", {"edge_text": "chunk contains Alice"})],
    )
    ledger = {"user_id": store.user.id, "data_id": first, "dataset_id": dataset_id}
    async with engine.get_async_session() as session:
        session.add(Node(id=uuid4(), slug=UUID(ALICE), type="Entity", indexed_fields=[], **ledger))
        session.add(
            Edge(
                id=uuid4(),
                slug=uuid4(),
                source_node_id=UUID(CHUNK),
                destination_node_id=UUID(ALICE),
                # The ledger keeps a contains edge's text here and its name in the label.
                relationship_name="chunk contains Alice",
                label="contains",
                **ledger,
            )
        )
        await session.commit()

    await exporter.export("a", tmp_path / "bundle")

    (memory,) = read_memories(tmp_path / "bundle").values()
    named = [{"identifier": memory.identifier, "rev": memory.rev}]
    derived = {
        record.kind: [ref.model_dump(exclude_none=True) for ref in record.derived_from or []]
        for record in OMPSource(tmp_path / "bundle").payload.graph_records()
    }
    assert derived == {"entity": named, "fact": named, "raw_node": []}
    assert read_manifest(tmp_path / "bundle")["cognee.graph_unattributed"] == 1


async def test_permissions_file_is_written_only_on_request(store, exporter, tmp_path):
    await remember(store, LOCAL, "Status updates move to Friday")
    bundle = tmp_path / "bundle"

    await exporter.export(LOCAL, bundle, include_permissions=True)
    assert json.loads((bundle / "permissions.json").read_text()) == {"owner": None, "grants": []}
    # A Cognee file outside the protocol: no source applies it unasked.
    assert OMPSource(bundle).social_layer is None
    assert OMPSource(bundle, apply_permissions=True).social_layer == {"owner": None, "grants": []}

    # A later plain export into the same directory leaves no credentials behind.
    (bundle / "documents.jsonl").write_text("{}\n")
    await exporter.export(LOCAL, bundle)
    assert sorted(path.name for path in bundle.iterdir()) == [
        "cognee",
        "manifest.json",
        "memories.jsonl",
        "tombstones.jsonl",
    ]
    assert len(read_memories(bundle)) == 1


async def test_a_row_with_a_route_stamp_travels_as_text_and_is_counted(
    store, engine, exporter, tmp_path
):
    data_id = await remember(store, LOCAL, "id,name\n1,Alice\n")
    async with engine.get_async_session() as session:
        row = await session.get(Data, data_id)
        row.system_metadata = {"dlt": {"table": "people"}}
        await session.commit()

    await exporter.export(LOCAL, tmp_path / "bundle")

    (memory,) = read_memories(tmp_path / "bundle").values()
    assert (memory.media_type, memory.body) == ("text/plain", "id,name\n1,Alice\n")
    assert "cognee.system_metadata" not in memory.to_wire()
    assert read_manifest(tmp_path / "bundle")["cognee.route_stamps_dropped"] == 1


async def test_hashing_and_file_writes_run_off_the_event_loop(
    store, exporter, tmp_path, monkeypatch
):
    await remember(store, LOCAL, "Status updates move to Friday")
    loop_thread = threading.get_ident()
    threads: dict[str, set[bool]] = {}

    def watched(name, function):
        def wrapper(*args, **kwargs):
            on_loop = threading.get_ident() == loop_thread
            threads.setdefault(name, set()).add(on_loop)
            return function(*args, **kwargs)

        return wrapper

    for name in ("memory_checksum", "_write_graph", "_clear_destination"):
        monkeypatch.setattr(export_module, name, watched(name, getattr(export_module, name)))
    for name in ("write_memories", "write_tombstones", "close"):
        monkeypatch.setattr(
            export_module.OMPBundleWriter,
            name,
            watched(name, getattr(export_module.OMPBundleWriter, name)),
        )

    await exporter.export(LOCAL, tmp_path / "bundle")

    assert threads == {
        name: {False}
        for name in (
            "_clear_destination",
            "write_tombstones",
            "memory_checksum",
            "write_memories",
            "_write_graph",
            "close",
        )
    }


async def test_the_stored_file_is_read_in_binary(store, exporter, tmp_path):
    """The body is the stored bytes: a text-mode read would turn ``\\r\\n`` into ``\\n``."""
    body = "one\r\ntwo\rthree\n"
    data_id = await remember(store, LOCAL, body)
    row = (await store.data_rows())[data_id]
    stored = Path(get_data_file_path(row.raw_data_location)).read_bytes()
    assert stored == body.encode("utf-8")

    await exporter.export(LOCAL, tmp_path / "bundle")

    assert list(read_memories(tmp_path / "bundle")) == [body]


async def test_export_needs_no_revision_rows_beforehand_and_mints_them(
    store, engine, exporter, tmp_path
):
    from cognee.modules.memory_revisions.models import MemoryRevision

    await remember(store, LOCAL, "Status updates move to Friday")
    async with engine.get_async_session() as session:
        assert list(await session.scalars(select(MemoryRevision))) == []

    await exporter.export(LOCAL, tmp_path / "bundle")

    (memory,) = read_memories(tmp_path / "bundle").values()
    (revision,) = (await store.revisions()).values()
    assert (revision.identifier, revision.rev) == (memory.identifier, memory.rev)
    assert revision.imported_at is None


WITHDRAWAL = {
    "withdrawal": True,
    "origin": FOREIGN,
    "identifier": SECOND,
    "space": "team:paper",
    "at": "2026-11-05T08:00:00Z",
    "by": "user:jordan",
    ".vendor.note": "kept",
}


async def test_withdrawals_are_sent_on_as_received_and_erase_nothing(store, exporter, tmp_path):
    foreign = tmp_path / "foreign"
    foreign_bundle(
        foreign,
        [foreign_memory(FIRST), foreign_memory(SECOND, body="Bob joined the platform team")],
    )
    # A foreign exporter may put the withdrawal among its tombstones.
    with open(foreign / "tombstones.jsonl", "a", encoding="utf-8") as tombstones:
        without_origin = {key: value for key, value in WITHDRAWAL.items() if key != "origin"}
        tombstones.write(json.dumps(without_origin) + "\n")
    manifest = read_manifest(foreign)
    manifest["files"][0].update(count=1, checksum=None)
    (foreign / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    hops = {}
    for source, target in ((foreign, "b"), (tmp_path / "from-b", "c")):
        arrived = await store.run(open_archive_source(source), dataset_name=target)
        # The withdrawn memory lands and stays: a withdrawal is not a forget.
        assert outcomes(arrived) == [("memory", "accepted", None)] * 2
        assert arrived.receipt.withdrawals_stored == 1
        assert len(await store.data_rows(store.datasets[target])) == 2
        assert store.deleted == []

        bundle = tmp_path / f"from-{target}"
        result = await exporter.export(target, bundle)
        hops[target] = bundle
        assert (result.num_memories, result.num_tombstones, result.num_withdrawals) == (2, 0, 1)

    for bundle in hops.values():
        # A list of its own, so no reader can take it for a tombstone.
        assert read_tombstones(bundle) == []
        assert (bundle / "tombstones.jsonl").read_text() == ""
        assert [json.loads(line) for line in (bundle / "withdrawals.jsonl").open()] == [WITHDRAWAL]
        assert [
            (entry["path"], entry["kind"], entry["count"])
            for entry in read_manifest(bundle)["files"]
        ] == [
            ("tombstones.jsonl", "tombstones", 0),
            ("withdrawals.jsonl", "withdrawals", 1),
            ("memories.jsonl", "memories", 2),
        ]
        payload = OMPSource(bundle).payload
        await asyncio.to_thread(payload.verify_files)
        assert [withdrawal.to_wire() for withdrawal in payload.withdrawals()] == [WITHDRAWAL]


async def test_inline_export_is_one_json_object_with_tombstones_before_memories(
    store, exporter, tmp_path
):
    kept = await remember(store, "a", "line one\r\nline two\r\n", label="Notes")
    forgotten = await remember(store, "a", "Bob joined the platform team")
    await exporter.export("a", tmp_path / "bundle")  # mints the revisions a forget names
    user = SimpleNamespace(id=store.user.id, parent_user_id=None)
    memory = await record_forget(store.datasets["a"], forgotten, forgotten_by=user, reason="error")
    await _erase_data_rows(store.datasets["a"], memory.data_ids, store.user)
    await store_withdrawals(store.datasets["a"], [WITHDRAWAL])
    assert set(await store.data_rows(store.datasets["a"])) == {kept}

    inline = tmp_path / "out" / "a.json"
    result = await export_dataset("a", format="cogx_inline", destination=inline, user=store.user)

    assert (result.format, result.destination) == ("cogx_inline", str(inline))
    assert (result.num_memories, result.num_tombstones, result.num_withdrawals) == (1, 1, 1)
    assert (result.num_nodes, result.num_edges) == (0, 0)
    payload = json.loads(inline.read_text(encoding="utf-8"))
    # SPEC 4.1: the manifest's fields, then tombstones, then memories.
    keys = list(payload)
    assert keys[-3:] == ["tombstones", "withdrawals", "memories"]
    assert keys.index("protocol_version") < keys.index("tombstones")
    assert (payload["cogx_version"], payload["protocol_version"]) == ("1.0", "0.6")
    assert (payload["selection"], payload["intent"]) == ("snapshot", "copy")
    # No record files and no graph travel inline.
    assert "files" not in payload and "cognee.files" not in payload
    assert not (tmp_path / "out" / GRAPH_DIRECTORY).exists()
    assert [(t["identifier"], t["reason"]) for t in payload["tombstones"]] == [
        (memory.identifier, "error")
    ]
    assert payload["withdrawals"] == [WITHDRAWAL]
    (exported,) = payload["memories"]
    assert exported["body"] == "line one\r\nline two\r\n"

    # The same memories as the bundle export of the dataset carries.
    await exporter.export("a", tmp_path / "bundle")
    (bundled,) = read_memories(tmp_path / "bundle").values()
    assert OMPMemory.model_validate(exported).to_wire() == bundled.to_wire()

    # It imports through the same source and dispatch as any OMP payload.
    source = open_archive_source(inline)
    assert isinstance(source, OMPSource)
    arrived = await store.run(source, dataset_name="b")
    assert outcomes(arrived) == [("memory", "accepted", None), ("tombstone", "accepted", None)]
    assert [record.checksum for record in arrived.receipt.records if record.kind == "memory"] == [
        "verified"
    ]
    assert arrived.receipt.withdrawals_stored == 1
    again = await store.run(open_archive_source(inline), dataset_name="b")
    assert ("memory", "unchanged", None) in outcomes(again)


async def test_inline_export_of_an_empty_dataset_and_its_refusals(store, exporter, tmp_path):
    store.datasets.setdefault("empty", uuid4())

    result = await export_dataset(
        "empty", format="cogx_inline", destination=tmp_path / "empty.json", user=store.user
    )

    payload = json.loads((tmp_path / "empty.json").read_text(encoding="utf-8"))
    assert (payload["tombstones"], payload["memories"]) == ([], [])
    assert "withdrawals" not in payload
    assert result.num_memories == 0
    assert list(OMPSource(tmp_path / "empty.json").payload.memories()) == []
    # permissions.json is a file beside a bundle; one JSON object has no place for it.
    with pytest.raises(ValueError, match="permissions.json"):
        await export_dataset(
            "empty",
            format="cogx_inline",
            destination=tmp_path / "refused.json",
            user=store.user,
            include_permissions=True,
        )
    assert not (tmp_path / "refused.json").exists()


# --- review fixes -----------------------------------------------------------


def supersedes(rev: str, identifier: str = FIRST) -> dict:
    return {"rel": "supersedes", "target": identifier, "rev": rev}


async def test_a_head_keeps_its_content_until_the_revision_superseding_it_lands(
    store, exporter, tmp_path
):
    """An import that died in ``add()`` must not cost the memory its only content."""
    await store.run(foreign_bundle(tmp_path / "one", [foreign_memory()]), dataset_name=LOCAL)
    (old_row,) = await store.data_rows()
    second = foreign_memory(
        rev="r2", body="Status updates move to Monday", links=[supersedes("r1")]
    )
    store.crash_in_add = True
    with pytest.raises(RuntimeError):
        await store.run(foreign_bundle(tmp_path / "two", [second]), dataset_name=LOCAL)

    # The exporter holds ``delete``; the superseded row is still not its to erase.
    await exporter.export(LOCAL, tmp_path / "bundle")

    rows = await store.data_rows()
    assert set(rows) == {old_row} and store.deleted == []
    assert stored_text(rows[old_row]) == "Status updates move to Friday"

    # The retry lands r2 and only then erases what it superseded.
    retried = await store.run(foreign_bundle(tmp_path / "three", [second]), dataset_name=LOCAL)
    assert outcomes(retried) == [("memory", "accepted", None)]
    assert store.deleted == [old_row]
    await exporter.export(LOCAL, tmp_path / "after")
    (memory,) = read_memories(tmp_path / "after").values()
    assert (memory.rev, memory.body) == ("r2", "Status updates move to Monday")


def stored_text(row) -> str:
    return Path(get_data_file_path(row.raw_data_location)).read_text(encoding="utf-8")


async def test_graph_of_data_items_that_are_not_exported_is_withheld(store, exporter, tmp_path):
    """SPEC.md 3.3.4: forgotten content must not leave through the graph extension."""
    dataset_id = store.datasets.setdefault("a", uuid4())
    kept = await remember(store, "a", "Alice works on the platform team")
    forgotten = await remember(store, "a", "secret forgotten text")
    await exporter.export("a", tmp_path / "first")
    # A forget interrupted after its tombstone: the Data row is still there,
    # and this exporter may not erase it.
    await record_forget(
        dataset_id, forgotten, forgotten_by=SimpleNamespace(id=uuid4(), parent_user_id=None)
    )
    store.permissions.discard("delete")
    import_item = uuid5(NAMESPACE_OID, "cogx-import:omp:a")
    gone = make_source_ref_key(dataset_id, forgotten)
    exporter.graph = FakeGraph(
        nodes=[
            (ALICE, {"type": "Entity", "name": "Alice"}),
            (LOOSE, {"type": "Entity", "name": "Loose"}),
            (CHUNK, {"type": "DocumentChunk", "text": "secret forgotten text"}),
            (SECRET, {"type": "Entity", "name": "Secret", "description": "secret forgotten"}),
        ],
        edges=[
            (CHUNK, ALICE, "contains", {}),
            (ALICE, SECRET, "knows", {"edge_text": "secret forgotten"}),
            (ALICE, LOOSE, "knows", {}),
        ],
        node_refs={
            ALICE: [make_source_ref_key(dataset_id, kept), gone],
            LOOSE: [make_source_ref_key(dataset_id, import_item)],
            CHUNK: [gone],
            SECRET: [gone],
        },
        edge_refs={
            EdgeIdentity(CHUNK, ALICE, "contains"): [gone],
            EdgeIdentity(ALICE, SECRET, "knows"): [gone],
        },
    )

    result = await exporter.export("a", tmp_path / "bundle")

    assert (result.num_memories, result.num_tombstones) == (1, 1)
    assert set(await store.data_rows(dataset_id)) == {kept, forgotten}
    graph_directory = tmp_path / "bundle" / GRAPH_DIRECTORY
    for path in (tmp_path / "bundle").rglob("*"):
        if path.is_file():
            assert "secret" not in path.read_text(encoding="utf-8"), path.name
    records = list(read_archive(graph_directory))
    assert sorted(
        (record.kind, getattr(record, "external_id", None), len(record.derived_from or []))
        for record in records
    ) == [
        ("entity", ALICE, 1),
        # Owned by no Data row (a graph import's item): unattributed, as before.
        ("entity", LOOSE, 0),
        ("fact", f"{ALICE}:knows:{LOOSE}", 0),
    ]
    manifest = read_manifest(tmp_path / "bundle")
    assert manifest["cognee.graph_withheld"] == 4
    assert manifest["cognee.graph_unattributed"] == 2


async def test_a_local_edit_of_an_imported_memory_keeps_what_the_row_does_not_state(
    store, exporter, data_rows, tmp_path
):
    """SPEC.md 4.3 and 3.3.4: a child keeps the parent's references and validity."""
    minted = foreign_memory(
        title="Status day",
        tags=["team"],
        path="notes/status.md",
        protocol_version="0.6",
        version=3,
        valid_from="2026-11-01T00:00:00Z",
        valid_until="2027-01-01T00:00:00Z",
        scope=["team:paper"],
        links=[supersedes("r0"), {"rel": "derived_from", "target": SECOND}],
        evidence=[{"ref": "doc-7", "role": "observed"}, "a plain note"],
        **{"x.vendor": {"kept": 1}},
    )
    await store.run(foreign_bundle(tmp_path / "foreign", [minted]), dataset_name=LOCAL)
    (row_id,) = await store.data_rows()

    await data_rows.change(row_id, node_set=json.dumps(["team", "edited"]))
    await exporter.export(LOCAL, tmp_path / "bundle")

    (memory,) = read_memories(tmp_path / "bundle").values()
    record = memory.to_wire()
    assert memory.rev != "r1" and memory.origin == FOREIGN
    assert memory.ancestors == ["r1", "r0"]
    assert (memory.title, memory.tags) == ("Status day", ["team", "edited"])
    assert {
        key: record.get(key)
        for key in ("path", "protocol_version", "valid_from", "valid_until", "x.vendor")
    } == {
        "path": "notes/status.md",
        "protocol_version": "0.6",
        "valid_from": "2026-11-01T00:00:00Z",
        "valid_until": "2027-01-01T00:00:00Z",
        "x.vendor": {"kept": 1},
    }
    # The reference is kept and flagged; the parent's own place in the
    # revision graph is not the child's.
    assert record["links"] == [
        {"rel": "derived_from", "target": SECOND, "dangling": True},
        supersedes("r1"),
    ]
    assert record["evidence"] == [
        {"ref": "doc-7", "role": "observed", "dangling": True},
        "a plain note",
    ]
    # What the minting origin's checksum covered is this store's to restate.
    assert "version" not in record and "imported" not in memory.access
    assert memory.scope == [f"user:{store.datasets[LOCAL]}"]
    assert verify_memory(memory) == "verified"


async def test_a_received_memory_without_a_checksum_is_exported_as_it_was_received(
    store, exporter, tmp_path
):
    """RUNTIME.md 3.2: a revision does not change; this store adds no field to another's."""
    received = {
        "identifier": FIRST,
        "rev": "r1",
        "created_at": "2026-11-01T10:00:00Z",
        "media_type": "text/markdown",
        "body": "# hi",
    }
    source = foreign_bundle(tmp_path / "foreign", [OMPMemory.model_validate(received)])
    await store.run(source, dataset_name=LOCAL, node_set=["mine"])
    (row,) = (await store.data_rows()).values()
    assert json.loads(row.node_set) == ["mine"]  # the importer's tag stays local

    await exporter.export(LOCAL, tmp_path / "bundle")

    (memory,) = read_memories(tmp_path / "bundle").values()
    record = memory.to_wire()
    assert record.pop("scope") == [f"user:{store.datasets[LOCAL]}"]
    assert record.pop("access")["imported"] == {}
    assert record == {**received, "origin": FOREIGN}
