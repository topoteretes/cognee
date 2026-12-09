"""OMPSource, the export dispatch and the COGX 0.2 record-to-memory mapping (plan unit 6)."""

import json
from datetime import datetime, timezone

import pytest

from cognee.modules.migration.cogx import (
    COGXArchiveWriter,
    COGXContributor,
    COGXDocument,
    COGXEntity,
    COGXMemory,
    external_data_id,
)
from cognee.modules.migration.loader import (
    data_item_from_memory,
    data_item_from_record,
    memory_from_record,
)
from cognee.modules.migration.omp import OMPManifest, OMPMemory, OMPTombstone, OMPWithdrawal
from cognee.modules.migration.omp_bundle import write_bundle
from cognee.modules.migration.sources import (
    COGXArchiveSource,
    MemorySource,
    OMPSource,
    open_archive_source,
)

ORIGIN = "store:11111111-1111-4111-8111-111111111111"
IDENTIFIER = "9b2e7c14-3f6a-4d1e-8a5b-2c7f9e0d4b31"
MANIFEST = {"protocol_version": "0.6", "origin": ORIGIN, "exported_at": "2026-11-02T09:00:00Z"}
MEMORY = {"identifier": IDENTIFIER, "rev": "r1", "created_at": "2026-11-01T10:00:00Z", "body": "x"}


def _bundle(directory, **manifest_fields):
    write_bundle(
        directory,
        OMPManifest.model_validate({**MANIFEST, **manifest_fields}),
        [OMPMemory.model_validate(MEMORY)],
        [
            OMPTombstone(identifier="forgotten"),
            OMPWithdrawal(withdrawal=True, identifier="withdrawn", space="team:paper"),
        ],
    )
    return directory


def _rewrite_manifest(directory, **fields):
    path = directory / "manifest.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **fields}), encoding="utf-8")


@pytest.mark.asyncio
async def test_omp_source_streams_the_three_record_kinds(tmp_path):
    source = OMPSource(_bundle(tmp_path / "bundle"))

    assert source.mode == "preserve"
    assert source.origin == ORIGIN
    assert source.social_layer is None
    assert [memory.identifier async for memory in source.memories()] == [IDENTIFIER]
    assert [tombstone.identifier async for tombstone in source.tombstones()] == ["forgotten"]
    assert [record.identifier async for record in source.withdrawals()] == ["withdrawn"]
    assert [record async for record in source.records()] == []
    # Replayable: a second pass reads the same records.
    assert [memory.rev async for memory in source.memories()] == ["r1"]


@pytest.mark.asyncio
async def test_omp_source_reads_an_inline_file(tmp_path):
    path = tmp_path / "export.json"
    path.write_text(json.dumps({**MANIFEST, "memories": [MEMORY], "tombstones": []}))

    source = open_archive_source(path, mode="hybrid")

    assert isinstance(source, OMPSource)
    assert source.mode == "hybrid"
    assert [memory.identifier async for memory in source.memories()] == [IDENTIFIER]


@pytest.mark.parametrize(
    "payload", ["not json", json.dumps({"origin": ORIGIN}), json.dumps({**MANIFEST, "memories": 3})]
)
def test_malformed_payload_raises_value_error(tmp_path, payload):
    path = tmp_path / "export.json"
    path.write_text(payload)

    with pytest.raises(ValueError):
        OMPSource(path)


def test_permissions_file_is_read_only_on_request(tmp_path):
    bundle = _bundle(tmp_path / "bundle")
    (bundle / "permissions.json").write_text(json.dumps({"grants": []}))

    assert OMPSource(bundle).social_layer is None
    assert OMPSource(bundle, apply_permissions=True).social_layer == {"grants": []}


def test_dispatch_cogx_0_archive_keeps_the_archive_source(tmp_path):
    with COGXArchiveWriter(tmp_path / "old", source_system="cognee") as writer:
        writer.write(COGXEntity(external_system="cognee", external_id="e1", name="Alice"))

    source = open_archive_source(tmp_path / "old", mode="hybrid")

    assert type(source) is COGXArchiveSource
    assert source.mode == "hybrid"


def test_dispatch_archive_without_manifest_keeps_the_archive_source(tmp_path):
    (tmp_path / "bare").mkdir()

    assert type(open_archive_source(tmp_path / "bare")) is COGXArchiveSource


def test_dispatch_protocol_version_alone_is_omp(tmp_path):
    assert isinstance(open_archive_source(_bundle(tmp_path / "bundle")), OMPSource)


def test_dispatch_cogx_1_is_omp(tmp_path):
    bundle = _bundle(tmp_path / "bundle", cogx_version="1.0")

    assert isinstance(open_archive_source(bundle), OMPSource)


@pytest.mark.parametrize("version", ["2.0", "one"])
def test_dispatch_refuses_a_version_it_does_not_know(tmp_path, version):
    bundle = _bundle(tmp_path / "bundle")
    _rewrite_manifest(bundle, cogx_version=version)

    with pytest.raises(ValueError):
        open_archive_source(bundle)


def test_content_record_maps_to_a_revless_memory():
    moment = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)
    record = COGXDocument(
        external_system="mem0",
        external_id="doc-7",
        content="Status updates move to Friday",
        title="Standup",
        tags=["team"],
        created_at=moment,
        valid_to=moment,
        version=3,
        subject=["standup"],
        semantic_kind="decision",
        contributors=[
            COGXContributor(role="author", actor="user:jordan", kind="human", at=moment),
            COGXContributor(role="initiator", actor="agent:claude", kind="agent"),
            COGXContributor(role="approver", actor="someone"),
            COGXContributor(role="system", actor="pipeline", kind="agent"),
        ],
    )

    memory = memory_from_record(record)
    wire = memory.to_wire()

    assert memory.identifier == str(external_data_id("mem0", "doc-7"))
    assert memory.origin == "source:mem0"
    assert memory.rev is None and memory.checksum is None
    assert (memory.body, memory.title, memory.tags) == (record.content, "Standup", ["team"])
    assert memory.media_type == "text/plain"
    assert memory.created_at == memory.valid_until == "2026-10-01T12:00:00Z"
    assert memory.version == 3
    assert wire["provenance"] == [
        {
            "id": "user:jordan",
            "kind": "human",
            "contribution": "authored",
            "at": "2026-10-01T12:00:00Z",
        },
        {"id": "agent:claude", "kind": "agent", "contribution": "instructed"},
    ]
    assert wire["cognee.contributors"] == [
        {"role": "approver", "actor": "someone", "kind": "unknown"},
        {"role": "system", "actor": "pipeline", "kind": "agent"},
    ]
    assert wire["cognee.external_id"] == "doc-7"
    assert wire["cognee.subject"] == ["standup"]
    assert wire["cognee.semantic_kind"] == "decision"
    assert wire["cognee.content_hash"] == record.content_hash
    assert "cognee.confidence" not in wire
    # The Data row gets the external metadata today's import path writes.
    landed = data_item_from_memory(memory, external_data_id("mem0", "doc-7"))
    today = data_item_from_record(record)
    assert landed.external_metadata == today.external_metadata
    assert (landed.data, landed.label, landed.literal_text) == (today.data, today.label, True)
    assert landed.node_set == ["team"]


def test_graph_record_is_not_a_memory():
    assert memory_from_record(COGXEntity(external_system="zep", external_id="e1", name="A")) is None


@pytest.mark.asyncio
async def test_default_source_yields_its_content_records_as_memories():
    class Source(MemorySource):
        source_system = "mem0"

        async def records(self):
            yield COGXMemory(external_system="mem0", external_id="m1", content="likes tea")
            yield COGXEntity(external_system="mem0", external_id="e1", name="Tea")

    source = Source()

    assert source.origin == "source:mem0"
    assert [memory.body async for memory in source.memories()] == ["likes tea"]
    assert [tombstone async for tombstone in source.tombstones()] == []
    assert [withdrawal async for withdrawal in source.withdrawals()] == []


def test_received_memory_becomes_a_literal_text_item():
    memory = OMPMemory.model_validate(
        {
            **MEMORY,
            "body": "https://example.com/not-fetched",
            "title": "A link",
            "cognee.external_metadata": {"source": "crm"},
        }
    )
    data_id = external_data_id("any", "id")

    item = data_item_from_memory(memory, data_id)

    assert (item.data, item.literal_text, item.data_id) == (memory.body, True, data_id)
    assert (item.label, item.node_set, item.external_metadata) == (
        "A link",
        None,
        {"source": "crm"},
    )
