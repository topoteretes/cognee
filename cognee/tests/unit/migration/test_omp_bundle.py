"""Reading and writing OMP export payloads: bundle and inline forms."""

import io
import json
import tarfile
import zipfile

import pytest

from cognee.modules.migration.archive import unpack_archive
from cognee.modules.migration.omp import OMPManifest, OMPMemory, OMPTombstone, OMPWithdrawal
from cognee.modules.migration.omp_bundle import InvalidRecord, read_payload, write_bundle

MANIFEST = {
    "protocol_version": "0.6",
    "origin": "store:6f1c2a9e-4b7d-4e2a-9c1f-3d8e5a7b0c42",
    "exported_at": "2026-10-14T18:00:00Z",
    "selection": "snapshot",
    "intent": "copy",
    "acme.note": "kept",
}
MEMORIES = [
    {"identifier": "m1", "rev": "r1", "created_at": "2026-09-15T09:30:00Z", "body": "one\r\n"},
    {"identifier": "m2", "rev": "r1", "created_at": "2026-09-15T09:31:00Z", "body": "two é"},
]
TOMBSTONE = {"identifier": "m3", "rev": "r4"}
WITHDRAWAL = {
    "withdrawal": True,
    "origin": MANIFEST["origin"],
    "identifier": "m1",
    "space": "team:platform",
    "at": "2026-10-01T00:00:00Z",
    "by": "user:jordan",
}


def _write(directory):
    return write_bundle(
        directory,
        OMPManifest.model_validate(MANIFEST),
        [OMPMemory.model_validate(memory) for memory in MEMORIES],
        [OMPTombstone.model_validate(TOMBSTONE), OMPWithdrawal.model_validate(WITHDRAWAL)],
    )


def _assert_payload(payload):
    assert [memory.to_wire() for memory in payload.memories()] == MEMORIES
    assert [tombstone.to_wire() for tombstone in payload.tombstones()] == [TOMBSTONE]
    assert [withdrawal.to_wire() for withdrawal in payload.withdrawals()] == [WITHDRAWAL]
    assert payload.manifest.origin == MANIFEST["origin"]
    assert payload.manifest.to_wire()["acme.note"] == "kept"


def test_bundle_round_trips_and_lists_its_files(tmp_path):
    written = _write(tmp_path / "bundle")
    assert [(entry.path, entry.kind, entry.count) for entry in written.files] == [
        ("tombstones.jsonl", "tombstones", 2),
        ("memories.jsonl", "memories", 2),
    ]
    assert all(entry.checksum.startswith("sha256:") for entry in written.files)

    payload = read_payload(tmp_path / "bundle")
    payload.verify_files()
    _assert_payload(payload)
    # Iterators re-open the files, so a second pass sees the same records.
    _assert_payload(payload)


def test_withdrawal_is_never_read_as_a_tombstone(tmp_path):
    _write(tmp_path / "bundle")
    payload = read_payload(tmp_path / "bundle")
    assert all(tombstone.identifier != "m1" for tombstone in payload.tombstones())


@pytest.mark.parametrize("nested", [True, False])
def test_inline_forms(tmp_path, nested):
    records = {"tombstones": [TOMBSTONE, WITHDRAWAL], "memories": MEMORIES}
    data = {"manifest": MANIFEST, **records} if nested else {**MANIFEST, **records}
    path = tmp_path / "export.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    payload = read_payload(path)
    payload.verify_files()
    _assert_payload(payload)
    assert "memories" not in payload.manifest.to_wire()


def test_memories_split_across_files_and_unknown_kinds_ignored(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    for index, memory in enumerate(MEMORIES):
        (bundle / f"part{index}.jsonl").write_text(json.dumps(memory) + "\n", encoding="utf-8")
    (bundle / "extra.jsonl").write_text('{"x": 1}\n', encoding="utf-8")
    manifest = {
        **MANIFEST,
        "files": [
            {"path": "part0.jsonl", "kind": "memories", "count": 1},
            {"path": "part1.jsonl", "kind": "memories", "count": 1},
            {"path": "extra.jsonl", "kind": "acme.audit", "count": 1},
        ],
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    payload = read_payload(bundle)
    payload.verify_files()
    assert [memory.identifier for memory in payload.memories()] == ["m1", "m2"]
    assert list(payload.tombstones()) == []


def test_verify_files_raises_on_count_or_checksum_mismatch(tmp_path):
    bundle = tmp_path / "bundle"
    _write(bundle)
    manifest_path = bundle / "manifest.json"
    original = json.loads(manifest_path.read_text(encoding="utf-8"))

    wrong_count = json.loads(json.dumps(original))
    wrong_count["files"][1]["count"] = 3
    manifest_path.write_text(json.dumps(wrong_count), encoding="utf-8")
    with pytest.raises(ValueError, match="holds 2 records"):
        read_payload(bundle).verify_files()

    manifest_path.write_text(json.dumps(original), encoding="utf-8")
    with open(bundle / "memories.jsonl", "a", encoding="utf-8") as handle:
        handle.write("\n")  # same record count, different bytes
    with pytest.raises(ValueError, match="does not match its checksum"):
        read_payload(bundle).verify_files()


def test_file_path_outside_the_bundle_is_refused(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (tmp_path / "secret.jsonl").write_text(json.dumps(MEMORIES[0]) + "\n", encoding="utf-8")
    manifest = {**MANIFEST, "files": [{"path": "../secret.jsonl", "kind": "memories", "count": 1}]}
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="not in the bundle"):
        list(read_payload(bundle).memories())


def test_malformed_payloads_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_payload(tmp_path / "missing.json")

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="manifest.json"):
        read_payload(empty)

    no_origin = tmp_path / "no_origin.json"
    no_origin.write_text(json.dumps({"protocol_version": "0.6", "memories": []}), encoding="utf-8")
    with pytest.raises(ValueError):
        read_payload(no_origin)

    bad_list = tmp_path / "bad_list.json"
    bad_list.write_text(json.dumps({**MANIFEST, "memories": {"m1": {}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a list"):
        read_payload(bad_list)


def _packed(bundle, kind) -> io.BytesIO:
    buffer = io.BytesIO()
    paths = sorted(path for path in bundle.iterdir())
    if kind == "zip":
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in paths:
                archive.write(path, arcname=f"export/{path.name}")
    else:
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            for path in paths:
                archive.add(path, arcname=f"export/{path.name}")
    buffer.seek(0)
    return buffer


@pytest.mark.parametrize("kind", ["zip", "tar"])
def test_packed_bundle_unpacks_and_reads(tmp_path, kind):
    _write(tmp_path / "bundle")
    root = unpack_archive(_packed(tmp_path / "bundle", kind), tmp_path / "unpacked")
    payload = read_payload(root)
    payload.verify_files()
    _assert_payload(payload)


def test_zip_with_unsafe_path_or_oversized_member_is_refused(tmp_path):
    unsafe = io.BytesIO()
    with zipfile.ZipFile(unsafe, "w") as archive:
        archive.writestr("../escape.txt", "x")
    unsafe.seek(0)
    with pytest.raises(ValueError, match="Unsafe path"):
        unpack_archive(unsafe, tmp_path / "unsafe")

    large = io.BytesIO()
    with zipfile.ZipFile(large, "w") as archive:
        archive.writestr("manifest.json", "{}")
        archive.writestr("big.jsonl", "x" * 2048)
    large.seek(0)
    with pytest.raises(ValueError, match="per-member limit"):
        unpack_archive(large, tmp_path / "large", max_member_bytes=1024)
    assert not (tmp_path / "large" / "manifest.json").exists()


BAD_MEMORIES = [
    {"identifier": "m1", "tags": [1]},
    {"rev": "r1", "body": "no identifier"},
    {"identifier": "m2", "links": [{"target": "m1"}]},
    {"identifier": "m3", "provenance": [{"id": "user:a"}]},
    {"identifier": "m4", "created_at": 5},
    "not an object",
]


def _assert_invalid(records, kind, count):
    assert len(records) == count
    assert all(isinstance(record, InvalidRecord) for record in records)
    assert all(record.kind == kind and record.detail for record in records)


def test_malformed_records_are_yielded_in_place_not_raised(tmp_path):
    inline = tmp_path / "payload.json"
    inline.write_text(
        json.dumps(
            {
                "manifest": MANIFEST,
                "memories": [MEMORIES[0], *BAD_MEMORIES, MEMORIES[1]],
                "tombstones": [
                    {"rev": "r1"},
                    TOMBSTONE,
                    {"withdrawal": True, "identifier": "m1"},
                    WITHDRAWAL,
                ],
            }
        ),
        encoding="utf-8",
    )
    payload = read_payload(inline)

    memories = list(payload.memories())
    assert [memories[0].to_wire(), memories[-1].to_wire()] == MEMORIES
    _assert_invalid(memories[1:-1], "memories", len(BAD_MEMORIES))
    assert memories[1].record == BAD_MEMORIES[0] and "tags.0" in memories[1].detail
    assert "identifier" in memories[2].detail

    bad_tombstone, tombstone = payload.tombstones()
    _assert_invalid([bad_tombstone], "tombstones", 1)
    assert tombstone.to_wire() == TOMBSTONE
    bad_withdrawal, withdrawal = payload.withdrawals()
    _assert_invalid([bad_withdrawal], "tombstones", 1)
    assert withdrawal.to_wire() == WITHDRAWAL


def test_a_line_that_is_not_json_is_an_invalid_record(tmp_path):
    bundle = tmp_path / "bundle"
    _write(bundle)
    with open(bundle / "memories.jsonl", "a", encoding="utf-8") as handle:
        handle.write("{broken\n[1, 2]\n")
    with open(bundle / "tombstones.jsonl", "a", encoding="utf-8") as handle:
        handle.write("{broken\n")

    payload = read_payload(bundle)

    memories = list(payload.memories())
    assert [memory.to_wire() for memory in memories[:2]] == MEMORIES
    _assert_invalid(memories[2:], "memories", 2)
    assert memories[2].detail.startswith("not JSON") and memories[3].record == [1, 2]
    tombstones = list(payload.tombstones())
    assert tombstones[0].to_wire() == TOMBSTONE
    _assert_invalid(tombstones[1:], "tombstones", 1)
    assert len(list(payload.withdrawals())) == 1


@pytest.mark.parametrize("marker", ["true", 1, 0, False, None, "yes"])
def test_any_record_with_a_withdrawal_key_is_a_withdrawal_never_a_tombstone(tmp_path, marker):
    """Only JSON ``true`` makes a valid withdrawal; nothing else makes a tombstone."""
    inline = tmp_path / "export.json"
    inline.write_text(
        json.dumps(
            {
                "manifest": MANIFEST,
                "tombstones": [{"withdrawal": marker, "identifier": "m1", "space": "team:x"}],
            }
        ),
        encoding="utf-8",
    )
    payload = read_payload(inline)

    assert list(payload.tombstones()) == []
    (withdrawal,) = payload.withdrawals()
    assert isinstance(withdrawal, InvalidRecord) and "withdrawal" in withdrawal.detail
