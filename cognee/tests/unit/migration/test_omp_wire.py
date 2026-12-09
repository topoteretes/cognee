"""OMP wire models and the memory checksum (RUNTIME.md v0.1 over SPEC.md v0.6)."""

import base64
import hashlib

import pytest

from cognee.modules.migration.omp import (
    OMPMemory,
    OMPTombstone,
    flatten_imported,
    memory_checksum,
    minted_access,
    supersedes_parents,
    unflatten_imported,
    verify_memory,
)

IDENTIFIER = "9b2e7c14-3f6a-4d1e-8a5b-2c7f9e0d4b31"

# The memory of the RUNTIME.md interchange example.
RUNTIME_EXAMPLE = {
    "identifier": IDENTIFIER,
    "protocol_version": "0.6",
    "rev": "b7e1c0a4",
    "ancestors": ["a41c9d02"],
    "path": "team/preferences/status-update-day.md",
    "title": "Status updates move to Friday",
    "media_type": "text/markdown",
    "tags": ["preference", "team-process"],
    "scope": ["team:platform"],
    "access": {
        "owner": "user:jordan",
        "promotion": {
            "status": "promoted",
            "from": "user:jordan",
            "by": "user:sam",
            "at": "2026-09-15T09:30:00Z",
        },
        "acl": {"ref": "team:platform", "version": 7},
    },
    "created_at": "2026-09-15T09:30:00Z",
    "updated_at": "2026-09-15T09:30:00Z",
    "valid_from": "2026-09-15T00:00:00Z",
    "version": 2,
    "provenance": [
        {
            "id": "user:jordan",
            "kind": "human",
            "contribution": "instructed",
            "at": "2026-09-15T09:28:00Z",
        },
        {
            "id": "agent:notes-assistant",
            "kind": "agent",
            "contribution": "authored",
            "name": "example-model-1",
        },
    ],
    "evidence": [
        {"ref": "transcripts/2026-09-15-standup#turn-14", "relation": "stated"},
        {"ref": "https://wiki.example.com/team/process", "relation": "observed", "dangling": True},
    ],
    "links": [{"target": IDENTIFIER, "rev": "a41c9d02", "rel": "supersedes"}],
    "weight": 1.7,
    "consent": "explicit",
    "risk": "none",
    "body": "Status updates are due Fridays from Sep 15. They were due Tuesdays before that.",
}


def _memory(**fields) -> OMPMemory:
    return OMPMemory.model_validate(
        {"identifier": IDENTIFIER, "created_at": "2026-09-15T09:30:00Z", "body": "hello", **fields}
    )


def test_runtime_example_round_trips_unchanged():
    assert OMPMemory.model_validate(RUNTIME_EXAMPLE).to_wire() == RUNTIME_EXAMPLE


def test_unknown_fields_survive_at_every_level():
    wire = {
        **RUNTIME_EXAMPLE,
        "acme.rating": 4,
        "links": [{"target": "x", "rel": "relates_to", "acme.license": "CC0"}],
        "provenance": [{"id": "user:a", "kind": "human", "acme.team": "ops"}],
    }
    assert OMPMemory.model_validate(wire).to_wire() == wire

    tombstone = {"identifier": IDENTIFIER, "rev": "a41c9d02", "acme.ticket": "T-1"}
    assert OMPTombstone.model_validate(tombstone).to_wire() == tombstone


def test_checksum_layout_is_fields_then_access_line_then_body():
    memory = OMPMemory.model_validate(RUNTIME_EXAMPLE)
    access_line = (
        '{"access":{"acl":{"ref":"team:platform","version":7},"owner":"user:jordan",'
        '"promotion":{"at":"2026-09-15T09:30:00Z","by":"user:sam","from":"user:jordan",'
        '"status":"promoted"}},"scope":["team:platform"]}'
    )
    hashed = (
        f"{IDENTIFIER}\n2\n2026-09-15T09:30:00Z\n2026-09-15T09:30:00Z\ntext/markdown\n"
        f"{access_line}\n{RUNTIME_EXAMPLE['body']}"
    )
    expected = "sha256:" + hashlib.sha256(hashed.encode("utf-8")).hexdigest()
    assert memory_checksum(memory) == expected


def test_checksum_without_scope_or_access_hashes_an_empty_object():
    hashed = f"{IDENTIFIER}\n2026-09-15T09:30:00Z\ntext/plain\n{{}}\nhello"
    expected = "sha256:" + hashlib.sha256(hashed.encode("utf-8")).hexdigest()
    assert memory_checksum(_memory()) == expected
    # An absent media_type is text/plain.
    assert memory_checksum(_memory(media_type="text/plain")) == expected


def test_checksum_writes_an_integral_version_without_a_fraction():
    assert memory_checksum(_memory(version=2)) == memory_checksum(_memory(version=2.0))
    assert memory_checksum(_memory(version=2)) == memory_checksum(_memory(version="2"))
    assert memory_checksum(_memory(version=2.5)) == memory_checksum(_memory(version="2.5"))
    assert memory_checksum(_memory(version=2)) != memory_checksum(_memory())


def test_checksum_hashes_decoded_bytes_of_an_encoded_body():
    raw = b"\x00\xffbinary"
    encoded = _memory(body=base64.b64encode(raw).decode("ascii"), body_encoding="base64")
    hashed = f"{IDENTIFIER}\n2026-09-15T09:30:00Z\ntext/plain\n{{}}\n".encode() + raw
    assert memory_checksum(encoded) == "sha256:" + hashlib.sha256(hashed).hexdigest()

    with pytest.raises(ValueError):
        memory_checksum(_memory(body="not base64!", body_encoding="base64"))
    with pytest.raises(ValueError):
        memory_checksum(_memory(body="x", body_encoding="gzip"))


def test_checksum_ignores_rev_ancestors_consent_and_risk():
    plain = memory_checksum(_memory())
    assert memory_checksum(_memory(rev="r2", ancestors=["r1"], consent="none", risk="flagged")) == (
        plain
    )
    assert memory_checksum(_memory(body="hello\r\n")) != plain


def test_checksum_covers_the_minting_origins_access_at_every_hop():
    """A receiver moves scope/access under access.imported; the hash holds."""
    minted = _memory(scope=["team:platform"], access={"owner": "user:jordan"})
    checksum = memory_checksum(minted)

    received = _memory(
        scope=["user:importer"],
        access={
            "owner": "user:importer",
            "imported": flatten_imported(minted_access(minted)),
        },
        checksum=checksum,
    )
    assert received.access["imported"] == {"scope": ["team:platform"], "owner": "user:jordan"}
    assert verify_memory(received) == "verified"

    widened = _memory(
        scope=["user:importer"],
        access={"imported": {"scope": ["org:all"], "owner": "user:jordan"}},
        checksum=checksum,
    )
    assert verify_memory(widened) == "failed"


def test_imported_access_round_trips_through_the_flat_shape():
    for minted in (
        {},
        {"scope": ["team:a"]},
        {"access": {"owner": "user:a", "acl": {"ref": "team:a", "version": 3}}},
        {"scope": ["team:a"], "access": {"owner": "user:a"}},
    ):
        assert unflatten_imported(flatten_imported(minted)) == minted


def test_verify_memory_states():
    memory = _memory()
    assert verify_memory(memory) == "unverified"
    assert verify_memory(_memory(checksum=memory_checksum(memory))) == "verified"
    assert verify_memory(_memory(checksum="sha256:" + "0" * 64)) == "failed"
    assert verify_memory(_memory(checksum="blake3:abc")) == "unverified"
    # A checksum that cannot be recomputed has failed, not passed.
    no_created_at = OMPMemory(identifier=IDENTIFIER, body="hello", checksum="sha256:" + "0" * 64)
    assert verify_memory(no_created_at) == "failed"


def test_supersedes_parents_reads_only_self_targeting_links():
    memory = _memory(
        links=[
            {"target": IDENTIFIER, "rev": "r2a", "rel": "supersedes"},
            {"target": IDENTIFIER, "rev": "r2b", "rel": "supersedes"},
            {"target": IDENTIFIER, "rev": "r2a", "rel": "supersedes"},
            {"target": "another-memory", "rev": "r9", "rel": "supersedes"},
            {"target": IDENTIFIER, "rev": "r0", "rel": "derived_from"},
            {"target": IDENTIFIER, "rel": "supersedes"},
        ]
    )
    assert supersedes_parents(memory) == ["r2a", "r2b"]
    assert supersedes_parents(_memory()) == []


@pytest.mark.parametrize("fields", [{"access": {}}, {"scope": [], "access": {}}])
def test_an_empty_access_object_verifies_at_the_second_hop(fields):
    minted = _memory(**fields)
    carried = _memory(access={"imported": flatten_imported(minted_access(minted))})

    assert "access" not in minted_access(minted)
    assert minted_access(carried) == minted_access(minted)
    assert memory_checksum(carried) == memory_checksum(minted)
    assert unflatten_imported(flatten_imported(minted_access(minted))) == minted_access(minted)


@pytest.mark.parametrize("imported", [None, "team:a", ["team:a"], 3])
def test_access_imported_that_is_not_an_object_is_a_value_error(imported):
    memory = _memory(access={"imported": imported}, checksum="sha256:" + "0" * 64)

    with pytest.raises(ValueError, match="access.imported"):
        minted_access(memory)
    assert verify_memory(memory) == "failed"
