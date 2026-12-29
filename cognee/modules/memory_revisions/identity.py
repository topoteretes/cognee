"""How the revision store names things: fingerprints, revs, data ids, envelopes."""

import hashlib
from datetime import datetime, timezone
from typing import Any
from uuid import NAMESPACE_OID, UUID, uuid5

from cognee.modules.data.models import Data
from cognee.modules.migration.omp import SUPERSEDES, OMPMemory
from cognee.shared.canonical_json import canonical_json

# Fields of a received revision that are outside a receiver-minted rev: the
# revision graph, and what a later exporter may restate without a new revision.
_OUTSIDE_RECEIVED_REV = ("rev", "ancestors", "checksum", "consent", "risk", "scope", "access")
# Fields of a parent that a child this store mints does not take over: the
# revision graph, what the minting origin's checksum and access cover, and
# what the child's Data row states.
_NOT_INHERITED = (
    "identifier",
    "rev",
    "ancestors",
    "checksum",
    "origin",
    "scope",
    "access",
    "version",
    "updated_at",
    "title",
    "tags",
    "media_type",
    "weight",
    "body",
    "body_uri",
    "body_encoding",
    "stub",
    "consent",
    "risk",
)


# What a revision needs of a Data row. No file is read.
DATA_COLUMNS = (
    Data.id,
    Data.owner_id,
    Data.label,
    Data.name,
    Data.mime_type,
    Data.raw_content_hash,
    Data.node_set,
    Data.external_metadata,
    Data.created_at,
    Data.updated_at,
)


def _sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def timestamp(moment: datetime) -> str:
    """A stored datetime as an ISO 8601 string in UTC. SQLite returns naive UTC."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat()


def data_fingerprint(data_row: Any) -> str:
    """Hash of what makes a Data row a different revision when it changes.

    ``data_row`` is a ``Data`` row or its ``DATA_COLUMNS`` projection.
    """
    return _sha256(
        {
            "raw_content_hash": data_row.raw_content_hash,
            "title": data_row.label or data_row.name,
            "tags": data_row.node_set or [],
            "media_type": data_row.mime_type,
        }
    )


def local_rev(identifier: str, parents: list[str], fingerprint: str) -> str:
    """The rev of a revision this store mints."""
    return _sha256({"identifier": identifier, "parents": parents, "fingerprint": fingerprint})


def received_rev(memory: OMPMemory, origin: str) -> str:
    """The rev this store assigns to a revision that arrived without one.

    A hash of the received object, so the same object arriving again is the
    same revision. Raises ``ValueError`` when the object has no canonical form.
    """
    received = {
        key: value for key, value in memory.to_wire().items() if key not in _OUTSIDE_RECEIVED_REV
    }
    received["origin"] = origin
    return _sha256(received)


def superseding_rev(content_rev: str, parents: list[str]) -> str:
    """The rev of a rev-less record that replaces the heads ``parents``.

    ``content_rev`` is the record's :func:`received_rev`. The replaced heads
    are part of the rev, so content a source returns to after a change is a
    new revision and not the superseded one it equals. A first revision
    (no parents) keeps the content rev.
    """
    if not parents:
        return content_rev
    return _sha256({"received": content_rev, "parents": sorted(parents)})


def revision_data_id(dataset_id: UUID, origin: str, identifier: str, rev: str) -> UUID:
    """The id of the Data row a received revision lands in."""
    return uuid5(NAMESPACE_OID, f"omp:{dataset_id}:{origin}:{identifier}:{rev}")


def child_envelope(
    parent_envelope: dict[str, Any] | None,
    identifier: str,
    created_at: str,
    updated_at: str,
    contributor: dict[str, Any] | None,
) -> dict[str, Any]:
    """The envelope of a revision this store mints over ``parent_envelope``.

    The child is the parent with what its Data row now states, so it keeps
    every field of the parent the row does not state: the fields this store
    does not know, ``path``, ``valid_from``, ``valid_until``, ``evidence`` and
    the links to other memories (SPEC.md 4.3: a reference is kept). It keeps
    the memory's ``created_at`` (``created_at`` is used when the parent states
    none) and the parent's provenance, with ``contributor`` added. The
    parent's own ``supersedes`` links are its place in the revision graph and
    stay with the parent.
    """
    parent = parent_envelope or {}
    envelope = {key: value for key, value in parent.items() if key not in _NOT_INHERITED}
    links = [
        link
        for link in parent.get("links") or []
        if not (link.get("rel") == SUPERSEDES and link.get("target") == identifier)
    ]
    envelope.pop("links", None)
    if links:
        envelope["links"] = links
    envelope["created_at"] = parent.get("created_at") or created_at
    envelope["updated_at"] = updated_at
    provenance = list(parent.get("provenance") or [])
    if contributor is not None:
        provenance.append(contributor)
    envelope.pop("provenance", None)
    if provenance:
        envelope["provenance"] = provenance
    return envelope
