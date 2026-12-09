"""Open Memory Protocol wire models and the memory checksum.

The shapes are the interchange payload of the OMP runtime proposal
(RUNTIME.md v0.1) over the memory object of SPEC.md v0.6: a manifest, memory
objects, tombstones and withdrawal records. Every model keeps fields it does
not know, because unknown fields must survive a re-export, and timestamps stay
strings, because the checksum covers them byte for byte.
"""

import base64
import binascii
import hashlib
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

from cognee.shared.canonical_json import canonical_json, format_number

OMP_PROTOCOL_VERSION = "0.6"
DEFAULT_MEDIA_TYPE = "text/plain"
SUPERSEDES = "supersedes"
CHECKSUM_ALGORITHM = "sha256"

ChecksumStatus = Literal["verified", "failed", "unverified"]

# RUNTIME.md 5.2: ``access.imported`` is flat, ``scope`` beside the access keys.
_IMPORTED_SCOPE_KEY = "scope"
_IMPORTED_KEY = "imported"


class OMPModel(BaseModel):
    """Base for wire objects: unknown fields are kept and written back."""

    model_config = ConfigDict(extra="allow")

    def to_wire(self) -> dict[str, Any]:
        """The object as received or built: only the fields that were set."""
        return self.model_dump(mode="json", exclude_unset=True)


class OMPContributor(OMPModel):
    id: str
    kind: str
    contribution: str | None = None
    name: str | None = None
    at: str | None = None


class OMPLink(OMPModel):
    rel: str
    target: str | None = None  # may be absent only when ``dangling`` is true
    type: str | None = None
    origin: str | None = None
    rev: str | None = None
    dangling: bool | None = None
    at: str | None = None


class OMPMemory(OMPModel):
    """One revision of one memory, as it crosses a store boundary."""

    identifier: str
    rev: str | None = None  # a receiver mints one when the exporter did not
    ancestors: list[str] | None = None
    origin: str | None = None  # absent: the manifest's origin
    protocol_version: str | None = None
    path: str | None = None
    title: str | None = None
    media_type: str | None = None  # absent: text/plain
    stub: bool | None = None
    body_uri: str | None = None
    body_encoding: str | None = None
    tags: list[str] | None = None
    scope: list[str] | None = None
    access: dict[str, Any] | None = None
    created_at: str | None = None
    updated_at: str | None = None
    valid_from: str | None = None
    valid_until: str | None = None
    version: int | float | str | None = None
    checksum: str | None = None
    provenance: list[OMPContributor] | None = None
    links: list[OMPLink] | None = None
    evidence: list[str | dict[str, Any]] | None = None
    weight: float | None = None
    consent: str | None = None
    risk: str | None = None
    body: str | None = None


class OMPTombstone(OMPModel):
    """The record that a memory, or one revision of it, was forgotten."""

    identifier: str
    rev: str | None = None  # absent: the whole identifier is retired
    origin: str | None = None
    checksum: str | None = None
    forgotten_at: str | None = None
    reason: str | None = None
    provenance: list[OMPContributor] | None = None


class OMPWithdrawal(OMPModel):
    """The record that a memory left a shared space. It erases nothing."""

    withdrawal: Literal[True]
    identifier: str
    space: str
    origin: str | None = None
    at: str | None = None
    by: str | None = None

    @field_validator("withdrawal", mode="before")
    @classmethod
    def _only_json_true(cls, value: Any) -> Any:
        # ``1 == True`` in Python; on the wire only JSON ``true`` marks one.
        if value is not True:
            raise ValueError("must be true")
        return value


class OMPFileEntry(OMPModel):
    path: str
    kind: str
    count: int
    checksum: str | None = None


class OMPManifest(OMPModel):
    protocol_version: str
    origin: str
    exported_at: str
    origin_name: str | None = None
    profiles: list[str] | None = None
    selection: str | None = None  # absent: snapshot
    intent: str | None = None
    media_types: list[str] | None = None
    extensions_required: list[str] | None = None
    grants: dict[str, Any] | list[Any] | None = None
    files: list[OMPFileEntry] | None = None


def unflatten_imported(imported: dict[str, Any]) -> dict[str, Any]:
    """Rebuild ``{scope?, access?}`` from a flat ``access.imported`` value."""
    minted: dict[str, Any] = {}
    if _IMPORTED_SCOPE_KEY in imported:
        minted["scope"] = imported[_IMPORTED_SCOPE_KEY]
    access = {key: value for key, value in imported.items() if key != _IMPORTED_SCOPE_KEY}
    if access:
        minted["access"] = access
    return minted


def flatten_imported(minted: dict[str, Any]) -> dict[str, Any]:
    """Write ``{scope?, access?}`` as the flat ``access.imported`` value."""
    imported = dict(minted.get("access") or {})
    if "scope" in minted:
        imported[_IMPORTED_SCOPE_KEY] = minted["scope"]
    return imported


def minted_access(memory: OMPMemory) -> dict[str, Any]:
    """``{scope?, access?}`` as the minting origin set them (RUNTIME.md 5.2 rule 5).

    A memory that has crossed a store carries them under ``access.imported``;
    one exported by its minting origin carries them at the top level. An empty
    ``access`` object counts as absent: the flat ``access.imported`` form
    cannot tell the two apart, and both forms must hash the same at every hop.

    Raises ``ValueError`` when ``access.imported`` is not an object.
    """
    access = memory.access or {}
    if _IMPORTED_KEY in access:
        imported = access[_IMPORTED_KEY]
        if not isinstance(imported, dict):
            raise ValueError(
                f"Memory {memory.identifier!r} has an access.imported that is not an object."
            )
        return unflatten_imported(imported)
    minted: dict[str, Any] = {}
    if memory.scope is not None:
        minted["scope"] = memory.scope
    if access:
        minted["access"] = access
    return minted


def claimed_principals(memory: OMPMemory) -> set[str]:
    """The scopes and principals the minting origin put on a memory.

    They are the exporter's names (RUNTIME.md 5.2 rule 2): a receiver reports
    them and maps none by name.
    """
    minted = minted_access(memory)
    access = minted.get("access") or {}
    promotion = access.get("promotion")
    promotion = promotion if isinstance(promotion, dict) else {}
    scope = minted.get("scope")
    claimed = [
        *(scope if isinstance(scope, list) else []),
        access.get("owner"),
        promotion.get("from"),
        promotion.get("by"),
    ]
    return {name for name in claimed if isinstance(name, str)}


def _body_bytes(memory: OMPMemory) -> bytes:
    if memory.body is None:
        raise ValueError(f"Memory {memory.identifier!r} has no body to hash.")
    if memory.body_encoding is None:
        return memory.body.encode("utf-8")
    if memory.body_encoding != "base64":
        raise ValueError(f"Unsupported body_encoding {memory.body_encoding!r}.")
    try:
        return base64.b64decode(memory.body, validate=True)
    except binascii.Error as error:
        raise ValueError(f"Memory {memory.identifier!r} has a body that is not base64.") from error


def memory_checksum(memory: OMPMemory) -> str:
    """Compute a memory's ``checksum`` as ``sha256:<hex>``.

    Hashed, in order: ``identifier``, ``version`` (if present), ``created_at``,
    ``updated_at`` (if present) and ``media_type``, each followed by a newline
    (SPEC.md 1.2); then the canonical JSON of the minting origin's
    ``{scope, access}`` and a newline (RUNTIME.md 5.2 rule 5); then the body
    bytes, decoded first when ``body_encoding`` is set.
    """
    if memory.created_at is None:
        raise ValueError(f"Memory {memory.identifier!r} has no created_at to hash.")
    lines = [memory.identifier]
    if memory.version is not None:
        version = memory.version
        lines.append(version if isinstance(version, str) else format_number(version))
    lines.append(memory.created_at)
    if memory.updated_at is not None:
        lines.append(memory.updated_at)
    lines.append(memory.media_type or DEFAULT_MEDIA_TYPE)

    digest = hashlib.sha256()
    for line in lines:
        digest.update(line.encode("utf-8") + b"\n")
    digest.update(canonical_json(minted_access(memory)) + b"\n")
    digest.update(_body_bytes(memory))
    return f"{CHECKSUM_ALGORITHM}:{digest.hexdigest()}"


def verify_memory(memory: OMPMemory) -> ChecksumStatus:
    """Check a memory against the checksum it carries.

    ``unverified`` means there is nothing this reader can check: no checksum,
    or one in an algorithm other than sha256. A memory whose checksum cannot
    be recomputed (no ``created_at``, an undecodable body) has ``failed``.
    """
    if memory.checksum is None:
        return "unverified"
    algorithm, _, _ = memory.checksum.partition(":")
    if algorithm != CHECKSUM_ALGORITHM:
        return "unverified"
    try:
        expected = memory_checksum(memory)
    except ValueError:
        return "failed"
    return "verified" if expected == memory.checksum else "failed"


def supersedes_parents(memory: OMPMemory) -> list[str]:
    """The revs this revision replaces: its self-targeting ``supersedes`` links."""
    parents: list[str] = []
    for link in memory.links or []:
        if link.rel != SUPERSEDES or link.target != memory.identifier or link.rev is None:
            continue
        if link.rev not in parents:
            parents.append(link.rev)
    return parents


def mark_dangling(memory: OMPMemory, exported: set[tuple[str, str]], origin: str) -> None:
    """Flag the references of ``memory`` that point outside an export (SPEC.md 4.3).

    ``exported`` holds the ``(origin, identifier)`` of every memory the export
    carries and ``origin`` is the memory's own. A link or an evidence entry
    whose target is not among them gets ``dangling: true`` and keeps its
    target. Self-targeting ``supersedes`` links are the revision graph, not a
    reference, and are left alone.
    """
    for link in memory.links or []:
        if link.rel == SUPERSEDES and link.target == memory.identifier:
            continue
        if link.target is None or (link.origin or origin, link.target) not in exported:
            link.dangling = True
    for entry in memory.evidence or []:
        if not isinstance(entry, dict):
            continue
        if (entry.get("origin") or origin, entry.get("ref")) not in exported:
            entry["dangling"] = True
