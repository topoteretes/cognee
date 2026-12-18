"""Relational tables of the OMP revision store.

A memory is one ``Data`` row of a dataset. These tables hold what the Open
Memory Protocol needs beside it: the store's own origin, the revision graph
of every memory (``rev``, parents, heads, conflicts, the envelope a revision
arrived with), the forget tombstones and the withdrawal records. They are
kept in lockstep with alembic revisions ``a9c1e3f5b7d2`` and ``5c66d4335e22``
(``memory_withdrawals``).

Unrelated to ``cognee.modules.provenance.tombstones``, which invalidates rows
of the audit ledger.
"""

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Index,
    Integer,
    String,
    UniqueConstraint,
    Uuid,
)

from cognee.infrastructure.databases.relational import Base

# The one row of ``omp_store``.
OMP_STORE_ROW_ID = 1


class OMPStore(Base):
    """This store's origin, generated once: ``store:<uuid4>``."""

    __tablename__ = "omp_store"

    id = Column(Integer, primary_key=True, autoincrement=False)
    origin = Column(String, nullable=False)
    created_at = Column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )


class MemoryRevision(Base):
    """One revision of one memory, in one dataset.

    ``(dataset_id, origin, identifier, rev)`` is the key. ``data_id`` names
    the ``Data`` row holding the revision's content; a local edit keeps the
    row, so the newest revision takes ``data_id`` over from its parent.

    A revision is the store's own when ``imported_at`` is null, whatever its
    origin: a memory this store minted can come back by import.

    A row that is not a head, or is ``emptied``, and still has a ``data_id``
    is waiting for that ``Data`` row to be erased (``confirm_erased``).
    """

    __tablename__ = "memory_revisions"
    __table_args__ = (
        UniqueConstraint(
            "dataset_id", "origin", "identifier", "rev", name="uq_memory_revisions_revision"
        ),
        # NULLs are distinct in a unique index, so only set data ids are unique.
        Index("uq_memory_revisions_data", "dataset_id", "data_id", unique=True),
    )

    id = Column(Uuid, primary_key=True, default=uuid4)
    dataset_id = Column(Uuid, nullable=False)
    origin = Column(String, nullable=False)
    identifier = Column(String, nullable=False)
    rev = Column(String, nullable=False)
    # The revs this revision supersedes.
    parents = Column(JSON, nullable=False, default=list)
    # ``ancestors`` as received. Null for a local mint: walked from ``parents``.
    ancestors = Column(JSON(none_as_null=True), nullable=True)
    data_id = Column(Uuid, nullable=True)
    is_head = Column(Boolean, nullable=False, default=True)
    # Content erased by a tombstone; the row stays so the graph still resolves.
    emptied = Column(Boolean, nullable=False, default=False)
    # False from the insert of a received revision until its Data row exists.
    landed = Column(Boolean, nullable=False, default=True)
    conflict_id = Column(String, nullable=True)
    # Hash of the Data row's body hash, title, tags and media type.
    fingerprint = Column(String, nullable=True)
    # The checksum a received revision carried. Null for a local mint.
    checksum = Column(String, nullable=True)
    # Received: the object as it arrived, without body, consent and risk.
    # Local mint: frozen created_at, updated_at, provenance and the parent's
    # unknown fields.
    envelope = Column(JSON(none_as_null=True), nullable=True)
    # ``{scope?, access?}`` as the minting origin set them. Null for a local mint.
    minted_access = Column(JSON(none_as_null=True), nullable=True)
    consent = Column(String, nullable=True)
    risk = Column(String, nullable=True)
    imported_at = Column(DateTime(timezone=True), nullable=True)


class MemoryTombstone(Base):
    """The record that a memory, or one revision of it, was forgotten.

    Kept forever: no foreign key, and deleting the dataset leaves it, since a
    dataset id is deterministic and a recreated dataset must still refuse the
    forgotten memory. ``rev`` null retires the whole identifier.
    """

    __tablename__ = "memory_tombstones"
    __table_args__ = (Index("ix_memory_tombstones_memory", "dataset_id", "origin", "identifier"),)

    id = Column(Uuid, primary_key=True, default=uuid4)
    dataset_id = Column(Uuid, nullable=False)
    origin = Column(String, nullable=False)
    identifier = Column(String, nullable=False)
    rev = Column(String, nullable=True)
    checksum = Column(String, nullable=True)
    # As received: the wire carries timestamps as strings.
    forgotten_at = Column(String, nullable=True)
    reason = Column(String, nullable=True)
    provenance = Column(JSON(none_as_null=True), nullable=True)
    # Fields of the received record this store does not know.
    extensions = Column(JSON(none_as_null=True), nullable=True)

    def to_wire(self) -> dict[str, Any]:
        """The tombstone as an OMP record, with the fields that were set."""
        record: dict[str, Any] = dict(self.extensions or {})
        record["origin"] = self.origin
        record["identifier"] = self.identifier
        for key in ("rev", "checksum", "forgotten_at", "reason", "provenance"):
            value = getattr(self, key)
            if value is not None:
                record[key] = value
        return record


class MemoryWithdrawal(Base):
    """A withdrawal record an import carried: a memory left a shared space.

    Stored as received and sent on with every export of the dataset. It
    erases nothing and changes nothing this store serves. Like a tombstone it
    has no foreign key and outlives its dataset. ``id`` is derived from the
    dataset and the record, so the same record is held once.
    """

    __tablename__ = "memory_withdrawals"
    __table_args__ = (Index("ix_memory_withdrawals_dataset", "dataset_id"),)

    id = Column(Uuid, primary_key=True)
    dataset_id = Column(Uuid, nullable=False)
    record = Column(JSON, nullable=False)
