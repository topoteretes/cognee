"""The receiving rule for one revision (RUNTIME.md 3.2), against the store.

Landing the content is the caller's: the rule inserts the revision row with
``landed`` false, the caller stores the body under ``data_id``, erases the
Data rows of ``superseded_data_ids`` and confirms both (``confirm_erased``,
``mark_landed``). A caller that died in between gets the same instructions
when the revision arrives again.
"""

import asyncio
import io
from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import UUID, uuid4

from sqlalchemy import or_, select

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.infrastructure.files.utils.get_file_content_hash import get_file_content_hash
from cognee.modules.data.methods.get_existing_data_ids import get_existing_data_ids
from cognee.modules.data.models import Data
from cognee.modules.engine.models.node_set import InvalidNodeSetError, validate_node_set_names
from cognee.modules.migration.omp import (
    OMPMemory,
    minted_access,
    supersedes_parents,
    verify_memory,
)
from cognee.modules.migration.receipt import RecordOutcome
from cognee.shared.canonical_json import canonical_json

from .erasure import awaits_erasure
from .identity import (
    DATA_COLUMNS,
    data_fingerprint,
    received_rev,
    revision_data_id,
    superseding_rev,
)
from .models import MemoryRevision, MemoryTombstone

# Kept in columns of their own, so a refresh has one place to write.
_OUTSIDE_ENVELOPE = ("body", "consent", "risk")


@dataclass
class ReceivedRevision:
    """The outcome for the receipt and, when the revision must land, how."""

    outcome: RecordOutcome
    # Set when the caller must land the revision, then ``mark_landed`` it.
    revision_id: UUID | None = None
    # The id the Data row holding the body must have.
    data_id: UUID | None = None
    # Data rows of the revisions this one superseded: erase, then ``confirm_erased``.
    superseded_data_ids: list[UUID] = field(default_factory=list)


def _superseded_revs(revisions: list[MemoryRevision]) -> set[str]:
    """Every rev a head supersedes, through ``parents`` and received ``ancestors``."""
    held = {revision.rev: revision for revision in revisions}
    reached: set[str] = set()
    queue = [revision for revision in revisions if revision.is_head]
    while queue:
        revision = queue.pop()
        for rev in [*revision.parents, *(revision.ancestors or [])]:
            if rev in reached:
                continue
            reached.add(rev)
            if rev in held:
                queue.append(held[rev])
    return reached


async def _adopted_head_holding(
    session, dataset_id: UUID, heads: list[MemoryRevision], memory: OMPMemory
) -> MemoryRevision | None:
    """The head adopted from a pre-1.0 import whose Data row already holds ``memory``.

    Such a head has a rev of this store's making, so the record it was
    imported from never matches it by rev. It matches when the row's stored
    text has the body's hash and the row's label is the memory's title. Tags
    are not compared: the row's came from the importing call, not the record.
    """
    adopted = [
        head
        for head in heads
        if head.imported_at is not None
        and head.minted_access is None
        and head.landed
        and not head.emptied
        and head.data_id is not None
    ]
    if not adopted:
        return None
    body_hash = await get_file_content_hash(io.BytesIO(memory.body.encode("utf-8")))
    rows = await session.execute(
        select(Data.id).where(
            Data.dataset_id == dataset_id,
            Data.id.in_([head.data_id for head in adopted]),
            Data.raw_content_hash == body_hash,
            Data.label.is_(None) if memory.title is None else Data.label == memory.title,
        )
    )
    holding = set(rows.scalars())
    return next((head for head in adopted if head.data_id in holding), None)


async def receive_revision(
    dataset_id: UUID,
    memory: OMPMemory,
    *,
    default_origin: str,
    can_delete: bool,
    revless_supersedes: bool = False,
) -> ReceivedRevision:
    """Apply the receiving rule to one memory object. The first match decides:

    a. no ``body``, ``body_encoding`` or ``stub`` set, ``tags`` that are not
       valid node-set names, an ``access.imported`` that is not an object, or
       no canonical JSON form (a lone surrogate): ``rejected: invalid``
    b. a tombstone covers the identifier or this rev: ``rejected: forgotten``
    c. a checksum is present and fails: ``rejected: invalid``
    d. held, and landed or already superseded: ``unchanged``; ``consent`` and
       ``risk`` are refreshed from the ones the memory carries
    e. a head supersedes it, by ``parents`` or ``ancestors``: ``stale``
    f. it would supersede a held head whose Data row exists and ``can_delete``
       is false: ``rejected: forbidden``. A head with no Data row (emptied by
       a tombstone, or stored and not landed) has nothing to erase.
    g. stored: ``accepted`` as the sole head, else ``branched``

    ``default_origin`` is the manifest's, for a memory that names none. A
    memory without ``rev`` gets one minted from its content before b. With
    ``revless_supersedes`` such a memory supersedes every current head instead
    of branching beside them: an adapter's record replaces what the adapter
    imported before, an OMP payload's does not. Its rev then also covers the
    heads it replaces (:func:`superseding_rev`), so a record whose content is
    the current head's is ``unchanged`` and one that returns to earlier
    content is a new revision. A head adopted from a pre-1.0 import that
    already holds the record's content is ``unchanged`` too.
    """
    origin = memory.origin or default_origin

    def outcome(result: str, **fields) -> RecordOutcome:
        return RecordOutcome(
            kind="memory", origin=origin, identifier=memory.identifier, outcome=result, **fields
        )

    if memory.body is None:
        return ReceivedRevision(outcome("rejected", reason="invalid", detail="no body"))
    if memory.body_encoding is not None or memory.stub:
        return ReceivedRevision(
            outcome(
                "rejected",
                rev=memory.rev,
                reason="invalid",
                detail="body_encoding and stub memories are not supported",
            )
        )
    try:
        # The tags become the stored item's node set, which add() refuses
        # unless every tag is a valid name: refuse them here, before any row.
        validate_node_set_names(memory.tags)
    except InvalidNodeSetError as error:
        return ReceivedRevision(
            outcome("rejected", rev=memory.rev, reason="invalid", detail=str(error))
        )
    try:
        minted = minted_access(memory)
        # A memory without a canonical form (RFC 8785), such as a body with a
        # lone surrogate, could never be stored or checksummed: refuse it here,
        # before any row, whether or not it carries a rev.
        await asyncio.to_thread(canonical_json, memory.to_wire())
        rev = memory.rev or await asyncio.to_thread(received_rev, memory, origin)
    except ValueError as error:
        return ReceivedRevision(outcome("rejected", reason="invalid", detail=str(error)))
    parents = supersedes_parents(memory)
    replaces_heads = memory.rev is None and revless_supersedes and not parents

    engine = get_relational_engine()
    async with engine.get_async_session() as session:
        revisions = list(
            await session.scalars(
                select(MemoryRevision).where(
                    MemoryRevision.dataset_id == dataset_id,
                    MemoryRevision.origin == origin,
                    MemoryRevision.identifier == memory.identifier,
                )
            )
        )
        heads = [revision for revision in revisions if revision.is_head]
        if replaces_heads:
            current = next(
                (head for head in heads if head.rev == superseding_rev(rev, head.parents)), None
            ) or await _adopted_head_holding(session, dataset_id, heads, memory)
            if current is not None:
                rev = current.rev
            else:
                parents = sorted(head.rev for head in heads)
                rev = superseding_rev(rev, parents)

        tombstone = await session.scalar(
            select(MemoryTombstone.id)
            .where(
                MemoryTombstone.dataset_id == dataset_id,
                MemoryTombstone.origin == origin,
                MemoryTombstone.identifier == memory.identifier,
                or_(MemoryTombstone.rev.is_(None), MemoryTombstone.rev == rev),
            )
            .limit(1)
        )
        if tombstone is not None:
            return ReceivedRevision(outcome("rejected", rev=rev, reason="forgotten"))

        checksum = await asyncio.to_thread(verify_memory, memory)
        if checksum == "failed":
            return ReceivedRevision(
                outcome("rejected", rev=rev, reason="invalid", checksum=checksum)
            )

        held = next((revision for revision in revisions if revision.rev == rev), None)

        # A held revision that a later one superseded before its own content
        # landed has nothing left to land.
        if held is not None and (held.landed or not held.is_head):
            if memory.consent is not None:
                held.consent = memory.consent
            if memory.risk is not None:
                held.risk = memory.risk
            await session.commit()
            return ReceivedRevision(outcome("unchanged", rev=rev, checksum=checksum))

        if held is None:
            if rev in _superseded_revs(revisions):
                return ReceivedRevision(outcome("stale", rev=rev, checksum=checksum))

            covered = {*parents, *(memory.ancestors or [])}
            superseded = [head for head in heads if head.rev in covered]
            erasable = {head.data_id for head in superseded if head.data_id is not None}
            if erasable and not can_delete:
                existing = await session.scalar(
                    select(Data.id)
                    .where(Data.dataset_id == dataset_id, Data.id.in_(erasable))
                    .limit(1)
                )
                if existing is not None:
                    return ReceivedRevision(
                        outcome("rejected", rev=rev, reason="forbidden", checksum=checksum)
                    )

            for head in superseded:
                head.is_head = False
            remaining = [head for head in heads if head not in superseded]
            conflict_id = None
            if remaining:
                conflict_id = next(
                    (head.conflict_id for head in remaining if head.conflict_id), None
                ) or str(uuid4())
                for head in remaining:
                    head.conflict_id = conflict_id
            held = MemoryRevision(
                id=uuid4(),
                dataset_id=dataset_id,
                origin=origin,
                identifier=memory.identifier,
                rev=rev,
                parents=parents,
                ancestors=memory.ancestors,
                data_id=revision_data_id(dataset_id, origin, memory.identifier, rev),
                is_head=True,
                emptied=False,
                landed=False,
                conflict_id=conflict_id,
                checksum=memory.checksum,
                envelope={
                    key: value
                    for key, value in memory.to_wire().items()
                    if key not in _OUTSIDE_ENVELOPE
                },
                minted_access=minted,
                consent=memory.consent,
                risk=memory.risk,
                imported_at=datetime.now(timezone.utc),
            )
            session.add(held)
            revisions.append(held)
            await session.commit()

        # Reached by a new revision and by one whose landing was interrupted.
        head_revs = sorted(revision.rev for revision in revisions if revision.is_head)
        if head_revs == [rev]:
            record = outcome("accepted", rev=rev, checksum=checksum)
        else:
            record = outcome(
                "branched",
                rev=rev,
                checksum=checksum,
                heads=head_revs,
                conflict_id=held.conflict_id,
            )
        return ReceivedRevision(
            outcome=record,
            revision_id=held.id,
            data_id=held.data_id,
            superseded_data_ids=[
                revision.data_id for revision in revisions if awaits_erasure(revision)
            ],
        )


async def require_data_rows(dataset_id: UUID, data_ids: list[UUID]) -> None:
    """Raise ``ValueError`` unless every one of ``data_ids`` has a Data row in the dataset.

    Run before the rows a batch supersedes are erased: add() may return an
    errored run without raising, and nothing it did not replace is erased.
    """
    engine = get_relational_engine()
    async with engine.get_async_session() as session:
        missing = set(data_ids) - await get_existing_data_ids(session, data_ids, dataset_id)
    if missing:
        raise ValueError(f"add() stored no Data row for {sorted(map(str, missing))}.")


async def mark_landed(revision_id: UUID) -> None:
    """Record that a received revision's Data row exists.

    Takes the row's fingerprint, so a later local edit of the landed memory
    is seen as one. Raises ``ValueError`` when the Data row is missing.
    """
    engine = get_relational_engine()
    async with engine.get_async_session() as session:
        revision = await session.get(MemoryRevision, revision_id)
        if revision is None:
            raise ValueError(f"No revision {revision_id}.")
        data_row = (
            await session.execute(
                select(*DATA_COLUMNS).where(
                    Data.dataset_id == revision.dataset_id, Data.id == revision.data_id
                )
            )
        ).first()
        if data_row is None:
            raise ValueError(f"Revision {revision_id} has no Data row {revision.data_id}.")
        revision.fingerprint = data_fingerprint(data_row)
        revision.landed = True
        await session.commit()
