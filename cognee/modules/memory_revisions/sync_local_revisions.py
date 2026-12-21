"""Bring the revision rows of a dataset in line with its Data rows.

Local work (``add``, ``update``, a delete) changes Data rows and knows nothing
of revisions. Before an export or an import reads the heads, this turns those
changes into revisions.
"""

import asyncio
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import or_, select

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.infrastructure.locks import dataset_lock
from cognee.modules.data.models import Data
from cognee.modules.migration.cogx import external_data_id
from cognee.modules.users.models import User
from cognee.modules.users.permissions.methods.get_dataset_grants import principal_name

from .erasure import awaits_erasure, settle_erased
from .get_store_origin import get_store_origin
from .identity import DATA_COLUMNS, child_envelope, data_fingerprint, local_rev, timestamp
from .models import MemoryRevision, MemoryTombstone


@dataclass
class SyncResult:
    """What one pass changed."""

    minted: int = 0  # Data rows that got an identifier and an initial revision
    adopted: int = 0  # rows imported before revisions existed, now revisions
    revised: int = 0  # heads whose Data row changed, now superseded by a child
    removed: int = 0  # heads whose Data row was deleted locally
    # Data rows that still exist and must not: those of superseded or emptied
    # revisions, and rows of a retired memory imported before revisions
    # existed. The caller erases them and calls ``confirm_erased``.
    awaiting_erasure: list[UUID] = field(default_factory=list)


def _legacy_source(data_row: Any) -> tuple[str, str] | None:
    """``(external_system, external_id)`` of a row imported before revisions existed.

    Only a system Cognee imports from counts: a user's own external metadata
    may hold the same two keys and stays a local memory.
    """
    from cognee.modules.migration.sources import SOURCE_SYSTEMS

    metadata = data_row.external_metadata
    if not isinstance(metadata, dict):
        return None
    system, external_id = metadata.get("external_system"), metadata.get("external_id")
    if system is None or external_id is None or str(system) not in SOURCE_SYSTEMS:
        return None
    return str(system), str(external_id)


def _legacy_memory(data_row: Any) -> tuple[str, str] | None:
    """``(origin, identifier)`` a row imported before revisions existed is adopted under."""
    legacy = _legacy_source(data_row)
    if legacy is None:
        return None
    return f"source:{legacy[0]}", str(external_data_id(*legacy))


def _fingerprints(data_rows: Iterable[Any]) -> dict[UUID, str]:
    """Fingerprint of each row by id. Hashing: call it off the event loop."""
    return {row.id: data_fingerprint(row) for row in data_rows}


def _contributor(
    data_row: Any, kinds: dict[UUID, str], contribution: str, at: str
) -> dict[str, Any] | None:
    """The Data row's owner as a provenance entry, when the owner still exists."""
    kind = kinds.get(data_row.owner_id)
    if kind is None:
        return None
    return {
        "id": principal_name("user", data_row.owner_id, is_agent=kind == "agent"),
        "kind": kind,
        "contribution": contribution,
        "at": at,
    }


def _initial_envelope(data_row: Any, kinds: dict[UUID, str]) -> dict[str, Any]:
    created_at = timestamp(data_row.created_at)
    envelope: dict[str, Any] = {"created_at": created_at}
    contributor = _contributor(data_row, kinds, "authored", created_at)
    if contributor is not None:
        envelope["provenance"] = [contributor]
    return envelope


def _legacy_envelope(data_row: Any, external_id: str) -> dict[str, Any]:
    metadata = data_row.external_metadata
    envelope: dict[str, Any] = {
        "created_at": metadata.get("external_created_at") or timestamp(data_row.created_at),
        "cognee.external_id": external_id,
    }
    if metadata.get("external_updated_at"):
        envelope["updated_at"] = metadata["external_updated_at"]
    if metadata.get("omp_header"):
        envelope["cognee.omp_header"] = metadata["omp_header"]
    return envelope


async def sync_local_revisions(
    dataset_id: UUID, identifiers: Iterable[str] | None = None
) -> SyncResult:
    """Turn local changes to the dataset's Data rows into revisions.

    Per Data row and revision row, the first state that applies:

    - A revision that is superseded or emptied and still names a Data row:
      its erasure is recorded when the row is gone, else the row is reported
      in ``awaiting_erasure``. A superseded revision's row is not reported
      while the memory has a head whose body has not landed: until then the
      row is the only content the store holds of the memory.
    - A received revision that has not landed is left alone.
    - A head whose Data row is gone was deleted locally: the head is removed.
      History is dropped once no head of the memory remains.
    - A head whose Data row no longer has the head's fingerprint gets a child
      revision, minted by this store.
    - A Data row without a revision that an earlier version imported
      (``external_system`` and ``external_id`` in its external metadata) is
      adopted under origin ``source:<system>``, when the dataset holds no
      revision of that memory yet. When a tombstone has retired that memory
      the row is reported in ``awaiting_erasure`` instead and gets no revision.
    - Any other Data row without a revision gets a new identifier and an
      initial revision under this store's origin.

    With ``identifiers``, only memories with those identifiers are looked at:
    held ones, and rows whose adoption would give one of them. Rows that would
    get a new identifier are left for a full pass. Pass no more identifiers
    than one statement can bind.

    Holds the dataset's lock: two passes over one dataset would mint the same
    revisions, and a running ``add`` or delete is changing the rows it reads.
    """
    async with dataset_lock(dataset_id):
        return await _sync(dataset_id, identifiers)


async def _sync(dataset_id: UUID, identifiers: Iterable[str] | None) -> SyncResult:
    result = SyncResult()
    wanted = None if identifiers is None else set(identifiers)
    store_origin = await get_store_origin() if wanted is None else None
    engine = get_relational_engine()
    async with engine.get_async_session() as session:
        revision_query = select(MemoryRevision).where(MemoryRevision.dataset_id == dataset_id)
        data_query = select(*DATA_COLUMNS).where(Data.dataset_id == dataset_id)
        if wanted is not None:
            revision_query = revision_query.where(MemoryRevision.identifier.in_(wanted))
            held_data = select(MemoryRevision.data_id).where(
                MemoryRevision.dataset_id == dataset_id, MemoryRevision.data_id.is_not(None)
            )
            # Of the rows without a revision, only one whose adoption gives a
            # wanted identifier is loaded; the others are not read past the
            # two columns that decide it.
            adoptable = [
                row.id
                for row in await session.execute(
                    select(Data.id, Data.external_metadata).where(
                        Data.dataset_id == dataset_id,
                        Data.external_metadata.is_not(None),
                        Data.id.not_in(held_data),
                    )
                )
                if (legacy := _legacy_memory(row)) is not None and legacy[1] in wanted
            ]
            data_query = data_query.where(
                or_(
                    Data.id.in_(held_data.where(MemoryRevision.identifier.in_(wanted))),
                    Data.id.in_(adoptable),
                )
            )
        revisions = list(await session.scalars(revision_query))
        data_rows = {row.id: row for row in await session.execute(data_query)}

        bound = {revision.data_id for revision in revisions if revision.data_id is not None}
        unbound = [row for row in data_rows.values() if row.id not in bound]
        served = [
            revision
            for revision in revisions
            if revision.is_head
            and revision.landed
            and not revision.emptied
            and revision.data_id in data_rows
        ]
        fingerprints = await asyncio.to_thread(
            _fingerprints, [data_rows[revision.data_id] for revision in served]
        )
        changed = [
            revision
            for revision in served
            if fingerprints[revision.data_id] != revision.fingerprint
        ]

        owner_ids = {row.owner_id for row in unbound} | {
            data_rows[revision.data_id].owner_id for revision in changed
        }
        kinds: dict[UUID, str] = {}
        if owner_ids:
            kinds = {
                user_id: "human" if parent_user_id is None else "agent"
                for user_id, parent_user_id in await session.execute(
                    select(User.id, User.parent_user_id).where(User.id.in_(owner_ids))
                )
            }

        # Memories with a received head whose body has not landed yet.
        landing = {
            (revision.origin, revision.identifier)
            for revision in revisions
            if revision.is_head and not revision.landed and not revision.emptied
        }
        erased: list[MemoryRevision] = []
        children: list[MemoryRevision] = []
        for revision in revisions:
            if revision.data_id is None:
                continue
            data_row = data_rows.get(revision.data_id)
            if awaits_erasure(revision):
                if data_row is None:
                    erased.append(revision)
                elif revision.emptied or (revision.origin, revision.identifier) not in landing:
                    result.awaiting_erasure.append(revision.data_id)
                # Else the row holds the memory's only content until the head
                # that superseded it lands; the import that lands it erases
                # the row (``ReceivedRevision.superseded_data_ids``).
            elif not revision.landed:
                continue
            elif data_row is None:
                await session.delete(revision)
                result.removed += 1
        await settle_erased(session, dataset_id, erased)

        for parent in changed:
            data_row = data_rows[parent.data_id]
            fingerprint = fingerprints[data_row.id]
            updated_at = timestamp(data_row.updated_at or datetime.now(timezone.utc))
            parents = [parent.rev]
            children.append(
                MemoryRevision(
                    id=uuid4(),
                    dataset_id=dataset_id,
                    origin=parent.origin,
                    identifier=parent.identifier,
                    rev=local_rev(parent.identifier, parents, fingerprint),
                    parents=parents,
                    data_id=data_row.id,
                    is_head=True,
                    emptied=False,
                    landed=True,
                    conflict_id=parent.conflict_id,
                    fingerprint=fingerprint,
                    envelope=child_envelope(
                        parent.envelope,
                        parent.identifier,
                        timestamp(data_row.created_at),
                        updated_at,
                        _contributor(data_row, kinds, "edited", updated_at),
                    ),
                    consent=parent.consent,
                    risk=parent.risk,
                )
            )
            parent.is_head = False
            parent.data_id = None
            result.revised += 1

        # A memory with no head left keeps no history; a memory with one head
        # left is no longer in conflict.
        memories: dict[tuple[str, str], list[MemoryRevision]] = defaultdict(list)
        for revision in [*revisions, *children]:
            if revision not in session.deleted:
                memories[(revision.origin, revision.identifier)].append(revision)
        for held in memories.values():
            heads = [revision for revision in held if revision.is_head]
            if not heads:
                for revision in held:
                    if revision.data_id is None:
                        await session.delete(revision)
            elif len(heads) == 1:
                heads[0].conflict_id = None

        retired_query = select(MemoryTombstone.origin, MemoryTombstone.identifier).where(
            MemoryTombstone.dataset_id == dataset_id, MemoryTombstone.rev.is_(None)
        )
        if wanted is not None:
            retired_query = retired_query.where(MemoryTombstone.identifier.in_(wanted))
        retired = {tuple(row) for row in await session.execute(retired_query)}

        # (Data row, origin, identifier, envelope, imported_at) of each new memory.
        initial: list[tuple[Any, str, str, dict[str, Any], datetime | None]] = []
        for data_row in unbound:
            adopt = _legacy_memory(data_row)
            if adopt in retired:
                # Forgotten before it had a revision: adopting it would bring
                # the memory back under the retired identifier.
                result.awaiting_erasure.append(data_row.id)
                continue
            if adopt is not None and (
                adopt in memories or (wanted is not None and adopt[1] not in wanted)
            ):
                adopt = None
            if adopt is not None:
                origin, identifier = adopt
                envelope = _legacy_envelope(data_row, _legacy_source(data_row)[1])
                imported_at = data_row.created_at
                result.adopted += 1
            elif wanted is None:
                origin, identifier = store_origin, str(uuid4())
                envelope = _initial_envelope(data_row, kinds)
                imported_at = None
                result.minted += 1
            else:
                continue
            # Later rows see it: a second row of an adopted memory is its own.
            memories[(origin, identifier)] = []
            initial.append((data_row, origin, identifier, envelope, imported_at))

        fingerprints = await asyncio.to_thread(_fingerprints, [entry[0] for entry in initial])
        for data_row, origin, identifier, envelope, imported_at in initial:
            fingerprint = fingerprints[data_row.id]
            children.append(
                MemoryRevision(
                    id=uuid4(),
                    dataset_id=dataset_id,
                    origin=origin,
                    identifier=identifier,
                    rev=local_rev(identifier, [], fingerprint),
                    parents=[],
                    data_id=data_row.id,
                    is_head=True,
                    emptied=False,
                    landed=True,
                    fingerprint=fingerprint,
                    envelope=envelope,
                    imported_at=imported_at,
                )
            )

        # The parents give up their data ids before the children take them.
        await session.flush()
        session.add_all(children)
        await session.commit()
    return result
