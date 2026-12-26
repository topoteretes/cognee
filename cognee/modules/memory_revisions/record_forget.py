"""A forget this store performs (RUNTIME.md 3.4, 4.4): the tombstone it leaves."""

from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import select

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.migration.omp import OMPContributor, OMPTombstone
from cognee.modules.users.models import User
from cognee.modules.users.permissions.methods.get_dataset_grants import principal_name

from .identity import timestamp
from .models import MemoryRevision
from .receive_tombstone import receive_tombstone

# The reasons a tombstone may state (SPEC.md 3.3.4). No free text.
FORGET_REASONS = ("user_request", "legal", "retention_expiry", "error")


def validate_forget_reason(reason: str | None) -> None:
    """Raise ``ValueError`` for a reason outside ``FORGET_REASONS``."""
    if reason is not None and reason not in FORGET_REASONS:
        raise ValueError(f"reason must be one of {', '.join(FORGET_REASONS)}; got {reason!r}.")


@dataclass
class ForgottenMemory:
    origin: str
    identifier: str
    # Every Data row holding content of the memory, the forgotten one included:
    # erase them, then ``confirm_erased``. One may name a row that is gone.
    data_ids: list[UUID]


async def record_forget(
    dataset_id: UUID, data_id: UUID, *, forgotten_by: User, reason: str | None = None
) -> ForgottenMemory | None:
    """Retire the memory that ``data_id`` holds a revision of, before it is erased.

    Writes a tombstone without ``rev`` for the memory's ``(origin,
    identifier)``, naming ``forgotten_by`` as the one who forgot, and empties
    every revision the dataset holds of it. The caller then erases the
    returned Data rows: every head goes, not only the one named. Nothing is
    erased here, so a failure leaves the content as it was.

    Returns ``None``, and writes nothing, when no revision row names
    ``data_id``: the row never left this store as a memory, so deleting it is
    a local delete. Repeating a forget whose erasure was interrupted returns
    the same rows again.
    """
    validate_forget_reason(reason)
    engine = get_relational_engine()
    async with engine.get_async_session() as session:
        memory = (
            await session.execute(
                select(MemoryRevision.origin, MemoryRevision.identifier).where(
                    MemoryRevision.dataset_id == dataset_id, MemoryRevision.data_id == data_id
                )
            )
        ).first()
    if memory is None:
        return None
    origin, identifier = memory

    forgotten_at = timestamp(datetime.now(timezone.utc))
    tombstone = OMPTombstone(
        origin=origin,
        identifier=identifier,
        forgotten_at=forgotten_at,
        reason=reason,
        provenance=[
            OMPContributor(
                id=principal_name(
                    "user", forgotten_by.id, is_agent=forgotten_by.parent_user_id is not None
                ),
                kind="human" if forgotten_by.parent_user_id is None else "agent",
                contribution="forgot",
                at=forgotten_at,
            )
        ],
    )
    received = await receive_tombstone(
        dataset_id, tombstone, default_origin=origin, can_delete=True
    )
    return ForgottenMemory(origin, identifier, received.data_ids)
