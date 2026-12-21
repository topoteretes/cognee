"""SDK entry point: close a memory's conflict with a resolution revision (RUNTIME.md 3.2)."""

from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from cognee.modules.observability import new_span
from cognee.modules.users.permissions.methods.get_dataset_grants import principal_name


async def resolve_memory_conflict(
    identifier: str,
    keep_rev: str,
    origin: str | None = None,
    *,
    dataset: str | UUID,
    user=None,
) -> dict[str, Any]:
    """Keep one head of a memory that has several and supersede the others.

    An import that reports ``branched`` leaves a memory with two or more
    heads (``cognee.lookup`` returns each with the ``conflict`` id). This
    mints a resolution revision with the content of the head ``keep_rev``; it
    supersedes every head, so the next export tells other stores which one
    won. The content of the other heads is erased.

    Args:
        identifier: The memory's identifier.
        keep_rev: The ``rev`` of the head whose content stays.
        origin: The origin the identifier belongs to. Absent: this store's own.
        dataset: The dataset holding the memory (name or id).
        user: User context; defaults to the default user. Needs ``delete`` on
            the dataset, since the losing heads' content is erased.

    Returns:
        ``{"origin", "identifier", "rev"}`` of the resolution revision.

    Raises:
        DatasetNotFoundError: no such dataset the user may delete from.
        ValueError: the memory has fewer than two heads, ``keep_rev`` is not a
            head with content, or a head's body is still being stored.
    """
    from cognee.modules.data.exceptions.exceptions import DatasetNotFoundError
    from cognee.modules.data.methods import get_authorized_existing_datasets
    from cognee.modules.memory_revisions.get_store_origin import get_store_origin
    from cognee.modules.memory_revisions.identity import timestamp
    from cognee.modules.memory_revisions.resolve_conflict import resolve_conflict
    from cognee.modules.migration.import_source import _erase_data_rows, _sync_local
    from cognee.modules.migration.omp import OMPContributor
    from cognee.modules.users.methods import get_default_user

    with new_span("cognee.api.resolve_memory_conflict"):
        if user is None:
            user = await get_default_user()
        datasets = await get_authorized_existing_datasets([dataset], "delete", user)
        if not datasets:
            raise DatasetNotFoundError(message=f"Dataset not found or not deletable: {dataset}")
        dataset_id = datasets[0].id
        origin = origin or await get_store_origin()

        # Local edits of the heads become revisions first, so the head kept is
        # the content as it is now.
        await _sync_local(dataset_id, {identifier}, user)
        resolved = await resolve_conflict(
            dataset_id,
            origin,
            identifier,
            keep_rev,
            OMPContributor(
                id=principal_name("user", user.id, is_agent=user.parent_user_id is not None),
                kind="human" if user.parent_user_id is None else "agent",
                contribution="resolved",
                at=timestamp(datetime.now(timezone.utc)),
            ),
        )
        await _erase_data_rows(dataset_id, resolved.superseded_data_ids, user)
        return {"origin": origin, "identifier": identifier, "rev": resolved.rev}
