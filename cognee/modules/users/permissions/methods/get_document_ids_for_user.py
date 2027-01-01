from uuid import UUID

from cognee.infrastructure.databases.exceptions import EntityNotFoundError
from cognee.modules.data.methods import get_dataset_data


async def get_document_ids_for_user(
    user_id: UUID, dataset_ids: list[UUID] | None = None
) -> list[str]:
    """
        Return a list of document ids for which the user has read permission.
        Includes access inherited from roles, tenants and the user's agents,
        limited to the user's active tenant.
        If dataset_ids are specified, return only documents from those datasets
        (still restricted to the ones the user can actually read).
    Args:
        user_id: Id of the user
        dataset_ids: Optional list of dataset ids to restrict the result to

    Returns:
        list[str]: List of document ids for which the user has read permission
    """
    # Imported here to avoid circular imports between the users packages.
    from cognee.modules.users.permissions.methods.get_readable_datasets import (
        get_readable_datasets,
    )

    try:
        datasets = await get_readable_datasets(user_id)
    except EntityNotFoundError:
        return []

    readable_dataset_ids = [dataset.id for dataset in datasets]

    if dataset_ids is not None:
        # Keep only the requested datasets the user is allowed to read.
        requested = set(dataset_ids)
        readable_dataset_ids = [
            dataset_id for dataset_id in readable_dataset_ids if dataset_id in requested
        ]

    document_ids = []
    for dataset_id in readable_dataset_ids:
        data_list = await get_dataset_data(dataset_id)
        document_ids.extend([data.id for data in data_list])

    return document_ids
