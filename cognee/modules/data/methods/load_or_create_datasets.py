from uuid import UUID

from cognee.modules.data.exceptions import DatasetNotFoundError
from cognee.modules.data.methods.create_authorized_dataset import create_authorized_dataset
from cognee.modules.data.models import Dataset


async def load_or_create_datasets(
    dataset_names: list[str | UUID], existing_datasets: list[Dataset], user
) -> list[Dataset]:
    """
    Given a list of dataset identifiers (names or UUIDs), return Dataset instances:
      - If an identifier matches an existing Dataset (by name or id), reuse it.
      - Otherwise, create a new Dataset with a unique id.
    """
    result: list[Dataset] = []
    by_name: dict[str, Dataset] = {}
    by_id: dict[UUID, Dataset] = {}
    for ds in existing_datasets:
        by_name.setdefault(ds.name, ds)
        by_id.setdefault(ds.id, ds)

    for identifier in dataset_names:
        # Try to find a matching dataset in the existing list
        # If no matching dataset is found return None
        match = by_id.get(identifier) if isinstance(identifier, UUID) else by_name.get(identifier)


        if match:
            result.append(match)
            continue

        # If the identifier is a UUID but nothing matched, that's an error
        if isinstance(identifier, UUID):
            raise DatasetNotFoundError(f"Dataset with given UUID does not exist: {identifier}")

        new_dataset = await create_authorized_dataset(identifier, user)

        result.append(new_dataset)

    return result
