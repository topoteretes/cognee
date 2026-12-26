from typing import Any
from uuid import UUID

from sqlalchemy import select

from cognee.exceptions import CogneeValidationError
from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.data.models import Data


async def get_selected_dataset_data(dataset_id: UUID, data: Any) -> Any:
    """Return a pipeline's data selection with every selected Data row read from the database.

    A Data row is selected by the row itself or by its id (a ``UUID``). A row selected
    more than once is returned once, where it first appears: the run would otherwise
    process it once per time it was passed.

    Call it under the dataset lock: a row may have been updated or deleted since the
    caller loaded it. A Data instance whose row was deleted is dropped, so a selection
    that empties runs over no data, never over the whole dataset. Items that are neither
    Data rows nor ids pass through, and a selection without any is returned unchanged.

    Raises CogneeValidationError when a selected row belongs to another dataset, and when
    an id names no Data row. Both raise the same error, so it does not show whether an id
    exists in a dataset the caller cannot read. A NULL dataset_id only exists before the
    startup backfill stamps legacy rows.
    """
    items = data if isinstance(data, (list, tuple)) else [data]
    selected_ids = [
        item.id if isinstance(item, Data) else item
        for item in items
        if isinstance(item, (Data, UUID))
    ]
    if not selected_ids:
        return data

    async with get_relational_engine().get_async_session() as session:
        rows = await session.scalars(select(Data).where(Data.id.in_(selected_ids)))
        current = {row.id: row for row in rows}

    selection = []
    returned_ids: set[UUID] = set()
    rejected_ids: list[str] = []
    for item in items:
        if not isinstance(item, (Data, UUID)):
            selection.append(item)
            continue

        row_id = item.id if isinstance(item, Data) else item
        row = current.get(row_id)
        if row is None and isinstance(item, Data):
            continue  # deleted since the caller loaded it
        if row is None or row.dataset_id not in (None, dataset_id):
            rejected_ids.append(str(row_id))
        elif row_id not in returned_ids:
            returned_ids.add(row_id)
            selection.append(row)

    if rejected_ids:
        raise CogneeValidationError(
            f"Data rows {', '.join(dict.fromkeys(rejected_ids))} do not belong to "
            f"dataset {dataset_id}.",
            remediation=(
                "Pass only Data rows of the dataset the pipeline runs on, or their ids, "
                "or run the pipeline on the dataset that owns them."
            ),
        )

    return selection
