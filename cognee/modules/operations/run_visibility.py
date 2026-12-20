"""Which ``pipeline_runs`` rows a user may read.

One predicate for every reader of the table (the activity feed, memory usage,
coverage and health), so they cannot disagree about what a caller sees.
"""

from uuid import UUID

from sqlalchemy import ColumnElement, or_

from cognee.modules.pipelines.models import PipelineRun
from cognee.modules.users.methods.get_visible_user_ids import get_visible_user_ids
from cognee.modules.users.permissions.methods.get_permitted_dataset_ids import (
    get_permitted_dataset_ids,
)
from cognee.modules.users.permissions.methods.get_specific_user_permission_datasets import (
    get_specific_user_permission_datasets,
)


async def visible_runs(
    user_id: UUID, dataset_id: UUID | None = None
) -> tuple[ColumnElement[bool], set[UUID]]:
    """The rows ``user_id`` may read, and the datasets among them it can read.

    With ``dataset_id``: that dataset's rows only, and a dataset the caller
    cannot read raises ``PermissionDeniedError`` rather than matching nothing.
    Without it: the rows the caller or its agents triggered, plus the rows of
    every dataset shared with it. A row can be visible through its user while
    its dataset is not readable (write-only access, or read revoked since), so
    the readable datasets are returned for callers that gate dataset content.
    """
    if dataset_id is not None:
        permitted = await get_specific_user_permission_datasets(user_id, "read", [dataset_id])
        readable = {dataset.id for dataset in permitted}
        return PipelineRun.dataset_id.in_(readable), readable

    readable = set(await get_permitted_dataset_ids(user_id))
    terms = [PipelineRun.user_id.in_(await get_visible_user_ids(user_id))]
    if readable:
        terms.append(PipelineRun.dataset_id.in_(readable))
    return or_(*terms), readable
