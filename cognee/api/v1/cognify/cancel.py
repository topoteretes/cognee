from uuid import UUID

from cognee.modules.users.models import User


async def cancel_cognify(dataset_id: UUID | str, user: User | None = None) -> dict:
    """Stop the dataset's running background cognify run.

    Returns once the cancel is requested, as
    ``{"status": "cancelling", "dataset_id": ..., "pipeline_run_id": ...}``. The run
    then rolls back the items it had not finished, keeps the ones it completed, and
    closes as errored with ``CancelledPipelineRunError``; a new ``cognify`` on the
    dataset skips the completed items.

    Connected to a remote instance (``cognee.serve()``), the cancel is sent there;
    otherwise it applies to runs started with ``run_in_background=True`` in this
    process.

    Raises:
        PermissionDeniedError: ``user`` may not write to the dataset, or it does not exist.
        CognifyNotRunningError: the dataset has no cognify run in progress.
        CognifyRunNotCancellableError: the run is not a background run of this process.
    """
    from cognee.api.v1.serve.state import get_remote_client

    dataset_id = UUID(str(dataset_id))

    client = get_remote_client()
    if client is not None:
        return await client.cancel_cognify(dataset_id)

    from cognee.modules.cognify.cancel import request_cognify_cancel
    from cognee.modules.data.exceptions.exceptions import DatasetNotFoundError
    from cognee.modules.data.methods import get_authorized_dataset
    from cognee.modules.users.methods import get_default_user

    if user is None:
        user = await get_default_user()
    if await get_authorized_dataset(user, dataset_id, permission_type="write") is None:
        raise DatasetNotFoundError(f"Dataset {dataset_id} not found.")

    pipeline_run_id = await request_cognify_cancel(dataset_id)
    return {
        "status": "cancelling",
        "dataset_id": str(dataset_id),
        "pipeline_run_id": str(pipeline_run_id),
    }
