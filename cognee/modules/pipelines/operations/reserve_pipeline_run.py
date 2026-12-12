"""Record a pipeline run as started before its pipeline begins.

A caller that answers before its work starts reserves the runs first:
``remember()`` returns, in the background, ahead of its ``add()`` and
``cognify()``, and a status poll for the dataset would otherwise show the
previous runs' outcome until each pipeline is reached. A reserved run is the
run's STARTED row and its ownership lock, so status readers see the dataset in
progress at once and the caller can hand out the run id.

``run_pipeline(reserved_run=...)`` continues a reserved run: under the same id
and the same ownership lock, which the pipeline then releases as it does for a
run it started itself. It records its own start under that id, since other runs
may have written rows for the dataset in between and a dataset's status is its
newest row. A reserved run no pipeline continues is closed with
``fail_unstarted_runs``. If the process dies first, the lock is free and startup
recovery closes the run as abandoned, like any started run.
"""

from dataclasses import dataclass
from uuid import UUID

from cognee.modules.pipelines.exceptions import PipelineRunNotStartedError
from cognee.modules.pipelines.models import PipelineRun
from cognee.modules.pipelines.run_ownership import (
    RunOwnership,
    release_run_ownership,
    take_run_ownership,
)
from cognee.modules.pipelines.utils import generate_pipeline_id
from cognee.modules.users.models import User

from .log_pipeline_run_error import log_pipeline_run_error
from .log_pipeline_run_start import log_pipeline_run_start


@dataclass
class ReservedPipelineRun:
    """One run of ``pipeline_name`` on one dataset, recorded as started and not yet running."""

    pipeline_run: PipelineRun
    ownership: RunOwnership
    user: User
    # A pipeline recorded its start under this run's id and closes it.
    continued: bool = False

    @property
    def pipeline_run_id(self) -> UUID:
        return self.pipeline_run.pipeline_run_id

    @property
    def pipeline_name(self) -> str:
        return self.pipeline_run.pipeline_name

    @property
    def dataset_id(self) -> UUID:
        return self.pipeline_run.dataset_id

    def require_only_dataset(self, datasets: list) -> None:
        """Refuse a call that covers anything but this run's dataset, before it runs."""
        dataset_ids = [dataset.id for dataset in datasets]
        if dataset_ids != [self.dataset_id]:
            raise ValueError(
                f"Run {self.pipeline_run_id} is reserved for dataset {self.dataset_id}, "
                f"but the call covers {', '.join(map(str, dataset_ids)) or 'no dataset'}."
            )

    def require_pipeline(self, pipeline_id: UUID) -> None:
        """Refuse a pipeline that cannot continue this run.

        ``pipeline_id`` identifies the user, the dataset and the pipeline name, so
        one comparison refuses a run reserved for any other of the three.
        """
        if self.continued:
            raise ValueError(f"Run {self.pipeline_run_id} is already continued by a pipeline.")
        if pipeline_id != self.pipeline_run.pipeline_id:
            raise ValueError(
                f"Run {self.pipeline_run_id} is reserved for {self.pipeline_name} on dataset "
                f"{self.dataset_id} as user {self.user.id}; another pipeline, dataset or user "
                "cannot continue it."
            )


async def reserve_pipeline_run(
    pipeline_name: str, dataset_id: UUID, user: User
) -> ReservedPipelineRun:
    """Write the STARTED row of a ``pipeline_name`` run on ``dataset_id`` and hold its lock.

    The caller has authorized ``user`` to write the dataset. Pass the result to
    the call that runs the pipeline (``add(reserved_run=...)``,
    ``cognify(reserved_run=...)``), and to ``fail_unstarted_runs`` when that
    call may never be reached.
    """
    ownership = take_run_ownership()
    try:
        pipeline_run = await log_pipeline_run_start(
            generate_pipeline_id(user.id, dataset_id, pipeline_name),
            pipeline_name,
            dataset_id,
            user=user,
            recovery_token=ownership.token,
        )
    except BaseException:
        # No row names the marker, so nothing would ever remove it.
        ownership.closed = True
        release_run_ownership(ownership)
        raise
    return ReservedPipelineRun(pipeline_run, ownership, user)


async def fail_unstarted_runs(
    reserved_runs: list[ReservedPipelineRun], error: BaseException
) -> None:
    """Close every reserved run no pipeline continued, as not started because of ``error``.

    The ERRORED row carries ``PipelineRunNotStartedError`` naming ``error``, so it
    does not read as a failure of the pipeline itself. A continued run is its
    pipeline's to close and is left alone, and so is one this already closed. Each
    row is written before its lock is released, so recovery never finds a started
    run whose lock is free.
    """
    for reserved in reserved_runs:
        if reserved.continued or reserved.ownership.closed:
            continue
        run = reserved.pipeline_run
        await log_pipeline_run_error(
            run.pipeline_run_id,
            run.pipeline_id,
            run.pipeline_name,
            run.dataset_id,
            PipelineRunNotStartedError(run.pipeline_name, error),
            user=reserved.user,
            started_at=run.started_at,
        )
        reserved.ownership.closed = True
        release_run_ownership(reserved.ownership)
