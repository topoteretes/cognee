"""Journey: a repository remember shows its runs in progress from the moment it answers.

A declared repository (``codegraph_config={"treat_as_repository": True}``, which
``content_type="code"`` stands for) is added with one ``add()`` per repository and
built with one ``cognify(data=...)``. In the background ``remember()`` answers before
any of them ran, so their runs are reserved up front, as for any other remember: a
client polling right away must see the build in progress (also through the
``code_graph_pipeline`` alias), not the dataset's previous runs, and the run id it
was handed must be the build. A repository that cannot be added, or a batch of
which none could be, must leave no run in progress.
"""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import select

import cognee
from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.pipelines import run_ownership
from cognee.modules.pipelines.models import PipelineRun, PipelineRunStatus
from cognee.shared.pipeline_names import (
    ADD_PIPELINE_NAME,
    CODE_GRAPH_PIPELINE_NAME,
    COGNIFY_PIPELINE_NAME,
)

DATASET = "journey_background_repositories"
CODE_ONLY = {"treat_as_repository": True, "include_documents": False}

STARTED = PipelineRunStatus.DATASET_PROCESSING_STARTED
COMPLETED = PipelineRunStatus.DATASET_PROCESSING_COMPLETED
ERRORED = PipelineRunStatus.DATASET_PROCESSING_ERRORED


def _project(root: Path, name: str) -> Path:
    """A small Python project: enough for the code route to build a graph."""
    project = root / name
    (project / name).mkdir(parents=True)
    (project / "pyproject.toml").write_text(f'[project]\nname = "{name}"\nversion = "0.1"\n')
    (project / name / "__init__.py").write_text("")
    (project / name / "prices.py").write_text(
        "def price(quantity):\n    return quantity * 3\n\n\n"
        "def total(quantity):\n    return price(quantity) + 1\n"
    )
    return project


async def _statuses(dataset_id: UUID, *pipelines: str) -> dict:
    """The dataset's status per pipeline, as a status poll reads it."""
    names = list(pipelines or (ADD_PIPELINE_NAME, COGNIFY_PIPELINE_NAME))
    statuses = await cognee.datasets.get_status([dataset_id], names)
    status = statuses.get(str(dataset_id))
    # One pipeline asked for answers with its status alone.
    return {names[0]: status} if len(names) == 1 else dict(status or {})


async def _run_rows(dataset_id: UUID, pipeline_name: str) -> list[PipelineRun]:
    async with get_relational_engine().get_async_session() as session:
        rows = await session.execute(
            select(PipelineRun)
            .where(PipelineRun.dataset_id == dataset_id)
            .where(PipelineRun.pipeline_name == pipeline_name)
            .order_by(PipelineRun.created_at)
        )
        return list(rows.scalars().all())


def _held_markers(rows: list[PipelineRun]) -> list[str]:
    tokens = {(row.run_info or {}).get("recovery_lock") for row in rows} - {None}
    return [token for token in tokens if run_ownership._lock_path(token).exists()]


async def _runs_left_in_progress(dataset_id: UUID) -> list:
    """Run ids whose newest row is still STARTED: a run nobody will ever close."""
    open_runs = []
    for pipeline_name in (ADD_PIPELINE_NAME, COGNIFY_PIPELINE_NAME):
        newest = {}
        for row in await _run_rows(dataset_id, pipeline_name):
            newest[row.pipeline_run_id] = row.status
        open_runs += [run_id for run_id, status in newest.items() if status == STARTED]
    return open_runs


async def _built_first_repository(root: Path) -> UUID:
    first = await cognee.remember(
        str(_project(root, "first")),
        dataset_name=DATASET,
        codegraph_config=CODE_ONLY,
        self_improvement=False,
    )
    assert first.status == "completed", first
    dataset_id = UUID(str(first.dataset_id))
    assert await _statuses(dataset_id) == {
        ADD_PIPELINE_NAME: COMPLETED,
        COGNIFY_PIPELINE_NAME: COMPLETED,
    }
    return dataset_id


@pytest.mark.journey
@pytest.mark.asyncio
async def test_a_background_repository_remember_shows_its_build_in_progress_from_its_answer(
    clean_env, default_user
):
    dataset_id = await _built_first_repository(clean_env)

    result = await cognee.remember(
        [str(_project(clean_env, "second")), str(_project(clean_env, "third"))],
        dataset_name=DATASET,
        codegraph_config=CODE_ONLY,
        run_in_background=True,
        self_improvement=False,
    )

    assert result.status == "running"
    run_id = result.pipeline_run_id
    assert run_id is not None, "a background remember must hand out its run id at once"
    assert await _statuses(dataset_id) == {
        ADD_PIPELINE_NAME: STARTED,
        COGNIFY_PIPELINE_NAME: STARTED,
    }
    # A client that still polls the deprecated name sees the build too.
    assert await _statuses(dataset_id, CODE_GRAPH_PIPELINE_NAME) == {
        CODE_GRAPH_PIPELINE_NAME: STARTED
    }

    await result

    assert result.status == "completed", result
    assert result.pipeline_run_id == run_id
    assert [item.get("pipeline_run_id") for item in result.items] == [run_id, run_id]
    assert await _statuses(dataset_id) == {
        ADD_PIPELINE_NAME: COMPLETED,
        COGNIFY_PIPELINE_NAME: COMPLETED,
    }
    cognify_rows = await _run_rows(dataset_id, COGNIFY_PIPELINE_NAME)
    assert str(cognify_rows[-1].pipeline_run_id) == run_id
    assert [row.status for row in cognify_rows[-3:]] == [STARTED, STARTED, COMPLETED]
    # One add run per repository, each reserved, started and completed under its id.
    add_rows = await _run_rows(dataset_id, ADD_PIPELINE_NAME)
    this_remember = [row for row in add_rows if row.created_at >= cognify_rows[-3].created_at]
    assert len({row.pipeline_run_id for row in this_remember}) == 2
    assert await _runs_left_in_progress(dataset_id) == []
    assert _held_markers(add_rows + cognify_rows) == []


@pytest.mark.journey
@pytest.mark.asyncio
async def test_a_repository_that_cannot_be_added_leaves_no_run_in_progress(clean_env, default_user):
    dataset_id = await _built_first_repository(clean_env)

    result = await cognee.remember(
        [str(clean_env / "not-a-project"), str(_project(clean_env, "second"))],
        dataset_name=DATASET,
        codegraph_config=CODE_ONLY,
        run_in_background=True,
        self_improvement=False,
    )
    await result

    assert [item.get("status") for item in result.items] == ["errored", None]
    assert await _statuses(dataset_id) == {
        ADD_PIPELINE_NAME: COMPLETED,
        COGNIFY_PIPELINE_NAME: COMPLETED,
    }
    assert await _runs_left_in_progress(dataset_id) == []
    rows = await _run_rows(dataset_id, ADD_PIPELINE_NAME) + await _run_rows(
        dataset_id, COGNIFY_PIPELINE_NAME
    )
    assert _held_markers(rows) == []


@pytest.mark.journey
@pytest.mark.asyncio
async def test_a_batch_with_nothing_stored_closes_its_build_as_not_started(clean_env, default_user):
    dataset_id = await _built_first_repository(clean_env)

    result = await cognee.remember(
        [str(clean_env / "missing-one"), str(clean_env / "missing-two")],
        dataset_name=DATASET,
        codegraph_config=CODE_ONLY,
        run_in_background=True,
        self_improvement=False,
    )
    await result

    assert result.status == "errored"
    assert await _statuses(dataset_id, COGNIFY_PIPELINE_NAME) == {COGNIFY_PIPELINE_NAME: ERRORED}
    cognify_rows = await _run_rows(dataset_id, COGNIFY_PIPELINE_NAME)
    assert cognify_rows[-1].error_class == "PipelineRunNotStartedError"
    assert "No code repository was stored" in str((cognify_rows[-1].run_info or {}).get("error"))
    assert await _runs_left_in_progress(dataset_id) == []
