"""add() and remember() clone the branch codegraph_config["branch"] names.

The branch reaches the clone from two places: run_tasks, which resolves repository URLs
before any task list runs, and the add task itself. remember() passes it on to add()
inside codegraph_config, and a connected SDK forwards it the same way. The deprecated
branch argument still works, with a FutureWarning. A session_id refuses a branch: the
session path never reaches add().
"""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from uuid import uuid4

import pytest

from cognee.api.v1.serve import state as serve_state

add_module = importlib.import_module("cognee.api.v1.add.add")
remember_module = importlib.import_module("cognee.api.v1.remember.remember")

_REPO = "https://github.com/org/repo"


@pytest.fixture
def executor(monkeypatch):
    """add() with the database and pipeline stubbed; the returned mock records the run."""
    dataset = SimpleNamespace(id=uuid4(), name="documents")
    user = SimpleNamespace(id=uuid4())
    monkeypatch.setattr(serve_state, "get_remote_client", lambda: None)
    monkeypatch.setattr(
        importlib.import_module("cognee.modules.preflight"), "validate_provider_config", Mock()
    )
    monkeypatch.setattr(add_module, "setup", AsyncMock())
    monkeypatch.setattr(
        importlib.import_module("cognee.modules.migrations.startup"),
        "run_migrations_and_block",
        AsyncMock(),
    )
    monkeypatch.setattr(
        add_module, "resolve_authorized_user_dataset", AsyncMock(return_value=(user, dataset))
    )
    monkeypatch.setattr(
        add_module, "resolve_dlt_sources", AsyncMock(side_effect=lambda data, **kw: (data, None))
    )
    monkeypatch.setattr(add_module, "refuse_changed_existing_documents", AsyncMock())
    run = AsyncMock(return_value=None)
    monkeypatch.setattr(add_module, "get_pipeline_executor", lambda **kwargs: run)
    return run


@pytest.mark.asyncio
async def test_the_branch_reaches_run_tasks_and_the_add_task(executor):
    await add_module.add([_REPO, "a note"], codegraph_config={"branch": "dev"})
    await add_module.add(_REPO)

    with_branch, without = executor.await_args_list
    # The note goes on with the URL; the resolver keeps it as text (test_code_repo.py).
    assert with_branch.kwargs["data"] == [_REPO, "a note"]
    # run_tasks resolves repository URLs before the task list runs, from the extras.
    assert with_branch.kwargs["extras"] == {"repo_branch": "dev"}
    assert with_branch.kwargs["tasks"][0].default_params["kwargs"]["branch"] == "dev"
    assert without.kwargs["extras"] == {"repo_branch": None}

    with pytest.raises(ValueError, match="Invalid branch name"):  # never reaches git
        await add_module.add(_REPO, codegraph_config={"branch": "-x"})
    assert executor.await_count == 2


@pytest.mark.asyncio
async def test_the_deprecated_branch_argument_still_clones_the_branch(executor):
    with pytest.warns(FutureWarning, match="branch argument is deprecated"):
        await add_module.add([_REPO, "a note"], branch="dev")
    run = executor.await_args
    assert run.kwargs["extras"] == {"repo_branch": "dev"}
    assert run.kwargs["tasks"][0].default_params["kwargs"]["branch"] == "dev"

    with pytest.warns(FutureWarning), pytest.raises(ValueError, match="Pass the branch once"):
        await add_module.add(_REPO, branch="dev", codegraph_config={"branch": "main"})
    assert executor.await_count == 1


@pytest.mark.asyncio
async def test_remember_passes_the_branch_to_add_and_not_to_cognify(stub_run_reservation):
    import cognee

    user = MagicMock(id=uuid4())
    dataset = MagicMock(id=uuid4())

    with (
        patch("cognee.shared.utils.send_telemetry"),
        patch.object(serve_state, "get_remote_client", return_value=None),
        patch("cognee.modules.engine.operations.setup.setup", AsyncMock()),
        patch("cognee.modules.users.methods.get_default_user", AsyncMock(return_value=user)),
        patch.object(
            remember_module,
            "resolve_authorized_user_datasets",
            AsyncMock(return_value=(user, [dataset])),
        ),
        patch("cognee.api.v1.add.add", AsyncMock()) as add,
        patch("cognee.api.v1.cognify.cognify", AsyncMock(return_value={})) as cognify,
    ):
        await cognee.remember(
            _REPO, dataset_name="code", codegraph_config={"branch": "dev"}, self_improvement=False
        )
        with pytest.warns(FutureWarning, match="branch argument is deprecated"):
            await cognee.remember(_REPO, dataset_name="code", branch="dev", self_improvement=False)

    assert add.await_count == 2
    for call in add.await_args_list:
        assert call.kwargs["codegraph_config"] == {"branch": "dev"}
        assert "branch" not in call.kwargs
    assert "branch" not in cognify.await_args.kwargs


@pytest.mark.asyncio
async def test_a_branch_with_a_session_id_is_refused(monkeypatch):
    # The session path never reaches add(): it would ingest without the branch asked for.
    monkeypatch.setattr(serve_state, "get_remote_client", lambda: None)
    monkeypatch.setattr(
        importlib.import_module("cognee.modules.migrations.startup"),
        "run_migrations_and_block",
        AsyncMock(),
    )

    with pytest.raises(ValueError, match="branch is not supported when session_id"):
        await remember_module.remember(_REPO, session_id="s1", codegraph_config={"branch": "dev"})
    with (
        pytest.warns(FutureWarning),
        pytest.raises(ValueError, match="branch is not supported when session_id"),
    ):
        await remember_module.remember(_REPO, session_id="s1", branch="dev")


@pytest.mark.asyncio
async def test_a_connected_add_forwards_the_branch_in_codegraph_config(monkeypatch):
    client = Mock(add=AsyncMock(return_value={}))
    monkeypatch.setattr(serve_state, "get_remote_client", lambda: client)

    await add_module.add(_REPO, codegraph_config={"branch": "dev"})
    with pytest.warns(FutureWarning):
        await add_module.add(_REPO, branch="dev")

    assert client.add.await_count == 2
    for call in client.add.await_args_list:
        assert call.kwargs["codegraph_config"] == {"branch": "dev"}


@pytest.mark.asyncio
async def test_a_connected_remember_forwards_the_branch_in_codegraph_config(monkeypatch):
    client = Mock(remember=AsyncMock(return_value={}))
    monkeypatch.setattr(serve_state, "get_remote_client", lambda: client)
    monkeypatch.setattr(
        importlib.import_module("cognee.modules.migrations.startup"),
        "run_migrations_and_block",
        AsyncMock(),
    )

    await remember_module.remember(_REPO, codegraph_config={"branch": "dev"})
    with pytest.warns(FutureWarning):
        await remember_module.remember(_REPO, branch="dev")

    assert client.remember.await_count == 2
    for call in client.remember.await_args_list:
        assert call.kwargs["codegraph_config"] == {"branch": "dev"}
        assert "branch" not in call.kwargs
