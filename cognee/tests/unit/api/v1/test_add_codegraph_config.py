"""add() clones a repository with codegraph_config: credentials and documents.

add() reads ``repo_credentials``, ``include_documents`` and ``treat_as_repository``. A
call that sets one runs the repository resolver ahead of the pipeline, with the options,
because the runner resolves with the defaults. The options need a repository to apply to. While connected to
a remote instance they are sent to it.
"""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from cognee.api.v1.serve import state as serve_state
from cognee.exceptions import CogneeValidationError
from cognee.tasks.code_graph.config import validate_codegraph_config
from cognee.tasks.ingestion.data_item import DataItem

add_module = importlib.import_module("cognee.api.v1.add.add")

_REPO = "https://github.com/org/repo.git"


def _manifest(url=True):
    """What resolving a repository gives: a code_repo manifest, with its URL if cloned."""
    metadata = {"source": "code_repo"}
    if url:
        metadata["repo_url"] = _REPO
    return DataItem(data="{}", label="code_repo:repo", system_metadata=metadata)


@pytest.fixture
def executor(monkeypatch):
    """add() with the database and pipeline stubbed; the returned mocks record the run."""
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
    resolver = AsyncMock(side_effect=lambda data, **kwargs: [_manifest()])
    monkeypatch.setattr(add_module, "resolve_data_directories", resolver)
    return SimpleNamespace(run=run, resolver=resolver, dataset=dataset, user=user)


def test_the_config_accepts_only_its_keys_and_real_values():
    assert validate_codegraph_config(None) == {}
    assert validate_codegraph_config({"repo_credentials": "tok", "include_documents": None}) == {
        "repo_credentials": "tok"
    }
    with pytest.raises(ValueError, match="Unknown codegraph_config keys: depth"):
        validate_codegraph_config({"depth": 1})
    with pytest.raises(TypeError, match="must be a bool"):  # "false" is truthy
        validate_codegraph_config({"include_documents": "false"})
    with pytest.raises(TypeError, match="must be a str, got bytes"):
        validate_codegraph_config({"repo_credentials": b"tok"})
    for token in ("", "  ", " tok ", "tok\n"):  # one error for a blank or padded token
        with pytest.raises(ValueError, match="non-blank token"):
            validate_codegraph_config({"repo_credentials": token})
    with pytest.raises(ValueError, match="Unknown codegraph_config keys: 1"):
        validate_codegraph_config({1: "x"})
    with pytest.raises(TypeError, match="must be a dict"):
        validate_codegraph_config(["include_documents"])


@pytest.mark.asyncio
async def test_options_resolve_the_repository_ahead_of_the_run(executor):
    await add_module.add(
        _REPO,
        branch="dev",
        codegraph_config={"repo_credentials": "tok", "include_documents": False},
    )

    executor.resolver.assert_awaited_once()
    assert executor.resolver.await_args.args == (_REPO,)
    assert executor.resolver.await_args.kwargs == {
        "include_subdirectories": True,
        "user": executor.user,
        "dataset_id": executor.dataset.id,
        "credentials": "tok",
        "include_documents": False,
        "treat_as_repository": False,
        "branch": "dev",
    }
    # The pipeline then runs on the resolved items, not on the original spec.
    assert [item.label for item in executor.run.await_args.kwargs["data"]] == ["code_repo:repo"]


@pytest.mark.asyncio
async def test_declared_repositories_are_resolved_ahead_of_the_run_unscreened(
    executor, monkeypatch
):
    """An ssh remote is not text: with the server-path gate closed the text screen
    would wrap it, so declared specs go to the resolver as given."""
    from cognee.tasks.ingestion.save_data_item_to_storage import settings as save_data_settings

    monkeypatch.setattr(save_data_settings, "accept_local_file_path", False)
    spec = "git@github.com:org/repo.git"

    await add_module.add(spec, codegraph_config={"treat_as_repository": True})

    assert executor.resolver.await_args.args == (spec,)
    assert executor.resolver.await_args.kwargs["treat_as_repository"] is True
    assert [item.label for item in executor.run.await_args.kwargs["data"]] == ["code_repo:repo"]


@pytest.mark.asyncio
async def test_a_refused_declared_local_path_creates_no_dataset(executor, monkeypatch):
    """The gate is closed before the dataset is resolved, which would create it."""
    from cognee.modules.ingestion.exceptions import IngestionError
    from cognee.tasks.ingestion.save_data_item_to_storage import settings as save_data_settings

    monkeypatch.setattr(save_data_settings, "accept_local_file_path", False)

    with pytest.raises(IngestionError, match="ACCEPT_LOCAL_FILE_PATH=false"):
        await add_module.add("/srv/repo", codegraph_config={"treat_as_repository": True})

    add_module.resolve_authorized_user_dataset.assert_not_awaited()
    executor.resolver.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_call_without_options_leaves_resolving_to_the_runner(executor):
    await add_module.add(_REPO)
    await add_module.add(
        _REPO,
        codegraph_config={"include_documents": True, "index_vectors": True, "batch_size": 5},
    )

    executor.resolver.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_token_never_reaches_the_pipeline_arguments(executor):
    await add_module.add(_REPO, codegraph_config={"repo_credentials": "s3cret-tok"})

    assert "s3cret-tok" not in repr(executor.run.await_args)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config", [{"repo_credentials": "tok"}, {"include_documents": False}], ids=["token", "docs"]
)
async def test_options_with_nothing_to_apply_them_to_are_refused(executor, config):
    """Plain text resolves to no repository: the options would be silently ignored."""
    executor.resolver.side_effect = lambda data, **kwargs: ["a note"]

    with pytest.raises(CogneeValidationError, match="codegraph_config applies to repositories"):
        await add_module.add("a note", codegraph_config=config)

    executor.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_item_without_system_metadata_is_not_a_repository(executor):
    """DataItem.system_metadata defaults to None: it must be skipped, not crash."""
    executor.resolver.side_effect = lambda data, **kwargs: [
        _manifest(),
        DataItem(data="a note", label="note"),
    ]

    await add_module.add(_REPO, codegraph_config={"include_documents": False})

    executor.run.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_token_for_a_local_directory_is_refused(executor):
    executor.resolver.side_effect = lambda data, **kwargs: [_manifest(url=False)]

    with pytest.raises(CogneeValidationError, match="repository URLs, not to a local directory"):
        await add_module.add("/some/repo", codegraph_config={"repo_credentials": "tok"})

    executor.run.assert_not_awaited()

    # Without a token the same local repository is fine: only documents are left out.
    await add_module.add("/some/repo", codegraph_config={"include_documents": False})
    executor.run.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_remote_instance_is_sent_the_options(monkeypatch):
    """The client refuses a server that predates the field, so nothing is dropped."""
    client = SimpleNamespace(add=AsyncMock(return_value={"status": "ok"}))
    monkeypatch.setattr(serve_state, "get_remote_client", lambda: client)
    config = {"repo_credentials": "tok", "include_documents": False}

    await add_module.add(_REPO, codegraph_config=config)
    await add_module.add("a note")

    # Restating a default, or a key only cognify() reads, asks the remote for
    # nothing: a server that predates the field must not be refused for it.
    await add_module.add("a note", codegraph_config={"include_documents": True, "batch_size": 5})

    assert client.add.await_args_list[0].kwargs["codegraph_config"] == config
    assert client.add.await_args_list[1].kwargs["codegraph_config"] == {}
    assert client.add.await_args_list[2].kwargs["codegraph_config"] == {}


@pytest.mark.asyncio
async def test_the_clone_is_not_held_up_by_the_dataset_lock(executor):
    """add() resolves the repository without the dataset lock: only the stamp reset takes
    it, so a clone never blocks the dataset's other runs."""
    from cognee.infrastructure.locks.dataset_lock import held_datasets

    held = []

    async def resolve(data, **kwargs):
        held.append(executor.dataset.id in held_datasets.get())
        return [_manifest()]

    executor.resolver.side_effect = resolve

    await add_module.add(_REPO, codegraph_config={"repo_credentials": "tok"})

    assert held == [False]
