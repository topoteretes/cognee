"""remember() builds declared repositories through add() and cognify(data=...).

``codegraph_config={"treat_as_repository": True}`` adds each repository on its
own and builds the ones stored in one pipeline run, so the call's repositories
are linked to each other. One that cannot be added is reported on its item and
the rest are still built. ``content_type="code"`` is a deprecated
spelling of that config with the documents left out (SDK-793): it warns, and
runs the same path.
"""

import asyncio
import importlib
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from cognee.modules.data.exceptions import DatasetNotFoundError
from cognee.modules.improve.config import ImproveConfig
from cognee.modules.pipelines.exceptions import AfterRunHookError
from cognee.modules.pipelines.models.PipelineRunInfo import PipelineRunErrored

# The real check, bound here before env stubs it on its module.
from cognee.tasks.code_graph.code_repo import check_declared_repositories
from cognee.tasks.code_graph.resolve_repo import CodeRepositoryError

pytestmark = pytest.mark.usefixtures("stub_dataset_context", "stub_run_reservation")

remember_module = importlib.import_module("cognee.api.v1.remember.remember")
debounce_module = importlib.import_module("cognee.api.v1.remember.auto_improve_debounce")
improve_pkg = importlib.import_module("cognee.api.v1.improve")
serve_state = importlib.import_module("cognee.api.v1.serve.state")
cognify_config_module = importlib.import_module("cognee.modules.cognify.config")

CODE_ONLY = {"treat_as_repository": True, "include_documents": False}


@pytest.fixture
def env(monkeypatch):
    """remember() with add(), cognify() and improve() stubbed: no database, no enola."""
    monkeypatch.setenv("TELEMETRY_DISABLED", "1")
    monkeypatch.setattr("cognee.modules.engine.operations.setup.setup", AsyncMock())
    monkeypatch.setattr("cognee.modules.migrations.startup.run_migrations_and_block", AsyncMock())
    monkeypatch.setattr(debounce_module, "get_improve_config", lambda: ImproveConfig())
    monkeypatch.setattr(serve_state, "get_remote_client", lambda: None)
    # add() is stubbed, so the specs here name no real repository: the check that
    # runs before the first add is covered on its own below.
    monkeypatch.setattr(
        "cognee.tasks.code_graph.code_repo.check_declared_repositories",
        lambda specs, branch=None: None,
    )

    dataset_id = uuid4()
    rows = {}

    async def add(data=None, **kwargs):
        # The row points at the clone directory, which never carries a credential.
        row = SimpleNamespace(
            id=uuid4(),
            system_metadata={"source": "code_repo", "repo_path": f"/clones/{len(rows)}"},
        )
        rows[row.id] = row
        return SimpleNamespace(data_ids=[row.id], dataset_id=dataset_id)

    async def get_dataset_data(_dataset_id, data_ids=None, **_kwargs):
        return [rows[data_id] for data_id in data_ids]

    async def cognify(**kwargs):
        return {dataset_id: SimpleNamespace(pipeline_run_id=uuid4())}

    async def resolve_datasets(_dataset, user):
        return user, [SimpleNamespace(id=dataset_id, name="repos")]

    env = SimpleNamespace(
        dataset_id=dataset_id,
        user=SimpleNamespace(id=uuid4()),
        add=AsyncMock(side_effect=add),
        cognify=AsyncMock(side_effect=cognify),
        improve=AsyncMock(return_value=None),
        resolve_datasets=AsyncMock(side_effect=resolve_datasets),
        rows=rows,
    )
    monkeypatch.setattr(remember_module, "resolve_authorized_user_datasets", env.resolve_datasets)
    monkeypatch.setattr("cognee.api.v1.add.add", env.add)
    monkeypatch.setattr("cognee.api.v1.cognify.cognify", env.cognify)
    monkeypatch.setattr("cognee.modules.data.methods.get_dataset_data", get_dataset_data)
    monkeypatch.setattr(improve_pkg, "improve", env.improve)
    monkeypatch.setattr(remember_module, "_improve_error_text", lambda _result: None)
    return env


async def _remember(env, data, **kwargs):
    return await remember_module.remember(data, dataset_id=env.dataset_id, user=env.user, **kwargs)


# --- the path ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_declared_repository_is_added_then_built_from_the_rows_add_returned(env):
    result = await _remember(env, "https://github.com/org/repo", codegraph_config=CODE_ONLY)

    env.add.assert_awaited_once()
    add_call = env.add.await_args.kwargs
    assert add_call["data"] == "https://github.com/org/repo"
    assert add_call["codegraph_config"] == CODE_ONLY
    (row,) = env.rows.values()
    env.cognify.assert_awaited_once()
    cognify_call = env.cognify.await_args.kwargs
    assert cognify_call["datasets"] == [env.dataset_id]
    assert cognify_call["data"] == [row.id]
    assert cognify_call["codegraph_config"] == CODE_ONLY

    assert result.status == "completed"
    assert result.items_processed == 1
    (item,) = result.items
    assert item == {
        "kind": "code_repository",
        "source": "https://github.com/org/repo",
        "id": str(row.id),
        "path": str(Path("/clones/0")),
        "pipeline_run_id": result.pipeline_run_id,
    }


@pytest.mark.asyncio
async def test_each_repository_gets_an_add_and_all_are_built_in_one_run(env):
    """One run over the call's rows: a run per repository would leave them unlinked."""
    repos = ["https://github.com/org/a", "git@github.com:org/b.git", "/local/c"]

    result = await _remember(env, repos, codegraph_config=CODE_ONLY)

    assert [call.kwargs["data"] for call in env.add.await_args_list] == repos
    env.cognify.assert_awaited_once()
    assert env.cognify.await_args.kwargs["data"] == list(env.rows)
    assert [item["source"] for item in result.items] == repos
    assert {item["pipeline_run_id"] for item in result.items} == {result.pipeline_run_id}


@pytest.mark.asyncio
async def test_a_dataset_id_only_call_reports_the_datasets_name(env):
    result = await _remember(env, "/local/repo", codegraph_config=CODE_ONLY)

    env.resolve_datasets.assert_awaited_once_with(env.dataset_id, env.user)
    assert result.dataset_name == "repos"
    assert result.dataset_id == str(env.dataset_id)
    assert env.add.await_args.kwargs["dataset_id"] == env.dataset_id


@pytest.mark.asyncio
async def test_a_dataset_named_only_is_resolved_before_the_repositories_are_added(env):
    await remember_module.remember(
        "/local/repo", dataset_name="repos", user=env.user, codegraph_config=CODE_ONLY
    )

    env.resolve_datasets.assert_awaited_once_with("repos", env.user)
    assert env.add.await_args.kwargs["dataset_id"] == env.dataset_id
    assert env.cognify.await_args.kwargs["datasets"] == [env.dataset_id]


@pytest.mark.asyncio
async def test_a_token_in_the_spec_never_reaches_the_result(env):
    result = await _remember(
        env, "https://x-access-token:s3cret@github.com/org/repo", codegraph_config=CODE_ONLY
    )

    assert result.items[0]["source"] == "https://github.com/org/repo"
    assert "s3cret" not in str(result.to_dict())


@pytest.mark.asyncio
async def test_code_only_repositories_probe_no_provider_and_run_no_improve(env, monkeypatch):
    def no_extractor(*_args, **_kwargs):
        raise AssertionError("a code-only remember must not resolve the graph extractor")

    monkeypatch.setattr(cognify_config_module, "resolve_extractor", no_extractor)

    await _remember(env, "/local/repo", codegraph_config=CODE_ONLY)

    assert env.add.await_args.kwargs["skip_connection_test"] is True
    env.improve.assert_not_awaited()


@pytest.mark.asyncio
async def test_code_only_remember_can_request_first_lessons_without_session_improve(env):
    config = {**CODE_ONLY, "extract_first_lessons": True}
    await _remember(env, "/local/repo", codegraph_config=config)

    assert env.cognify.await_args.kwargs["codegraph_config"] == config
    env.improve.assert_not_awaited()


@pytest.mark.asyncio
async def test_embedding_the_code_keeps_the_provider_checks(env):
    await _remember(env, "/local/repo", codegraph_config={**CODE_ONLY, "index_vectors": True})

    assert env.add.await_args.kwargs["skip_connection_test"] is False
    assert env.cognify.await_args.kwargs["codegraph_config"]["index_vectors"] is True


@pytest.mark.asyncio
async def test_declared_repositories_with_their_documents_are_improved(env):
    await _remember(
        env,
        "/local/repo",
        codegraph_config={"treat_as_repository": True},
        distillation_mode="coding",
    )

    assert env.add.await_args.kwargs["skip_connection_test"] is False
    env.improve.assert_awaited_once()
    assert env.improve.await_args.kwargs["distillation_mode"] == "coding"


@pytest.mark.asyncio
async def test_a_repository_add_detects_keeps_the_dataset_wide_path(env):
    """Without the declaration nothing changes: one add, one cognify of the dataset."""
    env.cognify.side_effect = None
    env.cognify.return_value = {}

    await _remember(env, "/local/repo", codegraph_config={"include_documents": False})

    assert "skip_connection_test" not in env.add.await_args.kwargs
    assert "data" not in env.cognify.await_args.kwargs
    assert env.cognify.await_args.kwargs["codegraph_config"] == {"include_documents": False}


# --- the deprecated spelling ---------------------------------------------------


@pytest.mark.asyncio
async def test_the_code_content_type_warns_and_runs_as_its_codegraph_config(env):
    with pytest.warns(FutureWarning, match='content_type="code"\\) is deprecated'):
        result = await _remember(env, "https://github.com/org/repo", content_type="code")

    assert env.add.await_args.kwargs["codegraph_config"] == CODE_ONLY
    assert env.cognify.await_args.kwargs["codegraph_config"] == CODE_ONLY
    assert "content_type" not in env.add.await_args.kwargs
    assert result.items[0]["kind"] == "code_repository"
    env.improve.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_config_itself_does_not_warn(env):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        await _remember(env, "/local/repo", codegraph_config=CODE_ONLY)


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore::FutureWarning")
async def test_the_content_types_own_keywords_become_keys_of_the_config(env):
    await _remember(
        env, "/local/repo", content_type="code", index_vectors=True, repo_credentials="tok"
    )

    assert env.add.await_args.kwargs["codegraph_config"] == {
        **CODE_ONLY,
        "index_vectors": True,
        "repo_credentials": "tok",
    }
    assert "index_vectors" not in env.add.await_args.kwargs
    assert "repo_credentials" not in env.cognify.await_args.kwargs


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore::FutureWarning")
async def test_a_key_given_both_ways_with_different_values_raises(env):
    with pytest.raises(ValueError, match="include_documents given both by content_type='code'"):
        await _remember(
            env, "/local/repo", content_type="code", codegraph_config={"include_documents": True}
        )
    env.add.assert_not_awaited()

    # The same value twice is no conflict, and other keys join the fold.
    await _remember(
        env,
        "/local/repo",
        content_type="code",
        index_vectors=True,
        codegraph_config={"index_vectors": True, "batch_size": 10},
    )
    assert env.add.await_args.kwargs["codegraph_config"] == {
        **CODE_ONLY,
        "index_vectors": True,
        "batch_size": 10,
    }


# --- refusals ------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"content_type": "code", "session_id": "s1"}, "session_id is not applicable"),
        ({"codegraph_config": CODE_ONLY, "session_id": "s1"}, "only for permanent ingestion"),
        ({"codegraph_config": CODE_ONLY, "content_type": "skills"}, "only for permanent"),
        ({"codegraph_config": CODE_ONLY, "dry_run": True}, "only for permanent ingestion"),
        ({"index_vectors": True}, "index_vectors is supported only for content_type='code'"),
        ({"repo_credentials": "t"}, "repo_credentials is supported only for content_type"),
        ({"codegraph_config": {"treat_as_repository": "yes"}}, "must be a bool"),
        ({"codegraph_config": {"depth": 1}}, "Unknown codegraph_config keys"),
    ],
)
async def test_options_no_path_would_read_are_refused(env, kwargs, message):
    with pytest.raises((ValueError, TypeError), match=message):
        await _remember(env, "/local/repo", **kwargs)

    env.add.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize(
    "kwargs", [{"codegraph_config": {"branch": "dev"}}, {"branch": "dev"}], ids=["key", "alias"]
)
async def test_the_code_content_type_clones_the_branch_asked_for(env, kwargs):
    await _remember(env, "https://github.com/org/repo", content_type="code", **kwargs)

    assert env.add.await_args.kwargs["codegraph_config"] == {**CODE_ONLY, "branch": "dev"}


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [b"bytes", ["/local/repo", 3], []])
async def test_declared_data_that_is_no_repository_spec_is_refused(env, data):
    with pytest.raises(ValueError, match="expects a repository path or git URL"):
        await _remember(env, data, codegraph_config=CODE_ONLY)

    env.add.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("run_in_background", [False, True])
async def test_a_dataset_id_that_does_not_exist_raises_before_anything_runs(env, run_in_background):
    """Also in the background, where a raise inside the task would reach only the log."""
    env.resolve_datasets.side_effect = DatasetNotFoundError(
        "Dataset with given UUID does not exist"
    )

    with pytest.raises(DatasetNotFoundError):
        await _remember(
            env, "/local/repo", codegraph_config=CODE_ONLY, run_in_background=run_in_background
        )

    env.add.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_refused_local_path_resolves_no_dataset(env, monkeypatch):
    """The dataset would be created by the lookup: a refused call must leave none."""
    from cognee.modules.ingestion.exceptions import IngestionError
    from cognee.tasks.ingestion.save_data_item_to_storage import settings as save_data_settings

    monkeypatch.setattr(save_data_settings, "accept_local_file_path", False)

    with pytest.raises(IngestionError, match="ACCEPT_LOCAL_FILE_PATH=false"):
        await remember_module.remember(
            ["https://github.com/org/a", "/local/b"],
            dataset_name="repos",
            user=env.user,
            codegraph_config=CODE_ONLY,
        )

    env.resolve_datasets.assert_not_awaited()
    env.add.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore::FutureWarning")
async def test_a_remote_instance_is_sent_either_spelling_as_given(env, monkeypatch):
    client = SimpleNamespace(remember=AsyncMock(return_value="sent"))
    monkeypatch.setattr(serve_state, "get_remote_client", lambda: client)

    # The deprecated spelling goes as itself: a server older than the config reads it.
    assert await _remember(env, "https://github.com/org/repo", content_type="code") == "sent"
    assert client.remember.await_args.kwargs["content_type"] == "code"
    assert client.remember.await_args.kwargs["codegraph_config"] == {}

    await _remember(env, "https://github.com/org/repo", codegraph_config=CODE_ONLY)
    assert client.remember.await_args.kwargs["codegraph_config"] == CODE_ONLY
    config = {**CODE_ONLY, "extract_first_lessons": True}
    await _remember(env, "/srv/repo", codegraph_config=config)
    assert client.remember.await_args.kwargs["codegraph_config"] == config
    env.add.assert_not_awaited()


# --- failures ------------------------------------------------------------------


def _failing_once(side_effect, error, on_call):
    calls = {"count": 0}

    async def run(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == on_call:
            raise error
        return await side_effect(*args, **kwargs)

    return run


@pytest.mark.asyncio
async def test_a_blocking_call_raises_the_first_failure_and_stops(env):
    env.add.side_effect = _failing_once(
        env.add.side_effect, CodeRepositoryError(message="clone failed"), on_call=1
    )

    with pytest.raises(CodeRepositoryError, match="clone failed"):
        await _remember(env, ["/local/a", "/local/b"], codegraph_config=CODE_ONLY)

    assert env.add.await_count == 1
    env.cognify.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_blocking_call_checks_every_repository_before_storing_any(
    env, monkeypatch, tmp_path
):
    """dev's builder checked every spec first; one add per repository must not
    store the good ones before it meets a bad entry, which then stay unbuilt."""
    from cognee.tasks.code_graph import code_repo

    checked = []
    monkeypatch.setattr(
        code_repo,
        "check_declared_repositories",
        lambda specs, branch=None: (
            checked.append(list(specs)) or check_declared_repositories(specs, branch)
        ),
    )
    good = tmp_path / "good"
    good.mkdir()

    with pytest.raises(ValueError, match="is not a repository path or git URL"):
        await _remember(env, [str(good), str(tmp_path / "missing")], codegraph_config=CODE_ONLY)

    assert checked == [[str(good), str(tmp_path / "missing")]]
    env.add.assert_not_awaited()
    env.cognify.assert_not_awaited()


@pytest.mark.asyncio
async def test_raise_on_error_false_reports_the_failed_repository_and_builds_the_rest(env):
    env.add.side_effect = _failing_once(
        env.add.side_effect, CodeRepositoryError(message="clone failed"), on_call=2
    )

    result = await _remember(
        env,
        ["/local/a", "/local/b", "/local/c"],
        codegraph_config=CODE_ONLY,
        raise_on_error=False,
    )

    assert [item.get("status") for item in result.items] == [None, "errored", None]
    assert "id" not in result.items[1]  # nothing was stored for it
    env.cognify.assert_awaited_once()
    assert env.cognify.await_args.kwargs["data"] == list(env.rows)
    assert result.status == "errored"
    assert result.items_processed == 2
    assert result.error.startswith("/local/b: ") and "clone failed" in result.error


@pytest.mark.asyncio
async def test_a_failed_build_fails_every_repository_in_it_and_keeps_their_ids(env):
    """One run, so one failure: enola writes no graph for any repository of a failed run."""
    env.cognify.side_effect = RuntimeError("enola failed")

    result = await _remember(
        env, ["/local/a", "/local/b"], codegraph_config=CODE_ONLY, raise_on_error=False
    )

    assert [(item["status"], item["error"]) for item in result.items] == [
        ("errored", "enola failed")
    ] * 2
    # forget(data_id=...) still has its handles
    assert [item["id"] for item in result.items] == [str(row_id) for row_id in env.rows]
    assert result.status == "errored"
    assert result.items_processed == 0


@pytest.mark.asyncio
async def test_a_blocking_call_raises_a_failed_build(env):
    env.cognify.side_effect = RuntimeError("enola failed")

    with pytest.raises(RuntimeError, match="enola failed"):
        await _remember(env, ["/local/a", "/local/b"], codegraph_config=CODE_ONLY)


@pytest.mark.asyncio
async def test_no_build_runs_when_no_repository_was_stored(env):
    env.add.side_effect = CodeRepositoryError(message="no access")

    result = await _remember(env, "/local/a", codegraph_config=CODE_ONLY, raise_on_error=False)

    env.cognify.assert_not_awaited()
    assert result.status == "errored"


def _after_run_hook_error(env):
    error = AfterRunHookError([(env.dataset_id, "repos", RuntimeError("compaction failed"))])
    error.run_info = {
        env.dataset_id: SimpleNamespace(
            pipeline_run_id=uuid4(), after_run_error="RuntimeError: compaction failed"
        )
    }
    return error


@pytest.mark.asyncio
async def test_a_failed_step_after_the_build_is_reported_on_the_result(env):
    """The repositories are built: the result is completed and says what failed after."""
    env.cognify.side_effect = _after_run_hook_error(env)

    result = await _remember(
        env, ["/local/a", "/local/b"], codegraph_config=CODE_ONLY, raise_on_error=False
    )

    assert result.status == "completed"
    assert result.after_run_error == "RuntimeError: compaction failed"
    assert result.to_dict()["after_run_error"] == "RuntimeError: compaction failed"
    assert result.items_processed == 2
    assert all(item["pipeline_run_id"] == result.pipeline_run_id for item in result.items)


@pytest.mark.asyncio
async def test_a_blocking_call_raises_the_failed_step_after_its_result_is_resolved(env):
    env.cognify.side_effect = _after_run_hook_error(env)

    with pytest.raises(AfterRunHookError):
        await _remember(env, "/local/a", codegraph_config=CODE_ONLY)


@pytest.mark.asyncio
async def test_the_result_error_names_every_failed_repository(env):
    env.add.side_effect = CodeRepositoryError(message="no access")

    result = await _remember(
        env,
        ["https://tok@github.com/org/a", "/local/b"],
        codegraph_config=CODE_ONLY,
        raise_on_error=False,
    )

    assert result.items_processed == 0
    assert result.error.count("no access") == 2
    assert "https://github.com/org/a: " in result.error and "/local/b: " in result.error
    assert "tok@" not in result.error


@pytest.mark.asyncio
async def test_an_add_that_reports_an_errored_run_fails_that_repository(env):
    """With RAISE_INCREMENTAL_LOADING_ERRORS=false a failed ingest is returned, not raised."""
    env.add.side_effect = None
    env.add.return_value = PipelineRunErrored(
        pipeline_run_id=uuid4(),
        dataset_id=env.dataset_id,
        dataset_name="repos",
        error_message="disk full",
    )

    result = await _remember(env, "/local/a", codegraph_config=CODE_ONLY, raise_on_error=False)

    assert "disk full" in result.items[0]["error"]
    env.cognify.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_background_call_returns_running_and_isolates_failures(env):
    release = asyncio.Event()
    built = env.cognify.side_effect

    async def cognify(**kwargs):
        await release.wait()
        return await built(**kwargs)

    env.cognify.side_effect = cognify
    env.add.side_effect = _failing_once(
        env.add.side_effect, CodeRepositoryError(message="clone failed"), on_call=1
    )

    result = await _remember(
        env, ["/local/a", "/local/b"], codegraph_config=CODE_ONLY, run_in_background=True
    )

    assert result.status == "running"
    assert result.dataset_id == str(env.dataset_id)
    release.set()
    await result

    assert [item.get("status") for item in result.items] == ["errored", None]
    assert result.status == "errored"
    assert result.items_processed == 1


# --- reporting -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_code_graph_telemetry_event_counts_the_repositories(env, monkeypatch):
    events = []
    monkeypatch.setattr(
        "cognee.shared.utils.send_telemetry",
        lambda name, user, additional_properties=None: events.append((name, additional_properties)),
    )

    await _remember(
        env, ["/local/a", "/local/b"], codegraph_config={**CODE_ONLY, "index_vectors": True}
    )

    ((_name, properties),) = [event for event in events if event[0] == "cognee.remember.code_graph"]
    assert properties["repository_count"] == 2
    assert properties["index_vectors"] is True
    assert properties["run_in_background"] is False


@pytest.mark.asyncio
async def test_sync_progress_counts_each_repository_as_it_is_added(env, monkeypatch):
    progress = AsyncMock()
    monkeypatch.setattr("cognee.modules.integrations.sync_progress.report_sync_progress", progress)
    env.add.side_effect = _failing_once(
        env.add.side_effect, CodeRepositoryError(message="clone failed"), on_call=1
    )

    await _remember(env, ["/local/a", "/local/b"], codegraph_config=CODE_ONLY, raise_on_error=False)

    # One report per repository added, then one for the build.
    assert [call.kwargs["completed"] for call in progress.await_args_list] == [0, 1, 2, 2]
    # One phase for the whole batch: a phase change would reset the repository counter.
    assert {call.kwargs["phase"] for call in progress.await_args_list} == {"processing"}
    assert progress.await_args_list[-1].kwargs["counts"] == {"processed": 1, "failed": 1}
