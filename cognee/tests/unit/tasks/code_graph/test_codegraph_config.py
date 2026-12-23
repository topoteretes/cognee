"""``codegraph_config`` validation and how ``batch_size`` reaches the CODE / CODE_REPO
task lists."""

import importlib
import warnings

import pytest

from cognee.tasks.code_graph.code_files import get_code_file_tasks
from cognee.tasks.code_graph.code_repo import get_code_repo_tasks
from cognee.tasks.code_graph.config import (
    DEFAULT_CODE_GRAPH_BATCH_SIZE,
    add_codegraph_options,
    apply_branch_argument,
    cognify_codegraph_options,
    validate_codegraph_config,
)


def test_none_is_an_empty_config():
    assert validate_codegraph_config(None) == {}


def test_a_key_set_to_none_counts_as_absent():
    assert validate_codegraph_config({"batch_size": None}) == {}


def test_unknown_key_is_rejected():
    with pytest.raises(ValueError, match="Unknown codegraph_config keys: batch\\."):
        validate_codegraph_config({"batch": 10})


def test_non_dict_is_rejected():
    with pytest.raises(TypeError, match="codegraph_config must be a dict"):
        validate_codegraph_config("batch_size")


def test_a_positive_batch_size_is_kept():
    assert validate_codegraph_config({"batch_size": 200000}) == {"batch_size": 200000}


@pytest.mark.parametrize("value", [True, False, "2000", 2000.0])
def test_a_batch_size_that_is_not_an_int_is_rejected(value):
    with pytest.raises(TypeError, match=r"codegraph_config\['batch_size'\] must be an int"):
        validate_codegraph_config({"batch_size": value})


@pytest.mark.parametrize("value", [0, -1])
def test_a_batch_size_below_one_is_rejected(value):
    with pytest.raises(ValueError, match=r"codegraph_config\['batch_size'\] must be >= 1"):
        validate_codegraph_config({"batch_size": value})


@pytest.mark.parametrize("key", ["index_vectors", "include_documents", "treat_as_repository"])
def test_a_flag_that_is_not_a_bool_is_rejected(key):
    # "false" is truthy: accepting a string would invert the flag.
    with pytest.raises(TypeError, match=rf"codegraph_config\['{key}'\] must be a bool"):
        validate_codegraph_config({key: "false"})
    assert validate_codegraph_config({key: False}) == {key: False}


def test_a_valid_branch_is_kept():
    assert validate_codegraph_config({"branch": "feature/ui"}) == {"branch": "feature/ui"}


@pytest.mark.parametrize("value", ["-x", "", " ", 7])
def test_an_unusable_branch_is_rejected(value):
    with pytest.raises(ValueError, match="Invalid branch name"):
        validate_codegraph_config({"branch": value})


def test_the_branch_argument_warns_and_becomes_the_key():
    with pytest.warns(FutureWarning, match="codegraph_config"):
        config = apply_branch_argument({"include_documents": False}, "dev")
    assert config == {"include_documents": False, "branch": "dev"}


def test_without_the_branch_argument_the_config_passes_untouched():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert apply_branch_argument({"branch": "dev"}, None) == {"branch": "dev"}
        assert apply_branch_argument(None, None) is None


def test_the_branch_argument_and_key_together_are_rejected():
    with pytest.warns(FutureWarning), pytest.raises(ValueError, match="Pass the branch once"):
        apply_branch_argument({"branch": "main"}, "dev")
    with pytest.warns(FutureWarning), pytest.raises(ValueError, match="Invalid branch name"):
        apply_branch_argument(None, "-x")


@pytest.mark.parametrize("get_tasks", [get_code_file_tasks, get_code_repo_tasks])
def test_routes_build_the_graph_only_unless_index_vectors(get_tasks):
    (task,) = get_tasks()
    assert task.default_params["kwargs"]["index_vectors"] is False
    (task,) = get_tasks(index_vectors=True)
    assert task.default_params["kwargs"]["index_vectors"] is True
    assert task.needs_llm is False


@pytest.mark.parametrize("get_tasks", [get_code_file_tasks, get_code_repo_tasks])
def test_routes_default_to_the_default_batch_size(get_tasks):
    (task,) = get_tasks()
    assert task.default_params["kwargs"]["code_graph_batch_size"] == (DEFAULT_CODE_GRAPH_BATCH_SIZE)
    assert task.needs_llm is False


@pytest.mark.parametrize("get_tasks", [get_code_file_tasks, get_code_repo_tasks])
def test_batch_size_reaches_the_route_adapter(get_tasks):
    (task,) = get_tasks(batch_size=200000)
    assert task.default_params["kwargs"]["code_graph_batch_size"] == 200000
    # The runner's own batching of the adapter's input is untouched.
    assert task.task_config["batch_size"] == 1


@pytest.mark.asyncio
async def test_cognify_rejects_an_unknown_codegraph_config_key():
    # Validated first thing, before any config or database is touched.
    from cognee.api.v1.cognify.cognify import cognify

    with pytest.raises(ValueError, match="Unknown codegraph_config keys"):
        await cognify(codegraph_config={"batch": 10})


@pytest.mark.asyncio
async def test_cognify_rejects_a_bad_batch_size_before_touching_anything(monkeypatch):
    cognify_module = importlib.import_module("cognee.api.v1.cognify.cognify")

    def _touched(*args, **kwargs):
        raise AssertionError("cognify() read its config before validating codegraph_config")

    monkeypatch.setattr(cognify_module, "get_cognify_config", _touched)

    with pytest.raises(ValueError, match="must be >= 1"):
        await cognify_module.cognify(codegraph_config={"batch_size": 0})


def test_only_what_cognify_would_do_differently_requests_options():
    from cognee.tasks.code_graph.config import requests_codegraph_options

    assert requests_codegraph_options(None) is False
    assert requests_codegraph_options({}) is False
    assert requests_codegraph_options({"batch_size": DEFAULT_CODE_GRAPH_BATCH_SIZE}) is False
    assert requests_codegraph_options({"batch_size": 1}) is True
    assert requests_codegraph_options({"index_vectors": False}) is False
    assert requests_codegraph_options({"index_vectors": True}) is True
    # add() reads these; a cognify handed the same dict does nothing with them.
    assert (
        requests_codegraph_options(
            {"include_documents": False, "treat_as_repository": True, "repo_credentials": "t"}
        )
        is False
    )


def test_each_call_is_handed_only_what_it_would_do_differently():
    from cognee.tasks.code_graph.config import add_codegraph_options, cognify_codegraph_options

    everything = {
        "include_documents": False,
        "treat_as_repository": True,
        "repo_credentials": "tok",
        "branch": "dev",
        "index_vectors": True,
        "batch_size": 5,
    }
    assert add_codegraph_options(everything) == {
        "include_documents": False,
        "treat_as_repository": True,
        "repo_credentials": "tok",
        "branch": "dev",
    }
    # A cognify clones nothing, so the token and branch are not its to carry.
    assert cognify_codegraph_options(everything) == {"index_vectors": True, "batch_size": 5}

    defaults = {
        "include_documents": True,
        "treat_as_repository": False,
        "index_vectors": False,
        "batch_size": DEFAULT_CODE_GRAPH_BATCH_SIZE,
    }
    assert add_codegraph_options(defaults) == {}
    assert cognify_codegraph_options(defaults) == {}
    assert add_codegraph_options(None) == {} and cognify_codegraph_options(None) == {}


def test_a_config_is_echoed_without_its_token():
    import json

    from cognee.tasks.code_graph.config import redact_codegraph_config

    config = {"repo_credentials": "s3cret", "include_documents": False}
    redacted = {"repo_credentials": "[redacted]", "include_documents": False}

    assert redact_codegraph_config(config) == redacted
    assert config["repo_credentials"] == "s3cret"  # the caller's dict is not changed
    assert json.loads(redact_codegraph_config(json.dumps(config))) == redacted
    assert redact_codegraph_config({"index_vectors": True}) == {"index_vectors": True}
    # Not a JSON object: the token could be anywhere in it.
    assert redact_codegraph_config('{"repo_credentials": "s3cret"') == "[redacted]"
    assert redact_codegraph_config('"s3cret"') == "[redacted]"


@pytest.mark.asyncio
async def test_a_remote_instance_is_sent_only_what_cognify_would_do_differently(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    serve_state = importlib.import_module("cognee.api.v1.serve.state")
    cognify_module = importlib.import_module("cognee.api.v1.cognify.cognify")
    client = MagicMock()
    client.cognify = AsyncMock(return_value={"remote": True})
    monkeypatch.setattr(serve_state, "get_remote_client", lambda: client)

    # Restating the default asks for nothing the remote would not do anyway, so
    # nothing is sent and a server that predates the field is not refused.
    result = await cognify_module.cognify(codegraph_config={"batch_size": 2000})
    assert result == {"remote": True}
    assert client.cognify.await_args.kwargs["codegraph_config"] is None

    for options in ({"batch_size": 1}, {"index_vectors": True}):
        await cognify_module.cognify(codegraph_config=options)
        assert client.cognify.await_args.kwargs["codegraph_config"] == options

    # A clone token is add()'s: a cognify never sends it.
    await cognify_module.cognify(codegraph_config={"index_vectors": True, "repo_credentials": "t"})
    assert client.cognify.await_args.kwargs["codegraph_config"] == {"index_vectors": True}


@pytest.mark.parametrize("mode", ["coding", "default"])
def test_a_distillation_mode_is_kept_and_sent_for_a_cognify(mode):
    config = {"distillation_mode": mode}
    assert validate_codegraph_config(config) == config
    # Without the key a remote server follows its own setting, so both values are sent.
    assert cognify_codegraph_options(config) == config
    assert add_codegraph_options(config) == {}


@pytest.mark.parametrize("value", ["Coding", "", True, ["coding"]])
def test_another_distillation_mode_is_rejected(value):
    with pytest.raises(ValueError, match="must be 'default' or 'coding'"):
        validate_codegraph_config({"distillation_mode": value})


def test_the_distillation_mode_reaches_the_repository_route():
    (task,) = get_code_repo_tasks(distillation_mode="coding")
    assert task.default_params["kwargs"]["distillation_mode"] == "coding"
    (task,) = get_code_repo_tasks()
    assert task.default_params["kwargs"]["distillation_mode"] is None
