"""The chunk size cognify() uses when a call passes none (DEFAULT_CHUNK_SIZE)."""

import importlib
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import ValidationError

from cognee.api.v1.config.config import config
from cognee.api.v1.exceptions.exceptions import InvalidConfigAttributeError
from cognee.infrastructure.llm import utils as llm_utils
from cognee.modules.cognify.config import (
    BUILT_IN_DEFAULT_CHUNK_SIZE,
    LEGACY_CHUNK_SETTINGS,
    get_cognify_config,
)

cognify_module = importlib.import_module("cognee.api.v1.cognify.cognify")

EMBEDDING_LIMIT = 512
AUTOMATIC_SIZE = 400


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch):
    for name in ("DEFAULT_CHUNK_SIZE", *LEGACY_CHUNK_SETTINGS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(llm_utils, "_chunk_size_warnings_issued", set())
    get_cognify_config.cache_clear()
    yield
    get_cognify_config.cache_clear()


def use_default(monkeypatch, value: str) -> None:
    monkeypatch.setenv("DEFAULT_CHUNK_SIZE", value)
    get_cognify_config.cache_clear()


def embedding_limit(limit: int = EMBEDDING_LIMIT):
    """A vector engine whose embedding engine accepts ``limit`` tokens of text."""
    engine = SimpleNamespace(
        max_completion_tokens=limit,
        model_input_limit=limit,
        model="test-embedding-model",
        input_limit_resolved=True,
    )
    return patch(
        "cognee.infrastructure.databases.vector.get_vector_engine_async",
        AsyncMock(return_value=SimpleNamespace(embedding_engine=engine)),
    )


def automatic_size(size: int = AUTOMATIC_SIZE):
    return patch.object(llm_utils, "get_max_chunk_tokens", AsyncMock(return_value=size))


def test_the_built_in_default_is_2048_tokens():
    assert BUILT_IN_DEFAULT_CHUNK_SIZE == 2048


@pytest.mark.asyncio
async def test_the_built_in_default_is_used_when_the_setting_is_unset(caplog):
    with embedding_limit(8191), automatic_size(4096), caplog.at_level(logging.WARNING):
        assert await llm_utils.resolve_chunk_size(None) == BUILT_IN_DEFAULT_CHUNK_SIZE
    assert not caplog.records


@pytest.mark.asyncio
async def test_models_that_take_less_lower_the_built_in_default_without_a_warning(caplog):
    with embedding_limit(), automatic_size(), caplog.at_level(logging.WARNING):
        assert await llm_utils.resolve_chunk_size(None) == AUTOMATIC_SIZE
    assert not caplog.records


@pytest.mark.asyncio
async def test_a_setting_above_the_built_in_default_is_kept(monkeypatch, caplog):
    use_default(monkeypatch, "4096")
    with embedding_limit(8191), automatic_size(4096), caplog.at_level(logging.WARNING):
        assert await llm_utils.resolve_chunk_size(None) == 4096
    assert not caplog.records


@pytest.mark.asyncio
@pytest.mark.parametrize("no_size", [None, 0])
async def test_the_setting_is_used_when_a_call_passes_no_size(monkeypatch, no_size):
    use_default(monkeypatch, "300")
    with embedding_limit(), automatic_size() as automatic:
        assert await llm_utils.resolve_chunk_size(no_size) == 300
    automatic.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_size_passed_to_the_call_wins_over_the_setting(monkeypatch):
    use_default(monkeypatch, "300")
    with embedding_limit(), automatic_size():
        assert await llm_utils.resolve_chunk_size(200) == 200


@pytest.mark.asyncio
async def test_a_setting_above_the_embedding_limit_is_lowered_and_named(monkeypatch, caplog):
    use_default(monkeypatch, "8191")
    with embedding_limit(), automatic_size(), caplog.at_level(logging.WARNING):
        assert await llm_utils.resolve_chunk_size(None) == EMBEDDING_LIMIT

    warning = next(r for r in caplog.records if r.levelno == logging.WARNING)
    assert "DEFAULT_CHUNK_SIZE=8191" in warning.message


@pytest.mark.asyncio
async def test_a_blank_setting_counts_as_unset(monkeypatch):
    use_default(monkeypatch, "  ")
    with embedding_limit(8191), automatic_size(4096):
        assert await llm_utils.resolve_chunk_size(None) == BUILT_IN_DEFAULT_CHUNK_SIZE


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["0", "-5", "big"])
async def test_a_setting_that_is_not_a_positive_number_is_refused(monkeypatch, value):
    use_default(monkeypatch, value)
    with embedding_limit(), automatic_size(), pytest.raises(ValidationError) as refused:
        await llm_utils.resolve_chunk_size(None)
    assert "default_chunk_size" in str(refused.value)


async def chunk_size_the_default_tasks_cut_with(**arguments) -> int:
    """The chunk size cognify()'s default task list cuts with."""
    with (
        patch.object(cognify_module, "build_chunking_tasks", return_value=()) as chunking,
        embedding_limit(8191),
        automatic_size(4096),
    ):
        # Named, so the task list does not depend on whether this machine has an LLM key.
        await cognify_module.get_default_tasks(extractor="llm", **arguments)
    return chunking.call_args.args[1]


@pytest.mark.asyncio
async def test_cognify_cuts_with_the_setting_unless_the_call_names_a_size(monkeypatch):
    assert await chunk_size_the_default_tasks_cut_with() == BUILT_IN_DEFAULT_CHUNK_SIZE

    use_default(monkeypatch, "300")
    assert await chunk_size_the_default_tasks_cut_with() == 300
    assert await chunk_size_the_default_tasks_cut_with(chunk_size=200) == 200


def test_the_setting_is_part_of_the_cognify_config(monkeypatch):
    use_default(monkeypatch, "300")
    assert get_cognify_config().to_dict()["default_chunk_size"] == 300


@pytest.mark.parametrize("name", LEGACY_CHUNK_SETTINGS)
def test_a_set_legacy_chunk_setting_is_reported_once(monkeypatch, caplog, name):
    monkeypatch.setenv(name, "1500")
    get_cognify_config.cache_clear()

    with caplog.at_level(logging.WARNING):
        get_cognify_config()
        get_cognify_config()

    warnings = [r.message for r in caplog.records if name in r.message]
    assert len(warnings) == 1
    assert "no effect on remember() or cognify()" in warnings[0]
    assert "DEFAULT_CHUNK_SIZE" in warnings[0]


def test_no_legacy_chunk_setting_means_no_warning(caplog):
    with caplog.at_level(logging.WARNING):
        get_cognify_config()
    assert not [r for r in caplog.records if "no effect on remember()" in r.message]


@pytest.mark.parametrize("key", ["chunk_size", "chunk_overlap", "chunk_strategy", "chunk_engine"])
def test_the_legacy_chunk_setters_are_gone(key):
    """They never sized the chunks cognify cuts, so a call now fails loudly."""
    assert not hasattr(config, f"set_{key}")
    with pytest.raises(InvalidConfigAttributeError):
        config.set(key, 1500)


@pytest.mark.asyncio
async def test_the_code_docs_pipeline_cuts_with_the_same_default(monkeypatch):
    code_docs = importlib.import_module("cognee.tasks.code_docs.extract_code_docs")

    with embedding_limit(8191), automatic_size(4096):
        assert await code_docs._default_chunk_budget() == BUILT_IN_DEFAULT_CHUNK_SIZE
        use_default(monkeypatch, "300")
        assert await code_docs._default_chunk_budget() == 300


@pytest.mark.asyncio
async def test_the_code_docs_pipeline_refuses_an_invalid_default(monkeypatch):
    code_docs = importlib.import_module("cognee.tasks.code_docs.extract_code_docs")

    use_default(monkeypatch, "0")
    with pytest.raises(ValidationError, match="default_chunk_size"):
        await code_docs._default_chunk_budget()
