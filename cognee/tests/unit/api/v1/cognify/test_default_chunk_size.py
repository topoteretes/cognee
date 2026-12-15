"""The chunk size cognify() uses when a call passes none (DEFAULT_CHUNK_SIZE)."""

import importlib
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import ValidationError

from cognee.api.v1.config.config import config
from cognee.infrastructure.llm import utils as llm_utils
from cognee.modules.cognify.config import LEGACY_CHUNK_SETTINGS, get_cognify_config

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


@pytest.mark.asyncio
async def test_the_automatic_size_is_used_when_the_setting_is_unset():
    with embedding_limit(), automatic_size():
        assert await llm_utils.resolve_chunk_size(None) == AUTOMATIC_SIZE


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
    with embedding_limit(), automatic_size():
        assert await llm_utils.resolve_chunk_size(None) == AUTOMATIC_SIZE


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
        embedding_limit(),
        automatic_size(),
    ):
        # Named, so the task list does not depend on whether this machine has an LLM key.
        await cognify_module.get_default_tasks(extractor="llm", **arguments)
    return chunking.call_args.args[1]


@pytest.mark.asyncio
async def test_cognify_cuts_with_the_setting_unless_the_call_names_a_size(monkeypatch):
    assert await chunk_size_the_default_tasks_cut_with() == AUTOMATIC_SIZE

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


@pytest.mark.parametrize(
    "setter,value,replacement",
    [
        ("set_chunk_size", 1500, "DEFAULT_CHUNK_SIZE"),
        ("set_chunk_overlap", 10, "DEFAULT_CHUNKER"),
        ("set_chunk_strategy", "paragraph", "DEFAULT_CHUNKER"),
        ("set_chunk_engine", "default", "DEFAULT_CHUNKER"),
    ],
)
def test_the_legacy_chunk_setters_warn_and_name_the_replacement(setter, value, replacement):
    from cognee.infrastructure.data.chunking.config import get_chunk_config

    chunk_config = get_chunk_config()
    field = setter.removeprefix("set_")
    original = getattr(chunk_config, field)
    try:
        with pytest.warns(FutureWarning, match=replacement) as caught:
            getattr(config, setter)(value)
        assert f"cognee.config.{setter}()" in str(caught[0].message)
        # Still stored for one release: the legacy chunk engines read it.
        assert getattr(chunk_config, field) == value
    finally:
        setattr(chunk_config, field, original)
