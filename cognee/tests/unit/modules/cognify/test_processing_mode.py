"""FR-0025: processing mode resolution (the one place every surface gets its rules from)."""

import argparse
from types import SimpleNamespace

import pytest

from cognee.cli.config import PROCESSING_MODE_CHOICES, positive_int
from cognee.modules.cognify.config import CognifyConfig, get_cognify_config
from cognee.modules.cognify.processing_mode import (
    DEFAULT_DATA_PER_BATCH,
    PROCESSING_MODES,
    ProcessingModeError,
    check_processing_request,
    resolve_processing_mode,
    resolve_processing_plan,
)

PARALLEL_CONFIG = SimpleNamespace(processing_mode="parallel")
SEQUENTIAL_CONFIG = SimpleNamespace(processing_mode="sequential")


def plan(mode=None, data=None, chunks=None, config=PARALLEL_CONFIG):
    return resolve_processing_plan(mode, data, chunks, config=config)


# --- parallel stays exactly as it was ---------------------------------------


def test_omitted_everything_keeps_existing_parallel_defaults():
    result = plan()
    assert result.mode == "parallel"
    assert result.data_per_batch == DEFAULT_DATA_PER_BATCH == 20
    # None, not a number: each pipeline keeps resolving its own chunks_per_batch default.
    assert result.chunks_per_batch is None
    assert result.gliner_batch_size is None


def test_explicit_parallel_with_numeric_values_uses_them():
    result = plan("parallel", 5, 7)
    assert (result.data_per_batch, result.chunks_per_batch, result.gliner_batch_size) == (
        5,
        7,
        None,
    )


# --- sequential ---------------------------------------------------------------


def test_sequential_sets_all_three_controls_to_one():
    result = plan("sequential")
    assert result.mode == "sequential"
    assert result.data_per_batch == 1
    assert result.chunks_per_batch == 1
    assert result.gliner_batch_size == 1


def test_sequential_accepts_explicit_one_as_redundant():
    result = plan("sequential", 1, 1)
    assert (result.data_per_batch, result.chunks_per_batch) == (1, 1)


@pytest.mark.parametrize(
    "data,chunks,named",
    [
        (20, None, "data_per_batch=20"),
        (None, 36, "chunks_per_batch=36"),
        (2, 2, "data_per_batch=2"),
    ],
)
def test_explicit_sequential_with_numeric_above_one_is_rejected(data, chunks, named):
    with pytest.raises(ProcessingModeError, match="cannot be combined") as error:
        plan("sequential", data, chunks)
    assert named in str(error.value)


def test_conflict_error_is_a_value_error_for_sdk_callers():
    with pytest.raises(ValueError):
        plan("sequential", 20)


# --- validation ---------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -1, -20, True, False, 1.5, "3"])
@pytest.mark.parametrize("field", ["data", "chunks"])
def test_numeric_controls_must_be_positive_integers(field, bad):
    kwargs = {field: bad}
    with pytest.raises(ProcessingModeError, match="positive integer"):
        plan(**kwargs)


@pytest.mark.parametrize("bad", ["serial", "Sequential", "", 1, ["sequential"]])
def test_unknown_mode_is_rejected(bad):
    with pytest.raises(ProcessingModeError, match="Invalid processing_mode"):
        plan(bad)


def test_check_is_pure_and_does_not_read_configuration():
    # No config argument and no environment access: usable from an HTTP DTO validator.
    check_processing_request("sequential", 1, 1)
    check_processing_request(None, 50, 50)
    check_processing_request("parallel", 50, 50)
    with pytest.raises(ProcessingModeError):
        check_processing_request("sequential", 2, None)


# --- environment default: a default, not a promise ------------------------------


def test_env_default_sequential_applies_when_nothing_is_passed():
    result = plan(config=SEQUENTIAL_CONFIG)
    assert result.mode == "sequential"
    assert (result.data_per_batch, result.chunks_per_batch, result.gliner_batch_size) == (1, 1, 1)


def test_explicit_parallel_overrides_env_sequential():
    result = plan("parallel", config=SEQUENTIAL_CONFIG)
    assert result.mode == "parallel"
    assert result.data_per_batch == 20
    assert result.gliner_batch_size is None


def test_explicit_numeric_overrides_env_sequential_without_a_conflict_error():
    # The environment value is a default. It must never turn a per-call value into an error.
    result = plan(data=20, chunks=36, config=SEQUENTIAL_CONFIG)
    assert (result.data_per_batch, result.chunks_per_batch) == (20, 36)


def test_env_sequential_fills_in_only_what_the_caller_left_unset():
    result = plan(data=5, config=SEQUENTIAL_CONFIG)
    assert (result.data_per_batch, result.chunks_per_batch, result.gliner_batch_size) == (5, 1, 1)


def test_resolve_processing_mode_precedence():
    assert resolve_processing_mode(None, PARALLEL_CONFIG) == "parallel"
    assert resolve_processing_mode(None, SEQUENTIAL_CONFIG) == "sequential"
    assert resolve_processing_mode("parallel", SEQUENTIAL_CONFIG) == "parallel"
    assert resolve_processing_mode("sequential", PARALLEL_CONFIG) == "sequential"


# --- configuration --------------------------------------------------------------


def test_config_reads_cognify_processing_mode_env(monkeypatch):
    monkeypatch.setenv("COGNIFY_PROCESSING_MODE", "sequential")
    assert CognifyConfig().processing_mode == "sequential"
    assert CognifyConfig().to_dict()["processing_mode"] == "sequential"


def test_config_defaults_to_parallel(monkeypatch):
    monkeypatch.delenv("COGNIFY_PROCESSING_MODE", raising=False)
    monkeypatch.delenv("PROCESSING_MODE", raising=False)
    assert CognifyConfig().processing_mode == "parallel"


def test_config_rejects_an_unknown_env_value(monkeypatch):
    monkeypatch.setenv("COGNIFY_PROCESSING_MODE", "serial")
    with pytest.raises(ValueError):
        CognifyConfig()


def test_resolution_reads_the_cached_cognify_config(monkeypatch):
    monkeypatch.setenv("COGNIFY_PROCESSING_MODE", "sequential")
    get_cognify_config.cache_clear()
    try:
        assert resolve_processing_plan().mode == "sequential"
    finally:
        get_cognify_config.cache_clear()


# --- CLI helpers stay in sync ----------------------------------------------------


def test_cli_choices_match_the_sdk_modes():
    assert tuple(PROCESSING_MODE_CHOICES) == PROCESSING_MODES


def test_cli_positive_int():
    assert positive_int("4") == 4
    for bad in ("0", "-3", "x", "1.5"):
        with pytest.raises(argparse.ArgumentTypeError):
            positive_int(bad)
