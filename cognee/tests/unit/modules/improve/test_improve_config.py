"""ImproveConfig owns only the loop's own knobs (plan Part 5.9)."""

import importlib

import pytest
from pydantic import ValidationError

from cognee.modules.improve import DEFAULT_FEEDBACK_ALPHA, ImproveConfig, get_improve_config

config_module = importlib.import_module("cognee.modules.improve.config")


@pytest.fixture(autouse=True)
def _clear_cache():
    get_improve_config.cache_clear()
    yield
    get_improve_config.cache_clear()


def test_defaults(monkeypatch):
    for name in (
        "IMPROVE_AUTO_ENABLED",
        "IMPROVE_DEBOUNCE_ENTRIES",
        "IMPROVE_DEBOUNCE_SECONDS",
        "IMPROVE_STAGES_DISABLED",
        "IMPROVE_FEEDBACK_ALPHA",
    ):
        monkeypatch.delenv(name, raising=False)

    config = ImproveConfig(_env_file=None)

    assert config.auto_enabled is True
    assert config.debounce_entries == 1
    assert config.debounce_seconds == 0.0
    assert config.stages_disabled == []
    assert config.feedback_alpha == DEFAULT_FEEDBACK_ALPHA == 0.1
    assert config.distill_max_batches_per_run == 0


def test_env_prefix_and_csv_parsing(monkeypatch):
    monkeypatch.setenv("IMPROVE_AUTO_ENABLED", "false")
    monkeypatch.setenv("IMPROVE_DEBOUNCE_ENTRIES", "5")
    monkeypatch.setenv("IMPROVE_DEBOUNCE_SECONDS", "2.5")
    monkeypatch.setenv("IMPROVE_STAGES_DISABLED", " feedback_weights, distill_sessions ,,")
    monkeypatch.setenv("IMPROVE_FEEDBACK_ALPHA", "0.25")

    config = ImproveConfig(_env_file=None)

    assert config.auto_enabled is False
    assert config.debounce_entries == 5
    assert config.debounce_seconds == 2.5
    assert config.stages_disabled == ["feedback_weights", "distill_sessions"]
    assert config.feedback_alpha == 0.25


def test_stages_disabled_accepts_a_list_directly():
    assert ImproveConfig(_env_file=None, stages_disabled=["a", " b "]).stages_disabled == [
        "a",
        "b",
    ]


@pytest.mark.parametrize("alpha", [0, -0.1, 1.0001, 5])
def test_feedback_alpha_must_be_in_unit_interval(alpha):
    with pytest.raises(ValidationError):
        ImproveConfig(_env_file=None, feedback_alpha=alpha)


def test_feedback_alpha_upper_bound_is_inclusive():
    assert ImproveConfig(_env_file=None, feedback_alpha=1).feedback_alpha == 1


def test_negative_debounce_rejected():
    with pytest.raises(ValidationError):
        ImproveConfig(_env_file=None, debounce_entries=-1)
    with pytest.raises(ValidationError):
        ImproveConfig(_env_file=None, debounce_seconds=-0.5)


def test_negative_distill_cap_rejected():
    with pytest.raises(ValueError, match="distill_max_batches_per_run"):
        ImproveConfig(_env_file=None, distill_max_batches_per_run=-1)


def test_review_input_tokens_defaults_to_a_fact_rich_call_and_reads_env(monkeypatch):
    monkeypatch.delenv("IMPROVE_REVIEW_INPUT_TOKENS", raising=False)
    assert ImproveConfig(_env_file=None).review_input_tokens == 32_000

    monkeypatch.setenv("IMPROVE_REVIEW_INPUT_TOKENS", "40000")
    assert ImproveConfig(_env_file=None).review_input_tokens == 40_000


@pytest.mark.parametrize("tokens", [0, -1])
def test_review_input_tokens_must_be_positive(tokens):
    with pytest.raises(ValidationError, match="review_input_tokens"):
        ImproveConfig(_env_file=None, review_input_tokens=tokens)


def test_review_input_tokens_says_whether_the_deployment_itself_set_it(monkeypatch):
    """The default is a guess that stays under the model's implied ceiling; a value the
    deployment chose is its own word about the model, even when it equals the default."""
    monkeypatch.delenv("IMPROVE_REVIEW_INPUT_TOKENS", raising=False)
    assert ImproveConfig(_env_file=None).review_input_tokens_explicit is False

    monkeypatch.setenv("IMPROVE_REVIEW_INPUT_TOKENS", "32000")
    assert ImproveConfig(_env_file=None).review_input_tokens_explicit is True

    monkeypatch.delenv("IMPROVE_REVIEW_INPUT_TOKENS", raising=False)
    assert ImproveConfig(_env_file=None, review_input_tokens=40_000).review_input_tokens_explicit
    assert not ImproveConfig(_env_file=None).review_input_tokens_explicit


def test_distill_cap_reads_env(monkeypatch):
    monkeypatch.setenv("IMPROVE_DISTILL_MAX_BATCHES_PER_RUN", "3")
    assert ImproveConfig(_env_file=None).distill_max_batches_per_run == 3


def test_review_batches_are_1000_rows_and_run_one_at_a_time_by_default(monkeypatch):
    monkeypatch.delenv("IMPROVE_REVIEW_EVIDENCE_ROWS_PER_BATCH", raising=False)
    monkeypatch.delenv("IMPROVE_REVIEW_CONCURRENT_BATCHES", raising=False)
    settings = ImproveConfig(_env_file=None)
    assert (settings.review_evidence_rows_per_batch, settings.review_concurrent_batches) == (
        1_000,
        1,
    )

    monkeypatch.setenv("IMPROVE_REVIEW_EVIDENCE_ROWS_PER_BATCH", "5000")
    monkeypatch.setenv("IMPROVE_REVIEW_CONCURRENT_BATCHES", "4")
    settings = ImproveConfig(_env_file=None)
    assert (settings.review_evidence_rows_per_batch, settings.review_concurrent_batches) == (
        5_000,
        4,
    )


@pytest.mark.parametrize("field", ["review_evidence_rows_per_batch", "review_concurrent_batches"])
@pytest.mark.parametrize("value", [0, -1])
def test_review_batch_settings_are_at_least_one(field, value):
    with pytest.raises(ValueError, match=field):
        ImproveConfig(_env_file=None, **{field: value})


def test_review_batch_options_take_the_calls_keys_then_the_settings():
    settings = ImproveConfig(
        _env_file=None, review_evidence_rows_per_batch=400, review_concurrent_batches=5
    )
    overrides = {"evidence_rows_per_batch": 5000, "concurrent_batches": 8}
    assert settings.review_batch_options(overrides).model_dump() == overrides
    assert settings.review_batch_options({"evidence_rows_per_batch": 5000}).concurrent_batches == 5


@pytest.mark.parametrize(
    "refused",
    [
        {"concurrent_batches": 0},
        {"evidence_rows_per_batch": -3},
        {"concurrent_batches": True},  # an int to Python, never a batch count
        {"concurrent_batches": "4"},
        {"concurrent_batches": 2.0},
        {"concurrent_batches": None},
        {"batches": 2},  # a misspelled key is refused, not ignored
        [4],
        "4",
    ],
)
def test_review_conflicts_config_refuses_unknown_keys_and_values_below_one(refused):
    with pytest.raises(ValueError):
        config_module.validate_review_conflicts_config(refused)


def test_config_declares_no_shared_knobs():
    fields = set(ImproveConfig.model_fields)
    assert fields == {
        "auto_enabled",
        "debounce_entries",
        "debounce_seconds",
        "stages_disabled",
        "feedback_alpha",
        "review_conflicts",
        "global_context_index",
        "index_documents_per_page",
        "index_rows_per_write",
        "effective_date_key",
        "review_evidence_rows_per_batch",
        "review_concurrent_batches",
        "trace_window_steps",
        "trace_windows_per_run",
        "distill_max_batches_per_run",
        "distillation_mode",
        "review_input_tokens",
    }
    for shared in ("triplet_embedding", "caching", "auto_feedback", "personalization_enabled"):
        assert shared not in fields


def test_getter_is_cached():
    assert get_improve_config() is get_improve_config()


def test_distillation_mode_reads_the_bare_env_name(monkeypatch):
    monkeypatch.delenv("DISTILLATION_MODE", raising=False)
    assert ImproveConfig(_env_file=None).distillation_mode == ""
    assert ImproveConfig(_env_file=None).coding_distillation is False

    monkeypatch.setenv("DISTILLATION_MODE", " Coding ")
    config = ImproveConfig(_env_file=None)
    assert config.distillation_mode == "coding"
    assert config.coding_distillation is True

    monkeypatch.setenv("IMPROVE_DISTILLATION_MODE", "coding")
    monkeypatch.delenv("DISTILLATION_MODE")
    assert ImproveConfig(_env_file=None).distillation_mode == ""  # the prefix is not read


def test_distillation_mode_rejects_unknown_values(monkeypatch):
    monkeypatch.setenv("DISTILLATION_MODE", "research")
    with pytest.raises(ValidationError):
        ImproveConfig(_env_file=None)


def test_explicit_modes_leave_the_cached_default_unchanged(monkeypatch):
    from cognee.modules.improve.config import coding_distillation_enabled

    monkeypatch.setenv("DISTILLATION_MODE", "coding")
    assert get_improve_config().coding_distillation and coding_distillation_enabled()
    assert not coding_distillation_enabled("default")

    monkeypatch.delenv("DISTILLATION_MODE")
    assert coding_distillation_enabled() is get_improve_config().coding_distillation is True

    get_improve_config.cache_clear()
    assert coding_distillation_enabled("coding")
    assert coding_distillation_enabled() is get_improve_config().coding_distillation is False
