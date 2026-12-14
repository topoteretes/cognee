"""The prompt-token ceiling a call may send, read off the model's window."""

from types import SimpleNamespace

import pytest

from cognee.infrastructure.llm import utils


def test_a_known_model_leaves_room_for_the_answer_it_may_write(monkeypatch):
    monkeypatch.setattr(utils, "get_model_max_input_tokens", lambda model: 128_000)
    monkeypatch.setattr(utils, "get_llm_token_ceiling", lambda: 16_384)
    assert utils.get_llm_input_ceiling() == 128_000 - 16_384


def test_a_completion_ceiling_past_the_window_still_leaves_half_of_it(monkeypatch):
    monkeypatch.setattr(utils, "get_model_max_input_tokens", lambda model: 8_192)
    monkeypatch.setattr(utils, "get_llm_token_ceiling", lambda: 16_384)
    assert utils.get_llm_input_ceiling() == 4_096


def test_an_unknown_model_keeps_the_configured_completion_ceiling(monkeypatch):
    monkeypatch.setattr(utils, "get_model_max_input_tokens", lambda model: None)
    monkeypatch.setattr(utils, "get_llm_token_ceiling", lambda: 16_384)
    assert utils.get_llm_input_ceiling() == 16_384


@pytest.mark.parametrize(
    "info, expected",
    [
        ({"max_input_tokens": 128_000, "max_tokens": 16_384}, 128_000),
        ({"max_tokens": 16_384}, 16_384),
        ({}, None),
    ],
    ids=["window and completion limit", "completion limit only", "neither"],
)
def test_a_models_window_comes_from_litellms_model_table(monkeypatch, info, expected):
    import litellm

    monkeypatch.setitem(litellm.model_cost, "test/model", info)
    assert utils.get_model_max_input_tokens("test/model") == expected
    # A provider prefix is not part of litellm's key.
    assert utils.get_model_max_input_tokens("openai/test/model") == expected


def test_an_unlisted_model_does_not_lower_a_budget_the_deployment_set(monkeypatch):
    """litellm hands out no window for this model, so the completion ceiling is a stand-in
    for one; a prompt budget the operator set outranks a stand-in."""
    monkeypatch.setattr(utils, "get_model_max_input_tokens", lambda model: None)
    monkeypatch.setattr(utils, "get_llm_token_ceiling", lambda: 16_384)
    assert utils.get_llm_input_ceiling() == 16_384
    assert utils.get_llm_input_ceiling(explicit_tokens=40_000) == 40_000
    assert utils.get_llm_input_ceiling(explicit_tokens=8_000) == 8_000


def test_a_listed_models_window_lowers_even_a_budget_the_deployment_set(monkeypatch):
    """A listed window is measured, not derived: 40k asked of a 40k-window model still
    gets only what the window leaves over the answer."""
    monkeypatch.setattr(utils, "get_model_max_input_tokens", lambda model: 40_960)
    monkeypatch.setattr(utils, "get_llm_token_ceiling", lambda: 16_384)
    assert utils.get_llm_input_ceiling(explicit_tokens=40_000) == 24_576


def test_a_model_litellm_does_not_list_gets_the_budget_the_deployment_set(monkeypatch):
    """The reported case, against the real model table: a local model litellm cannot
    size leaves 40k asked for as 40k, while the default still stops at the completion
    ceiling standing in for its window."""
    import cognee.infrastructure.llm.config as llm_config

    monkeypatch.setattr(
        llm_config,
        "get_llm_context_config",
        lambda: SimpleNamespace(llm_model="acme/not-in-litellms-table"),
    )
    monkeypatch.setattr(utils, "get_llm_token_ceiling", lambda: 16_384)
    assert utils.get_model_max_input_tokens("acme/not-in-litellms-table") is None
    assert utils.get_llm_input_ceiling() == 16_384
    assert utils.get_llm_input_ceiling(explicit_tokens=40_000) == 40_000
