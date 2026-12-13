"""The prompt-token ceiling a call may send, read off the model's window."""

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
