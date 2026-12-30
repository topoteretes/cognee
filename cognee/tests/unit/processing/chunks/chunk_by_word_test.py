import numpy as np
import pytest

from cognee.tasks.chunks import chunk_by_word
from cognee.tests.unit.processing.chunks.test_input import INPUT_TEXTS, INPUT_TEXTS_LONGWORDS


@pytest.mark.parametrize(
    "input_text",
    [
        INPUT_TEXTS["english_text"],
        INPUT_TEXTS["english_lists"],
        INPUT_TEXTS["python_code"],
        INPUT_TEXTS_LONGWORDS["chinese_text"],
    ],
)
def test_chunk_by_word_isomorphism(input_text):
    chunks = chunk_by_word(input_text)
    reconstructed_text = "".join([chunk[0] for chunk in chunks])
    assert reconstructed_text == input_text, (
        f"texts are not identical: {len(input_text) = }, {len(reconstructed_text) = }"
    )


@pytest.mark.parametrize(
    "input_text",
    [
        INPUT_TEXTS["english_text"],
        INPUT_TEXTS["english_lists"],
        INPUT_TEXTS["python_code"],
        INPUT_TEXTS_LONGWORDS["chinese_text"],
    ],
)
def test_chunk_by_word_splits(input_text):
    chunks = np.array(list(chunk_by_word(input_text)))
    space_test = np.array([" " not in chunk[0].strip() for chunk in chunks])

    assert np.all(space_test), f"These chunks contain spaces within them: {chunks[~space_test]}"


def assert_single_paragraph_end(input_text, expected_paragraph_end_token=None):
    tokens = list(chunk_by_word(input_text))
    paragraph_end_tokens = [token for token, token_type in tokens if token_type == "paragraph_end"]
    assert len(paragraph_end_tokens) == 1, f"expected one paragraph_end in {tokens!r}"
    if expected_paragraph_end_token is not None:
        assert paragraph_end_tokens == [expected_paragraph_end_token], f"tokens: {tokens!r}"
    assert "".join(token for token, _ in tokens) == input_text
    for token in (token for token, _ in tokens):
        assert " " not in token.strip(), f"token {token!r} contains spaces"


@pytest.mark.parametrize(
    "input_text",
    [
        "Para 1\n\nPara 2",
        "Para 1\n\n\nPara 2",
        "Para 1\n\n   Indented",
        "Para 1\r\n\r\nPara 2",
        "Para 1\r\rPara 2",
        "Para 1\n   \nPara 2",
        "Para 1\n\t \nPara 2",
        "Para 1\r\n  \t\r\nPara 2",
        "Para 1   \r\n\r\nPara 2",
        "Hello.\n\nWorld",
        "Hello.  \n   \n  World",
        "Hello!\r\n\r\nWorld",
    ],
)
def test_chunk_by_word_blank_line_paragraph_end(input_text):
    assert_single_paragraph_end(input_text)


def test_chunk_by_word_blank_line_trailing_space_token_content():
    assert_single_paragraph_end("Para 1 \n\nPara 2", expected_paragraph_end_token="\n\n")


@pytest.mark.parametrize(
    "input_text",
    [
        "Line 1\nLine 2",
        "Line 1\r\nLine 2",
    ],
)
def test_chunk_by_word_single_newline_is_not_paragraph_end(input_text):
    tokens = list(chunk_by_word(input_text))
    assert all(token_type != "paragraph_end" for _, token_type in tokens), f"tokens: {tokens!r}"
    assert "".join(token for token, _ in tokens) == input_text


@pytest.mark.parametrize(
    "input_text",
    [
        "\n\nPara 1",
        "\r\n\r\nPara 1",
        "\n   \n   Para 1",
        "\n\n",
        "   \n\t   \r\n   ",
    ],
)
def test_chunk_by_word_leading_blank_lines_emit_no_paragraph_end(input_text):
    tokens = list(chunk_by_word(input_text))
    assert all(token_type != "paragraph_end" for _, token_type in tokens), f"tokens: {tokens!r}"
    assert "".join(token for token, _ in tokens) == input_text
    for token in (token for token, _ in tokens):
        assert " " not in token.strip(), f"token {token!r} contains spaces"


@pytest.mark.parametrize(
    "input_text,expected_sentences",
    [
        pytest.param("वह घर गया। वह सो गया।", ["वह घर गया। ", "वह सो गया।"], id="hindi_danda"),
        pytest.param(
            "पहला श्लोक॥ दूसरा श्लोक॥", ["पहला श्लोक॥ ", "दूसरा श्लोक॥"], id="hindi_double_danda"
        ),
        pytest.param("وہ گھر گیا۔ وہ سو گیا۔", ["وہ گھر گیا۔ ", "وہ سو گیا۔"], id="urdu_full_stop"),
        pytest.param(
            "أين المكتب؟ متى يفتح؟", ["أين المكتب؟ ", "متى يفتح؟"], id="arabic_question_mark"
        ),
    ],
)
def test_chunk_by_word_non_latin_sentence_endings(input_text, expected_sentences):
    sentences = [""]
    for token, token_type in chunk_by_word(input_text):
        sentences[-1] += token
        if token_type == "sentence_end":
            sentences.append("")

    assert sentences == [*expected_sentences, ""]
