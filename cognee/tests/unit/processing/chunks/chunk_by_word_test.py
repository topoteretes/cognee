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


@pytest.mark.parametrize(
    ("input_text", "expected"),
    [
        (
            "Pi is 3.14 roughly. Done.",
            [
                ("Pi ", "word"),
                ("is ", "word"),
                ("3.14 ", "word"),
                ("roughly. ", "sentence_end"),
                ("Done.", "sentence_end"),
            ],
        ),
        (
            "Version 1.2.3 shipped. Nice.",
            [
                ("Version ", "word"),
                ("1.2.3 ", "word"),
                ("shipped. ", "sentence_end"),
                ("Nice.", "sentence_end"),
            ],
        ),
        # A sentence-final period after a number still ends the sentence.
        (
            "It is 3. Done.",
            [
                ("It ", "word"),
                ("is ", "word"),
                ("3. ", "sentence_end"),
                ("Done.", "sentence_end"),
            ],
        ),
    ],
)
def test_chunk_by_word_decimal_point_is_not_a_sentence_end(input_text, expected):
    chunks = list(chunk_by_word(input_text))
    assert chunks == expected
    assert "".join(chunk[0] for chunk in chunks) == input_text
