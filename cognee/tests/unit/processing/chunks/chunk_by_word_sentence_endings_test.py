import pytest

from cognee.tasks.chunks import chunk_by_word


@pytest.mark.parametrize("mark", ["।", "॥", "۔", "؟"])
def test_sentence_ending_marks(mark):
    result = list(chunk_by_word(f"word{mark} next"))

    assert result[0] == (f"word{mark} ", "sentence_end")
