from itertools import product

import numpy as np
import pytest

from cognee.infrastructure.databases.vector.embeddings import get_embedding_engine
from cognee.tasks.chunks import chunk_by_row

INPUT_TEXTS = "name: John, age: 30, city: New York, country: USA"
max_chunk_size_vals = [8, 32]

# Two rows separated by a blank line. chunk_by_row splits its input on
# "\n\n", so a single call can legitimately receive several rows (e.g. when
# CsvChunker is applied to a multi-paragraph TextDocument, or chunk_by_row is
# called directly). Each row must become its own chunk.
MULTI_ROW_INPUT = "name: John, age: 30\n\nname: Jane, age: 25"

# Two rows separated by consecutive separators, i.e. with a blank row between
# them (data.split("\n\n") yields ["...", "", "..."]).
BLANK_ROW_INPUT = "name: John, age: 30\n\n\n\nname: Jane, age: 25"


@pytest.mark.parametrize(
    "input_text,max_chunk_size",
    list(product([INPUT_TEXTS], max_chunk_size_vals)),
)
def test_chunk_by_row_isomorphism(input_text, max_chunk_size):
    chunks = chunk_by_row(input_text, max_chunk_size)
    reconstructed_text = ", ".join([chunk["text"] for chunk in chunks])
    assert reconstructed_text == input_text, (
        f"texts are not identical: {len(input_text) = }, {len(reconstructed_text) = }"
    )


@pytest.mark.parametrize(
    "input_text,max_chunk_size",
    list(product([INPUT_TEXTS], max_chunk_size_vals)),
)
def test_row_chunk_length(input_text, max_chunk_size):
    chunks = list(chunk_by_row(data=input_text, max_chunk_size=max_chunk_size))
    embedding_engine = get_embedding_engine()

    chunk_lengths = np.array(
        [embedding_engine.tokenizer.count_tokens(chunk["text"]) for chunk in chunks]
    )

    larger_chunks = chunk_lengths[chunk_lengths > max_chunk_size]
    assert np.all(chunk_lengths <= max_chunk_size), (
        f"{max_chunk_size = }: {larger_chunks} are too large"
    )


@pytest.mark.parametrize(
    "input_text,max_chunk_size",
    list(product([INPUT_TEXTS], max_chunk_size_vals)),
)
def test_chunk_by_row_chunk_numbering(input_text, max_chunk_size):
    chunks = chunk_by_row(data=input_text, max_chunk_size=max_chunk_size)
    chunk_indices = np.array([chunk["chunk_index"] for chunk in chunks])
    assert np.all(chunk_indices == np.arange(len(chunk_indices))), (
        f"{chunk_indices = } are not monotonically increasing"
    )


def test_chunk_by_row_multiple_rows_are_independent():
    """Each "\\n\\n"-separated row must produce an independent chunk.

    Regression test: row state (text/size) was not reset after yielding a
    "row_end" chunk, so subsequent rows accumulated previous rows' pairs and
    sizes, and the chunk index was never advanced. This corrupted the stored
    chunk text and broke the reconstruction invariant.
    """
    chunks = list(chunk_by_row(data=MULTI_ROW_INPUT, max_chunk_size=128))

    # One chunk per row, no leakage of one row's pairs into the next.
    assert [chunk["text"] for chunk in chunks] == [
        "name: John, age: 30",
        "name: Jane, age: 25",
    ]

    # Concatenating the chunks reproduces the original rows exactly.
    reconstructed = "\n\n".join(chunk["text"] for chunk in chunks)
    assert reconstructed == MULTI_ROW_INPUT

    # Indices are monotonically increasing across rows.
    chunk_indices = [chunk["chunk_index"] for chunk in chunks]
    assert chunk_indices == list(range(len(chunk_indices)))

    # Identical rows must have identical sizes (no accumulation across rows).
    assert chunks[0]["chunk_size"] == chunks[1]["chunk_size"]


def test_chunk_by_row_blank_rows_do_not_leak():
    """A blank row (from consecutive separators) must not leak into the next row.

    Regression test: the row-state reset ran only when the joined row text was
    non-empty, so a blank row left an empty pair in the accumulator and the
    following row's chunk was emitted as ", name: ..." — corrupted text, an
    inflated chunk_size, and a chunk_id derived from the corrupted text.
    """
    chunks = list(chunk_by_row(data=BLANK_ROW_INPUT, max_chunk_size=128))

    # The blank row contributes nothing; both real rows keep their exact text.
    assert [chunk["text"] for chunk in chunks] == [
        "name: John, age: 30",
        "name: Jane, age: 25",
    ]

    # Indices are monotonically increasing across rows.
    chunk_indices = [chunk["chunk_index"] for chunk in chunks]
    assert chunk_indices == list(range(len(chunk_indices)))

    # Structurally identical rows must have identical sizes (no size leakage
    # from the blank row).
    assert chunks[0]["chunk_size"] == chunks[1]["chunk_size"]


class _CharacterTokenizer:
    """One token per character, so the ", " separators are visibly part of the size."""

    def count_tokens(self, text: str) -> int:
        return len(text)


class _CharacterEngine:
    tokenizer = _CharacterTokenizer()


@pytest.fixture
def character_tokenizer(monkeypatch):
    """Pin the embedding engine so the size assertions do not depend on the machine.

    chunk_by_row reads the engine through its own module, and the default engine's
    tokenizer differs by environment.
    """
    import importlib
    from types import SimpleNamespace

    module = importlib.import_module("cognee.tasks.chunks.chunk_by_row")
    monkeypatch.setattr(
        module, "get_embedding_engine", lambda: SimpleNamespace(tokenizer=_CharacterTokenizer())
    )


def test_chunk_size_is_the_size_of_the_chunk_text(character_tokenizer):
    """The recorded chunk_size must be the size of the text the embedder receives.

    Regression test: the size was the sum of the pairs' own sizes, with the ", "
    separators the chunk text adds left out, so every chunk holding more than one
    field was recorded smaller than it is.
    """
    row = ", ".join(["ab"] * 40)
    chunks = list(chunk_by_row(data=row, max_chunk_size=40))

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk["chunk_size"] == len(chunk["text"])


def test_chunk_text_fits_the_limit_on_a_row_of_short_fields(character_tokenizer):
    """A row of short fields must not produce a chunk over the limit.

    Regression test: counting only the pairs let a chunk of ten short fields, joined
    by ", ", reach nearly twice the limit — a chunk recorded as 50 tokens was 108 with
    the default engine. An oversized chunk is truncated by the embedder, so its tail
    is silently unsearchable.
    """
    row = ", ".join(["ab"] * 40)
    chunks = list(chunk_by_row(data=row, max_chunk_size=40))

    assert all(len(chunk["text"]) <= 40 for chunk in chunks)
    # Chunking still tiles the row: joining the chunks back reproduces it exactly.
    assert ", ".join(chunk["text"] for chunk in chunks) == row
