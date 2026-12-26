import sys
from unittest.mock import patch

import pytest

from cognee.tasks.chunks import chunk_by_paragraph

chunk_by_sentence_module = sys.modules.get("cognee.tasks.chunks.chunk_by_sentence")


def mock_get_embedding_engine():
    class MockEngine:
        tokenizer = None

    return MockEngine()


GROUND_TRUTH = {
    "whole_text": [
        {
            "text": "This is example text. It contains multiple sentences.",
            "chunk_size": 8,
            "cut_type": "paragraph_end",
        },
        {
            "text": "\nThis is a second paragraph. First two paragraphs are whole.",
            "chunk_size": 10,
            "cut_type": "paragraph_end",
        },
        {
            "text": "\nThird paragraph is a bit longer and is finished with a dot.",
            "chunk_size": 12,
            "cut_type": "sentence_end",
        },
    ],
    "cut_text": [
        {
            "text": "This is example text. It contains multiple sentences.",
            "chunk_size": 8,
            "cut_type": "paragraph_end",
        },
        {
            "text": "\nThis is a second paragraph. First two paragraphs are whole.",
            "chunk_size": 10,
            "cut_type": "paragraph_end",
        },
        {
            "text": "\nThird paragraph is cut and is missing the dot at the end",
            "chunk_size": 12,
            "cut_type": "sentence_cut",
        },
    ],
}

INPUT_TEXT = {
    "whole_text": """This is example text. It contains multiple sentences.
This is a second paragraph. First two paragraphs are whole.
Third paragraph is a bit longer and is finished with a dot.""",
    "cut_text": """This is example text. It contains multiple sentences.
This is a second paragraph. First two paragraphs are whole.
Third paragraph is cut and is missing the dot at the end""",
}


@patch.object(
    chunk_by_sentence_module, "get_embedding_engine", side_effect=mock_get_embedding_engine
)
def run_chunking_test(test_text, expected_chunks, mock_engine):
    chunks = list(chunk_by_paragraph(data=test_text, batch_paragraphs=False, max_chunk_size=12))

    assert len(chunks) == 3

    for expected_chunks_item, chunk in zip(expected_chunks, chunks):
        for key in ["text", "chunk_size", "cut_type"]:
            assert chunk[key] == expected_chunks_item[key], (
                f"{key = }: {chunk[key] = } != {expected_chunks_item[key] = }"
            )


def test_chunking_whole_text():
    run_chunking_test(INPUT_TEXT["whole_text"], GROUND_TRUTH["whole_text"])


def test_chunking_cut_text():
    run_chunking_test(INPUT_TEXT["cut_text"], GROUND_TRUTH["cut_text"])


@pytest.mark.parametrize(
    ("input_text", "expected_chunks"),
    [
        (
            "Para 1\n\nPara 2\n\nPara 3",
            ["Para 1\n\n", "Para 2\n\n", "Para 3"],
        ),
        (
            "Para 1 \n\nPara 2\r\n\r\nPara 3",
            ["Para 1 \n\n", "Para 2\r\n\r\n", "Para 3"],
        ),
    ],
)
def test_chunk_by_paragraph_splits_blank_line_paragraphs(input_text, expected_chunks):
    with patch.object(
        chunk_by_sentence_module, "get_embedding_engine", side_effect=mock_get_embedding_engine
    ):
        chunks = list(
            chunk_by_paragraph(data=input_text, batch_paragraphs=False, max_chunk_size=12)
        )
    assert [chunk["text"] for chunk in chunks] == expected_chunks
    assert [chunk["cut_type"] for chunk in chunks][:2] == ["paragraph_end", "paragraph_end"]
    assert "".join(chunk["text"] for chunk in chunks) == input_text
