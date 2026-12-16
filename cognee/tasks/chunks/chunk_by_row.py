from collections.abc import Iterator
from typing import Any
from uuid import NAMESPACE_OID, uuid5

from cognee.infrastructure.databases.vector.embeddings import get_embedding_engine


def _joined_size(pairs: list[str], tokenizer) -> int:
    """
    Calculate the size of a chunk's text in terms of tokens.

    The chunk text is the row's pairs joined with ", ", and the separators are part of what
    the embedder reads, so the joined text is what gets counted. Counting the pairs alone
    undercounts every chunk holding more than one field, and by more than twice on a row of
    short fields: a chunk recorded as 50 tokens was 108. Without a tokenizer the fallback is
    three tokens per pair, as before.

    Parameters:
    -----------

        - pairs (list[str]): The row's fields, in the order they appear in the chunk.
        - tokenizer: The embedding engine's tokenizer, or None.

    Returns:
    --------

        - int: The number of tokens representing the chunk text.
    """
    if tokenizer:
        return tokenizer.count_tokens(", ".join(pairs))
    return 3 * len(pairs)


def chunk_by_row(
    data: str,
    max_chunk_size,
) -> Iterator[dict[str, Any]]:
    """
    Chunk the input text by row while enabling exact text reconstruction.

    This function divides the given text data into smaller chunks on a line-by-line basis,
    ensuring that the size of each chunk is less than or equal to the specified maximum
    chunk size. It guarantees that when the generated chunks are concatenated, they
    reproduce the original text accurately. The tokenization process is handled by
    adapters compatible with the vector engine's embedding model.

    Parameters:
    -----------

        - data (str): The input text to be chunked.
        - max_chunk_size: The maximum allowed size for each chunk, in terms of tokens or
          words.
    """
    # Resolved once per call, not once per pair: the engine comes from the current
    # dataset's context, which cannot change mid-document (see chunk_by_sentence).
    tokenizer = get_embedding_engine().tokenizer
    current_chunk_list = []
    chunk_index = 0
    current_chunk_size = 0

    lines = data.split("\n\n")
    for line in lines:
        pairs_text = line.split(", ")

        for pair_text in pairs_text:
            candidate_pairs = [*current_chunk_list, pair_text]
            candidate_size = _joined_size(candidate_pairs, tokenizer)
            if current_chunk_size > 0 and candidate_size > max_chunk_size:
                # Yield current cut chunk
                current_chunk = ", ".join(current_chunk_list)
                chunk_dict = {
                    "text": current_chunk,
                    "chunk_size": current_chunk_size,
                    "chunk_id": uuid5(NAMESPACE_OID, current_chunk),
                    "chunk_index": chunk_index,
                    "cut_type": "row_cut",
                }

                yield chunk_dict

                # Start new chunk with the current pair alone. A single pair longer than the
                # limit cannot be split further, so it goes out on its own.
                current_chunk_list = [pair_text]
                current_chunk_size = _joined_size([pair_text], tokenizer)
                chunk_index += 1
            else:
                current_chunk_list = candidate_pairs
                current_chunk_size = candidate_size

        # Yield row chunk
        current_chunk = ", ".join(current_chunk_list)
        if current_chunk:
            chunk_dict = {
                "text": current_chunk,
                "chunk_size": current_chunk_size,
                "chunk_id": uuid5(NAMESPACE_OID, current_chunk),
                "chunk_index": chunk_index,
                "cut_type": "row_end",
            }

            yield chunk_dict

            chunk_index += 1

        # Start a fresh chunk for the next row so its pairs are not
        # accumulated onto this row's chunk and chunk indices stay
        # monotonically increasing. The reset must also run for a blank row
        # (consecutive separators produce ""), otherwise its empty pair leaks
        # into the next row's text, size, and chunk_id.
        current_chunk_list = []
        current_chunk_size = 0
