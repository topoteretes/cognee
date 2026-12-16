"""How close an edge is to a query, from the vectors of its endpoints and its own words.

Edges have no vectors of their own. An edge is scored from what is stored for the nodes it
joins: a chunk's ``contains`` edge says what the chunk says about the entity, so it takes the
chunk's distance; any other edge takes the mean of its endpoints' distances.

The relation's own text counts too, without a vector: the share of the query's words it
carries (``relation_text_matches``) brings its distance closer, by up to
``RELATION_TEXT_WEIGHT`` of it. A word is weighted by how rare it is among the relations
being ranked, so the words they all share (the matched entity's name) count for little and
a word only a few of them carry (a year, a place, a verb) for much. Only the same word
matches: a paraphrase or another form of a word does not.

Graph completion and hybrid search rank edges with this one rule.
"""

import math
import re
from collections import Counter
from collections.abc import Sequence

from cognee.modules.chunking.models.DltRow import DltRow
from cognee.modules.chunking.models.DocumentChunk import DocumentChunk
from cognee.modules.retrieval.utils.stop_words import DEFAULT_STOP_WORDS

CONTAINS_RELATIONSHIP = "contains"
CHUNK_NODE_TYPES = frozenset({DocumentChunk.__name__, DltRow.__name__})

# How much of its distance an edge whose text carries every word of the query loses.
RELATION_TEXT_WEIGHT = 0.5

# A word is a run of letters and digits: relationship names join words with "_", dates
# with "-".
_WORD = re.compile(r"[^\W_]+")


def query_words(query: str) -> frozenset[str]:
    """The words of a query that can tell relations apart: no stop words, and one word
    for all its spellings in upper and lower case.

    A word is kept as the query writes it. Lowercasing the query first would split some
    words: "İstanbul" lowercases to "i", a combining dot and "stanbul", and the dot is no
    word character.
    """
    words: dict[str, str] = {}
    for word in _WORD.findall(query):
        if word.lower() not in DEFAULT_STOP_WORDS:
            words.setdefault(word.casefold(), word)
    return frozenset(words.values())


def relation_text_matches(query: str, relation_texts: Sequence[str]) -> list[float]:
    """The share of the query's words each relation text carries, in [0, 1].

    A word weighs its inverse document frequency among ``relation_texts`` (as BM25 does),
    so a word every relation carries adds little. Words of the query that no relation
    carries are part of the whole, so a relation that carries a small part of the query
    is brought only a little closer.
    """
    words = query_words(query)
    if not words or not relation_texts:
        return [0.0] * len(relation_texts)
    # The words match without regard to case. Each word is a group, so a match names the
    # query word it is: the matched text is not always the word in another case
    # ("İstanbul" matches "istanbul" and lowercases to "i̇stanbul", with a combining dot).
    ordered = sorted(words)
    pattern = re.compile(
        r"(?<![^\W_])(?:" + "|".join(f"({re.escape(word)})" for word in ordered) + r")(?![^\W_])",
        re.IGNORECASE,
    )
    carried = [
        {ordered[match.lastindex - 1] for match in pattern.finditer(text)}
        for text in relation_texts
    ]
    frequency = Counter(word for found in carried for word in found)
    count = len(relation_texts)
    weight = {
        word: math.log(1 + (count - frequency[word] + 0.5) / (frequency[word] + 0.5))
        for word in words
    }
    whole = sum(weight.values())
    return [sum(weight[word] for word in found) / whole for found in carried]


def edge_distance(
    relationship_name: str | None,
    source_type: str | None,
    source_distance: float | None,
    target_distance: float | None,
    text_match: float,
) -> float | None:
    """The edge's distance to the query, or None when neither endpoint has one to give.

    ``source_distance`` and ``target_distance`` are the endpoints' vector distances; None
    for an endpoint without a stored vector or outside the scored set. ``text_match`` is
    the edge's ``relation_text_matches`` value for the query.
    """
    if relationship_name == CONTAINS_RELATIONSHIP and source_type in CHUNK_NODE_TYPES:
        distance = source_distance
    else:
        known = [d for d in (source_distance, target_distance) if d is not None]
        distance = sum(known) / len(known) if known else None
    if distance is None:
        return None
    return distance * (1 - RELATION_TEXT_WEIGHT * text_match)
