import pytest

from cognee.modules.graph.utils.edge_distance import (
    edge_distance,
    query_words,
    relation_text_matches,
)


def test_a_chunk_contains_edge_takes_the_chunk_distance():
    assert edge_distance("contains", "DocumentChunk", 0.2, 0.9, 0.0) == 0.2
    assert edge_distance("contains", "DltRow", 0.3, 0.9, 0.0) == 0.3


def test_a_chunk_contains_edge_without_a_chunk_vector_is_unscored():
    assert edge_distance("contains", "DocumentChunk", None, 0.9, 0.0) is None


def test_any_other_edge_takes_the_mean_of_its_endpoints():
    assert edge_distance("works_at", "Entity", 0.2, 0.6, 0.0) == pytest.approx(0.4)
    # "contains" from something that is not a chunk is an ordinary edge.
    assert edge_distance("contains", "Entity", 0.2, 0.6, 0.0) == pytest.approx(0.4)


def test_an_endpoint_without_a_distance_does_not_count():
    assert edge_distance("joined_on", "Entity", 0.3, None, 0.0) == 0.3
    assert edge_distance("joined_on", "Timestamp", None, 0.5, 0.0) == 0.5
    assert edge_distance("rel", "Entity", None, None, 0.0) is None


def test_a_relation_that_carries_the_query_s_words_comes_closer():
    assert edge_distance("works_at", "Entity", 0.4, 0.6, 1.0) == pytest.approx(0.25)
    assert edge_distance("works_at", "Entity", 0.4, 0.6, 0.5) == pytest.approx(0.375)
    assert edge_distance("contains", "DocumentChunk", 0.4, 0.9, 1.0) == pytest.approx(0.2)
    # Words alone do not score an edge no endpoint scores.
    assert edge_distance("rel", "Entity", None, None, 1.0) is None


def test_a_word_only_a_few_relations_carry_outweighs_one_they_all_carry():
    """The distinguishing word (the year) decides, not the name every relation shares."""
    texts = [
        f"Person{index} joined Northwind Labs on 2018-0{1 + index % 9}-12." for index in range(30)
    ]
    texts += ["Ada joined Northwind Labs on 2019-06-22.", "Northwind Labs launched Foxglove."]
    matches = relation_text_matches("Who joined Northwind Labs in 2019?", texts)
    assert matches[30] == max(matches)
    assert matches[30] > 2 * matches[0] > 0
    assert matches[31] < matches[0]


def test_a_query_word_no_relation_carries_still_counts_in_the_whole():
    (match,) = relation_text_matches("Where is Acme located?", ["Acme has an office in Oslo."])
    assert 0 < match < 1


def test_words_are_letters_and_digits_and_stop_words_do_not_count():
    """A relationship name's words are joined by "_", a date's by "-"."""
    assert query_words("Who has an office in Oslo?") == {"office", "Oslo"}
    assert query_words("WHO moved to Oslo, and who left oslo?") == {"moved", "Oslo", "left"}
    office, other = relation_text_matches(
        "Who has an office in Oslo?", ["has_office_in", "works_at"]
    )
    assert office > 0 and other == 0.0
    assert relation_text_matches("Who joined in 2021?", ["joined on 2021-03-14"]) == [1.0]
    assert relation_text_matches("what is it?", ["anything"]) == [0.0]
    assert relation_text_matches("Oslo", ["Osloville"]) == [0.0]


def test_a_match_that_lowercases_to_another_string_counts_as_the_query_s_word():
    """ "İstanbul" matches "istanbul" without regard to case, and its lowercase is
    "i̇stanbul" (with a combining dot), which is no word of the query."""
    assert relation_text_matches("istanbul", ["Ada lives in İstanbul.", "Ada lives in Oslo."]) == [
        1.0,
        0.0,
    ]
    # The other way round, and the same spelling on both sides.
    assert query_words("Who lives in İstanbul?") == {"lives", "İstanbul"}
    assert relation_text_matches("Who lives in İstanbul?", ["Ada lives in istanbul."]) == [1.0]
    assert relation_text_matches("Who lives in İstanbul?", ["Ada lives in İstanbul."]) == [1.0]
