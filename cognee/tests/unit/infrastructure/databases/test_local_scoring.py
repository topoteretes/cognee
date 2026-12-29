"""``score_rows_against_queries``: one list per query, cosine distance, order kept."""

import math
from uuid import uuid4

import numpy as np
import pytest

from cognee.infrastructure.databases.vector.local_scoring import (
    MAX_DISTANCE,
    score_rows_against_queries,
)


def test_scores_every_row_against_every_query_in_order():
    first, second = uuid4(), uuid4()
    rows = [(str(first), [1.0, 0.0]), (str(second), [1.0, 1.0])]

    scores = score_rows_against_queries(rows, [[1.0, 0.0], [0.0, 1.0]])

    assert [[r.id for r in query_scores] for query_scores in scores] == [[first, second]] * 2
    assert [r.score for r in scores[0]] == pytest.approx([0.0, 1 - 1 / math.sqrt(2)])
    assert [r.score for r in scores[1]] == pytest.approx([1.0, 1 - 1 / math.sqrt(2)])
    assert all(r.payload is None for query_scores in scores for r in query_scores)


def test_no_rows_or_no_queries_gives_empty_lists():
    assert score_rows_against_queries([], [[1.0, 0.0]]) == [[]]
    assert score_rows_against_queries([(str(uuid4()), [1.0, 0.0])], []) == []


def test_zero_query_vector_scores_max_distance_for_every_row():
    rows = [(str(uuid4()), [1.0, 0.0]), (str(uuid4()), [0.0, 1.0])]

    scores = score_rows_against_queries(rows, [[0.0, 0.0]])

    assert [r.score for r in scores[0]] == [MAX_DISTANCE, MAX_DISTANCE]


def test_zero_embedding_row_scores_max_distance_for_every_query():
    good, bad = uuid4(), uuid4()
    rows = [(str(good), [1.0, 0.0]), (str(bad), [0.0, 0.0])]

    scores = score_rows_against_queries(rows, [[1.0, 0.0], [0.0, 1.0]])

    assert [r.id for r in scores[0]] == [good, bad]
    assert [r.score for r in scores[0]] == [0.0, MAX_DISTANCE]
    assert [r.score for r in scores[1]] == [1.0, MAX_DISTANCE]


def test_nan_and_inf_vectors_score_max_distance():
    good, nan_row, inf_row = uuid4(), uuid4(), uuid4()
    rows = [
        (str(good), [1.0, 0.0]),
        (str(nan_row), [math.nan, 0.0]),
        (str(inf_row), [math.inf, 0.0]),
    ]

    scores = score_rows_against_queries(rows, [[1.0, 0.0], [math.nan, 0.0]])

    assert [r.score for r in scores[0]] == [0.0, MAX_DISTANCE, MAX_DISTANCE]
    # A NaN query cannot rank anything: every row scores the maximum.
    assert [r.score for r in scores[1]] == [MAX_DISTANCE] * 3
    assert all(math.isfinite(r.score) for query in scores for r in query)


def test_subnormal_vectors_are_normalized_not_dropped():
    """A float32 subnormal norm underflows to 0.0 in float32 but is a real
    direction: it must score like the unit vector it points along, not
    ``MAX_DISTANCE``."""
    row_id = uuid4()
    rows = [(str(row_id), [1e-40, 0.0])]

    scores = score_rows_against_queries(rows, [[1.0, 0.0], [0.0, 1.0]])

    assert [r.score for r in scores[0]] == pytest.approx([0.0])
    assert [r.score for r in scores[1]] == pytest.approx([1.0])


def test_scores_stay_within_cosine_range():
    rows = [(str(uuid4()), [1.0, 0.0]), (str(uuid4()), [-1.0, 0.0]), (str(uuid4()), [0.0, 0.0])]

    scores = score_rows_against_queries(rows, [[1.0, 0.0]])

    assert all(0.0 <= r.score <= MAX_DISTANCE for r in scores[0])


def test_input_arrays_are_never_modified():
    query = np.array([3.0, 4.0], dtype=np.float32)
    row_vector = np.array([1.0, 2.0], dtype=np.float32)
    query_before = query.copy()
    row_before = row_vector.copy()

    score_rows_against_queries([(str(uuid4()), row_vector)], [query])

    np.testing.assert_array_equal(query, query_before)
    np.testing.assert_array_equal(row_vector, row_before)


def test_read_only_input_arrays_are_accepted():
    query = np.array([3.0, 4.0], dtype=np.float32)
    row_vector = np.array([1.0, 2.0], dtype=np.float32)
    query.setflags(write=False)
    row_vector.setflags(write=False)

    scores = score_rows_against_queries([(str(uuid4()), row_vector)], [query])

    assert len(scores) == 1 and len(scores[0]) == 1
    assert math.isfinite(scores[0][0].score)
