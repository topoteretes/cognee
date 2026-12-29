"""Cosine distances of fetched vectors against several query vectors, computed locally.

LanceDB's ``score_by_ids_batch`` fetches the rows of the requested ids once and hands
them here, so a batch of queries costs one filtered scan instead of one per vector.
The distance is ``1 - cosine similarity``, what every adapter's ``score_by_ids``
reports; cosine distance lies in ``[0, 2]``. The SQL adapters compute their distances
in the engine instead, one column per query, because shipping the vectors out costs
more than the statements it saves.

A vector that cannot be normalized -- all zeros, or holding NaN or Inf -- has no
direction, so its cosine distance is undefined. It is scored at ``MAX_DISTANCE``,
the top of the cosine range, against every counterpart: it keeps its place in the
results, ranked below every real match, instead of propagating NaN into the scores.
"""

from typing import Any

import numpy as np

from cognee.infrastructure.engine.utils import parse_id

from .models.ScoredResult import ScoredResult

# Cosine distance is ``1 - cosine similarity``, so it lies in ``[0, 2]``; a vector
# that cannot be normalized is scored at the maximum.
MAX_DISTANCE = 2.0


def _normalized(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalize each row of ``vectors``; flag the rows whose norm is usable.

    Norms are computed in float64 so a subnormal float32 row does not underflow to
    zero and a large one does not overflow to inf. A row whose norm is zero, NaN or
    inf normalizes to zeros and is flagged invalid; the caller scores it
    ``MAX_DISTANCE``. The input array is never modified.
    """
    wide = vectors.astype(np.float64)
    norms = np.linalg.norm(wide, axis=1, keepdims=True)
    valid = np.isfinite(norms[:, 0]) & (norms[:, 0] > 0)
    normalized = wide / np.where(valid[:, None], norms, 1.0)
    normalized[~valid] = 0.0
    return normalized.astype(np.float32), valid


def score_rows_against_queries(
    rows: list[tuple[Any, list[float]]], query_vectors: list[list[float]]
) -> list[list[ScoredResult]]:
    """One result list per query vector, in order; each row scored once per query.

    Every returned score is a finite cosine distance in ``[0, 2]``: rows and queries
    that cannot be normalized score ``MAX_DISTANCE`` (see the module docstring).
    """
    scores: list[list[ScoredResult]] = [[] for _ in query_vectors]
    if not rows or not query_vectors:
        return scores
    row_ids = [parse_id(str(row_id)) for row_id, _ in rows]
    # _normalized copies through astype and never writes into its input, so the
    # caller's arrays -- read-only ones included -- are safe as they are.
    queries, valid_queries = _normalized(np.asarray(query_vectors, dtype=np.float32))
    vectors, valid_vectors = _normalized(
        np.asarray([vector for _, vector in rows], dtype=np.float32)
    )
    distances = 1.0 - queries @ vectors.T  # (queries, rows)
    distances[~valid_queries] = MAX_DISTANCE
    distances[:, ~valid_vectors] = MAX_DISTANCE
    np.clip(distances, 0.0, MAX_DISTANCE, out=distances)
    for query_scores, row_distances in zip(scores, distances):
        query_scores.extend(
            ScoredResult(id=row_id, score=float(distance), payload=None)
            for row_id, distance in zip(row_ids, row_distances)
        )
    return scores
