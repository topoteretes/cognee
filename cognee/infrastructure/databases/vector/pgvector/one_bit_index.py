"""The 1-bit HNSW index ``PGVectorAdapter`` searches, and how a search uses it.

The index holds the sign of every number of a vector (``binary_quantize``). A search
takes ``CANDIDATE_FACTOR`` times the wanted hits from it, by Hamming distance, and
orders them by the exact cosine distance of the stored vectors. Ten times the hits
keeps the nearest neighbours of clustered vectors that three times the hits loses:
positions after the first few are close to ties in Hamming distance.
"""

# Links per node (m) and build-time candidate list (ef_construction) of new HNSW
# indexes. pgvector's defaults are m = 16 and ef_construction = 64; only m is changed.
# With many concurrent writers the index insert dominates a write, and its cost grows
# with m: every new row is linked to up to 2*m neighbours on the base layer, and each of
# those rewrites its own neighbour list. Measured locally on 99,328 stored text
# embeddings of 3072 dimensions, inserted by 24 concurrent connections into an indexed
# table: 36.6 s with m = 8 against 80.3 s with m = 16. The price is recall: 0.951 against
# 0.974 (recall@10 against an exact scan, 200 queries, ef_search 40), which searching
# more candidates buys back. Existing indexes are not rebuilt (CREATE INDEX IF NOT
# EXISTS) and keep the parameters they were built with.
HNSW_M = 8
HNSW_EF_CONSTRUCTION = 64

# Candidates per wanted hit. On clustered synthetic vectors at 20,000 rows, 3 found
# 0.48-0.80 of the true 10 nearest and 10 found 0.99-1.00 (384, 1,024, 3,072 numbers).
CANDIDATE_FACTOR = 10

# The index search examines this many times the candidates it is asked for. The 1-bit
# codes have many equal Hamming distances, and with hnsw.ef_search equal to the
# candidates the index returned 0.82 of the exact Hamming nearest (ties counted) on a
# 200,000-row collection of 1,024 numbers; 2 times gave 0.95, 4 times 0.97, with no
# slower search. Raising m to 16 reached 0.99 at 2 times, but built in 94 s against
# 43 s and took 30% more space, and every insert pays for m.
EF_SEARCH_FACTOR = 4

# An HNSW scan examines hnsw.ef_search candidates and returns at most that many rows.
# A search sets at least 100 (pgvector's own default is 40). pgvector rejects a setting
# above 1,000, so a search takes at most 1,000 candidates; one that wants more hits
# than that is exact, as it always was.
MIN_EF_SEARCH = 100
MAX_EF_SEARCH = 1000


def index_candidates(limit: int | None) -> int | None:
    """How many candidates a search of ``limit`` hits takes from the index.

    ``CANDIDATE_FACTOR`` times the hits, at most what one index scan returns. None means
    the search is exact: it wants every row (``limit`` None), or more hits than one index
    scan can return.
    """
    if limit is None or limit > MAX_EF_SEARCH:
        return None
    return min(MAX_EF_SEARCH, CANDIDATE_FACTOR * limit)


def ef_search(candidates: int) -> int:
    """The ``hnsw.ef_search`` of a search that takes ``candidates`` from the index."""
    if candidates > MAX_EF_SEARCH:
        raise ValueError(f"{candidates} candidates are more than an index scan returns")
    return min(MAX_EF_SEARCH, max(MIN_EF_SEARCH, EF_SEARCH_FACTOR * candidates))
