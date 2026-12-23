"""The 1-bit HNSW index ``PGVectorAdapter`` searches, and how a search uses it.

The index holds the sign of every number of a vector (``binary_quantize``). A search
takes ``CANDIDATE_FACTOR`` times the wanted hits from it, by Hamming distance, and
orders them by the exact cosine distance of the stored vectors. Ten times the hits
keeps the nearest neighbours of clustered vectors that three times the hits loses:
positions after the first few are close to ties in Hamming distance.

Taking the candidates is an iterative index scan, so a search gets its full ten times
for any number of hits up to ``MAX_INDEXED_CANDIDATES`` candidates, not only as many as
one pass over the index returns.
"""

import math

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

# One pass over an HNSW index examines hnsw.ef_search candidates and returns at most
# that many rows. A search sets at least 100 (pgvector's own default is 40), and pgvector
# rejects a setting above 1,000.
MIN_EF_SEARCH = 100
MAX_EF_SEARCH = 1000

# One pass returns fewer rows than asked when more are asked than hnsw.ef_search, and
# when some of its candidates are rows deleted since the last vacuum. An iterative scan
# (pgvector 0.8.0) keeps scanning until the candidates are all there, so a search takes
# CANDIDATE_FACTOR times its hits however many it wants. relaxed_order finds more of the
# nearest than strict_order; the candidates are ordered by their exact distance anyway.
# Measured locally on 100,000 clustered synthetic vectors of 1,024 numbers (10 queries,
# against an exact scan): with one pass, 500 hits found 0.61 of the true nearest and
# 1,000 hits 0.38; with the iterative scan 0.82 and 0.80, the same as ranking every row
# by its exact Hamming distance (0.82, 0.79), so the scan itself loses nothing there.
# strict_order found 0.77 and 0.69.
ITERATIVE_SCAN = "relaxed_order"
# pgvector ends an iterative scan after hnsw.max_scan_tuples tuples (20,000 by default),
# and returns what it has, with no sign that candidates are missing. A search takes up
# to 10,000 candidates and a scan visits more tuples than it returns, so the default can
# end it short. The stop is lifted: this is the setting's maximum. The scan then ends
# when it has its candidates or has walked the whole index. The worst case is the whole
# index: a collection where most index entries are rows deleted since the last vacuum
# gives few live candidates for each entry visited, and every deleted entry costs a
# look at its row in the table.
MAX_SCAN_TUPLES = 2147483647
# It also ends the scan when its memory passes work_mem * hnsw.scan_mem_multiplier (1 by
# default). The memory grows with the candidates returned and with the width of their
# codes, so the multiplier follows the candidates: one work_mem per this many. Measured
# at 1,024 numbers, 20,000 candidates fit in one work_mem of 4 MB, so this is an upper
# bound there, which wider vectors may need.
CANDIDATES_PER_WORK_MEM = 1000

# An indexed search takes time in proportion to its candidates and the exact scan in
# proportion to the collection, so a search for more candidates than this keeps the
# exact scan. 10,000 candidates are 1,000 hits, the largest search that used the index
# before iterative scans, so a search for more stays exact as it was. Measured on the
# 100,000 vectors above: 1,000 hits took 130 ms against 111 ms for the exact scan, 200
# hits 28 ms against 114 ms, and 2,000 hits through the index 251 ms against 120 ms while
# finding 0.83 of the true nearest. The exact scan grows with the collection, the indexed
# search does not.
MAX_INDEXED_CANDIDATES = 10000


def index_candidates(limit: int | None) -> int | None:
    """How many candidates a search of ``limit`` hits takes from the index.

    ``CANDIDATE_FACTOR`` times the hits. None means the search is exact: it wants every
    row (``limit`` None), or more candidates than ``MAX_INDEXED_CANDIDATES``.
    """
    if limit is None or CANDIDATE_FACTOR * limit > MAX_INDEXED_CANDIDATES:
        return None
    return CANDIDATE_FACTOR * limit


def ef_search(candidates: int) -> int:
    """The ``hnsw.ef_search`` of a search that takes ``candidates`` from the index: the
    first pass of its iterative scan."""
    return min(MAX_EF_SEARCH, max(MIN_EF_SEARCH, EF_SEARCH_FACTOR * candidates))


def scan_settings(candidates: int) -> dict[str, str]:
    """The transaction-local settings of an index search that takes ``candidates``.

    The scan is iterative: past its first ``hnsw.ef_search`` candidates it keeps scanning
    the index until all ``candidates`` are returned. pgvector's own stops are lifted
    (tuples scanned) or sized to the candidates (memory).
    """
    return {
        # The planner underestimates a full scan of TOASTed vectors and picks it even
        # when the index exists, so it is steered off it.
        "enable_seqscan": "off",
        "hnsw.ef_search": str(ef_search(candidates)),
        "hnsw.iterative_scan": ITERATIVE_SCAN,
        "hnsw.max_scan_tuples": str(MAX_SCAN_TUPLES),
        "hnsw.scan_mem_multiplier": str(math.ceil(candidates / CANDIDATES_PER_WORK_MEM)),
    }
