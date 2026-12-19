"""The window is read only as far as the expansion needs it, and the chunks chosen are
the eligible ones a read of the whole window gives."""

import random
from functools import partial

import pytest

from cognee.modules.retrieval.temporal_hybrid.expansion import (
    attached_node_ids,
    eligible_chunks_in_window,
    retrieve_in_collections,
)


class _Graph:
    """Edges into timestamps; ``get_neighborhood`` answers as an adapter's would."""

    def __init__(self, edges):
        self.edges = edges
        self.read: list[str] = []

    async def get_neighborhood(self, node_ids, depth=1):
        self.read += node_ids
        seeds = set(node_ids)
        reached = seeds | {end for edge in self.edges if seeds & set(edge[:2]) for end in edge[:2]}
        edges = [edge for edge in self.edges if edge[0] in reached and edge[1] in reached]
        return [(node_id, {}) for node_id in reached], edges


class _Vector:
    """One chunk collection: ``rows`` maps a chunk id to its node set."""

    def __init__(self, rows):
        self.rows = rows
        self.read_sizes: list[int] = []

    async def retrieve(self, _collection, ids):
        self.read_sizes.append(len(ids))
        return [{"id": i, "belongs_to_set": [self.rows[i]]} for i in ids if i in self.rows]

    def loader(self):
        return partial(
            retrieve_in_collections,
            self,
            ("chunks",),
            node_name=["mine"],
            node_name_filter_operator="OR",
        )


def _window(rng, days):
    timestamps = [{"id": f"day-{day}"} for day in range(days)]
    edges = []
    for day in range(days):
        for _ in range(rng.randint(0, 6)):
            edges.append((f"chunk-{rng.randint(0, 3 * days)}", f"day-{day}", "contains", {}))
    # A timestamp attached to another one is never a candidate.
    edges.append(("day-0", "day-1", "before", {}))
    return timestamps, edges


@pytest.mark.asyncio
async def test_the_chunks_chosen_are_those_of_a_read_of_the_whole_window():
    rng = random.Random(3)
    for _ in range(300):
        timestamps, edges = _window(rng, rng.randint(1, 40))
        known = {f"chunk-{rng.randint(0, 30)}" for _ in range(rng.randint(0, 5))}
        wanted = rng.randint(1, 30)
        # Each attached node is a chunk in the node set, one outside it, or no chunk.
        kinds = {source: rng.choice(["mine", "other", None]) for source, *_rest in edges}
        rows = {node_id: node_set for node_id, node_set in kinds.items() if node_set}
        whole = await _Graph(edges).get_neighborhood([ts["id"] for ts in timestamps])
        attached = [n for n in attached_node_ids(timestamps, whole) if n not in known]
        expected = [n for n in attached if rows.get(n) == "mine"][:wanted]

        chunks = await eligible_chunks_in_window(
            _Graph(edges), timestamps, known, wanted, _Vector(rows).loader()
        )
        assert [chunk["id"] for chunk in chunks] == expected


@pytest.mark.asyncio
async def test_the_read_stops_once_enough_chunks_are_found():
    timestamps = [{"id": f"day-{day}"} for day in range(365)]
    edges = [
        (f"chunk-{day}-{n}", f"day-{day}", "contains", {}) for day in range(365) for n in range(5)
    ]
    graph = _Graph(edges)
    vector = _Vector({source: "mine" for source, *_rest in edges})

    chunks = await eligible_chunks_in_window(graph, timestamps, set(), 12, vector.loader())

    expected = sorted(f"chunk-{day}-{n}" for day in range(3) for n in range(5))[:12]
    assert [chunk["id"] for chunk in chunks] == expected
    # Batches of 1 and 2 timestamps gave 15 chunks: 3 timestamps read, not 365.
    assert graph.read == ["day-0", "day-1", "day-2"]


@pytest.mark.asyncio
async def test_a_day_with_many_events_is_read_like_any_other():
    """A date is not a hub: however many events a day has, the chunks chosen are those
    a read of the whole window gives. One event more must never turn them into none."""
    events = 5_000
    timestamps = [{"id": "busy-day"}, {"id": "quiet-day"}]
    edges = [(f"event-{n:04d}", "busy-day", "contains", {}) for n in range(events)]
    edges.append(("chunk-q", "quiet-day", "contains", {}))
    graph = _Graph(edges)
    vector = _Vector({source: "mine" for source, *_rest in edges})
    known = {"event-0000", "event-0002"}

    chunks = await eligible_chunks_in_window(graph, timestamps, known, 5, vector.loader())

    assert [chunk["id"] for chunk in chunks] == [f"event-{n:04d}" for n in (1, 3, 4, 5, 6)]
    # The busy day gave enough, so the quiet one after it is not read.
    assert graph.read == ["busy-day"]
    # Nor are the rest of the busy day's events loaded.
    assert vector.read_sizes == [5]


@pytest.mark.asyncio
async def test_a_day_with_mostly_ineligible_nodes_is_loaded_in_growing_slices():
    """The slices keep the number of reads small; none of them is a cutoff."""
    node_ids = [f"event-{n:02d}" for n in range(100)]
    graph = _Graph([(node_id, "busy-day", "contains", {}) for node_id in node_ids])
    vector = _Vector({n: "other" for n in node_ids[:95]} | {n: "mine" for n in node_ids[95:]})

    chunks = await eligible_chunks_in_window(graph, [{"id": "busy-day"}], set(), 5, vector.loader())

    assert [chunk["id"] for chunk in chunks] == node_ids[95:]
    assert vector.read_sizes == [5, 10, 20, 40, 25]
