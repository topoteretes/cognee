"""The window's attached nodes are read only as far as the expansion needs them, and the
nodes chosen are those a read of the whole window gives."""

import random

import pytest

from cognee.modules.retrieval.hybrid.entities import HUB_RELATIONS
from cognee.modules.retrieval.temporal_hybrid.expansion import (
    attached_in_window,
    attached_node_ids,
)


class _Graph:
    """Edges into timestamps; ``get_neighborhood`` answers as an adapter's would."""

    def __init__(self, edges):
        self.edges = edges
        self.read: list[str] = []

    async def count_relations(self, node_ids, at_most):
        return {
            node_id: min(sum(node_id in edge[:2] for edge in self.edges), at_most)
            for node_id in node_ids
        }

    async def get_neighborhood(self, node_ids, depth=1):
        self.read += node_ids
        seeds = set(node_ids)
        reached = seeds | {end for edge in self.edges if seeds & set(edge[:2]) for end in edge[:2]}
        edges = [edge for edge in self.edges if edge[0] in reached and edge[1] in reached]
        return [(node_id, {}) for node_id in reached], edges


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
async def test_the_nodes_chosen_are_those_of_a_read_of_the_whole_window():
    rng = random.Random(3)
    for _ in range(300):
        timestamps, edges = _window(rng, rng.randint(1, 40))
        known = {f"chunk-{rng.randint(0, 30)}" for _ in range(rng.randint(0, 5))}
        wanted = rng.randint(1, 30)
        graph = _Graph(edges)
        whole = await graph.get_neighborhood([ts["id"] for ts in timestamps])
        expected = [n for n in attached_node_ids(timestamps, whole) if n not in known][:wanted]

        assert await attached_in_window(_Graph(edges), timestamps, known, wanted) == expected


@pytest.mark.asyncio
async def test_the_read_stops_once_enough_nodes_are_found():
    timestamps = [{"id": f"day-{day}"} for day in range(365)]
    edges = [
        (f"chunk-{day}-{n}", f"day-{day}", "contains", {}) for day in range(365) for n in range(5)
    ]
    graph = _Graph(edges)

    attached = await attached_in_window(graph, timestamps, set(), 12)

    assert attached == sorted(f"chunk-{day}-{n}" for day in range(3) for n in range(5))[:12]
    # Batches of 1 and 2 timestamps gave 15 nodes: 3 timestamps read, not 365.
    assert graph.read == ["day-0", "day-1", "day-2"]


@pytest.mark.asyncio
async def test_a_timestamp_with_more_relations_than_a_hub_is_not_read():
    timestamps = [{"id": "busy-day"}, {"id": "quiet-day"}]
    edges = [(f"event-{n}", "busy-day", "contains", {}) for n in range(HUB_RELATIONS + 1)]
    edges.append(("chunk-q", "quiet-day", "contains", {}))
    graph = _Graph(edges)

    assert await attached_in_window(graph, timestamps, set(), 5) == ["chunk-q"]
    assert graph.read == ["quiet-day"]
