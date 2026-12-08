"""Related-fact candidates are built only as far as fact selection can reach.

A hub's neighbourhood holds far more edges than reach the context; the entity lane builds
the fact bullets of the leading candidates only, and the facts selected are the same.
"""

import random
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from cognee.modules.graph.models.EdgeType import EdgeType
from cognee.modules.retrieval.hybrid import entities as entities_module
from cognee.modules.retrieval.hybrid.entities import build_entities
from cognee.modules.retrieval.hybrid.facts import (
    fact_candidates,
    leading_fact_bullets,
    select_facts,
)

NO_ID_SCORING = SimpleNamespace()
HUB = "hub-id"


def _bullet(text: str) -> dict:
    return {"text": text, "edge_type_id": str(EdgeType.id_for(text))}


def test_selection_over_the_leading_bullets_is_selection_over_all():
    """Repeated ids, short texts and any exclusion set no larger than the one reach allows
    for: the facts selected from the prefix are those selected from every bullet."""
    rng = random.Random(7)
    texts = [f"fact number {index} holds" for index in range(40)] + ["too short", "x"]
    for _ in range(500):
        bullets = [_bullet(rng.choice(texts)) for _ in range(rng.randint(0, 80))]
        facts_top_k = rng.randint(0, 6)
        excluded_most = rng.randint(0, 12)
        excluded = {str(EdgeType.id_for(text)) for text in rng.sample(texts, excluded_most)}
        prefix = leading_fact_bullets(iter(bullets), facts_top_k + excluded_most)

        assert prefix == bullets[: len(prefix)]
        assert select_facts(fact_candidates(prefix), excluded, facts_top_k) == select_facts(
            fact_candidates(bullets), excluded, facts_top_k
        )


def _hub_neighbourhood(relations: int):
    nodes = [(HUB, {"name": "Hub", "type": "Entity"})]
    edges = []
    for index in range(relations):
        other = f"entity-{index}"
        nodes.append((other, {"name": f"Entity {index}", "type": "Entity"}))
        edges.append((other, HUB, "works_with", {"edge_text": f"Entity {index} works with Hub."}))
    return nodes, edges


def _hub_hit():
    hit = MagicMock()
    hit.id = HUB
    hit.score = 0.3
    hit.payload = {"id": HUB, "name": "Hub"}
    return hit


async def _build(relations: int, **kwargs):
    nodes, edges = _hub_neighbourhood(relations)
    graph = MagicMock()
    graph.count_relations = AsyncMock(return_value={})
    graph.get_neighborhood = AsyncMock(return_value=(nodes, edges))
    return await build_entities(
        graph,
        [_hub_hit()],
        max_edges_per_entity=4,
        vector_engine=NO_ID_SCORING,
        query="Who works with the hub?",
        query_vector=[1.0],
        **kwargs,
    )


@pytest.mark.asyncio
async def test_a_hub_builds_only_the_bullets_that_can_reach_the_context(monkeypatch):
    built = []
    count_ids = entities_module.connection_edge_type_id

    def counting(edge):
        built.append(edge)
        return count_ids(edge)

    _, every_fact = await _build(3000)
    monkeypatch.setattr(entities_module, "connection_edge_type_id", counting)

    entities, facts = await _build(3000, facts_reach=14)

    assert facts == every_fact[: len(facts)] and len(facts) == 14
    # The entity's four bullets and the fourteen candidates, not one per edge.
    assert len(built) == 4 + 14
    assert len(entities[0]["edges"]) == 4


@pytest.mark.asyncio
async def test_rejected_facts_do_not_count_toward_the_reach():
    _, every_fact = await _build(50)
    rejected = [fact["text"] for fact in every_fact[:3]]
    resolutions = [{"rejected_fact_ids": [], "rejected_fact_texts": rejected}]

    _, facts = await _build(50, facts_reach=5, resolutions=resolutions)

    assert [fact["text"] for fact in facts] == [fact["text"] for fact in every_fact[3:8]]
