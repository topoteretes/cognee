"""How the entity lane ranks the edges it reads, and which of them are related facts."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from cognee.modules.retrieval.hybrid.entities import build_entities

# A vector store without ``score_by_ids``: every edge of the entity has its distance only.
NO_ID_SCORING = SimpleNamespace()
NORTHWIND = "northwind-id"


def _hit(entity_id, name, score=0.4):
    hit = MagicMock()
    hit.id = entity_id
    hit.score = score
    hit.payload = {"id": entity_id, "name": name}
    return hit


def _graph(nodes, edges):
    graph = MagicMock()
    graph.count_relations = AsyncMock(return_value={})
    graph.get_neighborhood = AsyncMock(return_value=(nodes, edges))
    return graph


@pytest.mark.asyncio
async def test_relations_that_carry_the_query_s_distinguishing_word_lead_the_entity():
    """Ninety relations of one company, four of them with the year asked for: those four are
    the bullets, although the vectors of their ends say nothing about the year."""
    nodes = [(NORTHWIND, {"name": "Northwind Labs"})]
    edges = []
    for index in range(90):
        person = f"person-{index}"
        year = 2019 if index % 23 == 7 else 2018 if index < 60 else None
        nodes.append((person, {"name": f"Person {index}"}))
        text = (
            f"Person {index} joined Northwind Labs on {year}-0{1 + index % 9}-12."
            if year
            else f"Northwind Labs launched product {index}."
        )
        edges.append((person, NORTHWIND, "joined", {"edge_text": text}))

    entities, facts = await build_entities(
        _graph(nodes, edges),
        [_hit(NORTHWIND, "Northwind Labs")],
        max_edges_per_entity=4,
        vector_engine=NO_ID_SCORING,
        query="Who joined Northwind Labs in 2019?",
        query_vector=[1.0],
    )

    bullets = [edge["text"] for edge in entities[0]["edges"]]
    assert len(bullets) == 4 and all("2019" in text for text in bullets)
    # Next come the other joins, then the rest.
    assert "joined" in facts[4]["text"] and "launched" in facts[-1]["text"]


@pytest.mark.asyncio
async def test_related_facts_include_the_relations_between_the_entity_s_neighbours():
    """A small graph whose entity shows every edge it has still has related facts: the
    edges between its neighbours, which the neighbourhood read already returns."""
    alice, acme, oslo = "alice-id", "acme-id", "oslo-id"
    nodes = [
        (node_id, {"name": name, "type": "Entity"})
        for node_id, name in ((alice, "Alice"), (acme, "Acme"), (oslo, "Oslo"))
    ]
    edges = [
        (alice, acme, "works_at", {"edge_text": "Alice works at Acme."}),
        (acme, oslo, "has_office_in", {"edge_text": "Acme has an office in Oslo."}),
        (alice, oslo, "lives_in", {"edge_text": "Alice lives in Oslo."}),
    ]
    vector_engine = SimpleNamespace(
        score_by_ids=AsyncMock(
            return_value=[SimpleNamespace(id=alice, score=0.6), SimpleNamespace(id=oslo, score=0.5)]
        )
    )

    entities, facts = await build_entities(
        _graph(nodes, edges),
        [_hit(acme, "Acme")],
        max_edges_per_entity=10,
        vector_engine=vector_engine,
        query="Who lives in Oslo?",
        query_vector=[1.0],
    )

    shown = sorted(edge["text"] for edge in entities[0]["edges"])
    assert shown == ["Acme has an office in Oslo.", "Alice works at Acme."]
    assert [fact["text"] for fact in facts] == [
        "Alice lives in Oslo.",
        "Acme has an office in Oslo.",
        "Alice works at Acme.",
    ]


@pytest.mark.asyncio
async def test_an_entity_shows_each_bullet_text_once():
    """Every chunk that mentions an entity has a contains edge with the same text; one copy
    is shown, and the entity's own relations fill the rest of the window."""
    nodes = [(NORTHWIND, {"name": "Northwind Labs", "type": "Entity"})]
    edges = []
    for index in range(12):
        chunk = f"chunk-{index}"
        nodes.append((chunk, {"name": f"chunk {index}", "type": "DocumentChunk"}))
        edges.append(
            (
                chunk,
                NORTHWIND,
                "contains",
                {"edge_text": "Document chunk mentions northwind labs: A company."},
            )
        )
    for index in range(3):
        person = f"person-{index}"
        nodes.append((person, {"name": f"Person {index}", "type": "Entity"}))
        edges.append(
            (
                person,
                NORTHWIND,
                "works_at",
                {"edge_text": f"Person {index} works at Northwind Labs."},
            )
        )

    entities, _facts = await build_entities(
        _graph(nodes, edges),
        [_hit(NORTHWIND, "Northwind Labs")],
        max_edges_per_entity=4,
        vector_engine=NO_ID_SCORING,
        query="Who works at Northwind Labs?",
        query_vector=[1.0],
    )

    bullets = [edge["text"] for edge in entities[0]["edges"]]
    assert len(bullets) == len(set(bullets)) == 4
    assert sum("Document chunk mentions" in text for text in bullets) == 1
    assert sum("works at" in text for text in bullets) == 3
