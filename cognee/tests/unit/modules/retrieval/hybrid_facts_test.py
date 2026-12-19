from unittest.mock import MagicMock

from cognee.modules.graph.models.EdgeType import EdgeType
from cognee.modules.retrieval.hybrid.facts import (
    FactCandidates,
    connection_edge_type_id,
    fact_candidates,
    format_facts,
    select_facts,
    select_facts_from_candidates,
)


def _edge_id(text):
    return str(EdgeType.id_for(text))


def _hit(text):
    hit = MagicMock()
    hit.id = _edge_id(text)
    hit.payload = {"text": text}
    return hit


def test_connection_edge_type_id_prefers_top_level_edge_text():
    edge = {"edge_text": "Alice works at Acme.", "relationship_name": "works_at"}

    assert connection_edge_type_id(edge) == _edge_id("Alice works at Acme.")


def test_connection_edge_type_id_reads_nested_properties_edge_text():
    edge = {"properties": {"edge_text": "Alice works at Acme."}, "relationship_name": "works_at"}

    assert connection_edge_type_id(edge) == _edge_id("Alice works at Acme.")


def test_connection_edge_type_id_falls_back_to_relationship_name():
    assert connection_edge_type_id({"relationship_name": "works_at"}) == _edge_id("works_at")


def test_connection_edge_type_id_returns_none_without_any_text():
    assert connection_edge_type_id({}) is None
    assert connection_edge_type_id({"edge_text": "  ", "relationship_name": ""}) is None


def test_select_facts_respects_hit_order_and_top_k():
    hits = [
        _hit("Alice works at Acme."),
        _hit("Bob founded Initech."),
        _hit("Carol leads the data team."),
    ]

    facts = select_facts(hits, set(), 2)

    assert [fact["text"] for fact in facts] == ["Alice works at Acme.", "Bob founded Initech."]


def test_select_facts_skips_excluded_short_and_invalid_hits():
    shown_as_bullet = _hit("Alice works at Acme.")
    aggregate_row = _hit("works at")
    textless = _hit("Bob founded Initech.")
    textless.payload = {}
    idless = _hit("Carol leads the data team.")
    idless.id = None
    kept = _hit("Dora reviews proposals weekly.")

    facts = select_facts(
        [shown_as_bullet, aggregate_row, textless, idless, kept],
        {shown_as_bullet.id},
        5,
    )

    assert [fact["text"] for fact in facts] == ["Dora reviews proposals weekly."]


def test_select_facts_falls_back_to_relationship_name_payload():
    hit = _hit("ignored")
    hit.payload = {"relationship_name": "Alice works at Acme."}

    facts = select_facts([hit], set(), 5)

    assert [fact["text"] for fact in facts] == ["Alice works at Acme."]


def test_select_facts_rewrites_contains_edge_texts_as_glossary_entries():
    hit = _hit("Document chunk mentions frostline: Project that tracks temperature risk.")

    facts = select_facts([hit], set(), 5)

    assert [fact["text"] for fact in facts] == ["Frostline: Project that tracks temperature risk."]
    assert facts[0]["id"] == hit.id


def test_select_facts_returns_empty_for_empty_hits_or_zero_top_k():
    assert select_facts([], set(), 5) == []
    assert select_facts([_hit("Alice works at Acme.")], set(), 0) == []


def test_format_facts():
    facts = [
        {"id": "fact-1", "text": "Alice works at Acme."},
        {"id": "fact-2", "text": "Bob founded Initech."},
    ]

    assert format_facts([]) == ""
    assert format_facts(facts) == (
        "## Related facts\n- Alice works at Acme.\n- Bob founded Initech."
    )


def test_fact_candidates_keep_text_and_text_id_of_bullets_that_have_one():
    bullets = [
        {"edge_type_id": "t1", "text": "Alice works at Acme.", "source_id": "a"},
        {"edge_type_id": None, "text": "no id"},
    ]

    assert fact_candidates(bullets) == [{"id": "t1", "text": "Alice works at Acme."}]


def test_select_facts_from_candidates_follows_the_entities_it_is_given():
    hits = [
        {"id": "f_atlas", "text": "Atlas was founded in 1950"},
        {"id": "f_helios", "text": "Helios launched in 1898"},
    ]
    atlas = {"id": "atlas", "edges": [{"edge_type_id": "f_atlas"}]}
    helios = {"id": "helios", "edges": [{"edge_type_id": "f_helios"}]}
    candidates = FactCandidates(facts=hits, facts_top_k=5)

    # Both facts shown under entities: nothing standalone.
    assert select_facts_from_candidates(candidates, [atlas, helios]) == []
    # Helios cut from the shown entities: its fact comes back as a standalone fact.
    assert [f["id"] for f in select_facts_from_candidates(candidates, [atlas])] == ["f_helios"]
    # No entities: the candidates are capped at facts_top_k like any other.
    assert len(select_facts_from_candidates(FactCandidates(facts=hits, facts_top_k=1), [])) == 1
    assert select_facts_from_candidates(FactCandidates(facts=hits, facts_top_k=0), []) == []
