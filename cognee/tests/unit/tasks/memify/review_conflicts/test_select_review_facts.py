"""Which entities a review makes subjects, and which facts each subject's section holds."""

import random
from collections import defaultdict
from datetime import datetime, timezone

import pytest

from cognee.tasks.memify.review_conflicts.select_review_facts import (
    _extract_statement_features,
    _is_statement_pair,
    find_fact_comparisons,
    find_paired_statements,
    find_value_groups,
)
from cognee.tests.unit.tasks.memify.review_conflicts.review_builders import (
    alice_group_and_lone_statement,
    build_prompt,
    fact,
)


@pytest.mark.parametrize(
    "case, grouped",
    [
        ("same type", True),
        ("untyped values", True),
        ("two relationship names", True),
        ("opposite directions", True),
        ("two dates under one name", True),
        ("one document", False),
        ("types differ", False),
        ("a date beside an entity", False),
    ],
)
def test_value_groups(scope, case, grouped):
    if case == "untyped values":
        scope.nodes["alice"]["types"] = scope.nodes["bob"]["types"] = []
    elif case == "two relationship names":
        scope.facts["e2"]["relationship"] = "sole_ceo"
    elif case == "opposite directions":
        scope.facts["e2"] = fact("e2", "acme", "2026-01-10", relationship="ceo_of", source="bob")
    elif case == "two dates under one name":
        for fact_id, day in (("e1", "2014-05-12"), ("e2", "2015-05-12")):
            scope.nodes[day] = {"id": day, "name": day, "type": "Timestamp"}
            scope.facts[fact_id] = fact(fact_id, day, None, relationship="incorporated_at")
    elif case == "one document":
        scope.facts["e2"]["sources"][0]["data_id"] = "doc-e1"
    elif case == "types differ":
        scope.nodes["bob"]["types"] = ["Company"]
    elif case == "a date beside an entity":
        scope.nodes["2014"] = {"id": "2014", "name": "2014", "type": "Timestamp"}
        scope.facts["e2"] = fact("e2", "2014", None)
    assert find_value_groups(scope.facts, scope.nodes).get("acme") == (
        [{"e1", "e2"}] if grouped else None
    )


@pytest.mark.parametrize(
    "case, paired",
    [
        ("different figures", True),
        ("same number, different unit", True),
        ("one document", False),
        ("same figures", False),
        ("no figure", False),
        ("nothing else in common", False),
    ],
)
def test_paired_statements(scope, case, paired):
    first, second = "Acme has 120 staff", "Acme has 150 staff"
    if case == "same figures":
        second = first
    elif case == "same number, different unit":
        first, second = "Acme keeps logs for 48 hours", "Acme keeps logs for 48 days"
    elif case == "no figure":
        first, second = "Acme has many staff", "Acme has few staff"
    elif case == "nothing else in common":
        second = "Acme was founded in 1999 by Bob"
    scope.facts = {
        "e1": fact("e1", "acme", "2020-05-01", relationship="contains", text=first),
        "e2": fact("e2", "acme", "2026-01-10", relationship="contains", text=second),
    }
    if case == "one document":
        scope.facts["e2"]["sources"][0]["data_id"] = "doc-e1"
    assert find_paired_statements(scope.facts, {}).get("acme") == ({"e1", "e2"} if paired else None)


def _statements_of_listed_pairs(facts, new_fact_ids):
    """The statements of every pair, found by listing the pairs as the code once did."""
    statements = defaultdict(list)
    for item in facts.values():
        statements[item["target"]].append((item["id"], _extract_statement_features(item)))
    paired = {}
    for entity_id, items in statements.items():
        pairs = [
            {first_id, second_id}
            for index, (first_id, first) in enumerate(items)
            for second_id, second in items[index + 1 :]
            if _is_statement_pair(first, second)
        ]
        new = new_fact_ids.get(entity_id)
        if new:
            pairs = [pair for pair in pairs if pair & new]
        if pairs:
            paired[entity_id] = set().union(*pairs)
    return paired


@pytest.mark.parametrize("seed", range(5))
def test_paired_statements_are_the_statements_of_every_listed_pair(seed):
    """Keeping no pairs changes nothing: the same statements come out, with and without new facts."""
    rng = random.Random(seed)
    topics = ["has staff", "opened offices", "shipped orders", "is worth"]
    facts = {}
    for index in range(90):
        fact_id = f"s{index}"
        text = f"Acme {rng.choice(topics)} of {rng.choice([120, 150, 900])}"
        if rng.random() < 0.2:
            text = f"Acme {rng.choice(topics)} widely"  # no figure: pairs with nothing
        facts[fact_id] = fact(
            fact_id,
            rng.choice(["acme", "globex", "initech"]),
            None,
            relationship="contains",
            text=text,
        )
        facts[fact_id]["sources"][0]["data_id"] = f"doc-{rng.randrange(25)}"
    for new_fact_ids in (
        {},
        {"acme": {f"s{index}" for index in range(0, 90, 7)}},
        {"acme": {"s1"}, "globex": {f"s{index}" for index in range(40)}},
    ):
        assert find_paired_statements(facts, new_fact_ids) == _statements_of_listed_pairs(
            facts, new_fact_ids
        )
    assert find_paired_statements(facts, {})  # the corpus does pair


def test_paired_statements_of_an_entity_never_outnumber_its_statements():
    """An entity every chunk mentions keeps one id per statement, not one set per pair."""
    facts = {}
    for index in range(300):
        fact_id = f"s{index}"
        facts[fact_id] = fact(
            fact_id, "acme", None, relationship="contains", text=f"Acme has {index} staff today"
        )
    paired = find_paired_statements(facts, {})
    assert paired == {"acme": set(facts)}  # 44,850 pairs, 300 ids


def test_new_facts_keep_only_the_pairs_holding_one(scope):
    """With a fact observed since the last review, a pair of two older statements no longer counts."""
    since = datetime(2026, 6, 1, tzinfo=timezone.utc)
    scope.facts = {
        "old-a": fact("old-a", "acme", None, relationship="contains", text="Acme has 120 staff"),
        "old-b": fact("old-b", "acme", None, relationship="contains", text="Acme has 150 staff"),
        "old-c": fact("old-c", "acme", None, relationship="contains", text="Acme sold 40 vans"),
        "new": fact("new", "acme", None, relationship="contains", text="Acme sold 70 vans"),
    }
    scope.facts["new"]["observed_at"] = datetime(2026, 7, 1, tzinfo=timezone.utc)
    assert find_fact_comparisons(scope.facts, scope.nodes, None).paired_statements == {
        "acme": {"old-a", "old-b", "old-c", "new"}
    }
    assert find_fact_comparisons(scope.facts, scope.nodes, since).paired_statements == {
        "acme": {"old-c", "new"}
    }


_COOLDOWN = "The agreed cooldown for embedding throttling is 900 seconds."


@pytest.mark.parametrize(
    "first, second",
    [
        ("Throttling lapses after 60 seconds without new evidence.", _COOLDOWN),
        ("throttling lapses after 60 seconds without new evidence.", _COOLDOWN),
        ("Throttling Ollama calls lapses after 60 seconds.", _COOLDOWN),
        # Only a name in common: paired too, and left to the review call to reject.
        ("Alice Smith approved 3 invoices", "Alice Smith hired 5 engineers"),
    ],
)
def test_capitalised_words_count_as_shared_content(scope, first, second):
    scope.facts = {
        "e1": fact("e1", "acme", "2020-05-01", relationship="contains", text=first),
        "e2": fact("e2", "acme", "2026-01-10", relationship="contains", text=second),
    }
    assert find_statement_pairs(scope.facts).get("acme") == [{"e1", "e2"}]


def test_watermarked_subject_without_new_facts_shows_its_whole_section(scope):
    # Nothing was written since the last review, so nothing is narrowed.
    scope.since = datetime(2026, 9, 1, tzinfo=timezone.utc)
    assert build_prompt(scope, ["acme"]).shown_facts["acme"] == ["e2", "e1"]


def test_sections_hold_group_facts_and_paired_statements_only(scope):
    # The claim naming Alice as Acme's CEO belongs to Acme's group, not to one of Alice's,
    # and Acme's lone statement e7 pairs with nothing: neither widens a section.
    alice_group_and_lone_statement(scope)
    prompt = build_prompt(scope, ["acme", "alice"])
    assert prompt.shown_facts == {"acme": ["e2", "e1"], "alice": ["e6", "e5"]}
    # Bob is only a value here: his line says so, and no subject heading names him.
    assert "\nValue [n3] Bob (types: Person)" in prompt.text
    assert "Subject [n3]" not in prompt.text


def test_reused_comparisons_read_support_changed_by_previous_batch(scope):
    # e3 pairs with nothing, so it is shown only while it supports a stored conflict.
    scope.facts["e3"] = fact("e3", "acme", "2026-09-01", relationship="contains")
    comparisons = find_fact_comparisons(scope.facts, scope.nodes, scope.since)
    assert build_prompt(scope, ["acme"], comparisons).shown_facts["acme"] == ["e2", "e1"]

    # The writer updates the shared input between yielded batches. Neither marks
    # nor citations may be kept with the comparisons, which a run never changes.
    scope.conflicts["saved"] = {
        "id": "saved",
        "about_id": "acme",
        "attribute": "title",
        "sources": ["chunk-e1"],
        "values": [],
    }
    scope.facts["e3"]["properties"]["conflict_marks"] = [
        {"conflict_id": "saved", "status": "current"}
    ]
    assert build_prompt(scope, ["acme"], comparisons).shown_facts["acme"] == [
        "e3",
        "e1",
        "e2",
    ]

    scope.facts["e3"]["properties"]["conflict_marks"].clear()
    scope.conflicts["saved"]["sources"] = ["chunk-e2"]
    assert build_prompt(scope, ["acme"], comparisons).shown_facts["acme"] == ["e2", "e1"]
